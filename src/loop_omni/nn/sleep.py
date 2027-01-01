# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 Phase 3A：蝶形双翼 `SleepTransformerBlock`、6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 元学习引擎。

核心设计（经本机 RTX 4060 Ti 4 项零漏题实测与 212M/65k 显存压测验明）：
  1. 拓扑无关 6 功能组矩阵分区（`routed_moe`, `dyn_pkm`, `mixers`, `shared_ffn`, `routers`, `embed`）：
     - 严格剔除唯一学习型 STE 硬件预算控制器（`LoopGate / raw_alpha_loop / raw_w_beta_loop`）；
     - 严格剔除全部 1D 标量/温度/Norm/偏置（`p.ndim < 2`，如 `ssmax_gamma`）及 1D 深度卷积核（`q_conv/k_conv/v_conv`）；
     - 严格剔除睡眠双翼与多模态前端，采用精确 `1 / fan_in` μP 尺度不变步长，50M → 200M → 8.3B 零改代码泛化。
  2. 零初始化隐态残差教师头（`sleep_w_teach [d, d]`）：
     - `h_teach = sg(h_wake) + W_teach @ h_sleep`，与清醒学生统一温度 `T = 1.0`；
     - 第 0 步 `W_teach == 0` 保证 `q_teach == p_wake` 且 `KL(q_teach || p_wake) == 0.0`（零冷启漂移、零模糊损伤）；
     - `eta_obs = ReLU(w_obs(h_sleep))` 在废话词上精确归零，`eta_distill = softplus(w_distill(h_sleep), beta=2.0)` 防冷启死 ReLU。
  3. 零 `[B, T, V]` 爆显存（212M / V=65,536 在 8GB 显卡峰值仅 ~5.18 GiB）：
     - `C = ce_chunk`（默认 512）分块解析 Softmax 反向与精确 KL（显存关于 `T` 为常数 `O(1)`）；
     - 锚定池仅存 `uint16 / long` token ID，前向按需即时重算 `h_base_anc [B, T, d]`；
     - 原位可逆权重扰动 `apply_sleep_delta_inplace`，免拷贝整网参数备份。
  4. 路由加权稀疏命中质量 `M_u / (1 + M_u)`：
     - MoE 路由专家按 `sum g_{t,e} * eta_t`、DynPKM 槽按 `sum w_{t,s} * eta_t`、输入词表行按 `sum_{x_t=v} eta_t` 衰减；
     - 未命中单元严格零衰减、零废话稀释，预训练基座 `phi_0` 永不衰减。
  5. 精确隐态 Clairaut-Swap JVP 元反向：
     - 冻结全部离散路由/门控掩码（MoE top-k、DynPKM top-k、几何 L1/L2 封槽封页、L2 top-pages、VOI 与 LoopGate STE）跑 2 遍 FP32 `no_grad` 隐态探针；
     - 严格遵循乘积法则 `dz = dh @ W_lm^T + h_mid @ V_lm^T` 与精确 `L_anchor` 标量 Clairaut 项 `-anchor_weight * s_chunk * c_anc`；
     - 全程通过 `torch.autograd.grad` 计算内部梯度，绝不清空或污染清醒主干已有 `.grad`（100% 兼容梯度累积与 DDP）。
"""
from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..kernels.fused_ops import fused_residual_anchor_rmsnorm
from .norm import (
    AnchorRMSNorm,
    BF16Linear,
    HeadAnchorRMSNorm,
    _run_stacked_linear_split,
)

if TYPE_CHECKING:
    from ..models.loop_omni_v4 import LoopOmniV4Model


# ---------------------------------------------------------------------------
# 蝶形睡眠双翼块：SleepTransformerBlock（2,886,656 参/层 @ d=512, mlp=1024）
# ---------------------------------------------------------------------------

def _apply_1d_rope(x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """对 [B, H, T, dh] 应用标准 1D RoPE（动态长度，兼容任意 4k–16k 睡眠块）。"""
    T = x.size(2)
    t = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq.to(device=x.device, dtype=torch.float32))
    cos = freqs.cos()[None, None].to(dtype=x.dtype)
    sin = freqs.sin()[None, None].to(dtype=x.dtype)
    xv = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = xv[..., 0], xv[..., 1]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SleepTransformerBlock(nn.Module):
    """双向 1D-RoPE 睡眠翼块（清醒 0 FLOPs；SleepPrelude 采用残差零初始化实现第 0 步恒等映射）。"""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        head_dim: int,
        *,
        mlp_dim: int,
        rope_base: float = 10000.0,
        zero_init_residual: bool = False,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.mlp_dim = int(mlp_dim)
        res_scale = 0.0 if zero_init_residual else float(init_scale)

        self.pre_attn_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(d_model, init_scale=res_scale)
        self.wq = BF16Linear(d_model, d_model, bias=False)
        self.wk = BF16Linear(d_model, d_model, bias=False)
        self.wv = BF16Linear(d_model, d_model, bias=False)
        self.wo = BF16Linear(d_model, d_model, bias=False)
        self.w_gate = BF16Linear(d_model, d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)

        self.pre_mlp_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(d_model, init_scale=res_scale)
        self.w_s_gate = BF16Linear(d_model, mlp_dim, bias=False)
        self.w_s_up = BF16Linear(d_model, mlp_dim, bias=False)
        self.w_s_down = BF16Linear(mlp_dim, d_model, bias=False)

        inv_freq = 1.0 / (float(rope_base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        H, dh = self.n_head, self.head_dim

        xn = self.pre_attn_norm(x)
        q_r, k_r, v_r, g_l = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, xn, (d, d, d, d)
        )
        q = _apply_1d_rope(self.q_norm(q_r.view(B, T, H, dh)).transpose(1, 2), self.inv_freq)
        k = _apply_1d_rope(self.k_norm(k_r.view(B, T, H, dh)).transpose(1, 2), self.inv_freq)
        v = v_r.view(B, T, H, dh).transpose(1, 2)

        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        a_flat = a.transpose(1, 2).contiguous().view(B, T, d) * torch.sigmoid(g_l)
        attn_out = self.wo(a_flat)
        pa = self.post_attn_norm
        x = fused_residual_anchor_rmsnorm(x, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)

        mn = self.pre_mlp_norm(x)
        mlp_out = self.w_s_down(F.silu(self.w_s_gate(mn)) * self.w_s_up(mn))
        pm = self.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, mlp_out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)


# ---------------------------------------------------------------------------
# Phase 3A：6 功能组全网睡眠教师与零 OOM 隐态 Clairaut-JVP 元学习引擎
# ---------------------------------------------------------------------------

SLEEP_FUNC_GROUPS: tuple[str, ...] = (
    "routed_moe",
    "dyn_pkm",
    "mixers",
    "shared_ffn",
    "routers",
    "embed",
)
SLEEP_GROUP_TO_IDX: dict[str, int] = {g: i for i, g in enumerate(SLEEP_FUNC_GROUPS)}

_FROZEN_GATE_SUFFIXES: tuple[str, ...] = (
    ".theta_raw",
    ".beta0",
    ".beta1",
)
_FROZEN_PREFIXES: tuple[str, ...] = (
    "sleep_prelude.",
    "sleep_coda.",
    "norm_sleep.",
    "sleep_",
    "vision_",
    "audio_",
    "vis_norm.",
    "aud_norm.",
    "w_loop",
    "skip_norm.",
    "raw_alpha_loop",
    "raw_w_beta_",
    "norm_f.",
    "norm_e.",
    "text_norm.",
    "txt_norm.",
    "prelude_norm.",
)
_NORM_SUBSTRINGS: tuple[str, ...] = (
    ".pre_attn_norm.",
    ".post_attn_norm.",
    ".pre_mlp_norm.",
    ".post_mlp_norm.",
)


def classify_sleep_param_6grp(name: str, p: torch.Tensor | None = None) -> str | None:
    """将清醒模型参数划入 6 个拓扑无关功能组；返回 `None` 表示睡眠期严禁改写。

    严禁改写范围：
      - 全部 1D 标量/温度/Norm/偏置（`p.ndim < 2`，如 `ssmax_gamma`、`A_log`、`dt_bias`）；
      - 全部 1D 深度卷积核（`p.ndim == 3 and p.shape[1] == 1`，如 `q_conv/k_conv/v_conv`）；
      - 全部睡眠双翼、多模态前端、块 Norm 以及 STE 硬件预算控制器。
    """
    if p is not None:
        if p.ndim < 2:
            return None
        if p.ndim == 3 and p.shape[1] == 1:
            return None
    if name.startswith(_FROZEN_PREFIXES):
        return None
    if name.endswith(_FROZEN_GATE_SUFFIXES):
        return None
    if any(sub in name for sub in _NORM_SUBSTRINGS):
        return None
    if name in ("wte.weight", "lm_head.weight"):
        return "embed"
    if name.startswith("dyn_pkm."):
        return "dyn_pkm"
    if ".moe.router." in name:
        return "routers"
    if ".moe.w_s_" in name or ".moe.shared" in name:
        return "shared_ffn"
    if ".moe." in name:
        return "routed_moe"
    if ".attn." in name or name.startswith(("w_raw_mqa.", "k_raw_norm.")):
        return "mixers"
    return None


def sleep_waking_group_map(model: "LoopOmniV4Model") -> dict[str, str]:
    """返回清醒模型中参与全网睡眠巩固的参数名到功能组名的有序映射。"""
    out: dict[str, str] = {}
    for name, p in model.named_parameters():
        g = classify_sleep_param_6grp(name, p)
        if g is not None:
            out[name] = g
    return out


def mup_fanin_scale(p: torch.Tensor) -> float:
    """精确 μP fan-in 缩放（矩阵为 `1 / d_in`，保证 50M → 8.3B 步长尺度不变）。"""
    if p.ndim >= 2:
        return 1.0 / float(max(1, p.shape[-1]))
    return 1.0 / math.sqrt(float(max(1, p.numel())))


def _output_lm_param(model: "LoopOmniV4Model") -> tuple[str, nn.Parameter]:
    if model.cfg.tie_embeddings:
        return "wte.weight", model.wte.weight
    return "lm_head.weight", model.lm_head.weight


def sleep_trainable_parameters(model: "LoopOmniV4Model") -> list[nn.Parameter]:
    """收集全部睡眠双翼与 5 个睡眠控制头参数（与清醒矩阵及 STE 预算控制器严格不相交）。"""
    ps: list[nn.Parameter] = []
    for mod in (
        model.sleep_prelude,
        model.sleep_coda,
        model.norm_sleep,
        model.sleep_w_teach,
        model.sleep_w_obs,
        model.sleep_w_distill,
        model.sleep_w_plast,
        model.sleep_w_decay,
    ):
        for p in mod.parameters():
            if p.requires_grad:
                ps.append(p)
    return ps


def _sleep_budget_controller_parameters(model: "LoopOmniV4Model") -> list[nn.Parameter]:
    """收集在睡眠 Core 前向中接收 `sleep_budget_loss` 梯度的全网唯一学习型预算门控 `LoopGate` 参数。"""
    ps: list[nn.Parameter] = []
    seen: set[int] = set()

    def _add(obj: nn.Module | nn.Parameter) -> None:
        if isinstance(obj, nn.Parameter):
            if obj.requires_grad and id(obj) not in seen:
                seen.add(id(obj))
                ps.append(obj)
        else:
            for p in obj.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    ps.append(p)

    for obj in (
        model.w_loop,
        model.w_loop_meta,
        model.raw_alpha_loop,
        model.raw_w_beta_loop,
    ):
        _add(obj)
    return ps


def zero_sleep_delta(
    model: "LoopOmniV4Model",
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """构造全零 6 功能组全网睡眠增量字典 `delta`（启动时 `delta == 0`）。"""
    gmap = sleep_waking_group_map(model)
    out: dict[str, torch.Tensor] = {}
    for name in gmap:
        p = model.get_parameter(name)
        out[name] = torch.zeros_like(
            p,
            device=(p.device if device is None else device),
            dtype=dtype,
        )
    return out


@contextlib.contextmanager
def apply_sleep_delta_inplace(
    model: nn.Module,
    sleep_delta: dict[str, torch.Tensor] | None,
    *,
    scale: float = 1.0,
):
    """原位可逆施加全网睡眠增量 `phi_0 + scale * delta`（零整网参数拷贝）。"""
    if not sleep_delta or abs(float(scale)) == 0.0:
        yield
        return
    sc = float(scale)
    applied: list[tuple[nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for name, d_val in sleep_delta.items():
                p = model.get_parameter(name)
                d_cast = d_val.to(device=p.device, dtype=p.dtype)
                p.data.add_(d_cast, alpha=sc)
                applied.append((p, d_cast))
            if hasattr(model, "refresh_bf16_shadows"):
                model.refresh_bf16_shadows()
        yield
    finally:
        with torch.no_grad():
            for p, d_cast in reversed(applied):
                p.data.add_(d_cast, alpha=-sc)
            if hasattr(model, "refresh_bf16_shadows"):
                model.refresh_bf16_shadows()


@torch.no_grad()
def merge_sleep_delta_into_weights_(
    model: nn.Module,
    sleep_delta: dict[str, torch.Tensor] | None,
    *,
    scale: float = 1.0,
) -> None:
    """部署态睡醒后将 `scale * sleep_delta` 原位合并进清醒权重并刷新全部 BF16 影子（零推理开销）。"""
    if sleep_delta:
        sc = float(scale)
        for name, d_val in sleep_delta.items():
            p = model.get_parameter(name)
            p.data.add_(d_val.to(device=p.device, dtype=p.dtype), alpha=sc)
    if hasattr(model, "refresh_bf16_shadows"):
        model.refresh_bf16_shadows()


def evaluate_sleep_head(
    model: "LoopOmniV4Model",
    h_sleep: torch.Tensor,
    h_wake_ref: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """由双向睡眠终态 `h_sleep` 与清醒参考隐态 `h_wake_ref` 产出 6 组全网睡眠控制量。

    - `eta_obs = ReLU(w_obs(h_sleep))`：废话词精确归零；
    - `eta_distill = softplus(w_distill(h_sleep), beta=2.0)`：平滑正门控，免疫第 0 步死 ReLU；
    - `alpha_m = alpha_max * sigmoid(w_plast(mean(h_sleep)))`：6 功能组塑性步长；
    - `gamma_m = sigmoid(w_decay(mean(h_sleep)))`：6 功能组遗忘衰减；
    - `h_teach = sg(h_wake_ref) + sleep_w_teach(h_sleep)`：零初始化残差隐态教师（step-0 `KL == 0`）。
    """
    h_f = h_sleep.float()
    eta_obs = F.relu(F.linear(h_f, model.sleep_w_obs.weight.float(), model.sleep_w_obs.bias.float())).squeeze(-1)
    eta_dis = F.softplus(
        F.linear(h_f, model.sleep_w_distill.weight.float(), model.sleep_w_distill.bias.float()),
        beta=2.0,
    ).squeeze(-1)
    h_pool = h_f.mean(dim=(0, 1))
    alpha_m = float(model.cfg.sleep_alpha_max) * torch.sigmoid(
        F.linear(h_pool, model.sleep_w_plast.weight.float(), model.sleep_w_plast.bias.float())
    )
    gamma_m = torch.sigmoid(
        F.linear(h_pool, model.sleep_w_decay.weight.float(), model.sleep_w_decay.bias.float())
    )
    h_teach = h_wake_ref.detach().float() + F.linear(h_f, model.sleep_w_teach.weight.float())
    return {
        "eta_obs": eta_obs,
        "eta_distill": eta_dis,
        "alpha_m": alpha_m,
        "gamma_m": gamma_m,
        "h_teach": h_teach,
    }


def forward_waking_hidden_v4(
    model: "LoopOmniV4Model",
    idx: torch.Tensor,
    *,
    capture_routing: bool = False,
    frozen_masks: dict[str, Any] | None = None,
    record_masks: dict[str, Any] | None = None,
    **fwd_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """运行清醒 `LoopOmniV4Model` 至 `out_h = norm_f(h_coda)` `[B, T, d]`，全程零 `[B, T, V]` logit 分配。

    可选功能：
      - `capture_routing=True`：捕获 MoE 与 DynPKM 精确路由 `(top_i, top_g)` 供稀疏命中质量 `M_u/(1+M_u)` 使用；
      - `record_masks` / `frozen_masks`：记录或回放全部离散掩码（MoE top-k、DynPKM top-k、SlotGate、L2 top-pages、STE），
        使真实 NVRTC 内核上的中央差分隐态 JVP 严格光滑、零掩码边界跳变。
    """
    from . import loop_gate as _lg_mod
    from . import pkm as _pkm_mod
    from ..kernels import slot_mha as _slot4
    from ..models import loop_omni_v4 as _lv4

    routing_info: dict[str, Any] = {"moe": {}, "pkm": []}
    orig_fns: list[tuple[Any, str, Any]] = []

    def _patch(obj: Any, attr: str, fn: Any) -> None:
        orig_fns.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, fn)

    class _StopAtHidden(Exception):
        pass

    captured_h: dict[str, torch.Tensor] = {}
    orig_norm_f = model.norm_f.forward

    def _norm_f_capture(x_in: torch.Tensor) -> torch.Tensor:
        out_h = orig_norm_f(x_in)
        captured_h["h"] = out_h
        raise _StopAtHidden()

    _patch(model.norm_f, "forward", _norm_f_capture)

    if capture_routing or frozen_masks is not None or record_masks is not None:
        all_blocks = (
            [(f"prelude.{i}", blk) for i, blk in enumerate(model.prelude)]
            + [(f"core.{i}", blk) for i, blk in enumerate(model.core)]
            + [(f"coda.{i}", blk) for i, blk in enumerate(model.coda)]
        )
        call_ctr: dict[str, int] = {}

        for bname, blk in all_blocks:
            moe = blk.moe
            orig_moe_fwd = moe.forward

            def _make_moe_wrap(bn: str, m_mod: Any, orig_f: Any):
                def _wrapped(x, delta_h_feat=None, record_stats=False, valid_mask=None, **kw):
                    k = f"moe:{bn}:{call_ctr.get(bn, 0)}"
                    call_ctr[bn] = call_ctr.get(bn, 0) + 1
                    if frozen_masks is not None and k in frozen_masks:
                        B, T, d = x.shape
                        N = B * T
                        x_flat = x.reshape(N, d)
                        if m_mod.is_core:
                            df = torch.zeros_like(x_flat) if delta_h_feat is None else delta_h_feat.reshape(N, d)
                            r_in = torch.cat([x_flat, df], dim=-1).float()
                        else:
                            r_in = x_flat.float()
                        raw_sc = torch.sigmoid(F.linear(r_in, m_mod.router.weight.float()))
                        top_i = frozen_masks[k]
                        raw_sig = raw_sc.gather(-1, top_i)
                        top_g = (
                            raw_sig
                            if m_mod.unnorm_gate
                            else raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)
                        )
                        y = F.linear(
                            F.silu(F.linear(x_flat, m_mod.w_s_gate.weight)) * F.linear(x_flat, m_mod.w_s_up.weight),
                            m_mod.w_s_down.weight,
                        )
                        y_f = y.float()
                        xf = x_flat.float()
                        for e in range(m_mod.n_routed):
                            em = top_i == e
                            if not em.any():
                                continue
                            ti, ki = em.nonzero(as_tuple=True)
                            xe = xf[ti]
                            he = F.silu(xe @ m_mod.w_gate[e].float().T) * (xe @ m_mod.w_up[e].float().T)
                            ye = he @ m_mod.w_down[e].float().T
                            y_f = y_f.index_add(0, ti, top_g[ti, ki].unsqueeze(-1) * ye)
                        return y_f.to(dtype=x.dtype).view(B, T, d)

                    if record_masks is not None or capture_routing:
                        with torch.no_grad():
                            B, T, d = x.shape
                            N = B * T
                            xf = x.reshape(N, d)
                            if m_mod.is_core:
                                df = torch.zeros_like(xf) if delta_h_feat is None else delta_h_feat.reshape(N, d)
                                r_in = torch.cat([xf, df], dim=-1).float()
                            else:
                                r_in = xf.float()
                            raw_sc = torch.sigmoid(F.linear(r_in, m_mod.router.weight.float()))
                            sel_sc = raw_sc + m_mod.expert_bias.unsqueeze(0)
                            _, top_i = sel_sc.topk(m_mod.topk, dim=-1)
                            raw_sig = raw_sc.gather(-1, top_i)
                            top_g = (
                                raw_sig
                                if m_mod.unnorm_gate
                                else raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)
                            )
                            if record_masks is not None:
                                record_masks[k] = top_i.detach().clone()
                            if capture_routing:
                                routing_info["moe"].setdefault(bn, []).append((top_i.detach(), top_g.detach()))
                    return orig_f(x, delta_h_feat=delta_h_feat, record_stats=record_stats, valid_mask=valid_mask, **kw)

                return _wrapped

            _patch(moe, "forward", _make_moe_wrap(bname, moe, orig_moe_fwd))

        if model.dyn_pkm is not None and _pkm_mod.pkm_score_route_2level_nvrtc is not None:
            orig_pkm_route = _pkm_mod.pkm_score_route_2level_nvrtc
            pkm_ctr = [0]

            def _pkm_route_wrap(q1, q2, k1, k2, log_scale, bias1, bias2, slot_bias, *args, **kwargs):
                kk = f"pkm:{pkm_ctr[0]}"
                pkm_ctr[0] += 1
                if frozen_masks is not None and kk in frozen_masks:
                    c_slots = frozen_masks[kk]
                    H_p, N_p, _ = q1.shape
                    K_g = k1.shape[1]
                    kph = c_slots.shape[1] // H_p
                    eps_p = float(kwargs.get("eps", 1e-6))
                    k1_n = F.normalize(k1.float(), dim=-1, eps=eps_p)
                    k2_n = F.normalize(k2.float(), dim=-1, eps=eps_p)
                    s1 = torch.bmm(q1.float(), k1_n.transpose(1, 2))
                    s2 = torch.bmm(q2.float(), k2_n.transpose(1, 2))
                    sc = log_scale.float().clamp(0.0, math.log(12.0)).exp()
                    sl_h = c_slots.view(N_p, H_p, kph).transpose(0, 1)
                    i1 = torch.div(sl_h, K_g, rounding_mode="floor")
                    i2 = sl_h - i1 * K_g
                    u1 = torch.sigmoid(s1.gather(-1, i1) * sc)
                    u2 = torch.sigmoid(s2.gather(-1, i2) * sc)
                    top_u = (u1 * u2).transpose(0, 1).reshape(N_p, H_p * kph)
                    attn_w = top_u / (top_u.sum(dim=-1, keepdim=True) + eps_p)
                    return c_slots, attn_w
                top_idx, attn_w = orig_pkm_route(q1, q2, k1, k2, log_scale, bias1, bias2, slot_bias, *args, **kwargs)
                if record_masks is not None:
                    record_masks[kk] = top_idx.detach().clone()
                if capture_routing:
                    routing_info["pkm"].append((top_idx.detach(), attn_w.detach()))
                return top_idx, attn_w

            _patch(_pkm_mod, "pkm_score_route_2level_nvrtc", _pkm_route_wrap)

        if frozen_masks is not None or record_masks is not None:
            orig_comp = _slot4.slot_compress_kv_v4
            comp_ctr = [0]

            def _wrap_comp(k, v, u_b, w_raw, forced_open, rand_open, *args, **kwargs):
                kk = f"slot_comp:{comp_ctr[0]}"
                comp_ctr[0] += 1
                if frozen_masks is not None and kk in frozen_masks:
                    cb = frozen_masks[kk]
                    return orig_comp(
                        k, v, torch.full_like(u_b, -100.0), w_raw, cb, torch.zeros_like(rand_open), *args, **kwargs
                    )
                res = orig_comp(k, v, u_b, w_raw, forced_open, rand_open, *args, **kwargs)
                if record_masks is not None:
                    B_c, T_c, H_c = k.shape[:3]
                    if "b_flags" in res:
                        cb = ((res["b_flags"].detach() & 8) != 0).view(B_c, H_c, T_c).transpose(1, 2).contiguous()
                    else:
                        cb = (
                            forced_open.detach().to(torch.bool)
                            | (u_b.detach() >= 0.0)
                            | rand_open.detach().to(torch.bool)
                        ).contiguous()
                    record_masks[kk] = cb
                return res

            _patch(_slot4, "slot_compress_kv_v4", _wrap_comp)

            orig_l2_pack = _slot4.l2_pack_pages_v4
            pack_ctr = [0]

            def _wrap_l2_pack(slot_k, slot_v, slot_m, slot_docs, head_offs, *args, **kwargs):
                kk = f"l2_pack:{pack_ctr[0]}"
                pack_ctr[0] += 1
                if frozen_masks is not None and kk in frozen_masks:
                    fm = frozen_masks[kk]
                    p_st = fm["page_slot_start"]
                    p_cnt = fm["page_slot_cnt"]
                    P_tot = int(p_cnt.numel())
                    dh = int(slot_k.shape[-1])
                    dev = slot_k.device
                    if P_tot > 0:
                        cnt_l = p_cnt.to(device=dev, dtype=torch.long)
                        st_l = p_st.to(device=dev, dtype=torch.long)
                        p_idx = torch.repeat_interleave(torch.arange(P_tot, device=dev, dtype=torch.long), cnt_l)
                        n_ent = int(p_idx.numel())
                        cum_cnt = cnt_l.cumsum(0) - cnt_l
                        local_off = torch.arange(n_ent, device=dev, dtype=torch.long) - torch.repeat_interleave(cum_cnt, cnt_l)
                        s_idx = torch.repeat_interleave(st_l, cnt_l) + local_off
                        sk_f = slot_k.index_select(0, s_idx).float()
                        sv_f = slot_v.index_select(0, s_idx).float()
                        sm_f = slot_m.index_select(0, s_idx).float().clamp_min(1e-6)
                        pm = torch.zeros((P_tot,), dtype=torch.float32, device=dev)
                        pm.index_add_(0, p_idx, sm_f)
                        inv_pm = 1.0 / pm.clamp_min(1e-12)
                        pkm = torch.zeros((P_tot, dh), dtype=torch.float32, device=dev)
                        pkm.index_add_(0, p_idx, sm_f.unsqueeze(-1) * sk_f)
                        pkm = pkm * inv_pm.unsqueeze(-1)
                        pvm = torch.zeros((P_tot, dh), dtype=torch.float32, device=dev)
                        pvm.index_add_(0, p_idx, sm_f.unsqueeze(-1) * sv_f)
                        pvm = pvm * inv_pm.unsqueeze(-1)
                        diff_k = sk_f - pkm.index_select(0, p_idx)
                        pvar = torch.zeros((P_tot,), dtype=torch.float32, device=dev)
                        pvar.index_add_(0, p_idx, sm_f * (diff_k * diff_k).sum(dim=-1))
                        pdisp = (pvar * inv_pm).clamp_min(0.0).sqrt()
                        plogm = torch.log(pm.clamp_min(1e-12))
                    else:
                        pkm = torch.empty((0, dh), dtype=torch.float32, device=dev)
                        pvm = torch.empty((0, dh), dtype=torch.float32, device=dev)
                        pm = torch.empty((0,), dtype=torch.float32, device=dev)
                        plogm = torch.empty((0,), dtype=torch.float32, device=dev)
                        pdisp = torch.empty((0,), dtype=torch.float32, device=dev)
                    out_p: dict[str, Any] = {
                        "page_k_mean": pkm,
                        "page_v_mean": pvm,
                        "page_m": pm,
                        "page_log_m": plogm,
                        "page_disp": pdisp,
                        "page_docs": fm["page_docs"].to(device=dev),
                        "page_slot_start": p_st.to(device=dev),
                        "page_slot_cnt": p_cnt.to(device=dev),
                        "page_head_offs": fm["page_head_offs"].to(device=dev),
                        "page_bh": fm["page_bh"].to(device=dev),
                        "page_size": fm["page_size"],
                        "page_max_slots": fm["page_max_slots"],
                        "page_min_slots": fm["page_min_slots"],
                        "adaptive_pages": fm["adaptive_pages"],
                        "page_hard_open": fm["page_hard_open"].to(device=dev),
                    }
                    if "page_close_pos" in fm:
                        out_p["page_close_pos"] = fm["page_close_pos"].to(device=dev)
                    return out_p
                res = orig_l2_pack(slot_k, slot_v, slot_m, slot_docs, head_offs, *args, **kwargs)
                if record_masks is not None:
                    snap: dict[str, Any] = {
                        "page_docs": res["page_docs"].detach().clone(),
                        "page_slot_start": res["page_slot_start"].detach().clone(),
                        "page_slot_cnt": res["page_slot_cnt"].detach().clone(),
                        "page_head_offs": res["page_head_offs"].detach().clone(),
                        "page_bh": res["page_bh"].detach().clone(),
                        "page_size": int(res.get("page_size", 16)),
                        "page_max_slots": int(res.get("page_max_slots", 32)),
                        "page_min_slots": int(res.get("page_min_slots", 4)),
                        "adaptive_pages": bool(res.get("adaptive_pages", False)),
                        "page_hard_open": res["page_hard_open"].detach().clone(),
                    }
                    if "page_close_pos" in res:
                        snap["page_close_pos"] = res["page_close_pos"].detach().clone()
                    record_masks[kk] = snap
                return res

            _patch(_slot4, "l2_pack_pages_v4", _wrap_l2_pack)

            orig_hot = _slot4.l2_hot_read_v4
            hot_ctr = [0]

            def _wrap_hot(*args, **kwargs):
                kk = f"l2_hot:{hot_ctr[0]}"
                hot_ctr[0] += 1
                o_hot, voi, top_p = orig_hot(*args, **kwargs)
                if frozen_masks is not None and kk in frozen_masks:
                    f_voi, f_top = frozen_masks[kk]
                    return o_hot, f_voi, f_top
                if record_masks is not None:
                    record_masks[kk] = (voi.detach().clone(), top_p.detach().clone())
                return o_hot, voi, top_p

            _patch(_slot4, "l2_hot_read_v4", _wrap_hot)

            orig_ste = _lg_mod._symmetric_trapezoidal_ste
            ste_ctr = [0]

            def _wrap_ste(p, valid_mask, *args, **kwargs):
                kk = f"ste:{ste_ctr[0]}"
                ste_ctr[0] += 1
                if frozen_masks is not None and kk in frozen_masks:
                    w_f, r_f, mf_f, me_f, ps_f = frozen_masks[kk]
                    return w_f, r_f, mf_f, me_f, ps_f
                out_ste = orig_ste(p, valid_mask, *args, **kwargs)
                if record_masks is not None:
                    record_masks[kk] = tuple(t.detach().clone() for t in out_ste)
                return out_ste

            _patch(_lg_mod, "_symmetric_trapezoidal_ste", _wrap_ste)
            _patch(_lv4, "_symmetric_trapezoidal_ste", _wrap_ste)

    try:
        model(idx, targets=None, record_stats=False, **fwd_kwargs)
    except _StopAtHidden:
        pass
    finally:
        for obj, attr, orig in reversed(orig_fns):
            setattr(obj, attr, orig)

    return captured_h["h"], routing_info


def run_sleep_wings_hidden(
    model: "LoopOmniV4Model",
    x_seq: torch.Tensor,
    *,
    beta_sleep: float | None = None,
    max_sleep_steps: int | None = None,
    enable_l2_fetch_gate: bool | None = None,
    return_budget_and_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
    """蝶形双翼前向：`SleepPrelude(2L 双向) -> Core(doc_id=0, record_stats=False, beta_sleep) -> SleepCoda(2L 双向) -> norm_sleep`。"""
    beta_s = float(model.cfg.sleep_beta if beta_sleep is None else beta_sleep)
    R_sleep = int(model.cfg.sleep_max_steps if max_sleep_steps is None else max_sleep_steps)
    use_l2_fetch = model.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)

    out_p = model.forward_waking_prelude(x_seq, record_stats=False)
    e_sleep = out_p["e_anchor"].detach()
    eta_l1 = out_p["eta_l1"].detach()

    for sblk in model.sleep_prelude:
        e_sleep = sblk(e_sleep)

    if model.cfg.enable_raw_expand:
        raw_kv = F.linear(e_sleep.to(model.compute_dtype), model.w_raw_mqa.weight.to(model.compute_dtype))
        d_half = model.cfg.d_raw // 2
        k_raw_s = model.k_raw_norm(raw_kv[..., :d_half])
        v_raw_s = raw_kv[..., d_half:]
    else:
        k_raw_s, v_raw_s = None, None

    B, T, _ = e_sleep.shape
    dev = e_sleep.device
    doc_zero = torch.zeros((B, T), dtype=torch.int32, device=dev)
    reset_zero = torch.zeros((B, T), dtype=torch.bool, device=dev)
    if T > 0:
        reset_zero[:, 0] = True
    mod_zero = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    t_zero = torch.zeros((B, T), dtype=torch.float32, device=dev)

    log_bs = math.log(max(beta_s, 1e-6))
    lb_s = -model.w_beta_loop() * log_bs
    if not return_budget_and_stats:
        lb_s = lb_s.detach()
    tau_cold_s, tau_hot_s, tau_bw_s = model._resolve_geo_thresholds(
        eff_beta_cold=beta_s,
        beta_hot=beta_s,
        beta_bw=beta_s,
    )

    use_adaptive_l2 = bool(getattr(model.cfg, "enable_adaptive_l2_pages", True))
    core_res = model._run_core(
        e_sleep,
        eta_l1,
        k_raw=k_raw_s,
        v_raw=v_raw_s,
        doc_id=doc_zero,
        reset_mask=reset_zero,
        modality_id=mod_zero,
        t_phys=t_zero,
        dt_full=t_zero,
        use_slot_comp=model.cfg.enable_slot_compression,
        use_core_skip=model.cfg.enable_core_skip,
        use_raw_exp=model.cfg.enable_raw_expand,
        use_l2_fetch=use_l2_fetch,
        use_adaptive_l2=use_adaptive_l2,
        raw_group_size=model.raw_group_size,
        R_max=R_sleep,
        beta_compute=beta_s,
        beta_cold=beta_s,
        beta_hot=beta_s,
        beta_bw=beta_s,
        lb_tensor=lb_s,
        tau_cold_tensor=tau_cold_s,
        tau_hot_tensor=tau_hot_s,
        tau_bw_tensor=tau_bw_s,
        record_stats=False,
    )

    h_s = core_res["h_post_core"]
    for sblk in model.sleep_coda:
        h_s = sblk(h_s)
    h_sleep = model.norm_sleep(h_s)

    if not return_budget_and_stats:
        return h_sleep

    in_train_grad = bool(model.training and torch.is_grad_enabled())
    sleep_budget_loss = e_sleep.new_zeros((), dtype=torch.float32)
    if in_train_grad and model.cfg.enable_core_skip:
        sleep_budget_loss = sleep_budget_loss + core_res["loop_budget_acc"] / float(max(1, B * T))

    extra = {
        "sleep_budget_loss": sleep_budget_loss,
        "sleep_depth_mean": core_res["token_depth_policy"].detach().mean(),
        "sleep_steps_run": core_res["steps_run"],
    }
    return h_sleep, extra


def _compute_routing_hit_mass(
    model: "LoopOmniV4Model",
    group_map: dict[str, str],
    x1: torch.Tensor,
    eta_tot: torch.Tensor,
    routing_info: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """计算路由加权稀疏命中质量 `M_u`（可微版本与无梯度版本共用，保证前反向 100% 逐位一致）。"""
    dev = x1.device
    eta_flat = eta_tot.reshape(-1).float()
    N = eta_flat.numel()
    masses: dict[str, torch.Tensor] = {}

    if "wte.weight" in group_map:
        v_mass = torch.zeros(model.cfg.vocab_size, dtype=torch.float32, device=dev)
        v_mass = v_mass.scatter_add(0, x1.reshape(N), eta_flat)
        masses["wte.weight"] = v_mass

    for bname, calls in routing_info["moe"].items():
        p_key = f"{bname}.moe.w_gate"
        if p_key not in group_map:
            continue
        n_e = model.get_parameter(p_key).shape[0]
        e_mass = torch.zeros(n_e, dtype=torch.float32, device=dev)
        for top_i, top_g in calls:
            wt = (top_g * eta_flat.unsqueeze(-1)) if (top_i.shape[0] == N) else (top_g * eta_flat.mean())
            e_mass = e_mass.scatter_add(0, top_i.reshape(-1), wt.reshape(-1))
        for suf in ("w_gate", "w_up", "w_down"):
            k_full = f"{bname}.moe.{suf}"
            if k_full in group_map:
                masses[k_full] = e_mass

    if routing_info["pkm"] and model.dyn_pkm is not None and "dyn_pkm.values.weight" in group_map:
        n_slots = model.dyn_pkm.values.weight.shape[0]
        s_mass = torch.zeros(n_slots, dtype=torch.float32, device=dev)
        for c_slots, w_pkm in routing_info["pkm"]:
            wt = (w_pkm * eta_flat.unsqueeze(-1)) if (c_slots.shape[0] == N) else (w_pkm * eta_flat.mean())
            s_mass = s_mass.scatter_add(0, c_slots.reshape(-1), wt.reshape(-1))
        masses["dyn_pkm.values.weight"] = s_mass

    return masses


def chunked_kl_scalar(
    h_base: torch.Tensor,
    h_live: torch.Tensor,
    w_base: torch.Tensor,
    w_live: torch.Tensor,
    *,
    ce_chunk: int = 512,
) -> float:
    """分块计算精确标量均值 `KL(softmax(h_base W_base^T) || softmax(h_live W_live^T))`（零 `[B,T,V]` 整张量分配）。"""
    d = h_live.shape[-1]
    hb = h_base.reshape(-1, d).float()
    hl = h_live.reshape(-1, d).float()
    wb = w_base.float()
    wl = w_live.float()
    N = hb.shape[0]
    kl_sum = 0.0
    for s in range(0, N, max(1, int(ce_chunk))):
        e = min(N, s + int(ce_chunk))
        lpb = F.log_softmax(hb[s:e] @ wb.T, dim=-1)
        pb = lpb.exp()
        lpl = F.log_softmax(hl[s:e] @ wl.T, dim=-1)
        kl_sum += float((pb * (lpb - lpl)).sum(dim=-1).sum().item())
    return kl_sum / float(max(1, N))


def sleep_consolidate_step(
    model: "LoopOmniV4Model",
    x1: torch.Tensor,
    y1: torch.Tensor,
    delta: dict[str, torch.Tensor] | None = None,
    *,
    x_anchor: torch.Tensor | None = None,
    beta_sleep: float | None = None,
    max_sleep_steps: int | None = None,
    n_inner_steps: int = 1,
    anchor_weight: float | None = None,
    ce_chunk: int | None = None,
    record_jvp_masks: bool = False,
    x1_full_for_teacher: torch.Tensor | None = None,
    delta_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """零 OOM 6 功能组全网睡眠巩固一步（全程不触碰、不清零清醒主干 `.grad`）。

    返回 `(new_delta, sleep_info, cache)`；其中 `cache` 供 `sleep_meta_backward` 做精确隐态 JVP 元反向。
    """
    group_map = sleep_waking_group_map(model)
    waking_names = list(group_map.keys())
    waking_params = [model.get_parameter(n) for n in waking_names]
    scales = {n: mup_fanin_scale(p) for n, p in zip(waking_names, waking_params)}
    lm_name, lm_param = _output_lm_param(model)

    anc_w = float(model.cfg.sleep_anchor_weight if anchor_weight is None else anchor_weight)
    chunk_sz = int(model.cfg.sleep_ce_chunk if ce_chunk is None else ce_chunk)
    out_dt = delta_dtype if delta_dtype is not None else (
        next(iter(delta.values())).dtype if delta else torch.float32
    )
    if delta is None:
        cur_delta = zero_sleep_delta(model, device=x1.device, dtype=out_dt)
    else:
        cur_delta = {n: delta[n].detach().to(device=x1.device, dtype=out_dt).clone() for n in waking_names}

    was_tr = model.training
    model.eval()
    last_cache: dict[str, Any] = {}
    sleep_info: dict[str, Any] = {}

    try:
        h_base_anc: torch.Tensor | None = None
        w_base_lm: torch.Tensor | None = None
        if x_anchor is not None and anc_w > 0.0:
            with torch.no_grad():
                h_base_anc, _ = forward_waking_hidden_v4(model, x_anchor)
                h_base_anc = h_base_anc.detach().float()
                w_base_lm = lm_param.detach().float().clone()

        for _ in range(max(1, int(n_inner_steps))):
            jvp_masks: dict[str, Any] | None = {} if record_jvp_masks else None
            jvp_masks_anc: dict[str, Any] | None = {} if (record_jvp_masks and h_base_anc is not None) else None

            # 1. 睡眠教师前向（无梯度，读取完整经历序列）
            with torch.no_grad(), apply_sleep_delta_inplace(model, cur_delta, scale=1.0):
                h_wake_ref, _ = forward_waking_hidden_v4(model, x1)
                h_wake_ref = h_wake_ref.detach().float()
                t_in = x1 if x1_full_for_teacher is None else x1_full_for_teacher
                h_sleep_full = run_sleep_wings_hidden(
                    model, t_in, beta_sleep=beta_sleep, max_sleep_steps=max_sleep_steps,
                    return_budget_and_stats=False,
                )
                assert isinstance(h_sleep_full, torch.Tensor)
                h_sleep_t = h_sleep_full[:, :x1.shape[1], :]
                tout = evaluate_sleep_head(model, h_sleep_t, h_wake_ref)
                eta_obs = tout["eta_obs"]
                eta_dis = tout["eta_distill"]
                w_obs = eta_obs / (1.0 + eta_obs.sum())
                w_dis = eta_dis / (1.0 + eta_dis.sum())
                eta_tot = eta_obs + eta_dis
                s_chunk = eta_tot.sum() / (1.0 + eta_tot.sum())
                h_teach = tout["h_teach"].detach()
                alpha_m = tout["alpha_m"].detach()
                gamma_m = tout["gamma_m"].detach()

            # 2. 清醒学生隐态前向 + 分块 C=512 解析 Softmax 反向（纯 autograd.grad，零 .grad 污染！）
            with torch.enable_grad(), apply_sleep_delta_inplace(model, cur_delta, scale=1.0):
                h_wake, routing_info = forward_waking_hidden_v4(
                    model, x1, capture_routing=True, record_masks=jvp_masks,
                )
                B, T, d = h_wake.shape
                N = B * T
                w_lm_live = lm_param.detach().float()
                h_flat = h_wake.detach().float().reshape(N, d)
                ht_flat = h_teach.reshape(N, d).float()
                y_flat = y1.reshape(N)
                wo_flat = w_obs.reshape(N)
                wd_flat = w_dis.reshape(N)

                grad_h_flat = torch.zeros_like(h_flat)
                grad_w_lm = torch.zeros_like(w_lm_live)
                with torch.no_grad():
                    for s in range(0, N, max(1, chunk_sz)):
                        e = min(N, s + chunk_sz)
                        hc = h_flat[s:e]
                        pc = F.softmax(hc @ w_lm_live.T, dim=-1)
                        qc = F.softmax(ht_flat[s:e] @ w_lm_live.T, dim=-1)
                        y_s = y_flat[s:e]
                        valid = y_s >= 0
                        y_safe = y_s.clamp_min(0).to(torch.long)
                        woc = wo_flat[s:e].unsqueeze(-1)
                        woc_eff = torch.where(valid.unsqueeze(-1), woc, woc.new_zeros(()))
                        wdc = wd_flat[s:e].unsqueeze(-1)
                        gz = (woc_eff + wdc) * pc - wdc * qc
                        gz.scatter_add_(1, y_safe.unsqueeze(-1), -woc_eff)
                        grad_h_flat[s:e] = gz @ w_lm_live
                        grad_w_lm.addmm_(gz.T, hc)

                req_idx = [i for i, p in enumerate(waking_params) if p.requires_grad]
                req_params = [waking_params[i] for i in req_idx]
                g_map: dict[str, torch.Tensor] = {
                    n: torch.zeros_like(p, dtype=torch.float32) for n, p in zip(waking_names, waking_params)
                }
                if req_params:
                    g_wake = torch.autograd.grad(
                        h_wake,
                        req_params,
                        grad_outputs=grad_h_flat.to(dtype=h_wake.dtype).view(B, T, d),
                        allow_unused=True,
                    )
                    for idx_i, g_val in zip(req_idx, g_wake):
                        if g_val is not None:
                            g_map[waking_names[idx_i]].add_(g_val.detach().float())
                if lm_name in g_map:
                    g_map[lm_name].add_(grad_w_lm)

                # 3. 分块锚定 KL 反向（同样零 [B,T,V] 分配、零 .grad 污染！）
                if h_base_anc is not None and w_base_lm is not None and float(s_chunk.item()) > 0.0:
                    assert x_anchor is not None
                    h_anc_live, _ = forward_waking_hidden_v4(model, x_anchor, record_masks=jvp_masks_anc)
                    Na = h_anc_live.shape[0] * h_anc_live.shape[1]
                    ha_b = h_base_anc.reshape(Na, d)
                    ha_l = h_anc_live.detach().float().reshape(Na, d)
                    grad_ha = torch.zeros_like(ha_l)
                    grad_w_anc = torch.zeros_like(w_lm_live)
                    anc_coef = float(anc_w * s_chunk.item()) / float(max(1, Na))
                    with torch.no_grad():
                        for s in range(0, Na, max(1, chunk_sz)):
                            e = min(Na, s + chunk_sz)
                            pb = F.softmax(ha_b[s:e] @ w_base_lm.T, dim=-1)
                            pl = F.softmax(ha_l[s:e] @ w_lm_live.T, dim=-1)
                            gza = (pl - pb) * anc_coef
                            grad_ha[s:e] = gza @ w_lm_live
                            grad_w_anc.addmm_(gza.T, ha_l[s:e])
                    if req_params:
                        g_anc = torch.autograd.grad(
                            h_anc_live,
                            req_params,
                            grad_outputs=grad_ha.to(dtype=h_anc_live.dtype).view_as(h_anc_live),
                            allow_unused=True,
                        )
                        for idx_i, g_val in zip(req_idx, g_anc):
                            if g_val is not None:
                                g_map[waking_names[idx_i]].add_(g_val.detach().float())
                    if lm_name in g_map:
                        g_map[lm_name].add_(grad_w_anc)

            # 4. 路由加权稀疏命中质量 M_u / (1 + M_u) + μP 1/fan_in 增量更新
            with torch.no_grad():
                unit_masses = _compute_routing_hit_mass(model, group_map, x1, eta_tot, routing_info)
                prev_delta = cur_delta
                new_delta: dict[str, torch.Tensor] = {}
                for n in waking_names:
                    mi = SLEEP_GROUP_TO_IDX[group_map[n]]
                    am = alpha_m[mi]
                    gm = gamma_m[mi]
                    pd_f = prev_delta[n].float()
                    if n in unit_masses:
                        mu = unit_masses[n]
                        s_p = (mu / (1.0 + mu)).view(-1, *([1] * (pd_f.ndim - 1)))
                    else:
                        s_p = s_chunk
                    upd = (1.0 - gm * s_p) * pd_f - am * scales[n] * g_map[n]
                    new_delta[n] = upd.to(dtype=out_dt)
                cur_delta = new_delta

                last_cache = {
                    "group_map": group_map,
                    "waking_names": waking_names,
                    "scales": scales,
                    "prev_delta": prev_delta,
                    "g_map": g_map,
                    "h_wake_ref": h_wake_ref,
                    "routing_info": routing_info,
                    "tout_det": tout,
                    "jvp_masks": jvp_masks,
                    "jvp_masks_anc": jvp_masks_anc,
                    "h_base_anc": h_base_anc,
                    "w_base_lm": w_base_lm,
                    "x_anchor": x_anchor,
                    "x1_full_for_teacher": x1_full_for_teacher,
                    "anchor_weight": anc_w,
                    "ce_chunk": chunk_sz,
                }

                phi_sq = sum(float(p.detach().float().pow(2).sum().item()) for p in waking_params)
                del_sq = sum(float(cur_delta[n].detach().float().pow(2).sum().item()) for n in waking_names)
                sleep_info = {
                    "sleep_eta_obs_mean": float(eta_obs.mean().item()),
                    "sleep_eta_obs_zero_frac": float((eta_obs <= 0.0).float().mean().item()),
                    "sleep_eta_distill_mean": float(eta_dis.mean().item()),
                    "sleep_s_chunk": float(s_chunk.item()),
                    "sleep_delta_rel_norm": math.sqrt(del_sq) / max(math.sqrt(phi_sq), 1e-8),
                    "sleep_alpha_m": {g: float(alpha_m[i].item()) for i, g in enumerate(SLEEP_FUNC_GROUPS)},
                    "sleep_gamma_m": {g: float(gamma_m[i].item()) for i, g in enumerate(SLEEP_FUNC_GROUPS)},
                    "sleep_w_teach_norm": float(model.sleep_w_teach.weight.detach().float().norm().item()),
                }
    finally:
        model.train(was_tr)
    return cur_delta, sleep_info, last_cache


def sleep_meta_backward(
    model: "LoopOmniV4Model",
    x1: torch.Tensor,
    y1: torch.Tensor,
    u_map: dict[str, torch.Tensor],
    cache: dict[str, Any],
    *,
    beta_sleep: float | None = None,
    max_sleep_steps: int | None = None,
    jvp_eps: float | None = None,
    include_sleep_budget: bool = True,
    budget_grad_scale: float = 1.0,
) -> dict[str, Any]:
    """零 OOM 隐态 Clairaut-Swap JVP 元反向：将外层梯度精确反传至睡眠双翼与 5 个控制头。

    特性：
      - 2 遍原位 FP32 冻结掩码隐态探针（免拷贝整网参数，0 离散边界跳变）；
      - 精确乘积法则 `dz = dh @ W_lm^T + h_mid @ V_lm^T` 与精确 `L_anchor` 标量 Clairaut 项；
      - 通过 `torch.autograd.grad` 仅向睡眠参数累加 `.grad`（不覆盖清醒 Core 已有梯度）；
      - 训练态可选同时反传睡眠 `sleep_budget_loss` 至 STE 硬件预算控制器。
    """
    group_map: dict[str, str] = cache["group_map"]
    waking_names: list[str] = cache["waking_names"]
    scales: dict[str, float] = cache["scales"]
    prev_delta: dict[str, torch.Tensor] = cache["prev_delta"]
    g_map: dict[str, torch.Tensor] = cache["g_map"]
    alpha_m_det: torch.Tensor = cache["tout_det"]["alpha_m"]
    jvp_masks = cache["jvp_masks"]
    jvp_masks_anc = cache.get("jvp_masks_anc")
    h_base_anc: torch.Tensor | None = cache["h_base_anc"]
    w_base_lm: torch.Tensor | None = cache["w_base_lm"]
    x_anchor: torch.Tensor | None = cache["x_anchor"]
    anc_w = float(cache["anchor_weight"])
    chunk_sz = int(cache["ce_chunk"])
    eps = float(model.cfg.sleep_jvp_eps if jvp_eps is None else jvp_eps)
    lm_name, lm_param = _output_lm_param(model)

    v_sq = 0.0
    for n in waking_names:
        c = float(alpha_m_det[SLEEP_GROUP_TO_IDX[group_map[n]]].item()) * scales[n]
        v_sq += (c * c) * float(u_map[n].float().pow(2).sum().item())
    v_norm = math.sqrt(v_sq)

    orig_dt = model.compute_dtype
    was_tr = model.training

    # 1. 两遍原位 FP32 冻结掩码隐态探针 at `theta_0 + prev_delta +/- h * v`
    c_anc = 0.0
    if v_norm > 1e-12:
        h_step = eps / v_norm
        c_by_name: dict[str, float] = {
            n: float(alpha_m_det[SLEEP_GROUP_TO_IDX[group_map[n]]].item()) * scales[n]
            for n in waking_names
        }
        delta_applied: dict[str, float] = {}
        u_applied: dict[str, float] = {}
        model.eval()
        try:
            with torch.no_grad():
                model.compute_dtype = torch.float32
                for n in waking_names:
                    p = model.get_parameter(n)
                    d_src = prev_delta[n] if prev_delta[n].device == p.device else prev_delta[n].to(device=p.device)
                    p.data.add_(d_src, alpha=1.0)
                    delta_applied[n] = 1.0
                    c = c_by_name[n]
                    u_src = u_map[n] if u_map[n].device == p.device else u_map[n].to(device=p.device)
                    p.data.add_(u_src, alpha=h_step * c)
                    u_applied[n] = 1.0
                model.refresh_bf16_shadows()

                h_plus, _ = forward_waking_hidden_v4(model, x1, frozen_masks=jvp_masks)
                h_plus = h_plus.float()
                l_anc_plus = 0.0
                if h_base_anc is not None and w_base_lm is not None and x_anchor is not None:
                    ha_p, _ = forward_waking_hidden_v4(model, x_anchor, frozen_masks=jvp_masks_anc)
                    l_anc_plus = chunked_kl_scalar(h_base_anc, ha_p, w_base_lm, lm_param, ce_chunk=chunk_sz)

                for n in waking_names:
                    p = model.get_parameter(n)
                    c = c_by_name[n]
                    u_src = u_map[n] if u_map[n].device == p.device else u_map[n].to(device=p.device)
                    p.data.add_(u_src, alpha=-2.0 * h_step * c)
                    u_applied[n] = -1.0
                model.refresh_bf16_shadows()

                h_minus, _ = forward_waking_hidden_v4(model, x1, frozen_masks=jvp_masks)
                h_minus = h_minus.float()
                l_anc_minus = 0.0
                if h_base_anc is not None and w_base_lm is not None and x_anchor is not None:
                    ha_m, _ = forward_waking_hidden_v4(model, x_anchor, frozen_masks=jvp_masks_anc)
                    l_anc_minus = chunked_kl_scalar(h_base_anc, ha_m, w_base_lm, lm_param, ce_chunk=chunk_sz)

                dh = (h_plus - h_minus) / (2.0 * h_step)
                h_mid = 0.5 * (h_plus + h_minus)
                c_anc = (l_anc_plus - l_anc_minus) / (2.0 * h_step)
        finally:
            with torch.no_grad():
                for n in waking_names:
                    u_s = u_applied.get(n, 0.0)
                    d_s = delta_applied.get(n, 0.0)
                    if u_s != 0.0 or d_s != 0.0:
                        p = model.get_parameter(n)
                        if u_s != 0.0:
                            c = c_by_name[n]
                            u_src = u_map[n] if u_map[n].device == p.device else u_map[n].to(device=p.device)
                            p.data.add_(u_src, alpha=-u_s * h_step * c)
                        if d_s != 0.0:
                            d_src = prev_delta[n] if prev_delta[n].device == p.device else prev_delta[n].to(device=p.device)
                            p.data.add_(d_src, alpha=-d_s)
                model.compute_dtype = orig_dt
                model.train(was_tr)
                model.refresh_bf16_shadows()
    else:
        dh = torch.zeros_like(cache["h_wake_ref"])
        h_mid = cache["h_wake_ref"]

    # 2. 可微睡眠双翼前向 + 分块 C=512 解析 Clairaut-Swap 反向
    if was_tr:
        model.train()
    else:
        model.eval()

    sleep_budget_loss = x1.new_zeros((), dtype=torch.float32)
    sleep_wings_extra: dict[str, Any] = {}
    with apply_sleep_delta_inplace(model, prev_delta, scale=1.0):
        t_in = x1 if cache["x1_full_for_teacher"] is None else cache["x1_full_for_teacher"]
        want_budget = bool(include_sleep_budget and was_tr and torch.is_grad_enabled())
        sw_out = run_sleep_wings_hidden(
            model,
            t_in,
            beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps,
            return_budget_and_stats=want_budget,
        )
        if want_budget:
            assert isinstance(sw_out, tuple)
            h_sleep_full, sleep_wings_extra = sw_out
            sleep_budget_loss = sleep_wings_extra["sleep_budget_loss"]
        else:
            assert isinstance(sw_out, torch.Tensor)
            h_sleep_full = sw_out

        h_sleep_t = h_sleep_full[:, :x1.shape[1], :]
        sout = evaluate_sleep_head(model, h_sleep_t, cache["h_wake_ref"])

        eo = sout["eta_obs"]
        ed = sout["eta_distill"]
        wo = eo / (1.0 + eo.sum())
        wd = ed / (1.0 + ed.sum())
        eta_tot = eo + ed
        sc_live = eta_tot.sum() / (1.0 + eta_tot.sum())

        # (a) 直接一阶项（alpha_m, gamma_m, 及精确路由加权稀疏衰减 s_p(eta)）
        diff_masses = _compute_routing_hit_mass(model, group_map, x1, eta_tot, cache["routing_info"])
        j_direct = torch.zeros((), device=x1.device, dtype=torch.float32)
        for n in waking_names:
            mi = SLEEP_GROUP_TO_IDX[group_map[n]]
            am_l = sout["alpha_m"][mi]
            gm_l = sout["gamma_m"][mi]
            u_f = u_map[n].float()
            pd_f = prev_delta[n].float()
            if n in diff_masses:
                mu = diff_masses[n]
                sp_l = mu / (1.0 + mu)
                u_dot_d = (u_f * pd_f).flatten(1).sum(dim=1)
                j_direct = j_direct - gm_l * (sp_l * u_dot_d).sum() - am_l * scales[n] * (u_f * g_map[n]).sum()
            else:
                j_direct = j_direct - gm_l * sc_live * (u_f * pd_f).sum() - am_l * scales[n] * (u_f * g_map[n]).sum()

        # (b) 精确 L_anchor 标量 Clairaut 项
        j_anc = -anc_w * sc_live * float(c_anc)

        # (c) 分块 C=512 精确隐态 JVP Clairaut 项（wo, wd, h_teach；temp == 1.0）
        B, T, d = dh.shape
        N = B * T
        w_lm_live = lm_param.detach().float()
        c_lm = float(alpha_m_det[SLEEP_GROUP_TO_IDX["embed"]].item()) * scales[lm_name]
        v_lm = (c_lm * u_map[lm_name]).float()
        dh_flat = dh.reshape(N, d)
        hmid_flat = h_mid.reshape(N, d)
        href_flat = cache["h_wake_ref"].reshape(N, d).float()
        ht_live = sout["h_teach"]
        ht_det = ht_live.detach().reshape(N, d).float()
        wd_det = wd.detach().reshape(N)
        y_flat = y1.reshape(N)

        c_obs_all = torch.empty(N, dtype=torch.float32, device=x1.device)
        c_dis_all = torch.empty(N, dtype=torch.float32, device=x1.device)
        grad_ht_flat = torch.zeros(N, d, dtype=torch.float32, device=x1.device)

        with torch.no_grad():
            for s in range(0, N, max(1, chunk_sz)):
                e = min(N, s + chunk_sz)
                dz_c = dh_flat[s:e] @ w_lm_live.T + hmid_flat[s:e] @ v_lm.T
                p1_c = F.softmax(href_flat[s:e] @ w_lm_live.T, dim=-1)
                q_c = F.softmax(ht_det[s:e] @ w_lm_live.T, dim=-1)
                dz_dot_p1 = (dz_c * p1_c).sum(dim=-1)
                y_s = y_flat[s:e]
                valid = y_s >= 0
                y_safe = y_s.clamp_min(0).to(torch.long)
                dz_at_y1 = dz_c.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1)
                dz_dot_q = (dz_c * q_c).sum(dim=-1)
                c_obs_all[s:e] = torch.where(valid, dz_dot_p1 - dz_at_y1, dz_dot_p1.new_zeros(()))
                c_dis_all[s:e] = dz_dot_p1 - dz_dot_q
                g_zt = wd_det[s:e].unsqueeze(-1) * q_c * (dz_c - dz_dot_q.unsqueeze(-1))
                grad_ht_flat[s:e] = g_zt @ w_lm_live

        j_eta_jvp = -(wo.reshape(N) * c_obs_all + wd.reshape(N) * c_dis_all).sum()
        j_ht_surr = (ht_live.reshape(N, d) * grad_ht_flat).sum()
        j_total = j_direct + j_anc + j_eta_jvp + j_ht_surr

        has_budget_grad = bool(
            want_budget and isinstance(sleep_budget_loss, torch.Tensor) and sleep_budget_loss.requires_grad
        )
        sleep_ps = sleep_trainable_parameters(model)
        if sleep_ps:
            s_grads = torch.autograd.grad(j_total, sleep_ps, allow_unused=True, retain_graph=has_budget_grad)
            for p, g in zip(sleep_ps, s_grads):
                if g is not None:
                    g_det = g.detach().to(dtype=p.dtype)
                    if p.grad is None:
                        p.grad = g_det.clone()
                    else:
                        p.grad.add_(g_det)

        if has_budget_grad:
            budget_ps = _sleep_budget_controller_parameters(model)
            if budget_ps:
                b_grads = torch.autograd.grad(
                    float(budget_grad_scale) * sleep_budget_loss,
                    budget_ps,
                    allow_unused=True,
                )
                for p, g in zip(budget_ps, b_grads):
                    if g is not None:
                        g_det = g.detach().to(dtype=p.dtype)
                        if p.grad is None:
                            p.grad = g_det.clone()
                        else:
                            p.grad.add_(g_det)

    return {
        "j_direct": float(j_direct.detach().item()),
        "j_anc": float(j_anc.detach().item()),
        "j_eta_jvp": float(j_eta_jvp.detach().item()),
        "dh_rms": float(dh.pow(2).mean().sqrt().item()),
        "c_anc": float(c_anc),
        "sleep_budget_loss": float(sleep_budget_loss.detach().item()),
        **({k: v for k, v in sleep_wings_extra.items() if k != "sleep_budget_loss"}),
    }


def phase3_meta_sleep_step(
    model: "LoopOmniV4Model",
    x1: torch.Tensor,
    y1: torch.Tensor,
    x2: torch.Tensor,
    y2: torch.Tensor,
    *,
    sleep_delta: dict[str, torch.Tensor] | None = None,
    x_anchor: torch.Tensor | None = None,
    x_old: torch.Tensor | None = None,
    y_old: torch.Tensor | None = None,
    old_weight: float = 0.8,
    backward_seg1: bool = True,
    backward_seg2_waking: bool = True,
    grad_scale: float | None = None,
    beta_sleep: float | None = None,
    max_sleep_steps: int | None = None,
    n_inner_steps: int = 1,
    anchor_weight: float | None = None,
    ce_chunk: int | None = None,
    jvp_eps: float | None = None,
    include_sleep_budget: bool = True,
    record_stats_seg1: bool = True,
    record_stats_seg2: bool = False,
    x1_full_for_teacher: torch.Tensor | None = None,
    **fwd_kwargs: Any,
) -> dict[str, Any]:
    """Phase 3A 完整端到端全网睡眠元训练一步（零 OOM、不破坏梯度累积与 DDP）。

    流程：
      1. 段 1 清醒前向得 `loss1`（若 `backward_seg1=True` 立即释放段 1 激活）；
      2. 6 功能组全网睡眠巩固得 `new_delta`（分块 C=512 反向 + `uint16` 锚定 KL，零 `.grad` 污染）；
      3. 原位施加 `new_delta` 评估段 2（+ 可选 `x_old, y_old` 防遗忘）得外层梯度 `u_map`；
      4. 调用 `sleep_meta_backward` 跑 2 遍 FP32 冻结掩码隐态 JVP 将元梯度精确写入睡眠双翼与 5 头（+ `sleep_budget_loss`）。
    """
    if sleep_delta is not None and not backward_seg1 and torch.is_grad_enabled():
        raise ValueError(
            "当传入非空 sleep_delta 且开启梯度时，phase3_meta_sleep_step 需要 backward_seg1=True；"
            "若需延迟反向，请在外部使用 `with model.apply_sleep_delta(sleep_delta):` 包裹前向与 backward()。"
        )
    with apply_sleep_delta_inplace(model, sleep_delta, scale=1.0):
        _, loss1 = model(
            x1,
            y1,
            grad_scale=grad_scale,
            record_stats=record_stats_seg1,
            **fwd_kwargs,
        )
        assert loss1 is not None
        if backward_seg1 and loss1.requires_grad:
            loss1.backward()

    new_delta, sleep_info, cache = sleep_consolidate_step(
        model,
        x1,
        y1,
        sleep_delta,
        x_anchor=x_anchor,
        beta_sleep=beta_sleep,
        max_sleep_steps=max_sleep_steps,
        n_inner_steps=n_inner_steps,
        anchor_weight=anchor_weight,
        ce_chunk=ce_chunk,
        record_jvp_masks=torch.is_grad_enabled(),
        x1_full_for_teacher=x1_full_for_teacher,
    )

    waking_names: list[str] = cache["waking_names"]
    waking_params = [model.get_parameter(n) for n in waking_names]
    with apply_sleep_delta_inplace(model, new_delta, scale=1.0):
        _, loss2 = model(
            x2,
            y2,
            grad_scale=grad_scale,
            record_stats=record_stats_seg2,
            **fwd_kwargs,
        )
        assert loss2 is not None
        outer_loss = loss2
        if x_old is not None and y_old is not None and float(old_weight) > 0.0:
            _, loss_old = model(
                x_old,
                y_old,
                grad_scale=grad_scale,
                record_stats=False,
                **fwd_kwargs,
            )
            assert loss_old is not None
            outer_loss = outer_loss + float(old_weight) * loss_old

        jvp_info: dict[str, Any] = {}
        if torch.is_grad_enabled() and outer_loss.requires_grad:
            req_idx = [i for i, p in enumerate(waking_params) if p.requires_grad]
            req_params = [waking_params[i] for i in req_idx]
            u_map: dict[str, torch.Tensor] = {
                n: torch.zeros_like(p, dtype=torch.float32) for n, p in zip(waking_names, waking_params)
            }
            if req_params:
                u_tuple = torch.autograd.grad(outer_loss, req_params, allow_unused=True)
                for idx_i, u_val in zip(req_idx, u_tuple):
                    if u_val is not None:
                        u_map[waking_names[idx_i]] = u_val.detach().float()
                        if backward_seg2_waking:
                            p_w = waking_params[idx_i]
                            u_cast = u_val.detach().to(dtype=p_w.dtype)
                            if p_w.grad is None:
                                p_w.grad = u_cast.clone()
                            else:
                                p_w.grad.add_(u_cast)

    if torch.is_grad_enabled() and outer_loss.requires_grad:
        b_scale = 1.0 if grad_scale is None else float(grad_scale)
        jvp_info = sleep_meta_backward(
            model,
            x1,
            y1,
            u_map,
            cache,
            beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps,
            jvp_eps=jvp_eps,
            include_sleep_budget=include_sleep_budget,
            budget_grad_scale=b_scale,
        )

    sleep_info.update(jvp_info)
    return {
        "loss1": loss1.detach() if backward_seg1 else loss1,
        "loss2": outer_loss.detach(),
        "sleep_delta": new_delta,
        "sleep_info": sleep_info,
    }


__all__ = [
    "SLEEP_FUNC_GROUPS",
    "SLEEP_GROUP_TO_IDX",
    "SleepTransformerBlock",
    "_apply_1d_rope",
    "apply_sleep_delta_inplace",
    "chunked_kl_scalar",
    "classify_sleep_param_6grp",
    "evaluate_sleep_head",
    "forward_waking_hidden_v4",
    "merge_sleep_delta_into_weights_",
    "mup_fanin_scale",
    "phase3_meta_sleep_step",
    "run_sleep_wings_hidden",
    "sleep_consolidate_step",
    "sleep_meta_backward",
    "sleep_trainable_parameters",
    "sleep_waking_group_map",
    "zero_sleep_delta",
]
