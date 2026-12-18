# -*- coding: utf-8 -*-
r"""Loop-Omni v0.2.0 极简纯核（Arm 7b）模型族实现。

核心基座（严格对齐 11 组 GPU 实证消融与三路审查结论）：
1. 三明治拓扑 `(P, C, D)` + `3:1 KDA : MLA` 混合架构（Prelude 与 Coda 一次前向，
   Prelude 出口强制 `prelude_norm`，Core 为时间齐次无步索引循环）；
   固定交替 RoPE/NoPE：Core 含 >= 2 层 MLA（如 `(4,8,4)`）按全局 MLA 序偶 RoPE 奇 NoPE，
   50M `(4,4,4)` 保持 `L3/L7 RoPE, L11 NoPE`（确保 Core 保有 RoPE）；
2. **KDA（Key-Delta Attention）**：1D `(H * d_h,)` 多尺度对数间距初始化 `a_bias`、
   NVRTC 融合 `k=4` C3 因果 `dwconv + SiLU`、FP32 `L2-norm`、NVRTC CUDA C++ 递归核；
3. **纯净 MLA + `Post-SDPA Gate`（C4 硬红线）**：
   无 post-$W_Q$/post-$W_{UK}$ Norm（仅留 `PreAttnNorm` + `kv_norm` + `kr_norm`），
   纯净 `H` 头潜空间吸收态 SDPA + C3 文档块对角因果掩码 + `w_gate` 输出门控；
   `MuonClip` 保留为扩展保险丝，默认 `muon_clip_tau=0.0` 时热路径零 `O(T²)` 物化；
4. **极简双稳态循环核心（收缩锚点 + `InfiLoop`）**：
   每轮 Core 入口执行收缩锚点 `h_in = 0.5 * (h + e_anchor)`（同步收缩平行与正交工作区，
   将 `||h⊥|| / ||e||` 锁定有界不动点，消除深外推漂移）；
   出口执行 `InfiLoop`（硬锁 $D_0 \equiv 0 \Rightarrow \gamma_1 \equiv 1$、零初无偏置打分器
   `infi_scorer` + `2.0 * tanh(raw / 2.0)` 软上限）；
5. **单相 `IsoExp` MoE + 零参软地板 `delta_h` 路由**：
   1 共享 SwiGLU + `N_r` 路由 SwiGLU（DeepSeek-V3 `sigmoid(logits) + bias`），
   Prelude/Core/Coda 统一 1D `expert_bias[N_r]`，`update_bias()` 仅在 `tot >= 4 * N_r` 时
   无分支更新（去均值 + 对称钳位）；Core 路由拼接零参软地板归一化 `delta_h`（收敛期平滑归零）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .common import pick_compute_dtype, pick_device
from .config import DEFAULT_LOOP_OMNI_PARAMS
from .fp8 import fp8_linear
from .fused_ops_nvrtc import (
    fused_anchor_orth_decay_nvrtc,
    fused_anchor_rmsnorm,
    fused_causal_dwconv_k4_silu,
    fused_cross_entropy_linear,
    fused_infiloop_post_core_nvrtc,
    fused_soft_floor_norm_nvrtc,
)
from .kda_nvrtc import (
    kda_out_gate_nvrtc,
    kda_prep_qkvab_nvrtc,
    kda_recurrence,
)
from .model import (
    GPT,
    Linear,
    apply_rotary,
    build_rotary,
    chunked_cross_entropy,
)
from .moe_nvrtc import (
    ensure_moe_bf16_shadows,
    expert_counts_and_offsets,
    fused_moe_dispatch_swiglu_nvrtc,
    fused_moe_router_topk_nvrtc,
    fused_shared_swiglu_nvrtc,
    fused_swiglu,
    grouped_swiglu_nvrtc,
    refresh_moe_bf16_shadows,
)
from .pkm_nvrtc import (
    pkm_center_l2norm_nvrtc,
    pkm_gather_swiglu_nvrtc,
    pkm_outnorm_gate_res_nvrtc,
    pkm_prep_input_nvrtc,
    pkm_route_2level_nvrtc,
)

# ---------------------------------------------------------------------------
# 配置（22 项白名单由纯 Python 模块 src.config 提供并导出，内部 4 项常量固定默认）
# ---------------------------------------------------------------------------

LOOP_OMNI_VERSION = "0.2.1"
_DELTA_H_SOFT_FLOOR_SQ = 0.05 ** 2
_VALID_CKPT_MODES = ("all", "kda", "deep3", "kda+deep3", "none")


@dataclass
class LoopOmniConfig:
    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    # 22 项可配置白名单（与 src.config.DEFAULT_LOOP_OMNI_PARAMS 严格对齐）
    prelude_layers: int = 4
    core_layers: int = 4
    coda_layers: int = 4
    loop_steps: int = 4
    loop_train_min: int = 0
    loop_train_max: int = 0
    loop_train_decay: float = 0.0
    mla_every: int = 4
    mla_dc: int = 128
    mla_rope_dim: int = 32
    moe_shared: int = 1
    moe_shared_dim: int = 256
    moe_routed_pc: int = 6
    moe_routed_core: int = 24
    moe_routed_dim: int = 256
    moe_topk: int = 2
    tie_embeddings: bool = True
    grad_checkpoint: bool = False
    muon_clip_tau: float = 0.0
    router_bias_lr: float = 0.002
    core_lr_scale: float = 0.5
    infi_beta: float = 0.9
    loop_train_peak: int = 0
    anchor_orth_decay: float = 0.0
    infi_unit_d1: bool = False
    moe_core_shared_dim: int = 0
    moe_core_routed_dim: int = 0
    moe_core_unnorm_gate: bool = False
    pkm_grid: int = 0
    pkm_val_dim: int = 384
    pkm_topk: int = 8
    pkm_bias_lr: float = 0.005
    # 内部固定常量（不在 JSON 配置白名单暴露）
    adamw_lr_scale: float = 0.125
    pkm_table_lr_scale: float = 5.0
    pkm_bias_clamp: float = 1.5
    adamw_eps: float = 1e-8
    bias_clamp: float = 2.0
    rope_base: float = 10000.0
    # 运行期注入的分词器 BOS ID
    bos_id: int | None = None

    @property
    def n_eff_layers(self) -> int:
        return self.prelude_layers + self.loop_steps * self.core_layers + self.coda_layers

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniConfig: n_embd / n_head 必须等于 head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: n_embd 与 head_dim 必须是 16 的倍数")
        if self.prelude_layers < 1 or self.core_layers < 1 or self.coda_layers < 1 or self.loop_steps < 1:
            raise ValueError("LoopOmniConfig: prelude / core / coda 层数与 loop_steps 必须均 >= 1")
        if self.loop_train_min < 0 or self.loop_train_max < 0:
            raise ValueError("LoopOmniConfig: loop_train_min 与 loop_train_max 必须 >= 0")
        if not (0.0 <= self.loop_train_decay < 1.0):
            raise ValueError("LoopOmniConfig: loop_train_decay 必须在 [0, 1) 范围内")
        if (self.loop_train_min > 0 or self.loop_train_max > 0) and not (
            1 <= self.loop_train_min <= self.loop_steps <= self.loop_train_max
        ):
            raise ValueError("LoopOmniConfig: 启用随机循环深度时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max")
        if self.loop_train_decay > 0.0 and not (
            1 <= self.loop_train_min <= self.loop_steps <= self.loop_train_max and self.loop_train_max > self.loop_train_min
        ):
            raise ValueError("LoopOmniConfig: 启用几何衰减分布时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max 且 max > min")
        if self.mla_every < 1 or self.mla_dc < 16 or self.mla_dc % 16 != 0:
            raise ValueError("LoopOmniConfig: mla_every >= 1 且 mla_dc 必须是 >= 16 的 16 倍数")
        if self.mla_rope_dim < 0 or self.mla_rope_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: mla_rope_dim 必须是 >= 0 的 16 倍数")
        if self.moe_shared < 0 or self.moe_topk < 1 or self.moe_routed_pc < self.moe_topk or self.moe_routed_core < self.moe_topk:
            raise ValueError("LoopOmniConfig: MoE 专家数或 topk 参数不合法")
        if self.moe_shared_dim < 16 or self.moe_shared_dim % 16 != 0 or self.moe_routed_dim < 16 or self.moe_routed_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: moe_shared_dim 与 moe_routed_dim 必须是 >= 16 的 16 倍数")
        if self.muon_clip_tau < 0.0 or self.router_bias_lr < 0.0:
            raise ValueError("LoopOmniConfig: muon_clip_tau 与 router_bias_lr 必须 >= 0")
        if not (0.0 < self.core_lr_scale <= 2.0) or not (0.0 < self.infi_beta <= 1.0):
            raise ValueError("LoopOmniConfig: core_lr_scale 须在 (0, 2]、infi_beta 须在 (0, 1]")
        if self.loop_train_peak < 0:
            raise ValueError("LoopOmniConfig: loop_train_peak 必须 >= 0")
        if self.loop_train_peak > 0 and not (
            self.loop_train_decay > 0.0 and self.loop_train_min <= self.loop_train_peak <= self.loop_train_max
        ):
            raise ValueError("LoopOmniConfig: 启用 loop_train_peak > 0 时须设 loop_train_decay > 0 且 min <= peak <= max")
        if not (0.0 <= self.anchor_orth_decay < 1.0):
            raise ValueError("LoopOmniConfig: anchor_orth_decay 必须在 [0, 1) 范围内")
        if self.moe_core_shared_dim != 0 and (self.moe_core_shared_dim < 16 or self.moe_core_shared_dim % 16 != 0):
            raise ValueError("LoopOmniConfig: moe_core_shared_dim 必须为 0 或 >= 16 的 16 倍数")
        if self.moe_core_routed_dim != 0 and (self.moe_core_routed_dim < 16 or self.moe_core_routed_dim % 16 != 0):
            raise ValueError("LoopOmniConfig: moe_core_routed_dim 必须为 0 或 >= 16 的 16 倍数")
        if self.pkm_grid < 0 or self.pkm_bias_lr < 0.0:
            raise ValueError("LoopOmniConfig: pkm_grid 与 pkm_bias_lr 必须 >= 0")
        if self.pkm_val_dim < 16 or self.pkm_val_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: pkm_val_dim 必须是 >= 16 的 16 倍数")
        if self.pkm_topk < 2 or self.pkm_topk % 2 != 0:
            raise ValueError("LoopOmniConfig: pkm_topk 必须是 >= 2 的偶数")
        if self.pkm_grid > 0 and (self.pkm_grid < 8 or self.pkm_topk > 2 * self.pkm_grid * self.pkm_grid):
            raise ValueError("LoopOmniConfig: 启用 DynPKM 时须满足 pkm_grid >= 8 且 pkm_topk <= 2 * pkm_grid^2")
        if (
            self.adamw_lr_scale <= 0.0
            or self.pkm_table_lr_scale <= 0.0
            or self.pkm_bias_clamp <= 0.0
            or self.adamw_eps <= 0.0
            or self.bias_clamp <= 0.0
            or self.rope_base <= 0.0
        ):
            raise ValueError("LoopOmniConfig: 内部固定超参必须 > 0")


# ---------------------------------------------------------------------------
# 基础构件：AnchorRMSNorm、C3 文档掩码 SDPA、软地板 delta_h、组矩阵乘 MoE
# ---------------------------------------------------------------------------

class AnchorRMSNorm(nn.Module):
    """锚定中心 RMSNorm：scale = init_scale + w（w 零初始化，免疫 WD 拉偏增益）。"""

    def __init__(self, dim: int, init_scale: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.init_scale = float(init_scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_anchor_rmsnorm(
            x,
            self.weight,
            eps=self.eps,
            init_scale=self.init_scale,
        )


def _soft_floor_delta_h(delta_h: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """零参软地板归一化：收敛期 delta_h 趋零时平滑归零、不放大噪声。"""
    out = fused_soft_floor_norm_nvrtc(delta_h, None, floor=_DELTA_H_SOFT_FLOOR_SQ)
    return out if out.dtype == target_dtype else out.to(dtype=target_dtype)


def _build_doc_causal_mask(
    reset_mask: torch.Tensor | None,
    *,
    causal_tril: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """构造 C3 文档块对角因果 bool 掩码 [B, 1, T, T]（True=允许注意，全程零 D2H 同步）。"""
    if reset_mask is None:
        return None
    _, T = reset_mask.shape
    if T <= 1:
        return None
    r = reset_mask.to(dtype=torch.bool)
    doc_id = r.to(dtype=torch.int32).cumsum(dim=1)        # [B, T]
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T, T]
    if (
        causal_tril is not None
        and causal_tril.device == reset_mask.device
        and causal_tril.size(0) >= T
        and causal_tril.size(1) >= T
    ):
        causal = causal_tril[:T, :T]
    else:
        causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=reset_mask.device))
    return (same_doc & causal).unsqueeze(1)                # [B, 1, T, T]


def _sdpa_call(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_mask: torch.Tensor | None,
    enable_gqa: bool,
) -> torch.Tensor:
    if attn_mask is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale, enable_gqa=enable_gqa)


def _causal_sdpa_rect(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """支持 GQA、QK/V 不等宽（d_c + d_r vs d_c）及 C3 文档块对角掩码的 SDPA。"""
    enable_gqa = q.size(1) != k.size(1)
    if not q.is_cuda:
        return _sdpa_call(q, k, v, scale, attn_mask, enable_gqa)

    d_qk, d_v = q.size(-1), v.size(-1)
    try_cudnn = (
        hasattr(SDPBackend, "CUDNN_ATTENTION")
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.size(-2) > 1
        and d_qk == d_v
        and d_qk <= 128
        and (d_qk % 8 == 0)
    )
    if try_cudnn:
        try:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return _sdpa_call(q, k, v, scale, attn_mask, enable_gqa)
        except RuntimeError:
            pass

    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return _sdpa_call(q, k, v, scale, attn_mask, enable_gqa)


def _grouped_swiglu(
    xe: torch.Tensor,
    counts: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    use_fp8: bool = False,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """执行排序后按专家切段的 SwiGLU；非 FP8 路径统一走 NVRTC TensorCore（CPU/非 BF16 自动回退）。"""
    if not use_fp8:
        if offs is None:
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        return grouped_swiglu_nvrtc(xe, offs, w_gate, w_up, w_down)

    outs: list[torch.Tensor] = []
    off = 0
    for e, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        xs = xe[off:off + c]
        off += c
        g = fp8_linear(xs, w_gate[e])
        u = fp8_linear(xs, w_up[e])
        outs.append(fp8_linear(F.silu(g) * u, w_down[e]))
    return torch.cat(outs, dim=0) if outs else xe.new_empty((0, w_down.size(1)))


# ---------------------------------------------------------------------------
# 注意力 1：KDA (Key-Delta Attention + NVRTC CUDA C++ 扫描)
# ---------------------------------------------------------------------------

class KDAAttention(nn.Module):
    """Key-Delta Attention 层（3:1 混合主干中的 75% 线性状态层）。"""

    def __init__(self, cfg: LoopOmniConfig):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        r_g = max(32, ((d // 4 + 15) // 16) * 16)

        self.n_head = H
        self.head_dim = dh
        self.d_model = d
        self.kda_ckpt_step: int | None = None

        self.wq = Linear(d, d, bias=False)
        self.wk = Linear(d, d, bias=False)
        self.wv = Linear(d, d, bias=False)
        self.wo = Linear(d, d, bias=False)

        # 低秩通道遗忘门 alpha_t & 输出门控（16 对齐）
        self.w_a1 = Linear(d, r_g, bias=False)
        self.w_a2 = Linear(r_g, d, bias=False)
        # 1D (H * d_h,) 多尺度对数间距初始化（半衰期覆 2.2 ~ 103 tok，强锁 adamw_nodcy）
        self.a_bias = nn.Parameter(
            torch.linspace(1.0, 5.0, dh, dtype=torch.float32).repeat(H)
        )

        self.wg1 = Linear(d, r_g, bias=False)
        self.wg2 = Linear(r_g, d, bias=False)

        # 小输出维标量更新门（强锁 adamw_ctrl / adamw_nodcy）
        self.w_beta = nn.Linear(d, H, bias=True)

        # 短因果 depthwise 卷积 k=4（对 Q/K/V 做局部混合）
        self.q_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.k_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.v_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_conv[:, 0, -1] = 1.0
            self.k_conv[:, 0, -1] = 1.0
            self.v_conv[:, 0, -1] = 1.0

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        q = fused_causal_dwconv_k4_silu(self.wq(x), self.q_conv, reset_mask=reset_mask)
        k = fused_causal_dwconv_k4_silu(self.wk(x), self.k_conv, reset_mask=reset_mask)
        v = fused_causal_dwconv_k4_silu(self.wv(x), self.v_conv, reset_mask=reset_mask)

        a_logits = self.w_a2(F.silu(self.w_a1(x)))
        beta_logits = self.w_beta(x.float())

        # 融合转置 + FP32 L2 归一化（保证 Delta 状态转移算子谱范数 <= 1 永不发散）+ alpha/beta sigmoid
        q_f, k_f, v_f, alpha, beta = kda_prep_qkvab_nvrtc(
            q,
            k,
            v,
            a_logits,
            self.a_bias,
            beta_logits,
            n_head=self.n_head,
            head_dim=self.head_dim,
            eps=1e-6,
        )

        rec_out, final_state = kda_recurrence(
            q_f, k_f, v_f, alpha, beta,
            reset_mask=reset_mask,
            init_state=init_state,
            return_final_state=return_state,
            ckpt_step=self.kda_ckpt_step,
        )
        g_logits = self.wg2(F.silu(self.wg1(x)))
        out = self.wo(kda_out_gate_nvrtc(rec_out, g_logits))
        return out, final_state


# ---------------------------------------------------------------------------
# 注意力 2：纯净 MLA + Post-SDPA Gate + 可选无同步 MuonClip 保险丝
# ---------------------------------------------------------------------------

class MLAAttention(nn.Module):
    """Multi-Head Latent Attention（纯净 H 头 SDPA，无 post-W_Q / post-W_UK Norm）。"""

    def __init__(self, cfg: LoopOmniConfig, rope_dim: int):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        dc = cfg.mla_dc
        dr = int(rope_dim)

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.dc = dc
        self.rope_dim = dr
        self.muon_clip_tau = float(cfg.muon_clip_tau)
        self.attn_scale = 1.0 / math.sqrt(dh + max(dr, 0))

        # 共享潜压缩投影 w_dkv（MuonClip 绝不缩放此矩阵、kv_norm 或 kr_norm！）
        self.w_dkv = Linear(d, dc + dr, bias=False)
        self.kv_norm = AnchorRMSNorm(dc, init_scale=1.0)
        self.kr_norm = AnchorRMSNorm(dr, init_scale=1.0) if dr > 0 else None

        # 主查询 & KV 升维投影（全 16 对齐；严禁任何 post-W_Q / post-W_UK Norm）
        self.w_q_nope = Linear(d, H * dh, bias=False)
        self.w_uk = Linear(dc, H * dh, bias=False)
        self.w_uv = Linear(dc, H * dh, bias=False)
        self.w_q_rope = Linear(d, H * dr, bias=False) if dr > 0 else None

        # Post-SDPA 外部乘法门
        self.w_gate = Linear(d, H * dh, bias=False)
        self.wo = Linear(H * dh, d, bias=False)

        # MuonClip 可选保险丝缓冲（muon_clip_tau <= 0 时训练热路径零物化）
        self.register_buffer("_max_logit", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_peak_logit_window", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_clip_triggers", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_clip_steps", torch.zeros((), dtype=torch.long), persistent=False)

    @torch.no_grad()
    def _block_max_logit(
        self,
        q_full: torch.Tensor,
        k_full: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """分块无梯度计算每头最大允许 pre-softmax logit（遵守因果与 C3 文档掩码，零 .item()）。"""
        _, n_h, T, _ = q_full.shape
        head_max = torch.zeros(n_h, dtype=torch.float32, device=q_full.device)
        if T <= 0:
            return head_max

        use_fast_lowp = q_full.is_cuda and q_full.dtype in (torch.bfloat16, torch.float16)
        if use_fast_lowp:
            k_work = k_full if k_full.dtype == q_full.dtype else k_full.to(dtype=q_full.dtype)
            blk = min(512, max(1, (T + 1) // 2))
        else:
            k_work = k_full.float()
            blk = 256

        for s in range(0, T, blk):
            e = min(T, s + blk)
            qb = q_full[:, :, s:e, :] if use_fast_lowp else q_full[:, :, s:e, :].float()
            ke = k_work[:, :, :e, :]
            dots = torch.matmul(qb, ke.transpose(-2, -1))
            if attn_mask is not None:
                dots.masked_fill_(~attn_mask[:, :, s:e, :e], float("-inf"))
            else:
                q_idx = torch.arange(s, e, device=q_full.device)[:, None]
                k_idx = torch.arange(0, e, device=q_full.device)[None, :]
                dots.masked_fill_(k_idx > q_idx, float("-inf"))
            cur = dots.amax(dim=(0, 2, 3)).float().mul_(self.attn_scale).clamp_min_(0.0)
            torch.maximum(head_max, cur, out=head_max)
        return head_max

    @torch.no_grad()
    def _track_max_logit(
        self,
        q_full: torch.Tensor,
        k_full: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        m = self._block_max_logit(q_full, k_full, attn_mask=attn_mask)
        torch.maximum(self._max_logit, m, out=self._max_logit)
        return m

    @torch.no_grad()
    def apply_muon_clip(self, tau: float) -> torch.Tensor:
        """MLA 专属无同步 MuonClip (QK-Clip)：仅在 tau > 0 时执行，绝不动 w_dkv / kv_norm / kr_norm。"""
        if tau <= 0.0:
            return self._max_logit.new_zeros((), dtype=torch.bool)

        step_peak = self._max_logit.amax()
        self._peak_logit_window.copy_(torch.maximum(self._peak_logit_window, step_peak))

        H, dh, dc = self.n_head, self.head_dim, self.dc
        smax = self._max_logit
        over = smax > tau
        gamma = torch.where(over, tau / smax.clamp_min(1e-6), torch.ones_like(smax))
        sqrt_g = torch.sqrt(gamma).view(H, 1, 1)
        self.w_q_nope.weight.view(H, dh, -1).mul_(sqrt_g.to(self.w_q_nope.weight.dtype))
        self.w_uk.weight.view(H, dh, dc).mul_(sqrt_g.to(self.w_uk.weight.dtype))
        if self.w_q_rope is not None and self.rope_dim > 0:
            self.w_q_rope.weight.view(H, self.rope_dim, -1).mul_(
                gamma.view(H, 1, 1).to(self.w_q_rope.weight.dtype)
            )

        triggered = over.any()
        self._clip_triggers.add_(triggered.to(torch.long))
        self._clip_steps.add_(1)
        self._max_logit.zero_()
        return triggered

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, dh, dc, dr = self.n_head, self.head_dim, self.dc, self.rope_dim

        if attn_mask is None and reset_mask is not None:
            attn_mask = _build_doc_causal_mask(reset_mask)

        kv = self.w_dkv(x)
        c_kv = self.kv_norm(kv[..., :dc])  # 唯一 KV 潜在表达（严禁 post-W_UK norm！）

        # 吸收态查询：q_abs = (x @ W_q_nope) @ W_uk^T -> [B, H, T, dc]（无 post-W_Q norm！）
        q_nope = self.w_q_nope(x).view(B, T, H, dh)
        w_uk_view = self.w_uk.weight.to(dtype=x.dtype).view(H, dh, dc)
        q_abs = torch.einsum("bthd,hdc->bhtc", q_nope, w_uk_view)

        c_kv_h = c_kv.unsqueeze(1)  # [B, 1, T, dc]
        if dr > 0 and self.w_q_rope is not None and self.kr_norm is not None:
            if cos is None or sin is None:
                raise ValueError("Partial-RoPE MLA 需要预计算的 cos/sin")
            k_rope = self.kr_norm(kv[..., dc:]).unsqueeze(1)  # [B, 1, T, dr]
            q_rope = self.w_q_rope(x).view(B, T, H, dr).transpose(1, 2)
            k_rope = apply_rotary(k_rope, cos, sin)
            q_rope = apply_rotary(q_rope, cos, sin)
            q_full = torch.cat([q_abs, q_rope], dim=-1)
            k_full = torch.cat([c_kv_h, k_rope], dim=-1)
        else:
            q_full = q_abs
            k_full = c_kv_h

        # muon_clip_tau <= 0 时训练热路径严格短路（零 O(T²) 物化）；Tier-2 诊断期仍采集真实峰值
        if record_stats and self.muon_clip_tau > 0.0 and self.training and torch.is_grad_enabled():
            self._track_max_logit(q_full, k_full, attn_mask=attn_mask)
        elif diag_out is not None:
            m = self._block_max_logit(q_full, k_full, attn_mask=attn_mask)
            diag_out.setdefault("mla_max_logits", []).append(float(m.amax().item()))

        o_lat = _causal_sdpa_rect(
            q_full, k_full, c_kv_h, scale=self.attn_scale, attn_mask=attn_mask
        )
        w_uv_view = self.w_uv.weight.to(dtype=x.dtype).view(H, dh, dc)
        o_head = torch.einsum("bhtc,hdc->bthd", o_lat, w_uv_view)  # [B, T, H, dh]
        gate = torch.sigmoid(self.w_gate(x)).view(B, T, H, dh)
        return self.wo((o_head * gate).reshape(B, T, H * dh))


# ---------------------------------------------------------------------------
# MoE：单相 IsoExp 等曝光专家层 + DeepSeek-V3 sigmoid 偏置
# ---------------------------------------------------------------------------

class IsoExpMoE(nn.Module):
    """单相 IsoExp MoE：1 共享 SwiGLU + N_r 路由 SwiGLU（统一 1D expert_bias[N_r]）。"""

    def __init__(
        self,
        d_model: int,
        n_shared: int,
        d_shared: int,
        n_routed: int,
        d_routed: int,
        topk: int,
        *,
        is_core: bool,
        bias_lr: float,
        bias_clamp: float = 2.0,
        unnorm_gate: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_shared = n_shared
        self.d_shared = n_shared * d_shared
        self.n_routed = n_routed
        self.d_routed = d_routed
        self.topk = topk
        self.is_core = is_core
        self.bias_lr = float(bias_lr)
        self.bias_clamp = float(bias_clamp)
        self.unnorm_gate = bool(unnorm_gate)
        self.use_fp8 = False

        if self.d_shared > 0:
            self.w_s_gate = Linear(d_model, self.d_shared, bias=False)
            self.w_s_up = Linear(d_model, self.d_shared, bias=False)
            self.w_s_down = Linear(self.d_shared, d_model, bias=False)

        router_in_dim = 2 * d_model if is_core else d_model
        self.router = nn.Linear(router_in_dim, n_routed, bias=False)

        self.w_gate = nn.Parameter(torch.empty(n_routed, d_routed, d_model, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(n_routed, d_routed, d_model, dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty(n_routed, d_model, d_routed, dtype=torch.float32))

        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.register_buffer("_step_counts", torch.zeros(n_routed, dtype=torch.long), persistent=False)
        self.register_buffer("_window_counts", torch.zeros(n_routed, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def update_bias(self) -> None:
        """无分支零 `.item()` 单相偏置更新：仅 tot >= 4 * N_r 时生效，去均值并对称钳位。"""
        if self.bias_lr <= 0.0:
            self._step_counts.zero_()
            return
        cnt = self._step_counts.float()                    # [N_r]
        tot = cnt.sum()                                    # 0D GPU 标量
        avg = tot / float(self.n_routed)
        updated = self.expert_bias + self.bias_lr * torch.sign(avg - cnt)
        updated = (updated - updated.mean()).clamp(-self.bias_clamp, self.bias_clamp)
        enough = tot >= float(4 * self.n_routed)
        self.expert_bias.copy_(torch.where(enough, updated, self.expert_bias))
        self._step_counts.zero_()

    def forward(
        self,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        B, T, d = x.shape
        N = B * T
        x_flat = x.reshape(N, d)
        delta_flat = (
            delta_h_feat.reshape(N, d)
            if (self.is_core and delta_h_feat is not None)
            else None
        )
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())

        if not self.use_fp8:
            if x_flat.is_cuda and x_flat.dtype == torch.bfloat16:
                ensure_moe_bf16_shadows(self)

            topk_idx, weights, _ = fused_moe_router_topk_nvrtc(
                x_flat,
                delta_flat,
                self.router.weight,
                self.expert_bias,
                topk=self.topk,
                unnorm_gate=self.unnorm_gate,
            )

            if (not do_stats) and diag_out is not None and layer_key is not None:
                topk_i64 = topk_idx.detach().to(dtype=torch.long)
                if self.is_core:
                    diag_out.setdefault("core_topk_hist", {}).setdefault(layer_key, []).append(
                        topk_i64
                    )
                counts, _ = expert_counts_and_offsets(topk_i64.reshape(-1), self.n_routed)
                diag_out.setdefault("eval_moe_counts", {}).setdefault(
                    layer_key, torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
                )
                diag_out["eval_moe_counts"][layer_key] = (
                    diag_out["eval_moe_counts"][layer_key] + counts.detach()
                )

            y_shared: torch.Tensor | None = None
            if self.d_shared > 0:
                y_shared = fused_shared_swiglu_nvrtc(
                    x_flat,
                    self.w_s_gate.weight,
                    self.w_s_up.weight,
                    self.w_s_down.weight,
                    w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
                    w_down_bf16=getattr(self, "_w_s_down_bf16", None),
                )

            y_out = fused_moe_dispatch_swiglu_nvrtc(
                x_flat,
                topk_idx,
                weights,
                self.w_gate,
                self.w_up,
                self.w_down,
                self.n_routed,
                y_shared=y_shared,
                w_gate_bf16=getattr(self, "_w_gate_bf16", None),
                w_up_bf16=getattr(self, "_w_up_bf16", None),
                w_down_bf16=getattr(self, "_w_down_bf16", None),
                step_counts=self._step_counts,
                window_counts=self._window_counts,
                record_stats=do_stats,
            )
            return y_out.view(B, T, d)

        if self.is_core:
            df = torch.zeros_like(x_flat) if delta_flat is None else delta_flat
            r_in = torch.cat([x_flat, df], dim=-1).float()
        else:
            r_in = x_flat.float()

        logits = self.router(r_in)  # [N, N_r] FP32
        raw_scores = torch.sigmoid(logits)
        sel_scores = raw_scores + self.expert_bias.unsqueeze(0)

        _, topk_idx = sel_scores.topk(self.topk, dim=-1)  # [N, k]
        raw_sig = raw_scores.gather(-1, topk_idx)
        weights = (
            raw_sig
            if self.unnorm_gate
            else raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)
        )

        flat_idx = topk_idx.reshape(-1)
        flat_w = weights.reshape(-1)
        tok_idx = torch.arange(N, device=x.device).repeat_interleave(self.topk)

        counts, offs = expert_counts_and_offsets(flat_idx, self.n_routed)
        if do_stats:
            self._step_counts.add_(counts)
            self._window_counts.add_(counts)
        elif diag_out is not None and layer_key is not None:
            if self.is_core:
                diag_out.setdefault("core_topk_hist", {}).setdefault(layer_key, []).append(
                    topk_idx.detach()
                )
            diag_out.setdefault("eval_moe_counts", {}).setdefault(
                layer_key, torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
            )
            diag_out["eval_moe_counts"][layer_key] = (
                diag_out["eval_moe_counts"][layer_key] + counts.detach()
            )

        order = torch.argsort(flat_idx, stable=True)
        tok_ord = tok_idx[order]
        w_ord = flat_w[order]
        xe = x_flat[tok_ord]

        out_ord = _grouped_swiglu(
            xe, counts, self.w_gate, self.w_up, self.w_down, use_fp8=True, offs=offs
        )
        out_weighted = (out_ord * w_ord.unsqueeze(-1).to(dtype=out_ord.dtype)).to(dtype=x_flat.dtype)

        y_routed = torch.zeros_like(x_flat)
        y_routed.index_add_(0, tok_ord, out_weighted)
        y_routed = y_routed.view(B, T, d)

        if self.d_shared > 0:
            y_shared = self.w_s_down(fused_swiglu(self.w_s_gate(x), self.w_s_up(x)))
            return y_shared + y_routed
        return y_routed


# ---------------------------------------------------------------------------
# Transformer 混合块（Peri-LN + KDA/MLA + 单相 IsoExp MoE）
# ---------------------------------------------------------------------------

class LoopOmniBlock(nn.Module):
    def __init__(
        self,
        cfg: LoopOmniConfig,
        *,
        use_mla: bool,
        rope_dim: int,
        is_core: bool,
    ):
        super().__init__()
        self.use_mla = use_mla
        self.is_core = is_core
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if use_mla:
            self.attn: nn.Module = MLAAttention(cfg, rope_dim=rope_dim)
        else:
            self.attn = KDAAttention(cfg)

        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        n_routed = cfg.moe_routed_core if is_core else cfg.moe_routed_pc
        d_shared = (cfg.moe_core_shared_dim or cfg.moe_shared_dim) if is_core else cfg.moe_shared_dim
        d_routed = (cfg.moe_core_routed_dim or cfg.moe_routed_dim) if is_core else cfg.moe_routed_dim
        self.moe = IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=d_shared,
            n_routed=n_routed,
            d_routed=d_routed,
            topk=cfg.moe_topk,
            is_core=is_core,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=bool(cfg.moe_core_unnorm_gate) if is_core else False,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        delta_h_feat: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
        record_stats: bool = True,
        ckpt_kda: bool = False,
    ) -> torch.Tensor:
        xn = self.pre_attn_norm(x)
        if self.use_mla:
            attn_out = self.attn(
                xn,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                diag_out=diag_out,
                record_stats=record_stats,
            )
        elif ckpt_kda:
            def _ckpt_kda(h_kda: torch.Tensor) -> torch.Tensor:
                return self.attn(h_kda, reset_mask=reset_mask)[0]

            attn_out = grad_ckpt(_ckpt_kda, xn, use_reentrant=False)
        else:
            attn_out, _ = self.attn(xn, reset_mask=reset_mask)
        x = x + self.post_attn_norm(attn_out)

        mn = self.pre_mlp_norm(x)
        moe_out = self.moe(
            mn,
            delta_h_feat=delta_h_feat,
            diag_out=diag_out,
            layer_key=layer_key,
            record_stats=record_stats,
        )
        return x + self.post_mlp_norm(moe_out)


class DynPKM(nn.Module):
    """全局共享动态 Product-Key 记忆库（双头 MoE 式双层无辅损均衡 + delta_h 跨轮感知 + 门控融合）。"""

    def __init__(
        self,
        d_model: int,
        *,
        k_grid: int,
        key_dim: int,
        val_dim: int,
        topk: int,
        n_heads: int = 2,
        bias_lr: float = 0.005,
        bias_clamp: float = 1.5,
        init_scale: float = 0.1,
    ):
        super().__init__()
        if topk % n_heads != 0:
            raise ValueError(f"DynPKM: topk ({topk}) 必须整除 n_heads ({n_heads})")
        self.d_model = d_model
        self.k_grid = k_grid
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.topk = topk
        self.n_heads = n_heads
        self.k_per_head = topk // n_heads
        self.cand_m = min(k_grid, max(4, self.k_per_head))
        self.n_slots = k_grid * k_grid
        self.bias_lr = float(bias_lr)
        self.bias_clamp = float(bias_clamp)

        self.k1 = nn.Parameter(torch.empty(n_heads, k_grid, key_dim, dtype=torch.float32))
        self.k2 = nn.Parameter(torch.empty(n_heads, k_grid, key_dim, dtype=torch.float32))
        self.values = nn.Embedding(self.n_slots, val_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float32))

        self.q_proj = Linear(2 * d_model, n_heads * 2 * key_dim, bias=False)
        self.v_gate = Linear(d_model, val_dim, bias=False)
        self.v_out = Linear(val_dim, d_model, bias=False)
        self.read_gate = nn.Linear(2 * d_model, 1, bias=True)
        self.out_norm = AnchorRMSNorm(d_model, init_scale=init_scale)

        self.register_buffer("bias1", torch.zeros(n_heads, k_grid, dtype=torch.float32))
        self.register_buffer("bias2", torch.zeros(n_heads, k_grid, dtype=torch.float32))
        self.register_buffer("slot_bias", torch.zeros(self.n_slots, dtype=torch.float32))
        self.register_buffer("q_mean_pre", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32))
        self.register_buffer("q_mean_core", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32))

        self.register_buffer(
            "_head_off",
            torch.arange(n_heads, dtype=torch.long).view(1, n_heads, 1) * k_grid,
            persistent=False,
        )
        self.register_buffer("_step_k1_counts", torch.zeros(n_heads * k_grid, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_k2_counts", torch.zeros(n_heads * k_grid, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_counts", torch.zeros(self.n_slots, dtype=torch.float32), persistent=False)
        self.register_buffer("_window_slot_counts", torch.zeros(self.n_slots, dtype=torch.long), persistent=False)
        self.register_buffer("_step_q_pre_sum", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_pre_cnt", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_core_sum", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_core_cnt", torch.zeros(1, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update_bias(self) -> None:
        """因果查询 EMA 去锥 + 两级零 `.item()` 平滑 tanh 无辅损偏置更新（兼容 CUDAGraph 复放）。"""
        has_pre = (self._step_q_pre_cnt > 0.5).view(1, 1, 1)
        mean_pre = self._step_q_pre_sum / self._step_q_pre_cnt.clamp_min(1.0).view(1, 1, 1)
        self.q_mean_pre.copy_(torch.where(has_pre, self.q_mean_pre.lerp(mean_pre, 0.1), self.q_mean_pre))
        self._step_q_pre_sum.zero_()
        self._step_q_pre_cnt.zero_()

        has_core = (self._step_q_core_cnt > 0.5).view(1, 1, 1)
        mean_core = self._step_q_core_sum / self._step_q_core_cnt.clamp_min(1.0).view(1, 1, 1)
        self.q_mean_core.copy_(torch.where(has_core, self.q_mean_core.lerp(mean_core, 0.1), self.q_mean_core))
        self._step_q_core_sum.zero_()
        self._step_q_core_cnt.zero_()

        if self.bias_lr <= 0.0:
            self._step_k1_counts.zero_()
            self._step_k2_counts.zero_()
            self._step_slot_counts.zero_()
            return
        H, K, M = self.n_heads, self.k_grid, self.n_slots

        c1 = self._step_k1_counts.view(H, K)
        tot1 = c1.sum()
        avg1 = tot1 / float(H * K)
        upd1 = self.bias1 + self.bias_lr * torch.tanh((avg1 - c1) / (0.25 * avg1 + 1.0))
        upd1 = (upd1 - upd1.mean(dim=-1, keepdim=True)).clamp(-self.bias_clamp, self.bias_clamp)
        self.bias1.copy_(torch.where(tot1 >= float(4 * K), upd1, self.bias1))

        c2 = self._step_k2_counts.view(H, K)
        tot2 = c2.sum()
        avg2 = tot2 / float(H * K)
        upd2 = self.bias2 + self.bias_lr * torch.tanh((avg2 - c2) / (0.25 * avg2 + 1.0))
        upd2 = (upd2 - upd2.mean(dim=-1, keepdim=True)).clamp(-self.bias_clamp, self.bias_clamp)
        self.bias2.copy_(torch.where(tot2 >= float(4 * K), upd2, self.bias2))

        cs = self._step_slot_counts
        tots = cs.sum()
        avgs = tots / float(M)
        upds = self.slot_bias + 0.5 * self.bias_lr * torch.tanh((avgs - cs) / (0.5 * avgs + 1.0))
        upds = (upds - upds.mean()).clamp(-0.8, 0.8)
        self.slot_bias.copy_(torch.where(tots >= float(4 * M), upds, self.slot_bias))

        self._step_k1_counts.zero_()
        self._step_k2_counts.zero_()
        self._step_slot_counts.zero_()

    def forward(
        self,
        h: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        stage: str = "prelude",
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        B, T, d = h.shape
        N = B * T
        H = self.n_heads
        h_flat = h.reshape(N, d)
        dh_flat = None if delta_h_feat is None else delta_h_feat.reshape(N, d)
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())

        # 1. 融合 RMSNorm(h) + r_in[N, 2*d] 拼接（Prelude 传 dh_flat=None 省 zeros_like）+ FP32 read_gate sigmoid
        r_in, g = pkm_prep_input_nvrtc(
            h_flat,
            dh_flat,
            self.read_gate.weight,
            self.read_gate.bias,
        )
        h_norm = r_in[:, :d]

        # 2. Q 投影 + 融合去中心/L2-norm/转置输出 (q1, q2) 形状 [H, N, key_dim] + 因果 EMA 统计
        q_raw = self.q_proj(r_in)
        if stage == "prelude":
            q_mean = self.q_mean_pre
            step_q_sum = self._step_q_pre_sum
            step_q_cnt = self._step_q_pre_cnt
        else:
            q_mean = self.q_mean_core
            step_q_sum = self._step_q_core_sum
            step_q_cnt = self._step_q_core_cnt

        q1, q2 = pkm_center_l2norm_nvrtc(
            q_raw,
            q_mean,
            step_q_sum=step_q_sum,
            step_q_cnt=step_q_cnt,
            record_stats=do_stats,
            eps=1e-6,
        )
        k1 = F.normalize(self.k1.float(), dim=-1, eps=1e-6)
        k2 = F.normalize(self.k2.float(), dim=-1, eps=1e-6)

        # 3. 批量子键点积 [H, N, K] + 融合两级无辅损均衡路由 + SMEM 统计 + 稀疏反向
        s1_raw = torch.bmm(q1, k1.transpose(1, 2))
        s2_raw = torch.bmm(q2, k2.transpose(1, 2))
        top_idx, attn_w = pkm_route_2level_nvrtc(
            s1_raw,
            s2_raw,
            self.log_scale,
            self.bias1,
            self.bias2,
            self.slot_bias,
            step_k1=self._step_k1_counts,
            step_k2=self._step_k2_counts,
            step_slot=self._step_slot_counts,
            win_slot=self._window_slot_counts,
            record_stats=do_stats,
            cand_m=self.cand_m,
            topk=self.topk,
            eps=1e-6,
        )

        if (not do_stats) and diag_out is not None:
            flat_slot = top_idx.reshape(-1)
            sc = diag_out.get("pkm_eval_slot_counts")
            if sc is None:
                sc = torch.zeros(self.n_slots, dtype=torch.long, device=h.device)
                diag_out["pkm_eval_slot_counts"] = sc
            sc.scatter_add_(0, flat_slot.detach(), torch.ones_like(flat_slot, dtype=torch.long))

        # 4. 无 [N, topk, V] 物化 L2 常驻加权 Gather + SwiGLU
        mem_act = pkm_gather_swiglu_nvrtc(
            self.values.weight,
            top_idx,
            attn_w,
            self.v_gate(h_norm),
        )

        # 5. out_norm 严格置于门控 g 之内，防缩放抵消 + 残差写回
        out_flat = pkm_outnorm_gate_res_nvrtc(
            self.v_out(mem_act),
            self.out_norm.weight,
            h_flat,
            g,
            init_scale=self.out_norm.init_scale,
            eps=self.out_norm.eps,
        )

        if diag_out is not None:
            g_mean = float(g.mean().item())
            if stage == "prelude":
                diag_out["pkm_gate_prelude"] = g_mean
            else:
                diag_out.setdefault("pkm_gate_core", []).append(g_mean)
                q_cat = torch.cat(
                    [
                        q1.transpose(0, 1).reshape(N, H * self.key_dim),
                        q2.transpose(0, 1).reshape(N, H * self.key_dim),
                    ],
                    dim=-1,
                ).detach()
                diag_out.setdefault("pkm_core_queries", []).append(q_cat)

        return out_flat.reshape(B, T, d)


# ---------------------------------------------------------------------------
# 主模型 LoopOmniModel（Arm 7b 极简纯核 / v0.2.1 DynPKM）
# ---------------------------------------------------------------------------

def _build_stage_mla_flags(cfg: LoopOmniConfig) -> tuple[
    list[tuple[bool, bool]],
    list[tuple[bool, bool]],
    list[tuple[bool, bool]],
]:
    """返回 (prelude, core, coda) 各层的 `(is_mla, is_nope)` 列表（固定交替规则）。

    - Core 内 MLA 层数 >= 2（如 `(4,8,4)`）：按全局 MLA 序偶 RoPE、奇 NoPE
      -> `L3(RoPE), L7(NoPE), L11(RoPE), L15(NoPE)`；
    - Core 仅 1 层 MLA（如 50M `(4,4,4)`）：保持 `L3(RoPE), L7(RoPE), L11(NoPE)`
      （仅 Coda 末层 MLA 走 NoPE，保证 Core 保有 RoPE）。
    """
    m = cfg.mla_every
    pre_is = [((i + 1) % m == 0) for i in range(cfg.prelude_layers)]
    core_is = [((i + 1) % m == 0) for i in range(cfg.core_layers)]
    coda_is = [((i + 1) % m == 0) for i in range(cfg.coda_layers)]

    if sum(core_is) >= 2:
        mla_idx = 0
        out: list[list[tuple[bool, bool]]] = []
        for stage in (pre_is, core_is, coda_is):
            sf: list[tuple[bool, bool]] = []
            for is_mla in stage:
                if is_mla:
                    is_nope = (mla_idx % 2 == 1)
                    mla_idx += 1
                else:
                    is_nope = False
                sf.append((is_mla, is_nope))
            out.append(sf)
        return out[0], out[1], out[2]

    pre_flags = [(is_mla, False) for is_mla in pre_is]
    core_flags = [(is_mla, False) for is_mla in core_is]
    coda_flags = [
        (is_mla, bool(is_mla and i == len(coda_is) - 1))
        for i, is_mla in enumerate(coda_is)
    ]
    return pre_flags, core_flags, coda_flags


class LoopOmniModel(nn.Module):
    """Loop-Omni v0.2.0 极简纯核主干模型（兼容 src.train / evaluate / sample / generate）。"""

    def __init__(self, cfg: LoopOmniConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        )
        self.matmul_fp8 = False
        self.kda_ckpt_step: int | None = None
        self.ce_chunk_size: int = 512
        self._ckpt_mode_override: str | None = None

        d = cfg.n_embd
        self.wte = nn.Embedding(cfg.vocab_size, d)

        pre_flags, core_flags, coda_flags = _build_stage_mla_flags(cfg)

        self.prelude = nn.ModuleList([
            LoopOmniBlock(
                cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=False
            )
            for is_mla, is_nope in pre_flags
        ])
        # Prelude 出口强制 AnchorRMSNorm(1.0)（杜绝入 Core 信号 RMS 欠标度）
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        self.core = nn.ModuleList([
            LoopOmniBlock(
                cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=True
            )
            for is_mla, is_nope in core_flags
        ])
        self.coda = nn.ModuleList([
            LoopOmniBlock(
                cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=False
            )
            for is_mla, is_nope in coda_flags
        ])

        # 时间齐次 InfiLoop 打分器（bias=False + 零初，配合 D_0=0 严格保证 gamma_1=1）
        self.infi_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.infi_scorer = nn.Linear(d, 1, bias=False)

        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        if cfg.pkm_grid > 0:
            beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
            self.dyn_pkm: DynPKM | None = DynPKM(
                d,
                k_grid=cfg.pkm_grid,
                key_dim=max(32, cfg.head_dim),
                val_dim=cfg.pkm_val_dim,
                topk=cfg.pkm_topk,
                n_heads=2,
                bias_lr=cfg.pkm_bias_lr,
                bias_clamp=cfg.pkm_bias_clamp,
                init_scale=beta_dl,
            )
        else:
            self.dyn_pkm = None

        if cfg.mla_rope_dim > 0:
            cos, sin = build_rotary(cfg.sequence_len, cfg.mla_rope_dim, base=cfg.rope_base)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            self.cos = None
            self.sin = None

        # 缓存持久化无关的因果下三角掩码（避免每微批分配 [T, T] tril）与子模块元组（加速 post_step/统计）
        self.register_buffer(
            "_causal_tril",
            torch.tril(torch.ones((cfg.sequence_len, cfg.sequence_len), dtype=torch.bool)),
            persistent=False,
        )
        self._mla_modules: tuple[MLAAttention, ...] = tuple(
            m for m in self.modules() if isinstance(m, MLAAttention)
        )
        self._kda_modules: tuple[KDAAttention, ...] = tuple(
            m for m in self.modules() if isinstance(m, KDAAttention)
        )
        self._moe_modules: tuple[IsoExpMoE, ...] = tuple(
            m for m in self.modules() if isinstance(m, IsoExpMoE)
        )
        self._pkm_modules: tuple[DynPKM, ...] = tuple(
            m for m in self.modules() if isinstance(m, DynPKM)
        )

    @property
    def ckpt_mode(self) -> str:
        """当前生效的选择性重算模式（默认由 cfg.grad_checkpoint 映射到 all/none）。"""
        if self._ckpt_mode_override is not None:
            return self._ckpt_mode_override
        return "all" if self.cfg.grad_checkpoint else "none"

    def set_ckpt_mode(self, mode: str) -> None:
        """动态切换选择性梯度重算模式：all / kda / deep3 / kda+deep3 / none。"""
        if mode not in _VALID_CKPT_MODES:
            raise ValueError(f"非法 ckpt_mode={mode!r}，必须为 {_VALID_CKPT_MODES} 之一")
        self._ckpt_mode_override = mode
        self.cfg.grad_checkpoint = (mode != "none")

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

    def set_kda_ckpt_step(self, ckpt_step: int | None) -> None:
        """动态切换全模型所有 KDA 层的 NVRTC 分块重算步长（如 8 或 16；None 走默认/环境变量）。"""
        self.kda_ckpt_step = int(ckpt_step) if ckpt_step is not None else None
        for m in self._kda_modules:
            m.kda_ckpt_step = self.kda_ckpt_step

    def init_weights(self) -> None:
        n_eff = max(1, self.cfg.n_eff_layers)
        res_std = 0.02 / math.sqrt(2.0 * n_eff)

        for name, p in self.named_parameters():
            if name == "wte.weight":
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name == "lm_head.weight" and not self.cfg.tie_embeddings:
                nn.init.normal_(p, mean=0.0, std=0.001)
            elif "norm" in name and name.endswith(".weight"):
                nn.init.zeros_(p)  # AnchorRMSNorm w 零初始化 -> exact init_scale
            elif "conv" in name:
                continue  # KDA causal conv 已设恒等初值
            elif name.endswith(".a_bias"):
                with torch.no_grad():
                    init_a = torch.linspace(
                        1.0, 5.0, self.cfg.head_dim, dtype=p.dtype, device=p.device
                    ).repeat(self.cfg.n_head)
                    p.copy_(init_a)
            elif name.endswith("wo.weight") or name.endswith("w_s_down.weight") or name.endswith("w_down") or name.endswith("v_out.weight"):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

        # InfiLoop scorer 零初无偏置：initial s_r = 0 -> e_r = 1
        nn.init.zeros_(self.infi_scorer.weight)
        if self.dyn_pkm is not None:
            with torch.no_grad():
                self.dyn_pkm.log_scale.fill_(math.log(4.0))
                nn.init.zeros_(self.dyn_pkm.read_gate.bias)
                self.dyn_pkm.bias1.zero_()
                self.dyn_pkm.bias2.zero_()
                self.dyn_pkm.slot_bias.zero_()
                self.dyn_pkm.q_mean_pre.zero_()
                self.dyn_pkm.q_mean_core.zero_()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

    @torch.no_grad()
    def post_step(self) -> None:
        """训练步结束钩子（零 `.item()` 同步）：按需执行 MLA MuonClip、MoE/PKM 偏置更新与 BF16 权重影子刷新。"""
        tau = float(self.cfg.muon_clip_tau)
        if tau > 0.0:
            for m in self._mla_modules:
                m.apply_muon_clip(tau)
        for m in self._moe_modules:
            m.update_bias()
        for m in self._pkm_modules:
            m.update_bias()
        refresh_moe_bf16_shadows(self)

    @torch.no_grad()
    def step_window_stats(self, *, reset: bool = True) -> dict[str, Any]:
        """读取（并可选清零）Tier-1 GPU 探针缓冲（仅在 log_every / eval 周期调用）。"""
        peak = 0.0
        triggers = 0
        steps = 0
        for m in self._mla_modules:
            peak = max(peak, float(m._peak_logit_window.item()))
            triggers += int(m._clip_triggers.item())
            steps += int(m._clip_steps.item())
            if reset:
                m._peak_logit_window.zero_()
                m._clip_triggers.zero_()
                m._clip_steps.zero_()
        return {
            "mla_max_logit_peak": peak,
            "muon_clip_triggers": triggers,
            "muon_clip_steps": steps,
        }

    @torch.no_grad()
    def pop_step_stats(self) -> dict[str, Any]:
        """兼容旧名：等价于 step_window_stats(reset=True) 并附 muon_clip_rate。"""
        stats = self.step_window_stats(reset=True)
        steps = int(stats["muon_clip_steps"])
        stats["muon_clip_rate"] = (int(stats["muon_clip_triggers"]) / steps) if steps > 0 else 0.0
        return stats

    @staticmethod
    def _moe_counts_metrics(counts_1d: torch.Tensor) -> tuple[float, float, float, int]:
        """从 1D [N_r] 专家命中计数提取 (active_ratio, max_load_ratio, norm_entropy, total_hits)。"""
        c = counts_1d.float()
        total_hits = int(c.sum().item())
        if total_hits == 0:
            return 1.0, 1.0, 1.0, 0
        n_r = c.size(-1)
        active = float((c > 0).float().mean().item())
        avg = float(total_hits) / float(n_r)
        load = float((c.max() / max(avg, 1e-6)).item())
        probs = (c / float(total_hits)).clamp_min(1e-12)
        ent = float((-(probs * probs.log()).sum()).item()) / math.log(max(n_r, 2))
        return active, load, ent, total_hits

    @torch.no_grad()
    def diagnostic_stats(
        self,
        idx: torch.Tensor,
        *,
        loop_steps: int | None = None,
        reset_mask: torch.Tensor | None = None,
        reset_moe_window: bool = True,
    ) -> dict[str, Any]:
        """Tier-2 轻量结构健康探针（不改模型权重、执行后恢复原 train/eval 模式）。"""
        was_training = self.training
        self.eval()
        diag: dict[str, Any] = {}
        try:
            self.forward(
                idx, targets=None, loop_steps=loop_steps, reset_mask=reset_mask,
                last_token_only=True, _diag=diag,
            )
        finally:
            self.train(was_training)

        # 1. InfiLoop、循环有效差分与正交工作区稳态比 h_orth_ratio
        infi_gamma_r = diag.get("infi_gamma_r", [])
        infi_s_abs_list = diag.get("infi_s_abs", [])
        infi_s_abs_mean = sum(infi_s_abs_list) / max(1, len(infi_s_abs_list))
        core_rel_diff = float(diag.get("core_rel_diff", 0.0))
        prelude_to_loop1_rel_diff = float(diag.get("prelude_to_loop1_rel_diff", 0.0))
        h_orth_ratio = float(diag.get("h_orth_ratio", 0.0))

        # 2. MoE 活跃度、最大负载、归一化熵与偏置幅值（优先使用训练窗口累计，回退本次探针计数）
        eval_counts = diag.get("eval_moe_counts", {})
        core_active_ratios: list[float] = []
        pc_active_ratios: list[float] = []
        core_max_load = 1.0
        core_min_ent = 1.0
        moe_window_tokens = 0
        moe_bias_abs_max = 0.0

        for stage_name, mod_list in (("prelude", self.prelude), ("core", self.core), ("coda", self.coda)):
            for li, blk in enumerate(mod_list):
                moe = blk.moe
                moe_bias_abs_max = max(moe_bias_abs_max, float(moe.expert_bias.abs().max().item()))
                win_c = moe._window_counts
                lkey = f"{stage_name}.{li}"
                if int(win_c.sum().item()) > 0:
                    c1d = win_c
                    if stage_name == "core":
                        moe_window_tokens = max(
                            moe_window_tokens, int(win_c.sum().item()) // max(1, moe.topk)
                        )
                elif lkey in eval_counts:
                    c1d = eval_counts[lkey]
                else:
                    c1d = win_c
                act, load, ent, hits = self._moe_counts_metrics(c1d)
                if hits > 0:
                    if stage_name == "core":
                        core_active_ratios.append(act)
                        core_max_load = max(core_max_load, load)
                        core_min_ent = min(core_min_ent, ent)
                    else:
                        pc_active_ratios.append(act)
                if reset_moe_window:
                    moe._window_counts.zero_()

        moe_core_active_ratio = min(core_active_ratios) if core_active_ratios else 1.0
        moe_pc_active_ratio = min(pc_active_ratios) if pc_active_ratios else 1.0

        # 3. Core 相邻循环同 token Top-k 专家 Jaccard
        jacc_vals: list[float] = []
        for hist in diag.get("core_topk_hist", {}).values():
            for r in range(len(hist) - 1):
                a = hist[r]      # [N, k]
                b = hist[r + 1]  # [N, k]
                k = a.size(-1)
                inter = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
                union = (2.0 * k - inter).clamp_min(1.0)
                jacc_vals.append(float((inter / union).mean().item()))
        moe_core_loop_jaccard = sum(jacc_vals) / len(jacc_vals) if jacc_vals else 0.0

        # 4. MLA Logit 峰值与 MuonClip 触发率
        mla_diag_peak = max(diag.get("mla_max_logits", [0.0]))
        mla_win_peak = max(
            (float(m._peak_logit_window.item()) for m in self._mla_modules),
            default=0.0,
        )
        mla_max_logit_peak = max(mla_diag_peak, mla_win_peak)

        clip_trigs = sum(int(m._clip_triggers.item()) for m in self._mla_modules)
        clip_steps = sum(int(m._clip_steps.item()) for m in self._mla_modules)
        muon_clip_rate = (clip_trigs / clip_steps) if clip_steps > 0 else 0.0

        out = {
            "infi_gamma_r": [round(g, 6) for g in infi_gamma_r],
            "infi_s_abs_mean": round(infi_s_abs_mean, 6),
            "core_rel_diff": round(core_rel_diff, 6),
            "prelude_to_loop1_rel_diff": round(prelude_to_loop1_rel_diff, 6),
            "h_orth_ratio": round(h_orth_ratio, 6),
            "moe_core_active_ratio": round(moe_core_active_ratio, 6),
            "moe_pc_active_ratio": round(moe_pc_active_ratio, 6),
            "moe_core_max_load": round(core_max_load, 4),
            "moe_core_entropy_norm": round(core_min_ent, 6),
            "moe_window_tokens": moe_window_tokens,
            "moe_bias_abs_max": round(moe_bias_abs_max, 6),
            "moe_core_loop_jaccard": round(moe_core_loop_jaccard, 6),
            "mla_max_logit_peak": round(mla_max_logit_peak, 4),
            "muon_clip_rate": round(muon_clip_rate, 6),
        }

        if self.dyn_pkm is not None:
            pkm = self.dyn_pkm
            sc = pkm._window_slot_counts
            if int(sc.sum().item()) == 0 and "pkm_eval_slot_counts" in diag:
                sc = diag["pkm_eval_slot_counts"]
            pkm_act, pkm_load, _, _ = self._moe_counts_metrics(sc)
            pkm_bias_max = max(
                float(pkm.bias1.abs().max().item()),
                float(pkm.bias2.abs().max().item()),
                float(pkm.slot_bias.abs().max().item()),
            )
            cg = diag.get("pkm_gate_core", [])
            qs = diag.get("pkm_core_queries", [])
            q_cos_vals = [
                float(F.cosine_similarity(qs[r], qs[r + 1], dim=-1).mean().item())
                for r in range(len(qs) - 1)
            ]
            out["pkm_slot_active_ratio"] = round(pkm_act, 6)
            out["pkm_slot_max_load"] = round(pkm_load, 4)
            out["pkm_bias_abs_max"] = round(pkm_bias_max, 6)
            out["pkm_gate_prelude"] = round(float(diag.get("pkm_gate_prelude", 0.0)), 6)
            out["pkm_gate_core_mean"] = round(sum(cg) / len(cg), 6) if cg else 0.0
            out["pkm_adj_query_cos"] = round(sum(q_cos_vals) / len(q_cos_vals), 6) if q_cos_vals else 0.0
            if reset_moe_window:
                pkm._window_slot_counts.zero_()

        return out

    def _run_block(
        self,
        blk: LoopOmniBlock,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        delta_h_feat: torch.Tensor | None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
        core_step_idx: int | None = None,
    ) -> torch.Tensor:
        can_ckpt = self.training and torch.is_grad_enabled() and diag_out is None
        mode = self.ckpt_mode if can_ckpt else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        ckpt_block = (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep)
        if ckpt_block:
            # 仅前向首次执行记录 MoE/MLA 统计，防止反向重算期双倍累计与冗余计数 kernel 开销
            first_call = [True]

            def _ckpt_blk(h_in: torch.Tensor) -> torch.Tensor:
                rec = first_call[0]
                first_call[0] = False
                return blk(
                    h_in, cos=self.cos, sin=self.sin, attn_mask=attn_mask,
                    reset_mask=reset_mask, delta_h_feat=delta_h_feat, record_stats=rec,
                    ckpt_kda=False,
                )

            return grad_ckpt(_ckpt_blk, x, use_reentrant=False)
        ckpt_kda = (not blk.use_mla) and (mode in ("kda", "kda+deep3"))
        return blk(
            x, cos=self.cos, sin=self.sin, attn_mask=attn_mask, reset_mask=reset_mask,
            delta_h_feat=delta_h_feat, diag_out=diag_out, layer_key=layer_key,
            ckpt_kda=ckpt_kda,
        )

    def _run_dynpkm(
        self,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None,
        stage: str,
        diag_out: dict[str, Any] | None = None,
        core_step_idx: int | None = None,
    ) -> torch.Tensor:
        assert self.dyn_pkm is not None
        can_ckpt = self.training and torch.is_grad_enabled() and diag_out is None
        mode = self.ckpt_mode if can_ckpt else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        ckpt_pkm = (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep)
        if ckpt_pkm:
            first_call = [True]
            if delta_h_feat is None:
                def _ckpt_pkm_no_dh(h_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0]
                    first_call[0] = False
                    return self.dyn_pkm(
                        h_in, delta_h_feat=None, stage=stage, record_stats=rec,
                    )

                return grad_ckpt(_ckpt_pkm_no_dh, x, use_reentrant=False)

            def _ckpt_pkm(h_in: torch.Tensor, dh_in: torch.Tensor) -> torch.Tensor:
                rec = first_call[0]
                first_call[0] = False
                return self.dyn_pkm(
                    h_in, delta_h_feat=dh_in, stage=stage, record_stats=rec,
                )

            return grad_ckpt(_ckpt_pkm, x, delta_h_feat, use_reentrant=False)
        return self.dyn_pkm(
            x, delta_h_feat=delta_h_feat, stage=stage, diag_out=diag_out, record_stats=True,
        )

    def _forward_prelude(
        self, idx: torch.Tensor, *, attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None, diag_out: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        x = self.wte(idx)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        pkm_idx = 1 if len(self.prelude) >= 2 else 0
        for li, blk in enumerate(self.prelude):
            x = self._run_block(
                blk, x, attn_mask=attn_mask, reset_mask=reset_mask, delta_h_feat=None,
                diag_out=diag_out, layer_key=f"prelude.{li}" if diag_out is not None else None,
            )
            if self.dyn_pkm is not None and li == pkm_idx:
                x = self._run_dynpkm(x, delta_h_feat=None, stage="prelude", diag_out=diag_out)
        return self.prelude_norm(x)

    def _forward_core_step(
        self, h: torch.Tensor, e_anchor: torch.Tensor, delta_h: torch.Tensor, D_state: torch.Tensor,
        *, is_first: bool, attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None, diag_out: dict[str, Any] | None = None,
        step_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        core_step_idx = (0 if is_first else 1) if step_idx is None else int(step_idx)

        # 1. 阻尼正交锚点（v0.2.1 融合 NVRTC）或 0.5*(h+e) 收缩锚点（v0.2.0）+ 零参软地板 delta_h 路由特征
        if self.cfg.anchor_orth_decay > 0.0:
            h_in = fused_anchor_orth_decay_nvrtc(e_anchor, h, self.cfg.anchor_orth_decay)
        else:
            h_in = 0.5 * (h + e_anchor)
        dh_feat = _soft_floor_delta_h(delta_h, h.dtype)

        # 2. Core 层组：保持单层 _run_block 非嵌套重计算（防 MoE 计次翻倍）
        z = h_in
        for li, blk in enumerate(self.core):
            z = self._run_block(
                blk, z, attn_mask=attn_mask, reset_mask=reset_mask, delta_h_feat=dh_feat,
                diag_out=diag_out, layer_key=f"core.{li}" if diag_out is not None else None,
                core_step_idx=core_step_idx,
            )

        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ)
            if dz_pkm.dtype != z.dtype:
                dz_pkm = dz_pkm.to(dtype=z.dtype)
            z = self._run_dynpkm(
                z, delta_h_feat=dz_pkm, stage="core", diag_out=diag_out,
                core_step_idx=core_step_idx,
            )

        # 3. InfiLoop 后壳：融合 NVRTC 原语（移除多余外层 grad_ckpt），诊断期回退采集 gamma_r/s_r
        if diag_out is None:
            return fused_infiloop_post_core_nvrtc(
                z,
                h,
                D_state,
                self.infi_norm.weight,
                self.infi_scorer.weight,
                self.infi_scorer.bias,
                self.cfg.infi_beta,
                self.cfg.infi_unit_d1,
                core_step_idx,
                is_first=is_first,
                eps=self.infi_norm.eps,
                init_scale=self.infi_norm.init_scale,
            )

        h_f = h.float()
        raw_s = self.infi_scorer(self.infi_norm(z).float())
        s_r = torch.tanh(raw_s) if self.cfg.infi_unit_d1 else 2.0 * torch.tanh(raw_s / 2.0)
        e_r = torch.exp(s_r)
        if is_first:
            D_new = torch.ones_like(e_r) if self.cfg.infi_unit_d1 else e_r
            gamma_r, h_new_f = torch.ones_like(e_r), z.float()
        else:
            D_new = self.cfg.infi_beta * D_state + e_r
            gamma_r = e_r / D_new
            h_new_f = h_f + gamma_r * (z.float() - h_f)
        h_new = h_new_f.to(dtype=h.dtype)
        diag_out.setdefault("infi_gamma_r", []).append(float(gamma_r.mean().item()))
        diag_out.setdefault("infi_s_abs", []).append(float(s_r.abs().mean().item()))
        return h_new, h_new - h, D_new

    def _forward_coda(
        self, h: torch.Tensor, *, attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None, diag_out: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        for ci, blk in enumerate(self.coda):
            h = self._run_block(
                blk, h, attn_mask=attn_mask, reset_mask=reset_mask, delta_h_feat=None,
                diag_out=diag_out, layer_key=f"coda.{ci}" if diag_out is not None else None,
            )
        return self.norm_f(h)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        loop_steps: int | None = None,
        reset_mask: torch.Tensor | None = None,
        grad_scale: float | None = None,
        last_token_only: bool = False,
        _diag: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.sequence_len:
            raise ValueError(f"输入长度 {T} 超过模型 sequence_len {self.cfg.sequence_len}")

        if reset_mask is None and self.cfg.bos_id is not None:
            reset_mask = (idx == self.cfg.bos_id)
        mla_attn_mask = _build_doc_causal_mask(reset_mask, causal_tril=self._causal_tril)

        R = self.cfg.loop_steps if loop_steps is None else int(loop_steps)
        if R < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R}")

        # 1. Prelude + prelude_norm
        e_anchor = self._forward_prelude(
            idx, attn_mask=mla_attn_mask, reset_mask=reset_mask, diag_out=_diag
        )

        # 2. 时间齐次无界 Core 循环（收缩锚点 0.5*(h+e) + InfiLoop D_0=0）
        h = e_anchor
        delta_h = torch.zeros_like(h)
        D_state = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)
        h_loop1: torch.Tensor | None = None
        for r in range(R):
            h, delta_h, D_state = self._forward_core_step(
                h, e_anchor, delta_h, D_state,
                is_first=(r == 0),
                attn_mask=mla_attn_mask,
                reset_mask=reset_mask,
                diag_out=_diag,
                step_idx=r,
            )
            if r == 0:
                h_loop1 = h

        if _diag is not None and h_loop1 is not None:
            ef = e_anchor.float()
            h1f = h_loop1.float()
            hff = h.float()
            _diag["prelude_to_loop1_rel_diff"] = float(
                ((h1f - ef).norm() / (ef.norm() + 1e-6)).item()
            )
            _diag["core_rel_diff"] = float(
                ((hff - h1f).norm() / (h1f.norm() + 1e-6)).item()
            )
            e_norm2 = (ef * ef).sum(dim=-1, keepdim=True) + 1e-6
            proj_e = ((hff * ef).sum(dim=-1, keepdim=True) / e_norm2) * ef
            h_orth = (hff - proj_e).norm(dim=-1)
            e_norm = ef.norm(dim=-1) + 1e-6
            _diag["h_orth_ratio"] = float((h_orth / e_norm).mean().item())

        # 3. Coda + 输出头
        out_h = self._forward_coda(
            h, attn_mask=mla_attn_mask, reset_mask=reset_mask, diag_out=_diag
        )
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight

        if targets is not None:
            if self.matmul_fp8:
                loss = chunked_cross_entropy(
                    out_h.reshape(-1, out_h.size(-1)),
                    lm_weight,
                    targets.reshape(-1),
                    use_fp8=True,
                )
                if grad_scale is not None and float(grad_scale) != 1.0:
                    gs = float(grad_scale)
                    loss = loss * gs + loss.detach() * (1.0 - gs)
            else:
                loss = fused_cross_entropy_linear(
                    out_h.reshape(-1, out_h.size(-1)),
                    lm_weight,
                    targets.reshape(-1),
                    chunk_size=self.ce_chunk_size,
                    grad_scale=grad_scale,
                )
            return None, loss

        if last_token_only:
            out_h = out_h[:, -1:, :]
        logits = (
            F.linear(out_h, self.wte.weight.to(dtype=out_h.dtype))
            if self.cfg.tie_embeddings
            else self.lm_head(out_h)
        )
        return logits, None

    # 采样方法复刻 GPT 对外协议（保持零重复/惩罚语义完全一致）
    @torch.no_grad()
    def generate_iter(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        last_token_only: bool = True,
    ):
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.sequence_len:]
            logits, _ = self(idx_cond, loop_steps=loop_steps, last_token_only=last_token_only)
            assert logits is not None
            logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                GPT._apply_repetition_penalty(logits[0], idx_cond[0], repetition_penalty)
            if no_repeat_ngram_size > 0:
                GPT._ban_repeat_ngrams(idx_cond[0], logits[0], no_repeat_ngram_size)
            logits = logits / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            yield int(next_id.item())

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        last_token_only: bool = True,
    ) -> torch.Tensor:
        new_ids = list(self.generate_iter(
            idx, max_new_tokens,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            loop_steps=loop_steps,
            last_token_only=last_token_only,
        ))
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)


def build_loop_omni_model(model_cfg, compute_dtype: torch.dtype | None = None) -> LoopOmniModel:
    """由统一配置装配 LoopOmniModel（契约入口）。"""
    if model_cfg.vocab_size is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    raw = dict(DEFAULT_LOOP_OMNI_PARAMS)
    extra = getattr(model_cfg, "loop_omni", None) or {}
    raw.update(extra)
    valid_names = {f.name for f in fields(LoopOmniConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    cfg = LoopOmniConfig(
        sequence_len=model_cfg.sequence_len,
        vocab_size=model_cfg.vocab_size,
        n_embd=model_cfg.n_embd,
        n_head=model_cfg.n_head,
        head_dim=model_cfg.head_dim,
        **filtered,
    )
    model = LoopOmniModel(cfg, compute_dtype=compute_dtype)
    model.init_weights()
    return model
