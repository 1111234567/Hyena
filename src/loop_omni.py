# -*- coding: utf-8 -*-
r"""Loop-Omni-∞ 模型族实现（兼容主仓库基座契约，支持 50M 本地代理至旗舰扩展）。

核心机制（对齐 docs/loop_omni_infinity_master_spec.md）：
1. 三明治拓扑 `(P, C, D)` + **`3:1 KDA : MLA`** 混合架构（Prelude 与 Coda 为一次前向，
   Core 为时间齐次无步索引 $\phi(r)$ 循环，支持任意推理深度外推 `loop_steps >= 1`）；
2. **KDA（Key-Delta Attention）**：短因果 Conv1d + SiLU + L2-norm `q, k` + 低秩通道衰减
   $\alpha_t$ + $\beta_t$ + NVRTC CUDA C++ 递归核（C3 文档边界 `reset_mask` 清零 +
   C8 `init_state / final_state` 快照与影子步接口）；
3. **MLA + `4:1 GDLA` + `Post-SDPA Gate`（C4 硬红线：严禁 post-$W_{UK}$ 归一化）**：
   保留 `kv_norm(c_kv)` / `q_nope_norm` / `kr_norm`，潜空间吸收态 4:1 共享噪声头减法去噪，
   单次 $W_{UV}$ 投影 + 乘法 `Post-SDPA Gate` + 休眠 `MLA-Read-Gate`（初始偏置 `+2.0`），
   记录无梯度每头最大注意力 logit 供 `MuonClip` 独立缩放非共享权重（绝不动 `w_dkv`）；
4. **`AnchorRMSNorm`**：`scale = init_scale + w`（`w` 零初），Peri-LN 后置 Norm 锚定 DeepLoop
   缩放 $\beta_{\text{DL}} = 1 / \sqrt{8 N_{\text{eff}}}$；
5. **时间齐次 `InfiLoop` + 正交锚点重注入 + `Prelude-Anchored` 持久计划槽 $P_c$**：
   剔除历史态沿 Prelude 锚点 $e$ 的分量再重注入，6D 状态描述子 $\mathbf{u}_r$ + 零初 FiLM，
   内容门控流式指数残差；$P_c$ 严格右移 1 块零未来泄漏 + 读侧 `SlotSelfAttn` + 零初残差注入；
6. **`IsoExp` MoE + 3-Phase 无辅损动态偏置**：
   `F.grouped_mm` 零 CPU 同步组矩阵乘（CUDA BF16）+ CPU/任意形状回退；Core 路由拼接
   `[RMSNorm(h), RMSNorm(delta_h)]` 防跨轮塌缩。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .common import pick_compute_dtype, pick_device
from .kda_nvrtc import kda_recurrence
from .model import (
    GPT,
    Linear,
    apply_rotary,
    build_rotary,
    chunked_cross_entropy,
)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DEFAULT_LOOP_OMNI_PARAMS: dict[str, Any] = {
    "prelude_layers": 4,
    "core_layers": 4,
    "coda_layers": 4,
    "loop_steps": 4,
    "mla_every": 4,
    "mla_dc": 128,
    "mla_rope_dim": 32,
    "gdla_group": 4,
    "moe_shared": 1,
    "moe_shared_dim": 256,
    "moe_routed_pc": 6,
    "moe_routed_core": 24,
    "moe_routed_dim": 256,
    "moe_topk": 2,
    "tie_embeddings": True,
    "use_plan_slots": True,
    "plan_chunk_size": 32,
    "plan_slots": 4,
    "plan_dim": 64,
    "use_mtp": False,
    "mtp_weight": 0.1,
    "grad_checkpoint": False,
    "muon_clip_tau": 100.0,
    "router_bias_lr": 1e-3,
    "core_lr_scale": 0.5,
    "stars_weight": 0.0,
    "infi_beta": 0.9,
    "tau_default": 0.5,
}


@dataclass
class LoopOmniConfig:
    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    prelude_layers: int = 4
    core_layers: int = 4
    coda_layers: int = 4
    loop_steps: int = 4
    mla_every: int = 4
    mla_dc: int = 128
    mla_rope_dim: int = 32
    gdla_group: int = 4
    moe_shared: int = 1
    moe_shared_dim: int = 256
    moe_routed_pc: int = 6
    moe_routed_core: int = 24
    moe_routed_dim: int = 256
    moe_topk: int = 2
    tie_embeddings: bool = True
    use_plan_slots: bool = True
    plan_chunk_size: int = 32
    plan_slots: int = 4
    plan_dim: int = 64
    use_mtp: bool = False
    mtp_weight: float = 0.1
    grad_checkpoint: bool = False
    muon_clip_tau: float = 100.0
    router_bias_lr: float = 1e-3
    core_lr_scale: float = 0.5
    stars_weight: float = 0.0
    infi_beta: float = 0.9
    tau_default: float = 0.5
    bos_id: int | None = None

    @property
    def n_eff_layers(self) -> int:
        return self.prelude_layers + self.loop_steps * self.core_layers + self.coda_layers

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniConfig: n_embd / n_head 必须等于 head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: n_embd 与 head_dim 必须是 16 的倍数")
        if self.prelude_layers < 1 or self.core_layers < 1 or self.coda_layers < 1:
            raise ValueError("LoopOmniConfig: prelude / core / coda 层数必须均 >= 1")
        if self.loop_steps < 1:
            raise ValueError("LoopOmniConfig: loop_steps 必须 >= 1")
        if self.mla_every < 1:
            raise ValueError("LoopOmniConfig: mla_every 必须 >= 1")
        if self.mla_dc % 16 != 0 or self.mla_rope_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: mla_dc 与 mla_rope_dim 必须是 16 的倍数")
        if self.gdla_group < 1:
            raise ValueError("LoopOmniConfig: gdla_group 必须 >= 1")
        if self.moe_routed_pc < self.moe_topk or self.moe_routed_core < self.moe_topk:
            raise ValueError("LoopOmniConfig: moe_topk 不能大于路由专家数")
        if self.moe_shared_dim % 16 != 0 or self.moe_routed_dim % 16 != 0:
            raise ValueError("LoopOmniConfig: MoE 隐藏维必须是 16 的倍数")
        if self.plan_dim % 16 != 0 or self.plan_chunk_size < 1 or self.plan_slots < 1:
            raise ValueError("LoopOmniConfig: 计划槽参数不合法")


# ---------------------------------------------------------------------------
# 基础构件：AnchorRMSNorm、GQA SDPA、组矩阵乘 MoE
# ---------------------------------------------------------------------------

class AnchorRMSNorm(nn.Module):
    """锚定中心 RMSNorm：scale = init_scale + w（w 零初始化，免疫 WD 拉偏增益）。"""

    def __init__(self, dim: int, init_scale: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.init_scale = float(init_scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = (self.init_scale + self.weight).to(dtype=x.dtype)
        return F.rms_norm(x, (x.size(-1),), weight=scale, eps=self.eps)


def _causal_sdpa_rect(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      scale: float) -> torch.Tensor:
    """支持 GQA 与 QK/V 不等宽（如 d_c + d_r vs d_c）的因果 SDPA。"""
    enable_gqa = q.size(1) != k.size(1)
    if q.is_cuda:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
            )
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
    )


class _GroupedLinear(torch.autograd.Function):
    """基于 PyTorch F.grouped_mm 的零 CPU 同步组矩阵乘（CUDA BF16/FP16）。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        w_d = w.to(dtype=x.dtype)
        y = F.grouped_mm(x, w_d.transpose(-2, -1), offs=offs)
        ctx.save_for_backward(x, w, offs)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        dy_c = dy.contiguous()
        x_c = x.contiguous()
        w_d = w.to(dtype=dy_c.dtype)
        dx = F.grouped_mm(dy_c, w_d, offs=offs)
        dw = F.grouped_mm(dy_c.t(), x_c, offs=offs).to(dtype=w.dtype)
        return dx, dw, None


def _can_use_grouped_mm(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and hasattr(F, "grouped_mm")
        and x.size(0) > 0
    )


def _grouped_swiglu(xe: torch.Tensor, counts: torch.Tensor,
                    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
                    use_fp8: bool = False) -> torch.Tensor:
    """执行排序后按专家切段的 SwiGLU；CUDA BF16 零同步直走 F.grouped_mm。"""
    if _can_use_grouped_mm(xe) and not use_fp8:
        offs = torch.cumsum(counts, dim=0).to(torch.int32)
        g = _GroupedLinear.apply(xe, w_gate, offs)
        u = _GroupedLinear.apply(xe, w_up, offs)
        return _GroupedLinear.apply(F.silu(g) * u, w_down, offs)

    # CPU / FP32 / 实验 FP8 精确回退路径
    from .fp8 import fp8_linear
    outs: list[torch.Tensor] = []
    off = 0
    for e, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        xs = xe[off:off + c]
        off += c
        if use_fp8:
            g = fp8_linear(xs, w_gate[e])
            u = fp8_linear(xs, w_up[e])
            outs.append(fp8_linear(F.silu(g) * u, w_down[e]))
        else:
            wg = w_gate[e].to(dtype=xs.dtype)
            wu = w_up[e].to(dtype=xs.dtype)
            wd = w_down[e].to(dtype=xs.dtype)
            g = F.linear(xs, wg)
            u = F.linear(xs, wu)
            outs.append(F.linear(F.silu(g) * u, wd))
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

        self.wq = Linear(d, d, bias=False)
        self.wk = Linear(d, d, bias=False)
        self.wv = Linear(d, d, bias=False)
        self.wo = Linear(d, d, bias=False)

        # 低秩通道遗忘门 alpha_t & 输出门控（16 对齐）
        self.w_a1 = Linear(d, r_g, bias=False)
        self.w_a2 = Linear(r_g, d, bias=False)
        self.a_bias = nn.Parameter(torch.full((H, dh), 2.0, dtype=torch.float32))

        self.wg1 = Linear(d, r_g, bias=False)
        self.wg2 = Linear(r_g, d, bias=False)

        # 小输出维标量门保持标准 nn.Linear（不进入 FP8 检查）
        self.w_beta = nn.Linear(d, H, bias=True)

        # 短因果 depthwise 卷积 k=4（对 Q/K/V 做局部混合）
        self.q_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.k_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.v_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_conv[:, 0, -1] = 1.0
            self.k_conv[:, 0, -1] = 1.0
            self.v_conv[:, 0, -1] = 1.0

    def _causal_dwconv(self, x: torch.Tensor, w: torch.Tensor,
                       reset_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, d], w: [d, 1, 4]；遇 reset_mask (BOS) 自动屏蔽跨文档历史抽头 (C3)
        xt = x.transpose(1, 2)
        xp = F.pad(xt, (3, 0))
        wt = w.to(dtype=x.dtype)
        if reset_mask is None:
            return F.conv1d(xp, wt, groups=self.d_model).transpose(1, 2)

        # tap_keep[:, :, lag]: 过去 lag 步与当前 t 之间未经过 BOS reset 的掩码
        r_pad = F.pad(reset_mask.to(dtype=torch.bool), (3, 0), value=False)
        r0 = r_pad[:, 3:]                               # 当前步 t 是否 BOS
        k1 = (~r0)                                      # 步 t-1 合法 iff t 非 BOS
        k2 = k1 & (~r_pad[:, 2:-1])                     # 步 t-2 合法 iff t 与 t-1 均非 BOS
        k3 = k2 & (~r_pad[:, 1:-2])                     # 步 t-3 合法 iff t, t-1, t-2 均非 BOS
        tap_mask = torch.stack([k3, k2, k1, torch.ones_like(k1)], dim=-1).to(dtype=x.dtype)
        windows = xp.unfold(2, 4, 1) * tap_mask.unsqueeze(1)  # [B, d, T, 4]
        y = (windows * wt.squeeze(1).view(1, self.d_model, 1, 4)).sum(dim=-1)
        return y.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, _ = x.shape
        H, dh = self.n_head, self.head_dim

        q = F.silu(self._causal_dwconv(self.wq(x), self.q_conv, reset_mask=reset_mask))
        k = F.silu(self._causal_dwconv(self.wk(x), self.k_conv, reset_mask=reset_mask))
        v = F.silu(self._causal_dwconv(self.wv(x), self.v_conv, reset_mask=reset_mask))

        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)

        # FP32 L2 归一化保证 Delta 特征投影谱稳态
        q_f = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k_f = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        v_f = v.float()

        a_logits = self.w_a2(F.silu(self.w_a1(x))).view(B, T, H, dh).transpose(1, 2).float()
        alpha = torch.sigmoid(a_logits + self.a_bias.view(1, H, 1, dh))
        beta = torch.sigmoid(self.w_beta(x.float())).transpose(1, 2)  # [B, H, T]

        rec_out, final_state = kda_recurrence(
            q_f, k_f, v_f, alpha, beta,
            reset_mask=reset_mask,
            init_state=init_state,
            return_final_state=return_state,
        )
        y = rec_out.transpose(1, 2).reshape(B, T, self.d_model).to(dtype=x.dtype)
        gate = torch.sigmoid(self.wg2(F.silu(self.wg1(x))))
        out = self.wo(y * gate)
        return out, final_state


# ---------------------------------------------------------------------------
# 注意力 2：MLA + 4:1 GDLA + Post-SDPA Gate + 无 k_nope_norm + MuonClip
# ---------------------------------------------------------------------------

class MLAAttention(nn.Module):
    """Multi-Head Latent Attention with 4:1 GDLA & Post-SDPA Gate（无 k_nope_norm）。"""

    def __init__(self, cfg: LoopOmniConfig, rope_dim: int):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        dc = cfg.mla_dc
        dr = int(rope_dim)
        n_noise = max(1, H // cfg.gdla_group)

        self.n_head = H
        self.head_dim = dh
        self.dc = dc
        self.rope_dim = dr
        self.gdla_group = H // n_noise
        self.n_noise = n_noise
        self.attn_scale = 1.0 / math.sqrt(dh + max(dr, 0))

        # 共享潜压缩投影 w_dkv（MuonClip 绝不缩放此矩阵！）
        self.w_dkv = Linear(d, dc + dr, bias=False)
        self.kv_norm = AnchorRMSNorm(dc, init_scale=1.0)
        self.q_nope_norm = AnchorRMSNorm(H * dh, init_scale=1.0)
        self.q2_norm = AnchorRMSNorm(n_noise * dc, init_scale=1.0)
        self.kr_norm = AnchorRMSNorm(dr, init_scale=1.0) if dr > 0 else None

        # 主查询 & KV 升维投影（全 16 对齐）
        self.w_q_nope = Linear(d, H * dh, bias=False)
        self.w_uk = Linear(dc, H * dh, bias=False)
        self.w_uv = Linear(dc, H * dh, bias=False)
        # 4:1 共享潜空间去噪查询 Q2
        self.w_q2_abs = Linear(d, n_noise * dc, bias=False)

        if dr > 0:
            self.w_q_rope = Linear(d, H * dr, bias=False)
            self.w_q2_rope = Linear(d, n_noise * dr, bias=False)
        else:
            self.w_q_rope = None
            self.w_q2_rope = None

        # 潜减法系数 lambda_h & Post-SDPA 外部乘法门 + 休眠 MLA-Read-Gate (C15)
        self.w_lambda = nn.Linear(d, H, bias=True)
        self.w_gate = Linear(d, H * dh, bias=False)
        self.mla_read_gate = nn.Parameter(torch.full((H,), 2.0, dtype=torch.float32))
        self.wo = Linear(H * dh, d, bias=False)

        # 追踪训练期各头最大 pre-softmax logit，供 MuonClip 使用
        self.register_buffer("_max_logit", torch.zeros(H, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def _track_max_logit(self, q_full: torch.Tensor, k_full: torch.Tensor) -> None:
        # 分块无梯度计算精确因果最大 logit，避免物化完整 T×T 注意力矩阵
        B, H, T, _ = q_full.shape
        kf = k_full.float()
        blk = 256
        head_max = torch.zeros(H, dtype=torch.float32, device=q_full.device)
        for s in range(0, T, blk):
            e = min(T, s + blk)
            qb = q_full[:, :, s:e, :].float()
            ke = kf[:, :, :e, :]
            dots = torch.matmul(qb, ke.transpose(-2, -1)) * self.attn_scale
            q_idx = torch.arange(s, e, device=q_full.device)[:, None]
            k_idx = torch.arange(0, e, device=q_full.device)[None, :]
            dots = dots.masked_fill(k_idx > q_idx, float("-inf"))
            cur = dots.amax(dim=(0, 2, 3)).clamp_min(0.0)
            head_max = torch.maximum(head_max, cur)
        self._max_logit.copy_(torch.maximum(self._max_logit, head_max))

    @torch.no_grad()
    def apply_muon_clip(self, tau: float) -> bool:
        """MLA 专属 MuonClip (QK-Clip)：超阈值头独立缩非共享 Q/UK，绝不动 w_dkv！"""
        if tau <= 0:
            self._max_logit.zero_()
            return False
        smax = self._max_logit
        over = smax > tau
        if not bool(over.any().item()):
            self._max_logit.zero_()
            return False

        gamma = torch.where(over, tau / smax.clamp_min(1e-6), torch.ones_like(smax))
        sqrt_g = torch.sqrt(gamma).view(self.n_head, 1, 1)
        H, dh, dc = self.n_head, self.head_dim, self.dc

        wqn = self.w_q_nope.weight.view(H, dh, -1)
        wqn.mul_(sqrt_g.to(wqn.dtype))

        wuk = self.w_uk.weight.view(H, dh, dc)
        wuk.mul_(sqrt_g.to(wuk.dtype))

        if self.w_q_rope is not None and self.rope_dim > 0:
            wqr = self.w_q_rope.weight.view(H, self.rope_dim, -1)
            wqr.mul_(gamma.view(H, 1, 1).to(wqr.dtype))

        self._max_logit.zero_()
        return True

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, dh, dc, dr = self.n_head, self.head_dim, self.dc, self.rope_dim

        kv = self.w_dkv(x)
        c_kv = self.kv_norm(kv[..., :dc])  # 唯一 KV 潜在表达（无 post-W_UK norm！）

        q_nope = self.q_nope_norm(self.w_q_nope(x)).view(B, T, H, dh)
        w_uk_view = self.w_uk.weight.to(dtype=x.dtype).view(H, dh, dc)
        # 吸收态：q_abs = q_nope @ W_UK -> [B, H, T, dc]
        q_abs = torch.einsum("bthd,hdc->bhtc", q_nope, w_uk_view)

        q2_abs = self.q2_norm(self.w_q2_abs(x)).view(B, T, self.n_noise, dc).transpose(1, 2)

        c_kv_h = c_kv.unsqueeze(1)  # [B, 1, T, dc]
        if dr > 0 and self.w_q_rope is not None and self.kr_norm is not None:
            if cos is None or sin is None:
                raise ValueError("Partial-RoPE MLA 需要预计算的 cos/sin")
            k_rope = self.kr_norm(kv[..., dc:]).unsqueeze(1)  # [B, 1, T, dr]
            q_rope = self.w_q_rope(x).view(B, T, H, dr).transpose(1, 2)
            q2_rope = self.w_q2_rope(x).view(B, T, self.n_noise, dr).transpose(1, 2)
            k_rope = apply_rotary(k_rope, cos, sin)
            q_rope = apply_rotary(q_rope, cos, sin)
            q2_rope = apply_rotary(q2_rope, cos, sin)

            q1_full = torch.cat([q_abs, q_rope], dim=-1)
            q2_full = torch.cat([q2_abs, q2_rope], dim=-1)
            k_full = torch.cat([c_kv_h, k_rope], dim=-1)
        else:
            q1_full = q_abs
            q2_full = q2_abs
            k_full = c_kv_h

        if self.training and torch.is_grad_enabled() and self.gdla_group >= 1:
            self._track_max_logit(q1_full, k_full)

        # 潜空间 SDPA：输出留在 dc=128 潜维，只调用一次 W_UV
        o1_lat = _causal_sdpa_rect(q1_full, k_full, c_kv_h, scale=self.attn_scale)
        o2_lat = _causal_sdpa_rect(q2_full, k_full, c_kv_h, scale=self.attn_scale)
        if self.n_noise != H:
            o2_lat = o2_lat.repeat_interleave(self.gdla_group, dim=1)

        lam = torch.sigmoid(self.w_lambda(x.float())).transpose(1, 2).unsqueeze(-1).to(x.dtype)
        o_lat = o1_lat - lam * o2_lat  # [B, H, T, dc]

        w_uv_view = self.w_uv.weight.to(dtype=x.dtype).view(H, dh, dc)
        o_head = torch.einsum("bhtc,hdc->bthd", o_lat, w_uv_view)  # [B, T, H, dh]

        gate = torch.sigmoid(self.w_gate(x)).view(B, T, H, dh)
        read_gate = torch.sigmoid(self.mla_read_gate).view(1, 1, H, 1).to(dtype=x.dtype)
        o_gated = (o_head * gate * read_gate).reshape(B, T, H * dh)
        return self.wo(o_gated)


# ---------------------------------------------------------------------------
# MoE：IsoExp 等曝光专家层 + 3-Phase 无辅损均衡
# ---------------------------------------------------------------------------

class IsoExpMoE(nn.Module):
    """IsoExp MoE：1 共享 SwiGLU + N_r 路由 SwiGLU（支持 3-Phase 偏置）。"""

    def __init__(self, d_model: int, n_shared: int, d_shared: int,
                 n_routed: int, d_routed: int, topk: int, *,
                 is_core: bool, bias_lr: float):
        super().__init__()
        self.d_model = d_model
        self.n_shared = n_shared
        self.d_shared = n_shared * d_shared
        self.n_routed = n_routed
        self.d_routed = d_routed
        self.topk = topk
        self.is_core = is_core
        self.bias_lr = float(bias_lr)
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

        n_phases = 3 if is_core else 1
        self.register_buffer("expert_bias", torch.zeros(n_phases, n_routed, dtype=torch.float32))
        self.register_buffer(
            "_phase_counts", torch.zeros(n_phases, n_routed, dtype=torch.long), persistent=False
        )

    @torch.no_grad()
    def update_bias(self) -> None:
        """Aux-loss-free 3-Phase 偏置微调：低频专家加偏置，过载专家减偏置。"""
        if self.bias_lr <= 0.0:
            self._phase_counts.zero_()
            return
        for p in range(self._phase_counts.size(0)):
            cnt = self._phase_counts[p].float()
            tot = cnt.sum()
            if float(tot.item()) > 0.0:
                avg = tot / float(self.n_routed)
                self.expert_bias[p].add_(self.bias_lr * torch.sign(avg - cnt))
        self._phase_counts.zero_()

    def forward(
        self,
        x: torch.Tensor,
        *,
        delta_h_norm: torch.Tensor | None = None,
        phase: int = 0,
        router_bias_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d = x.shape
        N = B * T
        x_flat = x.reshape(N, d)

        if self.is_core:
            if delta_h_norm is None:
                delta_flat = torch.zeros_like(x_flat)
            else:
                delta_flat = delta_h_norm.reshape(N, d)
            r_in = torch.cat([x_flat, delta_flat], dim=-1).float()
        else:
            r_in = x_flat.float()

        p_idx = phase if self.is_core else 0
        logits = self.router(r_in)  # [N, N_r] FP32
        sel_scores = logits + self.expert_bias[p_idx].unsqueeze(0)
        if router_bias_ext is not None:
            sel_scores = sel_scores + router_bias_ext.float().reshape(-1, self.n_routed)

        _, topk_idx = sel_scores.topk(self.topk, dim=-1)  # [N, k]
        raw_sig = torch.sigmoid(logits).gather(-1, topk_idx)
        weights = raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)

        flat_idx = topk_idx.reshape(-1)
        flat_w = weights.reshape(-1)
        tok_idx = torch.arange(N, device=x.device).repeat_interleave(self.topk)

        counts = torch.bincount(flat_idx, minlength=self.n_routed)
        if self.training and torch.is_grad_enabled():
            self._phase_counts[p_idx].add_(counts)

        order = torch.argsort(flat_idx, stable=True)
        tok_ord = tok_idx[order]
        w_ord = flat_w[order]
        xe = x_flat[tok_ord]

        out_ord = _grouped_swiglu(
            xe, counts, self.w_gate, self.w_up, self.w_down, use_fp8=self.use_fp8
        )
        out_weighted = (out_ord * w_ord.unsqueeze(-1).to(dtype=out_ord.dtype)).to(dtype=x_flat.dtype)

        y_routed = torch.zeros_like(x_flat)
        y_routed.index_add_(0, tok_ord, out_weighted)
        y_routed = y_routed.view(B, T, d)

        if self.d_shared > 0:
            y_shared = self.w_s_down(F.silu(self.w_s_gate(x)) * self.w_s_up(x))
            return y_shared + y_routed
        return y_routed


# ---------------------------------------------------------------------------
# Transformer 混合块（Peri-LN + KDA/MLA + IsoExp MoE）
# ---------------------------------------------------------------------------

class LoopOmniBlock(nn.Module):
    def __init__(self, cfg: LoopOmniConfig, *, use_mla: bool, rope_dim: int,
                 is_core: bool, use_coda_norm: bool = False):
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
        self.moe = IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=cfg.moe_shared_dim,
            n_routed=n_routed,
            d_routed=cfg.moe_routed_dim,
            topk=cfg.moe_topk,
            is_core=is_core,
            bias_lr=cfg.router_bias_lr,
        )
        _ = use_coda_norm

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        delta_h_norm: torch.Tensor | None = None,
        phase: int = 0,
        router_bias_ext: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xn = self.pre_attn_norm(x)
        if self.use_mla:
            attn_out = self.attn(xn, cos=cos, sin=sin)
        else:
            attn_out, _ = self.attn(xn, reset_mask=reset_mask)
        x = x + self.post_attn_norm(attn_out)

        mn = self.pre_mlp_norm(x)
        moe_out = self.moe(
            mn,
            delta_h_norm=delta_h_norm,
            phase=phase,
            router_bias_ext=router_bias_ext,
        )
        return x + self.post_mlp_norm(moe_out)


# ---------------------------------------------------------------------------
# Prelude-Anchored 块级持久计划槽 P_c（严格右移 1 块：零未来泄漏）
# ---------------------------------------------------------------------------

class PreludePlanSlots(nn.Module):
    """块级因果线性扫描计划槽 + 读侧 SlotSelfAttn + 零初残差注入。"""

    def __init__(self, cfg: LoopOmniConfig):
        super().__init__()
        self.chunk_size = cfg.plan_chunk_size
        self.n_slots = cfg.plan_slots
        self.plan_dim = cfg.plan_dim
        self.d_model = cfg.n_embd

        self.in_norm = AnchorRMSNorm(2 * cfg.n_embd, init_scale=1.0)
        self.u_proj = nn.Linear(2 * cfg.n_embd, cfg.plan_slots * cfg.plan_dim, bias=False)
        self.alpha_proj = nn.Linear(cfg.plan_dim, cfg.plan_dim, bias=False)
        self.alpha_bias = nn.Parameter(
            torch.linspace(0.5, 4.5, cfg.plan_slots, dtype=torch.float32).unsqueeze(-1)
        )

        # 读侧 SlotSelfAttn（只在各块的 M_p 槽之间做非线性子目标仲裁，零跨块泄漏）
        self.slot_norm = AnchorRMSNorm(cfg.plan_dim, init_scale=1.0)
        self.slot_qkv = nn.Linear(cfg.plan_dim, 3 * cfg.plan_dim, bias=False)
        self.slot_proj = nn.Linear(cfg.plan_dim, cfg.plan_dim, bias=False)
        self.pool_proj = nn.Linear(cfg.plan_slots * cfg.plan_dim, cfg.plan_dim, bias=False)

        # 零初始化残差门，Step-0 精确等价于恒等透传
        self.out_proj = Linear(cfg.plan_dim, cfg.n_embd, bias=False)
        self.lambda_plan = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self, e_prelude: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入 Prelude 锚点 e [B, T, d]；返回 (零初残差 [B, T, d], 计划摘要 [B, T, d_p])。"""
        B, T, d = e_prelude.shape
        C = self.chunk_size
        pad = (C - (T % C)) % C
        if pad > 0:
            e_pad = F.pad(e_prelude, (0, 0, 0, pad))
        else:
            e_pad = e_prelude
        n_chunks = e_pad.size(1) // C
        # 块内均值摘要 E_c（注：后续严格右移 1 块再读取，token t 所属块均值永不回流给块内）
        E_c = e_pad.view(B, n_chunks, C, d).mean(dim=2)  # [B, n_chunks, d]
        E_prev = F.pad(E_c[:, :-1, :], (0, 0, 1, 0))
        delta_pre = E_c - E_prev
        feat = self.in_norm(torch.cat([E_c, delta_pre], dim=-1)).float()

        U = self.u_proj(feat).view(B, n_chunks, self.n_slots, self.plan_dim)
        alpha = torch.sigmoid(self.alpha_proj(U) + self.alpha_bias.view(1, 1, self.n_slots, 1))

        # 因果线性扫描（长度 n_chunks <= ~32），保存并严格右移 1 块
        p_state = torch.zeros(B, self.n_slots, self.plan_dim, dtype=torch.float32, device=e_prelude.device)
        shifted_list: list[torch.Tensor] = [p_state]
        for c in range(n_chunks - 1):
            a_c = alpha[:, c]
            u_c = U[:, c]
            p_state = a_c * p_state + (1.0 - a_c) * u_c
            shifted_list.append(p_state)
        P_shifted = torch.stack(shifted_list, dim=1)  # [B, n_chunks, M_p, d_p]

        # 读侧槽间自注意（各块独立）
        pn = self.slot_norm(P_shifted)
        q, k, v = self.slot_qkv(pn).chunk(3, dim=-1)
        attn_sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.plan_dim)
        attn_p = torch.softmax(attn_sc, dim=-1)
        P_arb = P_shifted + self.slot_proj(torch.matmul(attn_p, v))

        p_chunk_vec = self.pool_proj(P_arb.reshape(B, n_chunks, self.n_slots * self.plan_dim))
        p_tok = p_chunk_vec.unsqueeze(2).expand(B, n_chunks, C, self.plan_dim).reshape(B, n_chunks * C, self.plan_dim)
        p_tok = p_tok[:, :T, :]

        res = (torch.tanh(self.lambda_plan) * self.out_proj(p_tok.to(dtype=e_prelude.dtype))).to(dtype=e_prelude.dtype)
        return res, p_tok


# ---------------------------------------------------------------------------
# 主模型 LoopOmniModel
# ---------------------------------------------------------------------------

def _stage_mla_flags(n_layers: int, mla_every: int, *, force_nope_last: bool = False) -> list[tuple[bool, bool]]:
    """返回每层 `(is_mla, is_nope)`；严格对齐 (4,4,4) + mla_every=4 -> L3/L7 RoPE-MLA, L11 NoPE-MLA。"""
    flags = []
    for i in range(n_layers):
        is_mla = ((i + 1) % mla_every == 0)
        is_nope = bool(force_nope_last and is_mla and i == n_layers - 1)
        flags.append((is_mla, is_nope))
    return flags


class LoopOmniModel(nn.Module):
    """Loop-Omni-∞ 统一主干模型（兼容 src.train / evaluate / sample / generate）。"""

    def __init__(self, cfg: LoopOmniConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        )
        self.matmul_fp8 = False

        d = cfg.n_embd
        self.wte = nn.Embedding(cfg.vocab_size, d)

        # Prelude / Core / Coda 三明治层组
        pre_flags = _stage_mla_flags(cfg.prelude_layers, cfg.mla_every, force_nope_last=False)
        core_flags = _stage_mla_flags(cfg.core_layers, cfg.mla_every, force_nope_last=False)
        coda_flags = _stage_mla_flags(cfg.coda_layers, cfg.mla_every, force_nope_last=True)

        self.prelude = nn.ModuleList([
            LoopOmniBlock(cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=False)
            for is_mla, is_nope in pre_flags
        ])
        self.core = nn.ModuleList([
            LoopOmniBlock(cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=True)
            for is_mla, is_nope in core_flags
        ])
        self.coda = nn.ModuleList([
            LoopOmniBlock(cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=False, use_coda_norm=True)
            for is_mla, is_nope in coda_flags
        ])

        # 时间齐次 InfiLoop + 6D u_r + 零初 FiLM 调制器
        self.delta_norm = AnchorRMSNorm(d, init_scale=1.0)
        plan_extra = cfg.plan_dim if cfg.use_plan_slots else 0
        film_in = 6 + d + plan_extra
        film_h = 128
        self.film_net = nn.Sequential(
            nn.Linear(film_in, film_h, bias=True),
            nn.SiLU(),
            nn.Linear(film_h, 2 * d, bias=True),
        )
        self.infi_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.infi_scorer = nn.Linear(d, 1, bias=True)

        # Prelude-Anchored 持久计划槽 P_c（可选）
        self.plan_slots = PreludePlanSlots(cfg) if cfg.use_plan_slots else None

        # Step-0 休眠头接口（SV-Halt / 能量头 / 事前预算头）
        self.halt_head = nn.Linear(d, 1, bias=True)
        self.energy_head = nn.Linear(d, 1, bias=True)
        self.budget_head = nn.Linear(d, 5, bias=True)

        # 可选 1L KDA-MTP (D=1)
        if cfg.use_mtp:
            self.mtp_proj = Linear(2 * d, d, bias=False)
            self.mtp_block = LoopOmniBlock(cfg, use_mla=False, rope_dim=0, is_core=False)
            self.mtp_norm = AnchorRMSNorm(d, init_scale=1.0)
        else:
            self.mtp_proj = None
            self.mtp_block = None
            self.mtp_norm = None

        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        if cfg.mla_rope_dim > 0:
            cos, sin = build_rotary(cfg.sequence_len, cfg.mla_rope_dim)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            self.cos = None
            self.sin = None

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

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
                nn.init.constant_(p, 2.0)
            elif name.endswith(".mla_read_gate"):
                nn.init.constant_(p, 2.0)
            elif name.endswith(".lambda_plan"):
                nn.init.zeros_(p)
            elif name.endswith("alpha_bias"):
                continue  # 线性区间 [0.5, 4.5] 已设定
            elif name.endswith("wo.weight") or name.endswith("w_s_down.weight") or name.endswith("w_down"):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

        # FiLM 末层严格零初始化：Step-0 等价恒等调制 (scale=1, shift=0)
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)
        # InfiLoop scorer 零初，initial s_r = 0 -> e_r = 1
        nn.init.zeros_(self.infi_scorer.weight)
        nn.init.zeros_(self.infi_scorer.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

    @torch.no_grad()
    def post_step(self) -> None:
        """训练步结束钩子：执行 MLA MuonClip (QK-Clip) 与 MoE 3-Phase 偏置更新。"""
        for m in self.modules():
            if isinstance(m, MLAAttention):
                m.apply_muon_clip(self.cfg.muon_clip_tau)
            elif isinstance(m, IsoExpMoE):
                m.update_bias()

    def _run_block(self, blk: LoopOmniBlock, x: torch.Tensor, *,
                   reset_mask: torch.Tensor | None,
                   delta_h_norm: torch.Tensor | None,
                   phase: int,
                   router_bias_ext: torch.Tensor | None) -> torch.Tensor:
        if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled():
            return grad_ckpt(
                lambda h_in: blk(
                    h_in,
                    cos=self.cos,
                    sin=self.sin,
                    reset_mask=reset_mask,
                    delta_h_norm=delta_h_norm,
                    phase=phase,
                    router_bias_ext=router_bias_ext,
                ),
                x,
                use_reentrant=False,
            )
        return blk(
            x,
            cos=self.cos,
            sin=self.sin,
            reset_mask=reset_mask,
            delta_h_norm=delta_h_norm,
            phase=phase,
            router_bias_ext=router_bias_ext,
        )

    def _forward_core_step(
        self,
        h: torch.Tensor,
        e_anchor: torch.Tensor,
        delta_h: torch.Tensor,
        rho_prev: torch.Tensor,
        kappa_prev: torch.Tensor,
        gamma_prev: torch.Tensor,
        D_state: torch.Tensor,
        *,
        is_first: bool,
        phase: int,
        tau: float,
        backtrack_flag: float,
        plan_res: torch.Tensor | None,
        plan_ctx: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        router_bias_ext: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        # 1. 正交锚点重注入（FP32 保持长程正交精度）
        e_f = e_anchor.float()
        h_f = h.float()
        e_norm2 = (e_f * e_f).sum(dim=-1, keepdim=True) + 1e-6
        proj = (h_f * e_f).sum(dim=-1, keepdim=True) / e_norm2
        h_tilde = (h_f - proj * e_f + e_f).to(dtype=h.dtype)

        if plan_res is not None:
            h_in = h_tilde + plan_res
        else:
            h_in = h_tilde

        # 2. 时间齐次 6D 状态描述子 + 零初 FiLM（严禁步索引 phi(r)）
        delta_norm = self.delta_norm(delta_h)
        b_init = torch.full((B, T, 1), 1.0 if is_first else 0.0, dtype=torch.float32, device=h.device)
        tau_t = torch.full((B, T, 1), float(tau), dtype=torch.float32, device=h.device)
        bt_t = torch.full((B, T, 1), float(backtrack_flag), dtype=torch.float32, device=h.device)
        u_r = torch.cat([
            b_init,
            torch.log(rho_prev.clamp_min(1e-4)),
            kappa_prev,
            gamma_prev,
            tau_t,
            bt_t,
        ], dim=-1)  # [B, T, 6]

        parts = [u_r, delta_norm.float()]
        if plan_ctx is not None:
            parts.append(plan_ctx.float())
        film_raw = self.film_net(torch.cat(parts, dim=-1)).to(dtype=h.dtype)
        film_scale, film_shift = film_raw.chunk(2, dim=-1)
        z = h_in * (1.0 + film_scale) + film_shift

        # 3. 执行 Core 4 层（不共享层内权重，时间跨步共享整组 Core）
        for blk in self.core:
            z = self._run_block(
                blk, z,
                reset_mask=reset_mask,
                delta_h_norm=delta_norm,
                phase=phase,
                router_bias_ext=router_bias_ext,
            )

        # 4. InfiLoop 内容门控流式残差
        s_r = self.infi_scorer(self.infi_norm(z).float()).clamp(-10.0, 10.0)
        e_r = torch.exp(s_r)
        D_new = self.cfg.infi_beta * D_state + e_r
        gamma_r = e_r / (D_new + 1e-6)
        h_new_f = h_f + gamma_r * (z.float() - h_f)
        h_new = h_new_f.to(dtype=h.dtype)

        new_delta = h_new - h
        nd_f = new_delta.float()
        nh_f = h_new_f
        rho_new = nd_f.norm(dim=-1, keepdim=True) / (nh_f.norm(dim=-1, keepdim=True) + 1e-6)
        if is_first:
            kappa_new = torch.zeros_like(rho_new)
        else:
            df_prev = delta_h.float()
            kappa_new = (nd_f * df_prev).sum(dim=-1, keepdim=True) / (
                nd_f.norm(dim=-1, keepdim=True) * df_prev.norm(dim=-1, keepdim=True) + 1e-6
            )

        return (
            h_new,
            new_delta,
            rho_new.detach(),
            kappa_new.detach(),
            gamma_r.detach(),
            D_new,
        )

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        loop_steps: int | None = None,
        tau: float | None = None,
        router_bias_ext: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        B, T = idx.shape
        if T > self.cfg.sequence_len:
            raise ValueError(f"输入长度 {T} 超过模型 sequence_len {self.cfg.sequence_len}")

        if reset_mask is None and self.cfg.bos_id is not None:
            reset_mask = (idx == self.cfg.bos_id)

        R = self.cfg.loop_steps if loop_steps is None else int(loop_steps)
        if R < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R}")
        tau_val = self.cfg.tau_default if tau is None else float(tau)

        x = self.wte(idx)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)

        # ---- 1. Prelude ----
        for blk in self.prelude:
            x = self._run_block(
                blk, x,
                reset_mask=reset_mask,
                delta_h_norm=None,
                phase=0,
                router_bias_ext=None,
            )
        e_anchor = x

        # ---- 2. Prelude-Anchored 计划槽 P_c（可选）----
        if self.plan_slots is not None:
            plan_res, plan_ctx = self.plan_slots(e_anchor)
        else:
            plan_res, plan_ctx = None, None

        # ---- 3. 时间齐次无界 Core 循环 ----
        h = e_anchor
        delta_h = torch.zeros_like(h)
        rho_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
        kappa_prev = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)
        gamma_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
        D_state = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)

        h_loop1 = None
        for r in range(R):
            phase = 0 if r == 0 else (2 if r == R - 1 else 1)
            h, delta_h, rho_prev, kappa_prev, gamma_prev, D_state = self._forward_core_step(
                h, e_anchor, delta_h, rho_prev, kappa_prev, gamma_prev, D_state,
                is_first=(r == 0),
                phase=phase,
                tau=tau_val,
                backtrack_flag=0.0,
                plan_res=plan_res,
                plan_ctx=plan_ctx,
                reset_mask=reset_mask,
                router_bias_ext=router_bias_ext,
            )
            if r == 0:
                h_loop1 = h
        h_core_final = h

        # ---- 4. Coda ----
        h_coda_mid = None
        mid_idx = max(0, len(self.coda) // 2 - 1)
        for ci, blk in enumerate(self.coda):
            h = self._run_block(
                blk, h,
                reset_mask=reset_mask,
                delta_h_norm=None,
                phase=0,
                router_bias_ext=None,
            )
            if ci == mid_idx:
                h_coda_mid = h

        out_h = self.norm_f(h)
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight

        if targets is not None:
            loss = chunked_cross_entropy(
                out_h.reshape(-1, out_h.size(-1)),
                lm_weight,
                targets.reshape(-1),
                use_fp8=self.matmul_fp8,
            )
            if self.cfg.use_mtp and self.mtp_block is not None and T > 1:
                next_emb = self.wte(targets[:, :-1]).to(dtype=self.compute_dtype)
                mtp_in = self.mtp_proj(torch.cat([out_h[:, :-1, :], next_emb], dim=-1))
                mtp_rm = reset_mask[:, 1:] if reset_mask is not None else None
                mtp_h = self.mtp_norm(
                    self.mtp_block(
                        mtp_in, cos=self.cos, sin=self.sin,
                        reset_mask=mtp_rm, delta_h_norm=None, phase=0, router_bias_ext=None,
                    )
                )
                mtp_loss = chunked_cross_entropy(
                    mtp_h.reshape(-1, mtp_h.size(-1)),
                    lm_weight,
                    targets[:, 1:].reshape(-1),
                    use_fp8=self.matmul_fp8,
                )
                loss = loss + float(self.cfg.mtp_weight) * mtp_loss
            if not return_aux:
                return None, loss
            aux = {
                "h_loop1": h_loop1,
                "h_core_final": h_core_final,
                "h_coda_mid": h_coda_mid,
                "halt_logit": self.halt_head(h_core_final.float()),
                "energy": self.energy_head(h_core_final.float()),
                "budget_prior": self.budget_head(e_anchor[:, -1, :].float()),
            }
            return None, loss, aux

        logits = (
            F.linear(out_h, self.wte.weight.to(dtype=out_h.dtype))
            if self.cfg.tie_embeddings
            else self.lm_head(out_h)
        )
        if not return_aux:
            return logits, None
        aux = {
            "h_loop1": h_loop1,
            "h_core_final": h_core_final,
            "h_coda_mid": h_coda_mid,
            "halt_logit": self.halt_head(h_core_final.float()),
            "energy": self.energy_head(h_core_final.float()),
            "budget_prior": self.budget_head(e_anchor[:, -1, :].float()),
        }
        return logits, None, aux

    # 采样方法复刻 GPT 对外协议（保持零重复/惩罚语义完全一致）
    @torch.no_grad()
    def generate_iter(self, idx: torch.Tensor, max_new_tokens: int,
                      temperature: float = 1.0, top_k: int | None = None,
                      repetition_penalty: float = 1.0,
                      no_repeat_ngram_size: int = 0,
                      loop_steps: int | None = None):
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.sequence_len:]
            logits, _ = self(idx_cond, loop_steps=loop_steps)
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
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 no_repeat_ngram_size: int = 0,
                 loop_steps: int | None = None) -> torch.Tensor:
        new_ids = list(self.generate_iter(
            idx, max_new_tokens,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            loop_steps=loop_steps,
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
