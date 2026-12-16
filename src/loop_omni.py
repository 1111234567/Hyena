# -*- coding: utf-8 -*-
r"""Loop-Omni-∞ 模型族实现（兼容主仓库基座契约，支持 50M 本地代理至 8.3B 旗舰扩展）。

核心机制（严格对齐 docs/loop_omni_infinity_master_spec.md）：
1. 三明治拓扑 `(P, C, D)` + **`3:1 KDA : MLA`** 混合架构（Prelude 与 Coda 一次前向，
   Prelude 出口强制 `prelude_norm`，Core 为时间齐次无步索引 $\phi(r)$ 循环）；
   `(4,8,4)` 严格按全局 MLA 序偶 RoPE 奇 NoPE（`L3/L11 RoPE, L7/L15 NoPE`），
   `50M (4,4,4)` 保持 `L3/L7 RoPE, L11 NoPE`；
2. **KDA（Key-Delta Attention）**：1D `(H * d_h,)` 多尺度对数间距初始化 `a_bias`、
   移位累加零 `unfold` C3 因果 `dwconv (k=4)`、FP32 `L2-norm`、NVRTC CUDA C++ 递归核；
3. **MLA + 因子化 `4:1 GDLA` + `Post-SDPA Gate`（C4 硬红线）**：
   彻底移除 post-$W_Q$/post-$W_{UK}$ Norm（仅留 `PreAttnNorm` + `kv_norm` + `kr_norm`），
   $Q_2$ 因子化 `w_q2_nope + w_uk2` 与 $Q_1$ 共用 `scale = 1 / sqrt(d_h + d_r)`，
   `w_lambda` 偏置冷启 `-2.0`，Core 专属条件 `MLA-Read-Gate`，C3 文档块对角因果掩码，
   无同步 `MuonClip` 同步追踪与缩放 $Q_1/Q_2$（绝不动 `w_dkv / kv_norm / kr_norm`）；
4. **有界零初 AdaLN + `InfiLoop` 双保险**：
   `u_r[1]` 显式 `clamp(log(rho + 1e-4), -6.0, +2.0)`，`film_net` 末层零初输出
   `0.5 * tanh(...)` 仅作用于 Core 块内归一化子层支路；`InfiLoop` 硬锁 $D_0 \equiv 0$
   （$r=1$ 直置 $\gamma_1=1, D_1=e_1$）、零初 `bias=False` 打分器 + `2.0 * tanh(raw / 2.0)`；
5. **`Prelude-Anchored` 瓶颈计划槽 $P_c$（`use_plan_slots` 独立开关，默认 `False`）**：
   `2d -> d_p -> M_p * d_p` 瓶颈分解 + 四步纯张量零泄漏 C3 文档隔离 + $\beta_{\text{DL}}$ 锚点保护；
6. **`IsoExp` MoE + `1L Dense SwiGLU KDA-MTP`**：
   DeepSeek-V3 风格 `sigmoid(logits)` 加偏置 + 真物理 3-Phase（零步数窥探）+ 零 `.item()`
   去均值钳位更新；MTP 强制 1L KDA + Dense SwiGLU（禁 MoE）+ 跨 `BOS` 掩码。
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
    fused_anchor_rmsnorm,
    fused_causal_dwconv_k4_silu,
    fused_cross_entropy_linear,
)
from .kda_nvrtc import kda_recurrence
from .model import (
    GPT,
    LOSS_CHUNK_POSITIONS,
    Linear,
    apply_rotary,
    build_rotary,
    chunked_cross_entropy,
)
from .moe_nvrtc import (
    expert_counts_and_offsets,
    fused_swiglu,
    grouped_swiglu_nvrtc,
)

# ---------------------------------------------------------------------------
# 配置（默认子参数由纯 Python 模块 src.config 提供并导出，避免控制台误引 torch）
# ---------------------------------------------------------------------------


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
    loop_train_min: int = 0
    loop_train_max: int = 0
    loop_train_decay: float = 0.0
    voi_weight: float = 0.0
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
    use_plan_slots: bool = False
    plan_chunk_size: int = 32
    plan_slots: int = 4
    plan_dim: int = 64
    use_mtp: bool = False
    mtp_weight: float = 0.1
    grad_checkpoint: bool = False
    muon_clip_tau: float = 100.0
    router_bias_lr: float = 0.002
    core_lr_scale: float = 0.5
    stars_weight: float = 0.0
    infi_beta: float = 0.9
    tau_default: float = 0.5
    adamw_lr_scale: float = 0.125
    adamw_embed_scale: float = 0.125
    adamw_eps: float = 1e-8
    bias_clamp: float = 2.0
    rope_base: float = 10000.0
    core_nope_alternating: bool = True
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
        if self.loop_train_min < 0 or self.loop_train_max < 0:
            raise ValueError("LoopOmniConfig: loop_train_min 与 loop_train_max 必须 >= 0")
        if not (0.0 <= self.loop_train_decay < 1.0):
            raise ValueError("LoopOmniConfig: loop_train_decay 必须在 [0, 1) 范围内")
        if self.voi_weight < 0.0:
            raise ValueError("LoopOmniConfig: voi_weight 必须 >= 0")
        if (self.loop_train_min > 0 or self.loop_train_max > 0) and not (
            1 <= self.loop_train_min <= self.loop_steps <= self.loop_train_max
        ):
            raise ValueError(
                "LoopOmniConfig: 启用随机循环深度时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max"
            )
        if self.loop_train_decay > 0.0 and not (
            self.loop_train_min >= 1
            and self.loop_train_min <= self.loop_steps <= self.loop_train_max
            and self.loop_train_max > self.loop_train_min
        ):
            raise ValueError(
                "LoopOmniConfig: 启用几何衰减分布 (loop_train_decay > 0) 时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max 且 loop_train_max > loop_train_min"
            )
        if self.stars_weight < 0.0:
            raise ValueError("LoopOmniConfig: stars_weight 必须 >= 0")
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
        if self.adamw_lr_scale <= 0.0 or self.adamw_embed_scale <= 0.0:
            raise ValueError("LoopOmniConfig: adamw_lr_scale 与 adamw_embed_scale 必须 > 0")
        if self.adamw_eps <= 0.0:
            raise ValueError("LoopOmniConfig: adamw_eps 必须 > 0")
        if self.bias_clamp <= 0.0:
            raise ValueError("LoopOmniConfig: bias_clamp 必须 > 0")
        if self.rope_base <= 0.0:
            raise ValueError("LoopOmniConfig: rope_base 必须 > 0")


# ---------------------------------------------------------------------------
# 基础构件：AnchorRMSNorm、C3 文档掩码 SDPA、掩码分块交叉熵、组矩阵乘 MoE
# ---------------------------------------------------------------------------

class AnchorRMSNorm(nn.Module):
    """锚定中心 RMSNorm：scale = init_scale + w（w 零初始化，免疫 WD 拉偏增益）。

    CUDA 上自动走 NVRTC fused_anchor_rmsnorm（支持可选 AdaLN 融合），CPU/非支持精度自动回退。
    """

    def __init__(self, dim: int, init_scale: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.init_scale = float(init_scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        *,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return fused_anchor_rmsnorm(
            x,
            self.weight,
            eps=self.eps,
            scale=scale,
            shift=shift,
            init_scale=self.init_scale,
        )


def _build_doc_causal_mask(reset_mask: torch.Tensor | None) -> torch.Tensor | None:
    """构造 C3 文档块对角因果 bool 掩码 [B, 1, T, T]（True=允许注意，全程零 D2H 同步）。

    当 reset_mask is None 或 T <= 1 时返回 None，走原生 `is_causal=True` 快路径；
    否则纯 GPU/张量构造 `(same_doc & causal).unsqueeze(1)`，严禁在热路径调用 `.item()` / `bool(tensor)`。
    """
    if reset_mask is None:
        return None
    _, T = reset_mask.shape
    if T <= 1:
        return None
    r = reset_mask.to(dtype=torch.bool)
    doc_id = r.to(dtype=torch.int32).cumsum(dim=1)  # [B, T]
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T, T]
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=reset_mask.device))
    return (same_doc & causal).unsqueeze(1)  # [B, 1, T, T]


def _causal_sdpa_rect(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """支持 GQA、QK/V 不等宽（如 d_c + d_r vs d_c）及 C3 文档块对角掩码的 SDPA。

    CUDA 上 NoPE（d_qk == d_v <= 128 且 BF16/FP16）优先尝试 SDPBackend.CUDNN_ATTENTION，
    不可用或异常时自动回退至 [EFFICIENT_ATTENTION, MATH]；RoPE 不等宽直走
    [EFFICIENT_ATTENTION, MATH]；CPU 走原生 SDPA。
    """
    enable_gqa = q.size(1) != k.size(1)
    if not q.is_cuda:
        if attn_mask is None:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
            )
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale, enable_gqa=enable_gqa
        )

    d_qk = q.size(-1)
    d_v = v.size(-1)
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
                if attn_mask is None:
                    return F.scaled_dot_product_attention(
                        q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
                    )
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale, enable_gqa=enable_gqa
                )
        except RuntimeError:
            pass

    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        if attn_mask is None:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa
            )
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, scale=scale, enable_gqa=enable_gqa
        )


class _ChunkedMaskedLinearCrossEntropy(torch.autograd.Function):
    """支持 0/1 位置掩码的静态形状分块线性+交叉熵损失（供 MTP 跨 BOS 掩码使用）。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        chunk_size: int,
        use_fp8: bool,
    ):
        N = x.shape[0]
        w = weight if use_fp8 else weight.to(dtype=x.dtype)
        vm = valid_mask.to(dtype=torch.float32)
        denom = vm.sum().clamp_min(1.0)
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for start in range(0, N, chunk_size):
            xc = x[start:start + chunk_size]
            tc = targets[start:start + chunk_size]
            vc = vm[start:start + chunk_size]
            logits_c = fp8_linear(xc, w) if use_fp8 else F.linear(xc, w)
            ce = F.cross_entropy(logits_c.float(), tc, reduction="none")
            total = total + (ce * vc).sum()
        ctx.save_for_backward(x, weight, targets, vm, denom)
        ctx.chunk_size = int(chunk_size)
        ctx.use_fp8 = bool(use_fp8)
        return total / denom

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, targets, vm, denom = ctx.saved_tensors
        N = x.shape[0]
        w16 = weight.to(dtype=x.dtype)
        grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight)
        scale = grad_out / denom
        for start in range(0, N, ctx.chunk_size):
            xc = x[start:start + ctx.chunk_size]
            tc = targets[start:start + ctx.chunk_size]
            vc = vm[start:start + ctx.chunk_size]
            logits_c = (fp8_linear(xc, weight) if ctx.use_fp8 else F.linear(xc, w16)).float()
            probs = torch.softmax(logits_c, dim=-1)
            probs[torch.arange(tc.shape[0], device=x.device), tc] -= 1.0
            dlogits = (probs * (vc.unsqueeze(-1) * scale)).to(w16.dtype)
            grad_x[start:start + ctx.chunk_size] = dlogits @ w16
            grad_weight += (dlogits.t() @ xc).float()
        return grad_x, grad_weight, None, None, None, None


def _chunked_masked_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    chunk_size: int = LOSS_CHUNK_POSITIONS,
    use_fp8: bool = False,
) -> torch.Tensor:
    return _ChunkedMaskedLinearCrossEntropy.apply(
        x, weight, targets, valid_mask, int(chunk_size), bool(use_fp8)
    )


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

    # 实验 FP8 精确回退路径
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

        # 小输出维标量门保持标准 nn.Linear（强锁 adamw_ctrl / adamw_nodcy）
        self.w_beta = nn.Linear(d, H, bias=True)

        # 短因果 depthwise 卷积 k=4（对 Q/K/V 做局部混合）
        self.q_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.k_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.v_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_conv[:, 0, -1] = 1.0
            self.k_conv[:, 0, -1] = 1.0
            self.v_conv[:, 0, -1] = 1.0

    def _causal_dwconv(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """k=4 因果 depthwise 卷积；遇 reset_mask 用移位累加屏蔽跨文档抽头（零 unfold 4× 物化）。"""
        wt = w.to(dtype=x.dtype)
        if reset_mask is None:
            xp = F.pad(x.transpose(1, 2), (3, 0))
            return F.conv1d(xp, wt, groups=self.d_model).transpose(1, 2)

        _, T, d = x.shape
        w_taps = wt.squeeze(1)  # [d, 4]
        r = reset_mask.to(dtype=torch.bool)
        y = x * w_taps[:, 3].view(1, 1, d)
        if T > 1:
            k1 = ~r[:, 1:]  # [B, T-1]: 步 t 非 BOS 才允许看 t-1
            t1 = x[:, :-1] * k1.unsqueeze(-1).to(dtype=x.dtype) * w_taps[:, 2].view(1, 1, d)
            y = y + F.pad(t1, (0, 0, 1, 0))
            if T > 2:
                k2 = k1[:, 1:] & (~r[:, 1:-1])  # t 与 t-1 均非 BOS 才允许看 t-2
                t2 = x[:, :-2] * k2.unsqueeze(-1).to(dtype=x.dtype) * w_taps[:, 1].view(1, 1, d)
                y = y + F.pad(t2, (0, 0, 2, 0))
                if T > 3:
                    k3 = k2[:, 1:] & (~r[:, 1:-2])  # t, t-1, t-2 均非 BOS 才允许看 t-3
                    t3 = x[:, :-3] * k3.unsqueeze(-1).to(dtype=x.dtype) * w_taps[:, 0].view(1, 1, d)
                    y = y + F.pad(t3, (0, 0, 3, 0))
        return y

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

        q = fused_causal_dwconv_k4_silu(self.wq(x), self.q_conv, reset_mask=reset_mask)
        k = fused_causal_dwconv_k4_silu(self.wk(x), self.k_conv, reset_mask=reset_mask)
        v = fused_causal_dwconv_k4_silu(self.wv(x), self.v_conv, reset_mask=reset_mask)

        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)

        # FP32 L2 归一化保证 Delta 状态转移算子谱范数 <= 1 永不发散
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
            ckpt_step=self.kda_ckpt_step,
        )
        y = rec_out.transpose(1, 2).reshape(B, T, self.d_model).to(dtype=x.dtype)
        gate = torch.sigmoid(self.wg2(F.silu(self.wg1(x))))
        out = self.wo(y * gate)
        return out, final_state


# ---------------------------------------------------------------------------
# 注意力 2：MLA + 因子化 4:1 GDLA + Post-SDPA Gate + Core 专属 Read-Gate + 无同步 MuonClip
# ---------------------------------------------------------------------------

class MLAAttention(nn.Module):
    """Multi-Head Latent Attention（无 post-W_Q / post-W_UK Norm，因子化 4:1 GDLA）。"""

    def __init__(self, cfg: LoopOmniConfig, rope_dim: int, *, is_core: bool = False):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        dc = cfg.mla_dc
        dr = int(rope_dim)
        n_noise = max(1, H // cfg.gdla_group)

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.dc = dc
        self.rope_dim = dr
        self.gdla_group = H // n_noise
        self.n_noise = n_noise
        self.is_core = bool(is_core)
        # Q1 与因子化 Q2 严格共享 1 / sqrt(d_h + d_r) 缩放
        self.attn_scale = 1.0 / math.sqrt(dh + max(dr, 0))

        # 共享潜压缩投影 w_dkv（MuonClip 绝不缩放此矩阵、kv_norm 或 kr_norm！）
        self.w_dkv = Linear(d, dc + dr, bias=False)
        self.kv_norm = AnchorRMSNorm(dc, init_scale=1.0)
        self.kr_norm = AnchorRMSNorm(dr, init_scale=1.0) if dr > 0 else None

        # 主查询 Q1 & KV 升维投影（全 16 对齐；严禁任何 post-W_Q / post-W_UK Norm）
        self.w_q_nope = Linear(d, H * dh, bias=False)
        self.w_uk = Linear(dc, H * dh, bias=False)
        self.w_uv = Linear(dc, H * dh, bias=False)

        # 4:1 因子化共享噪声头 Q2：q2_abs = (x @ W_q2_nope) @ W_uk2^T
        self.w_q2_nope = Linear(d, n_noise * dh, bias=False)
        self.w_uk2 = Linear(dc, n_noise * dh, bias=False)

        if dr > 0:
            self.w_q_rope = Linear(d, H * dr, bias=False)
            self.w_q2_rope = Linear(d, n_noise * dr, bias=False)
        else:
            self.w_q_rope = None
            self.w_q2_rope = None

        # 潜减法系数 lambda_h（偏置温和冷启 -2.0 -> sigmoid(-2.0) ≈ 0.1192）
        self.w_lambda = nn.Linear(d, H, bias=True)
        with torch.no_grad():
            self.w_lambda.weight.zero_()
            self.w_lambda.bias.fill_(-2.0)

        # Post-SDPA 外部乘法门
        self.w_gate = Linear(d, H * dh, bias=False)

        # Core 专属条件 MLA-Read-Gate：g_read = sigmoid(w_read([RMSNorm(x); u_r]) + b_read)
        # Prelude / Coda 不挂（硬保 Coda 逐字保真）
        if self.is_core:
            self.mla_read_gate: nn.Linear | None = nn.Linear(d + 6, 1, bias=True)
            with torch.no_grad():
                self.mla_read_gate.weight.zero_()
                self.mla_read_gate.bias.fill_(2.0)
        else:
            self.mla_read_gate = None

        self.wo = Linear(H * dh, d, bias=False)

        # 追踪训练期 Q1 与 Q2 各头最大 pre-softmax logit 及无同步 GPU 探针计数
        self.register_buffer("_max_logit", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_max_logit_q2", torch.zeros(n_noise, dtype=torch.float32), persistent=False)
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
        """分块无梯度计算每头最大允许 pre-softmax logit（遵守因果与 C3 文档掩码，零 .item()）。

        CUDA BF16/FP16 走 2-block TensorCore 快路径（先求未缩放 amax 再乘正标量 attn_scale），
        消除全量 [B, H, blk, T] 元素缩放与 FP32 cast 开销，保留精确数值口径且 0 DtoH。
        """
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
        q1_full: torch.Tensor,
        q2_full: torch.Tensor,
        k_full: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        q12_full: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q12 = q12_full if q12_full is not None else torch.cat([q1_full, q2_full], dim=1)
        m12 = self._block_max_logit(q12, k_full, attn_mask=attn_mask)
        H = self.n_head
        m1 = m12[:H]
        m2 = m12[H:]
        torch.maximum(self._max_logit, m1, out=self._max_logit)
        torch.maximum(self._max_logit_q2, m2, out=self._max_logit_q2)
        return m1, m2

    @torch.no_grad()
    def apply_muon_clip(self, tau: float) -> torch.Tensor:
        """MLA 专属无同步 MuonClip (QK-Clip)：同步覆盖 Q1 与 Q2，绝不动 w_dkv / kv_norm / kr_norm！

        全程零 `.item()` 同步；返回 GPU bool 标量张量表示本步是否触发裁剪。
        """
        step_peak = torch.maximum(self._max_logit.amax(), self._max_logit_q2.amax())
        self._peak_logit_window.copy_(torch.maximum(self._peak_logit_window, step_peak))

        if tau <= 0.0:
            self._max_logit.zero_()
            self._max_logit_q2.zero_()
            return torch.tensor(False, device=self._max_logit.device)

        H, G, dh, dc = self.n_head, self.n_noise, self.head_dim, self.dc

        # Q1 主头无分支原地裁剪
        smax1 = self._max_logit
        over1 = smax1 > tau
        gamma1 = torch.where(over1, tau / smax1.clamp_min(1e-6), torch.ones_like(smax1))
        sqrt_g1 = torch.sqrt(gamma1).view(H, 1, 1)
        self.w_q_nope.weight.view(H, dh, -1).mul_(sqrt_g1.to(self.w_q_nope.weight.dtype))
        self.w_uk.weight.view(H, dh, dc).mul_(sqrt_g1.to(self.w_uk.weight.dtype))
        if self.w_q_rope is not None and self.rope_dim > 0:
            self.w_q_rope.weight.view(H, self.rope_dim, -1).mul_(
                gamma1.view(H, 1, 1).to(self.w_q_rope.weight.dtype)
            )

        # Q2 因子化共享噪声头无分支原地裁剪
        smax2 = self._max_logit_q2
        over2 = smax2 > tau
        gamma2 = torch.where(over2, tau / smax2.clamp_min(1e-6), torch.ones_like(smax2))
        sqrt_g2 = torch.sqrt(gamma2).view(G, 1, 1)
        self.w_q2_nope.weight.view(G, dh, -1).mul_(sqrt_g2.to(self.w_q2_nope.weight.dtype))
        self.w_uk2.weight.view(G, dh, dc).mul_(sqrt_g2.to(self.w_uk2.weight.dtype))
        if self.w_q2_rope is not None and self.rope_dim > 0:
            self.w_q2_rope.weight.view(G, self.rope_dim, -1).mul_(
                gamma2.view(G, 1, 1).to(self.w_q2_rope.weight.dtype)
            )

        triggered = over1.any() | over2.any()
        self._clip_triggers.add_(triggered.to(torch.long))
        self._clip_steps.add_(1)
        self._max_logit.zero_()
        self._max_logit_q2.zero_()
        return triggered

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        *,
        attn_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        u_r: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, dh, dc, dr = self.n_head, self.head_dim, self.dc, self.rope_dim

        if attn_mask is None and reset_mask is not None:
            attn_mask = _build_doc_causal_mask(reset_mask)

        kv = self.w_dkv(x)
        c_kv = self.kv_norm(kv[..., :dc])  # 唯一 KV 潜在表达（严禁 post-W_UK norm！）

        # 主查询 Q1 吸收态：q_abs = (x @ W_q_nope) @ W_uk^T -> [B, H, T, dc]（无 post-W_Q norm！）
        q_nope = self.w_q_nope(x).view(B, T, H, dh)
        w_uk_view = self.w_uk.weight.to(dtype=x.dtype).view(H, dh, dc)
        q_abs = torch.einsum("bthd,hdc->bhtc", q_nope, w_uk_view)

        # 因子化噪声查询 Q2 吸收态：q2_abs = (x @ W_q2_nope) @ W_uk2^T -> [B, n_noise, T, dc]
        q2_nope = self.w_q2_nope(x).view(B, T, self.n_noise, dh)
        w_uk2_view = self.w_uk2.weight.to(dtype=x.dtype).view(self.n_noise, dh, dc)
        q2_abs = torch.einsum("btgd,gdc->bgtc", q2_nope, w_uk2_view)

        c_kv_h = c_kv.unsqueeze(1)  # [B, 1, T, dc]
        if dr > 0 and self.w_q_rope is not None and self.w_q2_rope is not None and self.kr_norm is not None:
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

        # 合并 Q1 + Q2（如 4 + 1 = 5 头）供单次 _track_max_logit 与单次潜空间 SDPA 共享
        q12_full = torch.cat([q1_full, q2_full], dim=1)

        if record_stats and self.training and torch.is_grad_enabled():
            self._track_max_logit(
                q1_full, q2_full, k_full, attn_mask=attn_mask, q12_full=q12_full
            )
        elif diag_out is not None:
            m12 = self._block_max_logit(q12_full, k_full, attn_mask=attn_mask)
            diag_out.setdefault("mla_max_logits", []).append(float(m12.amax().item()))

        # 单次合并 Q1+Q2 潜空间 SDPA：输出留在 dc 潜维，只调用一次 W_UV
        o12_lat = _causal_sdpa_rect(
            q12_full, k_full, c_kv_h, scale=self.attn_scale, attn_mask=attn_mask
        )
        o1_lat = o12_lat[:, :H]
        o2_lat = o12_lat[:, H:]
        if self.n_noise != H:
            o2_lat = o2_lat.repeat_interleave(self.gdla_group, dim=1)

        lam_f = torch.sigmoid(self.w_lambda(x.float()))  # [B, T, H]
        if diag_out is not None:
            diag_out.setdefault("gdla_lambdas", []).append(float(lam_f.mean().item()))
        lam = lam_f.transpose(1, 2).unsqueeze(-1).to(x.dtype)
        o_lat = o1_lat - lam * o2_lat  # [B, H, T, dc]

        w_uv_view = self.w_uv.weight.to(dtype=x.dtype).view(H, dh, dc)
        o_head = torch.einsum("bhtc,hdc->bthd", o_lat, w_uv_view)  # [B, T, H, dh]

        gate = torch.sigmoid(self.w_gate(x)).view(B, T, H, dh)
        if self.mla_read_gate is not None:
            u_in = (
                u_r.float()
                if u_r is not None
                else torch.zeros((B, T, 6), dtype=torch.float32, device=x.device)
            )
            x_rn = F.rms_norm(x.float(), (self.d_model,), eps=1e-6)
            rg_f = torch.sigmoid(self.mla_read_gate(torch.cat([x_rn, u_in], dim=-1)))  # [B, T, 1]
            if diag_out is not None:
                diag_out.setdefault("mla_read_gates", []).append(float(rg_f.mean().item()))
            read_gate = rg_f.unsqueeze(-1).to(dtype=x.dtype)  # [B, T, 1, 1]
            o_gated = (o_head * gate * read_gate).reshape(B, T, H * dh)
        else:
            o_gated = (o_head * gate).reshape(B, T, H * dh)
        return self.wo(o_gated)


# ---------------------------------------------------------------------------
# MoE：IsoExp 等曝光专家层 + DeepSeek-V3 sigmoid 偏置 + 真物理 3-Phase
# ---------------------------------------------------------------------------

class IsoExpMoE(nn.Module):
    """IsoExp MoE：1 共享 SwiGLU + N_r 路由 SwiGLU（sigmoid 加偏置 + 真物理 3-Phase）。"""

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
        self.register_buffer(
            "_window_counts", torch.zeros(n_phases, n_routed, dtype=torch.long), persistent=False
        )

    @torch.no_grad()
    def update_bias(self) -> None:
        """无分支零 `.item()` 3-Phase 偏置更新 + 去均值防漂移 + 对称钳位 [-B_max, +B_max]。"""
        if self.bias_lr <= 0.0:
            self._phase_counts.zero_()
            return
        cnt = self._phase_counts.float()                    # [P, N_r]
        tot = cnt.sum(dim=-1, keepdim=True)                 # [P, 1]
        active = (tot > 0.0).to(dtype=cnt.dtype)            # [P, 1] 0 或 1，零 CPU 同步
        avg = tot / float(self.n_routed)                    # [P, 1]
        self.expert_bias.add_(active * self.bias_lr * torch.sign(avg - cnt))
        # 去均值保持 TopK 严格不变，再对称钳位
        self.expert_bias.sub_(self.expert_bias.mean(dim=-1, keepdim=True))
        self.expert_bias.clamp_(-self.bias_clamp, self.bias_clamp)
        self._phase_counts.zero_()

    def forward(
        self,
        x: torch.Tensor,
        *,
        delta_h_norm: torch.Tensor | None = None,
        phase: int | torch.Tensor = 0,
        router_bias_ext: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
        record_stats: bool = True,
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

        logits = self.router(r_in)  # [N, N_r] FP32
        raw_scores = torch.sigmoid(logits)  # 严格先经 sigmoid 压缩至 (0, 1)

        if self.is_core:
            if isinstance(phase, torch.Tensor):
                p_flat = phase.reshape(N).to(dtype=torch.long, device=x.device)
                b_tok = self.expert_bias[p_flat]  # [N, N_r]
            else:
                p_int = int(phase)
                p_flat = torch.full((N,), p_int, dtype=torch.long, device=x.device)
                b_tok = self.expert_bias[p_int].unsqueeze(0)  # [1, N_r]
        else:
            p_flat = None
            b_tok = self.expert_bias[0].unsqueeze(0)  # [1, N_r]

        sel_scores = raw_scores + b_tok
        if router_bias_ext is not None:
            sel_scores = sel_scores + router_bias_ext.float().reshape(-1, self.n_routed)

        _, topk_idx = sel_scores.topk(self.topk, dim=-1)  # [N, k]
        raw_sig = raw_scores.gather(-1, topk_idx)
        weights = raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)

        flat_idx = topk_idx.reshape(-1)
        flat_w = weights.reshape(-1)
        tok_idx = torch.arange(N, device=x.device).repeat_interleave(self.topk)

        counts, offs = expert_counts_and_offsets(flat_idx, self.n_routed)
        if record_stats and self.training and torch.is_grad_enabled():
            if self.is_core and p_flat is not None:
                p_rep = p_flat.repeat_interleave(self.topk)
                phase_counts, _ = expert_counts_and_offsets(
                    p_rep * self.n_routed + flat_idx,
                    3 * self.n_routed,
                )
                phase_counts = phase_counts.view(3, self.n_routed)
                self._phase_counts.add_(phase_counts)
                self._window_counts.add_(phase_counts)
            else:
                self._phase_counts[0].add_(counts)
                self._window_counts[0].add_(counts)
        elif diag_out is not None and layer_key is not None:
            if self.is_core:
                diag_out.setdefault("core_topk_hist", {}).setdefault(layer_key, []).append(
                    topk_idx.detach()
                )
            diag_out.setdefault("eval_moe_counts", {}).setdefault(
                layer_key, torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
            )
            diag_out["eval_moe_counts"][layer_key] = diag_out["eval_moe_counts"][layer_key] + counts.detach()

        order = torch.argsort(flat_idx, stable=True)
        tok_ord = tok_idx[order]
        w_ord = flat_w[order]
        xe = x_flat[tok_ord]

        out_ord = _grouped_swiglu(
            xe, counts, self.w_gate, self.w_up, self.w_down, use_fp8=self.use_fp8, offs=offs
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
# 1L Dense SwiGLU KDA-MTP 专用模块（禁复用 MoE 块！）
# ---------------------------------------------------------------------------

class DenseSwiGLU(nn.Module):
    """1L KDA-MTP 专用 Dense SwiGLU（叶名对齐 MUON_ALLOWED_LEAVES）。"""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_s_gate = Linear(d_model, d_ff, bias=False)
        self.w_s_up = Linear(d_model, d_ff, bias=False)
        self.w_s_down = Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_s_down(fused_swiglu(self.w_s_gate(x), self.w_s_up(x)))


class MTPKDABlock(nn.Module):
    """1L KDA + Dense SwiGLU 块（用于 D=1 投机 MTP；支持 KDA 快照回放，严禁 MoE）。"""

    def __init__(self, cfg: LoopOmniConfig):
        super().__init__()
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
        # 8.3B (d=2048) -> d_ff=2560 (实算 45.1M 精确对齐 §3.5)，全家族 16 对齐
        d_ff = max(16, ((int(round(1.25 * cfg.n_embd)) + 15) // 16) * 16)
        self.d_ff = d_ff
        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.attn = KDAAttention(cfg)
        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.mlp = DenseSwiGLU(cfg.n_embd, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        return_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, final_state = self.attn(
            self.pre_attn_norm(x),
            reset_mask=reset_mask,
            init_state=init_state,
            return_state=return_state,
        )
        x = x + self.post_attn_norm(attn_out)
        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))
        return x, final_state


# ---------------------------------------------------------------------------
# Transformer 混合块（Peri-LN + 有界 AdaLN 子层调制 + KDA/MLA + IsoExp MoE）
# ---------------------------------------------------------------------------

class LoopOmniBlock(nn.Module):
    def __init__(
        self,
        cfg: LoopOmniConfig,
        *,
        use_mla: bool,
        rope_dim: int,
        is_core: bool,
        use_coda_norm: bool = False,
    ):
        super().__init__()
        self.use_mla = use_mla
        self.is_core = is_core
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if use_mla:
            self.attn: nn.Module = MLAAttention(cfg, rope_dim=rope_dim, is_core=is_core)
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
            bias_clamp=cfg.bias_clamp,
        )
        _ = use_coda_norm

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        delta_h_norm: torch.Tensor | None = None,
        phase: int | torch.Tensor = 0,
        router_bias_ext: torch.Tensor | None = None,
        adaln_scale: torch.Tensor | None = None,
        adaln_shift: torch.Tensor | None = None,
        u_r: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        # 有界零初 AdaLN 唯一合法注入位置：块内归一化子层输入支路（严禁直接乘加主干 x！）
        if adaln_scale is not None and adaln_shift is not None:
            xn = self.pre_attn_norm(x, scale=adaln_scale, shift=adaln_shift)
        else:
            xn = self.pre_attn_norm(x)
        if self.use_mla:
            attn_out = self.attn(
                xn,
                cos=cos,
                sin=sin,
                attn_mask=attn_mask,
                u_r=u_r,
                diag_out=diag_out,
                record_stats=record_stats,
            )
        else:
            attn_out, _ = self.attn(xn, reset_mask=reset_mask)
        x = x + self.post_attn_norm(attn_out)

        if adaln_scale is not None and adaln_shift is not None:
            mn = self.pre_mlp_norm(x, scale=adaln_scale, shift=adaln_shift)
        else:
            mn = self.pre_mlp_norm(x)
        moe_out = self.moe(
            mn,
            delta_h_norm=delta_h_norm,
            phase=phase,
            router_bias_ext=router_bias_ext,
            diag_out=diag_out,
            layer_key=layer_key,
            record_stats=record_stats,
        )
        return x + self.post_mlp_norm(moe_out)


# ---------------------------------------------------------------------------
# Prelude-Anchored 瓶颈持久计划槽 P_c（四步纯张量零泄漏 C3 文档隔离）
# ---------------------------------------------------------------------------

class PreludePlanSlots(nn.Module):
    """瓶颈分解 (2d -> d_p -> M_p * d_p) + 四步零泄漏 C3 文档隔离 + β_DL 锚点保护。"""

    def __init__(self, cfg: LoopOmniConfig):
        super().__init__()
        self.chunk_size = cfg.plan_chunk_size
        self.n_slots = cfg.plan_slots
        self.plan_dim = cfg.plan_dim
        self.d_model = cfg.n_embd
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.in_norm = AnchorRMSNorm(2 * cfg.n_embd, init_scale=1.0)
        # 瓶颈分解 2d -> d_p -> M_p * d_p（全部无偏置，归 adamw_ctrl）
        self.u_down = nn.Linear(2 * cfg.n_embd, cfg.plan_dim, bias=False)
        self.u_up = nn.Linear(cfg.plan_dim, cfg.plan_slots * cfg.plan_dim, bias=False)
        self.alpha_proj = nn.Linear(cfg.plan_dim, cfg.plan_dim, bias=False)
        self.alpha_bias = nn.Parameter(
            torch.linspace(0.5, 4.5, cfg.plan_slots, dtype=torch.float32)
        )

        # 读侧 SlotSelfAttn（无偏置，各块独立，零跨块泄漏）
        self.slot_norm = AnchorRMSNorm(cfg.plan_dim, init_scale=1.0)
        self.slot_qkv = nn.Linear(cfg.plan_dim, 3 * cfg.plan_dim, bias=False)
        self.slot_proj = nn.Linear(cfg.plan_dim, cfg.plan_dim, bias=False)
        self.pool_proj = nn.Linear(cfg.plan_slots * cfg.plan_dim, cfg.plan_dim, bias=False)
        self.pool_norm = AnchorRMSNorm(cfg.plan_dim, init_scale=1.0)

        # 零初始化残差门 + β_DL 锚点尺度保护（Step-0 精确恒等，无偏置）
        self.out_proj = nn.Linear(cfg.plan_dim, cfg.n_embd, bias=False)
        self.out_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.lambda_plan = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        e_prelude: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """输入 Prelude 锚点 e [B, T, d] 与可选 reset_mask [B, T]；返回 (Δ_plan, p_tok)。"""
        B, T, d = e_prelude.shape
        C = self.chunk_size
        pad = (C - (T % C)) % C
        e_pad = F.pad(e_prelude, (0, 0, 0, pad)) if pad > 0 else e_prelude
        n_chunks = e_pad.size(1) // C
        e_blk = e_pad.view(B, n_chunks, C, d).float()

        if reset_mask is None:
            r_blk = torch.zeros((B, n_chunks, C), dtype=torch.bool, device=e_prelude.device)
        else:
            r_pad = F.pad(reset_mask.to(dtype=torch.bool), (0, pad), value=False) if pad > 0 else reset_mask.to(dtype=torch.bool)
            r_blk = r_pad.view(B, n_chunks, C)

        # 第 1 步：出块文档后缀掩码 m_exit（防 E_c 混入旧文档）
        r_int = r_blk.to(dtype=torch.int32)
        r_cumsum = r_int.cumsum(dim=-1)                        # sum_{j=0..i} r[c, j]
        r_total = r_cumsum[..., -1:]                           # sum_{j=0..C-1} r[c, j]
        suffix_after = r_total - r_cumsum                      # sum_{j=i+1..C-1} r[c, j]
        m_exit = (suffix_after == 0).to(dtype=torch.float32)   # [B, n_chunks, C]
        E_c = (e_blk * m_exit.unsqueeze(-1)).sum(dim=2) / m_exit.sum(dim=2, keepdim=True).clamp_min(1.0)

        # 第 2 步：块级重置与无泄漏差分（首块与含重置块完全平移等价）
        has_reset = r_total.squeeze(-1) > 0                    # [B, n_chunks]
        not_first = torch.arange(n_chunks, device=e_prelude.device) > 0  # [n_chunks]
        k_c = ((~has_reset) & not_first.unsqueeze(0)).to(dtype=torch.float32).unsqueeze(-1)
        E_prev = F.pad(E_c[:, :-1, :], (0, 0, 1, 0))
        delta_pre = k_c * (E_c - E_prev)

        feat = self.in_norm(torch.cat([E_c, delta_pre], dim=-1)).float()
        U = self.u_up(F.silu(self.u_down(feat))).view(B, n_chunks, self.n_slots, self.plan_dim)
        alpha = torch.sigmoid(self.alpha_proj(U) + self.alpha_bias.view(1, 1, self.n_slots, 1))

        # 第 3 步：重置感知仿射扫描（严格右移 1 块，P_0^{read} = 0, P_c^{read} = P_{c-1}）
        keep_prev = (~has_reset).to(dtype=torch.float32).view(B, n_chunks, 1, 1)
        A = keep_prev * alpha
        B_term = (1.0 - alpha) * U
        p_state = torch.zeros(
            B, self.n_slots, self.plan_dim, dtype=torch.float32, device=e_prelude.device
        )
        shifted_list: list[torch.Tensor] = [p_state]
        for c in range(n_chunks - 1):
            p_state = A[:, c] * p_state + B_term[:, c]
            shifted_list.append(p_state)
        P_shifted = torch.stack(shifted_list, dim=1)  # [B, n_chunks, M_p, d_p]

        # 读侧槽间自注意（各块独立）
        pn = self.slot_norm(P_shifted)
        q, k, v = self.slot_qkv(pn).chunk(3, dim=-1)
        attn_sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.plan_dim)
        attn_p = torch.softmax(attn_sc, dim=-1)
        P_arb = P_shifted + self.slot_proj(torch.matmul(attn_p, v))

        # 第 4 步：块内读掩码 m_read + AnchorRMSNorm 尺度保护（β_DL）
        p_chunk_vec = self.pool_norm(
            self.pool_proj(P_arb.reshape(B, n_chunks, self.n_slots * self.plan_dim))
        )
        m_read = ((r_cumsum == 0) & not_first.view(1, n_chunks, 1)).to(dtype=torch.float32)  # [B, n_chunks, C]
        p_tok_blk = p_chunk_vec.unsqueeze(2) * m_read.unsqueeze(-1)  # [B, n_chunks, C, d_p]
        p_tok = p_tok_blk.reshape(B, n_chunks * C, self.plan_dim)[:, :T, :]

        m_read_tok = m_read.reshape(B, n_chunks * C)[:, :T].unsqueeze(-1)
        res_normed = self.out_norm(self.out_proj(p_tok))
        res = (m_read_tok * torch.tanh(self.lambda_plan) * res_normed).to(dtype=e_prelude.dtype)
        return res, p_tok


# ---------------------------------------------------------------------------
# 主模型 LoopOmniModel
# ---------------------------------------------------------------------------

def _build_stage_mla_flags(cfg: LoopOmniConfig) -> tuple[
    list[tuple[bool, bool]],
    list[tuple[bool, bool]],
    list[tuple[bool, bool]],
]:
    """返回 (prelude, core, coda) 各层的 `(is_mla, is_nope)` 列表。

    规则（对齐 §2.2 & §3.1）：
    - 当 `core_nope_alternating=True` 且 Core 内 MLA 层数 >= 2（如 `(4,8,4)`）：
      按全局 MLA 序偶走 RoPE、奇走 NoPE -> `L3(RoPE), L7(NoPE), L11(RoPE), L15(NoPE)`；
    - 当 Core 仅 1 层 MLA（如 `50M (4,4,4)`）或 `core_nope_alternating=False`：
      保持 `L3(RoPE), L7(RoPE), L11(NoPE)`（仅 Coda 末层 MLA 走 NoPE，保证 Core 保有 RoPE）。
    """
    m = cfg.mla_every
    pre_is = [((i + 1) % m == 0) for i in range(cfg.prelude_layers)]
    core_is = [((i + 1) % m == 0) for i in range(cfg.core_layers)]
    coda_is = [((i + 1) % m == 0) for i in range(cfg.coda_layers)]

    core_mla_cnt = sum(core_is)
    use_global_alt = bool(cfg.core_nope_alternating and core_mla_cnt >= 2)

    if use_global_alt:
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
    """Loop-Omni-∞ 统一主干模型（兼容 src.train / evaluate / sample / generate）。"""

    def __init__(self, cfg: LoopOmniConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        )
        self.matmul_fp8 = False
        self.kda_ckpt_step: int | None = None
        self.ce_chunk_size: int = 512

        d = cfg.n_embd
        self.wte = nn.Embedding(cfg.vocab_size, d)

        # Prelude / Core / Coda 三明治层组
        pre_flags, core_flags, coda_flags = _build_stage_mla_flags(cfg)

        self.prelude = nn.ModuleList([
            LoopOmniBlock(cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=False)
            for is_mla, is_nope in pre_flags
        ])
        # Prelude 出口强制 AnchorRMSNorm(1.0)（杜绝入 Core 信号 RMS 欠标度）
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        self.core = nn.ModuleList([
            LoopOmniBlock(cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim), is_core=True)
            for is_mla, is_nope in core_flags
        ])
        self.coda = nn.ModuleList([
            LoopOmniBlock(
                cfg, use_mla=is_mla, rope_dim=(0 if is_nope else cfg.mla_rope_dim),
                is_core=False, use_coda_norm=True,
            )
            for is_mla, is_nope in coda_flags
        ])

        # 时间齐次 InfiLoop + 6D u_r + 有界零初 AdaLN 条件调制器（强锁 adamw_ctrl）
        self.delta_norm = AnchorRMSNorm(d, init_scale=1.0)
        plan_extra = cfg.plan_dim if cfg.use_plan_slots else 0
        film_in = 6 + d + plan_extra
        film_h = 128 if d <= 512 else (192 if d <= 1024 else 256)
        self.film_net = nn.Sequential(
            nn.Linear(film_in, film_h, bias=True),
            nn.SiLU(),
            nn.Linear(film_h, 2 * d, bias=True),
        )
        self.infi_norm = AnchorRMSNorm(d, init_scale=1.0)
        # InfiLoop 打分器强制 bias=False + 零初（配合 D_0=0 实现严格平移不变性）
        self.infi_scorer = nn.Linear(d, 1, bias=False)

        # Prelude-Anchored 持久计划槽 P_c（独立开关，默认 OFF）
        self.plan_slots = PreludePlanSlots(cfg) if cfg.use_plan_slots else None

        # Step-0 休眠头接口（SV-Halt / 能量头 / 事前预算头）
        self.halt_head = nn.Linear(d, 1, bias=True)
        self.energy_head = nn.Linear(d, 1, bias=True)
        self.budget_head = nn.Linear(d, 5, bias=True)

        # 可选 1L KDA-MTP (D=1)：强制 1L KDA + Dense SwiGLU（严禁复用 MoE 块！）
        if cfg.use_mtp:
            self.mtp_proj = Linear(2 * d, d, bias=False)
            self.mtp_block: MTPKDABlock | None = MTPKDABlock(cfg)
            self.mtp_norm: AnchorRMSNorm | None = AnchorRMSNorm(d, init_scale=1.0)
        else:
            self.mtp_proj = None
            self.mtp_block = None
            self.mtp_norm = None

        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        if cfg.mla_rope_dim > 0:
            cos, sin = build_rotary(cfg.sequence_len, cfg.mla_rope_dim, base=cfg.rope_base)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)
        else:
            self.cos = None
            self.sin = None

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

    def set_kda_ckpt_step(self, ckpt_step: int | None) -> None:
        """动态切换全模型所有 KDA 层的 NVRTC 分块重算步长（如 8 或 16；None 走默认/环境变量）。"""
        self.kda_ckpt_step = int(ckpt_step) if ckpt_step is not None else None
        for m in self.modules():
            if isinstance(m, KDAAttention):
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
            elif name.endswith(".w_lambda.weight"):
                nn.init.zeros_(p)
            elif name.endswith(".w_lambda.bias"):
                nn.init.constant_(p, -2.0)  # GDLA 温和冷启：sigmoid(-2.0) ≈ 0.1192
            elif name.endswith(".mla_read_gate.weight"):
                nn.init.zeros_(p)
            elif name.endswith(".mla_read_gate.bias"):
                nn.init.constant_(p, 2.0)  # Core Read-Gate 冷启：sigmoid(+2.0) ≈ 0.8808
            elif name.endswith(".lambda_plan"):
                nn.init.zeros_(p)
            elif name.endswith("alpha_bias"):
                with torch.no_grad():
                    p.copy_(torch.linspace(0.5, 4.5, p.numel(), dtype=p.dtype, device=p.device).view_as(p))
            elif name.endswith("wo.weight") or name.endswith("w_s_down.weight") or name.endswith("w_down"):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

        # AdaLN 末层严格零初始化：Step-0 精确恒等调制 (scale=0, shift=0)
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)
        # InfiLoop scorer 零初无偏置：initial s_r = 0 -> e_r = 1
        nn.init.zeros_(self.infi_scorer.weight)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

    @torch.no_grad()
    def post_step(self) -> None:
        """训练步结束钩子（零 `.item()` 同步）：执行 MLA MuonClip (Q1+Q2) 与 MoE 3-Phase 偏置更新。"""
        for m in self.modules():
            if isinstance(m, MLAAttention):
                m.apply_muon_clip(self.cfg.muon_clip_tau)
            elif isinstance(m, IsoExpMoE):
                m.update_bias()

    @torch.no_grad()
    def pop_step_stats(self) -> dict[str, float | int]:
        """读取并清零 Tier-1 GPU 探针缓冲（仅在 log_every / eval 周期调用）。"""
        peak = 0.0
        triggers = 0
        steps = 0
        for m in self.modules():
            if isinstance(m, MLAAttention):
                peak = max(peak, float(m._peak_logit_window.item()))
                triggers += int(m._clip_triggers.item())
                steps += int(m._clip_steps.item())
                m._peak_logit_window.zero_()
                m._clip_triggers.zero_()
                m._clip_steps.zero_()
        return {
            "mla_max_logit_peak": peak,
            "muon_clip_triggers": triggers,
            "muon_clip_steps": steps,
            "muon_clip_rate": (triggers / steps) if steps > 0 else 0.0,
        }

    @staticmethod
    def _moe_counts_metrics(counts_2d: torch.Tensor) -> tuple[float, float, float, int]:
        """从 [P, N_r] 专家命中计数提取 (min_active_ratio, max_load_ratio, min_norm_entropy, total_hits)。

        仅对命中数达到统计可检验阈值 (>= 4 * N_r) 的 Phase 独立计入最差值，避免冷门相
        仅少量 token 命中时因鸽巢原理触发假性活跃度红线；若所有单相均不足阈值，则合并统计。
        """
        c = counts_2d.float()
        tot_per_p = c.sum(dim=-1)  # [P]
        total_hits = int(tot_per_p.sum().item())
        if total_hits == 0:
            return 1.0, 1.0, 1.0, 0
        n_r = c.size(-1)
        log_nr = math.log(max(n_r, 2))
        min_hits_for_phase = 4.0 * float(n_r)

        eval_rows: list[tuple[torch.Tensor, float]] = []
        for p in range(c.size(0)):
            tp = float(tot_per_p[p].item())
            if tp >= min_hits_for_phase:
                eval_rows.append((c[p], tp))
        if not eval_rows:
            eval_rows.append((c.sum(dim=0), float(total_hits)))

        min_active = 1.0
        max_load = 1.0
        min_ent = 1.0
        for cp, tp in eval_rows:
            active = float((cp > 0).float().mean().item())
            avg = tp / float(n_r)
            load = float((cp.max() / max(avg, 1e-6)).item())
            probs = (cp / tp).clamp_min(1e-12)
            ent = float((-(probs * probs.log()).sum()).item()) / log_nr
            min_active = min(min_active, active)
            max_load = max(max_load, load)
            min_ent = min(min_ent, ent)
        return min_active, max_load, min_ent, total_hits

    @torch.no_grad()
    def diagnostic_stats(
        self,
        idx: torch.Tensor,
        *,
        loop_steps: int | None = None,
        reset_moe_window: bool = True,
    ) -> dict[str, Any]:
        """Tier-2 轻量结构健康探针（不改模型权重、执行后恢复原 train/eval 模式）。"""
        was_training = self.training
        self.eval()
        diag: dict[str, Any] = {}
        try:
            self.forward(idx, targets=None, loop_steps=loop_steps, _diag=diag)
        finally:
            self.train(was_training)

        # 1. FiLM / AdaLN 统计
        f_scales = diag.get("film_scales", [])
        f_shifts = diag.get("film_shifts", [])
        f_sats = diag.get("film_sat_fracs", [])
        film_scale_abs_mean = sum(s[0] for s in f_scales) / max(1, len(f_scales))
        film_scale_abs_max = max((s[1] for s in f_scales), default=0.0)
        film_shift_abs_mean = sum(s[0] for s in f_shifts) / max(1, len(f_shifts))
        film_shift_abs_max = max((s[1] for s in f_shifts), default=0.0)
        film_sat_frac = sum(f_sats) / max(1, len(f_sats))

        # 2. InfiLoop 与循环有效差分
        infi_gamma_r = diag.get("infi_gamma_r", [])
        infi_s_abs_list = diag.get("infi_s_abs", [])
        infi_s_abs_mean = sum(infi_s_abs_list) / max(1, len(infi_s_abs_list))
        core_rel_diff = float(diag.get("core_rel_diff", 0.0))
        prelude_to_loop1_rel_diff = float(diag.get("prelude_to_loop1_rel_diff", 0.0))

        # 3. MoE 活跃度、最大负载、归一化熵与偏置幅值（优先使用训练窗口累计，回退本次探针计数）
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
                    c2d = win_c
                    if stage_name == "core":
                        moe_window_tokens = max(moe_window_tokens, int(win_c.sum().item()) // max(1, moe.topk))
                elif lkey in eval_counts:
                    c2d = eval_counts[lkey].unsqueeze(0)
                else:
                    c2d = win_c
                act, load, ent, hits = self._moe_counts_metrics(c2d)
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

        # 4. Core 相邻循环同 token Top-k 专家 Jaccard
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

        # 5. MLA / GDLA / Read-Gate / Plan-Slots
        mla_diag_peak = max(diag.get("mla_max_logits", [0.0]))
        mla_win_peak = max(
            (float(m._peak_logit_window.item()) for m in self.modules() if isinstance(m, MLAAttention)),
            default=0.0,
        )
        mla_max_logit_peak = max(mla_diag_peak, mla_win_peak)

        clip_trigs = sum(int(m._clip_triggers.item()) for m in self.modules() if isinstance(m, MLAAttention))
        clip_steps = sum(int(m._clip_steps.item()) for m in self.modules() if isinstance(m, MLAAttention))
        muon_clip_rate = (clip_trigs / clip_steps) if clip_steps > 0 else 0.0

        gdla_lams = diag.get("gdla_lambdas", [])
        gdla_lambda_mean = sum(gdla_lams) / len(gdla_lams) if gdla_lams else 0.0
        rg_list = diag.get("mla_read_gates", [])
        mla_read_gate_mean = sum(rg_list) / len(rg_list) if rg_list else None
        plan_lambda_abs = (
            float(torch.tanh(self.plan_slots.lambda_plan).abs().item())
            if self.plan_slots is not None
            else None
        )
        stars_ratios = diag.get("stars_ratios", [])
        stars_ratio_mean = (
            round(sum(s[0] for s in stars_ratios) / len(stars_ratios), 6)
            if stars_ratios
            else None
        )
        stars_ratio_max = (
            round(max(s[1] for s in stars_ratios), 6)
            if stars_ratios
            else None
        )

        return {
            "film_scale_abs_mean": round(film_scale_abs_mean, 6),
            "film_scale_abs_max": round(film_scale_abs_max, 6),
            "film_shift_abs_mean": round(film_shift_abs_mean, 6),
            "film_shift_abs_max": round(film_shift_abs_max, 6),
            "film_sat_frac": round(film_sat_frac, 6),
            "infi_gamma_r": [round(g, 6) for g in infi_gamma_r],
            "infi_s_abs_mean": round(infi_s_abs_mean, 6),
            "core_rel_diff": round(core_rel_diff, 6),
            "prelude_to_loop1_rel_diff": round(prelude_to_loop1_rel_diff, 6),
            "moe_core_active_ratio": round(moe_core_active_ratio, 6),
            "moe_pc_active_ratio": round(moe_pc_active_ratio, 6),
            "moe_core_max_load": round(core_max_load, 4),
            "moe_core_entropy_norm": round(core_min_ent, 6),
            "moe_window_tokens": moe_window_tokens,
            "moe_bias_abs_max": round(moe_bias_abs_max, 6),
            "moe_core_loop_jaccard": round(moe_core_loop_jaccard, 6),
            "mla_max_logit_peak": round(mla_max_logit_peak, 4),
            "muon_clip_rate": round(muon_clip_rate, 6),
            "gdla_lambda_mean": round(gdla_lambda_mean, 6),
            "mla_read_gate_mean": round(mla_read_gate_mean, 6) if mla_read_gate_mean is not None else None,
            "plan_lambda_abs": round(plan_lambda_abs, 6) if plan_lambda_abs is not None else None,
            "stars_ratio_mean": stars_ratio_mean,
            "stars_ratio_max": stars_ratio_max,
        }

    def _run_block(
        self,
        blk: LoopOmniBlock,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        delta_h_norm: torch.Tensor | None,
        phase: int | torch.Tensor,
        router_bias_ext: torch.Tensor | None,
        adaln_scale: torch.Tensor | None = None,
        adaln_shift: torch.Tensor | None = None,
        u_r: torch.Tensor | None = None,
        diag_out: dict[str, Any] | None = None,
        layer_key: str | None = None,
    ) -> torch.Tensor:
        if self.cfg.grad_checkpoint and self.training and torch.is_grad_enabled() and diag_out is None:
            # 仅前向首次执行记录 MoE/MLA 统计，防止反向重算期双倍累计与冗余计数 kernel 开销
            first_call = [True]

            def _ckpt_blk(h_in: torch.Tensor) -> torch.Tensor:
                rec = first_call[0]
                first_call[0] = False
                return blk(
                    h_in,
                    cos=self.cos,
                    sin=self.sin,
                    attn_mask=attn_mask,
                    reset_mask=reset_mask,
                    delta_h_norm=delta_h_norm,
                    phase=phase,
                    router_bias_ext=router_bias_ext,
                    adaln_scale=adaln_scale,
                    adaln_shift=adaln_shift,
                    u_r=u_r,
                    record_stats=rec,
                )

            return grad_ckpt(_ckpt_blk, x, use_reentrant=False)
        return blk(
            x,
            cos=self.cos,
            sin=self.sin,
            attn_mask=attn_mask,
            reset_mask=reset_mask,
            delta_h_norm=delta_h_norm,
            phase=phase,
            router_bias_ext=router_bias_ext,
            adaln_scale=adaln_scale,
            adaln_shift=adaln_shift,
            u_r=u_r,
            diag_out=diag_out,
            layer_key=layer_key,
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
        phase: torch.Tensor,
        tau: float,
        backtrack_flag: float,
        plan_res: torch.Tensor | None,
        plan_ctx: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        router_bias_ext: torch.Tensor | None,
        diag_out: dict[str, Any] | None = None,
        _z_out: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        use_ckpt = (
            self.cfg.grad_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and diag_out is None
        )

        # 1-2. 正交锚点重注入 + 时间齐次 6D 状态描述子 + 有界零初 AdaLN（非嵌套轻量分段重计算）
        def _pre_core(
            h_: torch.Tensor,
            e_: torch.Tensor,
            dh_: torch.Tensor,
            pr_: torch.Tensor | None,
            pc_: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            e_f = e_.float()
            h_f = h_.float()
            e_norm2 = (e_f * e_f).sum(dim=-1, keepdim=True) + 1e-6
            proj = (h_f * e_f).sum(dim=-1, keepdim=True) / e_norm2
            h_tilde = (h_f - proj * e_f + e_f).to(dtype=h_.dtype)

            h_in = h_tilde + pr_ if pr_ is not None else h_tilde

            delta_norm = self.delta_norm(dh_)
            b_init = torch.full((B, T, 1), 1.0 if is_first else 0.0, dtype=torch.float32, device=h_.device)
            log_rho = torch.log(rho_prev + 1e-4).clamp(-6.0, 2.0)
            tau_t = torch.full((B, T, 1), float(tau), dtype=torch.float32, device=h_.device)
            bt_t = torch.full((B, T, 1), float(backtrack_flag), dtype=torch.float32, device=h_.device)
            u_r = torch.cat([
                b_init,
                log_rho,
                kappa_prev,
                gamma_prev,
                tau_t,
                bt_t,
            ], dim=-1)  # [B, T, 6]

            parts = [u_r, delta_norm.float()]
            if pc_ is not None:
                parts.append(pc_.float())
            film_raw = self.film_net(torch.cat(parts, dim=-1))  # FP32 [B, T, 2*d]
            raw_scale, raw_shift = film_raw.chunk(2, dim=-1)
            scale_f = 0.5 * torch.tanh(raw_scale)  # (-0.5, +0.5) => 1 + alpha in (0.5, 1.5)
            shift_f = 0.5 * torch.tanh(raw_shift)  # (-0.5, +0.5)
            if diag_out is not None:
                diag_out.setdefault("film_scales", []).append(
                    (float(scale_f.abs().mean().item()), float(scale_f.abs().max().item()))
                )
                diag_out.setdefault("film_shifts", []).append(
                    (float(shift_f.abs().mean().item()), float(shift_f.abs().max().item()))
                )
                sat = ((raw_scale.abs() > 3.0) | (raw_shift.abs() > 3.0)).float().mean().item()
                diag_out.setdefault("film_sat_fracs", []).append(float(sat))

            adaln_scale = scale_f.to(dtype=h_.dtype)
            adaln_shift = shift_f.to(dtype=h_.dtype)
            return h_in, delta_norm, adaln_scale, adaln_shift, u_r

        if use_ckpt:
            h_in, delta_norm, adaln_scale, adaln_shift, u_r = grad_ckpt(
                _pre_core,
                h,
                e_anchor,
                delta_h,
                plan_res,
                plan_ctx,
                use_reentrant=False,
            )
        else:
            h_in, delta_norm, adaln_scale, adaln_shift, u_r = _pre_core(
                h, e_anchor, delta_h, plan_res, plan_ctx
            )

        # 3. 执行 Core 层组：保持单层 _run_block 重计算（严禁嵌套外层重计算，防 MoE 计次翻倍）
        z = h_in
        for li, blk in enumerate(self.core):
            z = self._run_block(
                blk, z,
                attn_mask=attn_mask,
                reset_mask=reset_mask,
                delta_h_norm=delta_norm,
                phase=phase,
                router_bias_ext=router_bias_ext,
                adaln_scale=adaln_scale,
                adaln_shift=adaln_shift,
                u_r=u_r,
                diag_out=diag_out,
                layer_key=f"core.{li}" if diag_out is not None else None,
            )
        if _z_out is not None:
            _z_out.append(z)

        # 4. InfiLoop 双保险：硬锁 D_0=0 (r=1 必通 gamma_1=1) + 2.0*tanh(raw/2.0) 软上限（后壳轻量重计算）
        def _post_core(
            z_: torch.Tensor,
            h_: torch.Tensor,
            D_: torch.Tensor,
            dh_: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            h_f = h_.float()
            raw_s = self.infi_scorer(self.infi_norm(z_).float())
            s_r = 2.0 * torch.tanh(raw_s / 2.0)
            e_r = torch.exp(s_r)
            if is_first:
                D_new = e_r
                gamma_r = torch.ones_like(e_r)
                h_new_f = z_.float()
            else:
                D_new = self.cfg.infi_beta * D_ + e_r
                gamma_r = e_r / D_new
                h_new_f = h_f + gamma_r * (z_.float() - h_f)
            h_new = h_new_f.to(dtype=h_.dtype)

            if diag_out is not None:
                diag_out.setdefault("infi_gamma_r", []).append(float(gamma_r.mean().item()))
                diag_out.setdefault("infi_s_abs", []).append(float(s_r.abs().mean().item()))

            new_delta = h_new - h_
            nd_f = new_delta.float()
            nh_f = h_new_f
            rho_new = nd_f.norm(dim=-1, keepdim=True) / (nh_f.norm(dim=-1, keepdim=True) + 1e-6)
            if is_first:
                kappa_new = torch.zeros_like(rho_new)
            else:
                df_prev = dh_.float()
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

        if use_ckpt:
            return grad_ckpt(
                _post_core,
                z,
                h,
                D_state,
                delta_h,
                use_reentrant=False,
            )
        return _post_core(z, h, D_state, delta_h)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        loop_steps: int | None = None,
        bptt_steps: int | None = None,
        tau: float | None = None,
        router_bias_ext: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        _diag: dict[str, Any] | None = None,
    ):
        B, T = idx.shape
        if T > self.cfg.sequence_len:
            raise ValueError(f"输入长度 {T} 超过模型 sequence_len {self.cfg.sequence_len}")

        if reset_mask is None and self.cfg.bos_id is not None:
            reset_mask = (idx == self.cfg.bos_id)

        # C3 通路 ④：全网共享一次 MLA 文档块对角因果掩码（无中间 BOS 时为 None 走原生快路径）
        mla_attn_mask = _build_doc_causal_mask(reset_mask)

        R = self.cfg.loop_steps if loop_steps is None else int(loop_steps)
        if R < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R}")
        if bptt_steps is not None and int(bptt_steps) < 1:
            raise ValueError(f"bptt_steps 必须 >= 1，得到 {bptt_steps}")
        tau_val = self.cfg.tau_default if tau is None else float(tau)

        x = self.wte(idx)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)

        # ---- 1. Prelude + 强制 prelude_norm ----
        for li, blk in enumerate(self.prelude):
            x = self._run_block(
                blk, x,
                attn_mask=mla_attn_mask,
                reset_mask=reset_mask,
                delta_h_norm=None,
                phase=0,
                router_bias_ext=None,
                diag_out=_diag,
                layer_key=f"prelude.{li}" if _diag is not None else None,
            )
        e_anchor = self.prelude_norm(x)

        # ---- 2. Prelude-Anchored 计划槽 P_c（独立开关，四步 C3 隔离）----
        if self.plan_slots is not None:
            plan_res, plan_ctx = self.plan_slots(e_anchor, reset_mask=reset_mask)
        else:
            plan_res, plan_ctx = None, None

        # ---- 3. 时间齐次无界 Core 循环（硬锁 D_0 = 0 + 真物理 3-Phase）----
        h = e_anchor
        delta_h = torch.zeros_like(h)
        rho_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
        kappa_prev = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)
        gamma_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
        D_state = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)

        need_stars = ((targets is not None and self.cfg.stars_weight > 0.0) or _diag is not None) and R >= 3
        z_prev: torch.Tensor | None = None
        stars_terms: list[torch.Tensor] = []
        n_nograd = (
            max(0, R - int(bptt_steps))
            if (targets is not None and bptt_steps is not None and R > int(bptt_steps))
            else 0
        )

        h_loop1 = None
        for r in range(R):
            dh_prev = delta_h
            in_grad = (r >= n_nograd)
            if r == 0:
                phase_tok = torch.zeros((B, T), dtype=torch.long, device=idx.device)
            else:
                # 真物理 3-Phase（严禁偷窥总步数 R！纯局部状态决定 Phase 1 / Phase 2）
                phase_tok = torch.where(rho_prev.squeeze(-1) < 0.15, 2, 1)
            z_box: list[torch.Tensor] | None = [] if need_stars else None
            if in_grad:
                h, delta_h, rho_prev, kappa_prev, gamma_prev, D_state = self._forward_core_step(
                    h, e_anchor, delta_h, rho_prev, kappa_prev, gamma_prev, D_state,
                    is_first=(r == 0),
                    phase=phase_tok,
                    tau=tau_val,
                    backtrack_flag=0.0,
                    plan_res=plan_res,
                    plan_ctx=plan_ctx,
                    attn_mask=mla_attn_mask,
                    reset_mask=reset_mask,
                    router_bias_ext=router_bias_ext,
                    diag_out=_diag,
                    _z_out=z_box,
                )
            else:
                with torch.no_grad():
                    h, delta_h, rho_prev, kappa_prev, gamma_prev, D_state = self._forward_core_step(
                        h, e_anchor, delta_h, rho_prev, kappa_prev, gamma_prev, D_state,
                        is_first=(r == 0),
                        phase=phase_tok,
                        tau=tau_val,
                        backtrack_flag=0.0,
                        plan_res=plan_res,
                        plan_ctx=plan_ctx,
                        attn_mask=mla_attn_mask,
                        reset_mask=reset_mask,
                        router_bias_ext=router_bias_ext,
                        diag_out=_diag,
                        _z_out=z_box,
                    )
            if need_stars:
                assert z_box is not None
                z_cur = z_box[0]
                if r >= 2 and z_prev is not None:
                    dz = (z_cur.float() - z_prev.float().detach()).norm(dim=-1)
                    dh_norm = dh_prev.float().detach().norm(dim=-1).clamp_min(1e-3)
                    ratio = dz / dh_norm
                    if in_grad and targets is not None and self.cfg.stars_weight > 0.0:
                        stars_terms.append(F.relu(ratio - 0.92).pow(2).mean())
                    if _diag is not None:
                        _diag.setdefault("stars_ratios", []).append(
                            (float(ratio.mean().item()), float(ratio.max().item()))
                        )
                z_prev = z_cur
            if r == 0:
                h_loop1 = h
        h_core_final = h

        if _diag is not None and h_loop1 is not None:
            ef = e_anchor.float()
            h1f = h_loop1.float()
            hff = h_core_final.float()
            _diag["prelude_to_loop1_rel_diff"] = float(
                ((h1f - ef).norm() / (ef.norm() + 1e-6)).item()
            )
            _diag["core_rel_diff"] = float(
                ((hff - h1f).norm() / (h1f.norm() + 1e-6)).item()
            )

        # ---- 4. Coda ----
        h_coda_mid = None
        mid_idx = max(0, len(self.coda) // 2 - 1)
        for ci, blk in enumerate(self.coda):
            h = self._run_block(
                blk, h,
                attn_mask=mla_attn_mask,
                reset_mask=reset_mask,
                delta_h_norm=None,
                phase=0,
                router_bias_ext=None,
                diag_out=_diag,
                layer_key=f"coda.{ci}" if _diag is not None else None,
            )
            if ci == mid_idx:
                h_coda_mid = h

        out_h = self.norm_f(h)
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight

        if targets is not None:
            if self.matmul_fp8:
                loss = chunked_cross_entropy(
                    out_h.reshape(-1, out_h.size(-1)),
                    lm_weight,
                    targets.reshape(-1),
                    use_fp8=True,
                )
            else:
                loss = fused_cross_entropy_linear(
                    out_h.reshape(-1, out_h.size(-1)),
                    lm_weight,
                    targets.reshape(-1),
                    chunk_size=self.ce_chunk_size,
                )
            if self.cfg.stars_weight > 0.0 and stars_terms:
                loss = loss + float(self.cfg.stars_weight) * torch.stack(stars_terms).mean()
            if self.cfg.use_mtp and self.mtp_block is not None and self.mtp_norm is not None and T > 1:
                bos_id = self.cfg.bos_id
                out_h_mtp = out_h[:, :-1, :]
                boundary_prev = reset_mask[:, 1:] if reset_mask is not None else None
                mtp_valid: torch.Tensor | None = None
                if bos_id is not None:
                    tgt_prev_bos = (targets[:, :-1] == bos_id)
                    tgt_next_bos = (targets[:, 1:] == bos_id)
                    boundary_prev = tgt_prev_bos if boundary_prev is None else (boundary_prev | tgt_prev_bos)
                    # 屏蔽跨文档目标（targets[:, t+1] == BOS）的 MTP 损失
                    mtp_valid = (~tgt_next_bos).reshape(-1)
                if boundary_prev is not None:
                    # 遇跨文档边界清零 out_h 并重置 MTP KDA 态
                    out_h_mtp = out_h_mtp * (~boundary_prev).unsqueeze(-1).to(dtype=out_h_mtp.dtype)
                next_emb = self.wte(targets[:, :-1]).to(dtype=self.compute_dtype)
                mtp_in = self.mtp_proj(torch.cat([out_h_mtp, next_emb], dim=-1))
                mtp_out, _ = self.mtp_block(mtp_in, reset_mask=boundary_prev)
                mtp_h = self.mtp_norm(mtp_out)
                if mtp_valid is not None:
                    if self.matmul_fp8:
                        mtp_loss = _chunked_masked_cross_entropy(
                            mtp_h.reshape(-1, mtp_h.size(-1)),
                            lm_weight,
                            targets[:, 1:].reshape(-1),
                            mtp_valid,
                            use_fp8=True,
                        )
                    else:
                        mtp_targets = torch.where(
                            mtp_valid,
                            targets[:, 1:].reshape(-1),
                            targets.new_full((), -100),
                        )
                        mtp_loss = fused_cross_entropy_linear(
                            mtp_h.reshape(-1, mtp_h.size(-1)),
                            lm_weight,
                            mtp_targets,
                            chunk_size=self.ce_chunk_size,
                            ignore_index=-100,
                        )
                else:
                    if self.matmul_fp8:
                        mtp_loss = chunked_cross_entropy(
                            mtp_h.reshape(-1, mtp_h.size(-1)),
                            lm_weight,
                            targets[:, 1:].reshape(-1),
                            use_fp8=True,
                        )
                    else:
                        mtp_loss = fused_cross_entropy_linear(
                            mtp_h.reshape(-1, mtp_h.size(-1)),
                            lm_weight,
                            targets[:, 1:].reshape(-1),
                            chunk_size=self.ce_chunk_size,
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

    def compute_voi_loss(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        *,
        loop_steps: int | None = None,
        tau: float | None = None,
        reset_mask: torch.Tensor | None = None,
        return_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | None]:
        """无阈值 VoI 元认知决策损失（主干严格 no_grad+detach 隔离，零污染计数/极值统计）。

        - `energy_head(sg(h_{R-1}))` 连续预测再思考 1 轮的边际收益 ``ΔL_t = L_{R-1,t} - L_{R,t}``；
        - `halt_head(sg(h_{R-1}))` 判别客观事实 ``P(ΔL_t <= 0)``（零人为阈值）。
        """
        R = self.cfg.loop_steps if loop_steps is None else int(loop_steps)
        if R < 2:
            raise ValueError(f"compute_voi_loss 要求 loop_steps >= 2，得到 {R}")
        B, T = idx.shape
        if T > self.cfg.sequence_len:
            raise ValueError(f"输入长度 {T} 超过模型 sequence_len {self.cfg.sequence_len}")
        if reset_mask is None and self.cfg.bos_id is not None:
            reset_mask = (idx == self.cfg.bos_id)
        mla_attn_mask = _build_doc_causal_mask(reset_mask)
        tau_val = self.cfg.tau_default if tau is None else float(tau)
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight

        with torch.no_grad():
            x = self.wte(idx)
            if x.dtype != self.compute_dtype:
                x = x.to(self.compute_dtype)
            for blk in self.prelude:
                x = self._run_block(
                    blk, x,
                    attn_mask=mla_attn_mask,
                    reset_mask=reset_mask,
                    delta_h_norm=None,
                    phase=0,
                    router_bias_ext=None,
                )
            e_anchor = self.prelude_norm(x)
            if self.plan_slots is not None:
                plan_res, plan_ctx = self.plan_slots(e_anchor, reset_mask=reset_mask)
            else:
                plan_res, plan_ctx = None, None

            h = e_anchor
            delta_h = torch.zeros_like(h)
            rho_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
            kappa_prev = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)
            gamma_prev = torch.ones(B, T, 1, dtype=torch.float32, device=idx.device)
            D_state = torch.zeros(B, T, 1, dtype=torch.float32, device=idx.device)

            h_prev: torch.Tensor | None = None
            for r in range(R):
                if r == 0:
                    phase_tok = torch.zeros((B, T), dtype=torch.long, device=idx.device)
                else:
                    phase_tok = torch.where(rho_prev.squeeze(-1) < 0.15, 2, 1)
                h, delta_h, rho_prev, kappa_prev, gamma_prev, D_state = self._forward_core_step(
                    h, e_anchor, delta_h, rho_prev, kappa_prev, gamma_prev, D_state,
                    is_first=(r == 0),
                    phase=phase_tok,
                    tau=tau_val,
                    backtrack_flag=0.0,
                    plan_res=plan_res,
                    plan_ctx=plan_ctx,
                    attn_mask=mla_attn_mask,
                    reset_mask=reset_mask,
                    router_bias_ext=None,
                )
                if r == R - 2:
                    h_prev = h
            h_curr = h
            assert h_prev is not None

            def _token_losses(h_state: torch.Tensor) -> torch.Tensor:
                z_c = h_state
                for blk in self.coda:
                    z_c = self._run_block(
                        blk, z_c,
                        attn_mask=mla_attn_mask,
                        reset_mask=reset_mask,
                        delta_h_norm=None,
                        phase=0,
                        router_bias_ext=None,
                    )
                out_c = self.norm_f(z_c)
                flat_h = out_c.reshape(-1, out_c.size(-1))
                flat_y = targets.reshape(-1)
                w_lm = lm_weight.to(dtype=flat_h.dtype)
                n_tok = flat_h.size(0)
                chunk_sz = 256
                loss_chunks: list[torch.Tensor] = []
                for st in range(0, n_tok, chunk_sz):
                    en = min(st + chunk_sz, n_tok)
                    logits_c = F.linear(flat_h[st:en], w_lm).float()
                    loss_chunks.append(F.cross_entropy(logits_c, flat_y[st:en], reduction="none"))
                return torch.cat(loss_chunks, dim=0).view(B, T)

            loss_prev = _token_losses(h_prev)
            loss_curr = _token_losses(h_curr)
            raw_delta = loss_prev - loss_curr
            delta_target = raw_delta.clamp(-2.0, 4.0)
            halt_target = (raw_delta <= 0.0).to(dtype=torch.float32)

        h_in = h_prev.detach().float()
        pred_gain = self.energy_head(h_in).squeeze(-1)
        halt_logit = self.halt_head(h_in).squeeze(-1)
        voi_loss = (
            F.smooth_l1_loss(pred_gain, delta_target, beta=0.2)
            + F.binary_cross_entropy_with_logits(halt_logit, halt_target)
        )

        if not return_metrics:
            return voi_loss, None

        with torch.no_grad():
            pg = pred_gain.reshape(-1)
            dt = delta_target.reshape(-1)
            pg_c = pg - pg.mean()
            dt_c = dt - dt.mean()
            denom = pg_c.norm() * dt_c.norm()
            corr = float(((pg_c * dt_c).sum() / denom).item()) if float(denom.item()) > 1e-8 else 0.0
            halt_acc = float((((halt_logit > 0.0) == (raw_delta <= 0.0)).float().mean()).item())
            metrics = {
                "voi_loss": float(voi_loss.item()),
                "voi_mean_delta": float(raw_delta.mean().item()),
                "voi_halt_acc": halt_acc,
                "voi_gain_corr": corr,
            }
        return voi_loss, metrics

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
    ):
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
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
    ) -> torch.Tensor:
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
