# -*- coding: utf-8 -*-
r"""Loop-Omni v0.3.0（199M 全原生全模态 · 全链路自适应基座）主模型实现。

核心结构（严格对齐 docs/loop_omni_v0.3.0_spec.md 与 198,976,886 精确参数账本）：
1. **原生视听前端（2,050,272 参）**：
   - `VisionConvStem` (`1,070,048`): 4 层 `3×3/s2` Conv2d (`3→48→96→192→384`) + `RMSNorm + SiLU`
     接 `1×1 Conv2d (384→512)` + `RMSNorm(512)`，原生 `16×16` 下采样；
   - `AudioConvStem` (`980,224`): `Conv1d(80→256, k=3, s=2, p=1) + RMSNorm` →
     `Conv1d(256→512, k=5, s=4, p=2) + RMSNorm` → `Linear(512→512) + RMSNorm`（10ms Mel → 12.5Hz / 80ms）。
   - 三模态独立入口 `AnchorRMSNorm(d)`（文本 / 视觉 / 音频各自独立对齐）。
2. **`2L Prelude → 原生逐词自适应深度 LoopGate(h^(r), Δh^(r))`（`R_t ∈ [0, loop_max_steps]`）+ `InfiLoop`**：
   - Prelude (`L0 KDA+`, `L1 MHA-8 4096 滑窗 3D 交错 MRoPE + 帧内全双向`) + `DynPKM-Pre` + `prelude_norm` → `e_t`；
   - 全局共享 MQA 原文投影 `W_raw_mqa (512→128) + k_raw_norm (64)` → `k_raw, v_raw [N, 64]`；
   - 统一思考预算 `LoopGate`（`w_loop: 2d→1` + `1/sqrt(2d)` 缩放 + `b_loop` + 对偶影子价 `lambda_loop` + 防饿死补贴 `mu_loop_mod[3]>=0` + 5% 探索）：
     门控输入严格 `stopgrad` 隔离主干；探索位仅探 1 步不晋级、严格 `c_fwd = 0` 且 STE `dc/dp = 2`；
   - `L2–L4 KDA+` 与 `L5(r=0)` 全序列 K/V 统一用 `c_r` 插值；`R_t = 0` 纯多模态块不出 Query、不过 FFN/MoE、不循环，
     但仍用 `e_t` 写入 `L5(r=0)` / `L7` 压槽池并更新 `L6 KDA+` 状态，保持 100% 物理可达。
3. **`75% KDA+` + `L5/L7` 纯 NoPE 全 MHA-8 跨层统一 `lambda_slot` 弹性压槽 + 每查询因果 MQA 原文展开**：
   - `KDA+`（5 层：`L0, L2, L3, L4, L6`）：L2 归一 Q/K、`β_e∈(0,2)`、`β_w∈(0,1)`、双时间半群衰减、WY 等价复用；
   - `L5/L7 MHA-8`：NoPE + 默认 `SSMax` + `2%` 随机强开破局（`L5 + L7` 16 头共用统一影子价 `lambda_slot` + 每头补贴 `mu_slot_head[H]>=0`，`b_slot[H]` 置于 `6·tanh(s_raw/6)` 内，门控输入 `stopgrad` 隔离主干）
     + 每查询独立因果 `top-k_raw` MQA 原文展开（`15% Raw-Drop` + 中心化路由 STE + 内置 `AnchorRMSNorm`）；
   - `L5` 仅 `r=0` 压缩 1 份单一槽表（`slot_compress_kv`），`r>=1` 直接复用（`slot_attend_cached`）并仅对 `k/v/w_raw` 按 `r0_run_tokens / max(r0_run_tokens, total_run_tokens)` 缩放反向梯度，`u_b` 不打折与 `L7` 公平竞争。
4. **MoE 与全局共享 `DynPKM`**：
   - Prelude/Coda 4 层均衡 MoE（`1×512` 共享 + `8×384 top-2` 归一化门控）；
   - Core 4 层细粒度非对称 MoE（`1×1536` 宽共享 + `64×256 top-4` 不归一化门控，路由 `[h; Δh]`）；
   - 全局共享双层 `DynPKM`（`2×192×192`, `key_dim=64`, `val_dim=512`, `topk=8`）。
"""
from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from dataclasses import dataclass, fields
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .common import pick_compute_dtype, pick_device
from .config import DEFAULT_LOOP_OMNI_V3_PARAMS
from .fp8 import fp8_linear
from .fused_ops_nvrtc import (
    fused_anchor_orth_decay_nvrtc,
    fused_anchor_rmsnorm,
    fused_causal_dwconv_k4_silu,
    fused_cross_entropy_linear,
    fused_head_anchor_rmsnorm,
    fused_interleaved_mrope_3d_nvrtc,
    fused_kda_gate_prep,
    fused_kda_qkv_dwconv_l2norm,
    fused_l1_sliding_attn_nvrtc,
    fused_residual_anchor_rmsnorm,
    fused_soft_floor_norm_nvrtc,
)
from .loop_omni import AnchorRMSNorm, DynPKM
from .model import GPT, Linear
from .moe_nvrtc import (
    ensure_moe_bf16_shadows,
    expert_counts_and_offsets,
    fused_moe_dispatch_swiglu_nvrtc,
    fused_moe_router_topk_nvrtc,
    fused_shared_swiglu_nvrtc,
    refresh_moe_bf16_shadows,
)
from .pkm_nvrtc import (
    pkm_center_l2norm_nvrtc,
    pkm_gather_swiglu_nvrtc,
    pkm_outnorm_gate_res_nvrtc,
    pkm_prep_input_nvrtc,
    pkm_route_2level_nvrtc,
)

# Cross-worker Stage 1 shims (cleanly live once r3/r4 workers merge)
_SHARED_HAS_DW_ACCUM = "dw_accum" in inspect.signature(fused_shared_swiglu_nvrtc).parameters
_PKM_PREP_HAS_RETURN_H_NORM = "return_h_norm" in inspect.signature(pkm_prep_input_nvrtc).parameters
_MROPE_HAS_LAYOUT = "layout" in inspect.signature(fused_interleaved_mrope_3d_nvrtc).parameters
_L1_HAS_LAYOUT = "layout" in inspect.signature(fused_l1_sliding_attn_nvrtc).parameters
_L1_USE_BTHD = _MROPE_HAS_LAYOUT and _L1_HAS_LAYOUT
try:
    from .slot_mha_nvrtc import fused_slot_prepare_kv_gate_nvrtc
except ImportError:
    fused_slot_prepare_kv_gate_nvrtc = None  # type: ignore[assignment]
try:
    from .pkm_nvrtc import pkm_score_route_2level_nvrtc
except ImportError:
    pkm_score_route_2level_nvrtc = None  # type: ignore[assignment]

LOOP_OMNI_V3_VERSION = "0.3.0"
_DELTA_H_SOFT_FLOOR_SQ = 0.05 ** 2
_VALID_CKPT_MODES = ("all", "kda", "deep3", "kda+deep3", "none")

# SuperBPE-64k 控制槽 ID 常量（只读映射，绝不修改 tokenizer.json）
CTRL_BOS_ID = 65280
CTRL_EOS_ID = 65281
CTRL_PAD_ID = 65282
CTRL_FRAME_S_ID = 65291
CTRL_FRAME_E_ID = 65292
CTRL_AUDIO_S_ID = 65293
CTRL_AUDIO_E_ID = 65294
CTRL_IM_START_ID = 65295
CTRL_IM_END_ID = 65296
CTRL_VID_S_ID = 65303
CTRL_VID_E_ID = 65304


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

@dataclass
class LoopOmniV3Config:
    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    arch: str = "loop_omni_v3"
    # 结构与阶段可配项（与 src.config.DEFAULT_LOOP_OMNI_V3_PARAMS 严格对齐）
    prelude_layers: int = 2
    core_layers: int = 4
    coda_layers: int = 2
    loop_steps: int = 4
    loop_train_min: int = 1
    loop_train_max: int = 8
    loop_train_peak: int = 4
    loop_train_decay: float = 0.72
    anchor_orth_decay: float = 0.55
    infi_unit_d1: bool = True
    infi_beta: float = 0.88
    kda_rank: int = 128
    l1_window: int = 4096
    d_raw: int = 128
    m_max: int = 64
    raw_top_slots: int = 4
    max_raw_tokens: int = 64
    raw_group_size: int = 16
    raw_lambda_route: float = 0.1
    moe_shared: int = 1
    moe_shared_dim: int = 512
    moe_routed_pc: int = 8
    moe_routed_dim: int = 384
    moe_pc_topk: int = 2
    moe_core_shared_dim: int = 1536
    moe_routed_core: int = 64
    moe_core_routed_dim: int = 256
    moe_core_topk: int = 4
    moe_core_unnorm_gate: bool = True
    pkm_grid: int = 192
    pkm_key_dim: int = 64
    pkm_val_dim: int = 512
    pkm_topk: int = 8
    pkm_bias_lr: float = 0.005
    tie_embeddings: bool = True
    grad_checkpoint: bool = False
    router_bias_lr: float = 0.002
    core_lr_scale: float = 0.5
    enable_slot_compression: bool = True
    enable_core_skip: bool = True
    enable_raw_expand: bool = True
    enable_multimodal: bool = True
    loop_max_steps: int = 8
    loop_target_depth: float = 2.5
    loop_warmup_depth: float = 4.0
    loop_warmup_steps: int = 1000
    loop_min_mod_depth: float = 0.15
    loop_explore_prob: float = 0.05
    loop_dual_lr: float = 0.08
    slot_target_rate: float = 0.125
    slot_warmup_rate: float = 0.35
    slot_warmup_steps: int = 1000
    slot_rand_open_prob: float = 0.02
    slot_min_head_rate: float = 0.02
    slot_dual_lr: float = 0.08
    slot_s_cap_ratio: float = 4.0
    raw_drop_prob: float = 0.15
    fp8_core_moe_and_head: bool = False
    # 内部固定常量
    adamw_lr_scale: float = 0.125
    pkm_table_lr_scale: float = 5.0
    pkm_bias_clamp: float = 1.5
    adamw_eps: float = 1e-8
    bias_clamp: float = 2.0
    rope_base: float = 10000.0
    bos_id: int | None = None

    @property
    def n_eff_layers(self) -> int:
        return self.prelude_layers + self.loop_steps * self.core_layers + self.coda_layers

    def __post_init__(self) -> None:
        self.loop_max_steps = int(self.loop_max_steps)
        self.loop_target_depth = float(self.loop_target_depth)
        self.loop_warmup_depth = float(self.loop_warmup_depth)
        self.loop_warmup_steps = int(self.loop_warmup_steps)
        self.loop_min_mod_depth = float(self.loop_min_mod_depth)
        self.loop_explore_prob = float(self.loop_explore_prob)
        self.loop_dual_lr = float(self.loop_dual_lr)
        self.slot_dual_lr = float(self.slot_dual_lr)
        if self.loop_max_steps < 1:
            raise ValueError("LoopOmniV3Config: loop_max_steps 必须 >= 1")
        if not (0.0 < self.loop_target_depth <= self.loop_max_steps):
            raise ValueError("LoopOmniV3Config: 必须满足 0 < loop_target_depth <= loop_max_steps")
        if not (0.0 < self.loop_warmup_depth <= self.loop_max_steps):
            raise ValueError("LoopOmniV3Config: 必须满足 0 < loop_warmup_depth <= loop_max_steps")
        if self.loop_warmup_steps < 0:
            raise ValueError("LoopOmniV3Config: loop_warmup_steps 必须 >= 0")
        if not (0.0 <= self.loop_min_mod_depth <= self.loop_target_depth):
            raise ValueError("LoopOmniV3Config: 必须满足 0 <= loop_min_mod_depth <= loop_target_depth")
        if not (0.0 <= self.loop_explore_prob <= 1.0):
            raise ValueError("LoopOmniV3Config: loop_explore_prob 必须在 [0, 1] 内")
        if self.loop_dual_lr < 0.0:
            raise ValueError("LoopOmniV3Config: loop_dual_lr 必须 >= 0")
        if self.slot_dual_lr < 0.0:
            raise ValueError("LoopOmniV3Config: slot_dual_lr 必须 >= 0")
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniV3Config: n_embd / n_head 必须等于 head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniV3Config: n_embd 与 head_dim 必须是 16 的倍数")
        if self.prelude_layers < 2 or self.core_layers < 2 or self.coda_layers < 2 or self.loop_steps < 1:
            raise ValueError("LoopOmniV3Config: prelude / core / coda 层数须 >= 2 且 loop_steps >= 1")
        if self.d_raw < 16 or self.d_raw % 2 != 0 or self.d_raw // 2 != self.head_dim:
            raise ValueError("LoopOmniV3Config: MQA 原文缓存要求 d_raw == 2 * head_dim")


# ---------------------------------------------------------------------------
# 基础构件与内核桥接
# ---------------------------------------------------------------------------

def _is_cuda_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _sync_bf16_tensor_shadow(
    owner: nn.Module,
    buf_name: str,
    ver_attr: str,
    src: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    only_if_stale: bool = True,
) -> torch.Tensor | None:
    if (not src.is_cuda) or target_dtype not in (torch.bfloat16, torch.float16) or src.dtype == target_dtype:
        return None
    buf = getattr(owner, buf_name, None)
    ready = (
        isinstance(buf, torch.Tensor)
        and buf.shape == src.shape
        and buf.device == src.device
        and buf.dtype == target_dtype
    )
    ver = (src._version, str(src.device), target_dtype)
    if only_if_stale and ready and getattr(owner, ver_attr, None) == ver:
        return buf
    if not ready and _is_cuda_capturing(src.device):
        return None
    with torch.no_grad():
        if not ready:
            buf = torch.empty(src.shape, dtype=target_dtype, device=src.device)
            owner.register_buffer(buf_name, buf, persistent=False)
        buf.copy_(src)
    setattr(owner, ver_attr, ver)
    return buf


def _sync_stacked_bf16_shadow(
    owner: nn.Module,
    buf_name: str,
    linears: tuple["BF16Linear", ...],
    target_dtype: torch.dtype,
    *,
    only_if_stale: bool = True,
) -> torch.Tensor | None:
    if not linears:
        return None
    w0 = linears[0].weight
    if (not w0.is_cuda) or target_dtype not in (torch.bfloat16, torch.float16):
        return None
    total_out = sum(int(m.weight.size(0)) for m in linears)
    in_dim = int(w0.size(1))
    buf = getattr(owner, buf_name, None)
    ready = (
        isinstance(buf, torch.Tensor)
        and buf.shape == (total_out, in_dim)
        and buf.device == w0.device
        and buf.dtype == target_dtype
    )
    ver_attr = f"{buf_name}_ver"
    ver = tuple((m.weight._version, str(m.weight.device), target_dtype) for m in linears)
    if only_if_stale and ready and getattr(owner, ver_attr, None) == ver:
        return buf
    if not ready and _is_cuda_capturing(w0.device):
        return None
    with torch.no_grad():
        if not ready:
            buf = torch.empty((total_out, in_dim), dtype=target_dtype, device=w0.device)
            owner.register_buffer(buf_name, buf, persistent=False)
        off = 0
        for m in linears:
            rows = int(m.weight.size(0))
            buf[off:off + rows].copy_(m.weight)
            off += rows
    setattr(owner, ver_attr, ver)
    return buf


class _BF16ShadowLinearFn(torch.autograd.Function):
    """使用 persistent=False BF16 影子权重的前/反向，免除每次 forward 的 FP32->BF16 拷贝，支持 Core R 轮原地 dW 累加。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        w_shadow: torch.Tensor,
        b_shadow: torch.Tensor | None,
        dw_accum: dict[str, Any] | None = None,
    ):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        y = F.linear(x_2d, w_shadow, b_shadow)
        ctx.save_for_backward(x_2d, w_shadow)
        ctx.meta = (orig_shape, weight.dtype, (bias.dtype if bias is not None else None))
        ctx.dw_accum = dw_accum
        return y.view(*orig_shape[:-1], w_shadow.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_shadow = ctx.saved_tensors
        orig_shape, w_dt, b_dt = ctx.meta
        dw_accum = ctx.dw_accum
        dy_2d = grad_out.reshape(-1, w_shadow.size(0))
        dx = None
        if ctx.needs_input_grad[0]:
            dx = (dy_2d @ w_shadow).view(*orig_shape)
        need_w = ctx.needs_input_grad[1]
        need_b = (b_dt is not None and ctx.needs_input_grad[2])
        use_accum = (dw_accum is not None and need_w)
        if use_accum:
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            dw_bf = dy_2d.t() @ x_2d
            if dw_accum.get("dw") is None:
                dw_f32 = dw_bf.float()
            else:
                dw_f32 = dw_accum["dw"]
                dw_f32.add_(dw_bf)
            db_f32 = dw_accum.get("db")
            if need_b:
                bi = dy_2d.float().sum(dim=0)
                if db_f32 is None:
                    db_f32 = bi
                else:
                    db_f32.add_(bi)
            if rem > 0:
                dw_accum["dw"] = dw_f32
                dw_accum["db"] = db_f32
                return dx, None, None, None, None, None
            dw_accum["dw"] = None
            dw_accum["db"] = None
            dw = dw_f32 if dw_f32.dtype == w_dt else dw_f32.to(dtype=w_dt)
            db = (db_f32 if db_f32.dtype == b_dt else db_f32.to(dtype=b_dt)) if (need_b and db_f32 is not None) else None
            return dx, dw, db, None, None, None

        dw = None
        if need_w:
            dw_bf = dy_2d.t() @ x_2d
            dw = dw_bf if dw_bf.dtype == w_dt else dw_bf.to(dtype=w_dt)
        db = None
        if need_b:
            db = dy_2d.float().sum(dim=0)
            if db.dtype != b_dt:
                db = db.to(dtype=b_dt)
        return dx, dw, db, None, None, None


class _BF16ShadowBMMFn(torch.autograd.Function):
    """使用 persistent=False BF16 影子权重的 per-head BMM (`bqhd,hde->bqhe`)，零拷贝 strided out + Core dW 累加。"""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        weight: torch.Tensor,
        w_shadow: torch.Tensor,
        dw_accum: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        B, T_q, H, dh = q.shape
        M = B * T_q
        if M == 0:
            ctx.save_for_backward(q, w_shadow)
            ctx.meta = (B, T_q, H, dh, weight.dtype)
            ctx.dw_accum = dw_accum
            return q.new_empty(q.shape)
        q_mhd = q.reshape(M, H, dh)
        q_h = q_mhd.transpose(0, 1)  # [H, M, dh] strided view
        out_mhd = torch.empty((M, H, dh), dtype=q.dtype, device=q.device)
        torch.bmm(q_h, w_shadow, out=out_mhd.transpose(0, 1))
        ctx.save_for_backward(q_mhd, w_shadow)
        ctx.meta = (B, T_q, H, dh, weight.dtype)
        ctx.dw_accum = dw_accum
        return out_mhd.view(B, T_q, H, dh)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_mhd, w_shadow = ctx.saved_tensors
        B, T_q, H, dh, w_dt = ctx.meta
        dw_accum = ctx.dw_accum
        M = B * T_q
        need_q = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        if M == 0:
            dq = q_mhd.new_empty((B, T_q, H, dh)) if need_q else None
            if need_w and dw_accum is not None:
                rem = int(dw_accum.get("remaining", 1)) - 1
                dw_accum["remaining"] = rem
                if rem > 0:
                    if dw_accum.get("dw") is None:
                        dw_accum["dw"] = torch.zeros(w_shadow.shape, dtype=torch.float32, device=w_shadow.device)
                    return dq, None, None, None
                dw_f32 = dw_accum.get("dw")
                dw_accum["dw"] = None
                if dw_f32 is None:
                    dw_f32 = torch.zeros(w_shadow.shape, dtype=torch.float32, device=w_shadow.device)
                return dq, (dw_f32 if w_dt == torch.float32 else dw_f32.to(dtype=w_dt)), None, None
            dw = torch.zeros(w_shadow.shape, dtype=w_dt, device=w_shadow.device) if need_w else None
            return dq, dw, None, None

        dy_h = grad_out.reshape(M, H, dh).transpose(0, 1)  # [H, M, dh]
        dq = None
        if need_q:
            dq_mhd = torch.empty((M, H, dh), dtype=q_mhd.dtype, device=q_mhd.device)
            torch.bmm(dy_h, w_shadow.transpose(1, 2), out=dq_mhd.transpose(0, 1))
            dq = dq_mhd.view(B, T_q, H, dh)
        dw = None
        if need_w:
            q_h = q_mhd.transpose(0, 1)
            dw_bf = torch.bmm(q_h.transpose(1, 2), dy_h)
            if dw_accum is not None:
                rem = int(dw_accum.get("remaining", 1)) - 1
                dw_accum["remaining"] = rem
                if dw_accum.get("dw") is None:
                    dw_f32 = dw_bf.float()
                else:
                    dw_f32 = dw_accum["dw"]
                    dw_f32.add_(dw_bf)
                if rem > 0:
                    dw_accum["dw"] = dw_f32
                else:
                    dw_accum["dw"] = None
                    dw = dw_f32 if dw_f32.dtype == w_dt else dw_f32.to(dtype=w_dt)
            else:
                dw = dw_bf if dw_bf.dtype == w_dt else dw_bf.to(dtype=w_dt)
        return dq, dw, None, None


def _run_bf16_linear(
    linear: "BF16Linear",
    x: torch.Tensor,
    *,
    dw_accum: dict[str, Any] | None = None,
) -> torch.Tensor:
    if dw_accum is None:
        return linear(x)
    w = getattr(linear, "_eval_w_cache", None)
    if w is not None and w.dtype == x.dtype:
        b = getattr(linear, "_eval_b_cache", None)
        return F.linear(x, w, b)
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and linear.weight.dtype != x.dtype:
        ws = _sync_bf16_tensor_shadow(linear, "_w_bf16_shadow", "_w_bf16_ver", linear.weight, x.dtype, only_if_stale=True)
        if ws is not None:
            bs = None
            if linear.bias is not None:
                bs = (
                    linear.bias
                    if linear.bias.dtype == x.dtype
                    else _sync_bf16_tensor_shadow(linear, "_b_bf16_shadow", "_b_bf16_ver", linear.bias, x.dtype, only_if_stale=True)
                )
            if not torch.is_grad_enabled():
                return F.linear(x, ws, bs)
            return _BF16ShadowLinearFn.apply(x, linear.weight, linear.bias, ws, bs, dw_accum)
    return linear(x)


class _FusedStackedLinearFn(torch.autograd.Function):
    """合并多个共享输入的 BF16Linear 为单次大 GEMM，支持 Core R 轮原地 dW 累加。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat_bf16: torch.Tensor,
        widths: tuple[int, ...],
        has_bias: tuple[bool, ...],
        dw_accum: dict[str, Any] | None,
        *wb_args: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = len(widths)
        x_2d = x.reshape(-1, orig_shape[-1])
        y_cat = F.linear(x_2d, w_cat_bf16)
        if any(has_bias):
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if has_bias[i]:
                    b_t = wb_args[k + i]
                    assert b_t is not None
                    y_cat[:, off:off + w_sz].add_(b_t.to(dtype=x.dtype))
                off += w_sz
        ctx.save_for_backward(x_2d, w_cat_bf16)
        ctx.widths = widths
        ctx.has_bias = has_bias
        ctx.dw_accum = dw_accum
        ctx.orig_shape = orig_shape
        ctx.w_dtypes = tuple(wb_args[i].dtype for i in range(k))
        ctx.b_dtypes = tuple((wb_args[k + i].dtype if has_bias[i] else None) for i in range(k))
        return y_cat.view(*orig_shape[:-1], w_cat_bf16.size(0))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_cat_bf16 = ctx.saved_tensors
        widths = ctx.widths
        has_bias = ctx.has_bias
        dw_accum = ctx.dw_accum
        k = len(widths)
        dy_2d = grad_out.reshape(-1, w_cat_bf16.size(0))
        dx = (dy_2d @ w_cat_bf16).view(*ctx.orig_shape) if ctx.needs_input_grad[0] else None

        w_needs = ctx.needs_input_grad[5:5 + k]
        b_needs = ctx.needs_input_grad[5 + k:5 + 2 * k]
        need_any_w = any(w_needs)
        need_all_w = all(w_needs)
        need_any_b = any(has_bias[i] and b_needs[i] for i in range(k))

        use_accum = (dw_accum is not None and need_all_w)
        if use_accum:
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            is_first = dw_accum.get("dw") is None
            dw_bf = dy_2d.t() @ x_2d
            if is_first:
                dw_f32 = dw_bf.float()
            else:
                dw_f32 = dw_accum["dw"]
                dw_f32.add_(dw_bf)
            dbs = dw_accum.get("dbs")
            if need_any_b:
                if dbs is None:
                    dbs = [None] * k
                off = 0
                for i in range(k):
                    w_sz = widths[i]
                    if has_bias[i] and b_needs[i]:
                        bi = dy_2d[:, off:off + w_sz].float().sum(dim=0)
                        if dbs[i] is None:
                            dbs[i] = bi
                        else:
                            dbs[i].add_(bi)
                    off += w_sz
            if rem > 0:
                dw_accum["dw"] = dw_f32
                dw_accum["dbs"] = dbs
                return (dx, None, None, None, None, *([None] * (2 * k)))
            dw_accum["dw"] = None
            dw_accum["dbs"] = None
            dw_list: list[torch.Tensor | None] = []
            db_list: list[torch.Tensor | None] = []
            off = 0
            for i in range(k):
                w_sz = widths[i]
                sl = dw_f32[off:off + w_sz]
                w_dt = ctx.w_dtypes[i]
                dw_list.append(sl if sl.dtype == w_dt else sl.to(dtype=w_dt))
                if has_bias[i] and b_needs[i] and dbs is not None and dbs[i] is not None:
                    b_dt = ctx.b_dtypes[i]
                    db_list.append(dbs[i] if dbs[i].dtype == b_dt else dbs[i].to(dtype=b_dt))
                else:
                    db_list.append(None)
                off += w_sz
            return (dx, None, None, None, None, *dw_list, *db_list)

        dw_list = [None] * k
        db_list = [None] * k
        if need_any_w:
            dw_cat = dy_2d.t() @ x_2d
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if w_needs[i]:
                    sl = dw_cat[off:off + w_sz]
                    w_dt = ctx.w_dtypes[i]
                    dw_list[i] = sl if sl.dtype == w_dt else sl.to(dtype=w_dt)
                off += w_sz
        if need_any_b:
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if has_bias[i] and b_needs[i]:
                    bi = dy_2d[:, off:off + w_sz].float().sum(dim=0)
                    b_dt = ctx.b_dtypes[i]
                    db_list[i] = bi if bi.dtype == b_dt else bi.to(dtype=b_dt)
                off += w_sz
        return (dx, None, None, None, None, *dw_list, *db_list)


def _run_stacked_linear(
    owner: nn.Module,
    buf_name: str,
    linears: tuple["BF16Linear", ...],
    x: torch.Tensor,
    *,
    dw_accum: dict[str, Any] | None = None,
) -> torch.Tensor:
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        w_cat = _sync_stacked_bf16_shadow(owner, buf_name, linears, x.dtype, only_if_stale=True)
        if w_cat is not None:
            if not torch.is_grad_enabled():
                orig_shape = x.shape
                y_cat = F.linear(x.reshape(-1, orig_shape[-1]), w_cat)
                off = 0
                for m in linears:
                    w_sz = int(m.weight.size(0))
                    if m.bias is not None:
                        y_cat[:, off:off + w_sz].add_(m.bias.to(dtype=x.dtype))
                    off += w_sz
                return y_cat.view(*orig_shape[:-1], w_cat.size(0))
            widths = tuple(int(m.weight.size(0)) for m in linears)
            has_bias = tuple(m.bias is not None for m in linears)
            wb_args = [m.weight for m in linears] + [m.bias for m in linears]
            return _FusedStackedLinearFn.apply(x, w_cat, widths, has_bias, dw_accum, *wb_args)
    return torch.cat([m(x) for m in linears], dim=-1)


class _FusedStackedLinearSplitFn(torch.autograd.Function):
    """单次大 GEMM 并直接返回 split 元组，彻底消除 SliceBackward0 与零填 add_ 风暴，支持 Core dW 累加。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_cat_bf16: torch.Tensor,
        widths: tuple[int, ...],
        split_sizes: tuple[int, ...],
        has_bias: tuple[bool, ...],
        dw_accum: dict[str, Any] | None,
        *wb_args: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        orig_shape = x.shape
        k = len(widths)
        x_2d = x.reshape(-1, orig_shape[-1])
        y_cat = F.linear(x_2d, w_cat_bf16)
        if any(has_bias):
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if has_bias[i]:
                    b_t = wb_args[k + i]
                    assert b_t is not None
                    y_cat[:, off:off + w_sz].add_(b_t if b_t.dtype == x.dtype else b_t.to(dtype=x.dtype))
                off += w_sz
        ctx.save_for_backward(x_2d, w_cat_bf16)
        ctx.widths = widths
        ctx.split_sizes = split_sizes
        ctx.has_bias = has_bias
        ctx.dw_accum = dw_accum
        ctx.orig_shape = orig_shape
        ctx.w_dtypes = tuple(wb_args[i].dtype for i in range(k))
        ctx.b_dtypes = tuple((wb_args[k + i].dtype if has_bias[i] else None) for i in range(k))
        return y_cat.view(*orig_shape[:-1], w_cat_bf16.size(0)).split(split_sizes, dim=-1)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        x_2d, w_cat_bf16 = ctx.saved_tensors
        widths = ctx.widths
        split_sizes = ctx.split_sizes
        has_bias = ctx.has_bias
        dw_accum = ctx.dw_accum
        k = len(widths)
        total_out = w_cat_bf16.size(0)
        N = x_2d.size(0)

        if all(g is None for g in grad_outs):
            return (None,) * (6 + 2 * k)

        if N == 0:
            dy_2d = x_2d.new_empty((0, total_out))
        elif all((g is not None and g.dtype == x_2d.dtype) for g in grad_outs):
            dy_2d = torch.cat([g.reshape(N, w) for g, w in zip(grad_outs, split_sizes)], dim=-1)
        else:
            dy_2d = torch.empty((N, total_out), dtype=x_2d.dtype, device=x_2d.device)
            off = 0
            for gi, w_sz in zip(grad_outs, split_sizes):
                if gi is None:
                    dy_2d[:, off:off + w_sz].zero_()
                else:
                    dy_2d[:, off:off + w_sz].copy_(gi.reshape(N, w_sz))
                off += w_sz

        dx = (dy_2d @ w_cat_bf16).view(*ctx.orig_shape) if ctx.needs_input_grad[0] else None

        w_needs = ctx.needs_input_grad[6:6 + k]
        b_needs = ctx.needs_input_grad[6 + k:6 + 2 * k]
        need_any_w = any(w_needs)
        need_all_w = all(w_needs)
        need_any_b = any(has_bias[i] and b_needs[i] for i in range(k))

        use_accum = (dw_accum is not None and need_all_w)
        if use_accum:
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            is_first = dw_accum.get("dw") is None
            dw_bf = dy_2d.t() @ x_2d
            if is_first:
                dw_f32 = dw_bf.float()
            else:
                dw_f32 = dw_accum["dw"]
                dw_f32.add_(dw_bf)
            dbs = dw_accum.get("dbs")
            if need_any_b:
                if dbs is None:
                    dbs = [None] * k
                off = 0
                for i in range(k):
                    w_sz = widths[i]
                    if has_bias[i] and b_needs[i]:
                        bi = dy_2d[:, off:off + w_sz].float().sum(dim=0)
                        if dbs[i] is None:
                            dbs[i] = bi
                        else:
                            dbs[i].add_(bi)
                    off += w_sz
            if rem > 0:
                dw_accum["dw"] = dw_f32
                dw_accum["dbs"] = dbs
                return (dx, None, None, None, None, None, *([None] * (2 * k)))
            dw_accum["dw"] = None
            dw_accum["dbs"] = None
            dw_list: list[torch.Tensor | None] = []
            db_list: list[torch.Tensor | None] = []
            off = 0
            for i in range(k):
                w_sz = widths[i]
                sl = dw_f32[off:off + w_sz]
                w_dt = ctx.w_dtypes[i]
                dw_list.append(sl if sl.dtype == w_dt else sl.to(dtype=w_dt))
                if has_bias[i] and b_needs[i] and dbs is not None and dbs[i] is not None:
                    b_dt = ctx.b_dtypes[i]
                    db_list.append(dbs[i] if dbs[i].dtype == b_dt else dbs[i].to(dtype=b_dt))
                else:
                    db_list.append(None)
                off += w_sz
            return (dx, None, None, None, None, None, *dw_list, *db_list)

        dw_list = [None] * k
        db_list = [None] * k
        if need_any_w:
            dw_cat = dy_2d.t() @ x_2d
            if all(dt == torch.float32 for dt in ctx.w_dtypes) and dw_cat.dtype != torch.float32:
                dw_cat = dw_cat.float()
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if w_needs[i]:
                    sl = dw_cat[off:off + w_sz]
                    w_dt = ctx.w_dtypes[i]
                    dw_list[i] = sl if sl.dtype == w_dt else sl.to(dtype=w_dt)
                off += w_sz
        if need_any_b:
            off = 0
            for i in range(k):
                w_sz = widths[i]
                if has_bias[i] and b_needs[i]:
                    bi = dy_2d[:, off:off + w_sz].float().sum(dim=0)
                    b_dt = ctx.b_dtypes[i]
                    db_list[i] = bi if bi.dtype == b_dt else bi.to(dtype=b_dt)
                off += w_sz
        return (dx, None, None, None, None, None, *dw_list, *db_list)


class _FusedKDAInProjFn(torch.autograd.Function):
    """KDA+ 零拷贝输入投影：qkv (3d 连续，免 qkv_proj.contiguous() + 1536 列 CatArray) + gate (272 split)。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv_bf16: torch.Tensor,
        w_gate_bf16: torch.Tensor,
        b_be_bf16: torch.Tensor | None,
        b_bw_bf16: torch.Tensor | None,
        r_g: int,
        H: int,
        d: int,
        dw_accum: dict[str, Any] | None,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        w_a1: torch.Tensor,
        w_be: torch.Tensor,
        w_bw: torch.Tensor,
        wg1: torch.Tensor,
        b_be: torch.Tensor | None,
        b_bw: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        qkv_2d = F.linear(x_2d, w_qkv_bf16)
        g_2d = F.linear(x_2d, w_gate_bf16)
        if b_be_bf16 is not None:
            g_2d[:, r_g:r_g + H].add_(b_be_bf16)
        if b_bw_bf16 is not None:
            g_2d[:, r_g + H:r_g + 2 * H].add_(b_bw_bf16)
        ctx.save_for_backward(x_2d, w_qkv_bf16, w_gate_bf16)
        ctx.meta = (
            orig_shape, int(r_g), int(H), int(d),
            tuple(t.dtype for t in (wq, wk, wv, w_a1, w_be, w_bw, wg1)),
            (None if b_be is None else b_be.dtype),
            (None if b_bw is None else b_bw.dtype),
        )
        ctx.dw_accum = dw_accum
        qkv = qkv_2d.view(*orig_shape[:-1], 3 * d)
        a1, be, bw, g1 = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split((r_g, H, H, r_g), dim=-1)
        return qkv, a1, be, bw, g1

    @staticmethod
    def backward(ctx, dqkv, da1, dbe, dbw, dg1):
        x_2d, w_qkv_bf16, w_gate_bf16 = ctx.saved_tensors
        orig_shape, r_g, H, d, w_dtypes, b_be_dt, b_bw_dt = ctx.meta
        dw_accum = ctx.dw_accum
        N = x_2d.size(0)
        g_out = 2 * r_g + 2 * H
        g_splits = (r_g, H, H, r_g)
        g_grads = (da1, dbe, dbw, dg1)

        if dqkv is None and all(g is None for g in g_grads):
            return (None,) * 18

        dqkv_2d = None if dqkv is None else dqkv.reshape(N, 3 * d)
        has_g = any(g is not None for g in g_grads)
        if not has_g:
            dg_2d = None
        elif N == 0:
            dg_2d = x_2d.new_empty((0, g_out))
        elif all((g is not None and g.dtype == x_2d.dtype) for g in g_grads):
            dg_2d = torch.cat([g.reshape(N, w) for g, w in zip(g_grads, g_splits)], dim=-1)
        else:
            dg_2d = torch.empty((N, g_out), dtype=x_2d.dtype, device=x_2d.device)
            off = 0
            for gi, w_sz in zip(g_grads, g_splits):
                if gi is None:
                    dg_2d[:, off:off + w_sz].zero_()
                else:
                    dg_2d[:, off:off + w_sz].copy_(gi.reshape(N, w_sz))
                off += w_sz

        dx = None
        if ctx.needs_input_grad[0]:
            if dqkv_2d is not None and dg_2d is not None:
                if N == 0:
                    dx = x_2d.new_empty(orig_shape)
                else:
                    dx_2d = dqkv_2d @ w_qkv_bf16
                    dx_2d.addmm_(dg_2d, w_gate_bf16)
                    dx = dx_2d.view(*orig_shape)
            elif dqkv_2d is not None:
                dx = (dqkv_2d @ w_qkv_bf16).view(*orig_shape)
            elif dg_2d is not None:
                dx = (dg_2d @ w_gate_bf16).view(*orig_shape)

        w_needs = ctx.needs_input_grad[9:16]
        need_any_qkv = any(w_needs[:3]) and dqkv_2d is not None
        need_any_gate = any(w_needs[3:]) and dg_2d is not None
        need_all_w = all(w_needs)
        need_bbe = (b_be_dt is not None and ctx.needs_input_grad[16] and dg_2d is not None)
        need_bbw = (b_bw_dt is not None and ctx.needs_input_grad[17] and dg_2d is not None)

        use_accum = (dw_accum is not None and need_all_w and dqkv_2d is not None and dg_2d is not None)
        if use_accum:
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            dw_q_bf = dqkv_2d.t() @ x_2d
            dw_g_bf = dg_2d.t() @ x_2d
            if dw_accum.get("dw_qkv") is None:
                dw_q_f32 = dw_q_bf.float()
                dw_g_f32 = dw_g_bf.float()
            else:
                dw_q_f32 = dw_accum["dw_qkv"]
                dw_g_f32 = dw_accum["dw_gate"]
                dw_q_f32.add_(dw_q_bf)
                dw_g_f32.add_(dw_g_bf)
            db_ew = dw_accum.get("db_ew")
            if need_bbe or need_bbw:
                bi = dg_2d[:, r_g:r_g + 2 * H].float().sum(dim=0)
                if db_ew is None:
                    db_ew = bi
                else:
                    db_ew.add_(bi)
            if rem > 0:
                dw_accum["dw_qkv"] = dw_q_f32
                dw_accum["dw_gate"] = dw_g_f32
                dw_accum["db_ew"] = db_ew
                return (dx, *([None] * 17))
            dw_accum["dw_qkv"] = None
            dw_accum["dw_gate"] = None
            dw_accum["db_ew"] = None
            dw_accum["dw"] = None
            g_q = [dw_q_f32[i * d:(i + 1) * d] for i in range(3)]
            g_g = [dw_g_f32[:r_g], dw_g_f32[r_g:r_g + H], dw_g_f32[r_g + H:r_g + 2 * H], dw_g_f32[r_g + 2 * H:]]
            dw_out = [t if t.dtype == dt else t.to(dtype=dt) for t, dt in zip(g_q + g_g, w_dtypes)]
            g_bbe = (db_ew[:H] if db_ew[:H].dtype == b_be_dt else db_ew[:H].to(dtype=b_be_dt)) if (need_bbe and db_ew is not None) else None
            g_bbw = (db_ew[H:] if db_ew[H:].dtype == b_bw_dt else db_ew[H:].to(dtype=b_bw_dt)) if (need_bbw and db_ew is not None) else None
            return (dx, None, None, None, None, None, None, None, None, *dw_out, g_bbe, g_bbw)

        dw_out = [None] * 7
        if need_any_qkv:
            dw_q = dqkv_2d.t() @ x_2d
            if all(dt == torch.float32 for dt in w_dtypes[:3]) and dw_q.dtype != torch.float32:
                dw_q = dw_q.float()
            for i in range(3):
                if w_needs[i]:
                    sl = dw_q[i * d:(i + 1) * d]
                    dw_out[i] = sl if sl.dtype == w_dtypes[i] else sl.to(dtype=w_dtypes[i])
        if need_any_gate:
            dw_g = dg_2d.t() @ x_2d
            if all(dt == torch.float32 for dt in w_dtypes[3:]) and dw_g.dtype != torch.float32:
                dw_g = dw_g.float()
            g_offs = ((0, r_g), (r_g, r_g + H), (r_g + H, r_g + 2 * H), (r_g + 2 * H, g_out))
            for j, (s0, s1) in enumerate(g_offs):
                if w_needs[3 + j]:
                    sl = dw_g[s0:s1]
                    dw_out[3 + j] = sl if sl.dtype == w_dtypes[3 + j] else sl.to(dtype=w_dtypes[3 + j])
        g_bbe = None
        g_bbw = None
        if need_bbe and need_bbw:
            db_ew = dg_2d[:, r_g:r_g + 2 * H].float().sum(dim=0)
            g_bbe = db_ew[:H] if db_ew[:H].dtype == b_be_dt else db_ew[:H].to(dtype=b_be_dt)
            g_bbw = db_ew[H:] if db_ew[H:].dtype == b_bw_dt else db_ew[H:].to(dtype=b_bw_dt)
        elif need_bbe:
            bi = dg_2d[:, r_g:r_g + H].float().sum(dim=0)
            g_bbe = bi if bi.dtype == b_be_dt else bi.to(dtype=b_be_dt)
        elif need_bbw:
            bi = dg_2d[:, r_g + H:r_g + 2 * H].float().sum(dim=0)
            g_bbw = bi if bi.dtype == b_bw_dt else bi.to(dtype=b_bw_dt)
        return (dx, None, None, None, None, None, None, None, None, *dw_out, g_bbe, g_bbw)


def _run_stacked_linear_split(
    owner: nn.Module,
    buf_name: str,
    linears: tuple["BF16Linear", ...],
    x: torch.Tensor,
    split_sizes: tuple[int, ...],
    *,
    dw_accum: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, ...]:
    widths = tuple(int(m.weight.size(0)) for m in linears)
    if sum(split_sizes) != sum(widths):
        raise ValueError(f"split_sizes sum {sum(split_sizes)} != widths sum {sum(widths)}")
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        w_cat = _sync_stacked_bf16_shadow(owner, buf_name, linears, x.dtype, only_if_stale=True)
        if w_cat is not None:
            if not torch.is_grad_enabled():
                orig_shape = x.shape
                y_cat = F.linear(x.reshape(-1, orig_shape[-1]), w_cat)
                off = 0
                for m in linears:
                    w_sz = int(m.weight.size(0))
                    if m.bias is not None:
                        y_cat[:, off:off + w_sz].add_(m.bias if m.bias.dtype == x.dtype else m.bias.to(dtype=x.dtype))
                    off += w_sz
                return y_cat.view(*orig_shape[:-1], w_cat.size(0)).split(split_sizes, dim=-1)
            has_bias = tuple(m.bias is not None for m in linears)
            wb_args = [m.weight for m in linears] + [m.bias for m in linears]
            return _FusedStackedLinearSplitFn.apply(x, w_cat, widths, split_sizes, has_bias, dw_accum, *wb_args)
    return torch.cat([m(x) for m in linears], dim=-1).split(split_sizes, dim=-1)


_V3_PKM_SHADOW_SPECS = (
    ("q_proj", "_q_proj_w_bf16", "_q_proj_w_bf16_ver"),
    ("v_gate", "_v_gate_w_bf16", "_v_gate_w_bf16_ver"),
    ("v_out", "_v_out_w_bf16", "_v_out_w_bf16_ver"),
)


def refresh_all_bf16_shadows(module: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    """步末/恢复检查点后原地刷新全部 persistent=False BF16 权重影子（MoE / BF16Linear / Stacked / Slot q_raw / V3DynPKM / wte）。"""
    refresh_moe_bf16_shadows(module)
    for m in module.modules():
        if isinstance(m, BF16Linear) and m.weight.is_cuda and m.weight.dtype != dtype:
            _sync_bf16_tensor_shadow(m, "_w_bf16_shadow", "_w_bf16_ver", m.weight, dtype, only_if_stale=False)
            if m.bias is not None and m.bias.dtype != dtype:
                _sync_bf16_tensor_shadow(m, "_b_bf16_shadow", "_b_bf16_ver", m.bias, dtype, only_if_stale=False)
        if isinstance(m, SlotElasticAttention) and m.q_raw_proj.is_cuda and m.q_raw_proj.dtype != dtype:
            _sync_bf16_tensor_shadow(m, "_q_raw_proj_bf16", "_q_raw_proj_bf16_ver", m.q_raw_proj, dtype, only_if_stale=False)
        if isinstance(m, V3DynPKM):
            for lin_name, buf_name, ver_attr in _V3_PKM_SHADOW_SPECS:
                lin = getattr(m, lin_name)
                if lin.weight.is_cuda and lin.weight.dtype != dtype:
                    _sync_bf16_tensor_shadow(m, buf_name, ver_attr, lin.weight, dtype, only_if_stale=False)
        specs = getattr(m, "_stacked_linear_specs", None)
        if specs:
            for buf_name, linears in specs:
                _sync_stacked_bf16_shadow(m, buf_name, linears, dtype, only_if_stale=False)
        if hasattr(m, "wte") and isinstance(m.wte, nn.Embedding) and m.wte.weight.is_cuda and m.wte.weight.dtype != dtype:
            _sync_bf16_tensor_shadow(m, "_wte_bf16_shadow", "_wte_bf16_ver", m.wte.weight, dtype, only_if_stale=False)


class BF16Linear(nn.Linear):
    """非 FP8 路径线性层：权重保持 FP32 供优化器，前/反向优先使用 persistent=False BF16 影子。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = getattr(self, "_eval_w_cache", None)
        if w is not None and w.dtype == x.dtype:
            b = getattr(self, "_eval_b_cache", None)
            return F.linear(x, w, b)
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and self.weight.dtype != x.dtype:
            ws = _sync_bf16_tensor_shadow(self, "_w_bf16_shadow", "_w_bf16_ver", self.weight, x.dtype, only_if_stale=True)
            if ws is not None:
                bs = None
                if self.bias is not None:
                    bs = (
                        self.bias
                        if self.bias.dtype == x.dtype
                        else _sync_bf16_tensor_shadow(self, "_b_bf16_shadow", "_b_bf16_ver", self.bias, x.dtype, only_if_stale=True)
                    )
                if not torch.is_grad_enabled():
                    return F.linear(x, ws, bs)
                return _BF16ShadowLinearFn.apply(x, self.weight, self.bias, ws, bs)
        return F.linear(x, self.weight.to(dtype=x.dtype),
                        None if self.bias is None else self.bias.to(dtype=x.dtype))


class ChannelAnchorRMSNorm(nn.Module):
    """用于 ConvStem (NCHW / NCL) 的通道维 AnchorRMSNorm。"""

    def __init__(self, dim: int, init_scale: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.init_scale = float(init_scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            # [N, C, H, W] -> channel-last
            xl = x.permute(0, 2, 3, 1)
            yl = fused_anchor_rmsnorm(xl, self.weight, eps=self.eps, init_scale=self.init_scale)
            return yl.permute(0, 3, 1, 2)
        if x.ndim == 3 and x.shape[1] == self.dim and x.shape[2] != self.dim:
            xl = x.transpose(1, 2)
            yl = fused_anchor_rmsnorm(xl, self.weight, eps=self.eps, init_scale=self.init_scale)
            return yl.transpose(1, 2)
        return fused_anchor_rmsnorm(x, self.weight, eps=self.eps, init_scale=self.init_scale)


class HeadAnchorRMSNorm(nn.Module):
    """每头独立沿 head_dim 归一化的 AnchorRMSNorm（参数量 = H * dh = d）。"""

    def __init__(self, n_head: int, head_dim: int, init_scale: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.init_scale = float(init_scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.n_head * self.head_dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., n_head, head_dim]
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and self.head_dim <= 128:
            return fused_head_anchor_rmsnorm(x, self.weight, eps=self.eps, init_scale=self.init_scale)
        if x.dtype in (torch.bfloat16, torch.float16) and hasattr(F, "rms_norm"):
            scale = (self.init_scale + self.weight).to(dtype=x.dtype).view(
                *([1] * (x.ndim - 2)), self.n_head, self.head_dim
            )
            return F.rms_norm(x, (self.head_dim,), eps=self.eps) * scale
        xf = x.float()
        rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (self.init_scale + self.weight).view(
            *([1] * (x.ndim - 2)), self.n_head, self.head_dim
        )
        return (xf * rms_inv * scale).to(dtype=x.dtype)


class _ScaleGradFn(torch.autograd.Function):
    """前向恒等、反向将梯度乘以固定或延迟填入的标量 scale（用于 L5 锚定 KV 动态缩放）。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float | list[float]) -> torch.Tensor:
        if isinstance(scale, list):
            if len(scale) != 1:
                raise ValueError("_ScaleGradFn: list 形式 scale 必须恰好包含 1 个标量元素")
            ctx.scale_ref = scale
        else:
            ctx.scale_ref = None
            ctx.scale = float(scale)
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s = float(ctx.scale_ref[0]) if ctx.scale_ref is not None else ctx.scale
        return grad_out * s, None


def _scale_grad(x: torch.Tensor, scale: float | list[float]) -> torch.Tensor:
    if not x.requires_grad:
        return x
    if not isinstance(scale, list) and scale == 1.0:
        return x
    return _ScaleGradFn.apply(x, scale if isinstance(scale, list) else float(scale))


def _fp8_linear_padded(x_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """将输入行数按 16 向上补齐后调用 torch._scaled_mm FP8 线性层，杜绝 M%16!=0 或非 16 倍数维度报错。"""
    m = int(x_2d.size(0))
    if m == 0:
        return x_2d.new_empty((0, int(weight.size(0))))
    if (
        (not x_2d.is_cuda)
        or (x_2d.dtype not in (torch.bfloat16, torch.float16))
        or (int(weight.size(0)) & 15) != 0
        or (int(weight.size(1)) & 15) != 0
    ):
        return F.linear(x_2d, weight.to(dtype=x_2d.dtype))
    rem = m & 15
    if rem == 0:
        return fp8_linear(x_2d, weight)
    pad = 16 - rem
    xp = F.pad(x_2d, (0, 0, 0, pad))
    return fp8_linear(xp, weight)[:m]


class _ChunkedFP8CrossEntropy(torch.autograd.Function):
    """支持 ignore_index=-100 与非 16 倍数行数的分块 FP8 线性交叉熵。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                chunk_size: int, grad_scale: float | None):
        N, D = x.shape
        t_flat = targets.reshape(-1)
        valid_mask = (t_flat != -100)
        valid_count = valid_mask.sum().float().clamp_min(1.0)
        has_valid = valid_mask.sum() > 0

        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for s in range(0, N, chunk_size):
            xc = x[s:s + chunk_size]
            tc = t_flat[s:s + chunk_size]
            logits_c = _fp8_linear_padded(xc, weight)
            total = total + F.cross_entropy(logits_c.float(), tc, ignore_index=-100, reduction="sum")

        loss = torch.where(has_valid, total / valid_count, torch.zeros_like(total))
        ctx.save_for_backward(x, weight, t_flat, valid_mask, valid_count)
        ctx.chunk_size = int(chunk_size)
        ctx.grad_scale = 1.0 if grad_scale is None else float(grad_scale)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, t_flat, valid_mask, valid_count = ctx.saved_tensors
        N, D = x.shape
        w16 = weight.to(dtype=x.dtype)
        grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight)
        inv_valid = (grad_out.float() * ctx.grad_scale) / valid_count

        for s in range(0, N, ctx.chunk_size):
            xc = x[s:s + ctx.chunk_size]
            tc = t_flat[s:s + ctx.chunk_size]
            vm = valid_mask[s:s + ctx.chunk_size]
            logits_c = _fp8_linear_padded(xc, weight).float()
            probs = torch.softmax(logits_c, dim=-1)
            safe_tc = tc.clamp_min(0)
            row_idx = torch.arange(tc.size(0), device=x.device)
            probs[row_idx, safe_tc] -= vm.float()
            probs = probs * (vm.float().unsqueeze(-1) * inv_valid)
            dlogits = probs.to(dtype=w16.dtype)
            grad_x[s:s + ctx.chunk_size] = dlogits @ w16
            grad_weight += (dlogits.t() @ xc).float()

        return grad_x, grad_weight, None, None, None


_KDA_WY_SUPPORTS_DETACH: dict[Any, bool] = {}


def _run_kda_plus_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    return_final_state: bool = False,
    detach_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """调用契约 A (`src.kda_plus_nvrtc`): CUDA NVRTC 可用则走 NVRTC，否则走 eager 参考核。"""
    from . import kda_plus_nvrtc as kda_mod

    if q.is_cuda and kda_mod.kda_plus_available():
        fn = kda_mod.kda_plus_chunk_wy_nvrtc
    else:
        fn = kda_mod.kda_plus_chunk_wy_eager
    kwargs: dict[str, Any] = {
        "initial_state": initial_state,
        "chunk_size": chunk_size,
        "return_final_state": return_final_state,
    }
    if detach_final_state:
        supports = _KDA_WY_SUPPORTS_DETACH.get(fn)
        if supports is None:
            try:
                supports = "detach_final_state" in inspect.signature(fn).parameters
            except (TypeError, ValueError):
                supports = False
            _KDA_WY_SUPPORTS_DETACH[fn] = supports
        if supports:
            kwargs["detach_final_state"] = True
    return fn(q, k, v, log_alpha, beta_e, beta_w, reset_mask, **kwargs)


def _run_slot_compress_and_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    m_max: int = 64,
    s_cap_ratio: float = 1.25,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """调用契约 B (`src.slot_mha_nvrtc`) 弹性压槽与读写核。"""
    from . import slot_mha_nvrtc as slot_mod

    if q.is_cuda and slot_mod.slot_mha_available():
        fn = slot_mod.slot_compress_and_attn
    else:
        fn = slot_mod.slot_compress_and_attn_eager

    kwargs: dict[str, Any] = {
        "query_indices": query_indices,
        "m_max": m_max,
        "s_cap_ratio": s_cap_ratio,
    }
    try:
        sig_params = inspect.signature(fn).parameters
        if "expand_beta0" in sig_params and expand_beta0 is not None:
            kwargs["expand_beta0"] = expand_beta0
        if "expand_beta1" in sig_params and expand_beta1 is not None:
            kwargs["expand_beta1"] = expand_beta1
    except (TypeError, ValueError):
        pass

    return fn(
        q, k, v, u_b, w_raw, forced_open, rand_open,
        doc_id, frame_id, sink_sigma, ssmax_gamma,
        **kwargs,
    )


def _run_raw_mqa_micro_attn(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    theta_raw: torch.Tensor,
    *,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 64,
    group_size: int = 16,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """调用契约 B (`src.slot_mha_nvrtc`) 每查询因果原文微注意核。"""
    from . import slot_mha_nvrtc as slot_mod

    if q_raw.is_cuda and slot_mod.slot_mha_available():
        fn = slot_mod.raw_mqa_micro_attn
    else:
        fn = slot_mod.raw_mqa_micro_attn_eager
    return fn(
        q_raw, k_raw, v_raw,
        top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, frame_id, theta_raw,
        lambda_route=lambda_route,
        max_raw_tokens=max_raw_tokens,
        group_size=group_size,
    )


# ---------------------------------------------------------------------------
# 原生视听前端（1,070,048 + 980,224 = 2,050,272 参数）
# ---------------------------------------------------------------------------

class VisionConvStem(nn.Module):
    """4 层 3×3/s2 Conv2d (3→48→96→192→384) + 1×1 Conv2d (384→512) 原生 16×16 视觉前端。"""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.d_model = int(d_model)
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = ChannelAnchorRMSNorm(48, init_scale=1.0)
        self.conv2 = nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm2 = ChannelAnchorRMSNorm(96, init_scale=1.0)
        self.conv3 = nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm3 = ChannelAnchorRMSNorm(192, init_scale=1.0)
        self.conv4 = nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm4 = ChannelAnchorRMSNorm(384, init_scale=1.0)
        self.proj = nn.Conv2d(384, self.d_model, kernel_size=1, stride=1, padding=0, bias=False)
        self.norm5 = ChannelAnchorRMSNorm(self.d_model, init_scale=1.0)

    def _conv2d(self, conv: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, conv.weight.to(dtype=x.dtype), None, conv.stride, conv.padding, conv.dilation, conv.groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """支持 [N_vis, 3, 16, 16] patch 张量（返回 [N_vis, d_model]）或任意 [B, 3, H, W]（返回 [B, d_model, H/16, W/16]）。"""
        compute_dtype = self.conv1.weight.dtype if x.dtype == torch.uint8 else x.dtype
        if x.dtype == torch.uint8:
            h = x.to(dtype=compute_dtype) * (1.0 / 127.5) - 1.0
        else:
            h = x
        is_patch_16 = (h.ndim == 4 and h.shape[-2] == 16 and h.shape[-1] == 16)
        h = F.silu(self.norm1(self._conv2d(self.conv1, h)))
        h = F.silu(self.norm2(self._conv2d(self.conv2, h)))
        h = F.silu(self.norm3(self._conv2d(self.conv3, h)))
        h = F.silu(self.norm4(self._conv2d(self.conv4, h)))
        h = self.norm5(self._conv2d(self.proj, h))
        if is_patch_16:
            return h.flatten(1)
        return h


class AudioConvStem(nn.Module):
    """10ms 80-bin Log-Mel → 12.5 Hz (80ms) 原生 1D 卷积音频前端（980,224 参）。"""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.d_model = int(d_model)
        self.conv1 = nn.Conv1d(80, 256, kernel_size=3, stride=2, padding=1, bias=False)
        self.norm1 = ChannelAnchorRMSNorm(256, init_scale=1.0)
        self.conv2 = nn.Conv1d(256, 512, kernel_size=5, stride=4, padding=2, bias=False)
        self.norm2 = ChannelAnchorRMSNorm(512, init_scale=1.0)
        self.proj = BF16Linear(512, self.d_model, bias=False)
        self.norm3 = AnchorRMSNorm(self.d_model, init_scale=1.0)

    def _conv1d(self, conv: nn.Conv1d, x: torch.Tensor, *, padding: int | None = None) -> torch.Tensor:
        pad = conv.padding if padding is None else (padding,)
        return F.conv1d(x, conv.weight.to(dtype=x.dtype), None, conv.stride, pad, conv.dilation, conv.groups)

    def forward(
        self,
        mels: torch.Tensor,
        audio_seg_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """支持 [N_aud, 80, 8] 80ms 片段（返回 [N_aud, d_model]）或 [B, 80, 8*K]（返回 [B, K, d_model]）。"""
        if mels.shape[-1] == 8 and mels.ndim == 3:
            # 对 [N_aud, 80, 8] 构造因果跨段/段内邻接缓冲，确保 conv1(k=3,s=2) 与 conv2(k=5,s=4) 覆盖全部 8 帧
            n_aud = mels.size(0)
            if audio_seg_id is not None and n_aud > 1:
                same_prev = (audio_seg_id[1:] == audio_seg_id[:-1]).to(dtype=mels.dtype).view(-1, 1, 1)
                prev_tail = torch.cat([mels.new_zeros((1, 80, 1)), mels[:-1, :, -1:] * same_prev], dim=0)
            else:
                prev_tail = mels.new_zeros((n_aud, 80, 1))
            x1_in = torch.cat([prev_tail, mels], dim=-1)  # [N_aud, 80, 9]
            h1 = F.silu(self.norm1(self._conv1d(self.conv1, x1_in, padding=0)))  # [N_aud, 256, 4]
            if audio_seg_id is not None and n_aud > 1:
                same_prev2 = (audio_seg_id[1:] == audio_seg_id[:-1]).to(dtype=h1.dtype).view(-1, 1, 1)
                prev_h1 = torch.cat([h1.new_zeros((1, 256, 1)), h1[:-1, :, -1:] * same_prev2], dim=0)
            else:
                prev_h1 = h1.new_zeros((n_aud, 256, 1))
            x2_in = torch.cat([prev_h1, h1], dim=-1)  # [N_aud, 256, 5]
            h2 = F.silu(self.norm2(self._conv1d(self.conv2, x2_in, padding=0)))  # [N_aud, 512, 1]
            h2 = h2.squeeze(-1)  # [N_aud, 512]
            return self.norm3(self.proj(h2))

        h = F.silu(self.norm1(self._conv1d(self.conv1, mels)))
        h = F.silu(self.norm2(self._conv1d(self.conv2, h)))  # [B, 512, K]
        return self.norm3(self.proj(h.transpose(1, 2)))


# ---------------------------------------------------------------------------
# 序列混合器 1：KDA+ (1,327,144 参/层含 pre/post_attn_norm)
# ---------------------------------------------------------------------------

class KDAPlusAttention(nn.Module):
    """KDA+：L2-norm Q/K + 双标量擦写 β_e∈(0,2), β_w∈(0,1) + 双时间半群衰减 + 有界 η̃。"""

    def __init__(self, cfg: LoopOmniV3Config):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        r_g = cfg.kda_rank

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.kda_rank = r_g

        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)

        self.w_a1 = BF16Linear(d, r_g, bias=False)
        self.w_a2 = BF16Linear(r_g, d, bias=False)
        self.a_bias = nn.Parameter(torch.linspace(1.0, 5.0, dh, dtype=torch.float32).repeat(H))

        self.wg1 = BF16Linear(d, r_g, bias=False)
        self.wg2 = BF16Linear(r_g, d, bias=False)

        self.w_beta_e = BF16Linear(d, H, bias=True)
        self.w_beta_w = BF16Linear(d, H, bias=True)

        self.q_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.k_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.v_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_conv[:, 0, -1] = 1.0
            self.k_conv[:, 0, -1] = 1.0
            self.v_conv[:, 0, -1] = 1.0

        self.head_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.w_dt = nn.Parameter(torch.full((H,), -3.0, dtype=torch.float32))
        self.w_n = nn.Parameter(torch.full((H,), -3.0, dtype=torch.float32))
        self.dt_scale = nn.Parameter(torch.zeros(H, dtype=torch.float32))

        self.register_buffer("_last_beta_e_max", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_beta_e_gt1_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_state_norm_max", torch.zeros((), dtype=torch.float32), persistent=False)

        self._stk_qkv_linears = (self.wq, self.wk, self.wv)
        self._stk_gate_linears = (self.w_a1, self.w_beta_e, self.w_beta_w, self.wg1)
        self._stk_in_linears = (self.wq, self.wk, self.wv, self.w_a1, self.w_beta_e, self.w_beta_w, self.wg1)
        self._stacked_linear_specs = (
            ("_stk_in_bf16", self._stk_qkv_linears),
            ("_stk_gate_bf16", self._stk_gate_linears),
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_phys: torch.Tensor | None = None,
        dn_skip: torch.Tensor | None = None,
        c_t: torch.Tensor | None = None,
        q_zero_mask: torch.Tensor | None = None,
        return_final_state: bool = False,
        detach_final_state: bool = False,
        record_stats: bool = True,
        stk_dw_accum: dict[str, Any] | None = None,
        lin_dw_accums: dict[str, dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """x: [B, T, d], c_t: [B, T] (缺省全 1), dt_phys: [B, T], dn_skip: [B, T]."""
        B, T, _ = x.shape
        d, H, dh, r_g = self.d_model, self.n_head, self.head_dim, self.kda_rank

        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            w_qkv = _sync_stacked_bf16_shadow(self, "_stk_in_bf16", self._stk_qkv_linears, x.dtype, only_if_stale=True)
            w_gate = _sync_stacked_bf16_shadow(self, "_stk_gate_bf16", self._stk_gate_linears, x.dtype, only_if_stale=True)
            if w_qkv is not None and w_gate is not None:
                b_be = (
                    self.w_beta_e.bias
                    if (self.w_beta_e.bias is None or self.w_beta_e.bias.dtype == x.dtype)
                    else _sync_bf16_tensor_shadow(self.w_beta_e, "_b_bf16_shadow", "_b_bf16_ver", self.w_beta_e.bias, x.dtype, only_if_stale=True)
                )
                b_bw = (
                    self.w_beta_w.bias
                    if (self.w_beta_w.bias is None or self.w_beta_w.bias.dtype == x.dtype)
                    else _sync_bf16_tensor_shadow(self.w_beta_w, "_b_bf16_shadow", "_b_bf16_ver", self.w_beta_w.bias, x.dtype, only_if_stale=True)
                )
                if not torch.is_grad_enabled():
                    orig_shape = x.shape
                    x_2d = x.reshape(-1, orig_shape[-1])
                    qkv_proj = F.linear(x_2d, w_qkv).view(*orig_shape[:-1], 3 * d)
                    g_2d = F.linear(x_2d, w_gate)
                    if b_be is not None:
                        g_2d[:, r_g:r_g + H].add_(b_be)
                    if b_bw is not None:
                        g_2d[:, r_g + H:r_g + 2 * H].add_(b_bw)
                    a1_out, be_logits, bw_logits, g1_out = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split((r_g, H, H, r_g), dim=-1)
                else:
                    qkv_proj, a1_out, be_logits, bw_logits, g1_out = _FusedKDAInProjFn.apply(
                        x, w_qkv, w_gate, b_be, b_bw, r_g, H, d, stk_dw_accum,
                        self.wq.weight, self.wk.weight, self.wv.weight,
                        self.w_a1.weight, self.w_beta_e.weight, self.w_beta_w.weight, self.wg1.weight,
                        self.w_beta_e.bias, self.w_beta_w.bias,
                    )
            else:
                qkv_proj, a1_out, be_logits, bw_logits, g1_out = _run_stacked_linear_split(
                    self, "_stk_in_bf16_fb", self._stk_in_linears, x, (3 * d, r_g, H, H, r_g), dw_accum=stk_dw_accum
                )
        else:
            qkv_proj, a1_out, be_logits, bw_logits, g1_out = _run_stacked_linear_split(
                self, "_stk_in_bf16", self._stk_in_linears, x, (3 * d, r_g, H, H, r_g), dw_accum=stk_dw_accum
            )

        q_normed, k_normed, v_4d = fused_kda_qkv_dwconv_l2norm(
            qkv_proj, self.q_conv, self.k_conv, self.v_conv, reset_mask, q_zero_mask, H, dh
        )

        a_logits = _run_bf16_linear(
            self.w_a2, F.silu(a1_out),
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("w_a2")),
        )
        log_alpha, beta_e, beta_w = fused_kda_gate_prep(
            a_logits, be_logits, bw_logits,
            self.a_bias, self.w_dt, self.dt_scale, self.w_n,
            dt_phys, dn_skip, c_t, H, dh,
        )

        rec_out, eta_tilde, final_state = _run_kda_plus_wy(
            q_normed, k_normed, v_4d,
            log_alpha, beta_e, beta_w,
            reset_mask,
            return_final_state=return_final_state,
            detach_final_state=detach_final_state,
        )

        if record_stats:
            with torch.no_grad():
                self._last_beta_e_max.copy_(beta_e.detach().amax() if beta_e.numel() > 0 else self._last_beta_e_max.new_zeros(()))
                self._last_beta_e_gt1_frac.copy_((beta_e.detach() > 1.0).float().mean() if beta_e.numel() > 0 else self._last_beta_e_gt1_frac.new_zeros(()))
                if final_state is not None and final_state.numel() > 0:
                    s_norms = final_state.detach().float().norm(dim=(-2, -1))
                    self._last_state_norm_max.copy_(s_norms.amax())

        g_logits = _run_bf16_linear(
            self.wg2, F.silu(g1_out),
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("wg2")),
        ).view(B, T, H, dh)
        y_head = fused_head_anchor_rmsnorm(
            rec_out,
            self.head_norm.weight,
            eps=self.head_norm.eps,
            init_scale=self.head_norm.init_scale,
            gate_logits=g_logits,
        )
        out = _run_bf16_linear(
            self.wo, y_head.reshape(B, T, self.d_model),
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("wo")),
        )
        return out, eta_tilde, final_state


# ---------------------------------------------------------------------------
# 序列混合器 2：L1 4096 滑窗 + 帧内全双向 + 3D 交错 MRoPE (1,312,776 参)
# ---------------------------------------------------------------------------

def _compute_3d_interleaved_mrope_coords(
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    t_phys: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """向量化构造 (t, h, w) 3D MRoPE 坐标（纯文本 h=w=t；同帧共享 t；80ms 物理步对齐）。"""
    B, T = doc_id.shape
    if T == 0:
        z = torch.zeros((B, 0), dtype=torch.int64, device=doc_id.device)
        return z, z, z
    if T == 1:
        t_c = torch.zeros((B, 1), dtype=torch.int64, device=doc_id.device)
        is_vis = (modality_id == 1)
        h_c = torch.where(is_vis, h_pos.to(torch.int64), t_c)
        w_c = torch.where(is_vis, w_pos.to(torch.int64), t_c)
        return t_c, h_c, w_c

    t_80 = torch.round(t_phys.float() / 0.08).to(torch.int64)
    same_doc = (doc_id[:, 1:] == doc_id[:, :-1])
    both_mm = (modality_id[:, 1:] != 0) & (modality_id[:, :-1] != 0)
    dt_80 = (t_80[:, 1:] - t_80[:, :-1]).clamp_min(0)
    step_delta = torch.where(same_doc, torch.where(both_mm, dt_80, torch.ones_like(dt_80)), torch.zeros_like(dt_80))

    raw_pos = torch.cat([torch.zeros((B, 1), dtype=torch.int64, device=doc_id.device), step_delta.cumsum(dim=1)], dim=1)
    is_doc_start = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=doc_id.device), ~same_doc], dim=1)
    doc_base, _ = torch.cummax(torch.where(is_doc_start, raw_pos, torch.zeros_like(raw_pos)), dim=1)
    t_coord = raw_pos - doc_base

    is_vis = (modality_id == 1)
    h_coord = torch.where(is_vis, t_coord + h_pos.to(torch.int64), t_coord)
    w_coord = torch.where(is_vis, t_coord + w_pos.to(torch.int64), t_coord)
    return t_coord, h_coord, w_coord


def _apply_interleaved_mrope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    t_coord: torch.Tensor,
    h_coord: torch.Tensor,
    w_coord: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axis: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 [B, H, T, dh] 应用 32 频段交错分配 (t, h, w) 的 3D MRoPE。"""
    n_pairs = inv_freq.numel()
    axis = mrope_axis if mrope_axis is not None else (torch.arange(n_pairs, device=inv_freq.device) % 3)

    coords = torch.where(
        axis.view(1, 1, n_pairs) == 0,
        t_coord.unsqueeze(-1),
        torch.where(axis.view(1, 1, n_pairs) == 1, h_coord.unsqueeze(-1), w_coord.unsqueeze(-1)),
    ).float()
    freqs = coords * inv_freq.view(1, 1, n_pairs)  # [B, T, n_pairs]
    cos = freqs.cos().unsqueeze(1).to(dtype=q.dtype)
    sin = freqs.sin().unsqueeze(1).to(dtype=q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xv = x.view(*x.shape[:-1], n_pairs, 2)
        x1, x2 = xv[..., 0], xv[..., 1]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return _rot(q), _rot(k)


_HAS_FLASH_SDPA: bool | None = None


def _flash_sdpa_available() -> bool:
    global _HAS_FLASH_SDPA
    if _HAS_FLASH_SDPA is not None:
        return _HAS_FLASH_SDPA
    if not torch.cuda.is_available() or not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
        _HAS_FLASH_SDPA = False
        return False
    try:
        q = torch.empty((1, 1, 8, 16), device="cuda", dtype=torch.bfloat16)
        torch.ops.aten._scaled_dot_product_flash_attention(q, q, q, 0.0, True, False, scale=0.25)
        _HAS_FLASH_SDPA = True
    except RuntimeError:
        _HAS_FLASH_SDPA = False
    return _HAS_FLASH_SDPA


class _SDPASinkFn(torch.autograd.Function):
    """Exact LSE-gated SDPA with learnable sink_sigma (zero k_sink/v_sink copies, zero [B,H,Q,K+1] bias)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_bias: torch.Tensor | None,
        sink_sigma: torch.Tensor,
        is_causal: bool,
        scale: float,
    ) -> torch.Tensor:
        use_flash = is_causal and (attn_bias is None) and _flash_sdpa_available()
        if use_flash:
            out, lse, *rest = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, 0.0, is_causal, False, scale=scale
            )
            # PyTorch flash returns (out, lse, cum_seq_q, cum_seq_k, max_q, max_k, philox_seed, philox_offset, debug_mask)
            philox_seed, philox_offset = rest[4], rest[5]
            extra_flash = rest[:4]
        else:
            out, lse, philox_seed, philox_offset = torch.ops.aten._scaled_dot_product_efficient_attention(
                q, k, v, attn_bias, True, 0.0, is_causal, scale=scale
            )
            extra_flash = None

        g = torch.sigmoid(lse.float() - sink_sigma.float().view(1, q.size(1), 1))
        y = (out.float() * g.unsqueeze(-1)).to(dtype=q.dtype)
        ctx.save_for_backward(q, k, v, attn_bias, y, lse, philox_seed, philox_offset)
        ctx.use_flash = use_flash
        ctx.extra_flash = extra_flash
        ctx.is_causal = is_causal
        ctx.scale = float(scale)
        ctx.q_dtype = q.dtype
        ctx.s_dtype = sink_sigma.dtype
        ctx.sink_sigma = sink_sigma.detach()
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        q, k, v, attn_bias, y, lse, philox_seed, philox_offset = ctx.saved_tensors
        dy_c = dy.contiguous()
        g = torch.sigmoid(lse.float() - ctx.sink_sigma.float().view(1, q.size(1), 1))
        do = (dy_c.float() * g.unsqueeze(-1)).to(dtype=ctx.q_dtype)
        # Pass y (= g * out) so D_i = <do, y> = g_i * <dy_i, y_i>, matching exact sink softmax Jacobian
        if ctx.use_flash:
            cum_q, cum_k, max_q, max_k = ctx.extra_flash
            dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                do, q, k, v, y, lse, cum_q, cum_k, max_q, max_k,
                0.0, ctx.is_causal, philox_seed, philox_offset, scale=ctx.scale,
            )
        else:
            dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                do, q, k, v, attn_bias, y, lse, philox_seed, philox_offset, 0.0,
                (ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2], False),
                ctx.is_causal, scale=ctx.scale,
            )
        d_sigma = None
        if ctx.needs_input_grad[4]:
            d_sigma = -((dy_c.float() * y.float()).sum(dim=-1) * (1.0 - g)).sum(dim=(0, 2)).to(dtype=ctx.s_dtype)
        return dq, dk, dv, None, d_sigma, None, None


class SlidingWindowMRoPEAttention(nn.Module):
    """L1 全 MHA-8：4096 滑窗 + 帧内全双向 + 3D 交错 MRoPE + sink_sigma + Post-SDPA 门控。"""

    def __init__(self, cfg: LoopOmniV3Config):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.window_size = int(cfg.l1_window)
        self.attn_scale = 1.0 / math.sqrt(dh)

        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)
        self.w_gate = BF16Linear(d, d, bias=False)

        self.q_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))

        inv_freq = 1.0 / (cfg.rope_base ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("mrope_axis", torch.arange(dh // 2, dtype=torch.long) % 3, persistent=False)
        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def _sdpa_with_sink(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        vis_mask: torch.Tensor | None,
        *,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """q:[B,H,Q,dh], k/v:[B,H,K,dh], vis_mask:[B,1,Q,K] bool 或 None (is_causal=True)。"""
        B, H, Q_len, dh = q.shape
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            try:
                if is_causal and vis_mask is None:
                    return _SDPASinkFn.apply(q, k, v, None, self.sink_sigma, True, self.attn_scale)
                assert vis_mask is not None
                # [B, 1, Q, K] BF16 stride-0 expand to [B, H, Q, K]: 8x smaller than [B,H,Q,K+1]
                neg_inf = q.new_full((), float("-inf"))
                zero = q.new_zeros(())
                bias_e = torch.where(vis_mask, zero, neg_inf).expand(B, H, Q_len, k.size(2))
                return _SDPASinkFn.apply(q, k, v, bias_e, self.sink_sigma, False, self.attn_scale)
            except RuntimeError:
                pass

        if vis_mask is None:
            pos_q = torch.arange(Q_len, device=q.device)[:, None]
            pos_k = torch.arange(k.size(2), device=q.device)[None, :]
            vis_mask = (pos_k <= pos_q).view(1, 1, Q_len, k.size(2)).expand(B, 1, Q_len, k.size(2))

        K_len = k.size(2)
        k_sink = torch.cat([k.new_zeros((B, H, 1, dh)), k], dim=2)
        v_sink = torch.cat([v.new_zeros((B, H, 1, dh)), v], dim=2)

        bias = q.new_full((B, H, Q_len, K_len + 1), float("-inf"))
        bias[:, :, :, 0] = self.sink_sigma.to(dtype=q.dtype).view(1, H, 1)
        zero_fill = bias.new_zeros((1, 1, 1, 1)).expand(B, H, Q_len, K_len)
        bias[:, :, :, 1:] = torch.where(vis_mask.expand(B, H, Q_len, K_len), zero_fill, bias[:, :, :, 1:])

        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            try:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(q, k_sink, v_sink, attn_mask=bias, scale=self.attn_scale)
            except RuntimeError:
                pass
        return F.scaled_dot_product_attention(q, k_sink, v_sink, attn_mask=bias, scale=self.attn_scale)

    def forward(
        self,
        x: torch.Tensor,
        *,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        modality_id: torch.Tensor,
        t_phys: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        has_frames: bool = True,
    ) -> torch.Tensor:
        B, T, d = x.shape
        H, dh = self.n_head, self.head_dim

        q_raw, k_raw, v_raw, gate_logits = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, x, (d, d, d, d)
        )
        W = self.window_size
        use_fused_l1 = (x.is_cuda and x.dtype == torch.bfloat16 and dh == 64 and W >= 1)

        if _L1_USE_BTHD and use_fused_l1:
            q = self.q_norm(q_raw.view(B, T, H, dh))
            k = self.k_norm(k_raw.view(B, T, H, dh))
            v = v_raw.view(B, T, H, dh)
            q, k = fused_interleaved_mrope_3d_nvrtc(
                q, k, doc_id, modality_id, t_phys, h_pos, w_pos, self.inv_freq, self.mrope_axis, layout="bthd"
            )
            o_head = fused_l1_sliding_attn_nvrtc(
                q, k, v, doc_id, frame_id, self.sink_sigma, W, self.attn_scale,
                has_frames=bool(has_frames), layout="bthd",
            )
            o_flat = o_head.reshape(B, T, self.d_model)
            return self.wo(o_flat * torch.sigmoid(gate_logits))

        q = self.q_norm(q_raw.view(B, T, H, dh)).transpose(1, 2)
        k = self.k_norm(k_raw.view(B, T, H, dh)).transpose(1, 2)
        v = v_raw.view(B, T, H, dh).transpose(1, 2)

        q, k = fused_interleaved_mrope_3d_nvrtc(
            q, k, doc_id, modality_id, t_phys, h_pos, w_pos, self.inv_freq, self.mrope_axis
        )

        use_fast_lse = q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
        is_capturing = q.is_cuda and torch.cuda.is_current_stream_capturing()

        # Single-doc pure causal FlashAttention fast path (only for non-BF16/non-dh64 fallback; BF16 dh=64 skips .item() host sync)
        if use_fast_lse and (not use_fused_l1) and _flash_sdpa_available() and (not has_frames) and T <= W and T >= 512 and (not is_capturing):
            if bool((doc_id[:, 0:1] == doc_id).all().item()):
                o_head = self._sdpa_with_sink(q, k, v, None, is_causal=True)
                o_flat = o_head.transpose(1, 2).contiguous().view(B, T, self.d_model)
                return self.wo(o_flat * torch.sigmoid(gate_logits))

        # Zero-spill BF16 TC L1 sliding attention (ZERO [B, 1, T, T] mask tensor, arbitrary T & cross-window frames, zero .item() sync)
        if use_fused_l1:
            o_head = fused_l1_sliding_attn_nvrtc(
                q, k, v, doc_id, frame_id, self.sink_sigma, W, self.attn_scale, has_frames=bool(has_frames)
            )
            o_flat = o_head.transpose(1, 2).contiguous().view(B, T, self.d_model)
            return self.wo(o_flat * torch.sigmoid(gate_logits))

        pos = torch.arange(T, device=x.device)
        no_tile_limit = (T <= 4096 and B * T * T <= 4 * 4096 * 4096) if use_fast_lse else (T <= 2048)
        if no_tile_limit:
            qi = pos[:, None]
            kj = pos[None, :]
            causal_win = (kj <= qi) & (qi - kj < W)
            same_doc = (doc_id[:, :, None] == doc_id[:, None, :])
            if has_frames:
                fq = frame_id[:, :, None]
                fk = frame_id[:, None, :]
                same_frame = (fq >= 0) & (fq == fk)
                vis = (causal_win.unsqueeze(0) | same_frame) & same_doc
            else:
                vis = causal_win.unsqueeze(0) & same_doc
            o_head = self._sdpa_with_sink(q, k, v, vis.unsqueeze(1))
        else:
            q_tile = 512 if use_fast_lse else 256
            frame_tail = 2048 if has_frames else 0
            outs: list[torch.Tensor] = []
            for qs in range(0, T, q_tile):
                qe = min(T, qs + q_tile)
                ks = max(0, qs - max(W - 1, frame_tail))
                ke = min(T, qe + frame_tail)
                qi = pos[qs:qe, None]
                kj = pos[None, ks:ke]
                causal_win = (kj <= qi) & (qi - kj < W)
                same_doc = (doc_id[:, qs:qe, None] == doc_id[:, None, ks:ke])
                if has_frames:
                    fq = frame_id[:, qs:qe, None]
                    fk = frame_id[:, None, ks:ke]
                    same_frame = (fq >= 0) & (fq == fk)
                    vis = (causal_win.unsqueeze(0) | same_frame) & same_doc
                else:
                    vis = causal_win.unsqueeze(0) & same_doc
                outs.append(self._sdpa_with_sink(q[:, :, qs:qe], k[:, :, ks:ke], v[:, :, ks:ke], vis.unsqueeze(1)))
            o_head = torch.cat(outs, dim=2)

        o_flat = o_head.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.wo(o_flat * torch.sigmoid(gate_logits))


# ---------------------------------------------------------------------------
# 序列混合器 3：L5 / L7 纯 NoPE 全 MHA-8 弹性压槽 + 原文微注意 (1,617,080 参/层)
# ---------------------------------------------------------------------------

class SlotElasticAttention(nn.Module):
    """L5 / L7 纯 NoPE 全 MHA-8：每头弹性压槽 + 2% 随机强开 STE + SSMax + 每查询因果原文微注意。"""

    def __init__(self, cfg: LoopOmniV3Config):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.m_max = int(cfg.m_max)
        self.raw_lambda_route = float(cfg.raw_lambda_route)
        self.max_raw_tokens = int(cfg.max_raw_tokens)
        self.raw_group_size = int(cfg.raw_group_size)
        self.slot_rand_open_prob = float(cfg.slot_rand_open_prob)
        self.slot_target_rate = float(cfg.slot_target_rate)
        self.slot_warmup_rate = float(cfg.slot_warmup_rate)
        self.slot_warmup_steps = int(cfg.slot_warmup_steps)
        self.slot_min_head_rate = float(cfg.slot_min_head_rate)
        self.slot_dual_lr = float(cfg.slot_dual_lr)
        self.slot_s_cap_ratio = float(cfg.slot_s_cap_ratio)
        self.raw_drop_prob = float(cfg.raw_drop_prob)

        # 主干 MHA-8 + Post-SDPA Gate
        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)
        self.w_gate = BF16Linear(d, d, bias=False)
        self.q_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))

        # 弹性压槽门控 (8,344 参)
        self.w_b = BF16Linear(d, H, bias=False)
        self.w_eta0 = BF16Linear(H, H, bias=False)
        self.w_eta1 = BF16Linear(H, H, bias=False)
        self.w_s = nn.Parameter(torch.zeros(H, dtype=torch.float32))
        self.w_w = BF16Linear(d, H, bias=True)
        self.ssmax_gamma = nn.Parameter(torch.zeros(H, dtype=torch.float32))

        # 原文微注意适配器 + 原生可学习门控偏置 b_slot（置于 6·tanh(s_raw/6) 内）
        self.b_slot = nn.Parameter(torch.full((H,), -0.25, dtype=torch.float32))
        self.q_raw_proj = nn.Parameter(torch.empty(H, dh, dh, dtype=torch.float32))
        self.g_raw = BF16Linear(d, d, bias=True)
        self.raw_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.theta_raw = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))
        self.beta0 = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.beta1 = nn.Parameter(torch.ones(H, dtype=torch.float32))

        # 原始-对偶防饿死补贴缓冲 mu_slot_head >= 0（统一影子价 lambda_slot 存于模型级）
        self.register_buffer("mu_slot_head", torch.zeros(H, dtype=torch.float32))
        self.register_buffer("_zero_bias", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_hard", torch.zeros(H, dtype=torch.float32), persistent=False)

        # 探针缓冲（零 .item() 保留张量）
        self.register_buffer("_last_hard_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_head_hard_rates", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_g_raw_mean", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_raw_expand_ratio", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_slot_len1_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_slot_len_ge2_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_overflow_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_last_qk_std", torch.zeros((), dtype=torch.float32), persistent=False)

        self._stk_kv_linears = (self.wk, self.wv)
        self._stk_qgg_linears = (self.wq, self.w_gate, self.g_raw)
        self._stacked_linear_specs = (
            ("_stk_kv_bf16", self._stk_kv_linears),
            ("_stk_qgg_bf16", self._stk_qgg_linears),
        )

    def prepare_kv_cache(
        self,
        x_kv: torch.Tensor,
        *,
        eta_tilde: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        modality_id: torch.Tensor,
        enable_slot_compression: bool = True,
        record_stats: bool = True,
        slot_bias_offset: float = 0.0,
        precompress: bool = False,
        kv_grad_scale_ref: float | list[float] | None = None,
    ) -> dict[str, Any]:
        """在全序列 [B, T, d] 上构建 K/V 与压槽门控状态（支持 L5 r=0 单次 precompress 并在 r>=1 零重复复用）。"""
        B, T, d = x_kv.shape
        H, dh = self.n_head, self.head_dim

        k_raw, v_raw = _run_stacked_linear_split(
            self, "_stk_kv_bf16", self._stk_kv_linears, x_kv, (d, d)
        )
        k = self.k_norm(k_raw.view(B, T, H, dh))
        v = v_raw.view(B, T, H, dh)

        s_off = float(slot_bias_offset)
        bias_l_eff = self._zero_bias.new_full((), s_off) if s_off != 0.0 else self._zero_bias
        do_nf_stats = bool(
            record_stats and self.training and torch.is_grad_enabled() and enable_slot_compression and s_off == 0.0
        )
        if fused_slot_prepare_kv_gate_nvrtc is not None and x_kv.is_cuda and x_kv.dtype in (torch.bfloat16, torch.float32):
            u_b, w_raw, forced_open = fused_slot_prepare_kv_gate_nvrtc(
                x_kv, k, eta_tilde, doc_id, frame_id, modality_id,
                self.w_b.weight, self.w_eta0.weight, self.w_eta1.weight,
                self.w_s, self.w_w.weight, self.w_w.bias,
                bias_l_eff, self.b_slot,
                enable_slot_compression=enable_slot_compression,
                record_stats=record_stats,
                step_nonforced_cnt=(self._step_nonforced_cnt if do_nf_stats else None),
                step_nonforced_hard=(self._step_nonforced_hard if do_nf_stats else None),
                last_tanh_sat_frac=(self._last_tanh_sat_frac if record_stats else None),
                last_ambig_frac=(self._last_ambig_frac if record_stats else None),
                detach_s_raw_inputs=True,
            )
        else:
            same_doc = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (doc_id[:, 1:] == doc_id[:, :-1])],
                dim=1,
            )
            same_frame = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (frame_id[:, 1:] == frame_id[:, :-1])],
                dim=1,
            )
            same_mod = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (modality_id[:, 1:] == modality_id[:, :-1])],
                dim=1,
            )
            # 强制开槽边界：seq 起点 / 文档切换 / 帧切换 / 模态切换
            boundary = (~same_doc) | (~same_frame) | (~same_mod)
            if not enable_slot_compression:
                forced_open = torch.ones((B, T, H), dtype=torch.bool, device=x_kv.device)
            else:
                forced_open = boundary.unsqueeze(-1).expand(B, T, H)

            x_norm = F.rms_norm(x_kv.float(), (d,), eps=1e-6)
            x_gate = x_norm.detach()
            k_gate = k.detach().float()
            eta_f = eta_tilde.detach().float()
            same_seg = (same_doc & same_frame & same_mod).unsqueeze(-1)
            eta_prev = torch.where(
                same_seg,
                torch.cat([torch.zeros((B, 1, H), dtype=torch.float32, device=x_kv.device), eta_f[:, :-1]], dim=1),
                torch.zeros_like(eta_f),
            )
            k_unit = F.normalize(k_gate, dim=-1, eps=1e-6)
            k_prev = torch.cat([torch.zeros((B, 1, H, dh), dtype=torch.float32, device=x_kv.device), k_unit[:, :-1]], dim=1)
            cos_diff = torch.where(same_seg, 1.0 - (k_unit * k_prev).sum(dim=-1), torch.zeros_like(eta_f))

            inv_sqrt_d = 1.0 / math.sqrt(float(d))
            w_b_out = F.linear(x_gate, self.w_b.weight.float()) * inv_sqrt_d
            w_eta0_out = F.linear(eta_f, self.w_eta0.weight.float())
            w_eta1_out = F.linear(eta_prev, self.w_eta1.weight.float())
            s_raw = (
                w_b_out + w_eta0_out + w_eta1_out
                + self.w_s.view(1, 1, H) * cos_diff
                + self.b_slot.view(1, 1, H)
            )

            C = 6.0
            u_b = C * torch.tanh(s_raw / C) + bias_l_eff
            w_raw = F.linear(x_norm, self.w_w.weight.float(), self.w_w.bias.float())

            if record_stats:
                with torch.no_grad():
                    if do_nf_stats:
                        nonforced = ~forced_open
                        nf_cnt = nonforced[:, :, 0].sum().float()
                        hard_nf = ((u_b.detach() >= 0.0) & nonforced).sum(dim=(0, 1)).float()
                        self._step_nonforced_cnt.add_(nf_cnt)
                        self._step_nonforced_hard.add_(hard_nf)
                    self._last_tanh_sat_frac.copy_(((s_raw.detach().abs() / C) > 2.0).float().mean())
                    p_b = torch.sigmoid(u_b.detach())
                    self._last_ambig_frac.copy_(((p_b >= 0.4) & (p_b <= 0.6)).float().mean())

        if self.training and enable_slot_compression and self.slot_rand_open_prob > 0.0:
            rand_open = (torch.rand((B, T, H), device=x_kv.device) < self.slot_rand_open_prob) & (~forced_open)
        else:
            rand_open = torch.zeros((B, T, H), dtype=torch.bool, device=x_kv.device)

        cache: dict[str, Any] = {
            "k": k,
            "v": v,
            "u_b": u_b,
            "w_raw": w_raw,
            "forced_open": forced_open,
            "rand_open": rand_open,
        }
        if precompress and k.is_cuda and dh in (64, 128):
            from . import slot_mha_nvrtc as slot_mod

            if slot_mod.slot_mha_available():
                k_sc = _scale_grad(k, kv_grad_scale_ref) if kv_grad_scale_ref is not None else k
                v_sc = _scale_grad(v, kv_grad_scale_ref) if kv_grad_scale_ref is not None else v
                w_sc = _scale_grad(w_raw, kv_grad_scale_ref) if kv_grad_scale_ref is not None else w_raw
                s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
                cache["compressed"] = slot_mod.slot_compress_kv(
                    k_sc, v_sc, u_b, w_sc, forced_open, rand_open,
                    doc_id, frame_id,
                    m_max=self.m_max, s_cap_ratio=s_cap_ratio,
                )
        return cache

    def forward(
        self,
        x_q: torch.Tensor,
        *,
        kv_cache: dict[str, Any],
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        k_raw: torch.Tensor | None = None,
        v_raw: torch.Tensor | None = None,
        query_indices: torch.Tensor | None = None,
        enable_slot_compression: bool = True,
        enable_raw_expand: bool = True,
        raw_group_size: int | None = None,
        record_stats: bool = True,
        kv_grad_scale: float | list[float] = 1.0,
        open_tok_override: torch.Tensor | None = None,
        dw_accums: dict[str, dict[str, Any]] | None = None,
    ) -> torch.Tensor:
        """x_q: [B, T_q, d] 仅在活跃查询集运行 Query、粗槽读、每查询原文微注意与 Post-SDPA Gate。"""
        B, T_q, d = x_q.shape
        H, dh = self.n_head, self.head_dim

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            self, "_stk_qgg_bf16", self._stk_qgg_linears, x_q, (d, d, d),
            dw_accum=(None if dw_accums is None else dw_accums.get("qgg")),
        )
        q = self.q_norm(q_in.view(B, T_q, H, dh))
        k_ref = kv_cache["k"]

        if record_stats:
            with torch.no_grad():
                if T_q > 0 and k_ref.size(1) > 0:
                    k_samp = k_ref[:, :min(T_q, k_ref.size(1)), :, :]
                    qk = (q[:, :k_samp.size(1)].float() * k_samp.float()).sum(dim=-1) / math.sqrt(dh)
                    self._last_qk_std.copy_(qk.std(unbiased=False))

        if "compressed" in kv_cache:
            from . import slot_mha_nvrtc as slot_mod

            comp_kv = kv_cache["compressed"]
            if open_tok_override is not None:
                comp_kv = {**comp_kv, "open_tok": open_tok_override}
            o_coarse, aux = slot_mod.slot_attend_cached(
                q, comp_kv, doc_id, frame_id,
                self.sink_sigma, self.ssmax_gamma,
                query_indices=query_indices,
                expand_beta0=self.beta0,
                expand_beta1=self.beta1,
            )
        else:
            k = _scale_grad(k_ref, kv_grad_scale)
            v = _scale_grad(kv_cache["v"], kv_grad_scale)
            # u_b 不乘 kv_grad_scale，确保 L5 与 L7 在统一 lambda_slot 下公平竞争
            u_b = kv_cache["u_b"]
            w_raw = _scale_grad(kv_cache["w_raw"], kv_grad_scale)
            forced_open = kv_cache["forced_open"]
            rand_open = kv_cache["rand_open"]
            s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
            o_coarse, aux = _run_slot_compress_and_attn(
                q, k, v, u_b, w_raw, forced_open, rand_open,
                doc_id, frame_id, self.sink_sigma, self.ssmax_gamma,
                query_indices=query_indices,
                m_max=self.m_max,
                s_cap_ratio=s_cap_ratio,
                expand_beta0=self.beta0,
                expand_beta1=self.beta1,
            )

        with torch.no_grad():
            if record_stats:
                if "hard_rate_layer" in aux:
                    self._last_hard_rate.copy_(aux["hard_rate_layer"].detach().float())
                if "hard_rate_per_head" in aux:
                    self._last_head_hard_rates.copy_(aux["hard_rate_per_head"].detach().float())
                if "overflow_count" in aux:
                    self._last_overflow_count.copy_(aux["overflow_count"].detach().to(torch.long))
                if "slot_lens" in aux and aux["slot_lens"].numel() > 0:
                    sl = aux["slot_lens"].detach()
                    self._last_slot_len1_frac.copy_((sl == 1).float().mean())
                    self._last_slot_len_ge2_frac.copy_((sl >= 2).float().mean())

        o_coarse_flat = o_coarse.reshape(B, T_q, d) * torch.sigmoid(w_gate_logits)

        if enable_raw_expand and k_raw is not None and v_raw is not None and T_q > 0:
            q_raw = self._project_q_raw(q, dw_accum=(None if dw_accums is None else dw_accums.get("q_raw")))
            top_starts = aux["top_slot_starts"]
            top_lens = aux["top_slot_lens"]
            top_alpha = aux["top_slot_alpha"]

            # 注入 beta0, beta1 参与 ExpandScore 排序权重与中心化路由梯度
            if "top_slot_disp" in aux:
                top_disp = aux["top_slot_disp"].float()
                score_mult = F.softplus(self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * top_disp)
                top_alpha_eff = top_alpha * score_mult
            else:
                slot_disp_mean = aux["slot_disp"].mean() if ("slot_disp" in aux and aux["slot_disp"].numel() > 0) else top_alpha.new_zeros(())
                score_mult = F.softplus(self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * slot_disp_mean)
                top_alpha_eff = top_alpha * score_mult

            if query_indices is None:
                q_pos = torch.arange(T_q, dtype=torch.int32, device=x_q.device).unsqueeze(0).expand(B, T_q)
            else:
                q_pos = query_indices.to(dtype=torch.int32)

            gsz = self.raw_group_size if raw_group_size is None else int(raw_group_size)
            o_raw, raw_aux = _run_raw_mqa_micro_attn(
                q_raw, k_raw, v_raw,
                top_starts, top_lens, top_alpha_eff,
                q_pos, doc_id, frame_id, self.theta_raw,
                lambda_route=self.raw_lambda_route,
                max_raw_tokens=self.max_raw_tokens,
                group_size=gsz,
            )

            o_raw_normed = self.raw_norm(o_raw.reshape(B, T_q, d).to(dtype=x_q.dtype))
            g_raw_val = torch.sigmoid(g_raw_logits)
            if self.training and self.raw_drop_prob > 0.0:
                keep_raw = (torch.rand((B, T_q, 1), device=x_q.device) >= self.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                o_raw_gated = g_raw_val * o_raw_normed * keep_raw
            else:
                o_raw_gated = g_raw_val * o_raw_normed

            with torch.no_grad():
                if record_stats:
                    self._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                    if "expand_ratio" in raw_aux:
                        self._last_raw_expand_ratio.copy_(raw_aux["expand_ratio"].detach().float())
                    else:
                        self._last_raw_expand_ratio.copy_((top_lens.detach() >= 2).float().mean())

            o_total = o_coarse_flat + o_raw_gated
        else:
            o_total = o_coarse_flat

        return _run_bf16_linear(
            self.wo, o_total,
            dw_accum=(None if dw_accums is None else dw_accums.get("wo")),
        )

    def _project_q_raw(self, q: torch.Tensor, *, dw_accum: dict[str, Any] | None = None) -> torch.Tensor:
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and self.q_raw_proj.dtype != q.dtype:
            ws = _sync_bf16_tensor_shadow(
                self, "_q_raw_proj_bf16", "_q_raw_proj_bf16_ver", self.q_raw_proj, q.dtype, only_if_stale=True
            )
            if ws is not None:
                if not torch.is_grad_enabled():
                    B, T_q, H, dh = q.shape
                    M = B * T_q
                    out_mhd = torch.empty((M, H, dh), dtype=q.dtype, device=q.device)
                    torch.bmm(q.reshape(M, H, dh).transpose(0, 1), ws, out=out_mhd.transpose(0, 1))
                    return out_mhd.view(B, T_q, H, dh)
                return _BF16ShadowBMMFn.apply(q, self.q_raw_proj, ws, dw_accum)
        return torch.einsum("bqhd,hde->bqhe", q, self.q_raw_proj.to(dtype=q.dtype))

    @torch.no_grad()
    def update_bias(
        self,
        opt_step: torch.Tensor,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lambda_slot: torch.Tensor | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        """无 `.item()` 同步的单层防饿死互补松弛补贴 mu_slot_head >= 0 更新（兼容直调接口）。"""
        del opt_step
        if reduce_fn is not None:
            reduce_fn(self._step_nonforced_cnt)
            reduce_fn(self._step_nonforced_hard)
        cnt = self._step_nonforced_cnt
        has_data = cnt > 0.5
        head_rate = self._step_nonforced_hard / cnt.clamp_min(1.0)
        lam_ref = lambda_slot.clamp_min(1e-4) if lambda_slot is not None else cnt.new_full((), 1e-3)
        eff_lr = self.slot_dual_lr * max(float(lr_mult), 0.0)
        h_err = ((self.slot_min_head_rate - head_rate) / max(self.slot_min_head_rate, 1e-4)).clamp(-1.0, 1.0)
        new_mu = (self.mu_slot_head + 4.0 * eff_lr * lam_ref * h_err).clamp(0.0, 2.0)
        self.mu_slot_head.copy_(torch.where(has_data, new_mu, self.mu_slot_head))

        if reduce_fn is not None:
            reduce_fn(self.mu_slot_head)

        self._step_nonforced_cnt.zero_()
        self._step_nonforced_hard.zero_()


# ---------------------------------------------------------------------------
# MoE：v0.3.0 兼容单相 IsoExpMoE（支持 64×256 top-4 与选择性 FP8 对齐填充）
# ---------------------------------------------------------------------------

class V3IsoExpMoE(nn.Module):
    """v0.3.0 单相 IsoExpMoE（保持与 v0.2.1 一致的属性命名供 optim.py 与 BF16 影子刷新复用）。"""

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
            self.w_s_gate = BF16Linear(d_model, self.d_shared, bias=False)
            self.w_s_up = BF16Linear(d_model, self.d_shared, bias=False)
            self.w_s_down = BF16Linear(self.d_shared, d_model, bias=False)

        router_in_dim = 2 * d_model if is_core else d_model
        self.router = nn.Linear(router_in_dim, n_routed, bias=False)

        self.w_gate = nn.Parameter(torch.empty(n_routed, d_routed, d_model, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(n_routed, d_routed, d_model, dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty(n_routed, d_model, d_routed, dtype=torch.float32))

        self.register_buffer("expert_bias", torch.zeros(n_routed, dtype=torch.float32))
        self.register_buffer("_step_counts", torch.zeros(n_routed, dtype=torch.long), persistent=False)
        self.register_buffer("_window_counts", torch.zeros(n_routed, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def update_bias(self, reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None) -> None:
        if reduce_fn is not None:
            reduce_fn(self._step_counts)
        if self.bias_lr <= 0.0:
            self._step_counts.zero_()
            return
        cnt = self._step_counts.float()
        tot = cnt.sum()
        avg = tot / float(self.n_routed)
        updated = self.expert_bias + self.bias_lr * torch.sign(avg - cnt)
        updated = (updated - updated.mean()).clamp(-self.bias_clamp, self.bias_clamp)
        enough = tot >= float(4 * self.n_routed)
        self.expert_bias.copy_(torch.where(enough, updated, self.expert_bias))
        if reduce_fn is not None:
            reduce_fn(self.expert_bias)
        self._step_counts.zero_()

    def forward(
        self,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        record_stats: bool = True,
        dw_accum: dict[str, Any] | None = None,
        shared_dw_accum: dict[str, Any] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d = x.shape
        N = B * T
        x_flat = x.reshape(N, d)
        delta_flat = delta_h_feat.reshape(N, d) if (self.is_core and delta_h_feat is not None) else None
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())
        use_masked_stats = bool(do_stats and valid_mask is not None)
        shared_kwargs: dict[str, Any] = (
            {"dw_accum": shared_dw_accum}
            if (_SHARED_HAS_DW_ACCUM and shared_dw_accum is not None)
            else {}
        )

        if not self.use_fp8:
            if x_flat.is_cuda and x_flat.dtype == torch.bfloat16:
                ensure_moe_bf16_shadows(self)
            topk_idx, weights, _ = fused_moe_router_topk_nvrtc(
                x_flat, delta_flat, self.router.weight, self.expert_bias,
                topk=self.topk, unnorm_gate=self.unnorm_gate,
            )
            y_shared = None
            if self.d_shared > 0:
                y_shared = fused_shared_swiglu_nvrtc(
                    x_flat, self.w_s_gate.weight, self.w_s_up.weight, self.w_s_down.weight,
                    w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
                    w_down_bf16=getattr(self, "_w_s_down_bf16", None),
                    **shared_kwargs,
                )
            y_out = fused_moe_dispatch_swiglu_nvrtc(
                x_flat, topk_idx, weights,
                self.w_gate, self.w_up, self.w_down, self.n_routed,
                y_shared=y_shared,
                w_gate_bf16=getattr(self, "_w_gate_bf16", None),
                w_up_bf16=getattr(self, "_w_up_bf16", None),
                w_down_bf16=getattr(self, "_w_down_bf16", None),
                step_counts=(None if use_masked_stats else self._step_counts),
                window_counts=(None if use_masked_stats else self._window_counts),
                record_stats=(False if use_masked_stats else do_stats),
                dw_accum=dw_accum,
            )
            if use_masked_stats and N > 0:
                with torch.no_grad():
                    assert valid_mask is not None
                    vm_exp = (
                        valid_mask.detach()
                        .to(device=x.device, dtype=torch.bool)
                        .reshape(N, 1)
                        .expand(N, self.topk)
                        .reshape(-1)
                        .to(dtype=torch.long)
                    )
                    m_counts = torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
                    m_counts.scatter_add_(0, topk_idx.detach().reshape(-1).to(dtype=torch.long), vm_exp)
                    self._step_counts.add_(m_counts)
                    self._window_counts.add_(m_counts)
            return y_out.view(B, T, d)

        # 选择性 FP8 路径：仅 64×256 路由专家走 FP8（按 16 补齐），共享 FFN 保持 BF16
        if self.is_core:
            df = torch.zeros_like(x_flat) if delta_flat is None else delta_flat
            r_in = torch.cat([x_flat, df], dim=-1).float()
        else:
            r_in = x_flat.float()
        logits = self.router(r_in)
        raw_scores = torch.sigmoid(logits)
        sel_scores = raw_scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = sel_scores.topk(self.topk, dim=-1)
        raw_sig = raw_scores.gather(-1, topk_idx)
        weights = raw_sig if self.unnorm_gate else raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)

        flat_idx = topk_idx.reshape(-1)
        flat_w = weights.reshape(-1)
        tok_idx = torch.arange(N, device=x.device).repeat_interleave(self.topk)
        counts, _ = expert_counts_and_offsets(flat_idx, self.n_routed)
        if do_stats:
            if valid_mask is None:
                self._step_counts.add_(counts)
                self._window_counts.add_(counts)
            elif N > 0:
                with torch.no_grad():
                    vm_exp = (
                        valid_mask.detach()
                        .to(device=x.device, dtype=torch.bool)
                        .reshape(N, 1)
                        .expand(N, self.topk)
                        .reshape(-1)
                        .to(dtype=torch.long)
                    )
                    m_counts = torch.zeros(self.n_routed, dtype=torch.long, device=x.device)
                    m_counts.scatter_add_(0, flat_idx.detach().to(dtype=torch.long), vm_exp)
                    self._step_counts.add_(m_counts)
                    self._window_counts.add_(m_counts)

        order = torch.argsort(flat_idx, stable=True)
        tok_ord = tok_idx[order]
        w_ord = flat_w[order]
        xe = x_flat[tok_ord]

        outs: list[torch.Tensor] = []
        off = 0
        for e, c in enumerate(counts.tolist()):
            if c == 0:
                continue
            xs = xe[off:off + c]
            off += c
            g = _fp8_linear_padded(xs, self.w_gate[e])
            u = _fp8_linear_padded(xs, self.w_up[e])
            outs.append(_fp8_linear_padded(F.silu(g) * u, self.w_down[e]))
        out_ord = torch.cat(outs, dim=0) if outs else xe.new_empty((0, d))
        out_weighted = (out_ord.float() * w_ord.float().unsqueeze(-1)).to(dtype=x_flat.dtype)

        y_routed = torch.zeros_like(x_flat)
        if N > 0:
            y_routed.index_add_(0, tok_ord, out_weighted)

        if self.d_shared > 0:
            y_shared = fused_shared_swiglu_nvrtc(
                x_flat, self.w_s_gate.weight, self.w_s_up.weight, self.w_s_down.weight,
                w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
                w_down_bf16=getattr(self, "_w_s_down_bf16", None),
                **shared_kwargs,
            )
            return (y_shared + y_routed).view(B, T, d)
        return y_routed.view(B, T, d)


# ---------------------------------------------------------------------------
# Transformer 混合块
# ---------------------------------------------------------------------------

class LoopOmniV3Block(nn.Module):
    """v0.3.0 混合层块：kda_plus / l1_sliding / slot_mha + V3IsoExpMoE。"""

    def __init__(self, cfg: LoopOmniV3Config, *, attn_kind: str, is_core: bool):
        super().__init__()
        self.attn_kind = attn_kind
        self.is_core = is_core
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if attn_kind == "kda_plus":
            self.attn: nn.Module = KDAPlusAttention(cfg)
        elif attn_kind == "l1_sliding":
            self.attn = SlidingWindowMRoPEAttention(cfg)
        elif attn_kind == "slot_mha":
            self.attn = SlotElasticAttention(cfg)
        else:
            raise ValueError(f"未知 attn_kind={attn_kind!r}")

        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        n_routed = cfg.moe_routed_core if is_core else cfg.moe_routed_pc
        d_shared = cfg.moe_core_shared_dim if is_core else cfg.moe_shared_dim
        d_routed = cfg.moe_core_routed_dim if is_core else cfg.moe_routed_dim
        topk = cfg.moe_core_topk if is_core else cfg.moe_pc_topk
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=d_shared,
            n_routed=n_routed,
            d_routed=d_routed,
            topk=topk,
            is_core=is_core,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=bool(cfg.moe_core_unnorm_gate) if is_core else False,
        )


# ---------------------------------------------------------------------------
# 全局共享双层 V3DynPKM（零额外持久参数/缓冲，100% 兼容 DynPKM state_dict）
# ---------------------------------------------------------------------------

class V3DynPKM(DynPKM):
    """v0.3.0 极速 DynPKM 子类：BF16 影子权重 + dw_accum + return_h_norm + BF16 TC 两级路由。"""

    def _shadow_linear(
        self,
        lin: nn.Linear,
        buf_name: str,
        ver_attr: str,
        x: torch.Tensor,
        *,
        dw_accum: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if (
            (not getattr(lin, "use_fp8", False))
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and lin.weight.dtype != x.dtype
        ):
            ws = _sync_bf16_tensor_shadow(self, buf_name, ver_attr, lin.weight, x.dtype, only_if_stale=True)
            if ws is not None:
                bs = None
                if lin.bias is not None:
                    bs = lin.bias if lin.bias.dtype == x.dtype else lin.bias.to(dtype=x.dtype)
                if not torch.is_grad_enabled():
                    return F.linear(x, ws, bs)
                return _BF16ShadowLinearFn.apply(x, lin.weight, lin.bias, ws, bs, dw_accum)
        return lin(x)

    def forward(
        self,
        h: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        stage: str = "prelude",
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d = h.shape
        N = B * T
        H = self.n_heads
        h_flat = h.reshape(N, d)
        dh_flat = None if delta_h_feat is None else delta_h_feat.reshape(N, d)
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())
        use_masked_stats = bool(do_stats and valid_mask is not None)
        kernel_record_stats = bool(do_stats and valid_mask is None)

        # 1. 融合 RMSNorm(h) + 独立 h_norm（免 SliceBackward0）+ r_in[N, 2*d] + FP32 read_gate sigmoid
        if _PKM_PREP_HAS_RETURN_H_NORM:
            r_in, h_norm, g = pkm_prep_input_nvrtc(
                h_flat, dh_flat, self.read_gate.weight, self.read_gate.bias, return_h_norm=True
            )
        else:
            r_in, g = pkm_prep_input_nvrtc(
                h_flat, dh_flat, self.read_gate.weight, self.read_gate.bias
            )
            h_norm = r_in[:, :d]

        # 2. BF16 影子 Q 投影 + 融合去中心/L2-norm/转置输出 (q1, q2) [H, N, key_dim]
        q_raw = self._shadow_linear(
            self.q_proj, "_q_proj_w_bf16", "_q_proj_w_bf16_ver", r_in,
            dw_accum=(None if dw_accums is None else dw_accums.get("q_proj")),
        )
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
            step_q_sum=(None if use_masked_stats else step_q_sum),
            step_q_cnt=(None if use_masked_stats else step_q_cnt),
            record_stats=kernel_record_stats,
            eps=1e-6,
        )
        if use_masked_stats and N > 0:
            with torch.no_grad():
                assert valid_mask is not None
                vm_b = valid_mask.detach().to(device=h.device, dtype=torch.bool).reshape(N)
                n_val = vm_b.float().sum()
                q_f = q_raw.detach().float().reshape(N, H, 2, self.key_dim)
                q_masked = torch.where(vm_b.view(N, 1, 1, 1), q_f, q_f.new_zeros(()))
                step_q_sum.add_(q_masked.sum(dim=0) / n_val.clamp_min(1.0))
                step_q_cnt.add_((n_val > 0.5).float())

        # 3. 融合 BF16 TC 两级无辅损均衡路由 + 稀疏反向（Stage-1 回退至 bmm + pkm_route_2level_nvrtc）
        if pkm_score_route_2level_nvrtc is not None:
            top_idx, attn_w = pkm_score_route_2level_nvrtc(
                q1,
                q2,
                self.k1,
                self.k2,
                self.log_scale,
                self.bias1,
                self.bias2,
                self.slot_bias,
                cand_m=self.cand_m,
                k_per_head=self.k_per_head,
                step_k1_counts=(None if use_masked_stats else self._step_k1_counts),
                step_k2_counts=(None if use_masked_stats else self._step_k2_counts),
                step_slot_counts=(None if use_masked_stats else self._step_slot_counts),
                window_slot_counts=(None if use_masked_stats else self._window_slot_counts),
                record_stats=kernel_record_stats,
                force_eager=False,
            )
        else:
            k1 = F.normalize(self.k1.float(), dim=-1, eps=1e-6)
            k2 = F.normalize(self.k2.float(), dim=-1, eps=1e-6)
            s1_raw = torch.bmm(q1, k1.transpose(1, 2))
            s2_raw = torch.bmm(q2, k2.transpose(1, 2))
            top_idx, attn_w = pkm_route_2level_nvrtc(
                s1_raw,
                s2_raw,
                self.log_scale,
                self.bias1,
                self.bias2,
                self.slot_bias,
                step_k1=(None if use_masked_stats else self._step_k1_counts),
                step_k2=(None if use_masked_stats else self._step_k2_counts),
                step_slot=(None if use_masked_stats else self._step_slot_counts),
                win_slot=(None if use_masked_stats else self._window_slot_counts),
                record_stats=kernel_record_stats,
                cand_m=self.cand_m,
                topk=self.topk,
                eps=1e-6,
            )

        if use_masked_stats and N > 0:
            with torch.no_grad():
                assert valid_mask is not None
                vm_b = valid_mask.detach().to(device=h.device, dtype=torch.bool).reshape(N)
                vm_tok = vm_b.unsqueeze(1).expand(N, self.topk).reshape(-1)
                vm_f = vm_tok.to(dtype=torch.float32)
                vm_l = vm_tok.to(dtype=torch.long)
                top_idx_d = top_idx.detach()
                flat_slot = top_idx_d.reshape(-1)
                top_idx_h = top_idx_d.view(N, H, self.k_per_head)
                K = self.k_grid
                top_k1 = torch.div(top_idx_h, K, rounding_mode="floor")
                top_k2 = top_idx_h - top_k1 * K
                flat_k1 = (top_k1 + self._head_off).reshape(-1)
                flat_k2 = (top_k2 + self._head_off).reshape(-1)
                self._step_k1_counts.scatter_add_(0, flat_k1, vm_f)
                self._step_k2_counts.scatter_add_(0, flat_k2, vm_f)
                self._step_slot_counts.scatter_add_(0, flat_slot, vm_f)
                self._window_slot_counts.scatter_add_(0, flat_slot, vm_l)

        if (not do_stats) and diag_out is not None:
            flat_slot = top_idx.reshape(-1)
            sc = diag_out.get("pkm_eval_slot_counts")
            if sc is None:
                sc = torch.zeros(self.n_slots, dtype=torch.long, device=h.device)
                diag_out["pkm_eval_slot_counts"] = sc
            if valid_mask is None:
                sc.scatter_add_(0, flat_slot.detach(), torch.ones_like(flat_slot, dtype=torch.long))
            elif N > 0:
                vm_l = (
                    valid_mask.detach()
                    .to(device=h.device, dtype=torch.bool)
                    .reshape(N, 1)
                    .expand(N, self.topk)
                    .reshape(-1)
                    .to(dtype=torch.long)
                )
                sc.scatter_add_(0, flat_slot.detach(), vm_l)

        # 4. BF16 影子 v_gate + L2 常驻加权 Gather + SwiGLU
        vg = self._shadow_linear(
            self.v_gate, "_v_gate_w_bf16", "_v_gate_w_bf16_ver", h_norm,
            dw_accum=(None if dw_accums is None else dw_accums.get("v_gate")),
        )
        mem_act = pkm_gather_swiglu_nvrtc(
            self.values.weight,
            top_idx,
            attn_w,
            vg,
        )

        # 5. BF16 影子 v_out + out_norm 门控残差
        vo = self._shadow_linear(
            self.v_out, "_v_out_w_bf16", "_v_out_w_bf16_ver", mem_act,
            dw_accum=(None if dw_accums is None else dw_accums.get("v_out")),
        )
        out_flat = pkm_outnorm_gate_res_nvrtc(
            vo,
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
# 主模型 LoopOmniV3Model
# ---------------------------------------------------------------------------

class LoopOmniV3Model(nn.Module):
    """Loop-Omni v0.3.0 主模型（兼容单卡/DDP/多模态/纯文本 4 阶段开关）。"""

    _is_loop_omni_v3: bool = True

    def __init__(self, cfg: LoopOmniV3Config, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        )
        self.matmul_fp8 = False
        self.ce_chunk_size: int = 512
        self._ckpt_mode_override: str | None = None
        self.raw_group_size: int = int(cfg.raw_group_size)

        d = cfg.n_embd
        d_raw = cfg.d_raw

        # 1. 词表 + 原生视听前端 + 三模态入口 AnchorRMSNorm
        self.wte = nn.Embedding(cfg.vocab_size, d)
        self.vision_stem = VisionConvStem(d)
        self.audio_stem = AudioConvStem(d)
        self.text_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.vis_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.aud_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 2. Prelude (L0 KDA+, ..., L_{P-1} L1_sliding)
        self.prelude = nn.ModuleList([
            LoopOmniV3Block(
                cfg,
                attn_kind=("l1_sliding" if i == cfg.prelude_layers - 1 else "kda_plus"),
                is_core=False,
            )
            for i in range(cfg.prelude_layers)
        ])
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 3. 全局共享 MQA 原文投影 (65,600 参)
        self.w_raw_mqa = BF16Linear(d, d_raw, bias=False)
        self.k_raw_norm = AnchorRMSNorm(d_raw // 2, init_scale=1.0)

        # 4. 原生逐词自适应深度 LoopGate(h^(r), Δh^(r)) (1,027 参 + 原始-对偶统一预算影子价/补贴缓冲)
        self.skip_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.w_loop = BF16Linear(2 * d, 1, bias=False)
        self.w_loop_meta = nn.Parameter(torch.tensor([-0.35, 1.0], dtype=torch.float32))
        self.b_loop = nn.Parameter(torch.full((), 0.45, dtype=torch.float32))
        self.register_buffer("lambda_loop", torch.full((), 0.04, dtype=torch.float32))
        self.register_buffer("lambda_slot", torch.full((), 0.001, dtype=torch.float32))
        self.register_buffer("mu_loop_mod", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("_last_loop_err", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_last_slot_err", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_step_loop_depth_sum", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_tok_cnt", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)

        # 5. Core (L2-L4 KDA+, L5 slot_mha) + InfiLoop (Linear(2d, 1, bias=True))
        self.core = nn.ModuleList([
            LoopOmniV3Block(
                cfg,
                attn_kind=("slot_mha" if i == cfg.core_layers - 1 else "kda_plus"),
                is_core=True,
            )
            for i in range(cfg.core_layers)
        ])
        self.infi_scorer = BF16Linear(2 * d, 1, bias=True)

        # 6. Coda (L6 KDA+, L7 slot_mha) + norm_f + tied lm_head
        self.coda = nn.ModuleList([
            LoopOmniV3Block(
                cfg,
                attn_kind=("slot_mha" if i == cfg.coda_layers - 1 else "kda_plus"),
                is_core=False,
            )
            for i in range(cfg.coda_layers)
        ])
        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        # 7. 全局共享双层 V3DynPKM (2×192², val_dim=512, topk=8 -> 19,711,490 参，100% 兼容 DynPKM state_dict)
        if cfg.pkm_grid > 0:
            beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
            self.dyn_pkm: DynPKM | None = V3DynPKM(
                d,
                k_grid=cfg.pkm_grid,
                key_dim=cfg.pkm_key_dim,
                val_dim=cfg.pkm_val_dim,
                topk=cfg.pkm_topk,
                n_heads=2,
                bias_lr=cfg.pkm_bias_lr,
                bias_clamp=cfg.pkm_bias_clamp,
                init_scale=beta_dl,
            )
        else:
            self.dyn_pkm = None

        self.register_buffer("_opt_step", torch.zeros((), dtype=torch.long))
        self.register_buffer("_last_core_active_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.last_probes: dict[str, torch.Tensor] = {}

        # 子模块索引缓存
        self._kda_modules: tuple[KDAPlusAttention, ...] = tuple(
            m for m in self.modules() if isinstance(m, KDAPlusAttention)
        )
        self._slot_modules: tuple[SlotElasticAttention, ...] = tuple(
            m for m in self.modules() if isinstance(m, SlotElasticAttention)
        )
        self._moe_modules: tuple[V3IsoExpMoE, ...] = tuple(
            m for m in self.modules() if isinstance(m, V3IsoExpMoE)
        )
        self._pkm_modules: tuple[DynPKM, ...] = tuple(
            m for m in self.modules() if isinstance(m, DynPKM)
        )

        self.sync_stage_trainable_flags()
        if cfg.fp8_core_moe_and_head:
            self.enable_fp8()

    @property
    def ckpt_mode(self) -> str:
        if self._ckpt_mode_override is not None:
            return self._ckpt_mode_override
        return "all" if self.cfg.grad_checkpoint else "none"

    def set_ckpt_mode(self, mode: str) -> None:
        if mode not in _VALID_CKPT_MODES:
            raise ValueError(f"非法 ckpt_mode={mode!r}，必须为 {_VALID_CKPT_MODES} 之一")
        self._ckpt_mode_override = mode
        self.cfg.grad_checkpoint = (mode != "none")

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

    def enable_fp8(self) -> None:
        """选择性 FP8：仅开启 Core MoE (64×256) 与 lm_head 的 FP8，其余层严格保 BF16/FP32。"""
        for blk in self.core:
            blk.moe.use_fp8 = True
        self.lm_head.use_fp8 = True
        self.matmul_fp8 = True

    set_selective_fp8 = enable_fp8

    def sync_stage_trainable_flags(self) -> None:
        """按阶段开关冻结当前阶段完全不执行的子模块，防 DDP find_unused_parameters=False 报错。"""
        mm_on = bool(self.cfg.enable_multimodal)
        for mod in (self.vision_stem, self.audio_stem, self.vis_norm, self.aud_norm):
            for p in mod.parameters():
                p.requires_grad_(mm_on)

        skip_on = bool(self.cfg.enable_core_skip)
        for mod in (self.skip_norm, self.w_loop):
            for p in mod.parameters():
                p.requires_grad_(skip_on)
        self.w_loop_meta.requires_grad_(skip_on)
        self.b_loop.requires_grad_(skip_on)

        raw_on = bool(self.cfg.enable_raw_expand)
        for p in self.w_raw_mqa.parameters():
            p.requires_grad_(raw_on)
        for p in self.k_raw_norm.parameters():
            p.requires_grad_(raw_on)
        for sm in self._slot_modules:
            for p in (sm.q_raw_proj, sm.theta_raw, sm.beta0, sm.beta1):
                p.requires_grad_(raw_on)
            for p in sm.g_raw.parameters():
                p.requires_grad_(raw_on)
            for p in sm.raw_norm.parameters():
                p.requires_grad_(raw_on)

        slot_on = bool(self.cfg.enable_slot_compression)
        for sm in self._slot_modules:
            for mod_or_p in (sm.w_b, sm.w_eta0, sm.w_eta1, sm.w_s, sm.w_w):
                if isinstance(mod_or_p, nn.Module):
                    for p in mod_or_p.parameters():
                        p.requires_grad_(slot_on)
                else:
                    mod_or_p.requires_grad_(slot_on)
            sm.b_slot.requires_grad_(slot_on)

    def set_stage_flags(
        self,
        *,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_multimodal: bool | None = None,
    ) -> None:
        if enable_slot_compression is not None:
            self.cfg.enable_slot_compression = bool(enable_slot_compression)
        if enable_core_skip is not None:
            self.cfg.enable_core_skip = bool(enable_core_skip)
        if enable_raw_expand is not None:
            self.cfg.enable_raw_expand = bool(enable_raw_expand)
        if enable_multimodal is not None:
            self.cfg.enable_multimodal = bool(enable_multimodal)
        self.sync_stage_trainable_flags()

    def init_weights(self) -> None:
        n_eff = max(1, self.cfg.n_eff_layers)
        res_std = 0.02 / math.sqrt(2.0 * n_eff)

        for name, p in self.named_parameters():
            if name == "wte.weight":
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name == "lm_head.weight" and not self.cfg.tie_embeddings:
                nn.init.normal_(p, mean=0.0, std=0.001)
            elif "norm" in name and name.endswith(".weight"):
                nn.init.zeros_(p)
            elif "q_conv" in name or "k_conv" in name or "v_conv" in name:
                continue
            elif name.endswith(".a_bias"):
                with torch.no_grad():
                    init_a = torch.linspace(1.0, 5.0, self.cfg.head_dim, dtype=p.dtype, device=p.device).repeat(self.cfg.n_head)
                    p.copy_(init_a)
            elif name.endswith(".w_dt") or name.endswith(".w_n"):
                nn.init.constant_(p, -3.0)
            elif name.endswith(".dt_scale") or name.endswith(".w_s") or name.endswith(".ssmax_gamma"):
                nn.init.zeros_(p)
            elif name.endswith(".sink_sigma") or name.endswith(".theta_raw"):
                nn.init.constant_(p, -2.0)
            elif name.endswith(".beta0") or name.endswith(".beta1"):
                nn.init.ones_(p)
            elif ("vision_stem.conv" in name or "vision_stem.proj" in name or "audio_stem.conv" in name) and name.endswith(".weight"):
                nn.init.kaiming_normal_(p, mode="fan_out", nonlinearity="relu")
            elif (
                name.endswith("wo.weight")
                or name.endswith("w_s_down.weight")
                or name.endswith("w_down")
                or name.endswith("v_out.weight")
            ):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

        nn.init.zeros_(self.infi_scorer.weight)
        nn.init.zeros_(self.infi_scorer.bias)

        with torch.no_grad():
            nn.init.normal_(self.w_loop.weight, mean=0.0, std=0.5)
            self.w_loop_meta[0] = -0.35
            self.w_loop_meta[1] = 1.0
            self.b_loop.fill_(0.45)
            self.lambda_loop.fill_(0.04)
            self.lambda_slot.fill_(0.001)
            self.mu_loop_mod.zero_()
            self._last_loop_err.zero_()
            self._last_slot_err.zero_()
            for sm in self._slot_modules:
                nn.init.normal_(sm.w_b.weight, mean=0.0, std=0.5)
                sm.b_slot.fill_(-0.25)
                sm.mu_slot_head.zero_()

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
    def post_step(
        self,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        """步末零 `.item()` 同步原始-对偶乘性 PI 控制器更新（支持 DDP `reduce_fn` 全卡平均）。"""
        self._opt_step.add_(1)
        lr_m = max(float(lr_mult), 0.0)

        if self.cfg.enable_core_skip:
            if reduce_fn is not None:
                reduce_fn(self._step_loop_depth_sum)
                reduce_fn(self._step_loop_tok_cnt)
            tot_cnt = self._step_loop_tok_cnt.sum()
            has_data = tot_cnt > 0.5
            global_depth = self._step_loop_depth_sum.sum() / tot_cnt.clamp_min(1.0)
            prog = (self._opt_step.float() / float(max(1, self.cfg.loop_warmup_steps))).clamp(0.0, 1.0)
            target_d = self.cfg.loop_warmup_depth + prog * (self.cfg.loop_target_depth - self.cfg.loop_warmup_depth)
            eff_loop_lr = self.cfg.loop_dual_lr * lr_m
            err_l = (global_depth - target_d) / max(target_d, 1e-4)
            u_l = (err_l + 0.3 * (err_l - self._last_loop_err)).clamp(-2.0, 2.0)
            new_lam_l = (self.lambda_loop * torch.exp(eff_loop_lr * u_l)).clamp(1e-5, 2.0)
            self.lambda_loop.copy_(torch.where(has_data, new_lam_l, self.lambda_loop))
            self._last_loop_err.copy_(torch.where(has_data, err_l, self._last_loop_err))

            min_d = float(self.cfg.loop_min_mod_depth)
            if min_d > 0.0:
                has_m = self._step_loop_tok_cnt > 0.5
                mod_depth = self._step_loop_depth_sum / self._step_loop_tok_cnt.clamp_min(1.0)
                m_err = ((min_d - mod_depth) / max(min_d, 1e-4)).clamp(-1.0, 1.0)
                mu_step = 4.0 * eff_loop_lr * self.lambda_loop.clamp_min(1e-3) * m_err
                new_mu = (self.mu_loop_mod + mu_step).clamp(0.0, 2.0)
                self.mu_loop_mod.copy_(torch.where(has_m, new_mu, self.mu_loop_mod))
            else:
                self.mu_loop_mod.zero_()

            if reduce_fn is not None:
                reduce_fn(self.lambda_loop)
                reduce_fn(self._last_loop_err)
                reduce_fn(self.mu_loop_mod)
            self._step_loop_depth_sum.zero_()
            self._step_loop_tok_cnt.zero_()

        if self.cfg.enable_slot_compression and self._slot_modules:
            if reduce_fn is not None:
                for sm in self._slot_modules:
                    reduce_fn(sm._step_nonforced_cnt)
                    reduce_fn(sm._step_nonforced_hard)
            total_per_head_cnt = torch.stack([sm._step_nonforced_cnt for sm in self._slot_modules]).sum()
            total_hard = torch.stack([sm._step_nonforced_hard.sum() for sm in self._slot_modules]).sum()
            has_slot_data = total_per_head_cnt > 0.5
            global_rate = total_hard / (float(self.cfg.n_head) * total_per_head_cnt).clamp_min(1.0)
            prog = (self._opt_step.float() / float(max(1, self.cfg.slot_warmup_steps))).clamp(0.0, 1.0)
            target_r = self.cfg.slot_warmup_rate + prog * (self.cfg.slot_target_rate - self.cfg.slot_warmup_rate)
            eff_slot_lr = self.cfg.slot_dual_lr * lr_m
            err_s = (global_rate - target_r) / max(target_r, 1e-4)
            u_s = (err_s + 0.3 * (err_s - self._last_slot_err)).clamp(-2.0, 2.0)
            new_lam_s = (self.lambda_slot * torch.exp(eff_slot_lr * u_s)).clamp(1e-6, 2.0)
            self.lambda_slot.copy_(torch.where(has_slot_data, new_lam_s, self.lambda_slot))
            self._last_slot_err.copy_(torch.where(has_slot_data, err_s, self._last_slot_err))
            if reduce_fn is not None:
                reduce_fn(self.lambda_slot)
                reduce_fn(self._last_slot_err)
            lam_s_ref = self.lambda_slot.clamp_min(1e-4)
            for sm in self._slot_modules:
                cnt = sm._step_nonforced_cnt
                has_data = cnt > 0.5
                head_rate = sm._step_nonforced_hard / cnt.clamp_min(1.0)
                min_head_rate = sm.slot_min_head_rate
                h_err = ((min_head_rate - head_rate) / max(min_head_rate, 1e-4)).clamp(-1.0, 1.0)
                mu_h_step = 4.0 * (sm.slot_dual_lr * lr_m) * lam_s_ref * h_err
                new_mu_h = (sm.mu_slot_head + mu_h_step).clamp(0.0, 2.0)
                sm.mu_slot_head.copy_(torch.where(has_data, new_mu_h, sm.mu_slot_head))
                if reduce_fn is not None:
                    reduce_fn(sm.mu_slot_head)
                sm._step_nonforced_cnt.zero_()
                sm._step_nonforced_hard.zero_()

        for m in self._moe_modules:
            m.update_bias(reduce_fn=reduce_fn)

        for pkm in self._pkm_modules:
            if reduce_fn is not None:
                reduce_fn(pkm._step_k1_counts)
                reduce_fn(pkm._step_k2_counts)
                reduce_fn(pkm._step_slot_counts)
                reduce_fn(pkm._step_q_pre_sum)
                reduce_fn(pkm._step_q_pre_cnt)
                reduce_fn(pkm._step_q_core_sum)
                reduce_fn(pkm._step_q_core_cnt)
            pkm.update_bias()
            if reduce_fn is not None:
                reduce_fn(pkm.bias1)
                reduce_fn(pkm.bias2)
                reduce_fn(pkm.slot_bias)
                reduce_fn(pkm.q_mean_pre)
                reduce_fn(pkm.q_mean_core)

        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    def refresh_bf16_shadows(self) -> None:
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    def _run_infiloop(
        self, z: torch.Tensor, h: torch.Tensor, D_state: torch.Tensor, *, is_first: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.cfg.n_embd
        if z.dtype in (torch.bfloat16, torch.float16) and hasattr(F, "rms_norm"):
            z_n = F.rms_norm(z, (d,), eps=1e-6)
            h_n = F.rms_norm(h, (d,), eps=1e-6)
            raw_s = F.linear(
                torch.cat([z_n, h_n], dim=-1),
                self.infi_scorer.weight.to(dtype=z.dtype),
                self.infi_scorer.bias.to(dtype=z.dtype),
            ).float()
        else:
            z_n = F.rms_norm(z.float(), (d,), eps=1e-6)
            h_n = F.rms_norm(h.float(), (d,), eps=1e-6)
            raw_s = F.linear(
                torch.cat([z_n, h_n], dim=-1),
                self.infi_scorer.weight.float(),
                self.infi_scorer.bias.float(),
            )
        s_r = torch.tanh(raw_s) if self.cfg.infi_unit_d1 else (2.0 * torch.tanh(0.5 * raw_s))
        e_r = torch.exp(s_r)
        if is_first:
            D_new = torch.ones_like(e_r) if self.cfg.infi_unit_d1 else e_r
            gamma_r = torch.ones_like(e_r)
            h_new_f = z.float()
        else:
            D_new = self.cfg.infi_beta * D_state + e_r
            gamma_r = e_r / D_new
            h_new_f = h.float() + gamma_r * (z.float() - h.float())
        h_new = h_new_f.to(dtype=h.dtype)
        return h_new, h_new - h, D_new, gamma_r

    def _run_kda(
        self,
        blk: LoopOmniV3Block,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_phys: torch.Tensor | None = None,
        dn_skip: torch.Tensor | None = None,
        c_t: torch.Tensor | None = None,
        q_zero_mask: torch.Tensor | None = None,
        stk_dw_accum: dict[str, Any] | None = None,
        lin_dw_accums: dict[str, dict[str, Any]] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按 ckpt_mode 对 KDAPlusAttention 执行激活重算（all / kda / kda+deep3）。"""
        assert isinstance(blk.attn, KDAPlusAttention)
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        if mode in ("all", "kda", "kda+deep3"):
            first_call = [True]

            def _kda_fn(x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ret_state = first_call[0] and record_stats
                first_call[0] = False
                o_t, eta_t, _ = blk.attn(
                    x_in,
                    reset_mask=reset_mask,
                    dt_phys=dt_phys,
                    dn_skip=dn_skip,
                    c_t=c_t,
                    q_zero_mask=q_zero_mask,
                    return_final_state=ret_state,
                    detach_final_state=True,
                    record_stats=ret_state,
                    stk_dw_accum=stk_dw_accum,
                    lin_dw_accums=lin_dw_accums,
                )
                return o_t, eta_t

            return grad_ckpt(_kda_fn, x, use_reentrant=False)
        o_t, eta_t, _ = blk.attn(
            x,
            reset_mask=reset_mask,
            dt_phys=dt_phys,
            dn_skip=dn_skip,
            c_t=c_t,
            q_zero_mask=q_zero_mask,
            return_final_state=record_stats,
            detach_final_state=True,
            record_stats=record_stats,
            stk_dw_accum=stk_dw_accum,
            lin_dw_accums=lin_dw_accums,
        )
        return o_t, eta_t

    @contextmanager
    def eval_bf16_cache(self):
        """推理期临时缓存 BF16Linear / wte 低精度权重副本，退出时彻底释放（零常驻显存/零权重布局变更）。"""
        cached_mods: list[BF16Linear] = []
        had_wte = hasattr(self, "_eval_wte_cache")
        dt = self.compute_dtype
        try:
            if dt in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled():
                for m in self.modules():
                    if isinstance(m, BF16Linear):
                        m._eval_w_cache = m.weight.detach().to(dtype=dt)
                        m._eval_b_cache = m.bias.detach().to(dtype=dt) if m.bias is not None else None
                        cached_mods.append(m)
                if self.wte.weight.dtype != dt:
                    self._eval_wte_cache = self.wte.weight.detach().to(dtype=dt)
            yield
        finally:
            for m in cached_mods:
                if hasattr(m, "_eval_w_cache"):
                    delattr(m, "_eval_w_cache")
                if hasattr(m, "_eval_b_cache"):
                    delattr(m, "_eval_b_cache")
            if (not had_wte) and hasattr(self, "_eval_wte_cache"):
                delattr(self, "_eval_wte_cache")

    def _run_dynpkm(
        self,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None,
        stage: str,
        core_step_idx: int | None = None,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
    ) -> torch.Tensor:
        assert self.dyn_pkm is not None
        pkm_extra: dict[str, Any] = (
            {"dw_accums": dw_accums}
            if (isinstance(self.dyn_pkm, V3DynPKM) and dw_accums is not None)
            else {}
        )
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        if (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep):
            first_call = [True]
            if delta_h_feat is None:
                def _fn_no_dh(h_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return self.dyn_pkm(h_in, delta_h_feat=None, stage=stage, record_stats=rec, **pkm_extra)
                return grad_ckpt(_fn_no_dh, x, use_reentrant=False)
            def _fn_dh(h_in: torch.Tensor, dh_in: torch.Tensor) -> torch.Tensor:
                rec = first_call[0] and record_stats
                first_call[0] = False
                return self.dyn_pkm(h_in, delta_h_feat=dh_in, stage=stage, record_stats=rec, **pkm_extra)
            return grad_ckpt(_fn_dh, x, delta_h_feat, use_reentrant=False)
        return self.dyn_pkm(x, delta_h_feat=delta_h_feat, stage=stage, record_stats=record_stats, **pkm_extra)

    def _run_moe(
        self,
        blk: LoopOmniV3Block,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        core_step_idx: int | None = None,
        dw_accum: dict[str, Any] | None = None,
        shared_dw_accum: dict[str, Any] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
    ) -> torch.Tensor:
        mn = blk.pre_mlp_norm(x)
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        if (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep):
            first_call = [True]
            if delta_h_feat is None:
                def _fn_no_dh(m_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return blk.moe(m_in, delta_h_feat=None, record_stats=rec, dw_accum=dw_accum, shared_dw_accum=shared_dw_accum)
                out = grad_ckpt(_fn_no_dh, mn, use_reentrant=False)
            else:
                def _fn_dh(m_in: torch.Tensor, dh_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return blk.moe(m_in, delta_h_feat=dh_in, record_stats=rec, dw_accum=dw_accum, shared_dw_accum=shared_dw_accum)
                out = grad_ckpt(_fn_dh, mn, delta_h_feat, use_reentrant=False)
        else:
            out = blk.moe(mn, delta_h_feat=delta_h_feat, record_stats=record_stats, dw_accum=dw_accum, shared_dw_accum=shared_dw_accum)
        pm = blk.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

    def _dummy_tie(self, ref: torch.Tensor, *mods_or_params: nn.Module | nn.Parameter) -> torch.Tensor:
        """零值挂图：确保启用了 requires_grad=True 但在当前微批未命中的多模态分支对 DDP 给出 0.0 梯度。"""
        if not torch.is_grad_enabled():
            return ref.new_zeros((), dtype=ref.dtype)
        acc = ref.new_zeros((), dtype=torch.float32)
        for item in mods_or_params:
            if isinstance(item, nn.Parameter):
                if item.requires_grad:
                    acc = acc + item.float().sum() * 0.0
            else:
                for p in item.parameters():
                    if p.requires_grad:
                        acc = acc + p.float().sum() * 0.0
        return acc.to(dtype=ref.dtype)

    def forward(
        self,
        idx: torch.Tensor | dict[str, Any],
        targets: torch.Tensor | None = None,
        *,
        loop_steps: int | None = None,
        reset_mask: torch.Tensor | None = None,
        grad_scale: float | None = None,
        last_token_only: bool = False,
        query_last_idx: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        raw_group_size: int | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_multimodal: bool | None = None,
        loop_bias_offset: float = 0.0,
        slot_bias_offset: float = 0.0,
        mm_batch: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # 支持传入整包 mm_batch 字典或显式参数
        if isinstance(idx, dict):
            mm_batch = idx
            idx = mm_batch["tokens"]
        if mm_batch is not None:
            if targets is None and "targets" in mm_batch:
                targets = mm_batch["targets"]
            if modality_id is None:
                modality_id = mm_batch.get("modality_id")
            if doc_id is None:
                doc_id = mm_batch.get("doc_id")
            if frame_id is None:
                frame_id = mm_batch.get("frame_id")
            if t_phys is None:
                t_phys = mm_batch.get("t_phys")
            if h_pos is None:
                h_pos = mm_batch.get("h_pos")
            if w_pos is None:
                w_pos = mm_batch.get("w_pos")
            if vision_patches is None:
                vision_patches = mm_batch.get("vision_patches")
            if audio_mels is None:
                audio_mels = mm_batch.get("audio_mels")
            if audio_seg_id is None:
                audio_seg_id = mm_batch.get("audio_seg_id")

        B, T = idx.shape
        if T > self.cfg.sequence_len:
            raise ValueError(f"输入长度 {T} 超过模型 sequence_len {self.cfg.sequence_len}")
        dev = idx.device

        # Bug 2 防护：在进入任何 `with torch.no_grad():` 块之前捕获当前求导开关状态
        grad_enabled = torch.is_grad_enabled()

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)
        loop_b_off = float(loop_bias_offset)
        slot_b_off = float(slot_bias_offset)

        if modality_id is None:
            modality_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
        if doc_id is None:
            if reset_mask is None and self.cfg.bos_id is not None:
                reset_mask = (idx == self.cfg.bos_id)
            if reset_mask is not None:
                doc_id = reset_mask.to(torch.int32).cumsum(dim=1)
            else:
                doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
        if reset_mask is None:
            reset_mask = torch.cat(
                [torch.ones((B, 1), dtype=torch.bool, device=dev), doc_id[:, 1:] != doc_id[:, :-1]],
                dim=1,
            )
        if frame_id is None:
            frame_id = torch.full((B, T), -1, dtype=torch.int32, device=dev)
        else:
            frame_id = torch.where(modality_id == 1, frame_id.to(torch.int32), frame_id.new_full((), -1, dtype=torch.int32))
        if t_phys is None:
            t_phys = torch.zeros((B, T), dtype=torch.float32, device=dev)
        if h_pos is None:
            h_pos = torch.zeros((B, T), dtype=torch.int32, device=dev)
        if w_pos is None:
            w_pos = torch.zeros((B, T), dtype=torch.int32, device=dev)

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        if R_max < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R_max}")

        # 1. 三模态输入嵌入与独立 AnchorRMSNorm
        d = self.cfg.n_embd
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x = self.text_norm(F.embedding(idx, wte_cached))
        else:
            x = self.text_norm(self.wte(idx).to(dtype=self.compute_dtype))
        ddp_zero = x.new_zeros(())

        vis_rms = x.new_zeros((), dtype=torch.float32)
        aud_rms = x.new_zeros((), dtype=torch.float32)
        has_vis_data = use_mm and (vision_patches is not None) and (vision_patches.numel() > 0)
        has_aud_data = use_mm and (audio_mels is not None) and (audio_mels.numel() > 0)

        if use_mm:
            x_flat = x.reshape(B * T, d)
            mod_flat = modality_id.reshape(B * T)
            if has_vis_data:
                vis_feat = self.vis_norm(self.vision_stem(vision_patches).to(dtype=self.compute_dtype))
                vis_rms = vis_feat.detach().float().pow(2).mean().sqrt()
                vis_mask = (mod_flat == 1).unsqueeze(-1).expand(B * T, d)
                x_flat = x_flat.masked_scatter(vis_mask, vis_feat.reshape(-1, d))
            else:
                ddp_zero = ddp_zero + self._dummy_tie(x, self.vision_stem, self.vis_norm)

            if has_aud_data:
                aud_in = audio_mels.to(dtype=self.compute_dtype) if audio_mels.dtype != self.compute_dtype else audio_mels
                aud_feat = self.aud_norm(self.audio_stem(aud_in, audio_seg_id=audio_seg_id).to(dtype=self.compute_dtype))
                aud_rms = aud_feat.detach().float().pow(2).mean().sqrt()
                aud_mask = (mod_flat == 2).unsqueeze(-1).expand(B * T, d)
                x_flat = x_flat.masked_scatter(aud_mask, aud_feat.reshape(-1, d))
            else:
                ddp_zero = ddp_zero + self._dummy_tie(x, self.audio_stem, self.aud_norm)

            x = x_flat.reshape(B, T, d)

        # 物理时间步差（供 L0 / L6 全长 KDA+）
        same_doc_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=dev), doc_id[:, 1:] == doc_id[:, :-1]], dim=1
        )
        dt_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.float32, device=dev), (t_phys[:, 1:] - t_phys[:, :-1]).clamp_min(0.0)], dim=1
        )
        dt_full = torch.where(same_doc_full, dt_full, torch.zeros_like(dt_full))

        # 2. Prelude (L0 KDA+ -> L1 Sliding MRoPE -> DynPKM-Pre -> prelude_norm)
        for blk in self.prelude:
            xn = blk.pre_attn_norm(x)
            if blk.attn_kind == "kda_plus":
                attn_out, _ = self._run_kda(blk, xn, reset_mask=reset_mask, dt_phys=dt_full, dn_skip=None, c_t=None)
            else:
                attn_out = blk.attn(
                    xn, doc_id=doc_id, frame_id=frame_id, modality_id=modality_id,
                    t_phys=t_phys, h_pos=h_pos, w_pos=w_pos, has_frames=bool(has_vis_data),
                )
            pa = blk.post_attn_norm
            x = fused_residual_anchor_rmsnorm(x, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            x = self._run_moe(blk, x, delta_h_feat=None)

        if self.dyn_pkm is not None:
            x = self._run_dynpkm(x, delta_h_feat=None, stage="prelude")

        e_anchor = self.prelude_norm(x)

        # 3. 全局共享 MQA 原文缓存 k_raw, v_raw [B, T, 64]
        if use_raw_exp:
            raw_kv = self.w_raw_mqa(e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
        else:
            k_raw = None
            v_raw = None

        # 4 & 5. Core 循环：enable_core_skip=True 走原生逐词自适应 LoopGate；False 保留固定 R 无门控循环（p1a 兼容）
        is_capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        l5_blk = self.core[-1]
        assert isinstance(l5_blk.attn, SlotElasticAttention)

        use_core_accum = bool(R_max > 1 and self.training and grad_enabled)
        core_moe_accums = [
            {"remaining": (0 if use_core_skip else R_max), "g": None, "u": None, "d": None} if use_core_accum else None
            for _ in self.core
        ]
        core_shared_accums = [
            {"remaining": (0 if use_core_skip else R_max), "g": None, "u": None, "d": None} if (use_core_accum and blk.moe.d_shared > 0) else None
            for blk in self.core
        ]
        core_kda_accums = [
            (
                {
                    "stk": {"remaining": (0 if use_core_skip else R_max), "dw_qkv": None, "dw_gate": None, "db_ew": None},
                    "w_a2": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "wg2": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "wo": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                }
                if (use_core_accum and blk.attn_kind == "kda_plus")
                else None
            )
            for blk in self.core
        ]
        core_slot_accums = [
            (
                {
                    "qgg": {"remaining": (0 if use_core_skip else R_max), "dw": None, "dbs": None},
                    "wo": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "q_raw": {"remaining": (0 if use_core_skip else R_max), "dw": None},
                }
                if (use_core_accum and blk.attn_kind == "slot_mha")
                else None
            )
            for blk in self.core
        ]
        core_pkm_accums = (
            {
                "q_proj": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                "v_gate": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                "v_out": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
            }
            if (use_core_accum and isinstance(self.dyn_pkm, V3DynPKM))
            else None
        )

        loop_budget_acc = e_anchor.new_zeros((), dtype=torch.float32)
        slot_budget_acc = e_anchor.new_zeros((), dtype=torch.float32)
        slot_budget_den = e_anchor.new_zeros((), dtype=torch.float32)
        inv_sqrt_2d = 1.0 / math.sqrt(float(2 * d))
        ckpt_mode_cur = self.ckpt_mode if (self.training and grad_enabled) else "none"

        if use_core_skip:
            h_post_core = e_anchor
            token_depth = torch.zeros((B, T), dtype=torch.float32, device=dev)
            entered_real_0 = torch.zeros((B, T), dtype=torch.bool, device=dev)

            alive_orig_pos = torch.arange(T, dtype=torch.int64, device=dev).unsqueeze(0).expand(B, T)
            alive_valid = torch.ones((B, T), dtype=torch.bool, device=dev)
            alive_is_full_contig = True
            h_alive = e_anchor
            e_alive = e_anchor
            dh_alive = torch.zeros_like(e_anchor)
            D_alive = torch.zeros((B, T, 1), dtype=torch.float32, device=dev)
            mod_alive = modality_id
            doc_alive = doc_id
            t_phys_alive = t_phys

            sat_num = e_anchor.new_zeros((), dtype=torch.float32)
            ambig_num = e_anchor.new_zeros((), dtype=torch.float32)
            gate_den = e_anchor.new_zeros((), dtype=torch.float32)

            steps_run = 0
            r0_run_tokens = 0
            total_run_tokens = 0
            h_loop1: torch.Tensor | None = None
            l5_kv_cache: dict[str, Any] | None = None
            kv_scale_ref: list[float] = [1.0]
            gamma_list: list[torch.Tensor] = []

            for r in range(R_max):
                T_alive = int(h_alive.size(1))
                # 1. LoopGate(h^(r), Δh^(r)) 打分（门控输入 stopgrad 隔离主干 + 1/sqrt(2d) 缩放）
                h_n = self.skip_norm(h_alive.detach())
                dh_n = fused_soft_floor_norm_nvrtc(dh_alive.detach(), None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
                d_state_det = D_alive.squeeze(-1).detach().float()
                rms_h_det = h_alive.detach().float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                rms_dh_det = dh_alive.detach().float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                rel_dh_det = torch.where(
                    d_state_det > 0.0, rms_dh_det / (rms_h_det + 1e-6), torch.zeros_like(rms_h_det)
                )
                s_raw = (
                    self.w_loop(torch.cat([h_n, dh_n], dim=-1)).squeeze(-1).float() * inv_sqrt_2d
                    + self.w_loop_meta[0] * torch.log1p(d_state_det)
                    + self.w_loop_meta[1] * torch.log1p(rel_dh_det)
                    + self.b_loop
                )
                u_r = 6.0 * torch.tanh(s_raw / 6.0) + loop_b_off
                p_r = torch.sigmoid(u_r)

                if self.training and grad_enabled:
                    price_l = self.lambda_loop - self.mu_loop_mod[mod_alive.long()]
                    loop_budget_acc = loop_budget_acc + (price_l * p_r * alive_valid.float()).sum()

                real_keep = (p_r >= 0.5) & alive_valid
                if self.training and self.cfg.loop_explore_prob > 0.0:
                    explore = (torch.rand_like(p_r) < self.cfg.loop_explore_prob) & (~real_keep) & alive_valid
                else:
                    explore = torch.zeros_like(p_r, dtype=torch.bool)
                run_mask = real_keep | explore

                c_fwd = torch.where(real_keep, 2.0 * p_r - 1.0, torch.zeros_like(p_r))
                # 探索位严格 c_fwd=0 且 STE dc/dp 恒正为 2；padding 位清零
                c_r = (c_fwd.detach() + 2.0 * (p_r - p_r.detach())) * alive_valid.float()
                ddp_zero = ddp_zero + (c_r.sum() * 0.0).to(dtype=e_anchor.dtype)

                with torch.no_grad():
                    sat_num.add_((((s_raw.detach().abs() / 6.0) > 2.0) & alive_valid).float().sum())
                    ambig_num.add_((((p_r.detach() >= 0.4) & (p_r.detach() <= 0.6)) & alive_valid).float().sum())
                    gate_den.add_(alive_valid.float().sum())
                    token_depth.scatter_add_(1, alive_orig_pos, real_keep.float())
                    if r == 0:
                        entered_real_0 = real_keep.clone()

                # 2. 压实执行集 run_mask（杜绝有效前缀内出现空洞污染 KDA+ / L5 读，且 padding 位 c_run=0）
                counts_run = run_mask.sum(dim=1)
                if not is_capturing:
                    counts_run_cpu = counts_run.tolist()
                    T_run = max(counts_run_cpu) if counts_run_cpu else 0
                    n_run_tok = sum(counts_run_cpu)
                    if T_run == 0:
                        if r == 0:
                            _ = l5_blk.attn.prepare_kv_cache(
                                l5_blk.pre_attn_norm(e_anchor),
                                eta_tilde=torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev),
                                doc_id=doc_id, frame_id=frame_id, modality_id=modality_id,
                                enable_slot_compression=use_slot_comp,
                                record_stats=True,
                                slot_bias_offset=slot_b_off,
                                precompress=False,
                            )
                        break
                else:
                    T_run = T_alive
                    n_run_tok = B * T_alive

                if is_capturing or (n_run_tok < B * T_alive):
                    order_run = torch.argsort(run_mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_run]
                    order_run_d = order_run.unsqueeze(-1).expand(B, T_run, d)
                    h_run = h_alive.gather(1, order_run_d)
                    e_run = e_alive.gather(1, order_run_d)
                    dh_run = dh_alive.gather(1, order_run_d)
                    D_run = D_alive.gather(1, order_run.unsqueeze(-1))
                    run_orig_pos = alive_orig_pos.gather(1, order_run)
                    mod_run = mod_alive.gather(1, order_run)
                    doc_run = doc_alive.gather(1, order_run)
                    t_phys_run = t_phys_alive.gather(1, order_run)
                    real_keep_run = real_keep.gather(1, order_run)
                    run_valid = torch.arange(T_run, device=dev).unsqueeze(0) < counts_run.unsqueeze(1)
                    c_run = c_r.gather(1, order_run) * run_valid.float()
                    is_full_contiguous = False
                else:
                    h_run = h_alive
                    e_run = e_alive
                    dh_run = dh_alive
                    D_run = D_alive
                    run_orig_pos = alive_orig_pos
                    mod_run = mod_alive
                    doc_run = doc_alive
                    t_phys_run = t_phys_alive
                    real_keep_run = real_keep
                    run_valid = alive_valid
                    c_run = c_r
                    is_full_contiguous = alive_is_full_contig

                if is_full_contiguous:
                    run_idx_d: torch.Tensor | None = None
                    reset_run = reset_mask
                    dn_skip_run: torch.Tensor | None = None
                    dt_phys_run = dt_full
                    query_indices_run: torch.Tensor | None = None
                else:
                    run_idx_d = run_orig_pos.unsqueeze(-1).expand(B, T_run, d)
                    reset_run = torch.cat([
                        torch.ones((B, 1), dtype=torch.bool, device=dev),
                        doc_run[:, 1:] != doc_run[:, :-1],
                    ], dim=1) | (~run_valid)
                    dn_skip_run = torch.cat([
                        torch.ones((B, 1), dtype=torch.int64, device=dev),
                        (run_orig_pos[:, 1:] - run_orig_pos[:, :-1]).clamp_min(1),
                    ], dim=1)
                    dt_phys_run = torch.cat([
                        torch.zeros((B, 1), dtype=torch.float32, device=dev),
                        (t_phys_run[:, 1:] - t_phys_run[:, :-1]).clamp_min(0.0),
                    ], dim=1)
                    dt_phys_run = torch.where(reset_run, torch.zeros_like(dt_phys_run), dt_phys_run)
                    query_indices_run = torch.where(
                        run_valid,
                        run_orig_pos.to(torch.int32),
                        run_orig_pos.new_full((), -1, dtype=torch.int32),
                    )

                # 3. 执行单遍 Core (r>=1/r>=2 整轮单层 grad_ckpt 消除 296 个中间激活张量泄漏)
                do_whole_ckpt = (
                    (ckpt_mode_cur == "all" and r >= 1)
                    or (ckpt_mode_cur in ("deep3", "kda+deep3") and r >= 2)
                )
                if do_whole_ckpt:
                    assert l5_kv_cache is not None
                    l5_open_tok = l5_kv_cache["compressed"]["open_tok"] if "compressed" in l5_kv_cache else None
                    first_iter_call = [True]

                    def _core_iter_fn(
                        h_arg: torch.Tensor,
                        e_arg: torch.Tensor,
                        dh_arg: torch.Tensor,
                        D_arg: torch.Tensor,
                        c_arg: torch.Tensor,
                        kr_arg: torch.Tensor | None,
                        vr_arg: torch.Tensor | None,
                        ot_arg: torch.Tensor | None,
                        _r: int = r,
                        _reset: torch.Tensor = reset_run,
                        _dt: torch.Tensor = dt_phys_run,
                        _dn: torch.Tensor | None = dn_skip_run,
                        _qidx: torch.Tensor | None = query_indices_run,
                        _first: list[bool] = first_iter_call,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        rec = _first[0]
                        _first[0] = False
                        if self.cfg.anchor_orth_decay > 0.0:
                            hi = fused_anchor_orth_decay_nvrtc(e_arg, h_arg, self.cfg.anchor_orth_decay)
                        else:
                            hi = 0.5 * (h_arg + e_arg)
                        dhf = fused_soft_floor_norm_nvrtc(dh_arg, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_arg.dtype)
                        zi = hi
                        for li, blk in enumerate(self.core):
                            if blk.attn_kind == "kda_plus":
                                xn = blk.pre_attn_norm(zi)
                                kda_acc = core_kda_accums[li]
                                a_out, _ = self._run_kda(
                                    blk, xn, reset_mask=_reset, dt_phys=_dt,
                                    dn_skip=_dn, c_t=c_arg,
                                    stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                    lin_dw_accums=kda_acc,
                                    allow_ckpt=False, record_stats=rec,
                                )
                                pa = blk.post_attn_norm
                                zi = fused_residual_anchor_rmsnorm(zi, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                                zi = self._run_moe(
                                    blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                                    dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                                    allow_ckpt=False, record_stats=rec,
                                )
                            else:
                                xq = blk.pre_attn_norm(zi)
                                a_out = blk.attn(
                                    xq,
                                    kv_cache=l5_kv_cache,
                                    doc_id=doc_id, frame_id=frame_id,
                                    k_raw=kr_arg, v_raw=vr_arg,
                                    query_indices=_qidx,
                                    enable_slot_compression=use_slot_comp,
                                    enable_raw_expand=use_raw_exp,
                                    raw_group_size=raw_group_size,
                                    record_stats=False,
                                    kv_grad_scale=kv_scale_ref,
                                    open_tok_override=ot_arg,
                                    dw_accums=core_slot_accums[li],
                                )
                                pa = blk.post_attn_norm
                                zi = fused_residual_anchor_rmsnorm(zi, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                                zi = self._run_moe(
                                    blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                                    dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                                    allow_ckpt=False, record_stats=rec,
                                )
                        if self.dyn_pkm is not None:
                            dz_p = fused_soft_floor_norm_nvrtc(zi, hi, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=zi.dtype)
                            zi = self._run_dynpkm(
                                zi, delta_h_feat=dz_p, stage="core", core_step_idx=_r,
                                dw_accums=core_pkm_accums, allow_ckpt=False, record_stats=rec,
                            )
                        hc, _, Dn, gr = self._run_infiloop(zi, h_arg, D_arg, is_first=False)
                        return hc, Dn, gr

                    h_cand, D_next, gamma_r = grad_ckpt(
                        _core_iter_fn,
                        h_run, e_run, dh_run, D_run, c_run, k_raw, v_raw, l5_open_tok,
                        use_reentrant=False,
                    )
                else:
                    if self.cfg.anchor_orth_decay > 0.0:
                        h_in = fused_anchor_orth_decay_nvrtc(e_run, h_run, self.cfg.anchor_orth_decay)
                    else:
                        h_in = 0.5 * (h_run + e_run)
                    dh_feat = fused_soft_floor_norm_nvrtc(dh_run, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_run.dtype)

                    z = h_in
                    eta_l4 = None
                    for li, blk in enumerate(self.core):
                        if blk.attn_kind == "kda_plus":
                            xn = blk.pre_attn_norm(z)
                            kda_acc = core_kda_accums[li]
                            attn_out, eta_t = self._run_kda(
                                blk, xn, reset_mask=reset_run, dt_phys=dt_phys_run,
                                dn_skip=dn_skip_run, c_t=c_run,
                                stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                lin_dw_accums=kda_acc,
                            )
                            pa = blk.post_attn_norm
                            z = fused_residual_anchor_rmsnorm(z, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                            z = self._run_moe(
                                blk, z, delta_h_feat=dh_feat, core_step_idx=r,
                                dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                            )
                            if li == len(self.core) - 2:
                                eta_l4 = eta_t
                        else:
                            if r == 0:
                                z_pre_l5 = z
                                if is_full_contiguous:
                                    x_kv_full = e_anchor + c_run.unsqueeze(-1).to(dtype=e_anchor.dtype) * (z_pre_l5 - e_anchor)
                                    eta_full = (
                                        (c_run.unsqueeze(-1) * eta_l4)
                                        if eta_l4 is not None
                                        else torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
                                    )
                                else:
                                    assert run_idx_d is not None
                                    diff_act = c_run.unsqueeze(-1).to(dtype=e_anchor.dtype) * (z_pre_l5 - e_run)
                                    x_kv_full = e_anchor.scatter_add(1, run_idx_d, diff_act)
                                    eta_full = torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
                                    if eta_l4 is not None:
                                        eta_full = eta_full.scatter_add(
                                            1,
                                            run_orig_pos.unsqueeze(-1).expand(B, T_run, self.cfg.n_head),
                                            c_run.unsqueeze(-1) * eta_l4,
                                        )

                                l5_kv_cache = blk.attn.prepare_kv_cache(
                                    blk.pre_attn_norm(x_kv_full),
                                    eta_tilde=eta_full,
                                    doc_id=doc_id, frame_id=frame_id, modality_id=modality_id,
                                    enable_slot_compression=use_slot_comp,
                                    record_stats=True,
                                    slot_bias_offset=slot_b_off,
                                    precompress=True,
                                    kv_grad_scale_ref=kv_scale_ref,
                                )

                            assert l5_kv_cache is not None
                            xq = blk.pre_attn_norm(z)
                            attn_out = blk.attn(
                                xq,
                                kv_cache=l5_kv_cache,
                                doc_id=doc_id, frame_id=frame_id,
                                k_raw=k_raw, v_raw=v_raw,
                                query_indices=query_indices_run,
                                enable_slot_compression=use_slot_comp,
                                enable_raw_expand=use_raw_exp,
                                raw_group_size=raw_group_size,
                                record_stats=(r == 0),
                                kv_grad_scale=kv_scale_ref,
                                dw_accums=core_slot_accums[li],
                            )
                            pa = blk.post_attn_norm
                            z = fused_residual_anchor_rmsnorm(z, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                            z = self._run_moe(
                                blk, z, delta_h_feat=dh_feat, core_step_idx=r,
                                dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                            )

                    if self.dyn_pkm is not None:
                        dz_pkm = fused_soft_floor_norm_nvrtc(z, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                        z = self._run_dynpkm(z, delta_h_feat=dz_pkm, stage="core", core_step_idx=r, dw_accums=core_pkm_accums)

                    h_cand, _, D_next, gamma_r = self._run_infiloop(z, h_run, D_run, is_first=(r == 0))
                with torch.no_grad():
                    rv_f = run_valid.unsqueeze(-1).float()
                    gamma_list.append((gamma_r.detach() * rv_f).sum() / rv_f.sum().clamp_min(1.0))

                # 4. Telescoping 步进更新
                step_delta_r = c_run.unsqueeze(-1).to(dtype=h_run.dtype) * (h_cand - h_run)
                if is_full_contiguous:
                    h_post_core = h_post_core + step_delta_r
                else:
                    assert run_idx_d is not None
                    h_post_core = h_post_core.scatter_add(1, run_idx_d, step_delta_r)
                h_next = h_run + step_delta_r
                dh_next = step_delta_r
                steps_run += 1
                total_run_tokens += n_run_tok
                if r == 0:
                    r0_run_tokens = n_run_tok
                    h_loop1 = h_post_core.detach()

                # 5. 收缩下一轮 alive 集（仅 real_keep_run 晋级，探索位绝不晋级）
                if r == R_max - 1:
                    break
                counts_next = real_keep_run.sum(dim=1)
                if not is_capturing:
                    counts_next_cpu = counts_next.tolist()
                    T_next = max(counts_next_cpu) if counts_next_cpu else 0
                    n_next_tok = sum(counts_next_cpu)
                    if T_next == 0:
                        break
                else:
                    T_next = T_run
                    n_next_tok = -1

                if is_capturing or (n_next_tok < B * T_run):
                    order_next = torch.argsort(real_keep_run.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_next]
                    order_next_d = order_next.unsqueeze(-1).expand(B, T_next, d)
                    h_alive = h_next.gather(1, order_next_d)
                    e_alive = e_run.gather(1, order_next_d)
                    dh_alive = dh_next.gather(1, order_next_d)
                    D_alive = D_next.gather(1, order_next.unsqueeze(-1))
                    alive_orig_pos = run_orig_pos.gather(1, order_next)
                    mod_alive = mod_run.gather(1, order_next)
                    doc_alive = doc_run.gather(1, order_next)
                    t_phys_alive = t_phys_run.gather(1, order_next)
                    alive_valid = torch.arange(T_next, device=dev).unsqueeze(0) < counts_next.unsqueeze(1)
                    alive_is_full_contig = False
                else:
                    h_alive = h_next
                    e_alive = e_run
                    dh_alive = dh_next
                    D_alive = D_next
                    alive_orig_pos = run_orig_pos
                    mod_alive = mod_run
                    doc_alive = doc_run
                    t_phys_alive = t_phys_run
                    alive_valid = run_valid
                    alive_is_full_contig = is_full_contiguous

            # 自适应循环收尾：DDP 挂图 + 动态 KV 反向缩放 + dw_accum remaining 回填
            if steps_run == 0:
                ddp_zero = ddp_zero + self._dummy_tie(e_anchor, *self.core, self.infi_scorer)
            elif steps_run == 1:
                ddp_zero = ddp_zero + self._dummy_tie(e_anchor, self.infi_scorer)

            if r0_run_tokens > 0:
                kv_scale_ref[0] = float(r0_run_tokens) / float(max(r0_run_tokens, total_run_tokens))

            if use_core_accum and steps_run >= 1:
                for d_item in core_moe_accums:
                    if d_item is not None:
                        d_item["remaining"] = steps_run
                for d_item in core_shared_accums:
                    if d_item is not None:
                        d_item["remaining"] = steps_run
                for k_map in core_kda_accums:
                    if k_map is not None:
                        for d_item in k_map.values():
                            d_item["remaining"] = steps_run
                for s_map in core_slot_accums:
                    if s_map is not None:
                        for d_item in s_map.values():
                            d_item["remaining"] = steps_run
                if core_pkm_accums is not None:
                    for d_item in core_pkm_accums.values():
                        d_item["remaining"] = steps_run

            h_post_core = h_post_core + ddp_zero
            skip_mm = (modality_id != 0) & (~entered_real_0)

            with torch.no_grad():
                if gamma_list:
                    g_stack = torch.stack(gamma_list)
                    loop_gamma_means = (
                        F.pad(g_stack, (0, R_max - g_stack.numel()))
                        if g_stack.numel() < R_max
                        else g_stack
                    )
                else:
                    loop_gamma_means = torch.zeros((R_max,), dtype=torch.float32, device=dev)

                if steps_run >= 2 and h_loop1 is not None and h_loop1.numel() > 0:
                    h1f = h_loop1.float()
                    hff = h_post_core.detach().float()
                    loop_rel_diff = (hff - h1f).norm() / (h1f.norm() + 1e-6)
                else:
                    loop_rel_diff = e_anchor.new_zeros((), dtype=torch.float32)

                act_f = entered_real_0.float()
                core_rate_all = act_f.mean() if act_f.numel() > 0 else act_f.new_zeros(())
                depth_mean_all = token_depth.mean() if token_depth.numel() > 0 else token_depth.new_zeros(())
                rate_per_mod: list[torch.Tensor] = []
                depth_per_mod: list[torch.Tensor] = []
                for m_idx in range(3):
                    m_sel = (modality_id == m_idx).float()
                    denom = m_sel.sum()
                    num_a = (act_f * m_sel).sum()
                    num_d = (token_depth * m_sel).sum()
                    if self.training and grad_enabled:
                        self._step_loop_tok_cnt[m_idx].add_(denom)
                        self._step_loop_depth_sum[m_idx].add_(num_d)
                    self._last_core_active_num[m_idx].copy_(num_a)
                    self._last_core_active_den[m_idx].copy_(denom)
                    self._last_loop_depth_num[m_idx].copy_(num_d)
                    self._last_loop_depth_den[m_idx].copy_(denom)
                    has_m = denom > 0.0
                    rate_per_mod.append(torch.where(has_m, num_a / denom.clamp_min(1.0), act_f.new_full((), -1.0)))
                    depth_per_mod.append(torch.where(has_m, num_d / denom.clamp_min(1.0), token_depth.new_full((), -1.0)))

                self._last_loop_gate_sat_frac.copy_(sat_num / gate_den.clamp_min(1.0))
                self._last_loop_gate_ambig_frac.copy_(ambig_num / gate_den.clamp_min(1.0))
                depth_int = token_depth.clamp(0.0, 8.0).round().to(torch.int64).reshape(-1)
                loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
                if depth_int.numel() > 0:
                    loop_depth_hist.scatter_add_(
                        0, depth_int, torch.ones(depth_int.numel(), dtype=torch.float32, device=dev)
                    )
                    loop_depth_hist.div_(float(depth_int.numel()))

                mm_sel = (modality_id != 0)
                mm_skip_cnt = (mm_sel & (~entered_real_0)).sum()
                mm_act_cnt = (mm_sel & entered_real_0).sum()
        else:
            # 固定 R 无门控循环（p1a 兼容）
            h_act = e_anchor
            delta_h_act = torch.zeros_like(h_act)
            D_state = torch.zeros((B, T, 1), dtype=torch.float32, device=dev)
            h_loop1 = None
            l5_kv_cache: dict[str, Any] | None = None
            gamma_list = []

            for r in range(R_max):
                do_whole_ckpt = (
                    (ckpt_mode_cur == "all" and r >= 1)
                    or (ckpt_mode_cur in ("deep3", "kda+deep3") and r >= 2)
                )
                if do_whole_ckpt:
                    assert l5_kv_cache is not None
                    l5_open_tok = l5_kv_cache["compressed"]["open_tok"] if "compressed" in l5_kv_cache else None
                    first_iter_call = [True]

                    def _fixed_iter_fn(
                        h_arg: torch.Tensor,
                        dh_arg: torch.Tensor,
                        D_arg: torch.Tensor,
                        kr_arg: torch.Tensor | None,
                        vr_arg: torch.Tensor | None,
                        ot_arg: torch.Tensor | None,
                        _r: int = r,
                        _first: list[bool] = first_iter_call,
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                        rec = _first[0]
                        _first[0] = False
                        if self.cfg.anchor_orth_decay > 0.0:
                            hi = fused_anchor_orth_decay_nvrtc(e_anchor, h_arg, self.cfg.anchor_orth_decay)
                        else:
                            hi = 0.5 * (h_arg + e_anchor)
                        dhf = fused_soft_floor_norm_nvrtc(dh_arg, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_arg.dtype)
                        zi = hi
                        for li, blk in enumerate(self.core):
                            if blk.attn_kind == "kda_plus":
                                xn = blk.pre_attn_norm(zi)
                                kda_acc = core_kda_accums[li]
                                a_out, _ = self._run_kda(
                                    blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                                    dn_skip=None, c_t=None,
                                    stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                    lin_dw_accums=kda_acc,
                                    allow_ckpt=False, record_stats=rec,
                                )
                                pa = blk.post_attn_norm
                                zi = fused_residual_anchor_rmsnorm(zi, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                                zi = self._run_moe(
                                    blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                                    dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                                    allow_ckpt=False, record_stats=rec,
                                )
                            else:
                                xq = blk.pre_attn_norm(zi)
                                a_out = blk.attn(
                                    xq,
                                    kv_cache=l5_kv_cache,
                                    doc_id=doc_id, frame_id=frame_id,
                                    k_raw=kr_arg, v_raw=vr_arg,
                                    query_indices=None,
                                    enable_slot_compression=use_slot_comp,
                                    enable_raw_expand=use_raw_exp,
                                    raw_group_size=raw_group_size,
                                    record_stats=False,
                                    kv_grad_scale=(1.0 / float(R_max)),
                                    open_tok_override=ot_arg,
                                    dw_accums=core_slot_accums[li],
                                )
                                pa = blk.post_attn_norm
                                zi = fused_residual_anchor_rmsnorm(zi, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                                zi = self._run_moe(
                                    blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                                    dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                                    allow_ckpt=False, record_stats=rec,
                                )
                        if self.dyn_pkm is not None:
                            dz_p = fused_soft_floor_norm_nvrtc(zi, hi, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=zi.dtype)
                            zi = self._run_dynpkm(
                                zi, delta_h_feat=dz_p, stage="core", core_step_idx=_r,
                                dw_accums=core_pkm_accums, allow_ckpt=False, record_stats=rec,
                            )
                        return self._run_infiloop(zi, h_arg, D_arg, is_first=False)

                    h_act, delta_h_act, D_state, gamma_r = grad_ckpt(
                        _fixed_iter_fn,
                        h_act, delta_h_act, D_state, k_raw, v_raw, l5_open_tok,
                        use_reentrant=False,
                    )
                else:
                    if self.cfg.anchor_orth_decay > 0.0:
                        h_in = fused_anchor_orth_decay_nvrtc(e_anchor, h_act, self.cfg.anchor_orth_decay)
                    else:
                        h_in = 0.5 * (h_act + e_anchor)
                    dh_feat = fused_soft_floor_norm_nvrtc(delta_h_act, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_act.dtype)

                    z = h_in
                    eta_l4 = None
                    for li, blk in enumerate(self.core):
                        if blk.attn_kind == "kda_plus":
                            xn = blk.pre_attn_norm(z)
                            kda_acc = core_kda_accums[li]
                            attn_out, eta_t = self._run_kda(
                                blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                                dn_skip=None, c_t=None,
                                stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                lin_dw_accums=kda_acc,
                            )
                            pa = blk.post_attn_norm
                            z = fused_residual_anchor_rmsnorm(z, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                            z = self._run_moe(
                                blk, z, delta_h_feat=dh_feat, core_step_idx=r,
                                dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                            )
                            if li == len(self.core) - 2:
                                eta_l4 = eta_t
                        else:
                            if r == 0:
                                eta_full = eta_l4 if eta_l4 is not None else torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
                                l5_kv_cache = blk.attn.prepare_kv_cache(
                                    blk.pre_attn_norm(z),
                                    eta_tilde=eta_full,
                                    doc_id=doc_id, frame_id=frame_id, modality_id=modality_id,
                                    enable_slot_compression=use_slot_comp,
                                    record_stats=True,
                                    slot_bias_offset=slot_b_off,
                                    precompress=True,
                                    kv_grad_scale_ref=(1.0 / float(R_max)),
                                )

                            assert l5_kv_cache is not None
                            xq = blk.pre_attn_norm(z)
                            attn_out = blk.attn(
                                xq,
                                kv_cache=l5_kv_cache,
                                doc_id=doc_id, frame_id=frame_id,
                                k_raw=k_raw, v_raw=v_raw,
                                query_indices=None,
                                enable_slot_compression=use_slot_comp,
                                enable_raw_expand=use_raw_exp,
                                raw_group_size=raw_group_size,
                                record_stats=(r == 0),
                                kv_grad_scale=(1.0 / float(R_max)),
                                dw_accums=core_slot_accums[li],
                            )
                            pa = blk.post_attn_norm
                            z = fused_residual_anchor_rmsnorm(z, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                            z = self._run_moe(
                                blk, z, delta_h_feat=dh_feat, core_step_idx=r,
                                dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                            )

                    if self.dyn_pkm is not None:
                        dz_pkm = fused_soft_floor_norm_nvrtc(z, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                        z = self._run_dynpkm(z, delta_h_feat=dz_pkm, stage="core", core_step_idx=r, dw_accums=core_pkm_accums)

                    h_act, delta_h_act, D_state, gamma_r = self._run_infiloop(z, h_act, D_state, is_first=(r == 0))
                gamma_list.append(gamma_r.detach().mean())
                if r == 0:
                    h_loop1 = h_act

            if R_max == 1:
                ddp_zero = ddp_zero + self._dummy_tie(e_anchor, self.infi_scorer)
            h_post_core = h_act + ddp_zero
            skip_mm = torch.zeros((B, T), dtype=torch.bool, device=dev)

            with torch.no_grad():
                loop_gamma_means = torch.stack(gamma_list)
                if h_loop1 is not None and h_loop1.numel() > 0:
                    h1f = h_loop1.float()
                    hff = h_act.float()
                    loop_rel_diff = (hff - h1f).norm() / (h1f.norm() + 1e-6)
                else:
                    loop_rel_diff = e_anchor.new_zeros((), dtype=torch.float32)

                r_f = e_anchor.new_full((), float(R_max), dtype=torch.float32)
                core_rate_all = e_anchor.new_ones((), dtype=torch.float32)
                depth_mean_all = r_f if (B * T > 0) else e_anchor.new_zeros((), dtype=torch.float32)
                rate_per_mod = []
                depth_per_mod = []
                for m_idx in range(3):
                    denom = (modality_id == m_idx).float().sum()
                    num_d = denom * r_f
                    self._last_core_active_num[m_idx].copy_(denom)
                    self._last_core_active_den[m_idx].copy_(denom)
                    self._last_loop_depth_num[m_idx].copy_(num_d)
                    self._last_loop_depth_den[m_idx].copy_(denom)
                    has_m = denom > 0.0
                    rate_per_mod.append(torch.where(has_m, core_rate_all, e_anchor.new_full((), -1.0, dtype=torch.float32)))
                    depth_per_mod.append(torch.where(has_m, r_f, e_anchor.new_full((), -1.0, dtype=torch.float32)))

                self._last_loop_gate_sat_frac.zero_()
                self._last_loop_gate_ambig_frac.zero_()
                loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
                if B * T > 0:
                    loop_depth_hist[min(R_max, 8)] = 1.0
                mm_skip_cnt = torch.zeros((), dtype=torch.long, device=dev)
                mm_act_cnt = (modality_id != 0).sum()

        # 6. Coda (L6 KDA+ -> L7 slot_mha -> norm_f -> lm_head)
        # R_t == 0 的纯输入多模态块：不发 L6/L7 Query、不过 Coda FFN/MoE，仍更新 L6 状态与写入 L7 K/V 槽
        l6_blk, l7_blk = self.coda[0], self.coda[1]
        assert isinstance(l6_blk.attn, KDAPlusAttention)
        assert isinstance(l7_blk.attn, SlotElasticAttention)

        xn6 = l6_blk.pre_attn_norm(h_post_core)
        out6, eta_l6 = self._run_kda(
            l6_blk, xn6, reset_mask=reset_mask, dt_phys=dt_full, dn_skip=None,
            c_t=None, q_zero_mask=skip_mm,
        )
        # skip_mm 保留 h_post_core (即 e_t) 直通 L7 K/V，跳过 L6 输出残差与 MoE
        keep6 = (~skip_mm).unsqueeze(-1).to(dtype=h_post_core.dtype)
        h_after_l6_attn = h_post_core + keep6 * l6_blk.post_attn_norm(out6)
        mn6 = l6_blk.pre_mlp_norm(h_after_l6_attn)
        moe6_out = l6_blk.moe(mn6, delta_h_feat=None, record_stats=True)
        h_coda = h_after_l6_attn + keep6 * l6_blk.post_mlp_norm(moe6_out)

        # 如果还有更多中间 Coda 层（仅测试定制深度时触发）
        for extra_blk in self.coda[1:-1]:
            xn_e = extra_blk.pre_attn_norm(h_coda)
            if extra_blk.attn_kind == "kda_plus":
                out_e, eta_l6 = self._run_kda(extra_blk, xn_e, reset_mask=reset_mask, dt_phys=dt_full)
                h_coda = h_coda + extra_blk.post_attn_norm(out_e)
            h_coda = self._run_moe(extra_blk, h_coda, delta_h_feat=None)

        # L7 全序列写 K/V；复用单次 pre_attn_norm(h_coda)
        xn7 = l7_blk.pre_attn_norm(h_coda)
        l7_kv_cache = l7_blk.attn.prepare_kv_cache(
            xn7,
            eta_tilde=eta_l6,
            doc_id=doc_id, frame_id=frame_id, modality_id=modality_id,
            enable_slot_compression=use_slot_comp,
            record_stats=True,
            slot_bias_offset=slot_b_off,
        )
        out7 = l7_blk.attn(
            xn7,
            kv_cache=l7_kv_cache,
            doc_id=doc_id, frame_id=frame_id,
            k_raw=k_raw, v_raw=v_raw,
            query_indices=None,
            enable_slot_compression=use_slot_comp,
            enable_raw_expand=use_raw_exp,
            raw_group_size=raw_group_size,
            record_stats=True,
            kv_grad_scale=1.0,
        )
        keep7 = (~skip_mm).unsqueeze(-1).to(dtype=h_coda.dtype)
        h_coda = h_coda + keep7 * l7_blk.post_attn_norm(out7)
        mn7 = l7_blk.pre_mlp_norm(h_coda)
        moe7_out = l7_blk.moe(mn7, delta_h_feat=None, record_stats=True)
        h_coda = h_coda + keep7 * l7_blk.post_mlp_norm(moe7_out)

        out_h = self.norm_f(h_coda)

        if self.training and grad_enabled and use_slot_comp:
            if l5_kv_cache is not None:
                nf5 = (~l5_kv_cache["forced_open"]).float()
                price5 = (self.lambda_slot - l5_blk.attn.mu_slot_head).view(1, 1, self.cfg.n_head)
                slot_budget_acc = slot_budget_acc + (price5 * torch.sigmoid(l5_kv_cache["u_b"].float()) * nf5).sum()
                slot_budget_den = slot_budget_den + nf5.sum()
            nf7 = (~l7_kv_cache["forced_open"]).float()
            price7 = (self.lambda_slot - l7_blk.attn.mu_slot_head).view(1, 1, self.cfg.n_head)
            slot_budget_acc = slot_budget_acc + (price7 * torch.sigmoid(l7_kv_cache["u_b"].float()) * nf7).sum()
            slot_budget_den = slot_budget_den + nf7.sum()

        # 7. 记录全部 9 项生死监控探针（纯张量，零 .item() 同步）
        with torch.no_grad():
            head_rates = torch.stack([sm._last_head_hard_rates for sm in self._slot_modules])
            self.last_probes = {
                "slot_hard_rate_l5": l5_blk.attn._last_hard_rate.clone(),
                "slot_hard_rate_l7": l7_blk.attn._last_hard_rate.clone(),
                "slot_min_head_rate": head_rates.amin(),
                "slot_max_head_rate": head_rates.amax(),
                "slot_gate_tanh_saturation_frac": torch.stack([sm._last_tanh_sat_frac for sm in self._slot_modules]).mean(),
                "slot_gate_ambiguous_frac": torch.stack([sm._last_ambig_frac for sm in self._slot_modules]).mean(),
                "core_active_rate": core_rate_all,
                "core_active_rate_text": rate_per_mod[0],
                "core_active_rate_vis": rate_per_mod[1],
                "core_active_rate_aud": rate_per_mod[2],
                "raw_expand_ratio": torch.stack([sm._last_raw_expand_ratio for sm in self._slot_modules]).mean(),
                "g_raw_mean": torch.stack([sm._last_g_raw_mean for sm in self._slot_modules]).mean(),
                "kda_beta_e_max": torch.stack([km._last_beta_e_max for km in self._kda_modules]).amax(),
                "kda_beta_e_gt1_frac": torch.stack([km._last_beta_e_gt1_frac for km in self._kda_modules]).mean(),
                "kda_state_norm_max": torch.stack([km._last_state_norm_max for km in self._kda_modules]).amax(),
                "loop_rel_diff": loop_rel_diff,
                "loop_gamma_mean": loop_gamma_means,
                "loop_attn_qk_std": l5_blk.attn._last_qk_std.clone(),
                "slot_len_1_frac": torch.stack([sm._last_slot_len1_frac for sm in self._slot_modules]).mean(),
                "slot_len_ge2_frac": torch.stack([sm._last_slot_len_ge2_frac for sm in self._slot_modules]).mean(),
                "slot_overflow_count": torch.stack([sm._last_overflow_count for sm in self._slot_modules]).sum(),
                "mm_skip_count": mm_skip_cnt,
                "mm_active_count": mm_act_cnt,
                "vis_stem_rms": vis_rms,
                "aud_stem_rms": aud_rms,
                "loop_depth_mean": depth_mean_all,
                "loop_depth_mean_text": depth_per_mod[0],
                "loop_depth_mean_vis": depth_per_mod[1],
                "loop_depth_mean_aud": depth_per_mod[2],
                "loop_depth_hist": loop_depth_hist,
                "loop_gate_tanh_saturation_frac": self._last_loop_gate_sat_frac.clone(),
                "loop_gate_ambiguous_frac": self._last_loop_gate_ambig_frac.clone(),
                "lambda_loop": self.lambda_loop.detach().clone(),
                "lambda_slot": self.lambda_slot.detach().clone(),
                "b_loop": self.b_loop.detach().clone(),
                "b_slot_mean": torch.stack([sm.b_slot.detach().mean() for sm in self._slot_modules]).mean(),
                "mu_loop_mod_max": self.mu_loop_mod.detach().amax(),
                "mu_slot_head_max": torch.stack([sm.mu_slot_head.detach().amax() for sm in self._slot_modules]).amax(),
            }

        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight
        if targets is not None:
            can_fp8_ce = (
                self.matmul_fp8
                and out_h.is_cuda
                and out_h.dtype in (torch.bfloat16, torch.float16)
                and (int(lm_weight.size(0)) & 15) == 0
                and (int(lm_weight.size(1)) & 15) == 0
            )
            if can_fp8_ce:
                ce_loss = _ChunkedFP8CrossEntropy.apply(
                    out_h.reshape(-1, d),
                    lm_weight,
                    targets.reshape(-1),
                    int(self.ce_chunk_size),
                    grad_scale,
                )
            else:
                wte_bf16 = (
                    wte_cached
                    if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                    else (
                        _sync_bf16_tensor_shadow(self, "_wte_bf16_shadow", "_wte_bf16_ver", lm_weight, out_h.dtype, only_if_stale=True)
                        if self.cfg.tie_embeddings
                        else None
                    )
                )
                ce_loss = fused_cross_entropy_linear(
                    out_h.reshape(-1, d),
                    lm_weight,
                    targets.reshape(-1),
                    chunk_size=self.ce_chunk_size,
                    ignore_index=-100,
                    grad_scale=grad_scale,
                    weight_bf16=wte_bf16,
                )
            if self.training and grad_enabled:
                b_scale = 1.0 if grad_scale is None else float(grad_scale)
                budget_loss = out_h.new_zeros((), dtype=torch.float32)
                if use_core_skip:
                    budget_loss = budget_loss + loop_budget_acc / float(max(1, B * T))
                if use_slot_comp:
                    budget_loss = budget_loss + slot_budget_acc / slot_budget_den.clamp_min(1.0)
                loss = ce_loss + b_scale * (budget_loss - budget_loss.detach())
            else:
                loss = ce_loss
            return None, loss

        if query_last_idx is not None:
            b_idx = torch.arange(B, device=out_h.device)
            out_h = out_h[b_idx, query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        if self.cfg.tie_embeddings:
            wte_c = wte_cached if (wte_cached is not None and wte_cached.dtype == out_h.dtype) else self.wte.weight.to(dtype=out_h.dtype)
            logits = F.linear(out_h, wte_c)
        else:
            logits = self.lm_head(out_h)
        return logits, None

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
        loop_bias_offset: float = 0.0,
        slot_bias_offset: float = 0.0,
    ):
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        with self.eval_bf16_cache():
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.sequence_len:]
                logits, _ = self(
                    idx_cond,
                    loop_steps=loop_steps,
                    last_token_only=last_token_only,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                )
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
    def generate_batch(
        self,
        prompts_ids: list[list[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        device: torch.device | None = None,
        loop_bias_offset: float = 0.0,
        slot_bias_offset: float = 0.0,
    ) -> list[list[int]]:
        """右填充锁步批量解码：prompts 并行推进以将前向与内核发射开销缩小 B 倍，严格隔离填充。"""
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        B = len(prompts_ids)
        if B == 0:
            return []
        dev = device if device is not None else next(self.parameters()).device
        seq_cap = int(self.cfg.sequence_len)
        pad_id = CTRL_PAD_ID if self.cfg.vocab_size > CTRL_PAD_ID else 0
        bos_id = CTRL_BOS_ID if self.cfg.vocab_size > CTRL_BOS_ID else 0
        seqs = [list(p[-seq_cap:]) if p else [bos_id] for p in prompts_ids]
        if max_new_tokens <= 0:
            return seqs

        max_init = max(len(s) for s in seqs)
        total_cap = min(seq_cap, max_init + max_new_tokens)
        buf = torch.full((B, total_cap), pad_id, dtype=torch.long, device=dev)
        doc_buf = torch.ones((B, total_cap), dtype=torch.int32, device=dev)
        cur_lens = [len(s) for s in seqs]
        for i, s in enumerate(seqs):
            buf[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            doc_buf[i, :len(s)] = 0

        with self.eval_bf16_cache():
            for _ in range(max_new_tokens):
                # 仅在任一序列达到 sequence_len 上限时左移窗口，否则直接右填充增量推进
                for i in range(B):
                    if cur_lens[i] >= seq_cap:
                        buf[i, :-1] = buf[i, 1:].clone()
                        doc_buf[i, :-1] = doc_buf[i, 1:].clone()
                        cur_lens[i] = seq_cap - 1
                win_len = max(cur_lens)
                if win_len >= buf.size(1):
                    # 仅在起始长度+生成步超过预分配（不会发生于 total_cap<seq_cap）时扩容
                    pad_add = torch.full((B, 1), pad_id, dtype=torch.long, device=dev)
                    doc_add = torch.ones((B, 1), dtype=torch.int32, device=dev)
                    buf = torch.cat([buf, pad_add], dim=1)
                    doc_buf = torch.cat([doc_buf, doc_add], dim=1)
                idx_cond = buf[:, :win_len]
                doc_cond = doc_buf[:, :win_len]
                q_last = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=dev)

                logits, _ = self(
                    idx_cond,
                    doc_id=doc_cond,
                    loop_steps=loop_steps,
                    query_last_idx=q_last,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                )
                assert logits is not None
                logits_f = logits[:, -1, :].float()

                for i in range(B):
                    cl = cur_lens[i]
                    seq_row = idx_cond[i, :cl]
                    if repetition_penalty != 1.0:
                        GPT._apply_repetition_penalty(logits_f[i], seq_row, repetition_penalty)
                    if no_repeat_ngram_size > 0:
                        GPT._ban_repeat_ngrams(seq_row, logits_f[i], no_repeat_ngram_size)

                logits_f = logits_f / max(temperature, 1e-6)
                if top_k is not None:
                    v, _ = torch.topk(logits_f, min(top_k, logits_f.size(-1)))
                    logits_f[logits_f < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits_f, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
                next_list = next_ids.tolist()
                for i in range(B):
                    pos = cur_lens[i]
                    buf[i, pos] = next_ids[i]
                    doc_buf[i, pos] = 0
                    cur_lens[i] = pos + 1
                    seqs[i].append(int(next_list[i]))
        return seqs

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
        loop_bias_offset: float = 0.0,
        slot_bias_offset: float = 0.0,
    ) -> torch.Tensor:
        new_ids = list(self.generate_iter(
            idx, max_new_tokens,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            loop_steps=loop_steps,
            last_token_only=last_token_only,
            loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset,
        ))
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)


def build_loop_omni_v3_model(model_cfg, compute_dtype: torch.dtype | None = None) -> LoopOmniV3Model:
    """由统一配置装配并初始化 LoopOmniV3Model。"""
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    raw = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V3_PARAMS.items()
    }
    extra = getattr(model_cfg, "loop_omni_v3", None) or {}
    raw.update(extra)
    valid_names = {f.name for f in fields(LoopOmniV3Config)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    cfg = LoopOmniV3Config(
        sequence_len=model_cfg.sequence_len,
        vocab_size=model_cfg.vocab_size,
        n_embd=model_cfg.n_embd,
        n_head=model_cfg.n_head,
        head_dim=model_cfg.head_dim,
        **filtered,
    )
    model = LoopOmniV3Model(cfg, compute_dtype=compute_dtype)
    model.init_weights()
    return model
