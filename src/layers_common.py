# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 与旧代架构共用基础原语单一真源（零 legacy 依赖）。

集中承载所有跨代复用的基础构件：
- 线性层与解码采样辅助：`Linear`、`_apply_repetition_penalty`、`_ban_repeat_ngrams`；
- 锚定归一化家族：`AnchorRMSNorm`、`ChannelAnchorRMSNorm`、`HeadAnchorRMSNorm`；
- persistent=False BF16 权重影子与合并大 GEMM 机制：`BF16Linear`、`_BF16ShadowLinearFn`、
  `_BF16ShadowBMMFn`、`_run_bf16_linear`、`_FusedStackedLinearFn`、`_run_stacked_linear`、
  `_FusedStackedLinearSplitFn`、`_run_stacked_linear_split`、`refresh_all_bf16_shadows`；
- 梯度缩放与分块 FP8 交叉熵：`_ScaleGradFn`、`_scale_grad`、`_fp8_linear_padded`、`_ChunkedFP8CrossEntropy`；
- 带可学习 `sink_sigma` 的精确 LSE 门控 SDPA：` _SDPASinkFn`；
- 原生视听卷积前端：`VisionConvStem`、`AudioConvStem`；
- 稀疏路由模块：`V3IsoExpMoE`、`DynPKM`、`V3DynPKM`（本模块持有 `pkm_score_route_2level_nvrtc`
  绑定供 `src/sleep_v4.py` 冻结路由掩码时原位 patch）；
- SuperBPE-64k 控制槽常量 `CTRL_*`、`_DELTA_H_SOFT_FLOOR_SQ` 与 `_VALID_CKPT_MODES`。
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fp8 import fp8_linear
from .fused_ops_nvrtc import (
    fused_anchor_rmsnorm,
    fused_head_anchor_rmsnorm,
)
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

# 跨内核能力探测与可 patch 入口（`src/sleep_v4.py` 直接 patch 本模块的 `pkm_score_route_2level_nvrtc`）
_SHARED_HAS_DW_ACCUM = "dw_accum" in inspect.signature(fused_shared_swiglu_nvrtc).parameters
_PKM_PREP_HAS_RETURN_H_NORM = "return_h_norm" in inspect.signature(pkm_prep_input_nvrtc).parameters
try:
    from .pkm_nvrtc import pkm_score_route_2level_nvrtc
except ImportError:
    pkm_score_route_2level_nvrtc = None  # type: ignore[assignment]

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
# 通用线性层与采样解码辅助
# ---------------------------------------------------------------------------

class Linear(nn.Linear):
    """前向时把权重转到输入 dtype（权重保持 fp32 供优化器使用）。

    use_fp8 为实验开关（默认关）：开时矩阵乘走 8 位精度（见 fp8 模块），
    由 enable_matmul_fp8() 在装配期设置。
    """

    use_fp8 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            return fp8_linear(x, self.weight)
        return F.linear(x, self.weight.to(dtype=x.dtype))


def _apply_repetition_penalty(
    logits_row: torch.Tensor,
    seq_row: torch.Tensor,
    penalty: float,
) -> None:
    """对已出现的 token 施加重复惩罚（HF 语义：正 logit 除以 penalty，负 logit 乘以 penalty）。

    原地修改 logits_row。penalty=1.0 时不调用（无变化）。
    """
    seen = torch.unique(seq_row)
    vals = logits_row[seen]
    logits_row[seen] = torch.where(vals > 0, vals / penalty, vals * penalty)


def _ban_repeat_ngrams(
    seq_row: torch.Tensor,
    logits_row: torch.Tensor,
    n: int,
) -> None:
    """禁止生成会造成长度 n 的 n-gram 重复的 token（原地改 logits）。

    n=1 即禁止任何重复 token（很激进，只用于诊断）；n>=2 时只禁「当前末尾
    (n-1)-gram 曾经出现过」对应的下一个 token。
    """
    seq = seq_row.tolist()
    if n <= 1:
        for t in set(seq):
            logits_row[t] = float("-inf")
        return
    if len(seq) < n:
        return
    prefix = tuple(seq[-(n - 1):])
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            logits_row[seq[i + n - 1]] = float("-inf")


# ---------------------------------------------------------------------------
# 锚定中心 RMSNorm 家族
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


# ---------------------------------------------------------------------------
# persistent=False BF16 权重影子、合并大 GEMM 与影子刷新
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
        q_raw_proj = getattr(m, "q_raw_proj", None)
        if isinstance(q_raw_proj, torch.Tensor) and q_raw_proj.is_cuda and q_raw_proj.dtype != dtype:
            _sync_bf16_tensor_shadow(m, "_q_raw_proj_bf16", "_q_raw_proj_bf16_ver", q_raw_proj, dtype, only_if_stale=False)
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


# ---------------------------------------------------------------------------
# 梯度缩放、选择性 FP8 线性与分块 FP8 交叉熵
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# LSE 门控 Sink SDPA
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 原生视听卷积前端（1,070,048 + 980,224 = 2,050,272 参数）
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
# MoE：单相 IsoExpMoE（支持 64×256 top-4 与选择性 FP8 对齐填充）
# ---------------------------------------------------------------------------

class V3IsoExpMoE(nn.Module):
    """v0.3.0 / v0.4.0 单相 IsoExpMoE（保持与 v0.2.1 一致的属性命名供 optim.py 与 BF16 影子刷新复用）。"""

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
# 全局共享动态 Product-Key 记忆库（DynPKM 基类 + V3DynPKM BF16 影子极速子类）
# ---------------------------------------------------------------------------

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


class V3DynPKM(DynPKM):
    """v0.3.0 / v0.4.0 极速 DynPKM 子类：BF16 影子权重 + dw_accum + return_h_norm + BF16 TC 两级路由。"""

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


__all__ = [
    "AnchorRMSNorm",
    "AudioConvStem",
    "BF16Linear",
    "CTRL_AUDIO_E_ID",
    "CTRL_AUDIO_S_ID",
    "CTRL_BOS_ID",
    "CTRL_EOS_ID",
    "CTRL_FRAME_E_ID",
    "CTRL_FRAME_S_ID",
    "CTRL_IM_END_ID",
    "CTRL_IM_START_ID",
    "CTRL_PAD_ID",
    "CTRL_VID_E_ID",
    "CTRL_VID_S_ID",
    "ChannelAnchorRMSNorm",
    "DynPKM",
    "HeadAnchorRMSNorm",
    "Linear",
    "V3DynPKM",
    "V3IsoExpMoE",
    "VisionConvStem",
    "_BF16ShadowBMMFn",
    "_BF16ShadowLinearFn",
    "_ChunkedFP8CrossEntropy",
    "_DELTA_H_SOFT_FLOOR_SQ",
    "_FusedStackedLinearFn",
    "_FusedStackedLinearSplitFn",
    "_HAS_FLASH_SDPA",
    "_PKM_PREP_HAS_RETURN_H_NORM",
    "_SDPASinkFn",
    "_SHARED_HAS_DW_ACCUM",
    "_ScaleGradFn",
    "_V3_PKM_SHADOW_SPECS",
    "_VALID_CKPT_MODES",
    "_apply_repetition_penalty",
    "_ban_repeat_ngrams",
    "_flash_sdpa_available",
    "_fp8_linear_padded",
    "_is_cuda_capturing",
    "_run_bf16_linear",
    "_run_stacked_linear",
    "_run_stacked_linear_split",
    "_scale_grad",
    "_sync_bf16_tensor_shadow",
    "_sync_stacked_bf16_shadow",
    "pkm_score_route_2level_nvrtc",
    "refresh_all_bf16_shadows",
]
