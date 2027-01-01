# -*- coding: utf-8 -*-
"""Core normalization, linear, persistent=False BF16 shadow GEMM, FP8 CE, and Sink-SDPA primitives.

Single source of truth for cross-generation low-level NN operators:
- Linear & Norms: `Linear`, `BF16Linear`, `RMSNorm`, `AnchorRMSNorm`, `ChannelAnchorRMSNorm`
  (alias `ChannelRMSNorm`), `HeadAnchorRMSNorm`;
- BF16 weight shadows & fused stacked GEMMs: `BF16Shadow`, `_BF16ShadowLinearFn`,
  `_BF16ShadowBMMFn`, `_FusedStackedLinearFn`, `_FusedStackedLinearSplitFn`,
  `_run_bf16_linear`, `_run_stacked_linear`, `_run_stacked_linear_split`,
  `_sync_bf16_tensor_shadow`, `_sync_stacked_bf16_shadow`, `refresh_all_bf16_shadows`;
- Gradient scaling, padded FP8 linear, chunked FP8 cross-entropy & exact LSE-gated Sink SDPA:
  `_ScaleGradFn`, `_scale_grad`, `_fp8_linear_padded`, `_ChunkedFP8CrossEntropy`, `_SDPASinkFn`;
- SuperBPE-64k control token constants `CTRL_*`, `_DELTA_H_SOFT_FLOOR_SQ`, `_VALID_CKPT_MODES`.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp8 import fp8_linear

from ..kernels.fused_ops import (
    fused_anchor_rmsnorm,
    fused_head_anchor_rmsnorm,
)
from ..kernels.moe import refresh_moe_bf16_shadows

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
# 通用线性层与基础归一化家族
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


class RMSNorm(nn.Module):
    """无参数的 RMS 归一化（GPT 基线等共用）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=1e-6)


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


ChannelRMSNorm = ChannelAnchorRMSNorm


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
        pkm_specs = getattr(m, "_pkm_shadow_specs", None)
        if pkm_specs:
            for lin_name, buf_name, ver_attr in pkm_specs:
                lin = getattr(m, lin_name)
                if lin.weight.is_cuda and lin.weight.dtype != dtype:
                    _sync_bf16_tensor_shadow(m, buf_name, ver_attr, lin.weight, dtype, only_if_stale=False)
        specs = getattr(m, "_stacked_linear_specs", None)
        if specs:
            for buf_name, linears in specs:
                _sync_stacked_bf16_shadow(m, buf_name, linears, dtype, only_if_stale=False)
        if hasattr(m, "wte") and isinstance(m.wte, nn.Embedding) and m.wte.weight.is_cuda and m.wte.weight.dtype != dtype:
            _sync_bf16_tensor_shadow(m, "_wte_bf16_shadow", "_wte_bf16_ver", m.wte.weight, dtype, only_if_stale=False)


class BF16Shadow:
    """Namespace facade bundling persistent=False BF16 weight shadow synchronization utilities."""

    is_cuda_capturing = staticmethod(_is_cuda_capturing)
    sync_tensor = staticmethod(_sync_bf16_tensor_shadow)
    sync_stacked = staticmethod(_sync_stacked_bf16_shadow)
    run_linear = staticmethod(_run_bf16_linear)
    run_stacked = staticmethod(_run_stacked_linear)
    run_stacked_split = staticmethod(_run_stacked_linear_split)
    refresh_all = staticmethod(refresh_all_bf16_shadows)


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


__all__ = [
    "AnchorRMSNorm",
    "BF16Linear",
    "BF16Shadow",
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
    "ChannelRMSNorm",
    "HeadAnchorRMSNorm",
    "Linear",
    "RMSNorm",
    "_BF16ShadowBMMFn",
    "_BF16ShadowLinearFn",
    "_ChunkedFP8CrossEntropy",
    "_DELTA_H_SOFT_FLOOR_SQ",
    "_FusedStackedLinearFn",
    "_FusedStackedLinearSplitFn",
    "_HAS_FLASH_SDPA",
    "_SDPASinkFn",
    "_ScaleGradFn",
    "_V3_PKM_SHADOW_SPECS",
    "_VALID_CKPT_MODES",
    "_flash_sdpa_available",
    "_fp8_linear_padded",
    "_is_cuda_capturing",
    "_run_bf16_linear",
    "_run_stacked_linear",
    "_run_stacked_linear_split",
    "_scale_grad",
    "_sync_bf16_tensor_shadow",
    "_sync_stacked_bf16_shadow",
    "refresh_all_bf16_shadows",
]
