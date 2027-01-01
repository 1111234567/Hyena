# -*- coding: utf-8 -*-
"""Single-phase IsoExpMoE (`V3IsoExpMoE` / `IsoExpMoE`) and shared routing helpers."""
from __future__ import annotations

import inspect
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.moe import (
    ensure_moe_bf16_shadows,
    expert_counts_and_offsets,
    fused_moe_dispatch_swiglu_nvrtc,
    fused_moe_router_topk_nvrtc,
    fused_shared_swiglu_nvrtc,
)
from .norm import BF16Linear, _fp8_linear_padded

_SHARED_HAS_DW_ACCUM = "dw_accum" in inspect.signature(fused_shared_swiglu_nvrtc).parameters


def compute_moe_routing_weights(
    raw_scores: torch.Tensor,
    expert_bias: torch.Tensor,
    topk: int,
    *,
    unnorm_gate: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据 sigmoid 原始路由分与无辅损偏置计算 `(topk_idx, weights)`（支持归一化/非归一化门控）。"""
    sel_scores = raw_scores + expert_bias.unsqueeze(0)
    _, topk_idx = sel_scores.topk(topk, dim=-1)
    raw_sig = raw_scores.gather(-1, topk_idx)
    if unnorm_gate:
        return topk_idx, raw_sig
    return topk_idx, raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + eps)


def accumulate_masked_expert_counts(
    topk_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    n_routed: int,
) -> torch.Tensor:
    """按布尔有效掩码统计各路由专家的命中次数 `[n_routed]` (int64)。"""
    N, k = topk_idx.shape
    vm_exp = (
        valid_mask.detach()
        .to(device=topk_idx.device, dtype=torch.bool)
        .reshape(N, 1)
        .expand(N, k)
        .reshape(-1)
        .to(dtype=torch.long)
    )
    m_counts = torch.zeros(n_routed, dtype=torch.long, device=topk_idx.device)
    m_counts.scatter_add_(0, topk_idx.detach().reshape(-1).to(dtype=torch.long), vm_exp)
    return m_counts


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
                    m_counts = accumulate_masked_expert_counts(topk_idx, valid_mask, self.n_routed)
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
        topk_idx, weights = compute_moe_routing_weights(
            raw_scores, self.expert_bias, self.topk, unnorm_gate=self.unnorm_gate
        )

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
                    m_counts = accumulate_masked_expert_counts(topk_idx, valid_mask, self.n_routed)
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


IsoExpMoE = V3IsoExpMoE

__all__ = [
    "IsoExpMoE",
    "V3IsoExpMoE",
    "_SHARED_HAS_DW_ACCUM",
    "accumulate_masked_expert_counts",
    "compute_moe_routing_weights",
]
