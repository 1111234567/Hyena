# -*- coding: utf-8 -*-
"""KDA+ v4 sequence mixer (`KDAPlusAttentionV4`), fused input projection, and carry/dwconv helpers.

Aligned with Kimi Linear KDA:
- Decay gate `-exp(a_log) * softplus(w_a2(w_a1 x) + a_bias)` (no intermediate SiLU, no span cap);
- `dn_extra = (dn_skip - 1).clamp_min(0)` applies extra decay only on Core skip gaps;
- `c_t` ghost-probe isolation (`c_t == 0 => S_t == S_{t-1}`);
- Coupled `beta = sigmoid(w_beta(x)) in (0, 1)` preserving Delta-Rule fixed point;
- Zero-sync cross-microbatch `kda_carry_state` extract/mask helpers.
"""
from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import kda_plus as kda4
from ..kernels.fused_ops import (
    fused_head_anchor_rmsnorm,
    fused_kda_gate_prep_v4,
)
from .norm import (
    BF16Linear,
    HeadAnchorRMSNorm,
    _run_bf16_linear,
    _run_stacked_linear_split,
    _sync_bf16_tensor_shadow,
    _sync_stacked_bf16_shadow,
)


# ---------------------------------------------------------------------------
# NVRTC KDA+ v4 kernel dispatch & zero-sync carry helpers
# ---------------------------------------------------------------------------

def _run_kda_v4_dwconv_l2norm(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor,
    *,
    q_zero_mask: torch.Tensor | None = None,
    m_fwd_mask: torch.Tensor | None = None,
    H: int = 8,
    dh: int = 64,
    dwconv_state: torch.Tensor | None = None,
    return_final_conv_state: bool = False,
):
    if qkv_proj.is_cuda and kda4.kda_plus_v4_available():
        fn = kda4.fused_kda_qkv_dwconv_l2norm_v4
    else:
        fn = kda4.fused_kda_qkv_dwconv_l2norm_v4_eager
    return fn(
        qkv_proj, q_conv, k_conv, v_conv, reset_mask,
        q_zero_mask=q_zero_mask,
        m_fwd_mask=m_fwd_mask,
        H=H,
        dh=dh,
        dwconv_state=dwconv_state,
        return_final_conv_state=return_final_conv_state,
    )


def _run_kda_v4_wy(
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
    if q.is_cuda and kda4.kda_plus_v4_available():
        fn = kda4.kda_plus_chunk_wy_v4_nvrtc
    else:
        fn = kda4.kda_plus_chunk_wy_v4_eager
    kwargs: dict[str, Any] = {
        "reset_mask": reset_mask,
        "initial_state": initial_state,
        "return_final_state": return_final_state,
        "detach_final_state": detach_final_state,
    }
    if "chunk_size" in inspect.signature(fn).parameters:
        kwargs["chunk_size"] = chunk_size
    return fn(q, k, v, log_alpha, beta_e, beta_w, **kwargs)


def _extract_kda_carry_entry(
    carry_state: dict[str, Any] | None,
    layer_key: str,
    layer_idx: int,
    loop_r: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """从 kda_carry_state 按层名（含 `core.{li}.r{r}` 或 `loops`）或层下标读取 `(S, dwconv_state)`。"""
    if not carry_state:
        return None, None
    flat_r_key = f"{layer_key}.r{loop_r}"
    if flat_r_key in carry_state:
        entry_r = carry_state[flat_r_key]
        if isinstance(entry_r, dict):
            return entry_r.get("S"), entry_r.get("dwconv", entry_r.get("dwconv_state"))
        if isinstance(entry_r, (tuple, list)) and len(entry_r) >= 2:
            return entry_r[0], entry_r[1]
    entry = carry_state.get(layer_key)
    if entry is None and layer_idx in carry_state:
        entry = carry_state[layer_idx]
    if entry is None:
        return None, None
    if isinstance(entry, dict):
        if "loops" in entry and isinstance(entry["loops"], dict):
            loop_entry = entry["loops"].get(loop_r)
            if loop_entry is not None:
                if isinstance(loop_entry, dict):
                    return loop_entry.get("S"), loop_entry.get("dwconv", loop_entry.get("dwconv_state"))
                if isinstance(loop_entry, (tuple, list)) and len(loop_entry) >= 2:
                    return loop_entry[0], loop_entry[1]
            if loop_r > 0:
                return None, None
        return entry.get("S"), entry.get("dwconv", entry.get("dwconv_state"))
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        if loop_r > 0:
            return None, None
        return entry[0], entry[1]
    return None, None


def _mask_kda_carry_pair(
    init_s: torch.Tensor | None,
    init_dw: torch.Tensor | None,
    carry_bool: torch.Tensor | None,
    *,
    B: int,
    device: torch.device,
    conv_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """按 `[B]` bool 掩码零同步清零非延续行的 KDA+ 状态（严禁 `.item()` 触发 CPU-GPU 同步）。"""
    s_out: torch.Tensor | None = None
    dw_out: torch.Tensor | None = None
    if init_s is not None:
        if int(init_s.size(0)) != B:
            raise ValueError(f"kda_carry_state S batch 维 {int(init_s.size(0))} != 输入 batch {B}")
        s_t = init_s.detach().to(device=device, dtype=torch.float32)
        if carry_bool is not None:
            s_out = torch.where(carry_bool.view(B, 1, 1, 1), s_t, s_t.new_zeros(()))
        else:
            s_out = s_t
    if init_dw is not None:
        if int(init_dw.size(0)) != B:
            raise ValueError(f"kda_carry_state dwconv batch 维 {int(init_dw.size(0))} != 输入 batch {B}")
        dw_t = init_dw.detach().to(device=device, dtype=conv_dtype)
        if carry_bool is not None:
            dw_out = torch.where(carry_bool.view(B, 1, 1), dw_t, dw_t.new_zeros(()))
        else:
            dw_out = dw_t
    return s_out, dw_out


# ---------------------------------------------------------------------------
# KDA+ v4 init helpers & fused input projection
# ---------------------------------------------------------------------------

def _kda_v4_init_a_log(
    n_head: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """正版 Kimi Linear KDA 的 head 级时间尺度倍乘因子 a_log：exp(a_log) 均匀覆盖 [1, 16]。"""
    return torch.linspace(0.0, math.log(16.0), int(n_head), dtype=dtype, device=device)


def _kda_v4_init_dt_bias(
    n_head: int,
    head_dim: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """正版 Kimi Linear KDA / FLA 的通道 dt_bias：inv_softplus(LogSpace(0.001, 0.1, dh))。

    与 exp(a_log) ∈ [1, 16] 组合后第 0 步半衰期平滑覆盖 0.43 ~ 693 词，且无跨度硬上限。
    """
    dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), int(head_dim), dtype=torch.float32, device=device))
    inv_sp = dt + torch.log(-torch.expm1(-dt))
    return inv_sp.repeat(int(n_head)).to(dtype=dtype)


class _FusedKDAInProjV4Fn(torch.autograd.Function):
    """KDA+ v4 零拷贝输入投影：qkv (3d 连续) + gate (w_a1, w_beta, wg1 -> 2*r_g + H)。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv_bf16: torch.Tensor,
        w_gate_bf16: torch.Tensor,
        b_beta_bf16: torch.Tensor | None,
        r_g: int,
        H: int,
        d: int,
        dw_accum: dict[str, Any] | None,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        w_a1: torch.Tensor,
        w_beta: torch.Tensor,
        wg1: torch.Tensor,
        b_beta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        qkv_2d = F.linear(x_2d, w_qkv_bf16)
        g_2d = F.linear(x_2d, w_gate_bf16)
        if b_beta_bf16 is not None:
            g_2d[:, r_g:r_g + H].add_(b_beta_bf16)
        ctx.save_for_backward(x_2d, w_qkv_bf16, w_gate_bf16)
        ctx.meta = (
            orig_shape, int(r_g), int(H), int(d),
            tuple(t.dtype for t in (wq, wk, wv, w_a1, w_beta, wg1)),
            (None if b_beta is None else b_beta.dtype),
        )
        ctx.dw_accum = dw_accum
        qkv = qkv_2d.view(*orig_shape[:-1], 3 * d)
        a1, beta_l, g1 = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split((r_g, H, r_g), dim=-1)
        return qkv, a1, beta_l, g1

    @staticmethod
    def backward(ctx, dqkv, da1, dbeta, dg1):
        x_2d, w_qkv_bf16, w_gate_bf16 = ctx.saved_tensors
        orig_shape, r_g, H, d, w_dtypes, b_beta_dt = ctx.meta
        dw_accum = ctx.dw_accum
        N = x_2d.size(0)
        g_out = 2 * r_g + H
        g_splits = (r_g, H, r_g)
        g_grads = (da1, dbeta, dg1)

        if dqkv is None and all(g is None for g in g_grads):
            return (None,) * 15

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

        w_needs = ctx.needs_input_grad[8:14]
        need_any_qkv = any(w_needs[:3]) and dqkv_2d is not None
        need_any_gate = any(w_needs[3:]) and dg_2d is not None
        need_all_w = all(w_needs)
        need_bb = (b_beta_dt is not None and ctx.needs_input_grad[14] and dg_2d is not None)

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
            db_b = dw_accum.get("db_beta")
            if need_bb:
                bi = dg_2d[:, r_g:r_g + H].float().sum(dim=0)
                if db_b is None:
                    db_b = bi
                else:
                    db_b.add_(bi)
            if rem > 0:
                dw_accum["dw_qkv"] = dw_q_f32
                dw_accum["dw_gate"] = dw_g_f32
                dw_accum["db_beta"] = db_b
                return (dx, *([None] * 14))
            dw_accum["dw_qkv"] = None
            dw_accum["dw_gate"] = None
            dw_accum["db_beta"] = None
            dw_accum["dw"] = None
            g_q = [dw_q_f32[i * d:(i + 1) * d] for i in range(3)]
            g_g = [dw_g_f32[:r_g], dw_g_f32[r_g:r_g + H], dw_g_f32[r_g + H:]]
            all_gw = [
                (gw if gw.dtype == dt else gw.to(dtype=dt))
                for gw, dt in zip(g_q + g_g, w_dtypes)
            ]
            g_bb = (db_b if db_b.dtype == b_beta_dt else db_b.to(dtype=b_beta_dt)) if (need_bb and db_b is not None) else None
            return (dx, None, None, None, None, None, None, None, *all_gw, g_bb)

        g_q_out: list[torch.Tensor | None] = [None, None, None]
        if need_any_qkv:
            dw_q = dqkv_2d.t() @ x_2d
            for i in range(3):
                if w_needs[i]:
                    sl = dw_q[i * d:(i + 1) * d]
                    g_q_out[i] = sl if sl.dtype == w_dtypes[i] else sl.to(dtype=w_dtypes[i])

        g_g_out: list[torch.Tensor | None] = [None, None, None]
        if need_any_gate:
            dw_g = dg_2d.t() @ x_2d
            offs = ((0, r_g), (r_g, r_g + H), (r_g + H, 2 * r_g + H))
            for i, (s0, s1) in enumerate(offs):
                if w_needs[3 + i]:
                    sl = dw_g[s0:s1]
                    g_g_out[i] = sl if sl.dtype == w_dtypes[3 + i] else sl.to(dtype=w_dtypes[3 + i])

        g_bb = None
        if need_bb:
            db_b = dg_2d[:, r_g:r_g + H].float().sum(dim=0)
            g_bb = db_b if db_b.dtype == b_beta_dt else db_b.to(dtype=b_beta_dt)

        return (dx, None, None, None, None, None, None, None, *g_q_out, *g_g_out, g_bb)


# ---------------------------------------------------------------------------
# KDAPlusAttentionV4
# ---------------------------------------------------------------------------

class KDAPlusAttentionV4(nn.Module):
    """KDA+ v0.4.0（对齐正版 Kimi Linear KDA）：
    - 正版 `-exp(a_log) * softplus(w_a2(w_a1 x) + a_bias)` 衰减门控（无中间 SiLU，无跨度上限）；
    - `dn_extra = (dn_skip - 1).clamp_min(0)` 仅在 Core 跳核真跳步时扣额外衰减（连续词严格 0 扣血）；
    - `c_t` 全门控隔离 `explore_0 / probe_skip` 幽灵探针词，保证 `c_t == 0 => S_t == S_{t-1}`；
    - 耦合 `beta = sigmoid(w_beta(x)) ∈ (0, 1)` 保持 Delta-Rule 不动点 `(1-β)v_hat + βv = v`。
    """

    def __init__(
        self,
        cfg: Any = None,
        *,
        d_model: int | None = None,
        n_head: int | None = None,
        head_dim: int | None = None,
        kda_rank: int | None = None,
    ):
        super().__init__()
        d = int(cfg.n_embd if d_model is None else d_model)
        H = int(cfg.n_head if n_head is None else n_head)
        dh = int(cfg.head_dim if head_dim is None else head_dim)
        r_g = int(cfg.kda_rank if kda_rank is None else kda_rank)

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
        self.a_log = nn.Parameter(_kda_v4_init_a_log(H, dtype=torch.float32))
        self.a_bias = nn.Parameter(_kda_v4_init_dt_bias(H, dh, dtype=torch.float32))

        self.wg1 = BF16Linear(d, r_g, bias=False)
        self.wg2 = BF16Linear(r_g, d, bias=False)

        self.w_beta = BF16Linear(d, H, bias=True)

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
        self._stk_gate_linears = (self.w_a1, self.w_beta, self.wg1)
        self._stk_in_linears = (self.wq, self.wk, self.wv, self.w_a1, self.w_beta, self.wg1)
        self._stacked_linear_specs = (
            ("_stk_in_bf16", self._stk_qkv_linears),
            ("_stk_gate_bf16", self._stk_gate_linears),
        )

    def _in_proj(
        self,
        x: torch.Tensor,
        stk_dw_accum: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d, H, r_g = self.d_model, self.n_head, self.kda_rank
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            w_qkv = _sync_stacked_bf16_shadow(self, "_stk_in_bf16", self._stk_qkv_linears, x.dtype, only_if_stale=True)
            w_gate = _sync_stacked_bf16_shadow(self, "_stk_gate_bf16", self._stk_gate_linears, x.dtype, only_if_stale=True)
            if w_qkv is not None and w_gate is not None:
                b_beta = (
                    self.w_beta.bias
                    if (self.w_beta.bias is None or self.w_beta.bias.dtype == x.dtype)
                    else _sync_bf16_tensor_shadow(
                        self.w_beta, "_b_bf16_shadow", "_b_bf16_ver", self.w_beta.bias, x.dtype, only_if_stale=True
                    )
                )
                if not torch.is_grad_enabled():
                    orig_shape = x.shape
                    x_2d = x.reshape(-1, orig_shape[-1])
                    qkv_proj = F.linear(x_2d, w_qkv).view(*orig_shape[:-1], 3 * d)
                    g_2d = F.linear(x_2d, w_gate)
                    if b_beta is not None:
                        g_2d[:, r_g:r_g + H].add_(b_beta)
                    a1_out, beta_logits, g1_out = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split(
                        (r_g, H, r_g), dim=-1
                    )
                    return qkv_proj, a1_out, beta_logits, g1_out
                return _FusedKDAInProjV4Fn.apply(
                    x, w_qkv, w_gate, b_beta, r_g, H, d, stk_dw_accum,
                    self.wq.weight, self.wk.weight, self.wv.weight,
                    self.w_a1.weight, self.w_beta.weight, self.wg1.weight,
                    self.w_beta.bias,
                )
        return _run_stacked_linear_split(
            self, "_stk_in_bf16_fb", self._stk_in_linears, x, (3 * d, r_g, H, r_g), dw_accum=stk_dw_accum
        )

    @staticmethod
    @torch.no_grad()
    def _extract_valid_dwconv_state(
        qkv_proj: torch.Tensor,
        dwconv_state: torch.Tensor | None,
        reset_mask: torch.Tensor,
        m_fwd_mask: torch.Tensor | None,
        valid_lens: torch.Tensor,
    ) -> torch.Tensor:
        """零 `.item()` 同步从变长压实序列 `[B, T, 3D]` 精准提取各行末尾 `valid_lens[b]` 处的 3-tap 卷积尾态。"""
        B, T, three_d = qkv_proj.shape
        dev = qkv_proj.device
        io_dt = qkv_proj.dtype
        L = valid_lens.to(device=dev, dtype=torch.int64).clamp(0, T)  # [B]
        qkv_d = qkv_proj.detach()
        if m_fwd_mask is not None:
            mf = (m_fwd_mask.detach() > 0.5) if m_fwd_mask.is_floating_point() else m_fwd_mask.detach().to(torch.bool)
        else:
            mf = None
        init_st = (
            dwconv_state.detach().to(device=dev, dtype=io_dt)
            if dwconv_state is not None
            else torch.zeros((B, three_d, 3), dtype=io_dt, device=dev)
        )
        r_b = reset_mask.detach().to(device=dev, dtype=torch.bool)
        b_idx = torch.arange(B, device=dev, dtype=torch.int64)

        taps: list[torch.Tensor] = []
        for offset in (-3, -2, -1):
            pos = L + offset  # [B] in [-3 .. T-1]
            from_seq = pos >= 0
            if T > 0:
                p_safe = pos.clamp(0, T - 1)
                seq_val = qkv_d[b_idx, p_safe]  # [B, 3D]
                if mf is not None:
                    seq_val = torch.where(mf[b_idx, p_safe].unsqueeze(-1), seq_val, seq_val.new_zeros(()))
            else:
                seq_val = torch.zeros((B, three_d), dtype=io_dt, device=dev)
            init_idx = (pos + 3).clamp(0, 2)
            init_val = init_st[b_idx, :, init_idx]  # [B, 3D]
            taps.append(torch.where(from_seq.unsqueeze(-1), seq_val, init_val))

        if T > 0:
            r_last1 = torch.where(L >= 1, r_b[b_idx, (L - 1).clamp(0, T - 1)], torch.zeros((B,), dtype=torch.bool, device=dev))
            r_last2 = torch.where(L >= 2, r_b[b_idx, (L - 2).clamp(0, T - 1)], torch.zeros((B,), dtype=torch.bool, device=dev))
        else:
            r_last1 = torch.zeros((B,), dtype=torch.bool, device=dev)
            r_last2 = torch.zeros((B,), dtype=torch.bool, device=dev)
        s0 = torch.where(((~r_last1) & (~r_last2)).unsqueeze(-1), taps[0], taps[0].new_zeros(()))
        s1 = torch.where((~r_last1).unsqueeze(-1), taps[1], taps[1].new_zeros(()))
        s2 = taps[2]
        return torch.stack([s0, s1, s2], dim=-1).to(dtype=io_dt).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_phys: torch.Tensor | None = None,
        dn_skip: torch.Tensor | None = None,
        c_t: torch.Tensor | None = None,
        m_fwd_mask: torch.Tensor | None = None,
        q_zero_mask: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        dwconv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        return_final_conv_state: bool = False,
        detach_final_state: bool = False,
        record_stats: bool = True,
        stk_dw_accum: dict[str, Any] | None = None,
        lin_dw_accums: dict[str, dict[str, Any]] | None = None,
        valid_lens: torch.Tensor | None = None,
    ):
        B, T, _ = x.shape
        H, dh = self.n_head, self.head_dim

        qkv_proj, a1_out, beta_logits, g1_out = self._in_proj(x, stk_dw_accum=stk_dw_accum)
        want_kernel_conv_state = bool(return_final_conv_state and (valid_lens is None))
        dw_res = _run_kda_v4_dwconv_l2norm(
            qkv_proj, self.q_conv, self.k_conv, self.v_conv, reset_mask,
            q_zero_mask=q_zero_mask,
            m_fwd_mask=m_fwd_mask,
            H=H,
            dh=dh,
            dwconv_state=dwconv_state,
            return_final_conv_state=want_kernel_conv_state,
        )
        if want_kernel_conv_state:
            q_normed, k_normed, v_4d, final_conv_state = dw_res
            if detach_final_state and final_conv_state is not None:
                final_conv_state = final_conv_state.detach()
        else:
            q_normed, k_normed, v_4d = dw_res
            if return_final_conv_state and valid_lens is not None:
                final_conv_state = self._extract_valid_dwconv_state(
                    qkv_proj, dwconv_state, reset_mask, m_fwd_mask, valid_lens
                )
            else:
                final_conv_state = None

        # 正版 Kimi Linear KDA：纯线性低秩投影 w_a2(w_a1(x))（无中间 SiLU）
        a_logits = _run_bf16_linear(
            self.w_a2, a1_out,
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("w_a2")),
        )
        log_alpha, beta = fused_kda_gate_prep_v4(
            a_logits, beta_logits,
            self.a_log, self.a_bias, self.w_dt, self.dt_scale, self.w_n,
            dt_phys, dn_skip, c_t, H, dh,
        )

        # T=1 无梯度流式极速递推（代数严格逐位等价于 kda_plus_chunk_wy_v4_eager(L=1)）
        if T == 1 and (not torch.is_grad_enabled()):
            S = (
                initial_state.float()
                if initial_state is not None
                else torch.zeros((B, H, dh, dh), dtype=torch.float32, device=x.device)
            )
            rst = reset_mask[:, 0].to(torch.bool)
            keep = (~rst).to(torch.float32)[:, None, None, None]
            la0 = log_alpha[:, 0].float()
            alpha_dec = torch.where(rst[:, None, None], torch.ones_like(la0), torch.exp(la0))
            S_dec = keep * alpha_dec.unsqueeze(-1) * S
            qf = q_normed[:, 0].float()
            kf = k_normed[:, 0].float()
            vf = v_4d[:, 0].float()
            bf = beta[:, 0].float()
            v_hat = torch.einsum("bhd,bhdf->bhf", kf, S_dec)
            u = bf.unsqueeze(-1) * (vf - v_hat)
            S_new = S_dec + torch.einsum("bhd,bhf->bhdf", kf, u)
            y0 = torch.einsum("bhd,bhdf->bhf", qf, S_new)
            rec_out = y0.unsqueeze(1).to(dtype=v_4d.dtype)
            num = torch.linalg.vector_norm(vf - v_hat, dim=-1)
            den = torch.linalg.vector_norm(vf, dim=-1) + torch.linalg.vector_norm(v_hat, dim=-1) + 1e-6
            eta_tilde = (num / den).clamp(0.0, 1.0).unsqueeze(1)
            final_state = S_new.detach() if return_final_state else None
        else:
            rec_out, eta_tilde, final_state = _run_kda_v4_wy(
                q_normed, k_normed, v_4d,
                log_alpha, beta, beta,
                reset_mask,
                initial_state=initial_state,
                return_final_state=return_final_state,
                detach_final_state=detach_final_state,
            )

        if record_stats:
            with torch.no_grad():
                self._last_beta_e_max.copy_(
                    beta.detach().amax() if beta.numel() > 0 else self._last_beta_e_max.new_zeros(())
                )
                self._last_beta_e_gt1_frac.copy_(
                    (beta.detach() > 1.0).float().mean()
                    if beta.numel() > 0
                    else self._last_beta_e_gt1_frac.new_zeros(())
                )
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
        if return_final_conv_state:
            return out, eta_tilde, final_state, final_conv_state
        return out, eta_tilde, final_state


KDAPlusAttention = KDAPlusAttentionV4

__all__ = [
    "KDAPlusAttention",
    "KDAPlusAttentionV4",
    "_FusedKDAInProjV4Fn",
    "_extract_kda_carry_entry",
    "_kda_v4_init_a_log",
    "_kda_v4_init_dt_bias",
    "_mask_kda_carry_pair",
    "_run_kda_v4_dwconv_l2norm",
    "_run_kda_v4_wy",
]
