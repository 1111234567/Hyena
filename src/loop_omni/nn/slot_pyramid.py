# -*- coding: utf-8 -*-
"""3-tier geometric Slot Pyramid Attention (`_HeadPyramidBuf`, `SlotPyramidState`, `SlotPyramidAttentionV4`).

Implements step-variance geometric L1 slot cohesion, L2 adaptive page cohesion + GaussMax,
exact VOI cold->hot bandwidth gating, and L0 shared raw MQA micro-attention.

All kernel dispatches resolve functions through the `src.loop_omni.kernels.slot_mha`
module object so runtime mask freezing (`nn/sleep.py`) and test monkeypatches on
`src.slot_mha_v4_nvrtc` propagate seamlessly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels import slot_mha as slot4
from .norm import (
    AnchorRMSNorm,
    BF16Linear,
    HeadAnchorRMSNorm,
    _BF16ShadowBMMFn,
    _run_bf16_linear,
    _run_stacked_linear_split,
    _scale_grad,
    _sync_bf16_tensor_shadow,
)


# ---------------------------------------------------------------------------
# NVRTC slot_mha v4 dynamic dispatch helpers
# ---------------------------------------------------------------------------

_FN_SUPPORTS_ACTIVE_MASK: dict[Any, bool] = {}


def _supports_active_mask(fn: Any) -> bool:
    res = _FN_SUPPORTS_ACTIVE_MASK.get(fn)
    if res is None:
        res = "active_mask" in inspect.signature(fn).parameters
        _FN_SUPPORTS_ACTIVE_MASK[fn] = res
    return res


def _run_slot_v4_compress_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    *,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 4.0,
) -> dict[str, Any]:
    return slot4.slot_compress_kv_v4(
        k, v, u_b, w_raw, forced_open, rand_open, doc_id,
        frame_id=None, m_max=m_max, s_cap_ratio=s_cap_ratio,
    )


def _run_slot_v4_attend_cached(
    q: torch.Tensor,
    compressed: dict[str, Any],
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    return slot4.slot_attend_cached_v4(
        q, compressed, doc_id, sink_sigma, ssmax_gamma,
        frame_id=None,
        query_indices=query_indices,
        expand_beta0=expand_beta0,
        expand_beta1=expand_beta1,
        top_k=top_k,
    )


def _run_slot_v4_compress_and_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 4.0,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    return slot4.slot_compress_and_attn_v4(
        q, k, v, u_b, w_raw, forced_open, rand_open,
        doc_id, sink_sigma, ssmax_gamma,
        frame_id=None,
        query_indices=query_indices,
        m_max=m_max,
        s_cap_ratio=s_cap_ratio,
        expand_beta0=expand_beta0,
        expand_beta1=expand_beta1,
        top_k=top_k,
    )


def _run_raw_v4_micro_attn(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    theta_raw: torch.Tensor,
    *,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 96,
    group_size: int = 10,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    use_cuda = bool(q_raw.is_cuda and slot4.slot_mha_v4_available())
    fn = slot4.raw_mqa_micro_attn_v4 if use_cuda else slot4.raw_mqa_micro_attn_v4_eager
    if active_mask is not None:
        if _supports_active_mask(fn):
            return fn(
                q_raw, k_raw, v_raw,
                top_slot_starts, top_slot_lens, top_slot_alpha,
                query_pos, doc_id, theta_raw,
                frame_id=None,
                lambda_route=lambda_route,
                max_raw_tokens=max_raw_tokens,
                group_size=group_size,
                active_mask=active_mask,
            )
        base_fn = slot4.raw_mqa_micro_attn if use_cuda else slot4.raw_mqa_micro_attn_eager
        if _supports_active_mask(base_fn):
            frm = torch.full_like(doc_id, -1, dtype=torch.int32)
            return base_fn(
                q_raw, k_raw, v_raw,
                top_slot_starts, top_slot_lens, top_slot_alpha,
                query_pos, doc_id, frm, theta_raw,
                lambda_route=float(lambda_route),
                max_raw_tokens=int(max_raw_tokens),
                group_size=int(group_size),
                active_mask=active_mask,
            )
    return fn(
        q_raw, k_raw, v_raw,
        top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, theta_raw,
        frame_id=None,
        lambda_route=lambda_route,
        max_raw_tokens=max_raw_tokens,
        group_size=group_size,
    )


# ---------------------------------------------------------------------------
# Incremental streaming L1/L2 geometric pyramid state
# ---------------------------------------------------------------------------

@dataclass
class _HeadPyramidBuf:
    """单 (batch, head) 的增量 L1/L2 几何凝聚金字塔流式缓冲（用于严格等价的 T=1 增量解码）。"""
    # L1 闭合槽列表
    slot_k: list[torch.Tensor] = field(default_factory=list)
    slot_v: list[torch.Tensor] = field(default_factory=list)
    slot_m: list[float] = field(default_factory=list)
    slot_start: list[int] = field(default_factory=list)
    slot_len: list[int] = field(default_factory=list)
    slot_doc: list[int] = field(default_factory=list)
    slot_disp: list[float] = field(default_factory=list)
    # 当前文档内尚未打成闭合 L2 页的起始 L1 槽下标及运行未闭合页几何凝聚累加器
    unclosed_page_start: int = 0
    pending_k_sum: torch.Tensor | None = None
    pending_m_sum: float = 0.0
    # L2 闭合章页（单标量 page_disp 替代 [k_min, k_max]）
    page_k_mean: list[torch.Tensor] = field(default_factory=list)
    page_v_mean: list[torch.Tensor] = field(default_factory=list)
    page_m: list[float] = field(default_factory=list)
    page_disp: list[float] = field(default_factory=list)
    page_doc: list[int] = field(default_factory=list)
    page_slot_start: list[int] = field(default_factory=list)
    page_slot_cnt: list[int] = field(default_factory=list)
    # 开放尾槽（FP32 精确累计）
    has_open: bool = False
    open_k_sum: torch.Tensor | None = None
    open_v_sum: torch.Tensor | None = None
    open_m: float = 0.0
    open_q_sum: float = 0.0
    open_start: int = 0
    open_len: int = 0
    open_doc: int = -1


@dataclass
class SlotPyramidState:
    """单层 SlotMHA 的增量流式状态（同时支持固定 page_size 与在线几何凝聚 L2 切页状态机）。"""
    n_batch: int
    n_head: int
    head_dim: int
    page_size: int
    last_doc_id: torch.Tensor      # [B] int32
    last_mod_id: torch.Tensor      # [B] int32
    has_any_token: torch.Tensor    # [B] bool
    heads: list[list[_HeadPyramidBuf]]  # [B][H]
    adaptive_pages: bool = False
    page_min_slots: int = 4
    page_max_slots: int = 32

    @classmethod
    def empty(
        cls,
        B: int,
        H: int,
        dh: int,
        page_size: int,
        device: torch.device,
        *,
        adaptive_pages: bool = False,
        page_min_slots: int = 4,
        page_max_slots: int = 32,
    ) -> "SlotPyramidState":
        return cls(
            n_batch=B,
            n_head=H,
            head_dim=dh,
            page_size=int(page_size),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_mod_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            has_any_token=torch.zeros((B,), dtype=torch.bool, device=device),
            heads=[[_HeadPyramidBuf() for _ in range(H)] for _ in range(B)],
            adaptive_pages=bool(adaptive_pages),
            page_min_slots=int(page_min_slots),
            page_max_slots=int(page_max_slots),
        )

    @staticmethod
    def _seal_page_range(hb: _HeadPyramidBuf, s0: int, s1: int) -> None:
        """将闭合 L1 槽区间 `[s0, s1)` 打包封入热 L2 页表（精确质量守恒 + 单标量键散布 σ_p）。"""
        if s1 <= s0:
            return
        ks = torch.stack(hb.slot_k[s0:s1], dim=0)  # [cnt, dh]
        vs = torch.stack(hb.slot_v[s0:s1], dim=0)
        ms = torch.tensor(hb.slot_m[s0:s1], dtype=torch.float32, device=ks.device).clamp_min(1e-6)
        M2 = float(ms.sum().item())
        inv_M2 = 1.0 / max(M2, 1e-12)
        w_norm = (ms * inv_M2).unsqueeze(-1)
        k_mean = (w_norm * ks).sum(dim=0)
        v_mean = (w_norm * vs).sum(dim=0)
        diff_k = ks - k_mean.unsqueeze(0)
        var_p = float((ms * (diff_k * diff_k).sum(dim=-1)).sum().item()) * inv_M2
        disp = math.sqrt(max(0.0, var_p))
        hb.page_k_mean.append(k_mean)
        hb.page_v_mean.append(v_mean)
        hb.page_m.append(M2)
        hb.page_disp.append(disp)
        hb.page_doc.append(hb.slot_doc[s0])
        hb.page_slot_start.append(s0)
        hb.page_slot_cnt.append(s1 - s0)
        hb.unclosed_page_start = s1
        hb.pending_k_sum = None
        hb.pending_m_sum = 0.0

    def _close_open_slot(
        self,
        b: int,
        h: int,
        *,
        sigma_slot_h: float = 1.0,
        tau_hot: float | None = None,
    ) -> None:
        hb = self.heads[b][h]
        if not hb.has_open:
            return
        m = max(hb.open_m, 1e-6)
        assert hb.open_k_sum is not None and hb.open_v_sum is not None
        k_bar = hb.open_k_sum / m
        v_bar = hb.open_v_sum / m
        kb2 = float((k_bar * k_bar).sum().item())
        disp = math.sqrt(max(0.0, hb.open_q_sum / m - kb2))
        s_idx = len(hb.slot_k)
        slot_m_val = hb.open_m
        slot_doc_val = hb.open_doc
        hb.slot_k.append(k_bar)
        hb.slot_v.append(v_bar)
        hb.slot_m.append(slot_m_val)
        hb.slot_start.append(hb.open_start)
        hb.slot_len.append(hb.open_len)
        hb.slot_doc.append(slot_doc_val)
        hb.slot_disp.append(disp)
        hb.has_open = False
        hb.open_k_sum = None
        hb.open_v_sum = None
        hb.open_m = 0.0
        hb.open_q_sum = 0.0
        hb.open_len = 0

        n_closed = len(hb.slot_k)
        if self.adaptive_pages and tau_hot is not None:
            pending_before = s_idx - hb.unclosed_page_start
            if pending_before > 0:
                if hb.slot_doc[s_idx - 1] != slot_doc_val:
                    self._seal_page_range(hb, hb.unclosed_page_start, s_idx)
                elif pending_before >= self.page_min_slots:
                    assert hb.pending_k_sum is not None
                    inv_pm = 1.0 / max(hb.pending_m_sum, 1e-12)
                    k_p_bar = hb.pending_k_sum * inv_pm
                    diff = k_bar - k_p_bar
                    dist2 = float((diff * diff).sum().item())
                    th2 = (float(tau_hot) * max(float(sigma_slot_h), 1e-4)) ** 2
                    if dist2 > th2:
                        self._seal_page_range(hb, hb.unclosed_page_start, s_idx)
            ms = max(slot_m_val, 1e-6)
            if hb.pending_k_sum is None:
                hb.pending_k_sum = ms * k_bar
                hb.pending_m_sum = ms
            else:
                hb.pending_k_sum = hb.pending_k_sum + ms * k_bar
                hb.pending_m_sum += ms
            if (n_closed - hb.unclosed_page_start) >= self.page_max_slots:
                self._seal_page_range(hb, hb.unclosed_page_start, n_closed)
        else:
            if (n_closed - hb.unclosed_page_start) >= self.page_size:
                self._seal_page_range(hb, hb.unclosed_page_start, hb.unclosed_page_start + self.page_size)

    def _flush_doc_boundary(
        self,
        b: int,
        h: int,
        *,
        sigma_slot_h: float = 1.0,
        tau_hot: float | None = None,
    ) -> None:
        """文档边界强制闭合开放槽与残留待定 L2 页（确保 L2 页永不跨文档）。"""
        self._close_open_slot(b, h, sigma_slot_h=sigma_slot_h, tau_hot=tau_hot)
        hb = self.heads[b][h]
        n_closed = len(hb.slot_k)
        if n_closed > hb.unclosed_page_start:
            self._seal_page_range(hb, hb.unclosed_page_start, n_closed)

    def ingest_tokens(
        self,
        k: torch.Tensor,          # [B, T, H, dh]
        v: torch.Tensor,          # [B, T, H, dh]
        b_open: torch.Tensor,     # [B, T, H] bool
        w_eff: torch.Tensor,      # [B, T, H] fp32
        doc_id: torch.Tensor,     # [B, T] int32
        pos_start: torch.Tensor,  # [B] int64
        *,
        sigma_slot: torch.Tensor | None = None,
        sigma_k: torch.Tensor | None = None,
        tau_hot: float | None = None,
    ) -> None:
        """将 T 个新词逐词精确压入增量 L1/L2 几何凝聚金字塔（prefill 与 T=1 decode 共用）。"""
        B, T, H, _ = k.shape
        kf = k.detach().float()
        vf = v.detach().float()
        wf = w_eff.detach().float()
        bo_cpu = b_open.detach().cpu().tolist()
        doc_cpu = doc_id.detach().cpu().tolist()
        pos0_cpu = pos_start.detach().cpu().tolist()
        w_cpu = wf.detach().cpu().tolist()
        kn2_cpu = (kf * kf).sum(dim=-1).cpu().tolist()
        sig_l2 = sigma_slot if sigma_slot is not None else sigma_k
        ss_cpu = sig_l2.detach().float().cpu().tolist() if sig_l2 is not None else [1.0] * H

        for b in range(B):
            p0 = int(pos0_cpu[b])
            for t in range(T):
                pos_t = p0 + t
                d_t = int(doc_cpu[b][t])
                for h in range(H):
                    hb = self.heads[b][h]
                    ss_h = float(ss_cpu[h])
                    is_doc_change = hb.has_open and (hb.open_doc != d_t)
                    if is_doc_change:
                        self._flush_doc_boundary(b, h, sigma_slot_h=ss_h, tau_hot=tau_hot)
                    elif hb.has_open and bo_cpu[b][t][h]:
                        self._close_open_slot(b, h, sigma_slot_h=ss_h, tau_hot=tau_hot)

                    wt = max(float(w_cpu[b][t][h]), 1e-6)
                    kt = kf[b, t, h]
                    vt = vf[b, t, h]
                    q_add = wt * float(kn2_cpu[b][t][h])
                    if not hb.has_open:
                        hb.has_open = True
                        hb.open_k_sum = wt * kt
                        hb.open_v_sum = wt * vt
                        hb.open_m = wt
                        hb.open_q_sum = q_add
                        hb.open_start = pos_t
                        hb.open_len = 1
                        hb.open_doc = d_t
                    else:
                        assert hb.open_k_sum is not None and hb.open_v_sum is not None
                        hb.open_k_sum = hb.open_k_sum + wt * kt
                        hb.open_v_sum = hb.open_v_sum + wt * vt
                        hb.open_m += wt
                        hb.open_q_sum += q_add
                        hb.open_len += 1


# ---------------------------------------------------------------------------
# SlotPyramidAttentionV4
# ---------------------------------------------------------------------------

class SlotPyramidAttentionV4(nn.Module):
    """L3 单金字塔纯因果无滑窗全几何三级 SlotMHA（L1/L2 局域相邻步进方差几何凝聚 + GaussMax + VOI，d=512, H=8 精确 1,611,824 参/层）。"""

    def __init__(self, cfg: Any):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.d_raw = int(cfg.d_raw)
        self.m_max = int(cfg.m_max)
        self.raw_local_window = int(cfg.raw_local_window)
        self.raw_top_slots = int(cfg.raw_top_slots)
        self.max_raw_tokens = int(cfg.max_raw_tokens)
        self.raw_group_size = int(cfg.raw_group_size)
        self.raw_lambda_route = float(cfg.raw_lambda_route)
        self.l2_page_size = int(cfg.l2_page_size)
        self.l2_top_pages = int(cfg.l2_top_pages)
        self.enable_adaptive_l2_pages = bool(cfg.enable_adaptive_l2_pages)
        self.l2_page_min_slots = int(cfg.l2_page_min_slots)
        self.l2_page_max_slots = int(cfg.l2_page_max_slots)
        self.slot_s_cap_ratio = float(cfg.slot_s_cap_ratio)
        self.raw_drop_prob = float(cfg.raw_drop_prob)

        # 1. 主干 MHA-8 + Post-SDPA Gate (1,311,752)
        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)
        self.w_gate = BF16Linear(d, d, bias=False)
        self.q_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))

        # 2. 平滑无 STE 词质量权重 + 纯因果 SSMax (4,112)
        self.w_w = BF16Linear(d, H, bias=True)
        self.ssmax_gamma = nn.Parameter(torch.zeros(H, dtype=torch.float32))

        # 3. L0 共享原文微注意适配器 (295,960)
        self.q_raw_proj = nn.Parameter(torch.empty(H, dh, dh, dtype=torch.float32))
        nn.init.normal_(self.q_raw_proj, mean=0.0, std=0.02)
        self.g_raw = BF16Linear(d, d, bias=True)
        self.raw_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.theta_raw = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))
        self.beta0 = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.beta1 = nn.Parameter(torch.ones(H, dtype=torch.float32))

        # 每头局域相邻步进方差因果 EMA 持久缓冲（零可训练参，初值 2*dh 与独立 k_norm 后 E[||k_t - k_{t-1}||^2]=2*dh 对齐）
        self.register_buffer("k_var_ema", torch.full((H,), float(2 * dh), dtype=torch.float32))
        self.register_buffer("slot_var_ema", torch.full((H,), float(2 * dh), dtype=torch.float32))

        # 步内临时累计与探针缓冲（零 .item()，全部 non-persistent）
        self.register_buffer("_step_k_step_sq_sum", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_k_step_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_step_sq_sum", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_step_cnt", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_hard", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_nonforced_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_nonforced_hard", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_fetch_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_fetch_hard", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_bw_slots_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_bw_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)

        self.register_buffer("_last_hard_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_head_hard_rates", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_page_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_hot_pages_per_tok", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_avg_page_slots", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_page_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_fetch_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_bw_slots_per_tok", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_fetch_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_fwd_fetch_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_fwd_fetch_hard", torch.zeros((), dtype=torch.float32), persistent=False)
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

    def sigma_k(self) -> torch.Tensor:
        """每头同段相邻词键步进散布 RMS `[H]` fp32（L1 几何凝聚专用）。"""
        return self.k_var_ema.clamp_min(1e-4).sqrt()

    def sigma_slot(self) -> torch.Tensor:
        """每头同文档相邻闭合 L1 槽步进散布 RMS `[H]` fp32（L2 几何凝聚专用）。"""
        return self.slot_var_ema.clamp_min(1e-4).sqrt()

    def _effective_m_max(self, seq_len: int) -> int:
        if self.m_max >= 1_000_000 and seq_len >= self.m_max:
            return min(int(seq_len) + 1, (1 << 30) - 1)
        return self.m_max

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

    def prepare_kv_cache(
        self,
        x_kv: torch.Tensor,
        *,
        eta_tilde: torch.Tensor | None = None,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        enable_slot_compression: bool = True,
        enable_l2_pages: bool = False,
        enable_adaptive_l2: bool | None = None,
        record_stats: bool = True,
        tau_cold: float | torch.Tensor | None = None,
        tau_hot: float | torch.Tensor | None = None,
        slot_bias_tensor: torch.Tensor | float | None = None,
        page_bias_tensor: torch.Tensor | float | None = None,
        precompress: bool = False,
        kv_grad_scale_ref: float | list[float] | None = None,
    ) -> dict[str, Any]:
        """在全序列 [B, T, d] 上构造纯因果 K/V、无参几何凝聚 L1 槽与可选 L2 几何凝聚章页（含单标量 page_disp）。"""
        B, T, d = x_kv.shape
        H, dh = self.n_head, self.head_dim

        k_raw_lin, v_raw_lin = _run_stacked_linear_split(
            self, "_stk_kv_bf16", self._stk_kv_linears, x_kv, (d, d)
        )
        k = self.k_norm(k_raw_lin.view(B, T, H, dh))
        v = v_raw_lin.view(B, T, H, dh)

        in_train_grad = bool(self.training and torch.is_grad_enabled())
        do_nf_stats = bool(record_stats and in_train_grad and enable_slot_compression)

        if T > 0:
            same_doc = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (doc_id[:, 1:] == doc_id[:, :-1])],
                dim=1,
            )
            same_mod = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (modality_id[:, 1:] == modality_id[:, :-1])],
                dim=1,
            )
            boundary = (~same_doc) | (~same_mod)
        else:
            same_doc = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)
            same_mod = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)
            boundary = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)

        if record_stats and in_train_grad and B > 0 and T > 1:
            with torch.no_grad():
                same_seg = same_doc[:, 1:] & same_mod[:, 1:]
                kf = k.detach().float()
                dk = kf[:, 1:] - kf[:, :-1]
                dk_sq = (dk * dk).sum(dim=-1)
                seg_f = same_seg.float()
                self._step_k_step_sq_sum.add_((dk_sq * seg_f.unsqueeze(-1)).sum(dim=(0, 1)))
                self._step_k_step_cnt.add_(seg_f.sum())

        if not enable_slot_compression:
            forced_open = torch.ones((B, T, H), dtype=torch.bool, device=x_kv.device)
        else:
            forced_open = boundary.unsqueeze(-1).expand(B, T, H)

        x_norm = F.rms_norm(x_kv.float(), (d,), eps=1e-6)
        w_raw = F.linear(x_norm, self.w_w.weight.float(), self.w_w.bias.float())
        w_eff = torch.sigmoid(w_raw)

        sigma_k = self.sigma_k()
        sigma_slot = self.sigma_slot()
        if tau_cold is not None:
            tau_cold_val: float | torch.Tensor = tau_cold
        elif slot_bias_tensor is not None:
            if torch.is_tensor(slot_bias_tensor):
                tau_cold_val = 1.0 * torch.exp((-0.5 * slot_bias_tensor.float()).clamp(-20.0, 20.0))
            else:
                tau_cold_val = 1.0 * math.exp(max(-20.0, min(20.0, -0.5 * float(slot_bias_tensor))))
        else:
            tau_cold_val = 1.0

        if tau_hot is not None:
            tau_hot_val: float | torch.Tensor = tau_hot
        elif page_bias_tensor is not None:
            if torch.is_tensor(page_bias_tensor):
                tau_hot_val = 1.0 * torch.exp((-0.5 * page_bias_tensor.float()).clamp(-20.0, 20.0))
            else:
                tau_hot_val = 1.0 * math.exp(max(-20.0, min(20.0, -0.5 * float(page_bias_tensor))))
        else:
            tau_hot_val = 1.0

        if T > 0:
            b_open = slot4.slot_cohesion_seal_v4(
                k.detach(), w_eff.detach(), doc_id, modality_id.to(dtype=torch.int32),
                sigma_k, tau_cold_val, enable_compression=enable_slot_compression,
            )
        else:
            b_open = torch.zeros((B, 0, H), dtype=torch.bool, device=x_kv.device)

        u_b = torch.where(
            b_open,
            k.new_full((), 1.0, dtype=torch.float32),
            k.new_full((), -1.0, dtype=torch.float32),
        )
        rand_open = torch.zeros((B, T, H), dtype=torch.bool, device=x_kv.device)

        if record_stats:
            with torch.no_grad():
                nonforced = ~forced_open
                nf_cnt = nonforced[:, :, 0].sum().float()
                hard_nf = (b_open & nonforced).sum(dim=(0, 1)).float()
                if do_nf_stats:
                    self._step_nonforced_cnt.add_(nf_cnt)
                    self._step_nonforced_hard.add_(hard_nf)
                self._last_hard_rate.copy_(hard_nf.sum() / (float(H) * nf_cnt).clamp_min(1.0))
                self._last_head_hard_rates.copy_(hard_nf / nf_cnt.clamp_min(1.0))
                self._last_tanh_sat_frac.zero_()
                self._last_ambig_frac.zero_()

        cache: dict[str, Any] = {
            "k": k,
            "v": v,
            "u_b": u_b,
            "b_open": b_open,
            "w_raw": w_raw,
            "w_eff": w_eff,
            "forced_open": forced_open,
            "rand_open": rand_open,
        }

        need_compress = precompress or enable_l2_pages
        if need_compress:
            k_sc = _scale_grad(k, kv_grad_scale_ref) if kv_grad_scale_ref is not None else k
            v_sc = _scale_grad(v, kv_grad_scale_ref) if kv_grad_scale_ref is not None else v
            w_sc = _scale_grad(w_raw, kv_grad_scale_ref) if kv_grad_scale_ref is not None else w_raw
            s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
            comp = _run_slot_v4_compress_kv(
                k_sc, v_sc, u_b, w_sc, forced_open, rand_open,
                doc_id, m_max=self._effective_m_max(T), s_cap_ratio=s_cap_ratio,
            )
            cache["compressed"] = comp
            head_offs = comp.get("head_offs", comp.get("slot_head_offs"))
            slot_k = comp.get("K_slot", comp.get("slot_k"))
            slot_v = comp.get("V_slot", comp.get("slot_v"))
            slot_m = comp.get("M_slot", comp.get("slot_m"))
            slot_docs = comp["slot_docs"]
            slot_ends = comp.get("slot_ends")

            # L2 局域相邻闭合槽步进方差统计（纯 GPU 零 .item()，兼容 CUDA Graph 捕获态 valid_eff）
            S_arena = int(slot_k.size(0))
            BH = B * H
            dev_s = slot_k.device
            if record_stats and in_train_grad and S_arena >= 2 and BH > 0:
                with torch.no_grad():
                    s_idx_all = torch.arange(S_arena, device=dev_s, dtype=torch.int32)
                    valid_all = s_idx_all < head_offs[-1]
                    bh_all = torch.searchsorted(head_offs[1:], s_idx_all, right=True).clamp(0, max(0, BH - 1))
                    is_bh_start_all = valid_all & (s_idx_all == head_offs[bh_all.to(torch.long)])
                    pair_valid = valid_all[1:] & (~is_bh_start_all[1:]) & (slot_docs[1:] == slot_docs[:-1])
                    sk_f = slot_k.detach().float()
                    dsk = sk_f[1:] - sk_f[:-1]
                    dsk_sq = (dsk * dsk).sum(dim=-1)
                    dsk_sq_safe = torch.where(pair_valid, dsk_sq, dsk_sq.new_zeros(()))
                    h_of_pair = (bh_all[1:] % H).to(torch.long)
                    self._step_slot_step_sq_sum.scatter_add_(0, h_of_pair, dsk_sq_safe)
                    self._step_slot_step_cnt.scatter_add_(0, h_of_pair, pair_valid.float())

            if enable_l2_pages:
                use_adaptive = self.enable_adaptive_l2_pages if enable_adaptive_l2 is None else bool(enable_adaptive_l2)

                l2_pages = slot4.l2_pack_pages_v4(
                    slot_k, slot_v, slot_m,
                    slot_docs, head_offs,
                    page_size=self.l2_page_size,
                    slot_ends=slot_ends,
                    sigma_k=sigma_slot,
                    tau_hot=(tau_hot_val if use_adaptive else None),
                    page_min_slots=self.l2_page_min_slots,
                    page_max_slots=self.l2_page_max_slots,
                )
                cache["l2_pages"] = l2_pages

                if record_stats:
                    with torch.no_grad():
                        pcnt = l2_pages["page_slot_cnt"]
                        zero_z = head_offs.new_zeros((), dtype=torch.float32)
                        tok_h_f = float(B * T * H)
                        self._last_avg_page_slots.copy_(
                            pcnt.detach().float().mean() if pcnt.numel() > 0 else zero_z
                        )
                        self._last_page_tanh_sat_frac.zero_()
                        if use_adaptive:
                            pho_raw = l2_pages["page_hard_open"]
                            S_eff = min(S_arena, int(pho_raw.size(0)))
                            if S_eff > 0:
                                s_idx = torch.arange(S_eff, device=dev_s, dtype=torch.int32)
                                valid_eff = s_idx < head_offs[-1]
                                sdoc_eff = slot_docs[:S_eff]
                                bh_of_s = torch.searchsorted(head_offs[1:], s_idx, right=True).clamp(0, max(0, BH - 1))
                                is_bh_start = valid_eff & (s_idx == head_offs[bh_of_s.to(torch.long)])
                                prev_doc_eq = torch.cat(
                                    [torch.zeros((1,), dtype=torch.bool, device=dev_s), sdoc_eff[1:] == sdoc_eff[:-1]],
                                    dim=0,
                                )
                                same_prev_eff = valid_eff & (~is_bh_start) & prev_doc_eq
                                page_hard_open = pho_raw[:S_eff].to(torch.bool)
                                nf_cnt_p = same_prev_eff.float().sum()
                                hard_nf_p = (page_hard_open & same_prev_eff).float().sum()
                            else:
                                nf_cnt_p = zero_z
                                hard_nf_p = zero_z

                            rate_cur = torch.where(nf_cnt_p > 0.0, hard_nf_p / nf_cnt_p.clamp_min(1.0), zero_z)
                            self._last_page_rate.copy_(rate_cur)
                            self._last_hot_pages_per_tok.copy_(hard_nf_p / max(tok_h_f, 1.0))
                            if in_train_grad:
                                self._step_page_nonforced_cnt.add_(nf_cnt_p)
                                self._step_page_nonforced_hard.add_(hard_nf_p)
                                self._step_page_tok_cnt.add_(tok_h_f)
                        else:
                            used_s = head_offs[-1].float()
                            if pcnt.numel() > 0:
                                self._last_page_rate.copy_(
                                    torch.where(used_s > 0.0, float(pcnt.numel()) / used_s.clamp_min(1.0), zero_z)
                                )
                                self._last_hot_pages_per_tok.fill_(float(pcnt.numel()) / max(tok_h_f, 1.0))
                            else:
                                self._last_page_rate.zero_()
                                self._last_hot_pages_per_tok.zero_()
        return cache

    def _run_l0_raw_micro(
        self,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        q_pos: torch.Tensor,
        doc_id: torch.Tensor,
        *,
        top_starts: torch.Tensor | None = None,
        top_lens: torch.Tensor | None = None,
        top_alpha_eff: torch.Tensor | None = None,
        local_only: bool = False,
        raw_group_size: int | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T_q, H, _ = q_raw.shape
        W_loc = self.raw_local_window
        qp_safe = q_pos.clamp_min(0)
        loc_st = (qp_safe - W_loc).clamp_min(0).unsqueeze(-1).unsqueeze(-1).expand(B, T_q, H, 1).contiguous()
        loc_ln = (qp_safe - (qp_safe - W_loc).clamp_min(0)).unsqueeze(-1).unsqueeze(-1).expand(B, T_q, H, 1).contiguous()
        loc_al = torch.ones((B, T_q, H, 1), dtype=torch.float32, device=q_raw.device)
        gsz = self.raw_group_size if raw_group_size is None else int(raw_group_size)

        if local_only or top_starts is None or top_lens is None or top_alpha_eff is None:
            return _run_raw_v4_micro_attn(
                q_raw, k_raw, v_raw,
                loc_st, loc_ln, loc_al,
                q_pos, doc_id, self.theta_raw,
                lambda_route=0.0,
                max_raw_tokens=W_loc,
                group_size=min(gsz, 16),
            )

        hist_end = (top_starts + top_lens).clamp_max(loc_st)
        hist_lens = (hist_end - top_starts).clamp_min(0)
        hist_starts = torch.where(hist_lens > 0, top_starts, torch.full_like(top_starts, -1))
        hist_al = torch.where(hist_lens > 0, top_alpha_eff, torch.zeros_like(top_alpha_eff))

        st_all = torch.cat([loc_st, hist_starts], dim=-1).contiguous()
        ln_all = torch.cat([loc_ln, hist_lens], dim=-1).contiguous()
        al_all = torch.cat([loc_al, hist_al], dim=-1).contiguous()
        return _run_raw_v4_micro_attn(
            q_raw, k_raw, v_raw,
            st_all, ln_all, al_all,
            q_pos, doc_id, self.theta_raw,
            lambda_route=self.raw_lambda_route,
            max_raw_tokens=self.max_raw_tokens,
            group_size=gsz,
            active_mask=active_mask,
        )

    def forward(
        self,
        x_q: torch.Tensor,
        *,
        kv_cache: dict[str, Any],
        doc_id: torch.Tensor,
        k_raw: torch.Tensor | None = None,
        v_raw: torch.Tensor | None = None,
        query_indices: torch.Tensor | None = None,
        enable_slot_compression: bool = True,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        tau_bw: float | torch.Tensor | None = None,
        bw_bias_tensor: torch.Tensor | float | None = None,
        raw_group_size: int | None = None,
        record_stats: bool = True,
        record_slot_stats: bool | None = None,
        record_fetch_stats: bool | None = None,
        kv_grad_scale: float | list[float] = 1.0,
        open_tok_override: torch.Tensor | None = None,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        bw_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """返回 `(out [B, T_q, d], want_fetch.float() [B, T_q, H] | None, valid_q_mask [B, T_q, H] | None)`。"""
        B, T_q, d = x_q.shape
        H, dh = self.n_head, self.head_dim
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        rec_slot = bool(record_stats) if record_slot_stats is None else bool(record_slot_stats)
        rec_fetch = bool(record_stats) if record_fetch_stats is None else bool(record_fetch_stats)

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            self, "_stk_qgg_bf16", self._stk_qgg_linears, x_q, (d, d, d),
            dw_accum=(None if dw_accums is None else dw_accums.get("qgg")),
        )
        q = self.q_norm(q_in.view(B, T_q, H, dh))
        k_ref = kv_cache["k"]

        if rec_slot:
            with torch.no_grad():
                if T_q > 0 and k_ref.size(1) > 0:
                    k_samp = k_ref[:, :min(T_q, k_ref.size(1)), :, :]
                    qk = (q[:, :k_samp.size(1)].float() * k_samp.float()).sum(dim=-1) / math.sqrt(dh)
                    self._last_qk_std.copy_(qk.std(unbiased=False))

        q_pos = (
            torch.arange(T_q, dtype=torch.int32, device=x_q.device).unsqueeze(0).expand(B, T_q)
            if query_indices is None
            else query_indices.to(dtype=torch.int32)
        )
        valid_q = (q_pos >= 0).unsqueeze(-1).expand(B, T_q, H)

        use_fetch = bool(enable_l2_fetch_gate and ("l2_pages" in kv_cache) and ("compressed" in kv_cache) and T_q > 0)
        want_fetch: torch.Tensor | None = None

        if use_fetch:
            comp_kv = kv_cache["compressed"]
            if open_tok_override is not None:
                comp_kv = {**comp_kv, "open_tok": open_tok_override}
            l2_pages = kv_cache["l2_pages"]

            if tau_bw is not None:
                tau_bw_val: float | torch.Tensor = tau_bw
            elif bw_bias_tensor is not None:
                tau_bw_val = -1.5 - (bw_bias_tensor.float() if torch.is_tensor(bw_bias_tensor) else float(bw_bias_tensor))
            else:
                tau_bw_val = -1.5

            # 1. 热显存快路：闭合 L2 粗页 (GaussMax) + 未闭合 L1 细槽 + 开放尾槽 + Sink → 精确 VOI
            o_hot, voi_score, top_page_idx = slot4.l2_hot_read_v4(
                q, comp_kv, l2_pages, doc_id,
                self.sink_sigma, self.ssmax_gamma,
                query_indices=query_indices,
                top_k2=self.l2_top_pages,
            )

            # 2. 无参精确 VOI 拉取判定（零 STE、零探索浪涌！）
            want_fetch = (voi_score > tau_bw_val) & valid_q

            if bw_out is not None:
                with torch.no_grad():
                    p_slot_cnt = l2_pages["page_slot_cnt"]
                    P_tot = int(p_slot_cnt.numel())
                    if P_tot > 0:
                        valid_tp = (top_page_idx >= 0) & (top_page_idx < P_tot)
                        tp_safe = top_page_idx.clamp(0, P_tot - 1).long()
                        l1_slots_q = (p_slot_cnt[tp_safe].float() * valid_tp.float()).sum(dim=-1)
                    else:
                        l1_slots_q = torch.zeros((B, T_q, H), dtype=torch.float32, device=x_q.device)
                    if enable_raw_expand and k_raw is not None and v_raw is not None:
                        w_l0 = float(self.d_raw) / float(2 * H * dh)
                        raw_hist_cap = max(0, min(32, self.max_raw_tokens - self.raw_local_window))
                        hist_est_q = (
                            (q_pos - self.raw_local_window)
                            .clamp(0, raw_hist_cap)
                            .float()
                            .unsqueeze(-1)
                            .expand(B, T_q, H)
                        )
                        bw_slots_q = l1_slots_q + w_l0 * hist_est_q
                    else:
                        bw_slots_q = l1_slots_q
                    bw_out["bw_slots_q"] = bw_slots_q.detach()
                    bw_out["top_page_idx"] = top_page_idx.detach()
                    bw_out["want_fetch"] = want_fetch.detach()

            if rec_fetch:
                with torch.no_grad():
                    v_f = valid_q.float()
                    v_sum = v_f.sum()
                    w_sum = want_fetch.float().sum()
                    if rec_slot:
                        self._fwd_fetch_cnt.copy_(v_sum)
                        self._fwd_fetch_hard.copy_(w_sum)
                    else:
                        self._fwd_fetch_cnt.add_(v_sum)
                        self._fwd_fetch_hard.add_(w_sum)
                    self._last_fetch_rate.copy_(self._fwd_fetch_hard / self._fwd_fetch_cnt.clamp_min(1.0))
                    self._last_fetch_tanh_sat_frac.zero_()
                    if in_train_grad:
                        self._step_fetch_cnt.add_(v_sum)
                        self._step_fetch_hard.add_(w_sum)

            # 3. 冷回查展开（训练与推理统一按需跳过！若全 False 100% 跳过冷 L1/L0 核，训练期直接提速）
            is_cap_eval = x_q.is_cuda and torch.cuda.is_current_stream_capturing()
            need_cold_run = is_cap_eval or bool(want_fetch.any().item())
            if need_cold_run:
                exp_kwargs: dict[str, Any] = {
                    "query_indices": query_indices,
                    "expand_beta0": self.beta0,
                    "expand_beta1": self.beta1,
                    "top_k": self.raw_top_slots,
                }
                if _supports_active_mask(slot4.l2_twohop_expand_attn_v4):
                    exp_kwargs["active_mask"] = want_fetch
                o_full, aux = slot4.l2_twohop_expand_attn_v4(
                    q, comp_kv, l2_pages, top_page_idx, doc_id,
                    self.sink_sigma, self.ssmax_gamma,
                    **exp_kwargs,
                )
                o_coarse = torch.where(want_fetch.unsqueeze(-1), o_full, o_hot)
            else:
                o_coarse = o_hot
                if in_train_grad and (self.beta0.requires_grad or self.beta1.requires_grad):
                    o_coarse = o_coarse + ((self.beta0.sum() + self.beta1.sum()) * 0.0).to(dtype=o_coarse.dtype)
                aux = {}
        else:
            if "compressed" in kv_cache:
                comp_kv = kv_cache["compressed"]
                if open_tok_override is not None:
                    comp_kv = {**comp_kv, "open_tok": open_tok_override}
                o_coarse, aux = _run_slot_v4_attend_cached(
                    q, comp_kv, doc_id,
                    self.sink_sigma, self.ssmax_gamma,
                    query_indices=query_indices,
                    expand_beta0=self.beta0,
                    expand_beta1=self.beta1,
                    top_k=self.raw_top_slots,
                )
            else:
                k_sc = _scale_grad(k_ref, kv_grad_scale)
                v_sc = _scale_grad(kv_cache["v"], kv_grad_scale)
                u_b = kv_cache["u_b"]
                w_sc = _scale_grad(kv_cache["w_raw"], kv_grad_scale)
                s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
                o_coarse, aux = _run_slot_v4_compress_and_attn(
                    q, k_sc, v_sc, u_b, w_sc,
                    kv_cache["forced_open"], kv_cache["rand_open"],
                    doc_id, self.sink_sigma, self.ssmax_gamma,
                    query_indices=query_indices,
                    m_max=self._effective_m_max(k_ref.size(1)),
                    s_cap_ratio=s_cap_ratio,
                    expand_beta0=self.beta0,
                    expand_beta1=self.beta1,
                    top_k=self.raw_top_slots,
                )

        with torch.no_grad():
            if rec_slot and aux:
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
            elif rec_slot and not aux:
                nonforced = ~kv_cache["forced_open"]
                hard_nf = (kv_cache["b_open"] & nonforced).float()
                nf_f = nonforced.float()
                self._last_hard_rate.copy_(hard_nf.sum() / nf_f.sum().clamp_min(1.0))
                self._last_head_hard_rates.copy_(hard_nf.sum(dim=(0, 1)) / nf_f.sum(dim=(0, 1)).clamp_min(1.0))

        o_coarse_flat = o_coarse.reshape(B, T_q, d) * torch.sigmoid(w_gate_logits)

        if enable_raw_expand and k_raw is not None and v_raw is not None and T_q > 0:
            q_raw = self._project_q_raw(q, dw_accum=(None if dw_accums is None else dw_accums.get("q_raw")))
            if use_fetch:
                o_local32, _ = self._run_l0_raw_micro(
                    q_raw, k_raw, v_raw, q_pos, doc_id, local_only=True, raw_group_size=raw_group_size
                )
                if "top_slot_starts" in aux and want_fetch is not None:
                    top_starts = aux["top_slot_starts"]
                    top_lens = aux["top_slot_lens"]
                    top_alpha = aux["top_slot_alpha"]
                    if "top_slot_disp" in aux:
                        score_mult = F.softplus(
                            self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * aux["top_slot_disp"].float()
                        )
                    else:
                        score_mult = F.softplus(self.beta0.view(1, 1, H, 1))
                    top_alpha_eff = (top_alpha * score_mult) / top_lens.clamp_min(1).float()
                    o_raw_full, raw_aux = self._run_l0_raw_micro(
                        q_raw, k_raw, v_raw, q_pos, doc_id,
                        top_starts=top_starts, top_lens=top_lens, top_alpha_eff=top_alpha_eff,
                        local_only=False, raw_group_size=raw_group_size,
                        active_mask=want_fetch,
                    )
                    o_raw = torch.where(want_fetch.unsqueeze(-1), o_raw_full, o_local32)
                else:
                    o_raw = o_local32
                    raw_aux = {}
            else:
                top_starts = aux["top_slot_starts"]
                top_lens = aux["top_slot_lens"]
                top_alpha = aux["top_slot_alpha"]
                if "top_slot_disp" in aux:
                    score_mult = F.softplus(
                        self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * aux["top_slot_disp"].float()
                    )
                else:
                    score_mult = F.softplus(self.beta0.view(1, 1, H, 1))
                top_alpha_eff = (top_alpha * score_mult) / top_lens.clamp_min(1).float()
                o_raw, raw_aux = self._run_l0_raw_micro(
                    q_raw, k_raw, v_raw, q_pos, doc_id,
                    top_starts=top_starts, top_lens=top_lens, top_alpha_eff=top_alpha_eff,
                    local_only=False, raw_group_size=raw_group_size,
                )

            o_raw_normed = self.raw_norm(o_raw.reshape(B, T_q, d).to(dtype=x_q.dtype))
            g_raw_val = torch.sigmoid(g_raw_logits)
            if self.training and self.raw_drop_prob > 0.0:
                keep_raw = (torch.rand((B, T_q, 1), device=x_q.device) >= self.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                o_raw_gated = g_raw_val * o_raw_normed * keep_raw
            else:
                o_raw_gated = g_raw_val * o_raw_normed

            with torch.no_grad():
                if rec_slot:
                    self._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                    if "expand_ratio" in raw_aux:
                        self._last_raw_expand_ratio.copy_(raw_aux["expand_ratio"].detach().float())
                    elif "top_slot_lens" in aux:
                        self._last_raw_expand_ratio.copy_((aux["top_slot_lens"].detach() >= 2).float().mean())

            o_total = o_coarse_flat + o_raw_gated
        else:
            o_total = o_coarse_flat

        out = _run_bf16_linear(
            self.wo, o_total,
            dw_accum=(None if dw_accums is None else dw_accums.get("wo")),
        )
        return out, (want_fetch.float() if (use_fetch and want_fetch is not None) else None), (valid_q if use_fetch else None)

    @torch.no_grad()
    def ingest_step(
        self,
        pyr: SlotPyramidState,
        x_kv_step: torch.Tensor,     # [B, 1, d]
        eta_step: torch.Tensor | None,
        doc_id_step: torch.Tensor,   # [B, 1] int32
        mod_id_step: torch.Tensor,   # [B, 1] int32
        pos_step: torch.Tensor,      # [B] int64
        *,
        enable_slot_compression: bool = True,
        tau_cold: float = 1.0,
        tau_hot: float | None = 1.0,
    ) -> None:
        """T=1 流式解码：将新词增量压入 SlotPyramidState（逐位等价于批前向 L1/L2 几何凝聚）。"""
        B, _, d = x_kv_step.shape
        H, dh = self.n_head, self.head_dim
        dev = x_kv_step.device
        k_r, v_r = _run_stacked_linear_split(self, "_stk_kv_bf16", self._stk_kv_linears, x_kv_step, (d, d))
        k = self.k_norm(k_r.view(B, 1, H, dh))
        v = v_r.view(B, 1, H, dh)

        doc0 = doc_id_step[:, 0]
        mod0 = mod_id_step[:, 0]
        same_seg = pyr.has_any_token & (doc0 == pyr.last_doc_id) & (mod0 == pyr.last_mod_id)
        same_seg_cpu = same_seg.cpu().tolist()

        x_norm = F.rms_norm(x_kv_step[:, 0].float(), (d,), eps=1e-6)
        w_raw = F.linear(x_norm, self.w_w.weight.float(), self.w_w.bias.float())
        w_eff = torch.sigmoid(w_raw)

        sigma_k = self.sigma_k()
        sigma_slot = self.sigma_slot()
        sk_cpu = sigma_k.detach().float().cpu().tolist()
        kf = k[:, 0].detach().float()
        b_open_list = [[True] * H for _ in range(B)]
        if enable_slot_compression:
            tc_f = float(tau_cold)
            for b in range(B):
                if not same_seg_cpu[b]:
                    continue
                for h in range(H):
                    hb = pyr.heads[b][h]
                    if not hb.has_open:
                        b_open_list[b][h] = True
                    else:
                        assert hb.open_k_sum is not None
                        inv_m = 1.0 / max(hb.open_m, 1e-12)
                        diff = kf[b, h] - hb.open_k_sum * inv_m
                        dist2 = float((diff * diff).sum().item())
                        th2 = (tc_f * max(float(sk_cpu[h]), 1e-4)) ** 2
                        b_open_list[b][h] = dist2 > th2

        b_open = torch.tensor(b_open_list, dtype=torch.bool, device=dev)
        pyr.ingest_tokens(
            k, v, b_open.unsqueeze(1), w_eff.unsqueeze(1), doc_id_step, pos_step,
            sigma_slot=sigma_slot,
            tau_hot=(float(tau_hot) if (pyr.adaptive_pages and tau_hot is not None) else None),
        )
        pyr.last_doc_id.copy_(doc0)
        pyr.last_mod_id.copy_(mod0)
        pyr.has_any_token.fill_(True)

    @torch.no_grad()
    def attend_step(
        self,
        pyr: SlotPyramidState,
        x_q_step: torch.Tensor,        # [B, 1, d]
        doc_id_step: torch.Tensor,     # [B] int32
        pos_step: torch.Tensor,        # [B] int64
        doc_start_step: torch.Tensor,  # [B] int64
        k_raw_pool: torch.Tensor | None,   # [B, T_so_far, dh]
        v_raw_pool: torch.Tensor | None,   # [B, T_so_far, dh]
        doc_id_pool: torch.Tensor | None,  # [B, T_so_far] int32
        *,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        tau_bw: float = -1.5,
    ) -> torch.Tensor:
        """T=1 流式解码读侧：严格精确匹配批前向（单 Softmax 质量守恒 + SSMax(N_vis) + GaussMax + VOI + L0）。"""
        B, _, d = x_q_step.shape
        H, dh = self.n_head, self.head_dim
        dev = x_q_step.device
        dt = x_q_step.dtype

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            self, "_stk_qgg_bf16", self._stk_qgg_linears, x_q_step, (d, d, d)
        )
        q = self.q_norm(q_in.view(B, 1, H, dh))
        qf = q[:, 0].float()

        q_raw_f = None
        if enable_raw_expand and k_raw_pool is not None and v_raw_pool is not None:
            q_raw_f = self._project_q_raw(q)[:, 0].float()

        o_coarse_out = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
        o_raw_out = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        sink_f = self.sink_sigma.float()
        ss_f = self.ssmax_gamma.float()
        theta_f = self.theta_raw.float()
        b0_f = self.beta0.float()
        b1_f = self.beta1.float()
        W_loc = self.raw_local_window
        tau_bw_f = float(tau_bw)

        doc_cpu = doc_id_step.cpu().tolist()
        pos_cpu = pos_step.cpu().tolist()
        dstart_cpu = doc_start_step.cpu().tolist()

        for b in range(B):
            cur_doc = int(doc_cpu[b])
            cur_pos = int(pos_cpu[b])
            n_vis = max(1, cur_pos - int(dstart_cpu[b]) + 1)
            log_nvis = math.log(float(n_vis))

            for h in range(H):
                hb = pyr.heads[b][h]
                qh = qf[b, h]
                scale_h = (1.0 + float(ss_f[h].item()) * log_nvis) * inv_sqrt_dh

                p_idxs = [pi for pi, pd in enumerate(hb.page_doc) if pd == cur_doc]
                unclosed_s0 = hb.unclosed_page_start
                unclosed_idxs = [si for si in range(unclosed_s0, len(hb.slot_k)) if hb.slot_doc[si] == cur_doc]

                k_open = None
                v_open = None
                m_open = 0.0
                if hb.has_open and hb.open_doc == cur_doc:
                    assert hb.open_k_sum is not None and hb.open_v_sum is not None
                    m_open = max(hb.open_m, 1e-6)
                    k_open = hb.open_k_sum / m_open
                    v_open = hb.open_v_sum / m_open

                top_hist_slots: list[tuple[int, int, float]] = []
                do_fetch_cold = True

                if enable_l2_fetch_gate:
                    hot_ks: list[torch.Tensor] = []
                    hot_vs: list[torch.Tensor] = []
                    hot_ms: list[float] = []
                    if p_idxs:
                        hot_ks.extend(hb.page_k_mean[pi] for pi in p_idxs)
                        hot_vs.extend(hb.page_v_mean[pi] for pi in p_idxs)
                        hot_ms.extend(hb.page_m[pi] for pi in p_idxs)
                    if unclosed_idxs:
                        hot_ks.extend(hb.slot_k[si] for si in unclosed_idxs)
                        hot_vs.extend(hb.slot_v[si] for si in unclosed_idxs)
                        hot_ms.extend(hb.slot_m[si] for si in unclosed_idxs)
                    if k_open is not None and v_open is not None:
                        hot_ks.append(k_open)
                        hot_vs.append(v_open)
                        hot_ms.append(m_open)

                    if hot_ks:
                        hk = torch.stack(hot_ks, dim=0)
                        hv = torch.stack(hot_vs, dim=0)
                        hm = torch.tensor(hot_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                        lgt_hot = scale_h * (hk @ qh) + torch.log(hm)
                        lgt_all = torch.cat([sink_f[h:h + 1], lgt_hot], dim=0)
                        lse_hot = float(torch.logsumexp(lgt_all, dim=0).item())
                        prob_all = F.softmax(lgt_all, dim=0)
                        o_hot_h = (prob_all[1:].unsqueeze(-1) * hv).sum(dim=0)
                    else:
                        lse_hot = float(sink_f[h].item())
                        o_hot_h = torch.zeros((dh,), dtype=torch.float32, device=dev)

                    q_norm = float(torch.linalg.vector_norm(qh).item())
                    q_scale = q_norm * inv_sqrt_dh
                    gm_cands: list[tuple[float, int, float]] = []
                    for pi in p_idxs:
                        dot_p = float(torch.dot(qh, hb.page_k_mean[pi]).item())
                        p_cnt = max(1, hb.page_slot_cnt[pi])
                        p_m = max(hb.page_m[pi], 1e-12)
                        gm_sc = dot_p + q_scale * hb.page_disp[pi] * math.sqrt(2.0 * math.log(float(p_cnt)))
                        lgt_nd = (math.log(p_m) - math.log(float(p_cnt))) + scale_h * gm_sc
                        gm_cands.append((gm_sc, pi, lgt_nd))
                    gm_cands.sort(key=lambda x: (-x[0], x[1]))
                    top_gm = gm_cands[:self.l2_top_pages]

                    needle_lgts: list[float] = [x[2] for x in top_gm]
                    max_unclosed_needle = -1e30
                    for si in unclosed_idxs:
                        sl = hb.slot_len[si]
                        if sl >= 2:
                            dot_s = float(torch.dot(qh, hb.slot_k[si]).item())
                            s_m = max(hb.slot_m[si], 1e-12)
                            lgt_ns = (
                                (math.log(s_m) - math.log(float(sl)))
                                + scale_h * (dot_s + q_scale * hb.slot_disp[si] * math.sqrt(2.0 * math.log(float(sl))))
                            )
                            if lgt_ns > max_unclosed_needle:
                                max_unclosed_needle = lgt_ns
                    if max_unclosed_needle > -1e20:
                        needle_lgts.append(max_unclosed_needle)

                    if not needle_lgts:
                        voi_h = -20.0
                    else:
                        m_nd = max(needle_lgts)
                        lse_needle = m_nd + math.log(sum(math.exp(v - m_nd) for v in needle_lgts))
                        voi_h = lse_needle - lse_hot

                    do_fetch_cold = voi_h > tau_bw_f

                    if not do_fetch_cold:
                        o_coarse_out[b, h] = o_hot_h
                    else:
                        exp_p_set = set(pi for _, pi, _ in top_gm)
                        full_ks: list[torch.Tensor] = []
                        full_vs: list[torch.Tensor] = []
                        full_ms: list[float] = []
                        l1_meta: list[tuple[int, int, int, float]] = []

                        for pi in p_idxs:
                            if pi in exp_p_set:
                                s0 = hb.page_slot_start[pi]
                                sc = hb.page_slot_cnt[pi]
                                for si in range(s0, s0 + sc):
                                    if hb.slot_len[si] >= 2:
                                        l1_meta.append((len(full_ks), hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si]))
                                    full_ks.append(hb.slot_k[si])
                                    full_vs.append(hb.slot_v[si])
                                    full_ms.append(hb.slot_m[si])
                            else:
                                full_ks.append(hb.page_k_mean[pi])
                                full_vs.append(hb.page_v_mean[pi])
                                full_ms.append(hb.page_m[pi])

                        for si in unclosed_idxs:
                            if hb.slot_len[si] >= 2:
                                l1_meta.append((len(full_ks), hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si]))
                            full_ks.append(hb.slot_k[si])
                            full_vs.append(hb.slot_v[si])
                            full_ms.append(hb.slot_m[si])

                        if k_open is not None and v_open is not None:
                            if hb.open_len >= 2:
                                kb2_o = float((k_open * k_open).sum().item())
                                disp_o = math.sqrt(max(0.0, hb.open_q_sum / m_open - kb2_o))
                                l1_meta.append((len(full_ks), hb.open_start, hb.open_len, disp_o))
                            full_ks.append(k_open)
                            full_vs.append(v_open)
                            full_ms.append(m_open)

                        if full_ks:
                            fk = torch.stack(full_ks, dim=0)
                            fv = torch.stack(full_vs, dim=0)
                            fm = torch.tensor(full_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                            lgt_f = scale_h * (fk @ qh) + torch.log(fm)
                            prob_f = F.softmax(torch.cat([sink_f[h:h + 1], lgt_f], dim=0), dim=0)
                            o_coarse_out[b, h] = (prob_f[1:].unsqueeze(-1) * fv).sum(dim=0)
                            if l1_meta:
                                p_slots = prob_f[1:].cpu().tolist()
                                b0h = float(b0_f[h].item())
                                b1h = float(b1_f[h].item())
                                scored = []
                                for fidx, st_s, ln_s, dp_s in l1_meta:
                                    z_eb = b0h + b1h * dp_s
                                    sp_eb = z_eb if z_eb > 20.0 else math.log1p(math.exp(z_eb))
                                    sc = (p_slots[fidx] * sp_eb) / float(max(ln_s, 1))
                                    scored.append((sc, st_s, ln_s))
                                scored.sort(key=lambda x: (-x[0], x[1]))
                                top_hist_slots = [(st_s, ln_s, sc) for sc, st_s, ln_s in scored[:self.raw_top_slots]]
                else:
                    all_s_idxs = [si for si in range(len(hb.slot_k)) if hb.slot_doc[si] == cur_doc]
                    full_ks = [hb.slot_k[si] for si in all_s_idxs]
                    full_vs = [hb.slot_v[si] for si in all_s_idxs]
                    full_ms = [hb.slot_m[si] for si in all_s_idxs]
                    l1_meta_nf: list[tuple[int, int, int, float]] = [
                        (idx_i, hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si])
                        for idx_i, si in enumerate(all_s_idxs)
                        if hb.slot_len[si] >= 2
                    ]
                    if k_open is not None and v_open is not None:
                        if hb.open_len >= 2:
                            kb2_o = float((k_open * k_open).sum().item())
                            disp_o = math.sqrt(max(0.0, hb.open_q_sum / m_open - kb2_o))
                            l1_meta_nf.append((len(full_ks), hb.open_start, hb.open_len, disp_o))
                        full_ks.append(k_open)
                        full_vs.append(v_open)
                        full_ms.append(m_open)
                    if full_ks:
                        fk = torch.stack(full_ks, dim=0)
                        fv = torch.stack(full_vs, dim=0)
                        fm = torch.tensor(full_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                        lgt_f = scale_h * (fk @ qh) + torch.log(fm)
                        prob_f = F.softmax(torch.cat([sink_f[h:h + 1], lgt_f], dim=0), dim=0)
                        o_coarse_out[b, h] = (prob_f[1:].unsqueeze(-1) * fv).sum(dim=0)
                        if l1_meta_nf:
                            p_slots = prob_f[1:].cpu().tolist()
                            b0h = float(b0_f[h].item())
                            b1h = float(b1_f[h].item())
                            scored = []
                            for fidx, st_s, ln_s, dp_s in l1_meta_nf:
                                z_eb = b0h + b1h * dp_s
                                sp_eb = z_eb if z_eb > 20.0 else math.log1p(math.exp(z_eb))
                                sc = (p_slots[fidx] * sp_eb) / float(max(ln_s, 1))
                                scored.append((sc, st_s, ln_s))
                            scored.sort(key=lambda x: (-x[0], x[1]))
                            top_hist_slots = [(st_s, ln_s, sc) for sc, st_s, ln_s in scored[:self.raw_top_slots]]

                # --- L0 原文微注意（固定 32 近距 + 按需 64 互斥历史）---
                if q_raw_f is not None and k_raw_pool is not None and v_raw_pool is not None and doc_id_pool is not None:
                    loc_s = max(0, cur_pos - W_loc)
                    cand_pos: list[int] = []
                    seen: set[int] = set()
                    doc_row = doc_id_pool[b]
                    for j in range(loc_s, cur_pos):
                        if len(cand_pos) >= self.max_raw_tokens:
                            break
                        if int(doc_row[j].item()) == cur_doc:
                            cand_pos.append(j)
                            seen.add(j)
                    if do_fetch_cold and top_hist_slots:
                        for st_s, ln_s, _ in top_hist_slots:
                            if len(cand_pos) >= self.max_raw_tokens:
                                break
                            end_s = min(st_s + ln_s, loc_s)
                            for j in range(st_s, end_s):
                                if len(cand_pos) >= self.max_raw_tokens:
                                    break
                                if j not in seen and int(doc_row[j].item()) == cur_doc:
                                    cand_pos.append(j)
                                    seen.add(j)
                    if cand_pos:
                        idx_t = torch.tensor(cand_pos, dtype=torch.long, device=dev)
                        kr_c = k_raw_pool[b, idx_t].float()
                        vr_c = v_raw_pool[b, idx_t].float()
                        lgt_r = inv_sqrt_dh * (kr_c @ q_raw_f[b, h])
                        pr = F.softmax(torch.cat([theta_f[h:h + 1], lgt_r], dim=0), dim=0)
                        o_raw_out[b, h] = (pr[1:].unsqueeze(-1) * vr_c).sum(dim=0)

        o_coarse_flat = o_coarse_out.to(dtype=dt).reshape(B, 1, d) * torch.sigmoid(w_gate_logits)
        if enable_raw_expand and k_raw_pool is not None and v_raw_pool is not None:
            o_raw_normed = self.raw_norm(o_raw_out.to(dtype=dt).reshape(B, 1, d))
            o_total = o_coarse_flat + torch.sigmoid(g_raw_logits) * o_raw_normed
        else:
            o_total = o_coarse_flat
        return _run_bf16_linear(self.wo, o_total)


SlotPyramidAttention = SlotPyramidAttentionV4

__all__ = [
    "SlotPyramidAttention",
    "SlotPyramidAttentionV4",
    "SlotPyramidState",
    "_FN_SUPPORTS_ACTIVE_MASK",
    "_HeadPyramidBuf",
    "_run_raw_v4_micro_attn",
    "_run_slot_v4_attend_cached",
    "_run_slot_v4_compress_and_attn",
    "_run_slot_v4_compress_kv",
    "_supports_active_mask",
]
