# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0-r2 Sequential-in-Time (B=64, W=256), Parallel-across-Streams architectures.

Implements the clean sequential-in-time architecture with NO `H_work` cross-jump carry,
NO Post-Core/Coda write-back to `SlotPyramid`, NO single-token multi-KV, and NO input
chunking (`BoundaryScanner`/`WidthGate` completely removed):

Three orthogonal variants aligned to `46.75M ± 0.25%` waking trainable parameters at 50M:
  1. `seq_stateless_k1` (`seq0_stateless_k1`):
     4L Prelude (KDA+ + PC MoE, DynPKM #1 @ L2) -> `SplitLoopGate(decouple_r0_ctrl=True)`
     -> 4L Stateless Core (M=1: L0 `StreamingSlotPyramidV5` + DynPKM #2 + L1-L3
        `StatelessSwiGLUMixer(384)` + `CoreMoE E=28`)
     -> 1L Stateless Coda (`StatelessSwiGLUMixer(384)` + PC MoE, ZERO KDA+ in Coda).
     `K_max = 1, M = 1`.
  2. `seq_wide_m4_k1` (`seq1_wide_m4_k1`):
     4L Prelude -> `TokenExpander1ToM` (1L lightweight `1 -> M=4` expander with exact
     `e_anchor` residual on all slots) -> `SplitLoopGate(decouple_r0_ctrl=True, active-slot
     Frobenius log1p_rel, R=0 exact identity H_final == H_0)`
     -> 4L Stateless Wide Working-Memory Core (M=4: L0 `StreamingSlotPyramidV5` read +
        L1-L3 `[M x M]` unmasked intra-workspace MHA + `SubBirkhoffMHC` + `CAP=6` shared
        `CoreMoE E=26`, uncompressed `H_final [N, 4, d]`)
     -> `MicroCoda2L` (2L dense mirrored unpacker, zero cross-block KV).
     `K_max = 1, M = 4`.
  3. `seq_wide_m4_jump4` (`seq2_wide_m4_jump4`):
     EXACT same architecture as `seq_wide_m4_k1` (`M = 4, CAP = 6, MicroCoda2L`) PLUS
     Sequential Multi-Token Entropy-Stop Jump (`K_max = 4`, `jump_target_k = 2.5`,
     warmup `1.0 -> 2.5` over `200` steps) with strict causal predictive Shannon entropy
     `H_{b,j} < tau_jump * beta_jump`, pure V/A Prelude bypass, exact once-per-token
     chain-rule CE, and zero-parameter first-order `tau_jump` controller in `post_step()`.

High-efficiency execution guarantees (100% mathematically equivalent to serial execution):
  - 4L Prelude (`KDA+` chunk-WY NVRTC + `PC MoE` + `DynPKM #1`) and `StreamingSlotPyramidV5`
    `ingest_window_batch` are hoisted ONCE over the full `[B, W]` window (since Prelude &
    SlotPyramid have ZERO feedback from Core/MicroCoda!).
  - `SubBirkhoffMHC` `[M, M]` doubly-stochastic matrices are computed ONCE per window.
  - `K_max == 1` (`seq0`, `seq1`) executes ALL valid text tokens in ONE batched pass via
    causal `attend_at_pos(..., query_pos=txt_t)` (~200x faster than per-step serial loops).
  - `seq2` (`K_max > 1`) uses zero-sync dense fixed-M `WideIntraBlockMHA`, zero-sync dense
    `CAP=6` `CoreMoE`, zero-sync `_run_micro_coda_syncfree`, and O(1) V/A skip (`next_text_pos`).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, fields
import math
import time
from types import SimpleNamespace
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from src.common import pick_compute_dtype, pick_device

from ..kernels.fused_ops import (
    fused_cross_entropy_linear,
    fused_residual_anchor_rmsnorm,
    fused_soft_floor_norm_nvrtc,
)
from ..kernels.moe import (
    ensure_moe_bf16_shadows,
    expert_counts_and_offsets,
    fused_moe_dispatch_swiglu_nvrtc,
    fused_shared_swiglu_nvrtc,
)
from ..nn.kda import (
    KDAPlusAttentionV4,
    _kda_v4_init_a_log,
    _kda_v4_init_dt_bias,
)
from ..nn.loop_gate import (
    SplitLoopGate,
    _symmetric_trapezoidal_ste,
    _validate_budget_betas,
    compute_budget_targets,
    fused_reduce_tensors,
    ht_survival_weight,
    record_split_loop_gate_step_stats,
    resolve_geo_thresholds,
    update_geo_memory_controllers,
)
from ..nn.moe import V3IsoExpMoE
from ..nn.multimodal import AudioConvStem, VisionFrontendV4
from ..nn.norm import (
    AnchorRMSNorm,
    BF16Linear,
    CTRL_BOS_ID,
    CTRL_PAD_ID,
    Linear,
    _ChunkedFP8CrossEntropy,
    _DELTA_H_SOFT_FLOOR_SQ,
    _VALID_CKPT_MODES,
    _fp8_linear_padded,
    _run_bf16_linear,
    _run_stacked_linear_split,
    _sync_bf16_tensor_shadow,
    refresh_all_bf16_shadows,
)
from ..nn.packer import (
    MicroCoda2L,
    MicroCodaBlockCache,
    SubBirkhoffMHC,
    _dense_sdpa_with_sink,
)
from ..nn.pkm import DynPKM, V3DynPKM
from ..nn.sampling import (
    _apply_repetition_penalty,
    _ban_repeat_ngrams,
    sample_next_token,
    validate_sampling_args,
)
from ..nn.slot_pyramid import SlotPyramidAttentionV4
from . import (
    DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS,
    LOOP_OMNI_V5_SEQ_VERSION,
    MODEL_REGISTRY,
    V5_SEQ_MODEL_SPEC,
    V5_SEQ_OPTIM_POLICY,
    register_model,
)
from .loop_omni_v5 import (
    StatelessSwiGLUMixer,
    WideIntraBlockMHA,
)


# ---------------------------------------------------------------------------
# Lazy accessors to `seq-kernels` modules (cached in module globals)
# ---------------------------------------------------------------------------

_CACHED_KDA_RAGGED_FN: Any = None
_CACHED_STREAM_PYR_CLS: Any = None
_CACHED_ROLLING_PYR_STATE_CLS: Any = None


def _get_kda_plus_ragged_forward() -> Any:
    global _CACHED_KDA_RAGGED_FN
    if _CACHED_KDA_RAGGED_FN is None:
        from ..kernels.kda_ragged import kda_plus_ragged_forward
        _CACHED_KDA_RAGGED_FN = kda_plus_ragged_forward
    return _CACHED_KDA_RAGGED_FN


def _get_stream_pyramid_classes() -> tuple[Any, Any]:
    global _CACHED_STREAM_PYR_CLS, _CACHED_ROLLING_PYR_STATE_CLS
    if _CACHED_STREAM_PYR_CLS is None or _CACHED_ROLLING_PYR_STATE_CLS is None:
        from ..nn.stream_pyramid import RollingSlotPyramidState, StreamingSlotPyramidV5
        _CACHED_STREAM_PYR_CLS = StreamingSlotPyramidV5
        _CACHED_ROLLING_PYR_STATE_CLS = RollingSlotPyramidState
    return _CACHED_STREAM_PYR_CLS, _CACHED_ROLLING_PYR_STATE_CLS


_VARIANT_ALIASES: dict[str, str] = {
    "seq_stateless_k1": "seq_stateless_k1",
    "seq0_stateless_k1": "seq_stateless_k1",
    "seq_wide_m4_k1": "seq_wide_m4_k1",
    "seq1_wide_m4_k1": "seq_wide_m4_k1",
    "seq_wide_m4_jump4": "seq_wide_m4_jump4",
    "seq2_wide_m4_jump4": "seq_wide_m4_jump4",
}


# ---------------------------------------------------------------------------
# Zero-Sync Dense Fixed-M Helpers (WideCore MHA, CAP=6 CoreMoE, MicroCoda2L)
# ---------------------------------------------------------------------------

def _wide_intra_mha_dense(
    attn: WideIntraBlockMHA,
    xn_flat: torch.Tensor,  # [N_run * M, d]
    N_run: int,
    M: int,
) -> torch.Tensor:
    """Zero-sync fixed-M `[M x M]` unmasked intra-workspace MHA reusing `WideIntraBlockMHA` weights."""
    S_tot, d = xn_flat.shape
    if S_tot == 0 or N_run == 0:
        return xn_flat
    H, dh = attn.n_head, attn.head_dim
    q_r, k_r, v_r, g_r = _run_stacked_linear_split(
        attn, "_stk_qkvg_bf16", attn._stk_qkvg_linears, xn_flat, (d, d, d, d)
    )
    q = attn.q_norm(q_r.view(N_run, M, H, dh)).transpose(1, 2)  # [N_run, H, M, dh]
    k = attn.k_norm(k_r.view(N_run, M, H, dh)).transpose(1, 2)
    v = v_r.view(N_run, M, H, dh).transpose(1, 2)

    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * attn.attn_scale
    sink_col = attn.sink_sigma.float().view(1, H, 1, 1).expand(N_run, H, M, 1)
    probs = F.softmax(torch.cat([sink_col, scores], dim=-1), dim=-1)[..., 1:]
    o = torch.matmul(probs, v.float()).to(dtype=q.dtype)
    o_flat = o.transpose(1, 2).contiguous().view(S_tot, d) * torch.sigmoid(g_r)
    return _run_bf16_linear(attn.wo, o_flat)


def _moe_cpu_token_indep_apply(
    moe: V3IsoExpMoE,
    x_flat: torch.Tensor,         # [S, d] on CPU
    topk_idx: torch.Tensor,       # [S, topk] int64
    weights: torch.Tensor,        # [S, topk] fp32
    *,
    do_stats: bool,
) -> torch.Tensor:
    """CPU-only token-independent MoE dispatch (guarantees exact 0.0 bit-for-bit causal isolation on CPU)."""
    if do_stats:
        counts, _ = expert_counts_and_offsets(topk_idx.reshape(-1), moe.n_routed)
        moe._step_counts.add_(counts)
        moe._window_counts.add_(counts)
    xf = x_flat.float()
    wg = moe.w_gate[topk_idx].float()
    wu = moe.w_up[topk_idx].float()
    wd = moe.w_down[topk_idx].float()
    g = torch.einsum("sd,skrd->skr", xf, wg)
    u = torch.einsum("sd,skrd->skr", xf, wu)
    y_e = torch.einsum("skr,skdr->skd", F.silu(g) * u, wd)
    y_routed = (y_e * weights.float().unsqueeze(-1)).sum(dim=1).to(dtype=x_flat.dtype)
    if moe.d_shared > 0:
        ys_g = F.linear(xf, moe.w_s_gate.weight.float())
        ys_u = F.linear(xf, moe.w_s_up.weight.float())
        y_shared = F.linear(F.silu(ys_g) * ys_u, moe.w_s_down.weight.float()).to(dtype=x_flat.dtype)
        return y_shared + y_routed
    return y_routed


def _moe_cpu_token_indep_forward(
    moe: V3IsoExpMoE,
    x_flat: torch.Tensor,
    delta_h_feat: torch.Tensor | None,
    *,
    record_stats: bool,
) -> torch.Tensor:
    """Full CPU token-independent `V3IsoExpMoE` forward (zero cross-token SGEMM bucket coupling)."""
    if x_flat.size(0) == 0:
        return x_flat
    do_stats = bool(record_stats and moe.training and torch.is_grad_enabled())
    r_in = x_flat.float() if (delta_h_feat is None) else torch.cat([x_flat, delta_h_feat], dim=-1).float()
    raw_scores = torch.sigmoid(moe.router(r_in))
    sel_scores = raw_scores + moe.expert_bias.unsqueeze(0)
    _, topk_idx = sel_scores.topk(moe.topk, dim=-1)
    raw_sig = raw_scores.gather(1, topk_idx)
    weights = raw_sig if moe.unnorm_gate else (raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6))
    return _moe_cpu_token_indep_apply(moe, x_flat, topk_idx, weights, do_stats=do_stats)


def _run_capped_block_shared_moe_dense(
    moe: V3IsoExpMoE,
    x_flat: torch.Tensor,          # [N_run * M, d]
    dh_flat: torch.Tensor,         # [N_run * M, d]
    N_run: int,
    M: int,
    *,
    cap: int,
    record_stats: bool = True,
    capture_cap_out: list[int] | None = None,
) -> torch.Tensor:
    """Zero-sync fixed-M `CAP`-capped block-shared CoreMoE calling unmodified `kernels.moe`."""
    S_tot, d = x_flat.shape
    E = moe.n_routed
    if S_tot == 0 or N_run == 0:
        return x_flat

    eff_cap = max(moe.topk, min(int(cap), E))
    do_stats = bool(record_stats and moe.training and torch.is_grad_enabled())

    r_in = torch.cat([x_flat, dh_flat], dim=-1).float()
    raw_scores = torch.sigmoid(moe.router(r_in))            # [S_tot, E]
    sel_scores = raw_scores + moe.expert_bias.unsqueeze(0)  # [S_tot, E]

    # Fixed-M block max across all M active slots (ZERO boolean indexing / GPU-CPU sync!)
    blk_max_scores = sel_scores.view(N_run, M, E).amax(dim=1)  # [N_run, E]
    _, blk_pool = blk_max_scores.topk(eff_cap, dim=-1)         # [N_run, eff_cap]

    cand_exp = blk_pool.unsqueeze(1).expand(N_run, M, eff_cap).reshape(S_tot, eff_cap)
    cand_sel = sel_scores.gather(1, cand_exp)
    _, local_idx = cand_sel.topk(moe.topk, dim=-1)
    topk_idx = cand_exp.gather(1, local_idx)  # [S_tot, topk]
    raw_sig = raw_scores.gather(1, topk_idx)
    weights = raw_sig if moe.unnorm_gate else (raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6))

    if capture_cap_out is not None:
        with torch.no_grad():
            oh = torch.zeros((N_run, E), dtype=torch.bool, device=x_flat.device)
            blk_rep = torch.arange(N_run, device=x_flat.device, dtype=torch.int64).repeat_interleave(M).unsqueeze(1).expand_as(topk_idx)
            oh.index_put_((blk_rep.reshape(-1), topk_idx.reshape(-1)), torch.ones(topk_idx.numel(), dtype=torch.bool, device=x_flat.device))
            capture_cap_out.append(int(oh.sum(dim=1).max().item()) if N_run > 0 else 0)

    if not x_flat.is_cuda:
        return _moe_cpu_token_indep_apply(moe, x_flat, topk_idx, weights, do_stats=do_stats)

    if not moe.use_fp8:
        if x_flat.is_cuda and x_flat.dtype == torch.bfloat16:
            ensure_moe_bf16_shadows(moe)
        y_shared = None
        if moe.d_shared > 0:
            y_shared = fused_shared_swiglu_nvrtc(
                x_flat,
                moe.w_s_gate.weight,
                moe.w_s_up.weight,
                moe.w_s_down.weight,
                w_gu_bf16=getattr(moe, "_w_s_gu_bf16", None),
                w_down_bf16=getattr(moe, "_w_s_down_bf16", None),
            )
        return fused_moe_dispatch_swiglu_nvrtc(
            x_flat,
            topk_idx,
            weights,
            moe.w_gate,
            moe.w_up,
            moe.w_down,
            E,
            y_shared=y_shared,
            w_gate_bf16=getattr(moe, "_w_gate_bf16", None),
            w_up_bf16=getattr(moe, "_w_up_bf16", None),
            w_down_bf16=getattr(moe, "_w_down_bf16", None),
            step_counts=moe._step_counts,
            window_counts=moe._window_counts,
            record_stats=do_stats,
        )

    # Selective FP8 fallback
    flat_idx = topk_idx.reshape(-1)
    flat_w = weights.reshape(-1)
    tok_idx = torch.arange(S_tot, device=x_flat.device).repeat_interleave(moe.topk)
    counts, _ = expert_counts_and_offsets(flat_idx, E)
    if do_stats:
        moe._step_counts.add_(counts)
        moe._window_counts.add_(counts)
    order = torch.argsort(flat_idx, stable=True)
    tok_ord = tok_idx[order]
    w_ord = flat_w[order]
    xe = x_flat[tok_ord]
    outs: list[torch.Tensor] = []
    off = 0
    for e_i, c in enumerate(counts.tolist()):
        if c == 0:
            continue
        xs = xe[off : off + c]
        off += c
        g = _fp8_linear_padded(xs, moe.w_gate[e_i])
        u = _fp8_linear_padded(xs, moe.w_up[e_i])
        outs.append(_fp8_linear_padded(F.silu(g) * u, moe.w_down[e_i]))
    out_ord = torch.cat(outs, dim=0) if outs else xe.new_empty((0, d))
    y_routed = torch.zeros_like(x_flat)
    y_routed.index_add_(0, tok_ord, (out_ord.float() * w_ord.float().unsqueeze(-1)).to(dtype=x_flat.dtype))
    if moe.d_shared > 0:
        y_shared = fused_shared_swiglu_nvrtc(
            x_flat,
            moe.w_s_gate.weight,
            moe.w_s_up.weight,
            moe.w_s_down.weight,
            w_gu_bf16=getattr(moe, "_w_s_gu_bf16", None),
            w_down_bf16=getattr(moe, "_w_s_down_bf16", None),
        )
        return y_shared + y_routed
    return y_routed


def _run_micro_coda_syncfree(
    micro_coda: MicroCoda2L,
    h_final: torch.Tensor,          # [N_blk, M, d] (all M slots valid!)
    x_ar_embed: torch.Tensor,       # [N_blk, K, d]
    ar_valid: torch.Tensor | None,  # [N_blk, K] bool or None when K == 1 (all valid)
    blk_doc: torch.Tensor | None,   # [N_blk] int32 (None when K == 1)
    ar_doc: torch.Tensor | None,    # [N_blk, K] int32 (None when K == 1)
    *,
    tril_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync dense `MicroCoda2L` execution (bit-exact with `MicroCoda2L.forward` & `.step`, zero boolean-index syncs!)."""
    N_blk, M, d = h_final.shape
    K = int(x_ar_embed.size(1))
    H, dh = micro_coda.n_head, micro_coda.head_dim
    dt = h_final.dtype
    dev = h_final.device
    if N_blk == 0:
        return h_final.new_empty((0, K, d))

    all_ar_valid = (ar_valid is None)
    if not all_ar_valid:
        assert ar_valid is not None and blk_doc is not None and ar_doc is not None
        ar_same_blk_doc = ar_doc == blk_doc.unsqueeze(1)
        ac_mask = (ar_valid & ar_same_blk_doc)[:, None, :, None].expand(N_blk, 1, K, M)
        if tril_k is None:
            tril_k = torch.tril(torch.ones((1, K, K), dtype=torch.bool, device=dev))
        aa_doc = ar_doc.unsqueeze(2) == ar_doc.unsqueeze(1)
        aa_mask = (tril_k & aa_doc & ar_valid.unsqueeze(1) & ar_valid.unsqueeze(2)).unsqueeze(1)
        ar_full_mask: torch.Tensor | None = torch.cat([ac_mask, aa_mask], dim=-1)  # [N_blk, 1, K, M + K]
        ar_valid_f: torch.Tensor | None = ar_valid.to(dtype=dt).unsqueeze(-1)
    else:
        ar_full_mask = None
        ar_valid_f = None

    h_c = h_final
    x_a = x_ar_embed + micro_coda.p_out[:K].to(dtype=dt).unsqueeze(0)
    n_layers = len(micro_coda.layers)

    for li, layer in enumerate(micro_coda.layers):
        is_last = li == (n_layers - 1)

        # 1. Concept branch projections (all M slots valid -> ZERO boolean indexing!)
        cn = layer.pre_attn_norm(h_c)
        if not is_last:
            qc_r, kc_r, vc_r, gc_r = _run_stacked_linear_split(
                layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, cn, (d, d, d, d)
            )
            qc = layer.q_norm(qc_r.view(N_blk, M, H, dh)).transpose(1, 2)
            kc = layer.k_norm(kc_r.view(N_blk, M, H, dh)).transpose(1, 2)
            vc = vc_r.view(N_blk, M, H, dh).transpose(1, 2)
        else:
            kc_r, vc_r = _run_stacked_linear_split(
                layer, "_stk_kv_bf16", layer._stk_kv_linears, cn, (d, d)
            )
            kc = layer.k_norm(kc_r.view(N_blk, M, H, dh)).transpose(1, 2)
            vc = vc_r.view(N_blk, M, H, dh).transpose(1, 2)
            qc = gc_r = None

        # 2. AR branch projections
        an = layer.pre_attn_norm(x_a)
        qa_r, ka_r, va_r, ga_r = _run_stacked_linear_split(
            layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, an, (d, d, d, d)
        )
        qa = layer.q_norm(qa_r.view(N_blk, K, H, dh)).transpose(1, 2)
        ka = layer.k_norm(ka_r.view(N_blk, K, H, dh)).transpose(1, 2)
        va = va_r.view(N_blk, K, H, dh).transpose(1, 2)

        # 3. Concept-only self-attention + dense FFN (unmasked since all M slots valid!)
        if not is_last:
            assert qc is not None and gc_r is not None
            sc_c = torch.matmul(qc.float(), kc.float().transpose(-2, -1)) * layer.attn_scale
            sink_c = layer.sink_sigma.float().view(1, H, 1, 1).expand(N_blk, H, M, 1)
            pr_c = F.softmax(torch.cat([sink_c, sc_c], dim=-1), dim=-1)[..., 1:]
            oc = torch.matmul(pr_c, vc.float()).to(dtype=dt)
            oc_2d = oc.transpose(1, 2).contiguous().view(N_blk * M, d) * torch.sigmoid(gc_r.reshape(N_blk * M, d))
            hc_2d = h_c.reshape(N_blk * M, d)
            pa = layer.post_attn_norm
            hc_2d = fused_residual_anchor_rmsnorm(
                hc_2d, _run_bf16_linear(layer.wo, oc_2d), pa.weight, eps=pa.eps, init_scale=pa.init_scale
            )
            hc_2d = layer._run_ffn_1d(hc_2d)
            h_c = hc_2d.view(N_blk, M, d)

        # 4. AR attention over [Concept[:M] | AR[:j+1]] + dense FFN (ZERO boolean-index sync!)
        k_cat = torch.cat([kc, ka], dim=2)  # [N_blk, H, M + K, dh]
        v_cat = torch.cat([vc, va], dim=2)
        if ar_full_mask is not None:
            oa = _dense_sdpa_with_sink(qa, k_cat, v_cat, ar_full_mask, layer.sink_sigma, layer.attn_scale)
        else:
            sc_a = torch.matmul(qa.float(), k_cat.float().transpose(-2, -1)) * layer.attn_scale
            sink_a = layer.sink_sigma.float().view(1, H, 1, 1).expand(N_blk, H, K, 1)
            pr_a = F.softmax(torch.cat([sink_a, sc_a], dim=-1), dim=-1)[..., 1:]
            oa = torch.matmul(pr_a, v_cat.float()).to(dtype=dt)

        oa_2d = oa.transpose(1, 2).contiguous().view(N_blk * K, d) * torch.sigmoid(ga_r.reshape(N_blk * K, d))
        xa_2d = x_a.reshape(N_blk * K, d)
        pa = layer.post_attn_norm
        xa_2d = fused_residual_anchor_rmsnorm(
            xa_2d, _run_bf16_linear(layer.wo, oa_2d), pa.weight, eps=pa.eps, init_scale=pa.init_scale
        )
        xa_2d = layer._run_ffn_1d(xa_2d)
        x_a = xa_2d.view(N_blk, K, d)
        if ar_valid_f is not None:
            x_a = x_a * ar_valid_f

    return x_a


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

@dataclass
class LoopOmniV5SeqConfig:
    """Configuration for Loop-Omni v0.5.0-r2 Sequential-in-Time models."""

    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    arch: str = "loop_omni_v5_seq"
    variant: str = "seq_wide_m4_jump4"  # "seq_stateless_k1" | "seq_wide_m4_k1" | "seq_wide_m4_jump4"
    k_max: int = 4
    m_slots: int = 4
    k_va_bypass: int = 16
    jump_target_k: float = 2.5
    jump_warmup_k: float = 1.0
    jump_warmup_steps: int = 200
    jump_tau_lr: float = 0.25
    init_tau_jump: float = 0.5
    boundary_cal_weight: float = 0.0
    max_hist_tokens: int = 4096
    decouple_r0_ctrl: bool = True
    init_b_r0_raw: float = 0.0
    moe_block_cap: int = 6
    mhc_sinkhorn_iters: int = 12
    micro_coda_layers: int = 2
    micro_coda_ffn_dim: int = 768
    stateless_mixer_ffn_dim: int = 384
    prelude_layers: int = 4
    core_layers: int = 4
    coda_layers: int = 1
    loop_steps: int = 4
    anchor_orth_decay: float = 0.0
    kda_rank: int = 64
    d_raw: int = 128
    slot_m_max: int = 1_000_000
    raw_local_window: int = 48
    raw_top_slots: int = 4
    max_raw_tokens: int = 96
    raw_group_size: int = 10
    raw_lambda_route: float = 0.1
    l2_page_size: int = 16
    l2_top_pages: int = 4
    enable_adaptive_l2_pages: bool = True
    l2_page_min_slots: int = 4
    l2_page_max_slots: int = 32
    page_target_rate: float = 0.0625
    page_warmup_rate: float = 0.15
    page_warmup_steps: int = 300
    page_rand_open_prob: float = 0.005
    page_dual_lr: float = 0.03
    page_kp: float = 1.0
    page_gate_bias_init: float = -0.15
    moe_shared: int = 1
    moe_shared_dim: int = 256
    moe_routed_pc: int = 8
    moe_routed_dim: int = 192
    moe_pc_topk: int = 2
    moe_core_shared_dim: int = 768
    moe_routed_core: int = 26
    moe_core_routed_dim: int = 128
    moe_core_topk: int = 4
    moe_core_unnorm_gate: bool = True
    pkm_grid: int = 128
    pkm_key_dim: int = 64
    pkm_val_dim: int = 256
    pkm_topk: int = 8
    pkm_bias_lr: float = 0.005
    vision_rope_base: float = 100.0
    tie_embeddings: bool = True
    grad_checkpoint: bool = False
    ckpt_mode: str = "none"
    router_bias_lr: float = 0.002
    core_lr_scale: float = 0.5
    enable_slot_compression: bool = True
    enable_core_skip: bool = True
    enable_raw_expand: bool = True
    enable_l2_fetch_gate: bool = True
    enable_multimodal: bool = True
    loop_max_steps: int = 8
    loop_target_depth: float = 2.5
    loop_warmup_depth: float = 4.0
    loop_warmup_steps: int = 300
    loop_explore_prob: float = 0.05
    loop_dual_lr: float = 0.03
    loop_kp: float = 1.0
    slot_target_rate: float = 0.125
    slot_warmup_rate: float = 0.35
    slot_warmup_steps: int = 300
    slot_rand_open_prob: float = 0.02
    slot_dual_lr: float = 0.03
    slot_kp: float = 1.0
    slot_s_cap_ratio: float = 4.0
    bw_target_rate: float = 0.15
    bw_warmup_rate: float = 0.35
    bw_warmup_steps: int = 300
    bw_explore_prob: float = 0.05
    bw_dual_lr: float = 0.03
    bw_kp: float = 1.0
    raw_drop_prob: float = 0.15
    fp8_core_moe_and_head: bool = False
    adamw_lr_scale: float = 0.125
    pkm_table_lr_scale: float = 5.0
    pkm_bias_clamp: float = 1.5
    adamw_eps: float = 1e-8
    bias_clamp: float = 2.0
    bos_id: int | None = None

    @property
    def is_wide(self) -> bool:
        return self.variant in ("seq_wide_m4_k1", "seq_wide_m4_jump4")

    @property
    def m_max(self) -> int:
        return int(self.m_slots)

    @property
    def n_eff_layers(self) -> int:
        if self.is_wide:
            return self.prelude_layers + 1 + self.loop_steps * self.core_layers + self.micro_coda_layers
        return self.prelude_layers + self.loop_steps * self.core_layers + self.coda_layers

    def slot_cfg_view(self) -> SimpleNamespace:
        """Proxy config for `SlotPyramidAttentionV4` where `.m_max` is L1 slot capacity (`slot_m_max`)."""
        return SimpleNamespace(
            n_embd=self.n_embd,
            n_head=self.n_head,
            head_dim=self.head_dim,
            d_raw=self.d_raw,
            m_max=self.slot_m_max,
            raw_local_window=self.raw_local_window,
            raw_top_slots=self.raw_top_slots,
            max_raw_tokens=self.max_raw_tokens,
            raw_group_size=self.raw_group_size,
            raw_lambda_route=self.raw_lambda_route,
            l2_page_size=self.l2_page_size,
            l2_top_pages=self.l2_top_pages,
            enable_adaptive_l2_pages=self.enable_adaptive_l2_pages,
            l2_page_min_slots=self.l2_page_min_slots,
            l2_page_max_slots=self.l2_page_max_slots,
            slot_s_cap_ratio=self.slot_s_cap_ratio,
            raw_drop_prob=self.raw_drop_prob,
        )

    def __post_init__(self) -> None:
        if self.variant not in _VARIANT_ALIASES:
            raise ValueError(f"LoopOmniV5SeqConfig: invalid variant={self.variant!r}")
        self.variant = _VARIANT_ALIASES[self.variant]
        if self.variant == "seq_stateless_k1":
            self.k_max = 1
            self.m_slots = 1
            self.jump_target_k = 1.0
        elif self.variant == "seq_wide_m4_k1":
            self.k_max = 1
            self.jump_target_k = 1.0
        if abs(float(self.anchor_orth_decay)) > 0.0:
            raise ValueError("LoopOmniV5SeqConfig: anchor_orth_decay must be 0.0")
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniV5SeqConfig: n_embd / n_head must equal head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniV5SeqConfig: n_embd and head_dim must be multiples of 16")
        if self.d_raw != 2 * self.head_dim:
            raise ValueError("LoopOmniV5SeqConfig: d_raw must equal 2 * head_dim")
        if self.k_max < 1 or self.m_slots < 1 or self.k_va_bypass < 1:
            raise ValueError("LoopOmniV5SeqConfig: k_max, m_slots, k_va_bypass must be >= 1")
        if self.moe_block_cap < self.moe_core_topk:
            raise ValueError("LoopOmniV5SeqConfig: moe_block_cap must be >= moe_core_topk")
        if self.ckpt_mode not in _VALID_CKPT_MODES:
            raise ValueError(f"LoopOmniV5SeqConfig: invalid ckpt_mode={self.ckpt_mode!r}")


# ---------------------------------------------------------------------------
# 2. Sub-blocks: Prelude KDA+MoE, TokenExpander1ToM, Stateless/Wide Core, Stateless Coda
# ---------------------------------------------------------------------------

class _SeqKdaMoEBlock(nn.Module):
    """4L Prelude KDA+ + PC MoE block."""

    def __init__(self, cfg: LoopOmniV5SeqConfig) -> None:
        super().__init__()
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.attn = KDAPlusAttentionV4(cfg)
        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=cfg.moe_shared_dim,
            n_routed=cfg.moe_routed_pc,
            d_routed=cfg.moe_routed_dim,
            topk=cfg.moe_pc_topk,
            is_core=False,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=False,
        )


class _SeqStatelessCoreBlock(nn.Module):
    """`seq_stateless_k1` Core block: L0 SlotPyramid + CoreMoE; L1-L3 StatelessSwiGLUMixer + CoreMoE."""

    def __init__(self, cfg: LoopOmniV5SeqConfig, *, is_slot_layer: bool) -> None:
        super().__init__()
        self.is_slot_layer = bool(is_slot_layer)
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if self.is_slot_layer:
            self.attn: nn.Module = SlotPyramidAttentionV4(cfg.slot_cfg_view())
        else:
            self.attn = StatelessSwiGLUMixer(cfg.n_embd, ffn_dim=cfg.stateless_mixer_ffn_dim)
        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=cfg.moe_core_shared_dim,
            n_routed=cfg.moe_routed_core,
            d_routed=cfg.moe_core_routed_dim,
            topk=cfg.moe_core_topk,
            is_core=True,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=bool(cfg.moe_core_unnorm_gate),
        )


class _SeqStatelessCodaBlock(nn.Module):
    """`seq_stateless_k1` 1L Stateless Coda: StatelessSwiGLUMixer + PC MoE (ZERO KDA+ in Coda!)."""

    def __init__(self, cfg: LoopOmniV5SeqConfig) -> None:
        super().__init__()
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)
        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.attn = StatelessSwiGLUMixer(cfg.n_embd, ffn_dim=cfg.stateless_mixer_ffn_dim)
        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=cfg.moe_shared_dim,
            n_routed=cfg.moe_routed_pc,
            d_routed=cfg.moe_routed_dim,
            topk=cfg.moe_pc_topk,
            is_core=False,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=False,
        )


class TokenExpander1ToM(nn.Module):
    """1L lightweight `1 -> M` workspace expander with exact `e_anchor` residual on all `M` slots."""

    def __init__(
        self,
        d_model: int,
        m_slots: int = 4,
        *,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.m_slots = max(1, int(m_slots))
        md = self.m_slots * self.d_model

        self.pre_exp_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.w_exp_up = BF16Linear(self.d_model, md, bias=False)
        self.w_exp_gate = BF16Linear(self.d_model, md, bias=False)
        self.slot_embed = nn.Parameter(torch.empty((self.m_slots, self.d_model), dtype=torch.float32))
        self.post_exp_norm = AnchorRMSNorm(self.d_model, init_scale=float(init_scale))

        self._stk_ug_linears = (self.w_exp_up, self.w_exp_gate)
        self._stacked_linear_specs = (("_stk_ug_bf16", self._stk_ug_linears),)
        self.init_weights()

    def init_weights(self, res_std: float = 0.02) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.pre_exp_norm.weight)
            nn.init.zeros_(self.post_exp_norm.weight)
            nn.init.normal_(self.w_exp_up.weight, mean=0.0, std=res_std)
            nn.init.normal_(self.w_exp_gate.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.slot_embed, mean=0.0, std=0.02)

    def forward(self, e_anchor: torch.Tensor) -> torch.Tensor:
        """Expand `e_anchor [N, d]` -> `H_0 [N, M, d]` with exact `e_anchor` residual on all slots."""
        N, d = e_anchor.shape
        M = self.m_slots
        if N == 0:
            return e_anchor.new_empty((0, M, d))
        md = M * d
        xn = self.pre_exp_norm(e_anchor)
        u_flat, g_flat = _run_stacked_linear_split(
            self, "_stk_ug_bf16", self._stk_ug_linears, xn, (md, md)
        )
        delta = (torch.sigmoid(g_flat) * u_flat).view(N, M, d) + self.slot_embed.to(dtype=e_anchor.dtype).unsqueeze(0)
        base = e_anchor.unsqueeze(1).expand(N, M, d).reshape(N * M, d)
        pe = self.post_exp_norm
        h0 = fused_residual_anchor_rmsnorm(
            base, delta.reshape(N * M, d), pe.weight, eps=pe.eps, init_scale=pe.init_scale
        )
        return h0.view(N, M, d)


class _SeqWideCoreBlock(nn.Module):
    """Wide Working-Memory Core block (`M=4`): L0 pooled SlotPyramid + slot gate; L1-L3 WideIntraBlockMHA + SubBirkhoffMHC."""

    def __init__(self, cfg: LoopOmniV5SeqConfig, *, is_mem_layer: bool) -> None:
        super().__init__()
        self.is_mem_layer = bool(is_mem_layer)
        self.m_slots = int(cfg.m_slots)
        self.moe_block_cap = int(cfg.moe_block_cap)
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if self.is_mem_layer:
            self.attn: nn.Module = SlotPyramidAttentionV4(cfg.slot_cfg_view())
            self.q_pool_logits = nn.Parameter(torch.zeros(self.m_slots, dtype=torch.float32))
            self.w_mgate = BF16Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.b_mem_slot = nn.Parameter(torch.zeros((self.m_slots, cfg.n_embd), dtype=torch.float32))
            self.mhc_attn: SubBirkhoffMHC | None = None
            self.mhc_moe: SubBirkhoffMHC | None = None
        else:
            self.attn = WideIntraBlockMHA(cfg.n_embd, cfg.n_head, cfg.head_dim)
            self.mhc_attn = SubBirkhoffMHC(self.m_slots, n_iters=cfg.mhc_sinkhorn_iters)
            self.mhc_moe = SubBirkhoffMHC(self.m_slots, n_iters=cfg.mhc_sinkhorn_iters)

        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=cfg.moe_core_shared_dim,
            n_routed=cfg.moe_routed_core,
            d_routed=cfg.moe_core_routed_dim,
            topk=cfg.moe_core_topk,
            is_core=True,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=bool(cfg.moe_core_unnorm_gate),
        )


# ---------------------------------------------------------------------------
# 3. Persistent Rolling Stream State (TBTT + Streaming Decode)
# ---------------------------------------------------------------------------

@dataclass
class RollingStreamState:
    """Persistent per-lane state for `B` parallel streams across TBTT windows & streaming decode."""

    batch_size: int
    prelude_kda_states: list[torch.Tensor]          # len = prelude_layers, [B, H, dh, dh] fp32
    prelude_dwconv_states: list[torch.Tensor]       # len = prelude_layers, [B, 3*d, 3]
    pyramid_state: Any                              # RollingSlotPyramidState
    last_doc_id: torch.Tensor                       # [B] int32
    last_t_phys: torch.Tensor                       # [B] fp32
    has_any: torch.Tensor                           # [B] bool
    pos_global: torch.Tensor                        # [B] int64
    # Streaming decode jump state (active between `prefill` and `step_decode`)
    micro_coda_caches: list[MicroCodaBlockCache | None] = field(default_factory=list)
    pending_x_embeds: list[list[torch.Tensor]] = field(default_factory=list)
    pending_doc_ids: list[list[int]] = field(default_factory=list)
    pending_mod_ids: list[list[int]] = field(default_factory=list)
    pending_reset_flags: list[list[bool]] = field(default_factory=list)
    pending_dt_vals: list[list[float]] = field(default_factory=list)
    # Streaming decode telemetry
    decode_tokens_total: int = 0
    decode_core_calls: int = 0
    decode_jump_lengths: list[int] = field(default_factory=list)
    active_jump_len: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. Unified Sequential-in-Time Model (`LoopOmniV5SeqModel`)
# ---------------------------------------------------------------------------

class LoopOmniV5SeqModel(nn.Module):
    """Loop-Omni v0.5.0-r2 Sequential-in-Time model supporting all 3 orthogonal variants:
    `seq_stateless_k1`, `seq_wide_m4_k1`, and `seq_wide_m4_jump4`.
    """

    _is_loop_omni_v5_seq: bool = True
    model_spec = V5_SEQ_MODEL_SPEC

    def __init__(self, cfg: LoopOmniV5SeqConfig, compute_dtype: torch.dtype | None = None) -> None:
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
        H = cfg.n_head
        dh = cfg.head_dim
        d_raw = cfg.d_raw
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        # 1. Shared vocabulary + multimodal frontend + 3 modality norms
        self.wte = nn.Embedding(cfg.vocab_size, d)
        self.vision_stem = VisionFrontendV4(
            d, H, dh, rope_base=cfg.vision_rope_base, init_scale=beta_dl
        )
        self.audio_stem = AudioConvStem(d)
        self.text_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.vis_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.aud_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 2. 4L Prelude (KDA+ + PC MoE, DynPKM #1 @ L2)
        self.prelude = nn.ModuleList([_SeqKdaMoEBlock(cfg) for _ in range(cfg.prelude_layers)])
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 3. Global L0 raw MQA projection (shared with StreamingSlotPyramidV5)
        self.w_raw_mqa = BF16Linear(d, d_raw, bias=False)
        self.k_raw_norm = AnchorRMSNorm(d_raw // 2, init_scale=1.0)

        # 4. SplitLoopGate with decoupled r=0 controller (`decouple_r0_ctrl=True`)
        self.loop_gate = SplitLoopGate(
            d,
            explore_prob=cfg.loop_explore_prob,
            n_modalities=3,
            init_alpha=0.35,
            init_b_ctrl=1.6,
            init_lambda=0.002,
            decouple_r0_ctrl=bool(cfg.decouple_r0_ctrl),
            init_b_r0_raw=float(cfg.init_b_r0_raw),
        )

        # 3-axis geometric memory thresholds + zero-param first-order tau_jump buffer
        self.register_buffer("tau_cold", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_hot", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_bw", torch.full((), -1.5, dtype=torch.float32))
        self.register_buffer("tau_jump", torch.full((), float(cfg.init_tau_jump), dtype=torch.float32))

        # Per-step non-persistent tau_jump accumulators (DDP-reducible, zero .item() sync)
        self.register_buffer("_step_jump_k_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_jump_blk_cnt", torch.zeros((), dtype=torch.float32), persistent=False)

        # Shared non-persistent per-forward telemetry buffers (DDP-reducible via extract_probes_ddp)
        self.register_buffer("_last_loop_depth_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_va_to_text_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_va_to_text_den", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)

        # 5. Variant-specific Expander + 4L Core + Coda/MicroCoda
        if cfg.is_wide:
            self.expander: TokenExpander1ToM | None = TokenExpander1ToM(
                d, m_slots=cfg.m_slots, init_scale=beta_dl
            )
            self.core: nn.ModuleList = nn.ModuleList([
                _SeqWideCoreBlock(cfg, is_mem_layer=(i == 0))
                for i in range(cfg.core_layers)
            ])
            self.coda: nn.ModuleList | None = None
            self.micro_coda: MicroCoda2L | None = MicroCoda2L(
                d,
                H,
                dh,
                k_max=cfg.k_max,
                m_max=cfg.m_slots,
                n_layers=cfg.micro_coda_layers,
                ffn_dim=cfg.micro_coda_ffn_dim,
                init_scale=beta_dl,
            )
        else:
            self.expander = None
            self.core = nn.ModuleList([
                _SeqStatelessCoreBlock(cfg, is_slot_layer=(i == 0))
                for i in range(cfg.core_layers)
            ])
            self.coda = nn.ModuleList([_SeqStatelessCodaBlock(cfg) for _ in range(cfg.coda_layers)])
            self.micro_coda = None

        # 6. Global shared V3DynPKM
        if cfg.pkm_grid > 0:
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

        # 7. Output norm & tied lm_head
        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        self.register_buffer("_opt_step", torch.zeros((), dtype=torch.long))
        self.last_probes: dict[str, torch.Tensor] = {}
        self.last_kda_carry: dict[str, Any] | None = None

        # Diagnostic capture hooks (off by default -> zero overhead)
        self._capture_diagnostics: bool = False
        self._last_token_pred_counts: torch.Tensor | None = None
        self._last_jump_lengths: list[int] = []
        self._last_h_0_list: list[torch.Tensor] = []
        self._last_h_final_list: list[torch.Tensor] = []
        self._last_va_bypass_count: int = 0
        self._last_core_call_count: int = 0
        self._last_max_expert_unions: list[int] = []

        # Non-submodule cached wrapper for StreamingSlotPyramidV5 (zero duplicate state_dict keys!)
        object.__setattr__(self, "_stream_pyramid_obj", None)

        self._kda_modules: tuple[KDAPlusAttentionV4, ...] = tuple(
            m for m in self.modules() if isinstance(m, KDAPlusAttentionV4)
        )
        self._slot_modules: tuple[SlotPyramidAttentionV4, ...] = tuple(
            m for m in self.modules() if isinstance(m, SlotPyramidAttentionV4)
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
    def stream_pyramid(self) -> Any:
        """Return zero-duplicate-weight `StreamingSlotPyramidV5` wrapping `core[0].attn`, `w_raw_mqa`, `k_raw_norm`."""
        obj = self.__dict__.get("_stream_pyramid_obj")
        if obj is None:
            StreamPyrCls, _ = _get_stream_pyramid_classes()
            l0_attn = self.core[0].attn
            assert isinstance(l0_attn, SlotPyramidAttentionV4)
            obj = StreamPyrCls(
                l0_attn,
                self.w_raw_mqa,
                self.k_raw_norm,
                max_hist_tokens=int(self.cfg.max_hist_tokens),
            )
            object.__setattr__(self, "_stream_pyramid_obj", obj)
        return obj

    # ----- Properties, stage flags, init, parameter ledger -----

    def alpha_loop(self) -> torch.Tensor:
        return self.loop_gate.alpha_loop()

    def loop_depth_slope(self) -> torch.Tensor:
        return self.loop_gate.loop_depth_slope()

    def loop_r0_bias(self) -> torch.Tensor:
        return self.loop_gate.loop_r0_bias()

    def w_beta_loop(self) -> torch.Tensor:
        return self.loop_gate.w_beta_loop()

    @property
    def ckpt_mode(self) -> str:
        if self._ckpt_mode_override is not None:
            return self._ckpt_mode_override
        if self.cfg.ckpt_mode != "none":
            return self.cfg.ckpt_mode
        return "all" if self.cfg.grad_checkpoint else "none"

    def set_ckpt_mode(self, mode: str) -> None:
        if mode not in _VALID_CKPT_MODES:
            raise ValueError(f"Invalid ckpt_mode={mode!r}, expected one of {_VALID_CKPT_MODES}")
        self._ckpt_mode_override = mode
        self.cfg.ckpt_mode = mode
        self.cfg.grad_checkpoint = (mode != "none")

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

    def enable_fp8(self) -> None:
        for blk in self.core:
            blk.moe.use_fp8 = True
        self.lm_head.use_fp8 = True
        self.matmul_fp8 = True

    set_selective_fp8 = enable_fp8

    def sync_stage_trainable_flags(self) -> None:
        mm_on = bool(self.cfg.enable_multimodal)
        for mod in (self.vision_stem, self.audio_stem, self.vis_norm, self.aud_norm):
            for p in mod.parameters():
                p.requires_grad_(mm_on)

        self.loop_gate.set_trainable(bool(self.cfg.enable_core_skip))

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
            elif name.endswith(".a_log"):
                with torch.no_grad():
                    p.copy_(_kda_v4_init_a_log(self.cfg.n_head, dtype=p.dtype, device=p.device))
            elif name.endswith(".a_bias"):
                with torch.no_grad():
                    p.copy_(_kda_v4_init_dt_bias(self.cfg.n_head, self.cfg.head_dim, dtype=p.dtype, device=p.device))
            elif name.endswith(".w_dt") or name.endswith(".w_n"):
                nn.init.constant_(p, -3.0)
            elif name.endswith(".dt_scale") or name.endswith(".ssmax_gamma"):
                nn.init.zeros_(p)
            elif name.endswith(".sink_sigma") or name.endswith(".theta_raw"):
                nn.init.constant_(p, -2.0)
            elif name.endswith(".beta0") or name.endswith(".beta1"):
                nn.init.ones_(p)
            elif ("conv_stem.conv" in name or "conv_stem.proj" in name or "audio_stem.conv" in name) and name.endswith(".weight"):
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

        with torch.no_grad():
            self.loop_gate.init_weights()
            self.tau_cold.fill_(1.0)
            self.tau_hot.fill_(1.0)
            self.tau_bw.fill_(-1.5)
            self.tau_jump.fill_(float(self.cfg.init_tau_jump))
            self._step_jump_k_sum.zero_()
            self._step_jump_blk_cnt.zero_()
            for sm in self._slot_modules:
                sm.k_var_ema.fill_(float(2 * sm.head_dim))
                sm.slot_var_ema.fill_(float(2 * sm.head_dim))
            if self.dyn_pkm is not None:
                self.dyn_pkm.log_scale.fill_(math.log(4.0))
                nn.init.zeros_(self.dyn_pkm.read_gate.bias)
                self.dyn_pkm.bias1.zero_()
                self.dyn_pkm.bias2.zero_()
                self.dyn_pkm.slot_bias.zero_()
                self.dyn_pkm.q_mean_pre.zero_()
                self.dyn_pkm.q_mean_core.zero_()
            if self.expander is not None:
                self.expander.init_weights(res_std=res_std)
            if self.micro_coda is not None:
                self.micro_coda.init_weights(res_std=res_std)
            if self.cfg.is_wide:
                for blk in self.core:
                    assert isinstance(blk, _SeqWideCoreBlock)
                    if blk.is_mem_layer:
                        blk.q_pool_logits.zero_()
                        nn.init.normal_(blk.w_mgate.weight, mean=0.0, std=0.02)
                        blk.b_mem_slot.zero_()
                    else:
                        assert blk.mhc_attn is not None and blk.mhc_moe is not None
                        blk.mhc_attn.init_weights()
                        blk.mhc_moe.init_weights()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

    def param_ledger(self) -> dict[str, int]:
        seen: set[int] = set()

        def _cnt(*mods_or_params: nn.Module | nn.Parameter | None) -> int:
            tot = 0
            for item in mods_or_params:
                if item is None:
                    continue
                if isinstance(item, nn.Parameter):
                    if id(item) not in seen:
                        seen.add(id(item))
                        tot += item.numel()
                else:
                    for p in item.parameters():
                        if id(p) not in seen:
                            seen.add(id(p))
                            tot += p.numel()
            return tot

        emb = _cnt(self.wte, self.lm_head)
        vis = _cnt(self.vision_stem)
        aud = _cnt(self.audio_stem)
        prelude = _cnt(self.prelude)
        expander = _cnt(self.expander)
        core_l0 = _cnt(self.core[0], self.w_raw_mqa, self.k_raw_norm)
        core_rest = _cnt(*self.core[1:])
        coda_or_mc = _cnt(self.micro_coda if self.cfg.is_wide else self.coda)
        pkm = _cnt(self.dyn_pkm)
        norms_and_loop = _cnt(
            self.text_norm, self.vis_norm, self.aud_norm, self.prelude_norm, self.norm_f, self.loop_gate
        )
        total = self.num_params()
        return {
            "total": total,
            "waking": total,
            "non_emb": total - emb,
            "emb": emb,
            "vision": vis,
            "audio": aud,
            "prelude": prelude,
            "expander": expander,
            "core_l0_mem_and_raw": core_l0,
            "core_rest_3l": core_rest,
            "coda": coda_or_mc,
            "dyn_pkm": pkm,
            "norms_and_loop": norms_and_loop,
        }

    def estimate_active_weight_bytes_per_tok(self) -> dict[str, Any]:
        total = self.num_params()
        lp = self.last_probes

        def _lp_val(key: str, default: float) -> float:
            v = lp.get(key)
            if torch.is_tensor(v) and v.numel() == 1:
                fv = float(v.detach().float().item())
                if math.isfinite(fv) and fv >= 0.0:
                    return fv
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) >= 0.0:
                return float(v)
            return float(default)

        eff_depth = _lp_val("depth_mean", float(self.cfg.loop_target_depth))
        default_k = float(self.cfg.jump_target_k) if self.cfg.k_max > 1 else 1.0
        eff_k = max(1.0, _lp_val("mean_k_jump", _lp_val("mean_k_text", default_k)))
        eff_m = float(self.cfg.m_slots)

        pc_frac = float(self.cfg.moe_pc_topk) / float(max(1, self.cfg.moe_routed_pc))
        if self.cfg.is_wide:
            blk_cap = min(self.cfg.moe_block_cap, self.cfg.moe_routed_core)
            core_exp_frac = float(blk_cap) / float(max(1, self.cfg.moe_routed_core))
        else:
            core_exp_frac = float(self.cfg.moe_core_topk) / float(max(1, self.cfg.moe_routed_core))

        seen: set[int] = set()
        per_tok_params = 0.0
        per_jump_pre = 0.0
        per_jump_core_1r = 0.0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = float(p.numel())
            if name.startswith("vision_stem.") or name.startswith("audio_stem.") or name.startswith("vis_norm.") or name.startswith("aud_norm."):
                continue
            if name.startswith("micro_coda.") or name.startswith("coda.") or name in ("wte.weight", "lm_head.weight", "norm_f.weight", "text_norm.weight"):
                frac = pc_frac if p.ndim == 3 else 1.0
                per_tok_params += n * frac
            elif name.startswith("core."):
                frac = core_exp_frac if p.ndim == 3 else 1.0
                per_jump_core_1r += n * frac
            elif name.startswith("prelude."):
                frac = pc_frac if p.ndim == 3 else 1.0
                per_jump_pre += n * frac
            else:
                per_jump_pre += n

        core_active_per_tok = (eff_depth * per_jump_core_1r) / eff_k
        active_total = per_tok_params + (per_jump_pre / eff_k) + core_active_per_tok
        bpp = 2.0 if self.compute_dtype in (torch.bfloat16, torch.float16) else 4.0
        return {
            "total_params": int(total),
            "waking_params": int(total),
            "active_params_per_tok": round(active_total, 2),
            "core_active_params_per_tok": round(core_active_per_tok, 2),
            "bytes_per_param": bpp,
            "depth_mean": round(eff_depth, 4),
            "mean_k_jump": round(eff_k, 4),
            "mean_k": round(eff_k, 4),
            "mean_m": round(eff_m, 4),
            "moe_block_cap": int(self.cfg.moe_block_cap) if self.cfg.is_wide else int(self.cfg.moe_core_topk),
            "est_active_weight_mb_per_tok": round(active_total * bpp / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_bf16": round(active_total * 2.0 / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_w4": round(active_total * 0.5 / float(1024 ** 2), 4),
        }

    def refresh_bf16_shadows(self) -> None:
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    @contextmanager
    def eval_bf16_cache(self):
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

    def _dummy_tie(self, ref: torch.Tensor, *mods_or_params: nn.Module | nn.Parameter | None) -> torch.Tensor:
        if not torch.is_grad_enabled():
            return ref.new_zeros((), dtype=ref.dtype)
        acc = ref.new_zeros((), dtype=torch.float32)
        for item in mods_or_params:
            if item is None:
                continue
            if isinstance(item, nn.Parameter):
                if item.requires_grad:
                    acc = acc + item.float().sum() * 0.0
            else:
                for p in item.parameters():
                    if p.requires_grad:
                        acc = acc + p.float().sum() * 0.0
        return acc.to(dtype=ref.dtype)

    def _apply_norm_f_nohook(self, h: torch.Tensor) -> torch.Tensor:
        """Apply exact `self.norm_f` math WITHOUT triggering `norm_f` forward hooks (keeps `longbook.py` hook clean!)."""
        nf = self.norm_f
        h_f = h.float()
        rms_inv = torch.rsqrt(h_f.pow(2).mean(dim=-1, keepdim=True) + float(nf.eps))
        scale = float(nf.init_scale) + nf.weight.detach().float()
        return (h_f * rms_inv * scale).to(dtype=h.dtype)

    def _project_logits(self, out_h: torch.Tensor) -> torch.Tensor:
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if self.cfg.tie_embeddings:
            wte_c = (
                wte_cached
                if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                else self.wte.weight.to(dtype=out_h.dtype)
            )
            return F.linear(out_h, wte_c)
        return self.lm_head(out_h)

    def _compute_ce_loss(
        self,
        out_h: torch.Tensor,
        targets: torch.Tensor,
        *,
        grad_scale: float | None = None,
    ) -> torch.Tensor:
        d = self.cfg.n_embd
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight
        wte_cached = getattr(self, "_eval_wte_cache", None)
        can_fp8_ce = (
            self.matmul_fp8
            and out_h.is_cuda
            and out_h.dtype in (torch.bfloat16, torch.float16)
            and (int(lm_weight.size(0)) & 15) == 0
            and (int(lm_weight.size(1)) & 15) == 0
        )
        if can_fp8_ce:
            return _ChunkedFP8CrossEntropy.apply(
                out_h.reshape(-1, d), lm_weight, targets.reshape(-1), int(self.ce_chunk_size), grad_scale
            )
        wte_bf16 = (
            wte_cached
            if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
            else (
                _sync_bf16_tensor_shadow(
                    self, "_wte_bf16_shadow", "_wte_bf16_ver", lm_weight, out_h.dtype, only_if_stale=True
                )
                if self.cfg.tie_embeddings
                else None
            )
        )
        return fused_cross_entropy_linear(
            out_h.reshape(-1, d),
            lm_weight,
            targets.reshape(-1),
            chunk_size=self.ce_chunk_size,
            ignore_index=-100,
            grad_scale=grad_scale,
            weight_bf16=wte_bf16,
        )

    def _resolve_geo_thresholds(
        self,
        *,
        eff_beta_cold: float,
        beta_hot: float,
        beta_bw: float,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return resolve_geo_thresholds(
            self.tau_cold, self.tau_hot, self.tau_bw,
            eff_beta_cold=eff_beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )

    def _budget_targets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_budget_targets(
            self._opt_step,
            self.cfg,
            n_slot=max(1, len(self._slot_modules)),
            n_coda_slot=0,
        )

    def _jump_target_k(self) -> torch.Tensor:
        """Pure-tensor warmup schedule for `K_target(step)` (`jump_warmup_k -> jump_target_k` over `jump_warmup_steps`)."""
        step_f = self._opt_step.float()
        if int(self.cfg.k_max) <= 1:
            return step_f.new_full((), 1.0)
        wu = int(self.cfg.jump_warmup_steps)
        if wu <= 0:
            return step_f.new_full((), float(self.cfg.jump_target_k))
        prog = (step_f / float(wu)).clamp(0.0, 1.0)
        return float(self.cfg.jump_warmup_k) + prog * float(self.cfg.jump_target_k - self.cfg.jump_warmup_k)

    def _compute_mhc_mats(self) -> list[torch.Tensor]:
        """Compute `[M, M]` doubly-stochastic Sinkhorn matrices ONCE per window (eliminates per-step Sinkhorn storm!)."""
        if not self.cfg.is_wide:
            return []
        M = int(self.cfg.m_slots)
        mats: list[torch.Tensor] = []
        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk, _SeqWideCoreBlock)
            assert blk.mhc_attn is not None and blk.mhc_moe is not None
            mats.append(blk.mhc_attn.compute_table()[M - 1])  # [M, M] fp32
            mats.append(blk.mhc_moe.compute_table()[M - 1])   # [M, M] fp32
        return mats

    # ----- Rolling Stream State Lifecycle -----

    def empty_rolling_state(
        self,
        batch_size: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> RollingStreamState:
        """Allocate fresh zero-initialized `RollingStreamState` for `B` persistent lanes."""
        B = int(batch_size)
        dev = device if device is not None else next(self.parameters()).device
        dt = dtype if dtype is not None else self.compute_dtype
        H, dh, d = self.cfg.n_head, self.cfg.head_dim, self.cfg.n_embd
        n_pre = len(self.prelude)
        pyr_st = self.stream_pyramid.empty_state(B, device=dev, dtype=dt)
        return RollingStreamState(
            batch_size=B,
            prelude_kda_states=[torch.zeros((B, H, dh, dh), dtype=torch.float32, device=dev) for _ in range(n_pre)],
            prelude_dwconv_states=[torch.zeros((B, 3 * d, 3), dtype=dt, device=dev) for _ in range(n_pre)],
            pyramid_state=pyr_st,
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=dev),
            last_t_phys=torch.zeros((B,), dtype=torch.float32, device=dev),
            has_any=torch.zeros((B,), dtype=torch.bool, device=dev),
            pos_global=torch.zeros((B,), dtype=torch.int64, device=dev),
            micro_coda_caches=[None for _ in range(B)],
            pending_x_embeds=[[] for _ in range(B)],
            pending_doc_ids=[[] for _ in range(B)],
            pending_mod_ids=[[] for _ in range(B)],
            pending_reset_flags=[[] for _ in range(B)],
            pending_dt_vals=[[] for _ in range(B)],
            decode_tokens_total=0,
            decode_core_calls=0,
            decode_jump_lengths=[],
            active_jump_len=[0 for _ in range(B)],
        )

    def reset_rolling_lanes(
        self,
        state: RollingStreamState,
        reset_lane_mask: torch.Tensor,
    ) -> RollingStreamState:
        """Out-of-place selective lane reset (preserves all other lanes & autograd safety)."""
        mask = reset_lane_mask.reshape(state.batch_size).to(device=state.last_doc_id.device, dtype=torch.bool)
        if not bool(mask.any().item()):
            return state
        m4 = mask.view(-1, 1, 1, 1)
        m3 = mask.view(-1, 1, 1)
        new_kda = [torch.where(m4, torch.zeros_like(s), s) for s in state.prelude_kda_states]
        new_dw = [torch.where(m3, torch.zeros_like(c), c) for c in state.prelude_dwconv_states]
        new_pyr = self.stream_pyramid.reset_lanes(state.pyramid_state, mask)
        new_doc = torch.where(mask, torch.full_like(state.last_doc_id, -1), state.last_doc_id)
        new_tp = torch.where(mask, torch.zeros_like(state.last_t_phys), state.last_t_phys)
        new_has = torch.where(mask, torch.zeros_like(state.has_any), state.has_any)
        new_pos = torch.where(mask, torch.zeros_like(state.pos_global), state.pos_global)
        mc_caches = list(state.micro_coda_caches)
        pend_x = [list(v) for v in state.pending_x_embeds]
        pend_d = [list(v) for v in state.pending_doc_ids]
        pend_m = [list(v) for v in state.pending_mod_ids]
        pend_r = [list(v) for v in state.pending_reset_flags]
        pend_t = [list(v) for v in state.pending_dt_vals]
        act_jl = list(state.active_jump_len)
        for bi in mask.nonzero(as_tuple=False).reshape(-1).tolist():
            if bi < len(mc_caches):
                mc_caches[bi] = None
            if bi < len(pend_x):
                pend_x[bi] = []
                pend_d[bi] = []
                pend_m[bi] = []
                pend_r[bi] = []
                pend_t[bi] = []
            if bi < len(act_jl):
                act_jl[bi] = 0
        return RollingStreamState(
            batch_size=state.batch_size,
            prelude_kda_states=new_kda,
            prelude_dwconv_states=new_dw,
            pyramid_state=new_pyr,
            last_doc_id=new_doc,
            last_t_phys=new_tp,
            has_any=new_has,
            pos_global=new_pos,
            micro_coda_caches=mc_caches,
            pending_x_embeds=pend_x,
            pending_doc_ids=pend_d,
            pending_mod_ids=pend_m,
            pending_reset_flags=pend_r,
            pending_dt_vals=pend_t,
            decode_tokens_total=state.decode_tokens_total,
            decode_core_calls=state.decode_core_calls,
            decode_jump_lengths=list(state.decode_jump_lengths),
            active_jump_len=act_jl,
        )

    def detach_window(self, state: RollingStreamState) -> RollingStreamState:
        """Detach TBTT window states and compact SlotPyramid history to `<= max_hist_tokens`."""
        return RollingStreamState(
            batch_size=state.batch_size,
            prelude_kda_states=[s.detach() for s in state.prelude_kda_states],
            prelude_dwconv_states=[c.detach() for c in state.prelude_dwconv_states],
            pyramid_state=self.stream_pyramid.detach_window(state.pyramid_state),
            last_doc_id=state.last_doc_id.detach().clone(),
            last_t_phys=state.last_t_phys.detach().clone(),
            has_any=state.has_any.detach().clone(),
            pos_global=state.pos_global.detach().clone(),
            micro_coda_caches=list(state.micro_coda_caches),
            pending_x_embeds=[[t.detach() for t in row] for row in state.pending_x_embeds],
            pending_doc_ids=[list(v) for v in state.pending_doc_ids],
            pending_mod_ids=[list(v) for v in state.pending_mod_ids],
            pending_reset_flags=[list(v) for v in state.pending_reset_flags],
            pending_dt_vals=[list(v) for v in state.pending_dt_vals],
            decode_tokens_total=state.decode_tokens_total,
            decode_core_calls=state.decode_core_calls,
            decode_jump_lengths=list(state.decode_jump_lengths),
            active_jump_len=list(state.active_jump_len),
        )

    detach_rolling_state = detach_window

    # ----- Multimodal Frontend & 4L Prelude (Hoisted Batched + Streaming Ragged) -----

    def _embed_multimodal(
        self,
        idx: torch.Tensor,
        *,
        modality_id: torch.Tensor,
        frame_id: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        use_mm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        dev = idx.device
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
                vis_sel = (mod_flat == 1)
                if frame_id is not None:
                    b_ids = torch.arange(B, device=dev, dtype=torch.int64).unsqueeze(1).expand(B, T).reshape(-1)
                    f_flat = frame_id.reshape(-1).to(torch.int64)
                    fg_vis = (b_ids[vis_sel] * 1_000_000_007) + f_flat[vis_sel]
                else:
                    fg_vis = None
                hp_vis = None if h_pos is None else h_pos.reshape(-1)[vis_sel]
                wp_vis = None if w_pos is None else w_pos.reshape(-1)[vis_sel]
                vis_raw = self.vision_stem(
                    vision_patches, h_pos=hp_vis, w_pos=wp_vis, frame_group_id=fg_vis, grid_hw=vision_grid_hw,
                )
                vis_feat = self.vis_norm(vis_raw.to(dtype=self.compute_dtype))
                vis_rms = vis_feat.detach().float().pow(2).mean().sqrt()
                vis_mask = vis_sel.unsqueeze(-1).expand(B * T, d)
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

        return x, ddp_zero, vis_rms, aud_rms

    def _run_moe_1d(
        self,
        blk: nn.Module,
        x_flat: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        if x_flat.size(0) == 0:
            return x_flat
        mn = blk.pre_mlp_norm(x_flat)  # type: ignore[operator]
        if not x_flat.is_cuda:
            out = _moe_cpu_token_indep_forward(blk.moe, mn, delta_h_feat, record_stats=record_stats)  # type: ignore[arg-type]
        else:
            dh_3d = None if delta_h_feat is None else delta_h_feat.unsqueeze(0)
            out = blk.moe(mn.unsqueeze(0), delta_h_feat=dh_3d, record_stats=record_stats).squeeze(0)  # type: ignore[operator]
        pm = blk.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x_flat, out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

    def _run_moe_3d(
        self,
        blk: nn.Module,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        mn = blk.pre_mlp_norm(x)  # type: ignore[operator]
        if not x.is_cuda:
            B, T, d = mn.shape
            dh_f = None if delta_h_feat is None else delta_h_feat.reshape(B * T, d)
            out = _moe_cpu_token_indep_forward(blk.moe, mn.reshape(B * T, d), dh_f, record_stats=record_stats).view(B, T, d)  # type: ignore[arg-type]
        else:
            out = blk.moe(mn, delta_h_feat=delta_h_feat, record_stats=record_stats)  # type: ignore[operator]
        pm = blk.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

    def _run_prelude_batched(
        self,
        x_embed: torch.Tensor,                 # [B, T, d]
        reset_mask: torch.Tensor,              # [B, T] bool
        dt_full: torch.Tensor,                 # [B, T] fp32
        kda_states: list[torch.Tensor],        # len=4, [B, H, dh, dh] fp32
        dwconv_states: list[torch.Tensor],     # len=4, [B, 3*d, 3]
        *,
        record_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Hoisted full-window 4L Prelude using fast chunkwise `KDAPlusAttentionV4` NVRTC."""
        B, T, _ = x_embed.shape
        dev = x_embed.device
        if T == 0:
            eta_e = x_embed.new_empty((B, 0, self.cfg.n_head), dtype=torch.float32)
            return x_embed, eta_e, list(kda_states), list(dwconv_states)

        can_ckpt = self.training and torch.is_grad_enabled() and self.ckpt_mode in ("all", "kda", "kda+deep3")
        pkm_pre_idx = max(0, len(self.prelude) - 2)
        new_kda: list[torch.Tensor] = []
        new_dw: list[torch.Tensor] = []
        eta_l1 = torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
        x = x_embed

        for pi, blk in enumerate(self.prelude):
            xn = blk.pre_attn_norm(x)
            init_s = kda_states[pi]
            init_dw = dwconv_states[pi]
            if init_dw.dtype != xn.dtype:
                init_dw = init_dw.to(dtype=xn.dtype)

            if can_ckpt:
                first_c = [True]
                captured: list[torch.Tensor | None] = [None, None]
                do_pkm_layer = (pi == pkm_pre_idx and self.dyn_pkm is not None)

                def _pre_blk_fn(
                    x_cur: torch.Tensor,
                    s_arg: torch.Tensor,
                    dw_arg: torch.Tensor,
                    _blk: _SeqKdaMoEBlock = blk,
                    _fc: list[bool] = first_c,
                    _cap: list[torch.Tensor | None] = captured,
                    _do_pkm: bool = do_pkm_layer,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    is_first = _fc[0]
                    rec = is_first and record_stats
                    _fc[0] = False
                    xn_in = _blk.pre_attn_norm(x_cur)
                    o_t, eta_t, st_t, cst_t = _blk.attn(
                        xn_in,
                        reset_mask=reset_mask,
                        dt_phys=dt_full,
                        initial_state=s_arg,
                        dwconv_state=dw_arg,
                        return_final_state=True,
                        return_final_conv_state=True,
                        detach_final_state=True,
                        record_stats=rec,
                    )
                    if is_first:
                        _cap[0] = None if st_t is None else st_t.detach()
                        _cap[1] = None if cst_t is None else cst_t.detach()
                    pa_l = _blk.post_attn_norm
                    x_o = fused_residual_anchor_rmsnorm(
                        x_cur, o_t, pa_l.weight, eps=pa_l.eps, init_scale=pa_l.init_scale
                    )
                    x_o = self._run_moe_3d(_blk, x_o, delta_h_feat=None, record_stats=rec)
                    if _do_pkm and self.dyn_pkm is not None:
                        x_o = self.dyn_pkm(x_o, delta_h_feat=None, stage="prelude", record_stats=rec)
                    return x_o, eta_t

                x, eta_p = grad_ckpt(_pre_blk_fn, x, init_s, init_dw, use_reentrant=False)
                st_new = captured[0] if captured[0] is not None else init_s.detach()
                cst_new = captured[1] if captured[1] is not None else init_dw.detach()
            else:
                a_out, eta_p, st_t, cst_t = blk.attn(
                    xn,
                    reset_mask=reset_mask,
                    dt_phys=dt_full,
                    initial_state=init_s,
                    dwconv_state=init_dw,
                    return_final_state=True,
                    return_final_conv_state=True,
                    detach_final_state=True,
                    record_stats=record_stats,
                )
                st_new = st_t if st_t is not None else init_s.detach()
                cst_new = cst_t if cst_t is not None else init_dw.detach()
                pa = blk.post_attn_norm
                x = fused_residual_anchor_rmsnorm(x, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                x = self._run_moe_3d(blk, x, delta_h_feat=None, record_stats=record_stats)
                if pi == pkm_pre_idx and self.dyn_pkm is not None:
                    x = self.dyn_pkm(x, delta_h_feat=None, stage="prelude", record_stats=record_stats)
            new_kda.append(st_new)
            new_dw.append(cst_new)
            if pi == len(self.prelude) - 1:
                eta_l1 = eta_p

        return self.prelude_norm(x), eta_l1, new_kda, new_dw

    def _run_prelude_ragged(
        self,
        x_flat: torch.Tensor,                 # [S_tot, d]
        reset_flat: torch.Tensor,             # [S_tot] bool
        dt_flat: torch.Tensor,                # [S_tot] fp32
        lane_offsets: torch.Tensor,           # [B+1] int32
        kda_states: list[torch.Tensor],
        dwconv_states: list[torch.Tensor],
        *,
        record_stats: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Ragged 4L Prelude using 0-spill `kda_plus_ragged_forward` (used in streaming `step_decode` & prefill rewind)."""
        S_tot = int(x_flat.size(0))
        if S_tot == 0:
            eta_empty = x_flat.new_empty((0, self.cfg.n_head), dtype=torch.float32)
            return x_flat, eta_empty, list(kda_states), list(dwconv_states)

        kda_ragged_fn = _get_kda_plus_ragged_forward()
        pkm_pre_idx = max(0, len(self.prelude) - 2)
        new_kda: list[torch.Tensor] = []
        new_dw: list[torch.Tensor] = []
        eta_l1 = x_flat.new_zeros((S_tot, self.cfg.n_head), dtype=torch.float32)
        x_cur = x_flat

        for pi, blk in enumerate(self.prelude):
            xn = blk.pre_attn_norm(x_cur)
            init_dw = dwconv_states[pi]
            if init_dw.dtype != xn.dtype:
                init_dw = init_dw.to(dtype=xn.dtype)
            a_out, eta_p, st_new, cst_new = kda_ragged_fn(
                blk.attn,
                xn,
                reset_flat,
                dt_flat,
                lane_offsets,
                kda_states[pi],
                init_dw,
                record_stats=record_stats,
            )
            pa = blk.post_attn_norm
            x_cur = fused_residual_anchor_rmsnorm(x_cur, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            x_cur = self._run_moe_1d(blk, x_cur, delta_h_feat=None, record_stats=record_stats)
            if pi == pkm_pre_idx and self.dyn_pkm is not None:
                x_cur = self.dyn_pkm(
                    x_cur.unsqueeze(0), delta_h_feat=None, stage="prelude", record_stats=record_stats
                ).squeeze(0)
            new_kda.append(st_new)
            new_dw.append(cst_new)
            if pi == len(self.prelude) - 1:
                eta_l1 = eta_p

        return self.prelude_norm(x_cur), eta_l1, new_kda, new_dw

    # ----- Core Execution: Stateless (M=1) & Wide (M=4) -----

    def _wide_loop_gate_round(
        self,
        h_alive: torch.Tensor,       # [N_a, M, d]
        dh_alive: torch.Tensor,      # [N_a, M, d]
        alive_valid: torch.Tensor,   # [N_a] bool
        *,
        r: int,
        lb_term: torch.Tensor | float,
        t_comp: torch.Tensor,
        beta_compute: float,
        b_scale: float,
        total_blocks: int,
        record_stats: bool,
        step_cache: dict[str, Any],
    ) -> dict[str, Any]:
        """Split `r=0/r>=1` LoopGate with decoupled `r=0` and active-slot Frobenius `log1p_rel`."""
        lg = self.loop_gate
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        N_a = int(h_alive.size(0))

        h_det = h_alive.detach().float()
        dh_det = dh_alive.detach().float()
        h_bar = h_det.mean(dim=1).to(dtype=h_alive.dtype)    # [N_a, d]
        dh_bar = dh_det.mean(dim=1).to(dtype=h_alive.dtype)  # [N_a, d]

        h_n = lg.skip_norm(h_bar)
        h_c = h_n.float() - lg.loop_h_mean_ema
        proj_h = step_cache["sqrt_d"] * F.linear(F.normalize(h_c, dim=-1, eps=1e-6), step_cache["w_h_unit"]).squeeze(-1)

        if r == 0:
            z_raw = proj_h
            z_std = (z_raw - lg.loop_z0_mean_ema) * step_cache["z0_std_inv"]
            s_raw = step_cache["alpha_l"] * z_std
            if lg.decouple_r0_ctrl:
                u_r = 4.0 * torch.tanh(s_raw / 4.0) + step_cache["b_r0"] + lb_term
            else:
                u_r = 4.0 * torch.tanh(s_raw / 4.0) + step_cache["b_r0"] + lg.b_ctrl_loop + lb_term
            dh_n = None
            log1p_rel = None
        else:
            dh_n = fused_soft_floor_norm_nvrtc(dh_bar, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
            dh_c = dh_n.float() - lg.loop_dh_mean_ema
            frob_h = h_det.pow(2).sum(dim=(1, 2)).add(1e-12).sqrt()
            frob_dh = dh_det.pow(2).sum(dim=(1, 2)).add(1e-12).sqrt()
            log1p_rel = torch.log1p(frob_dh / (frob_h + 1e-6))
            rel_c = log1p_rel - lg.loop_rel_mean_ema
            proj_dh = step_cache["sqrt_d"] * F.linear(F.normalize(dh_c, dim=-1, eps=1e-6), step_cache["w_dh_unit"]).squeeze(-1)
            z_raw = proj_h + proj_dh + lg.w_loop_meta[1] * rel_c
            z_std = (z_raw - lg.loop_zr_mean_ema) * step_cache["zr_std_inv"]
            s_raw = step_cache["alpha_l"] * z_std
            u_r = 4.0 * torch.tanh(s_raw / 4.0) + step_cache["w_depth"] * float(r - 1) + lg.b_ctrl_loop + lb_term

        p_r_bud = torch.sigmoid(u_r)
        ht_w = ht_survival_weight(r, eps=lg.explore_prob, training_grad=in_train_grad)

        budget_term = h_alive.new_zeros((), dtype=torch.float32)
        if in_train_grad:
            eff_lam = float(beta_compute) * lg.lambda_loop
            budget_term = (eff_lam * (p_r_bud / t_comp) * alive_valid.float() * ht_w).sum()

        if in_train_grad and record_stats and N_a > 0:
            record_split_loop_gate_step_stats(
                r=r,
                h_n=h_n.unsqueeze(0),
                dh_n=(None if dh_n is None else dh_n.unsqueeze(0)),
                log1p_rel=(None if log1p_rel is None else log1p_rel.unsqueeze(0)),
                z_raw=z_raw.unsqueeze(0),
                p_r_bud=p_r_bud.unsqueeze(0),
                alive_valid=alive_valid.unsqueeze(0),
                ht_w=ht_w,
                t_comp=t_comp,
                b_scale=b_scale,
                total_tokens=max(1, int(total_blocks)),
                step_h_sum=lg._step_loop_h_sum,
                step_h_cnt=lg._step_loop_h_cnt,
                step_dh_sum=lg._step_loop_dh_sum,
                step_rel_sum=lg._step_loop_rel_sum,
                step_z0_sum=lg._step_loop_z0_sum,
                step_z0_sq_sum=lg._step_loop_z0_sq_sum,
                step_z0_cnt=lg._step_loop_z0_cnt,
                step_zr_sum=lg._step_loop_zr_sum,
                step_zr_sq_sum=lg._step_loop_zr_sq_sum,
                step_zr_cnt=lg._step_loop_zr_cnt,
                step_gc_num=lg._step_loop_gc_num,
                step_gc_w_sum=lg._step_loop_gc_w_sum,
            )
            if u_r.requires_grad:
                u_r_ce = u_r + 0.0
                _gce_buf = lg._step_loop_g_ce_sum

                def _accum_seq_g_ce(g: torch.Tensor, _b: torch.Tensor = _gce_buf) -> None:
                    _b.add_((-g.detach().float()).sum())

                u_r_ce.register_hook(_accum_seq_g_ce)
                p_r_ce = torch.sigmoid(u_r_ce)
            else:
                p_r_ce = p_r_bud
        else:
            p_r_ce = p_r_bud

        want, run_mask, m_fwd, m_r, next_keep = _symmetric_trapezoidal_ste(
            p_r_ce, alive_valid, eps=lg.explore_prob, training_grad=in_train_grad
        )
        return {
            "u_r": u_r,
            "s_raw": s_raw,
            "p_r_bud": p_r_bud,
            "ht_w": ht_w,
            "budget_term": budget_term,
            "want": want,
            "run_mask": run_mask,
            "m_fwd": m_fwd,
            "m_r": m_r,
            "next_keep": next_keep,
        }

    def _run_stateless_core_body(
        self,
        z0: torch.Tensor,           # [N_run, d]
        h_in: torch.Tensor,         # [N_run, d]
        dh_feat: torch.Tensor,      # [N_run, d]
        *,
        record_stats: bool,
    ) -> torch.Tensor:
        l0_blk = self.core[0]
        z_3d = self._run_moe_1d(l0_blk, z0, delta_h_feat=dh_feat, record_stats=record_stats)
        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z_3d, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z_3d.dtype)
            z_3d = self.dyn_pkm(
                z_3d.unsqueeze(0), delta_h_feat=dz_pkm.unsqueeze(0), stage="core", record_stats=record_stats
            ).squeeze(0)
        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk.attn, StatelessSwiGLUMixer)
            a_m = blk.attn(blk.pre_attn_norm(z_3d))
            pa = blk.post_attn_norm
            z_3d = fused_residual_anchor_rmsnorm(z_3d, a_m, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            z_3d = self._run_moe_1d(blk, z_3d, delta_h_feat=dh_feat, record_stats=record_stats)
        return z_3d

    def _run_stateless_core_step(
        self,
        h_run: torch.Tensor,         # [N_run, d]
        dh_run: torch.Tensor,        # [N_run, d]
        run_lanes: torch.Tensor,     # [N_run] int64
        run_qpos: torch.Tensor | None,  # [N_run] int64 (window-local 0..W-1) or None -> attend_frontier
        *,
        pyr_state: Any,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        tau_bw_t: torch.Tensor,
        record_stats: bool,
        do_ckpt: bool,
    ) -> torch.Tensor:
        l0_blk = self.core[0]
        q_normed = l0_blk.pre_attn_norm(h_run)
        if run_qpos is not None:
            o_mem, _aux = self.stream_pyramid.attend_at_pos(
                pyr_state,
                q_normed,
                run_lanes,
                run_qpos,
                tau_bw=tau_bw_t,
                enable_raw_expand=use_raw_exp,
                enable_l2_fetch_gate=use_l2_fetch,
                record_stats=record_stats,
            )
        else:
            o_mem, _aux = self.stream_pyramid.attend_frontier(
                pyr_state,
                q_normed,
                run_lanes,
                tau_bw=tau_bw_t,
                enable_raw_expand=use_raw_exp,
                enable_l2_fetch_gate=use_l2_fetch,
                record_stats=record_stats,
            )
        pa0 = l0_blk.post_attn_norm
        z0 = fused_residual_anchor_rmsnorm(h_run, o_mem, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)
        dh_feat = fused_soft_floor_norm_nvrtc(dh_run, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_run.dtype)
        if do_ckpt:
            first_c = [True]

            def _body(z_in: torch.Tensor, h_orig: torch.Tensor, dhf: torch.Tensor, _fc: list[bool] = first_c) -> torch.Tensor:
                rec = _fc[0] and record_stats
                _fc[0] = False
                return self._run_stateless_core_body(z_in, h_orig, dhf, record_stats=rec)

            return grad_ckpt(_body, z0, h_run, dh_feat, use_reentrant=False)
        return self._run_stateless_core_body(z0, h_run, dh_feat, record_stats=record_stats)

    def _run_wide_core_body(
        self,
        z_flat: torch.Tensor,          # [N_run * M, d]
        h_in_flat: torch.Tensor,       # [N_run * M, d]
        dh_feat: torch.Tensor,         # [N_run * M, d]
        mhc_mats: tuple[torch.Tensor, ...],
        *,
        N_run: int,
        M: int,
        record_stats: bool,
        cap_out: list[int] | None,
    ) -> torch.Tensor:
        dt = z_flat.dtype
        d = self.cfg.n_embd

        l0_blk = self.core[0]
        assert isinstance(l0_blk, _SeqWideCoreBlock)
        mn0 = l0_blk.pre_mlp_norm(z_flat)
        moe0 = _run_capped_block_shared_moe_dense(
            l0_blk.moe, mn0, dh_feat, N_run, M,
            cap=self.cfg.moe_block_cap, record_stats=record_stats, capture_cap_out=cap_out,
        )
        pm0 = l0_blk.post_mlp_norm
        z_flat = fused_residual_anchor_rmsnorm(z_flat, moe0, pm0.weight, eps=pm0.eps, init_scale=pm0.init_scale)

        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z_flat, h_in_flat, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)
            z_flat = self.dyn_pkm(
                z_flat.unsqueeze(0), delta_h_feat=dz_pkm.unsqueeze(0), stage="core", record_stats=record_stats
            ).squeeze(0)

        z_pad = z_flat.view(N_run, M, d)
        mat_idx = 0
        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk, _SeqWideCoreBlock) and isinstance(blk.attn, WideIntraBlockMHA)
            p_attn = mhc_mats[mat_idx].to(dtype=dt)
            p_moe = mhc_mats[mat_idx + 1].to(dtype=dt)
            mat_idx += 2

            xn_flat = blk.pre_attn_norm(z_flat)
            attn_flat = _wide_intra_mha_dense(blk.attn, xn_flat, N_run, M)
            pa = blk.post_attn_norm
            z_mix_a = torch.matmul(p_attn, z_pad).reshape(N_run * M, d)
            z_flat = fused_residual_anchor_rmsnorm(z_mix_a, attn_flat, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            z_pad = z_flat.view(N_run, M, d)

            mn_flat = blk.pre_mlp_norm(z_flat)
            moe_flat = _run_capped_block_shared_moe_dense(
                blk.moe, mn_flat, dh_feat, N_run, M,
                cap=self.cfg.moe_block_cap, record_stats=record_stats, capture_cap_out=cap_out,
            )
            pm = blk.post_mlp_norm
            z_mix_m = torch.matmul(p_moe, z_pad).reshape(N_run * M, d)
            z_flat = fused_residual_anchor_rmsnorm(z_mix_m, moe_flat, pm.weight, eps=pm.eps, init_scale=pm.init_scale)
            z_pad = z_flat.view(N_run, M, d)

        return z_pad

    def _run_wide_core_step(
        self,
        h_run: torch.Tensor,         # [N_run, M, d]
        dh_run: torch.Tensor,        # [N_run, M, d]
        run_lanes: torch.Tensor,     # [N_run] int64
        run_qpos: torch.Tensor | None,  # [N_run] int64 (window-local 0..W-1) or None -> attend_frontier
        *,
        pyr_state: Any,
        mhc_mats: list[torch.Tensor],
        use_raw_exp: bool,
        use_l2_fetch: bool,
        tau_bw_t: torch.Tensor,
        record_stats: bool,
        do_ckpt: bool,
        cap_out: list[int] | None,
    ) -> torch.Tensor:
        N_run, M, d = h_run.shape
        dt = h_run.dtype
        l0_blk = self.core[0]
        assert isinstance(l0_blk, _SeqWideCoreBlock)

        w_pool = F.softmax(l0_blk.q_pool_logits.float(), dim=-1).to(dtype=dt)
        q_blk = (w_pool.view(1, M, 1) * h_run).sum(dim=1)  # [N_run, d]
        q_normed = l0_blk.pre_attn_norm(q_blk)

        if run_qpos is not None:
            o_mem, _aux = self.stream_pyramid.attend_at_pos(
                pyr_state,
                q_normed,
                run_lanes,
                run_qpos,
                tau_bw=tau_bw_t,
                enable_raw_expand=use_raw_exp,
                enable_l2_fetch_gate=use_l2_fetch,
                record_stats=record_stats,
            )
        else:
            o_mem, _aux = self.stream_pyramid.attend_frontier(
                pyr_state,
                q_normed,
                run_lanes,
                tau_bw=tau_bw_t,
                enable_raw_expand=use_raw_exp,
                enable_l2_fetch_gate=use_l2_fetch,
                record_stats=record_stats,
            )  # [N_run, d]

        h_in_flat = h_run.reshape(N_run * M, d)
        dh_feat = fused_soft_floor_norm_nvrtc(dh_run.reshape(N_run * M, d), None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)

        o_mem_exp = o_mem.unsqueeze(1).expand(N_run, M, d).reshape(N_run * M, d)
        b_slot_exp = l0_blk.b_mem_slot.to(dtype=dt).unsqueeze(0).expand(N_run, M, d).reshape(N_run * M, d)
        g_mem = torch.sigmoid(_run_bf16_linear(l0_blk.w_mgate, h_in_flat) + b_slot_exp)
        pa0 = l0_blk.post_attn_norm
        z_flat = fused_residual_anchor_rmsnorm(h_in_flat, g_mem * o_mem_exp, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)

        mhc_tuple = tuple(mhc_mats)
        if do_ckpt:
            first_c = [True]

            def _wbody(
                zf: torch.Tensor,
                hif: torch.Tensor,
                dhf: torch.Tensor,
                *mm: torch.Tensor,
                _fc: list[bool] = first_c,
            ) -> torch.Tensor:
                rec = _fc[0] and record_stats
                _fc[0] = False
                return self._run_wide_core_body(
                    zf, hif, dhf, mm, N_run=N_run, M=M, record_stats=rec, cap_out=(cap_out if rec else None)
                )

            return grad_ckpt(_wbody, z_flat, h_in_flat, dh_feat, *mhc_tuple, use_reentrant=False)

        return self._run_wide_core_body(
            z_flat, h_in_flat, dh_feat, mhc_tuple, N_run=N_run, M=M, record_stats=record_stats, cap_out=cap_out
        )

    def _run_frontier_core(
        self,
        e_frontier: torch.Tensor,         # [N_act, d]
        active_lanes: torch.Tensor,       # [N_act] int64
        query_pos: torch.Tensor | None,   # [N_act] int64 (window-local 0..W-1) or None -> attend_frontier
        *,
        pyr_state: Any,
        mhc_mats: list[torch.Tensor],
        R_max: int,
        use_core_skip: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        beta_compute: float,
        lb_tensor: torch.Tensor,
        tau_bw_t: torch.Tensor,
        t_comp: torch.Tensor,
        b_scale: float,
        total_window_blocks: int,
        step_cache: dict[str, Any],
        record_stats: bool,
        cap_out: list[int] | None,
    ) -> dict[str, Any]:
        """Run Expander (if wide) + decoupled-r0 SplitLoopGate + 4L Core on active frontier queries."""
        N_act = int(e_frontier.size(0))
        dev = e_frontier.device
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        ckpt_mode_cur = self.ckpt_mode if in_train_grad else "none"

        if self.cfg.is_wide:
            assert self.expander is not None
            if in_train_grad and ckpt_mode_cur == "all":
                h_0 = grad_ckpt(self.expander, e_frontier, use_reentrant=False)
            else:
                h_0 = self.expander(e_frontier)   # [N_act, M, d]
        else:
            h_0 = e_frontier                  # [N_act, d]

        h_final = h_0
        h_alive = h_0
        dh_alive = torch.zeros_like(h_0)
        alive_idx = torch.arange(N_act, device=dev, dtype=torch.int64)

        blk_depth_policy = torch.zeros((N_act,), dtype=torch.float32, device=dev)
        blk_depth_raw = torch.zeros((N_act,), dtype=torch.float32, device=dev)
        entered_real_0 = torch.zeros((N_act,), dtype=torch.bool, device=dev)

        loop_budget_acc = e_frontier.new_zeros((), dtype=torch.float32)
        ddp_zero = e_frontier.new_zeros(())
        sat_num = e_frontier.new_zeros((), dtype=torch.float32)
        ambig_num = e_frontier.new_zeros((), dtype=torch.float32)
        gate_den = e_frontier.new_zeros((), dtype=torch.float32)
        steps_run = 0
        used_loop_meta = False
        h_loop1: torch.Tensor | None = None

        for r in range(R_max):
            N_a = int(alive_idx.size(0))
            if N_a == 0:
                break
            av_true = torch.ones((N_a,), dtype=torch.bool, device=dev)

            if use_core_skip:
                if r > 0:
                    used_loop_meta = True
                if self.cfg.is_wide:
                    gr = self._wide_loop_gate_round(
                        h_alive, dh_alive, av_true,
                        r=r, lb_term=lb_tensor, t_comp=t_comp, beta_compute=beta_compute,
                        b_scale=b_scale, total_blocks=total_window_blocks,
                        record_stats=record_stats, step_cache=step_cache,
                    )
                    want = gr["want"]
                    run_mask = gr["run_mask"]
                    m_r = gr["m_r"]
                    next_keep = gr["next_keep"]
                    s_raw = gr["s_raw"]
                    p_r_bud = gr["p_r_bud"]
                else:
                    gr = self.loop_gate.forward_round(
                        h_alive.unsqueeze(0), dh_alive.unsqueeze(0), av_true.unsqueeze(0),
                        r=r, lb_term=lb_tensor, t_comp=t_comp, beta_compute=beta_compute,
                        b_scale=b_scale, total_tokens=total_window_blocks,
                        record_stats=record_stats, step_cache=step_cache,
                    )
                    want = gr["want"].squeeze(0)
                    run_mask = gr["run_mask"].squeeze(0)
                    m_r = gr["m_r"].squeeze(0)
                    next_keep = gr["next_keep"].squeeze(0)
                    s_raw = gr["s_raw"].squeeze(0)
                    p_r_bud = gr["p_r_bud"].squeeze(0)
                ht_w = float(gr["ht_w"])
                loop_budget_acc = loop_budget_acc + gr["budget_term"]
                ddp_zero = ddp_zero + (m_r.sum() * 0.0).to(dtype=e_frontier.dtype)
                with torch.no_grad():
                    sat_num.add_(((s_raw.detach().abs() / 4.0) > 2.0).float().sum())
                    ambig_num.add_(((p_r_bud.detach() >= 0.4) & (p_r_bud.detach() <= 0.6)).float().sum())
                    gate_den.add_(float(N_a))
                    blk_depth_policy.index_add_(0, alive_idx, want.float() * ht_w)
                    blk_depth_raw.index_add_(0, alive_idx, want.float())
                    if r == 0:
                        entered_real_0 = want.clone()
            else:
                want = av_true
                run_mask = av_true
                m_r = av_true.float()
                next_keep = av_true
                with torch.no_grad():
                    blk_depth_policy.index_add_(0, alive_idx, av_true.float())
                    blk_depth_raw.index_add_(0, alive_idx, av_true.float())
                    if r == 0:
                        entered_real_0 = av_true.clone()

            run_sel = run_mask.nonzero(as_tuple=False).squeeze(-1)
            N_run = int(run_sel.size(0))
            if N_run == 0:
                break

            run_blk_idx = alive_idx[run_sel]
            run_lanes = active_lanes[run_blk_idx]
            run_qpos = None if query_pos is None else query_pos[run_blk_idx]
            h_run = h_alive[run_sel]
            dh_run = dh_alive[run_sel]
            mr_run = m_r[run_sel]

            do_ckpt = (
                (ckpt_mode_cur == "all")
                or (ckpt_mode_cur in ("deep3", "kda+deep3") and (self.cfg.is_wide or r >= 2))
            )
            if self.cfg.is_wide:
                z_run = self._run_wide_core_step(
                    h_run, dh_run, run_lanes, run_qpos,
                    pyr_state=pyr_state, mhc_mats=mhc_mats, use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                    tau_bw_t=tau_bw_t, record_stats=record_stats, do_ckpt=do_ckpt, cap_out=cap_out,
                )
                step_delta = mr_run.view(N_run, 1, 1).to(dtype=h_run.dtype) * (z_run - h_run)
            else:
                z_run = self._run_stateless_core_step(
                    h_run, dh_run, run_lanes, run_qpos,
                    pyr_state=pyr_state, use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                    tau_bw_t=tau_bw_t, record_stats=record_stats, do_ckpt=do_ckpt,
                )
                step_delta = mr_run.view(N_run, 1).to(dtype=h_run.dtype) * (z_run - h_run)

            h_final = h_final.index_add(0, run_blk_idx, step_delta)
            h_next_run = h_run + step_delta
            steps_run += 1
            if r == 0:
                h_loop1 = h_final.detach()

            keep_in_run = next_keep[run_sel]
            keep_sel = keep_in_run.nonzero(as_tuple=False).squeeze(-1)
            if int(keep_sel.size(0)) == 0:
                break
            alive_idx = run_blk_idx[keep_sel]
            h_alive = h_next_run[keep_sel]
            dh_alive = step_delta[keep_sel]

        if self._capture_diagnostics:
            self._last_h_0_list.append(h_0.detach())
            self._last_h_final_list.append(h_final.detach())

        return {
            "h_0": h_0,
            "h_final": h_final,
            "h_loop1": h_loop1,
            "blk_depth_policy": blk_depth_policy,
            "blk_depth_raw": blk_depth_raw,
            "entered_real_0": entered_real_0,
            "loop_budget_acc": loop_budget_acc,
            "ddp_zero": ddp_zero,
            "sat_num": sat_num,
            "ambig_num": ambig_num,
            "gate_den": gate_den,
            "steps_run": steps_run,
            "used_loop_meta": used_loop_meta,
        }

    def _call_micro_coda(
        self,
        h_final: torch.Tensor,
        x_ar_in: torch.Tensor,
        ar_valid: torch.Tensor | None,
        blk_doc: torch.Tensor | None,
        ar_doc: torch.Tensor | None,
        *,
        tril_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.micro_coda is not None
        do_mc_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and self.ckpt_mode in ("all", "deep3", "kda+deep3")
        )
        if do_mc_ckpt:
            def _mc_fn(hf: torch.Tensor, xa: torch.Tensor) -> torch.Tensor:
                assert self.micro_coda is not None
                return _run_micro_coda_syncfree(
                    self.micro_coda, hf, xa, ar_valid, blk_doc, ar_doc, tril_k=tril_k
                )
            return grad_ckpt(_mc_fn, h_final, x_ar_in, use_reentrant=False)
        return _run_micro_coda_syncfree(
            self.micro_coda, h_final, x_ar_in, ar_valid, blk_doc, ar_doc, tril_k=tril_k
        )

    @torch.no_grad()
    def _compute_tail_entropy_chunked(
        self,
        out_ar_tail: torch.Tensor,  # [N, K-1, d]
        *,
        row_chunk: int = 1024,
    ) -> torch.Tensor:
        """Compute exact FP32 predictive Shannon entropy on `[N, K-1, d]` with bounded `<=100MB` logit buffer."""
        N, Km1, d = out_ar_tail.shape
        if N == 0 or Km1 == 0:
            return out_ar_tail.new_empty((N, Km1), dtype=torch.float32)
        flat_h = out_ar_tail.detach().reshape(N * Km1, d)
        S = N * Km1
        if S <= row_chunk:
            hn = self._apply_norm_f_nohook(flat_h)
            lg = self._project_logits(hn).float()
            ent = torch.logsumexp(lg, dim=-1) - (F.softmax(lg, dim=-1) * lg).sum(dim=-1)
            return ent.view(N, Km1)
        ent_parts: list[torch.Tensor] = []
        for s0 in range(0, S, row_chunk):
            hn = self._apply_norm_f_nohook(flat_h[s0 : s0 + row_chunk])
            lg = self._project_logits(hn).float()
            ent_parts.append(torch.logsumexp(lg, dim=-1) - (F.softmax(lg, dim=-1) * lg).sum(dim=-1))
        return torch.cat(ent_parts, dim=0).view(N, Km1)

    def _run_stateless_coda(self, h_post: torch.Tensor, *, record_stats: bool) -> torch.Tensor:
        """Run 1L Stateless Coda (`StatelessSwiGLUMixer + PC MoE`, ZERO KDA+)."""
        assert self.coda is not None
        h = h_post
        for c_blk in self.coda:
            a_c = c_blk.attn(c_blk.pre_attn_norm(h))
            pa_c = c_blk.post_attn_norm
            h = fused_residual_anchor_rmsnorm(h, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
            h = self._run_moe_1d(c_blk, h, delta_h_feat=None, record_stats=record_stats)
        return h

    # ----- Unified Window Engine (Hoisted Prelude+Pyramid + Batched K=1 / Sync-Free Jump) -----

    def _build_micro_coda_cache_for_row(
        self,
        h_fin_1: torch.Tensor,      # [1, M, d]
        x_ar_1: torch.Tensor,       # [1, k_acc, d]
        blk_doc_1: torch.Tensor,    # [1] int32
        ar_doc_1: torch.Tensor,     # [1, k_acc] int32
    ) -> MicroCodaBlockCache:
        """Build exact streaming `MicroCodaBlockCache` with `ar_len = k_acc` for `prefill -> step_decode` handoff."""
        assert self.micro_coda is not None
        m_act_1 = torch.full((1,), int(self.cfg.m_slots), dtype=torch.int64, device=h_fin_1.device)
        cache = self.micro_coda.init_block_cache(h_fin_1.detach(), m_act_1, blk_doc_1.detach())
        k_acc = int(x_ar_1.size(1))
        for j in range(k_acc):
            _, cache = self.micro_coda.step(x_ar_1[:, j : j + 1].detach(), cache, ar_doc_1[:, j].detach())
        return cache

    def _run_sequential_window(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None,
        state: RollingStreamState,
        *,
        modality_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        lane_reset_mask: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        loop_steps: int | None = None,
        grad_scale: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        enable_multimodal: bool | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        beta_jump: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        record_stats: bool = True,
        return_full_hidden: bool = False,
        flush_trailing_state: bool = True,
        capture_prefill_cache: bool = False,
    ) -> dict[str, Any]:
        _ = flush_trailing_state  # Hoisted Prelude+Pyramid ingests full window upfront; prefill rewinds only if mid-jump!
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        in_train_grad = bool(self.training and torch.is_grad_enabled())

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)

        if lane_reset_mask is not None:
            state = self.reset_rolling_lanes(state, lane_reset_mask)

        if modality_id is None:
            mod_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
        else:
            mod_id = modality_id.to(device=dev, dtype=torch.int32)

        if doc_id is None:
            if reset_mask is None and self.cfg.bos_id is not None:
                reset_mask = (idx == self.cfg.bos_id)
            if reset_mask is not None:
                doc_id_t = reset_mask.to(device=dev, dtype=torch.int32).cumsum(dim=1)
                if bool(state.has_any.any().item()):
                    doc_id_t = doc_id_t + state.last_doc_id.clamp_min(0).unsqueeze(1)
            else:
                doc_id_t = torch.where(
                    state.has_any.unsqueeze(1),
                    state.last_doc_id.clamp_min(0).unsqueeze(1).expand(B, T),
                    torch.zeros((B, T), dtype=torch.int32, device=dev),
                )
        else:
            doc_id_t = doc_id.to(device=dev, dtype=torch.int32)

        if t_phys is None:
            t_phys_t = torch.zeros((B, T), dtype=torch.float32, device=dev)
        else:
            t_phys_t = t_phys.to(device=dev, dtype=torch.float32)

        if T == 0:
            empty_h = torch.empty((B, 0, d), dtype=self.compute_dtype, device=dev)
            return {
                "loss": empty_h.new_zeros((), dtype=torch.float32),
                "ce_loss": empty_h.new_zeros((), dtype=torch.float32),
                "out_raw": empty_h,
                "state": state,
                "metrics": {},
            }

        # Reset lanes whose very first token starts a new doc relative to carried state
        is_new_doc_0 = (~state.has_any) | (doc_id_t[:, 0] != state.last_doc_id)
        if reset_mask is not None:
            is_new_doc_0 = is_new_doc_0 | reset_mask[:, 0].to(device=dev, dtype=torch.bool)
        if bool((is_new_doc_0 & state.has_any).any().item()):
            state = self.reset_rolling_lanes(state, is_new_doc_0 & state.has_any)

        if reset_mask is None:
            if T > 1:
                rst_full = torch.cat([is_new_doc_0.unsqueeze(1), doc_id_t[:, 1:] != doc_id_t[:, :-1]], dim=1)
            else:
                rst_full = is_new_doc_0.unsqueeze(1)
        else:
            rm_b = reset_mask.to(device=dev, dtype=torch.bool)
            if T > 1:
                rst_full = torch.cat([(rm_b[:, 0] | is_new_doc_0).unsqueeze(1), rm_b[:, 1:] | (doc_id_t[:, 1:] != doc_id_t[:, :-1])], dim=1)
            else:
                rst_full = (rm_b[:, 0] | is_new_doc_0).unsqueeze(1)

        dt0 = torch.where(is_new_doc_0, torch.zeros((B,), dtype=torch.float32, device=dev), (t_phys_t[:, 0] - state.last_t_phys).clamp_min(0.0))
        if T > 1:
            same_doc_rest = ~rst_full[:, 1:]
            dt_rest = torch.where(same_doc_rest, (t_phys_t[:, 1:] - t_phys_t[:, :-1]).clamp_min(0.0), torch.zeros((B, T - 1), dtype=torch.float32, device=dev))
            dt_full = torch.cat([dt0.unsqueeze(1), dt_rest], dim=1)
        else:
            dt_full = dt0.unsqueeze(1)

        # Resolve budgets & thresholds
        wb_l = self.w_beta_loop()
        if loop_bias_offset is None:
            lb_tensor = -wb_l * math.log(max(beta_compute, 1e-6))
        else:
            lb_tensor = wb_l.new_tensor(float(loop_bias_offset)) + (0.0 * wb_l if in_train_grad else 0.0)
        tau_cold_eff, tau_hot_eff, tau_bw_eff = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        T_comp, _, _, _ = self._budget_targets()
        b_scale = 1.0 if grad_scale is None else float(grad_scale)
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        eff_tau_jump = self.tau_jump.detach().float() * float(beta_jump)
        K_max = int(self.cfg.k_max)

        # 1. Embed entire [B, T] window upfront
        x_embed, ddp_zero, vis_rms, aud_rms = self._embed_multimodal(
            idx,
            modality_id=mod_id,
            frame_id=frame_id,
            h_pos=h_pos,
            w_pos=w_pos,
            vision_patches=vision_patches,
            vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels,
            audio_seg_id=audio_seg_id,
            use_mm=use_mm,
        )

        # 2. HOISTED 4L Prelude (chunkwise NVRTC) + 1-shot `ingest_window_batch` (flat arena, zero O(W^2) cat!)
        init_kda_states = list(state.prelude_kda_states)
        init_dwconv_states = list(state.prelude_dwconv_states)
        init_pyr_state = state.pyramid_state

        e_full, eta_full, kda_states, dwconv_states = self._run_prelude_batched(
            x_embed, rst_full, dt_full, init_kda_states, init_dwconv_states,
            record_stats=record_stats,
        )
        pyr_state = self.stream_pyramid.ingest_window_batch(
            init_pyr_state,
            e_full,
            eta_full,
            doc_id_t,
            mod_id,
            tau_cold=tau_cold_eff,
            tau_hot=tau_hot_eff,
            enable_slot_compression=use_slot_comp,
            enable_raw_expand=use_raw_exp,
            enable_l2_pages=(use_l2_fetch and use_adaptive_l2),
            record_stats=record_stats,
        )

        # 3. Precompute SubBirkhoffMHC [M, M] tables ONCE for the entire window!
        mhc_mats = self._compute_mhc_mats()
        step_cache = self.loop_gate.prepare_step_cache()

        txt_mask = (mod_id == 0)
        n_text_window = int(txt_mask.sum().item())
        n_va_bypass_tokens = int(B * T - n_text_window)

        acc_h_chunks: list[torch.Tensor] = []
        acc_t_chunks: list[torch.Tensor] = []
        acc_flat_idx_chunks: list[torch.Tensor] = []
        boundary_cal_h: list[torch.Tensor] = []
        boundary_cal_t: list[torch.Tensor] = []

        blk_depth_policy_all: list[torch.Tensor] = []
        blk_depth_raw_all: list[torch.Tensor] = []
        blk_k_all: list[torch.Tensor] = []
        tok_depth_map = torch.zeros((B, T), dtype=torch.float32, device=dev)
        tok_entered_map = torch.zeros((B, T), dtype=torch.bool, device=dev)
        tok_pred_counts = torch.zeros((B, T), dtype=torch.int32, device=dev)

        loop_budget_total = x_embed.new_zeros((), dtype=torch.float32)
        sat_num_total = x_embed.new_zeros((), dtype=torch.float32)
        ambig_num_total = x_embed.new_zeros((), dtype=torch.float32)
        gate_den_total = x_embed.new_zeros((), dtype=torch.float32)
        total_steps_run = 0
        any_used_loop_meta = False
        any_core_called = False
        first_loop1_h: torch.Tensor | None = None
        first_loop1_h_final: torch.Tensor | None = None
        n_serial_steps = 0
        cap_out: list[int] | None = [] if self._capture_diagnostics else None

        if self._capture_diagnostics:
            self._last_h_0_list = []
            self._last_h_final_list = []
            self._last_jump_lengths = []
            self._last_max_expert_unions = []

        # Prefill handoff containers
        pf_mc_caches: list[MicroCodaBlockCache | None] = [None for _ in range(B)]
        pf_pend_x: list[list[torch.Tensor]] = [[] for _ in range(B)]
        pf_pend_d: list[list[int]] = [[] for _ in range(B)]
        pf_pend_m: list[list[int]] = [[] for _ in range(B)]
        pf_pend_r: list[list[bool]] = [[] for _ in range(B)]
        pf_pend_t: list[list[float]] = [[] for _ in range(B)]
        pf_act_jl: list[int] = [0 for _ in range(B)]
        pf_ingested_end = torch.full((B,), T - 1, dtype=torch.int64, device=dev)

        # ------------------------------------------------------------------
        # 4A. BATCHED ONE-SHOT FAST PATH FOR K_max == 1 (`seq0` & `seq1`)
        #     (On CPU, iterate per time-step `t` for exact 0.0 bit-for-bit causal isolation
        #      free of MKL SGEMM dynamic-M compaction coupling across future `t' > t`.)
        # ------------------------------------------------------------------
        if K_max == 1:
            if n_text_window > 0:
                if x_embed.is_cuda:
                    txt_nz = txt_mask.nonzero(as_tuple=False)
                    k1_slices = [(txt_nz[:, 0], txt_nz[:, 1])]
                else:
                    k1_slices = []
                    for t_i in range(T):
                        b_at_t = txt_mask[:, t_i].nonzero(as_tuple=False).squeeze(-1)
                        if int(b_at_t.numel()) > 0:
                            k1_slices.append((b_at_t, torch.full_like(b_at_t, t_i)))

                n_text_safe = max(1, n_text_window)
                for txt_b, txt_t in k1_slices:
                    n_serial_steps += 1
                    n_sub = int(txt_b.numel())
                    e_txt = e_full[txt_b, txt_t]               # [n_sub, d]

                    core_res = self._run_frontier_core(
                        e_txt,
                        txt_b,
                        txt_t,
                        pyr_state=pyr_state,
                        mhc_mats=mhc_mats,
                        R_max=R_max,
                        use_core_skip=use_core_skip,
                        use_raw_exp=use_raw_exp,
                        use_l2_fetch=use_l2_fetch,
                        beta_compute=beta_compute,
                        lb_tensor=lb_tensor,
                        tau_bw_t=tau_bw_eff,
                        t_comp=T_comp,
                        b_scale=b_scale,
                        total_window_blocks=n_text_safe,
                        step_cache=step_cache,
                        record_stats=record_stats,
                        cap_out=cap_out,
                    )

                    h_final = core_res["h_final"]
                    loop_budget_total = loop_budget_total + core_res["loop_budget_acc"]
                    ddp_zero = ddp_zero + core_res["ddp_zero"]
                    sat_num_total = sat_num_total + core_res["sat_num"]
                    ambig_num_total = ambig_num_total + core_res["ambig_num"]
                    gate_den_total = gate_den_total + core_res["gate_den"]
                    if core_res["steps_run"] > 0:
                        any_core_called = True
                        total_steps_run = max(total_steps_run, int(core_res["steps_run"]))
                        if first_loop1_h is None and core_res["h_loop1"] is not None:
                            first_loop1_h = core_res["h_loop1"]
                            first_loop1_h_final = h_final.detach()
                    if core_res["used_loop_meta"]:
                        any_used_loop_meta = True

                    blk_depth_policy = core_res["blk_depth_policy"]
                    blk_depth_raw = core_res["blk_depth_raw"]
                    entered_0 = core_res["entered_real_0"]
                    blk_depth_policy_all.append(blk_depth_policy)
                    blk_depth_raw_all.append(blk_depth_raw)
                    blk_k_all.append(torch.ones((n_sub,), dtype=torch.int64, device=dev))
                    if self._capture_diagnostics:
                        self._last_jump_lengths.extend([1] * n_sub)

                    if not self.cfg.is_wide:
                        h_out_raw = self._run_stateless_coda(h_final, record_stats=record_stats)
                    else:
                        out_ar = self._call_micro_coda(
                            h_final,
                            e_txt.unsqueeze(1),
                            None,
                            None,
                            None,
                        )
                        h_out_raw = out_ar.squeeze(1)

                    acc_h_chunks.append(h_out_raw)
                    if targets is not None:
                        acc_t_chunks.append(targets[txt_b, txt_t])
                    if return_full_hidden:
                        acc_flat_idx_chunks.append(txt_b * T + txt_t)
                    with torch.no_grad():
                        tok_depth_map[txt_b, txt_t] = blk_depth_policy
                        tok_entered_map[txt_b, txt_t] = entered_0
                        tok_pred_counts[txt_b, txt_t] = 1
        else:
            # ------------------------------------------------------------------
            # 4B. SEQUENTIAL ENTROPY-STOP JUMP PATH (`K_max > 1`)
            #   - For large GPU windows (`n_text_window > 512`, non-prefill):
            #     Two-Pass Batched Jump Discovery (`no_grad` chunked exact causal
            #     `k_cand` + exact sequential jump-chain trace -> ONE GPU-saturated
            #     batched Core+MicroCoda pass strictly on the exact jump starts!).
            #   - For tiny windows / prefill / CPU: direct sync-free serial loop.
            # ------------------------------------------------------------------
            assert self.cfg.is_wide and self.micro_coda is not None
            b_arange = torch.arange(B, device=dev, dtype=torch.int64)
            ar_offsets = torch.arange(K_max, device=dev, dtype=torch.int64)
            tril_k = torch.tril(torch.ones((1, K_max, K_max), dtype=torch.bool, device=dev))

            # Precompute O(1) V/A bypass table: next_text_pos[b, t] = smallest t' >= t with mod == 0 (or T)
            t_grid = torch.arange(T, device=dev, dtype=torch.int64).unsqueeze(0).expand(B, T)
            txt_or_T = torch.where(txt_mask, t_grid, torch.full_like(t_grid, T))
            next_text_pos = torch.cummin(txt_or_T.flip(1), dim=1).values.flip(1)  # [B, T]
            n_text_safe = max(1, n_text_window)

            use_batched_jump = (
                x_embed.is_cuda
                and (not capture_prefill_cache)
                and (n_text_window > 512)
            )
            if use_batched_jump:
                # Pass 1: chunked no_grad exact causal jump-length table k_cand_map[b, t] in [1..K_max]
                with torch.no_grad():
                    txt_nz = txt_mask.nonzero(as_tuple=False)
                    txt_b_all = txt_nz[:, 0]
                    txt_t_all = txt_nz[:, 1]
                    k_cand_map = torch.ones((B, T), dtype=torch.int64, device=dev)
                    disc_chunk = 4096
                    mhc_det = [mm.detach() for mm in mhc_mats]
                    for c0 in range(0, n_text_window, disc_chunk):
                        c1 = min(n_text_window, c0 + disc_chunk)
                        cb = txt_b_all[c0:c1]
                        ct = txt_t_all[c0:c1]
                        ce = e_full[cb, ct].detach()
                        cr_d = self._run_frontier_core(
                            ce,
                            cb,
                            ct,
                            pyr_state=pyr_state,
                            mhc_mats=mhc_det,
                            R_max=R_max,
                            use_core_skip=use_core_skip,
                            use_raw_exp=use_raw_exp,
                            use_l2_fetch=use_l2_fetch,
                            beta_compute=beta_compute,
                            lb_tensor=lb_tensor.detach(),
                            tau_bw_t=tau_bw_eff,
                            t_comp=T_comp,
                            b_scale=b_scale,
                            total_window_blocks=n_text_safe,
                            step_cache=step_cache,
                            record_stats=False,
                            cap_out=None,
                        )
                        c_pos = ct.unsqueeze(1) + ar_offsets.unsqueeze(0)
                        c_in = c_pos < T
                        c_pos_s = c_pos.clamp_max(T - 1)
                        c_bdoc = doc_id_t[cb, ct]
                        c_doc = doc_id_t[cb.unsqueeze(1), c_pos_s]
                        c_mod = mod_id[cb.unsqueeze(1), c_pos_s]
                        c_valid = (c_in & (c_doc == c_bdoc.unsqueeze(1)) & (c_mod == 0)).to(torch.int64).cumprod(dim=1).to(torch.bool)
                        c_xar = torch.cat([ce.unsqueeze(1), x_embed[cb.unsqueeze(1), c_pos_s[:, 1:]].detach()], dim=1)
                        c_out = _run_micro_coda_syncfree(
                            self.micro_coda, cr_d["h_final"], c_xar, c_valid, c_bdoc, c_doc, tril_k=tril_k
                        )
                        ent_c = self._compute_tail_entropy_chunked(c_out[:, 1:])
                        ok_c = c_valid[:, 1:] & (ent_c < eff_tau_jump)
                        acc_c = ok_c.to(torch.int64).cumprod(dim=1).to(torch.bool)
                        k_cand_map[cb, ct] = 1 + acc_c.sum(dim=1).to(torch.int64)

                    # Trace exact sequential jump chain per lane (0.5 ms on GPU!)
                    pos = torch.zeros((B,), dtype=torch.int64, device=dev)
                    jb_list: list[torch.Tensor] = []
                    jt_list: list[torch.Tensor] = []
                    jk_list: list[torch.Tensor] = []
                    while True:
                        in_b = pos < T
                        pos = torch.where(in_b, next_text_pos[b_arange, pos.clamp_max(T - 1)], pos)
                        act = (pos < T).nonzero(as_tuple=False).squeeze(-1)
                        if int(act.size(0)) == 0:
                            break
                        n_serial_steps += 1
                        pa = pos[act]
                        ka = k_cand_map[act, pa]
                        jb_list.append(act)
                        jt_list.append(pa)
                        jk_list.append(ka)
                        pos = pos.scatter(0, act, pa + ka)

                # Pass 2: ONE GPU-saturated batched Core + MicroCoda pass strictly on exact jump starts!
                if jb_list:
                    jb = torch.cat(jb_list, dim=0)
                    jt = torch.cat(jt_list, dim=0)
                    jk = torch.cat(jk_list, dim=0)
                    N_blk = int(jb.size(0))
                    e_frontier = e_full[jb, jt]

                    core_res = self._run_frontier_core(
                        e_frontier,
                        jb,
                        jt,
                        pyr_state=pyr_state,
                        mhc_mats=mhc_mats,
                        R_max=R_max,
                        use_core_skip=use_core_skip,
                        use_raw_exp=use_raw_exp,
                        use_l2_fetch=use_l2_fetch,
                        beta_compute=beta_compute,
                        lb_tensor=lb_tensor,
                        tau_bw_t=tau_bw_eff,
                        t_comp=T_comp,
                        b_scale=b_scale,
                        total_window_blocks=max(1, N_blk),
                        step_cache=step_cache,
                        record_stats=record_stats,
                        cap_out=cap_out,
                    )

                    h_final = core_res["h_final"]
                    loop_budget_total = core_res["loop_budget_acc"]
                    ddp_zero = ddp_zero + core_res["ddp_zero"]
                    sat_num_total = core_res["sat_num"]
                    ambig_num_total = core_res["ambig_num"]
                    gate_den_total = core_res["gate_den"]
                    if core_res["steps_run"] > 0:
                        any_core_called = True
                        total_steps_run = int(core_res["steps_run"])
                        first_loop1_h = core_res["h_loop1"]
                        first_loop1_h_final = h_final.detach()
                    any_used_loop_meta = bool(core_res["used_loop_meta"])

                    blk_depth_policy = core_res["blk_depth_policy"]
                    blk_depth_raw = core_res["blk_depth_raw"]
                    entered_0 = core_res["entered_real_0"]
                    blk_depth_policy_all.append(blk_depth_policy)
                    blk_depth_raw_all.append(blk_depth_raw)
                    blk_k_all.append(jk)
                    if self._capture_diagnostics:
                        self._last_jump_lengths = jk.detach().cpu().tolist()

                    cand_pos = jt.unsqueeze(1) + ar_offsets.unsqueeze(0)
                    cand_in = cand_pos < T
                    cand_pos_safe = cand_pos.clamp_max(T - 1)
                    blk_doc = doc_id_t[jb, jt]
                    cand_doc = doc_id_t[jb.unsqueeze(1), cand_pos_safe]
                    cand_mod = mod_id[jb.unsqueeze(1), cand_pos_safe]
                    cand_valid = (cand_in & (cand_doc == blk_doc.unsqueeze(1)) & (cand_mod == 0)).to(torch.int64).cumprod(dim=1).to(torch.bool)
                    x_ar_in = torch.cat([e_frontier.unsqueeze(1), x_embed[jb.unsqueeze(1), cand_pos_safe[:, 1:]]], dim=1)

                    out_ar = self._call_micro_coda(
                        h_final, x_ar_in, cand_valid, blk_doc, cand_doc, tril_k=tril_k
                    )
                    accept_mask = ar_offsets.unsqueeze(0) < jk.unsqueeze(1)

                    if in_train_grad and targets is not None and float(self.cfg.boundary_cal_weight) > 0.0:
                        rej_mask = (jk < K_max)
                        if bool(rej_mask.any().item()):
                            rej_rows = rej_mask.nonzero(as_tuple=False).squeeze(-1)
                            rej_j = jk[rej_rows]
                            rej_valid = cand_valid[rej_rows, rej_j]
                            if bool(rej_valid.any().item()):
                                r_idx = rej_rows[rej_valid]
                                r_j = rej_j[rej_valid]
                                r_pos = cand_pos_safe[r_idx, r_j]
                                r_tgt = targets[jb[r_idx], r_pos]
                                valid_tgt = (r_tgt >= 0) & (r_tgt < self.cfg.vocab_size)
                                if bool(valid_tgt.any().item()):
                                    rr = r_idx[valid_tgt]
                                    rj = r_j[valid_tgt]
                                    out_cal = self._call_micro_coda(
                                        h_final[rr].detach(),
                                        x_ar_in[rr].detach(),
                                        cand_valid[rr],
                                        blk_doc[rr],
                                        cand_doc[rr],
                                        tril_k=tril_k,
                                    )
                                    boundary_cal_h.append(out_cal[torch.arange(rr.size(0), device=dev), rj])
                                    boundary_cal_t.append(r_tgt[valid_tgt])

                    acc_h_chunks.append(out_ar[accept_mask])
                    acc_b = jb.unsqueeze(1).expand(N_blk, K_max)[accept_mask]
                    acc_t = cand_pos_safe[accept_mask]
                    if targets is not None:
                        acc_t_chunks.append(targets[acc_b, acc_t])
                    if return_full_hidden:
                        acc_flat_idx_chunks.append(acc_b * T + acc_t)

                    with torch.no_grad():
                        tok_depth_map[acc_b, acc_t] = blk_depth_policy.unsqueeze(1).expand(N_blk, K_max)[accept_mask]
                        tok_entered_map[acc_b, acc_t] = entered_0.unsqueeze(1).expand(N_blk, K_max)[accept_mask]
                        tok_pred_counts[acc_b, acc_t] += 1
            else:
                pos = torch.zeros((B,), dtype=torch.int64, device=dev)

                while True:
                    # Advance any lane currently on V/A directly past its contiguous V/A run (0 wasted V/A steps!)
                    in_b = pos < T
                    pos = torch.where(in_b, next_text_pos[b_arange, pos.clamp_max(T - 1)], pos)
                    active_lanes = (pos < T).nonzero(as_tuple=False).squeeze(-1)
                    N_act = int(active_lanes.size(0))
                    if N_act == 0:
                        break
                    n_serial_steps += 1

                    pos_act = pos[active_lanes]
                    e_frontier = e_full[active_lanes, pos_act]  # [N_act, d]

                    core_res = self._run_frontier_core(
                        e_frontier,
                        active_lanes,
                        pos_act,
                        pyr_state=pyr_state,
                        mhc_mats=mhc_mats,
                        R_max=R_max,
                        use_core_skip=use_core_skip,
                        use_raw_exp=use_raw_exp,
                        use_l2_fetch=use_l2_fetch,
                        beta_compute=beta_compute,
                        lb_tensor=lb_tensor,
                        tau_bw_t=tau_bw_eff,
                        t_comp=T_comp,
                        b_scale=b_scale,
                        total_window_blocks=n_text_safe,
                        step_cache=step_cache,
                        record_stats=record_stats,
                        cap_out=cap_out,
                    )

                    h_final = core_res["h_final"]
                    loop_budget_total = loop_budget_total + core_res["loop_budget_acc"]
                    ddp_zero = ddp_zero + core_res["ddp_zero"]
                    sat_num_total = sat_num_total + core_res["sat_num"]
                    ambig_num_total = ambig_num_total + core_res["ambig_num"]
                    gate_den_total = gate_den_total + core_res["gate_den"]
                    if core_res["steps_run"] > 0:
                        any_core_called = True
                        total_steps_run = max(total_steps_run, int(core_res["steps_run"]))
                        if first_loop1_h is None and core_res["h_loop1"] is not None:
                            first_loop1_h = core_res["h_loop1"]
                            first_loop1_h_final = h_final.detach()
                    if core_res["used_loop_meta"]:
                        any_used_loop_meta = True

                    blk_depth_policy = core_res["blk_depth_policy"]
                    blk_depth_raw = core_res["blk_depth_raw"]
                    entered_0 = core_res["entered_real_0"]
                    blk_depth_policy_all.append(blk_depth_policy)
                    blk_depth_raw_all.append(blk_depth_raw)

                    # Candidate causal AR prefix [N_act, K_max]
                    cand_pos = pos_act.unsqueeze(1) + ar_offsets.unsqueeze(0)          # [N_act, K_max]
                    cand_in = cand_pos < T
                    cand_pos_safe = cand_pos.clamp_max(T - 1)
                    blk_doc = doc_id_t[active_lanes, pos_act]                          # [N_act] int32
                    cand_doc = doc_id_t[active_lanes.unsqueeze(1), cand_pos_safe]      # [N_act, K_max]
                    cand_mod = mod_id[active_lanes.unsqueeze(1), cand_pos_safe]        # [N_act, K_max]
                    cand_ok = cand_in & (cand_doc == blk_doc.unsqueeze(1)) & (cand_mod == 0)
                    cand_valid = cand_ok.to(torch.int64).cumprod(dim=1).to(torch.bool)

                    x_ar_rest = x_embed[active_lanes.unsqueeze(1), cand_pos_safe[:, 1:]]
                    x_ar_in = torch.cat([e_frontier.unsqueeze(1), x_ar_rest], dim=1)   # [N_act, K_max, d]

                    out_ar = self._call_micro_coda(
                        h_final, x_ar_in, cand_valid, blk_doc, cand_doc, tril_k=tril_k
                    )

                    # Zero-sync single-buffer causal Shannon entropy H_{b,j} on j >= 1 (j == 0 ALWAYS accepted!)
                    with torch.no_grad():
                        tail_mask = cand_valid[:, 1:]                                  # [N_act, K_max - 1]
                        ent_tail = self._compute_tail_entropy_chunked(out_ar[:, 1:])
                        ok_tail = tail_mask & (ent_tail < eff_tau_jump)
                        acc_tail = ok_tail.to(torch.int64).cumprod(dim=1).to(torch.bool)
                        accept_mask = torch.cat(
                            [torch.ones((N_act, 1), dtype=torch.bool, device=dev), acc_tail],
                            dim=1,
                        )
                        k_act = accept_mask.sum(dim=1).to(torch.int64)                 # [N_act] in [1..K_max]

                    # Optional detached boundary calibration on first rejected token j = k_act (default 0.0)
                    if in_train_grad and targets is not None and float(self.cfg.boundary_cal_weight) > 0.0:
                        rej_mask = (k_act < K_max)
                        if bool(rej_mask.any().item()):
                            rej_rows = rej_mask.nonzero(as_tuple=False).squeeze(-1)
                            rej_j = k_act[rej_rows]
                            rej_valid = cand_valid[rej_rows, rej_j]
                            if bool(rej_valid.any().item()):
                                r_idx = rej_rows[rej_valid]
                                r_j = rej_j[rej_valid]
                                r_pos = cand_pos_safe[r_idx, r_j]
                                r_tgt = targets[active_lanes[r_idx], r_pos]
                                valid_tgt = (r_tgt >= 0) & (r_tgt < self.cfg.vocab_size)
                                if bool(valid_tgt.any().item()):
                                    rr = r_idx[valid_tgt]
                                    rj = r_j[valid_tgt]
                                    out_cal = self._call_micro_coda(
                                        h_final[rr].detach(),
                                        x_ar_in[rr].detach(),
                                        cand_valid[rr],
                                        blk_doc[rr],
                                        cand_doc[rr],
                                        tril_k=tril_k,
                                    )
                                    boundary_cal_h.append(out_cal[torch.arange(rr.size(0), device=dev), rj])
                                    boundary_cal_t.append(r_tgt[valid_tgt])

                    acc_h_chunks.append(out_ar[accept_mask])
                    acc_b_grid = active_lanes.unsqueeze(1).expand(N_act, K_max)
                    acc_b = acc_b_grid[accept_mask]
                    acc_t = cand_pos_safe[accept_mask]
                    if targets is not None:
                        acc_t_chunks.append(targets[acc_b, acc_t])
                    if return_full_hidden:
                        acc_flat_idx_chunks.append(acc_b * T + acc_t)

                    with torch.no_grad():
                        tok_depth_map[acc_b, acc_t] = blk_depth_policy.unsqueeze(1).expand(N_act, K_max)[accept_mask]
                        tok_entered_map[acc_b, acc_t] = entered_0.unsqueeze(1).expand(N_act, K_max)[accept_mask]
                        tok_pred_counts[acc_b, acc_t] += 1

                    if capture_prefill_cache:
                        reached_end = (pos_act + k_act) >= T
                        if bool(reached_end.any().item()):
                            for local_i in reached_end.nonzero(as_tuple=False).squeeze(-1).tolist():
                                lane_b = int(active_lanes[local_i].item())
                                kb = int(k_act[local_i].item())
                                p0 = int(pos_act[local_i].item())
                                pf_mc_caches[lane_b] = self._build_micro_coda_cache_for_row(
                                    h_final[local_i : local_i + 1],
                                    x_ar_in[local_i : local_i + 1, :kb],
                                    blk_doc[local_i : local_i + 1],
                                    cand_doc[local_i : local_i + 1, :kb],
                                )
                                pf_act_jl[lane_b] = kb
                                pf_ingested_end[lane_b] = p0
                                pf_pend_x[lane_b] = [x_embed[lane_b, t_u : t_u + 1].detach().clone() for t_u in range(p0 + 1, T)]
                                pf_pend_d[lane_b] = [int(doc_id_t[lane_b, t_u].item()) for t_u in range(p0 + 1, T)]
                                pf_pend_m[lane_b] = [int(mod_id[lane_b, t_u].item()) for t_u in range(p0 + 1, T)]
                                pf_pend_r[lane_b] = [bool(rst_full[lane_b, t_u].item()) for t_u in range(p0 + 1, T)]
                                pf_pend_t[lane_b] = [float(dt_full[lane_b, t_u].item()) for t_u in range(p0 + 1, T)]

                    blk_k_all.append(k_act)
                    if self._capture_diagnostics:
                        self._last_jump_lengths.extend(k_act.detach().cpu().tolist())
                    pos = pos.scatter(0, active_lanes, pos_act + k_act)

        # 4C. Prefill state rewind ONLY if any lane ended mid-jump (pf_ingested_end < T - 1)
        if capture_prefill_cache and bool((pf_ingested_end < (T - 1)).any().item()):
            with torch.no_grad():
                n_keep = (pf_ingested_end + 1).clamp_min(0)
                if B == 1 or bool((n_keep == n_keep[0]).all().item()):
                    L_k = int(n_keep[0].item())
                    e_k, eta_k, kda_states, dwconv_states = self._run_prelude_batched(
                        x_embed[:, :L_k].detach(),
                        rst_full[:, :L_k],
                        dt_full[:, :L_k],
                        init_kda_states,
                        init_dwconv_states,
                        record_stats=False,
                    )
                    pyr_state = self.stream_pyramid.ingest_window_batch(
                        init_pyr_state,
                        e_k,
                        eta_k,
                        doc_id_t[:, :L_k],
                        mod_id[:, :L_k],
                        tau_cold=tau_cold_eff,
                        tau_hot=tau_hot_eff,
                        enable_slot_compression=use_slot_comp,
                        enable_raw_expand=use_raw_exp,
                        enable_l2_pages=(use_l2_fetch and use_adaptive_l2),
                        record_stats=False,
                    )
                else:
                    b_ar = torch.arange(B, device=dev, dtype=torch.int64)
                    k_off = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
                    k_off[1:] = torch.cumsum(n_keep, dim=0).to(torch.int32)
                    S_k = int(k_off[B].item())
                    kb_idx = torch.repeat_interleave(b_ar, n_keep)
                    kt_idx = torch.arange(S_k, device=dev, dtype=torch.int64) - k_off[:-1].to(torch.int64)[kb_idx]
                    e_k, eta_k, kda_states, dwconv_states = self._run_prelude_ragged(
                        x_embed[kb_idx, kt_idx].detach(),
                        rst_full[kb_idx, kt_idx],
                        dt_full[kb_idx, kt_idx],
                        k_off,
                        init_kda_states,
                        init_dwconv_states,
                        record_stats=False,
                    )
                    pyr_state = self.stream_pyramid.ingest_ragged(
                        init_pyr_state,
                        e_k,
                        eta_k,
                        doc_id_t[kb_idx, kt_idx],
                        mod_id[kb_idx, kt_idx],
                        k_off,
                        tau_cold=tau_cold_eff,
                        tau_hot=tau_hot_eff,
                        enable_slot_compression=use_slot_comp,
                        enable_raw_expand=use_raw_exp,
                        enable_l2_pages=(use_l2_fetch and use_adaptive_l2),
                        record_stats=False,
                    )

        # 5. Finalize per-step controller statistics (zero .item() sync)
        n_text_blocks = sum(int(t.numel()) for t in blk_k_all)
        if blk_depth_policy_all:
            all_blk_depth_pol = torch.cat(blk_depth_policy_all, dim=0)
            all_blk_depth_raw = torch.cat(blk_depth_raw_all, dim=0)
            all_blk_k = torch.cat(blk_k_all, dim=0)
        else:
            all_blk_depth_pol = x_embed.new_empty((0,), dtype=torch.float32)
            all_blk_depth_raw = x_embed.new_empty((0,), dtype=torch.float32)
            all_blk_k = torch.empty((0,), dtype=torch.int64, device=dev)

        if in_train_grad and record_stats:
            if use_core_skip and n_text_blocks > 0:
                self.loop_gate.finalize_forward_stats(
                    all_blk_depth_pol.unsqueeze(0),
                    modality_id=torch.zeros((1, n_text_blocks), dtype=torch.int32, device=dev),
                    record_stats=True,
                )
            if K_max > 1 and n_text_blocks > 0:
                with torch.no_grad():
                    self._step_jump_k_sum.add_(all_blk_k.float().sum())
                    self._step_jump_blk_cnt.add_(float(n_text_blocks))

        # DDP safety ties for conditionally-skipped modules
        if in_train_grad:
            if use_core_skip and (not any_used_loop_meta):
                ddp_zero = ddp_zero + self._dummy_tie(x_embed, self.loop_gate.w_loop_meta, self.loop_gate.w_loop)
            if not any_core_called:
                ddp_zero = ddp_zero + self._dummy_tie(
                    x_embed, *self.core, self.w_raw_mqa, self.k_raw_norm, self.dyn_pkm, self.expander
                )
            if n_text_blocks == 0:
                ddp_zero = ddp_zero + self._dummy_tie(
                    x_embed, self.micro_coda, self.coda, self.expander, self.loop_gate, *self.core
                )

        # 6. Output normalization & exact chain-rule CE loss
        out_raw: torch.Tensor | None = None
        if return_full_hidden:
            out_flat = e_full.reshape(B * T, d).clone()
            if acc_h_chunks:
                cat_h = torch.cat(acc_h_chunks, dim=0)
                cat_idx = torch.cat(acc_flat_idx_chunks, dim=0)
                out_flat[cat_idx] = cat_h
            out_raw = out_flat.view(B, T, d) + ddp_zero

        ce_loss = x_embed.new_zeros((), dtype=torch.float32)
        total_loss = ce_loss
        n_accepted_tokens = 0
        n_valid_ce_tokens = 0

        if targets is not None:
            if acc_h_chunks:
                h_acc_all = torch.cat(acc_h_chunks, dim=0) + ddp_zero
                t_acc_all = torch.cat(acc_t_chunks, dim=0)
                n_accepted_tokens = int(t_acc_all.numel())
                valid_ce = (t_acc_all >= 0) & (t_acc_all < self.cfg.vocab_size)
                n_valid_ce_tokens = int(valid_ce.sum().item())
                h_acc_normed = self.norm_f(h_acc_all)
                if n_valid_ce_tokens > 0:
                    ce_loss = self._compute_ce_loss(h_acc_normed, t_acc_all, grad_scale=grad_scale)
                else:
                    ce_loss = (h_acc_normed.float().sum() * 0.0)
            else:
                ce_loss = (self.norm_f(x_embed).float().sum() * 0.0) + ddp_zero.float()

            if in_train_grad:
                aux_terms = ce_loss.new_zeros((), dtype=torch.float32)
                if use_core_skip and n_text_blocks > 0:
                    budget_loss = loop_budget_total / float(max(1, n_text_blocks))
                    aux_terms = aux_terms + (budget_loss - budget_loss.detach())
                if boundary_cal_h and float(self.cfg.boundary_cal_weight) > 0.0:
                    h_cal = self.norm_f(torch.cat(boundary_cal_h, dim=0))
                    t_cal = torch.cat(boundary_cal_t, dim=0)
                    cal_ce = self._compute_ce_loss(h_cal, t_cal, grad_scale=grad_scale)
                    aux_terms = aux_terms + float(self.cfg.boundary_cal_weight) * (cal_ce - cal_ce.detach())
                total_loss = ce_loss + b_scale * aux_terms
            else:
                total_loss = ce_loss
        else:
            n_accepted_tokens = int(tok_pred_counts.sum().item())

        # 7. Build updated RollingStreamState
        new_state = RollingStreamState(
            batch_size=B,
            prelude_kda_states=kda_states,
            prelude_dwconv_states=dwconv_states,
            pyramid_state=pyr_state,
            last_doc_id=doc_id_t[:, -1].detach().clone(),
            last_t_phys=t_phys_t[:, -1].detach().clone(),
            has_any=torch.ones((B,), dtype=torch.bool, device=dev),
            pos_global=(state.pos_global + T).detach().clone(),
            micro_coda_caches=(pf_mc_caches if capture_prefill_cache else [None for _ in range(B)]),
            pending_x_embeds=(pf_pend_x if capture_prefill_cache else [[] for _ in range(B)]),
            pending_doc_ids=(pf_pend_d if capture_prefill_cache else [[] for _ in range(B)]),
            pending_mod_ids=(pf_pend_m if capture_prefill_cache else [[] for _ in range(B)]),
            pending_reset_flags=(pf_pend_r if capture_prefill_cache else [[] for _ in range(B)]),
            pending_dt_vals=(pf_pend_t if capture_prefill_cache else [[] for _ in range(B)]),
            decode_tokens_total=0,
            decode_core_calls=0,
            decode_jump_lengths=[],
            active_jump_len=(pf_act_jl if capture_prefill_cache else [0 for _ in range(B)]),
        )

        # 8. Record unified probes & diagnostics
        self._last_token_pred_counts = tok_pred_counts.detach()
        self._last_va_bypass_count = n_va_bypass_tokens
        self._last_core_call_count = n_text_blocks
        if self._capture_diagnostics:
            self._last_max_expert_unions = list(cap_out or [])

        if record_stats or (not self.last_probes):
            self._record_seq_probes(
                ref=x_embed,
                mod_id=mod_id,
                tok_depth_map=tok_depth_map,
                tok_entered_map=tok_entered_map,
                all_blk_depth_pol=all_blk_depth_pol,
                all_blk_depth_raw=all_blk_depth_raw,
                all_blk_k=all_blk_k,
                n_va_bypass_tokens=n_va_bypass_tokens,
                total_steps_run=total_steps_run,
                first_loop1_h=first_loop1_h,
                first_loop1_h_final=first_loop1_h_final,
                sat_num=sat_num_total,
                ambig_num=ambig_num_total,
                gate_den=gate_den_total,
                vis_rms=vis_rms,
                aud_rms=aud_rms,
                record_stats=record_stats,
            )

        lp = self.last_probes

        def _f(k: str, default: float = 0.0) -> float:
            v = lp.get(k)
            if torch.is_tensor(v) and v.numel() == 1:
                fv = float(v.detach().float().item())
                return fv if math.isfinite(fv) else default
            return default

        metrics = {
            "loss": float(total_loss.detach().float().item()) if targets is not None else 0.0,
            "ce_loss": float(ce_loss.detach().float().item()) if targets is not None else 0.0,
            "n_accepted_tokens": int(n_accepted_tokens),
            "n_valid_ce_tokens": int(n_valid_ce_tokens),
            "n_va_bypass_tokens": int(n_va_bypass_tokens),
            "n_text_blocks": int(n_text_blocks),
            "n_serial_steps": int(n_serial_steps),
            "va_bypass_frac": float(n_va_bypass_tokens) / float(max(1, B * T)),
            "mean_k_jump": _f("mean_k_jump", 1.0),
            "std_k_jump": _f("std_k_jump", 0.0),
            "tau_jump": float(self.tau_jump.detach().float().item()),
            "depth_mean": _f("depth_mean", 0.0),
            "r0_frac": _f("r0_frac", 0.0),
            "r0_frac_text": _f("r0_frac_text", -1.0),
            "r0_frac_vis": _f("r0_frac_vis", -1.0),
            "r0_frac_aud": _f("r0_frac_aud", -1.0),
            "slot_rate": _f("slot_rate", 0.0),
            "page_rate": _f("page_rate", 0.0),
            "fetch_rate": _f("fetch_rate", 0.0),
        }
        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "out_raw": out_raw,
            "state": new_state,
            "metrics": metrics,
        }

    @torch.no_grad()
    def _record_seq_probes(
        self,
        *,
        ref: torch.Tensor,
        mod_id: torch.Tensor,
        tok_depth_map: torch.Tensor,
        tok_entered_map: torch.Tensor,
        all_blk_depth_pol: torch.Tensor,
        all_blk_depth_raw: torch.Tensor,
        all_blk_k: torch.Tensor,
        n_va_bypass_tokens: int,
        total_steps_run: int,
        first_loop1_h: torch.Tensor | None,
        first_loop1_h_final: torch.Tensor | None,
        sat_num: torch.Tensor,
        ambig_num: torch.Tensor,
        gate_den: torch.Tensor,
        vis_rms: torch.Tensor,
        aud_rms: torch.Tensor,
        record_stats: bool,
    ) -> None:
        dev = ref.device
        B, T = mod_id.shape
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()
        act_f = tok_entered_map.float()

        if all_blk_depth_pol.numel() > 0:
            depth_mean_all = all_blk_depth_pol.mean()
            mean_k_jump = all_blk_k.float().mean()
            std_k_jump = all_blk_k.float().std(unbiased=False)
        else:
            depth_mean_all = ref.new_zeros((), dtype=torch.float32)
            mean_k_jump = ref.new_ones((), dtype=torch.float32)
            std_k_jump = ref.new_zeros((), dtype=torch.float32)

        core_rate_all = act_f.mean() if act_f.numel() > 0 else ref.new_zeros((), dtype=torch.float32)

        rate_per_mod: list[torch.Tensor] = []
        r0_per_mod: list[torch.Tensor] = []
        depth_per_mod: list[torch.Tensor] = []
        for m_idx in range(3):
            m_sel = (mod_id == m_idx).float()
            denom = m_sel.sum()
            num_a = (act_f * m_sel).sum()
            num_d = (tok_depth_map * m_sel).sum()
            if record_stats:
                self._last_core_active_num[m_idx].copy_(num_a)
                self._last_core_active_den[m_idx].copy_(denom)
                self._last_loop_depth_num[m_idx].copy_(num_d)
                self._last_loop_depth_den[m_idx].copy_(denom)
            has_m = denom > 0.0
            r_m = torch.where(has_m, num_a / denom.clamp_min(1.0), act_f.new_full((), -1.0))
            rate_per_mod.append(r_m)
            r0_per_mod.append(torch.where(has_m, (1.0 - r_m).clamp(0.0, 1.0), act_f.new_full((), -1.0)))
            depth_per_mod.append(torch.where(has_m, num_d / denom.clamp_min(1.0), tok_depth_map.new_full((), -1.0)))

        if T >= 2:
            va_bdy = (mod_id[:, :-1] != 0) & (mod_id[:, 1:] == 0)
            b_den = va_bdy.float().sum()
            b_num = (act_f[:, 1:] * va_bdy.float()).sum()
        else:
            b_den = act_f.new_zeros(())
            b_num = act_f.new_zeros(())
        if record_stats:
            self._last_va_to_text_num.copy_(b_num)
            self._last_va_to_text_den.copy_(b_den)
        va_bdy_rate = torch.where(b_den > 0.0, b_num / b_den.clamp_min(1.0), act_f.new_full((), -1.0))

        sat_frac = sat_num / gate_den.clamp_min(1.0)
        ambig_frac = ambig_num / gate_den.clamp_min(1.0)
        if record_stats:
            self._last_loop_gate_sat_frac.copy_(sat_frac)
            self._last_loop_gate_ambig_frac.copy_(ambig_frac)

        depth_int = all_blk_depth_raw.clamp(0.0, 8.0).round().to(torch.int64).reshape(-1)
        loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
        if depth_int.numel() > 0:
            loop_depth_hist.scatter_add_(0, depth_int, torch.ones(depth_int.numel(), dtype=torch.float32, device=dev))
            loop_depth_hist.div_(float(depth_int.numel()))

        if total_steps_run >= 2 and first_loop1_h is not None and first_loop1_h_final is not None and first_loop1_h.numel() > 0:
            loop_rel_diff = (first_loop1_h_final.float() - first_loop1_h.float()).norm() / (first_loop1_h.float().norm() + 1e-6)
        else:
            loop_rel_diff = ref.new_zeros((), dtype=torch.float32)

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        head_rates = torch.stack([sm._last_head_hard_rates for sm in self._slot_modules])
        zero_f = ref.new_zeros((), dtype=torch.float32)
        m_f = ref.new_full((), float(self.cfg.m_slots), dtype=torch.float32)
        va_bypass_frac = ref.new_full((), float(n_va_bypass_tokens) / float(max(1, B * T)), dtype=torch.float32)
        k_va_f = ref.new_full((), float(self.cfg.k_va_bypass), dtype=torch.float32)

        self.last_probes = {
            "depth_mean": depth_mean_all,
            "loop_depth_mean": depth_mean_all,
            "loop_depth_mean_text": depth_per_mod[0],
            "loop_depth_mean_vis": depth_per_mod[1],
            "loop_depth_mean_aud": depth_per_mod[2],
            "loop_depth_hist": loop_depth_hist,
            "core_active_rate": core_rate_all,
            "core_active_rate_text": rate_per_mod[0],
            "core_active_rate_vis": rate_per_mod[1],
            "core_active_rate_aud": rate_per_mod[2],
            "r0_frac": (1.0 - core_rate_all).clamp(0.0, 1.0),
            "r0_frac_text": r0_per_mod[0],
            "r0_frac_vis": r0_per_mod[1],
            "r0_frac_aud": r0_per_mod[2],
            "mean_k_jump": mean_k_jump,
            "std_k_jump": std_k_jump,
            "mean_k_text": mean_k_jump,
            "mean_k_vis": torch.where((mod_id == 1).any(), k_va_f, ref.new_full((), -1.0, dtype=torch.float32)),
            "mean_k_aud": torch.where((mod_id == 2).any(), k_va_f, ref.new_full((), -1.0, dtype=torch.float32)),
            "std_k_text": std_k_jump,
            "mean_m_text": m_f,
            "mean_m_vis": zero_f.clone(),
            "mean_m_aud": zero_f.clone(),
            "std_m_text": zero_f.clone(),
            "tau_jump": self.tau_jump.detach().clone(),
            "target_k_jump": self._jump_target_k().detach().clone(),
            "va_bypass_frac": va_bypass_frac,
            "va_to_text_boundary_active_rate": va_bdy_rate,
            "slot_rate": core_sm._last_hard_rate.clone(),
            "slot_min_head_rate": head_rates.amin(),
            "slot_max_head_rate": head_rates.amax(),
            "page_rate": core_sm._last_page_rate.clone(),
            "hot_pages_per_tok": core_sm._last_hot_pages_per_tok.clone(),
            "avg_page_slots": core_sm._last_avg_page_slots.clone(),
            "fetch_rate": core_sm._last_fetch_rate.clone(),
            "bw_slots_per_tok": core_sm._last_bw_slots_per_tok.clone(),
            "target_comp": T_comp.detach().clone(),
            "target_cold": T_cold.detach().clone(),
            "target_hot": T_hot.detach().clone(),
            "target_bw": T_bw.detach().clone(),
            "lambda_loop": self.loop_gate.lambda_loop.detach().clone(),
            "b_ctrl_loop": self.loop_gate.b_ctrl_loop.detach().clone(),
            "b_r0": self.loop_gate.loop_r0_bias().detach().clone(),
            "tau_cold": self.tau_cold.detach().clone(),
            "tau_hot": self.tau_hot.detach().clone(),
            "tau_bw": self.tau_bw.detach().clone(),
            "raw_expand_ratio": core_sm._last_raw_expand_ratio.clone(),
            "g_raw_mean": core_sm._last_g_raw_mean.clone(),
            "kda_beta_e_max": torch.stack([km._last_beta_e_max for km in self._kda_modules]).amax(),
            "kda_beta_e_gt1_frac": torch.stack([km._last_beta_e_gt1_frac for km in self._kda_modules]).mean(),
            "kda_state_norm_max": torch.stack([km._last_state_norm_max for km in self._kda_modules]).amax(),
            "loop_rel_diff": loop_rel_diff,
            "slot_overflow_count": core_sm._last_overflow_count.clone(),
            "vis_stem_rms": vis_rms,
            "aud_stem_rms": aud_rms,
            "loop_gate_tanh_saturation_frac": sat_frac.clone(),
            "loop_gate_ambiguous_frac": ambig_frac.clone(),
            "slot_gate_tanh_saturation_frac": zero_f.clone(),
            "page_gate_tanh_saturation_frac": zero_f.clone(),
            "fetch_gate_tanh_saturation_frac": zero_f.clone(),
        }

    # ----- Public TBTT Rolling Window API -----

    def forward_rolling_window(
        self,
        stream_batch: dict[str, Any] | tuple[torch.Tensor, torch.Tensor],
        state: RollingStreamState | None = None,
        *,
        detach_state: bool = True,
        loop_steps: int | None = None,
        grad_scale: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        enable_multimodal: bool | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        beta_jump: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        record_stats: bool = True,
    ) -> tuple[torch.Tensor, RollingStreamState, dict[str, Any]]:
        """Execute one `B x W` TBTT rolling window across `B` persistent streams."""
        if isinstance(stream_batch, dict):
            idx = stream_batch["tokens"]
            targets = stream_batch.get("targets")
            kw_mm = {
                "modality_id": stream_batch.get("modality_id"),
                "doc_id": stream_batch.get("doc_id"),
                "reset_mask": stream_batch.get("reset_mask"),
                "lane_reset_mask": stream_batch.get("lane_reset_mask"),
                "frame_id": stream_batch.get("frame_id"),
                "t_phys": stream_batch.get("t_phys"),
                "h_pos": stream_batch.get("h_pos"),
                "w_pos": stream_batch.get("w_pos"),
                "vision_patches": stream_batch.get("vision_patches"),
                "vision_grid_hw": stream_batch.get("vision_grid_hw"),
                "audio_mels": stream_batch.get("audio_mels"),
                "audio_seg_id": stream_batch.get("audio_seg_id"),
            }
        else:
            idx, targets = stream_batch
            kw_mm = {}

        B = int(idx.size(0))
        if state is None:
            state = self.empty_rolling_state(B, device=idx.device, dtype=self.compute_dtype)

        res = self._run_sequential_window(
            idx,
            targets,
            state,
            loop_steps=loop_steps,
            grad_scale=grad_scale,
            enable_slot_compression=enable_slot_compression,
            enable_core_skip=enable_core_skip,
            enable_raw_expand=enable_raw_expand,
            enable_l2_fetch_gate=enable_l2_fetch_gate,
            enable_adaptive_l2_pages=enable_adaptive_l2_pages,
            enable_multimodal=enable_multimodal,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_storage=beta_storage,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            beta_jump=beta_jump,
            loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
            record_stats=record_stats,
            return_full_hidden=False,
            flush_trailing_state=True,
            capture_prefill_cache=False,
            **kw_mm,
        )
        new_state = self.detach_window(res["state"]) if detach_state else res["state"]
        return res["loss"], new_state, res["metrics"]

    forward_window = forward_rolling_window

    # ----- Standard `forward()` (100% compatible with all existing probes!) -----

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
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        raw_group_size: int | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        enable_multimodal: bool | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        beta_jump: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        record_stats: bool = True,
        mm_batch: dict[str, Any] | None = None,
        kda_carry_state: dict[str, Any] | None = None,
        kda_carry_mask: torch.Tensor | None = None,
        return_kda_carry: bool = False,
    ):
        _ = raw_group_size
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
            if vision_grid_hw is None:
                vision_grid_hw = mm_batch.get("vision_grid_hw")
            if audio_mels is None:
                audio_mels = mm_batch.get("audio_mels")
            if audio_seg_id is None:
                audio_seg_id = mm_batch.get("audio_seg_id")

        B = int(idx.size(0))
        dev = idx.device
        collect_carry = bool(return_kda_carry or (kda_carry_state is not None) or (kda_carry_mask is not None))

        lane_rst_mask: torch.Tensor | None = None
        if isinstance(kda_carry_state, dict) and isinstance(kda_carry_state.get("rolling_state"), RollingStreamState):
            state = kda_carry_state["rolling_state"]
            if state.batch_size != B:
                state = self.empty_rolling_state(B, device=dev, dtype=self.compute_dtype)
            elif kda_carry_mask is not None:
                cm = kda_carry_mask.reshape(B).to(device=dev)
                carry_b = (cm > 0.5) if cm.is_floating_point() else cm.to(torch.bool)
                lane_rst_mask = ~carry_b
        else:
            state = self.empty_rolling_state(B, device=dev, dtype=self.compute_dtype)

        res = self._run_sequential_window(
            idx,
            targets,
            state,
            modality_id=modality_id,
            doc_id=doc_id,
            reset_mask=reset_mask,
            lane_reset_mask=lane_rst_mask,
            frame_id=frame_id,
            t_phys=t_phys,
            h_pos=h_pos,
            w_pos=w_pos,
            vision_patches=vision_patches,
            vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels,
            audio_seg_id=audio_seg_id,
            loop_steps=loop_steps,
            grad_scale=grad_scale,
            enable_slot_compression=enable_slot_compression,
            enable_core_skip=enable_core_skip,
            enable_raw_expand=enable_raw_expand,
            enable_l2_fetch_gate=enable_l2_fetch_gate,
            enable_adaptive_l2_pages=enable_adaptive_l2_pages,
            enable_multimodal=enable_multimodal,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_storage=beta_storage,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            beta_jump=beta_jump,
            loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
            record_stats=record_stats,
            return_full_hidden=(targets is None),
            flush_trailing_state=collect_carry,
            capture_prefill_cache=False,
        )

        if collect_carry:
            det_st = self.detach_window(res["state"])
            carry_dict: dict[str, Any] = {
                f"prelude.{pi}": {"S": det_st.prelude_kda_states[pi], "dwconv": det_st.prelude_dwconv_states[pi]}
                for pi in range(len(self.prelude))
            }
            carry_dict["rolling_state"] = det_st
            self.last_kda_carry = carry_dict
        else:
            self.last_kda_carry = None

        if targets is not None:
            return (None, res["loss"], self.last_kda_carry) if return_kda_carry else (None, res["loss"])

        out_raw = res["out_raw"]
        assert out_raw is not None
        out_h = self.norm_f(out_raw)
        if query_last_idx is not None:
            out_h = out_h[torch.arange(B, device=dev), query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        logits = self._project_logits(out_h)
        return (logits, None, self.last_kda_carry) if return_kda_carry else (logits, None)

    # ----- Post-Step Controllers (Zero .item() Sync, DDP-Reducible) -----

    def _step_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        items: list[tuple[torch.Tensor, bool]] = list(self.loop_gate.step_reduction_items())
        items.extend([
            (self._step_jump_k_sum, False),
            (self._step_jump_blk_cnt, False),
        ])
        for sm in self._slot_modules:
            items.extend([
                (sm._step_k_step_sq_sum, False),
                (sm._step_k_step_cnt, False),
                (sm._step_slot_step_sq_sum, False),
                (sm._step_slot_step_cnt, False),
                (sm._step_nonforced_cnt, False),
                (sm._step_nonforced_hard, False),
                (sm._step_page_nonforced_cnt, False),
                (sm._step_page_nonforced_hard, False),
                (sm._step_page_tok_cnt, False),
                (sm._step_fetch_cnt, False),
                (sm._step_fetch_hard, False),
                (sm._step_bw_slots_sum, False),
                (sm._step_bw_tok_cnt, False),
            ])
        for m in self._moe_modules:
            items.append((m._step_counts, True))
        for pkm in self._pkm_modules:
            items.extend([
                (pkm._step_k1_counts, False),
                (pkm._step_k2_counts, False),
                (pkm._step_slot_counts, False),
                (pkm._step_q_pre_sum, False),
                (pkm._step_q_pre_cnt, False),
                (pkm._step_q_core_sum, False),
                (pkm._step_q_core_cnt, False),
            ])
        return items

    @torch.no_grad()
    def _update_tau_jump_controller(self) -> None:
        """Zero-parameter first-order `tau_jump` controller (outside AdamW, zero `.item()` sync)."""
        if int(self.cfg.k_max) <= 1:
            self._step_jump_k_sum.zero_()
            self._step_jump_blk_cnt.zero_()
            return
        has_j = self._step_jump_blk_cnt > 0.5
        mean_k = self._step_jump_k_sum / self._step_jump_blk_cnt.clamp_min(1.0)
        k_target = self._jump_target_k()
        err_k = (k_target - mean_k) / float(max(1, int(self.cfg.k_max) - 1))
        log_step = (float(self.cfg.jump_tau_lr) * err_k).clamp(-0.20, 0.20)
        new_tau = (self.tau_jump * torch.exp(log_step)).clamp(0.1, 10.0)
        self.tau_jump.copy_(torch.where(has_j, new_tau, self.tau_jump))
        self._step_jump_k_sum.zero_()
        self._step_jump_blk_cnt.zero_()

    @torch.no_grad()
    def post_step(
        self,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        _ = lr_mult
        self._opt_step.add_(1)
        if reduce_fn is not None:
            fused_reduce_tensors(self._step_reduction_items(), reduce_fn)
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()
        if self.cfg.enable_core_skip:
            self.loop_gate.update_controller(T_comp, reduce_fn=None)
        update_geo_memory_controllers(
            self._slot_modules,
            n_head=self.cfg.n_head,
            enable_slot_compression=bool(self.cfg.enable_slot_compression),
            enable_l2_fetch_gate=bool(self.cfg.enable_l2_fetch_gate),
            enable_adaptive_l2_pages=bool(self.cfg.enable_adaptive_l2_pages),
            t_cold=T_cold,
            t_hot=T_hot,
            t_bw=T_bw,
            tau_cold=self.tau_cold,
            tau_hot=self.tau_hot,
            tau_bw=self.tau_bw,
        )
        self._update_tau_jump_controller()
        for m in self._moe_modules:
            m.update_bias(reduce_fn=None)
        for pkm in self._pkm_modules:
            pkm.update_bias()
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    # ----- Streaming Inference (`prefill`, `step_decode`, `generate_seq_jump`) -----

    @torch.no_grad()
    def prefill(
        self,
        idx: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        loop_steps: int | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        beta_jump: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, RollingStreamState]:
        """Exact streaming prefill preserving active `MicroCodaBlockCache` & pending tokens for bit-exact `step_decode`."""
        B, T = idx.shape
        dev = idx.device
        state = self.empty_rolling_state(B, device=dev, dtype=self.compute_dtype)
        if T == 0:
            return torch.empty((B, 0, self.cfg.vocab_size), dtype=self.compute_dtype, device=dev), state

        res = self._run_sequential_window(
            idx,
            None,
            state,
            modality_id=modality_id,
            doc_id=doc_id,
            t_phys=t_phys,
            loop_steps=loop_steps,
            enable_slot_compression=enable_slot_compression,
            enable_core_skip=enable_core_skip,
            enable_raw_expand=enable_raw_expand,
            enable_l2_fetch_gate=enable_l2_fetch_gate,
            enable_adaptive_l2_pages=enable_adaptive_l2_pages,
            enable_multimodal=False,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_storage=beta_storage,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            beta_jump=beta_jump,
            loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
            record_stats=False,
            return_full_hidden=True,
            flush_trailing_state=False,
            capture_prefill_cache=True,
        )
        out_raw = res["out_raw"]
        assert out_raw is not None
        logits = self._project_logits(self.norm_f(out_raw))
        return logits, res["state"]

    @torch.no_grad()
    def step_decode(
        self,
        next_tok: torch.Tensor,
        state: RollingStreamState,
        *,
        doc_id: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        loop_steps: int | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        beta_jump: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, RollingStreamState]:
        """Exact streaming single-token step with TRUE multi-token jump skipping Prelude & Core!"""
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if next_tok.ndim == 1:
            next_tok = next_tok.unsqueeze(1)
        B, T1 = next_tok.shape
        if T1 != 1:
            raise ValueError(f"step_decode expects T=1, got {tuple(next_tok.shape)}")
        dev = next_tok.device

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)

        wb_l = self.w_beta_loop()
        lb_tensor = (
            wb_l.new_tensor(float(loop_bias_offset))
            if loop_bias_offset is not None
            else (-wb_l * math.log(max(beta_compute, 1e-6)))
        )
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        T_comp, _, _, _ = self._budget_targets()
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        eff_tau_jump = float((self.tau_jump.detach().float() * float(beta_jump)).item())
        K_max = int(self.cfg.k_max)

        has_prev = state.has_any
        if doc_id is None:
            is_bos = (
                (next_tok[:, 0] == self.cfg.bos_id)
                if self.cfg.bos_id is not None
                else torch.zeros((B,), dtype=torch.bool, device=dev)
            )
            doc_cur = torch.where(has_prev, state.last_doc_id + is_bos.to(torch.int32), is_bos.to(torch.int32))
        else:
            doc_cur = doc_id.reshape(B).to(device=dev, dtype=torch.int32)
        mod_cur = (
            torch.zeros((B,), dtype=torch.int32, device=dev)
            if modality_id is None
            else modality_id.reshape(B).to(device=dev, dtype=torch.int32)
        )
        is_new_doc = (~has_prev) | (doc_cur != state.last_doc_id)
        tp_cur = torch.zeros((B,), dtype=torch.float32, device=dev) if t_phys is None else t_phys.reshape(B).to(device=dev, dtype=torch.float32)
        dt_cur = torch.where(is_new_doc, torch.zeros_like(tp_cur), (tp_cur - state.last_t_phys).clamp_min(0.0))

        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x_embed_t = self.text_norm(F.embedding(next_tok, wte_cached))
        else:
            x_embed_t = self.text_norm(self.wte(next_tok).to(dtype=self.compute_dtype))  # [B, 1, d]

        logits_out: list[torch.Tensor | None] = [None for _ in range(B)]
        need_core_lanes: list[int] = []
        need_flush_only_lanes: list[int] = []

        for bi in range(B):
            m_b = int(mod_cur[bi].item())
            d_b = int(doc_cur[bi].item())
            rst_b = bool(is_new_doc[bi].item())
            dt_b = float(dt_cur[bi].item())
            state.pending_x_embeds[bi].append(x_embed_t[bi].detach())
            state.pending_doc_ids[bi].append(d_b)
            state.pending_mod_ids[bi].append(m_b)
            state.pending_reset_flags[bi].append(rst_b)
            state.pending_dt_vals[bi].append(dt_b)

            if m_b != 0:
                state.micro_coda_caches[bi] = None
                if state.active_jump_len[bi] > 0:
                    state.decode_jump_lengths.append(state.active_jump_len[bi])
                    state.active_jump_len[bi] = 0
                need_flush_only_lanes.append(bi)
                continue

            cache_bi = state.micro_coda_caches[bi]
            can_try_jump = (
                self.cfg.is_wide
                and self.micro_coda is not None
                and K_max > 1
                and cache_bi is not None
                and (not rst_b)
                and cache_bi.ar_len < K_max
                and int(cache_bi.blk_doc[0].item()) == d_b
            )
            if can_try_jump:
                assert self.micro_coda is not None and cache_bi is not None
                y_try, cache_next = self.micro_coda.step(x_embed_t[bi : bi + 1], cache_bi, doc_cur[bi : bi + 1])
                lg_try = self._project_logits(self.norm_f(y_try))
                lg_f = lg_try.float()
                ent_val = float((torch.logsumexp(lg_f, dim=-1) - (F.softmax(lg_f, dim=-1) * lg_f).sum(dim=-1)).item())
                if ent_val < eff_tau_jump:
                    state.micro_coda_caches[bi] = cache_next
                    logits_out[bi] = lg_try
                    state.decode_tokens_total += 1
                    state.active_jump_len[bi] += 1
                    continue

            if state.active_jump_len[bi] > 0:
                state.decode_jump_lengths.append(state.active_jump_len[bi])
                state.active_jump_len[bi] = 0
            need_core_lanes.append(bi)

        flush_lanes = set(need_core_lanes) | set(need_flush_only_lanes)
        if flush_lanes:
            xs_list: list[torch.Tensor] = []
            rst_list: list[bool] = []
            dt_list: list[float] = []
            doc_list: list[int] = []
            mod_list: list[int] = []
            counts = [0] * B
            for bi in range(B):
                if bi in flush_lanes and state.pending_x_embeds[bi]:
                    k_bi = len(state.pending_x_embeds[bi])
                    counts[bi] = k_bi
                    xs_list.extend(state.pending_x_embeds[bi])
                    rst_list.extend(state.pending_reset_flags[bi])
                    dt_list.extend(state.pending_dt_vals[bi])
                    doc_list.extend(state.pending_doc_ids[bi])
                    mod_list.extend(state.pending_mod_ids[bi])
                    state.pending_x_embeds[bi] = []
                    state.pending_reset_flags[bi] = []
                    state.pending_dt_vals[bi] = []
                    state.pending_doc_ids[bi] = []
                    state.pending_mod_ids[bi] = []

            lane_offsets = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
            lane_offsets[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int32, device=dev), dim=0)
            x_flat = torch.cat(xs_list, dim=0)
            rst_flat = torch.tensor(rst_list, dtype=torch.bool, device=dev)
            dt_flat = torch.tensor(dt_list, dtype=torch.float32, device=dev)
            doc_flat = torch.tensor(doc_list, dtype=torch.int32, device=dev)
            mod_flat = torch.tensor(mod_list, dtype=torch.int32, device=dev)

            e_flat, eta_flat, new_kda, new_dw = self._run_prelude_ragged(
                x_flat, rst_flat, dt_flat, lane_offsets,
                state.prelude_kda_states, state.prelude_dwconv_states,
                record_stats=False,
            )
            state.prelude_kda_states = new_kda
            state.prelude_dwconv_states = new_dw
            state.pyramid_state = self.stream_pyramid.ingest_ragged(
                state.pyramid_state,
                e_flat,
                eta_flat,
                doc_flat,
                mod_flat,
                lane_offsets,
                tau_cold=tau_cold_t,
                tau_hot=tau_hot_t,
                enable_slot_compression=use_slot_comp,
                enable_raw_expand=use_raw_exp,
                enable_l2_pages=(use_l2_fetch and use_adaptive_l2),
                record_stats=False,
            )

            for bi in need_flush_only_lanes:
                idx_end = int(lane_offsets[bi + 1].item()) - 1
                logits_out[bi] = self._project_logits(self.norm_f(e_flat[idx_end : idx_end + 1].unsqueeze(0)))

            if need_core_lanes:
                act_t = torch.tensor(need_core_lanes, dtype=torch.int64, device=dev)
                front_idx = lane_offsets[act_t + 1].to(torch.int64) - 1
                e_front = e_flat[front_idx]
                step_cache = self.loop_gate.prepare_step_cache()
                mhc_mats = self._compute_mhc_mats()

                core_res = self._run_frontier_core(
                    e_front,
                    act_t,
                    None,
                    pyr_state=state.pyramid_state,
                    mhc_mats=mhc_mats,
                    R_max=R_max,
                    use_core_skip=use_core_skip,
                    use_raw_exp=use_raw_exp,
                    use_l2_fetch=use_l2_fetch,
                    beta_compute=beta_compute,
                    lb_tensor=lb_tensor,
                    tau_bw_t=tau_bw_t,
                    t_comp=T_comp,
                    b_scale=1.0,
                    total_window_blocks=max(1, len(need_core_lanes)),
                    step_cache=step_cache,
                    record_stats=False,
                    cap_out=None,
                )
                h_final = core_res["h_final"]

                if not self.cfg.is_wide:
                    y_coda = self._run_stateless_coda(h_final, record_stats=False)
                    lg_coda = self._project_logits(self.norm_f(y_coda))
                    for li_i, bi in enumerate(need_core_lanes):
                        logits_out[bi] = lg_coda[li_i : li_i + 1].unsqueeze(1)
                        state.decode_tokens_total += 1
                        state.decode_core_calls += 1
                        state.active_jump_len[bi] = 1
                else:
                    assert self.micro_coda is not None
                    m_1 = torch.full((1,), int(self.cfg.m_slots), dtype=torch.int64, device=dev)
                    for li_i, bi in enumerate(need_core_lanes):
                        cache_new = self.micro_coda.init_block_cache(
                            h_final[li_i : li_i + 1], m_1, doc_cur[bi : bi + 1]
                        )
                        y_0, cache_new = self.micro_coda.step(
                            e_front[li_i : li_i + 1].unsqueeze(1), cache_new, doc_cur[bi : bi + 1]
                        )
                        state.micro_coda_caches[bi] = cache_new
                        logits_out[bi] = self._project_logits(self.norm_f(y_0))
                        state.decode_tokens_total += 1
                        state.decode_core_calls += 1
                        state.active_jump_len[bi] = 1

        state.last_doc_id.copy_(doc_cur)
        state.last_t_phys.copy_(tp_cur)
        state.has_any.fill_(True)
        state.pos_global.add_(1)

        if state.decode_core_calls > 0:
            mk = float(state.decode_tokens_total) / float(state.decode_core_calls)
            mk_t = x_embed_t.new_full((), mk, dtype=torch.float32)
            self.last_probes["mean_k_jump"] = mk_t
            self.last_probes["mean_k_text"] = mk_t

        return torch.cat([lg for lg in logits_out if lg is not None], dim=0), state

    @torch.no_grad()
    def generate_seq_jump(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 0.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        beta_jump: float = 1.0,
        return_stats: bool = False,
        **budget_kw: Any,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Multi-token streaming jump generation using the exact `H_j < tau_jump * beta_jump` rule."""
        if idx.ndim != 2 or idx.size(0) != 1:
            raise ValueError(f"generate_seq_jump expects [1, T], got {tuple(idx.shape)}")
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if max_new_tokens <= 0:
            empty_stats = {"decode_tokens": 0, "core_calls": 0, "mean_k_jump": 1.0, "jump_lengths": [], "elapsed_s": 0.0, "decode_tok_per_sec": 0.0}
            return (idx, empty_stats) if return_stats else idx

        was_training = bool(self.training)
        self.eval()
        try:
            with self.eval_bf16_cache():
                logits_pre, state = self.prefill(
                    idx[:, -self.cfg.sequence_len:],
                    loop_steps=loop_steps,
                    beta_jump=beta_jump,
                    **budget_kw,
                )
                logits_last = logits_pre[:, -1, :]
                if idx.is_cuda:
                    torch.cuda.synchronize(idx.device)
                t0 = time.perf_counter()
                gen_ids: list[int] = []
                cur_seq = idx
                for step_i in range(max_new_tokens):
                    if step_i > 0:
                        logits_step, state = self.step_decode(
                            next_id,
                            state,
                            loop_steps=loop_steps,
                            beta_jump=beta_jump,
                            **budget_kw,
                        )
                        logits_last = logits_step[:, -1, :]
                    if temperature <= 0.0 and repetition_penalty == 1.0 and no_repeat_ngram_size == 0 and top_k is None:
                        next_id = logits_last.argmax(dim=-1, keepdim=True)
                    else:
                        next_id = sample_next_token(
                            logits_last,
                            cur_seq,
                            temperature=max(temperature, 1e-6),
                            top_k=(1 if temperature <= 0.0 else top_k),
                            repetition_penalty=repetition_penalty,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                        )
                    cur_seq = torch.cat([cur_seq, next_id], dim=1)
                    gen_ids.append(int(next_id.item()))
                if idx.is_cuda:
                    torch.cuda.synchronize(idx.device)
                elapsed_s = max(1e-7, time.perf_counter() - t0)

            all_jl = list(state.decode_jump_lengths)
            if state.active_jump_len and state.active_jump_len[0] > 0:
                all_jl.append(state.active_jump_len[0])
            mean_k = float(state.decode_tokens_total) / float(max(1, state.decode_core_calls)) if state.decode_core_calls > 0 else 1.0
            stats = {
                "decode_tokens": int(len(gen_ids)),
                "step_decode_tokens": int(state.decode_tokens_total),
                "core_calls": int(state.decode_core_calls),
                "mean_k_jump": round(mean_k, 4),
                "jump_lengths": all_jl,
                "elapsed_s": round(elapsed_s, 6),
                "decode_tok_per_sec": round(float(len(gen_ids)) / elapsed_s, 2),
            }
            return (cur_seq, stats) if return_stats else cur_seq
        finally:
            self.train(was_training)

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
        use_streaming: bool = True,
        **budget_kw: Any,
    ):
        if idx.ndim != 2 or idx.size(0) != 1:
            raise ValueError(f"generate_iter expects [1, T], got {tuple(idx.shape)}")
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if max_new_tokens <= 0:
            return
        with self.eval_bf16_cache():
            if use_streaming:
                logits_pre, state = self.prefill(idx[:, -self.cfg.sequence_len:], loop_steps=loop_steps, **budget_kw)
                logits_last = logits_pre[:, -1, :]
                for step_i in range(max_new_tokens):
                    if step_i > 0:
                        logits_step, state = self.step_decode(next_id, state, loop_steps=loop_steps, **budget_kw)
                        logits_last = logits_step[:, -1, :]
                    next_id = sample_next_token(
                        logits_last, idx,
                        temperature=temperature, top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    idx = torch.cat([idx, next_id], dim=1)
                    yield int(next_id.item())
                return

            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.sequence_len:]
                logits, _ = self(idx_cond, loop_steps=loop_steps, last_token_only=True, record_stats=False, **budget_kw)
                assert logits is not None
                next_id = sample_next_token(
                    logits[:, -1, :], idx_cond,
                    temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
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
        use_streaming: bool = True,
        **budget_kw: Any,
    ) -> torch.Tensor:
        new_ids = list(
            self.generate_iter(
                idx,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                loop_steps=loop_steps,
                use_streaming=use_streaming,
                **budget_kw,
            )
        )
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)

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
        **budget_kw: Any,
    ) -> list[list[int]]:
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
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
            buf[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            doc_buf[i, : len(s)] = 0

        with self.eval_bf16_cache():
            for _ in range(max_new_tokens):
                for i in range(B):
                    if cur_lens[i] >= seq_cap:
                        buf[i, :-1] = buf[i, 1:].clone()
                        doc_buf[i, :-1] = doc_buf[i, 1:].clone()
                        cur_lens[i] = seq_cap - 1
                win_len = max(cur_lens)
                if win_len >= buf.size(1):
                    buf = torch.cat([buf, torch.full((B, 1), pad_id, dtype=torch.long, device=dev)], dim=1)
                    doc_buf = torch.cat([doc_buf, torch.ones((B, 1), dtype=torch.int32, device=dev)], dim=1)
                q_last = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=dev)
                logits, _ = self(
                    buf[:, :win_len],
                    doc_id=doc_buf[:, :win_len],
                    loop_steps=loop_steps,
                    query_last_idx=q_last,
                    record_stats=False,
                    **budget_kw,
                )
                assert logits is not None
                logits_f = logits[:, -1, :].float()
                for i in range(B):
                    seq_row = buf[i, : cur_lens[i]]
                    if repetition_penalty != 1.0:
                        _apply_repetition_penalty(logits_f[i], seq_row, repetition_penalty)
                    if no_repeat_ngram_size > 0:
                        _ban_repeat_ngrams(seq_row, logits_f[i], no_repeat_ngram_size)
                logits_f = logits_f / max(temperature, 1e-6)
                if top_k is not None:
                    v, _ = torch.topk(logits_f, min(top_k, logits_f.size(-1)))
                    logits_f[logits_f < v[:, [-1]]] = float("-inf")
                next_ids = torch.multinomial(F.softmax(logits_f, dim=-1), num_samples=1).squeeze(-1)
                for i, nid in enumerate(next_ids.tolist()):
                    pos_i = cur_lens[i]
                    buf[i, pos_i] = nid
                    doc_buf[i, pos_i] = 0
                    cur_lens[i] = pos_i + 1
                    seqs[i].append(int(nid))
        return seqs


# ---------------------------------------------------------------------------
# 5. Factory Builder & Registry Verification
# ---------------------------------------------------------------------------

def build_loop_omni_v5_seq_model(
    model_cfg: Any,
    compute_dtype: torch.dtype | None = None,
) -> LoopOmniV5SeqModel:
    """Build and initialize a Loop-Omni v0.5.0-r2 Sequential-in-Time model."""
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")

    raw = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS.items()
    }
    extra: dict[str, Any] = {}
    if hasattr(model_cfg, "get_arch_config") and callable(model_cfg.get_arch_config):
        sub = model_cfg.get_arch_config("loop_omni_v5_seq")
        if isinstance(sub, dict):
            extra = sub
    if not extra:
        sub_attr = getattr(model_cfg, "loop_omni_v5_seq", None)
        if isinstance(sub_attr, dict):
            extra = sub_attr

    raw_var = str(extra.get("variant", raw["variant"]))
    norm_var = _VARIANT_ALIASES.get(raw_var, raw_var)
    if norm_var == "seq_stateless_k1":
        raw["k_max"] = 1
        raw["m_slots"] = 1
        raw["jump_target_k"] = 1.0
        raw["moe_routed_core"] = 28
    elif norm_var == "seq_wide_m4_k1":
        raw["k_max"] = 1
        raw["m_slots"] = 4
        raw["jump_target_k"] = 1.0
        raw["moe_routed_core"] = 26
    raw.update(extra)
    raw["variant"] = norm_var

    valid_names = {f.name for f in fields(LoopOmniV5SeqConfig)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    cfg = LoopOmniV5SeqConfig(
        sequence_len=int(model_cfg.sequence_len),
        vocab_size=int(model_cfg.vocab_size),
        n_embd=int(model_cfg.n_embd),
        n_head=int(model_cfg.n_head),
        head_dim=int(model_cfg.head_dim),
        **filtered,
    )
    model = LoopOmniV5SeqModel(cfg, compute_dtype=compute_dtype)
    model.init_weights()
    return model


if V5_SEQ_MODEL_SPEC.name not in MODEL_REGISTRY:
    register_model(V5_SEQ_MODEL_SPEC)


__all__ = [
    "DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS",
    "LOOP_OMNI_V5_SEQ_VERSION",
    "LoopOmniV5SeqConfig",
    "LoopOmniV5SeqModel",
    "RollingStreamState",
    "TokenExpander1ToM",
    "V5_SEQ_MODEL_SPEC",
    "V5_SEQ_OPTIM_POLICY",
    "build_loop_omni_v5_seq_model",
]
