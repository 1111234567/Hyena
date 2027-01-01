# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0 Dynamic-K + Dynamic-M architectures (`src.loop_omni.models.loop_omni_v5`).

Provides both v0.5.0 experimental architectures cleanly assembled on top of the
shared `src.loop_omni.nn` primitives and zero-modification NVRTC kernels:
1. `StatelessCoreV5Model` (Arm 1 — `StatelessCore-4P`):
   4L Prelude (`KDA+` + PC MoE, `DynPKM#1 @ L2`) -> `SplitLoopGate` + cross-row 1D
   flat compaction -> 4L Stateless Core (`L4 SlotMHA W_local=64, max_raw=128` +
   `CoreMoE E=28` + `DynPKM#2` -> `L5-L7 SwiGLU(384) + CoreMoE E=28`) -> 1L Coda `KDA+`.
   Aligned to `46,753,511` waking trainable params (`+0.039%` vs v0.4.0 Arm 0).
2. `SymPackerWideCoreV5Model` (Arm 2a Fixed `K=4, M=4` & Arm 2b `Dyn-KM Route B2`):
   4L Prelude -> single `SlotPyramid` (`W_local=64, max_raw=128`) -> `BoundaryScanner`
   (Route B2, with `"a"` switch) + FP64 normalized prefix bucketing -> `WidthGate`
   -> `TokenPacker1L` -> `SplitLoopGate` (active-slot Frobenius `log1p_rel`, strict `R=0`
   identity passthrough `H_final == H_0`) -> 1D-compacted Stateless Wide Core 4L (`L4`
   pooled single-port `query_indices = e_b` pyramid read + slot-gated writeback +
   variable-width `CAP=6` block-shared `CoreMoE E=26` + `DynPKM#2`; `L5-L7` `[m_b x m_b]`
   intra-block MHA + `SubBirkhoffMHC` + `CAP=6` `CoreMoE E=26`) -> `MicroCoda2L` ->
   1:1 exact scatter `[B, T, d]` -> `norm_f` + tied `lm_head` -> exact AR CE + decoupled `L_ent`.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, fields
import math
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
    _extract_kda_carry_entry,
    _kda_v4_init_a_log,
    _kda_v4_init_dt_bias,
    _mask_kda_carry_pair,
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
from ..nn.moe import V3IsoExpMoE, accumulate_masked_expert_counts
from ..nn.multimodal import AudioConvStem, VisionFrontendV4
from ..nn.norm import (
    AnchorRMSNorm,
    BF16Linear,
    CTRL_BOS_ID,
    CTRL_PAD_ID,
    HeadAnchorRMSNorm,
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
    BoundaryScanner,
    BoundaryScannerState,
    MicroCoda2L,
    MicroCodaBlockCache,
    SubBirkhoffMHC,
    TokenPacker1L,
    WidthGate,
    _dense_sdpa_with_sink,
    build_block_layout,
    fp64_prefix_bucket_boundaries,
)
from ..nn.pkm import DynPKM, V3DynPKM
from ..nn.sampling import (
    _apply_repetition_penalty,
    _ban_repeat_ngrams,
    sample_next_token,
    validate_sampling_args,
)
from ..nn.slot_pyramid import SlotPyramidAttentionV4, SlotPyramidState
from . import (
    DEFAULT_LOOP_OMNI_V5_PARAMS,
    LOOP_OMNI_V5_VERSION,
    MODEL_REGISTRY,
    V5_MODEL_SPEC,
    V5_OPTIM_POLICY,
    register_model,
)


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

@dataclass
class LoopOmniV5Config:
    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    arch: str = "loop_omni_v5"
    variant: str = "sym_packer_wide_core"  # "stateless_core" | "sym_packer_wide_core"
    dynamic_k: bool = True
    dynamic_m: bool = True
    k_max: int = 8
    m_max: int = 8
    k_target: float = 4.0
    m_target: float = 4.0
    fixed_k: int = 4
    fixed_m: int = 4
    moe_block_cap: int = 6
    boundary_route: str = "b2"             # "b2" | "a"
    scanner_dim: int = 64
    scanner_eta_k: float = 0.05
    width_explore_prob: float = 0.05
    mhc_sinkhorn_iters: int = 12
    packer_ffn_dim: int = 512
    micro_coda_layers: int = 2
    micro_coda_ffn_dim: int = 640
    stateless_mixer_ffn_dim: int = 384
    use_1d_compaction: bool = True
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
    def n_eff_layers(self) -> int:
        if self.variant == "sym_packer_wide_core":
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
        if self.variant not in {"stateless_core", "sym_packer_wide_core"}:
            raise ValueError(f"LoopOmniV5Config: invalid variant={self.variant!r}")
        if self.boundary_route not in {"b2", "a"}:
            raise ValueError(f"LoopOmniV5Config: invalid boundary_route={self.boundary_route!r}")
        if abs(float(self.anchor_orth_decay)) > 0.0:
            raise ValueError("LoopOmniV5Config: anchor_orth_decay must be 0.0")
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniV5Config: n_embd / n_head must equal head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniV5Config: n_embd and head_dim must be multiples of 16")
        if self.d_raw != 2 * self.head_dim:
            raise ValueError("LoopOmniV5Config: d_raw must equal 2 * head_dim")
        if self.k_max < 1 or self.m_max < 1:
            raise ValueError("LoopOmniV5Config: k_max and m_max must be >= 1")
        if not (1 <= self.fixed_k <= self.k_max) or not (1 <= self.fixed_m <= self.m_max):
            raise ValueError("LoopOmniV5Config: fixed_k/fixed_m must be within [1, k_max/m_max]")
        if self.moe_block_cap < self.moe_core_topk:
            raise ValueError("LoopOmniV5Config: moe_block_cap must be >= moe_core_topk")
        if self.ckpt_mode not in _VALID_CKPT_MODES:
            raise ValueError(f"LoopOmniV5Config: invalid ckpt_mode={self.ckpt_mode!r}")


# ---------------------------------------------------------------------------
# 2. v0.5.0 Sub-blocks (Prelude/Coda KDA, StatelessCore, WideCore)
# ---------------------------------------------------------------------------

class _KdaMoEBlock(nn.Module):
    """Standard Prelude/Coda KDA+ + PC MoE block."""

    def __init__(self, cfg: LoopOmniV5Config) -> None:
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


class StatelessSwiGLUMixer(nn.Module):
    """Stateless 64-aligned gated SwiGLU mixer replacing Core KDA+ in Arm 1 (`fused_shared_swiglu_nvrtc`)."""

    def __init__(self, d_model: int, ffn_dim: int = 384) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ffn_dim = int(ffn_dim)
        self.w_s_gate = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_up = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_down = BF16Linear(self.ffn_dim, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.d_model)
        if x_2d.size(0) == 0:
            return x
        y = fused_shared_swiglu_nvrtc(
            x_2d,
            self.w_s_gate.weight,
            self.w_s_up.weight,
            self.w_s_down.weight,
            w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
            w_down_bf16=getattr(self, "_w_s_down_bf16", None),
        )
        return y.view(orig_shape)


class StatelessCoreBlock(nn.Module):
    """Arm 1 Core block: L0 `SlotPyramidAttentionV4` + `CoreMoE`; L1-L3 `StatelessSwiGLUMixer` + `CoreMoE`."""

    def __init__(self, cfg: LoopOmniV5Config, *, is_slot_layer: bool) -> None:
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


class WideIntraBlockMHA(nn.Module):
    """Arm 2 L5-L7 `[m_b x m_b]` unmasked intra-block MHA with `sink_sigma` (zero RoPE, 1D-compacted QKV/O)."""

    def __init__(self, d_model: int, n_head: int, head_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.attn_scale = 1.0 / math.sqrt(float(head_dim))

        self.wq = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wk = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wv = BF16Linear(self.d_model, self.d_model, bias=False)
        self.w_gate = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wo = BF16Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((self.n_head,), -2.0, dtype=torch.float32))

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def forward_compacted(
        self,
        x_flat: torch.Tensor,          # [S_tot, d] (pre-normed active slots)
        blk_slot_valid: torch.Tensor,  # [N_act, M_max] bool
    ) -> torch.Tensor:
        """Compute `[m_b x m_b]` intra-block attention using 1D-compacted QKV/Gate/O projections."""
        S_tot, d = x_flat.shape
        N_act, M = blk_slot_valid.shape
        H, dh = self.n_head, self.head_dim
        if S_tot == 0 or N_act == 0:
            return x_flat

        q_r, k_r, v_r, g_r = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, x_flat, (d, d, d, d)
        )
        q_f = self.q_norm(q_r.view(S_tot, H, dh))
        k_f = self.k_norm(k_r.view(S_tot, H, dh))
        v_f = v_r.view(S_tot, H, dh)

        q_pad = q_f.new_zeros((N_act, M, H, dh))
        k_pad = k_f.new_zeros((N_act, M, H, dh))
        v_pad = v_f.new_zeros((N_act, M, H, dh))
        q_pad[blk_slot_valid] = q_f
        k_pad[blk_slot_valid] = k_f
        v_pad[blk_slot_valid] = v_f

        attn_mask = blk_slot_valid[:, None, None, :].expand(N_act, 1, M, M)
        o_pad = _dense_sdpa_with_sink(
            q_pad.transpose(1, 2),
            k_pad.transpose(1, 2),
            v_pad.transpose(1, 2),
            attn_mask,
            self.sink_sigma,
            self.attn_scale,
        )  # [N_act, H, M, dh]
        o_flat = o_pad.transpose(1, 2).contiguous()[blk_slot_valid].reshape(S_tot, d)
        o_gated = o_flat * torch.sigmoid(g_r)
        return _run_bf16_linear(self.wo, o_gated)


def _run_capped_block_shared_moe(
    moe: V3IsoExpMoE,
    x_flat: torch.Tensor,          # [S_tot, d]
    dh_flat: torch.Tensor,         # [S_tot, d]
    blk_slot_valid: torch.Tensor,  # [N_act, M_max] bool
    slot_to_blk: torch.Tensor,     # [S_tot] int64 in [0..N_act-1]
    *,
    cap: int,
    record_stats: bool = True,
    capture_cap_out: list[int] | None = None,
) -> torch.Tensor:
    """Variable-width `CAP`-capped block-shared CoreMoE directly calling unmodified `kernels.moe`."""
    S_tot, d = x_flat.shape
    N_act, M = blk_slot_valid.shape
    E = moe.n_routed
    if S_tot == 0 or N_act == 0:
        return x_flat

    eff_cap = max(moe.topk, min(int(cap), E))
    do_stats = bool(record_stats and moe.training and torch.is_grad_enabled())

    r_in = torch.cat([x_flat, dh_flat], dim=-1).float()
    raw_scores = torch.sigmoid(moe.router(r_in))           # [S_tot, E]
    sel_scores = raw_scores + moe.expert_bias.unsqueeze(0)  # [S_tot, E]

    # Block-level Top-CAP pool across active slots m < M_b
    sel_pad = sel_scores.new_full((N_act, M, E), float("-inf"))
    sel_pad[blk_slot_valid] = sel_scores
    blk_max_scores = sel_pad.amax(dim=1)  # [N_act, E]
    _, blk_pool = blk_max_scores.topk(eff_cap, dim=-1)  # [N_act, eff_cap]

    # Per-slot Top-k strictly inside its block's CAP expert pool
    cand_exp = blk_pool[slot_to_blk]             # [S_tot, eff_cap]
    cand_sel = sel_scores.gather(1, cand_exp)    # [S_tot, eff_cap]
    _, local_idx = cand_sel.topk(moe.topk, dim=-1)
    topk_idx = cand_exp.gather(1, local_idx)     # [S_tot, topk]
    raw_sig = raw_scores.gather(1, topk_idx)
    weights = raw_sig if moe.unnorm_gate else (raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6))

    if capture_cap_out is not None:
        with torch.no_grad():
            # Verify exact unique expert union size per block
            oh = torch.zeros((N_act, E), dtype=torch.bool, device=x_flat.device)
            blk_rep = slot_to_blk.unsqueeze(1).expand_as(topk_idx)
            oh.index_put_((blk_rep.reshape(-1), topk_idx.reshape(-1)), torch.ones(topk_idx.numel(), dtype=torch.bool, device=x_flat.device))
            max_u = int(oh.sum(dim=1).max().item()) if N_act > 0 else 0
            capture_cap_out.append(max_u)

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

    # Selective FP8 fallback path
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


class WideCoreBlock(nn.Module):
    """Arm 2 Core block: L0 pooled single-port `SlotPyramidAttentionV4` + slot gate; L1-L3 `WideIntraBlockMHA` + `SubBirkhoffMHC`."""

    def __init__(self, cfg: LoopOmniV5Config, *, is_mem_layer: bool) -> None:
        super().__init__()
        self.is_mem_layer = bool(is_mem_layer)
        self.m_max = int(cfg.m_max)
        self.moe_block_cap = int(cfg.moe_block_cap)
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if self.is_mem_layer:
            self.attn: nn.Module = SlotPyramidAttentionV4(cfg.slot_cfg_view())
            self.q_pool_logits = nn.Parameter(torch.zeros(self.m_max, dtype=torch.float32))
            self.w_mgate = BF16Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.b_mem_slot = nn.Parameter(torch.zeros((self.m_max, cfg.n_embd), dtype=torch.float32))
            self.mhc_attn: SubBirkhoffMHC | None = None
            self.mhc_moe: SubBirkhoffMHC | None = None
        else:
            self.attn = WideIntraBlockMHA(cfg.n_embd, cfg.n_head, cfg.head_dim)
            self.mhc_attn = SubBirkhoffMHC(self.m_max, n_iters=cfg.mhc_sinkhorn_iters)
            self.mhc_moe = SubBirkhoffMHC(self.m_max, n_iters=cfg.mhc_sinkhorn_iters)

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
# 3. Shared V5 Base Class (Frontend, 4L Prelude, Budget/Probes, Init, Sampling)
# ---------------------------------------------------------------------------

class _LoopOmniV5Base(nn.Module):
    """Shared waking backbone, multimodal frontend, 4L Prelude, controllers, and generation utils."""

    _is_loop_omni_v5: bool = True
    model_spec = V5_MODEL_SPEC

    def __init__(self, cfg: LoopOmniV5Config, compute_dtype: torch.dtype | None = None) -> None:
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

        # 1. Shared vocabulary + multimodal stems + modality AnchorRMSNorms
        self.wte = nn.Embedding(cfg.vocab_size, d)
        self.vision_stem = VisionFrontendV4(
            d, H, dh, rope_base=cfg.vision_rope_base, init_scale=beta_dl
        )
        self.audio_stem = AudioConvStem(d)
        self.text_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.vis_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.aud_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 2. 4L Prelude (KDA+ + PC MoE, DynPKM #1 @ pkm_pre_idx = len(prelude) - 2)
        self.prelude = nn.ModuleList([_KdaMoEBlock(cfg) for _ in range(cfg.prelude_layers)])
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 3. Shared global L0 raw MQA projection
        self.w_raw_mqa = BF16Linear(d, d_raw, bias=False)
        self.k_raw_norm = AnchorRMSNorm(d_raw // 2, init_scale=1.0)

        # 4. Shared SplitLoopGate + 3-axis geometric memory thresholds
        self.loop_gate = SplitLoopGate(
            d,
            explore_prob=cfg.loop_explore_prob,
            n_modalities=3,
            init_alpha=0.35,
            init_b_ctrl=1.6,
            init_lambda=0.002,
        )
        self.register_buffer("tau_cold", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_hot", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_bw", torch.full((), -1.5, dtype=torch.float32))

        # Shared non-persistent per-forward telemetry buffers (read by extract_probes_ddp & evaluate_mm_r0_probe)
        self.register_buffer("_last_loop_depth_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_va_to_text_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_va_to_text_den", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)

        # 5. Global shared V3DynPKM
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

        # 6. Output norm & tied lm_head
        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        self.register_buffer("_opt_step", torch.zeros((), dtype=torch.long))
        self.last_probes: dict[str, torch.Tensor] = {}
        self.last_kda_carry: dict[str, Any] | None = None

        # Subclasses populate self.core / self.coda / packer / micro_coda / scanner / width_gate, then call _finalize_v5_init()
        self._kda_modules: tuple[KDAPlusAttentionV4, ...] = ()
        self._slot_modules: tuple[SlotPyramidAttentionV4, ...] = ()
        self._moe_modules: tuple[V3IsoExpMoE, ...] = ()
        self._pkm_modules: tuple[DynPKM, ...] = ()

    def _finalize_v5_init(self) -> None:
        self._kda_modules = tuple(m for m in self.modules() if isinstance(m, KDAPlusAttentionV4))
        self._slot_modules = tuple(m for m in self.modules() if isinstance(m, SlotPyramidAttentionV4))
        self._moe_modules = tuple(m for m in self.modules() if isinstance(m, V3IsoExpMoE))
        self._pkm_modules = tuple(m for m in self.modules() if isinstance(m, DynPKM))
        self.sync_stage_trainable_flags()
        if self.cfg.fp8_core_moe_and_head:
            self.enable_fp8()

    # ----- Shared helpers & stage flags -----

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
        for blk in self.core:  # type: ignore[attr-defined]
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

    def _init_common_weights(self) -> None:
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

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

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

    def _run_kda(
        self,
        blk: _KdaMoEBlock,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_phys: torch.Tensor | None = None,
        q_zero_mask: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        dwconv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        return_final_conv_state: bool = False,
        allow_ckpt: bool = True,
        record_stats: bool = True,
    ):
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        if mode in ("all", "kda", "kda+deep3"):
            first_call = [True]
            captured: list[torch.Tensor | None] = [None, None]
            want_st = bool(return_final_state or record_stats)
            want_cst = bool(return_final_conv_state)

            def _kda_fn(x_in: torch.Tensor, init_s_arg: torch.Tensor | None, init_dw_arg: torch.Tensor | None):
                is_first = first_call[0]
                rec = is_first and record_stats
                first_call[0] = False
                res_k = blk.attn(
                    x_in,
                    reset_mask=reset_mask,
                    dt_phys=dt_phys,
                    q_zero_mask=q_zero_mask,
                    initial_state=init_s_arg,
                    dwconv_state=init_dw_arg,
                    return_final_state=want_st,
                    return_final_conv_state=want_cst,
                    detach_final_state=True,
                    record_stats=rec,
                )
                if want_cst:
                    o_t, eta_t, st_t, cst_t = res_k
                else:
                    o_t, eta_t, st_t = res_k
                    cst_t = None
                if is_first:
                    captured[0] = None if st_t is None else st_t.detach()
                    captured[1] = None if cst_t is None else cst_t.detach()
                return o_t, eta_t

            o_out, eta_out = grad_ckpt(_kda_fn, x, initial_state, dwconv_state, use_reentrant=False)
            if return_final_conv_state:
                return o_out, eta_out, captured[0], captured[1]
            if return_final_state:
                return o_out, eta_out, captured[0]
            return o_out, eta_out

        res = blk.attn(
            x,
            reset_mask=reset_mask,
            dt_phys=dt_phys,
            q_zero_mask=q_zero_mask,
            initial_state=initial_state,
            dwconv_state=dwconv_state,
            return_final_state=(return_final_state or record_stats),
            return_final_conv_state=return_final_conv_state,
            detach_final_state=True,
            record_stats=record_stats,
        )
        if return_final_conv_state or return_final_state:
            return res
        return res[0], res[1]

    def _run_moe_std(
        self,
        blk: nn.Module,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        record_stats: bool = True,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mn = blk.pre_mlp_norm(x)  # type: ignore[operator]
        out = blk.moe(mn, delta_h_feat=delta_h_feat, record_stats=record_stats, valid_mask=valid_mask)  # type: ignore[operator]
        pm = blk.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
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

        return x, ddp_zero, vis_rms, aud_rms, (has_vis_data or has_aud_data)

    def _run_prelude_on_embeddings(
        self,
        x_embed: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_full: torch.Tensor,
        record_stats: bool = True,
        capture_kda_states: bool = False,
        kda_carry_state: dict[str, Any] | None = None,
        carry_bool: torch.Tensor | None = None,
        collect_kda_carry: bool = False,
        init_kda_states: list[torch.Tensor] | None = None,
        init_dwconv_buf: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor | None, torch.Tensor | None]], dict[str, dict[str, torch.Tensor]]]:
        B, T, _ = x_embed.shape
        dev = x_embed.device
        x = x_embed
        kda_pre_states: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        kda_pre_carry: dict[str, dict[str, torch.Tensor]] = {}
        eta_l1 = torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
        want_carry = bool(capture_kda_states or collect_kda_carry)
        pkm_pre_idx = max(0, len(self.prelude) - 2)

        for pi, blk in enumerate(self.prelude):
            xn = blk.pre_attn_norm(x)
            if init_kda_states is not None and init_dwconv_buf is not None:
                init_s_p = init_kda_states[pi]
                init_dw_p = init_dwconv_buf[pi]
            else:
                init_s_raw, init_dw_raw = _extract_kda_carry_entry(kda_carry_state, f"prelude.{pi}", pi, loop_r=0)
                init_s_p, init_dw_p = _mask_kda_carry_pair(
                    init_s_raw, init_dw_raw, carry_bool, B=B, device=dev, conv_dtype=xn.dtype
                )
            if want_carry:
                a_out, eta_p, st_p, cst_p = self._run_kda(
                    blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_p, dwconv_state=init_dw_p,
                    return_final_state=True, return_final_conv_state=True,
                    allow_ckpt=(not capture_kda_states), record_stats=record_stats,
                )
                if capture_kda_states:
                    kda_pre_states.append((st_p, cst_p))
                if collect_kda_carry and st_p is not None and cst_p is not None:
                    kda_pre_carry[f"prelude.{pi}"] = {"S": st_p.detach(), "dwconv": cst_p.detach()}
            else:
                a_out, eta_p = self._run_kda(
                    blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_p, dwconv_state=init_dw_p,
                    record_stats=record_stats,
                )
            pa = blk.post_attn_norm
            x = fused_residual_anchor_rmsnorm(x, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            x = self._run_moe_std(blk, x, delta_h_feat=None, record_stats=record_stats)
            if pi == pkm_pre_idx and self.dyn_pkm is not None:
                x = self.dyn_pkm(x, delta_h_feat=None, stage="prelude", record_stats=record_stats)
            if pi == len(self.prelude) - 1:
                eta_l1 = eta_p

        return self.prelude_norm(x), eta_l1, kda_pre_states, kda_pre_carry

    def forward_waking_prelude(
        self,
        idx: torch.Tensor,
        *,
        modality_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        enable_multimodal: bool | None = None,
        record_stats: bool = True,
        capture_kda_states: bool = False,
        kda_carry_state: dict[str, Any] | None = None,
        carry_bool: torch.Tensor | None = None,
        collect_kda_carry: bool = False,
    ) -> dict[str, Any]:
        B, T = idx.shape
        dev = idx.device
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)
        has_carry = bool(kda_carry_state)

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
            if T == 0:
                reset_mask = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            else:
                r0 = (
                    ((~carry_bool).unsqueeze(1) if carry_bool is not None else torch.zeros((B, 1), dtype=torch.bool, device=dev))
                    if has_carry
                    else torch.ones((B, 1), dtype=torch.bool, device=dev)
                )
                reset_mask = torch.cat([r0, doc_id[:, 1:] != doc_id[:, :-1]], dim=1)
        elif has_carry and carry_bool is not None and T > 0:
            r0 = reset_mask[:, 0].to(torch.bool) | (~carry_bool)
            reset_mask = torch.cat([r0.unsqueeze(1), reset_mask[:, 1:].to(torch.bool)], dim=1)
        if t_phys is None:
            t_phys = torch.zeros((B, T), dtype=torch.float32, device=dev)

        x_embed, ddp_zero, vis_rms, aud_rms, has_mm_data = self._embed_multimodal(
            idx,
            modality_id=modality_id,
            frame_id=frame_id,
            h_pos=h_pos,
            w_pos=w_pos,
            vision_patches=vision_patches,
            vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels,
            audio_seg_id=audio_seg_id,
            use_mm=use_mm,
        )

        same_doc_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=dev), doc_id[:, 1:] == doc_id[:, :-1]], dim=1
        )
        dt_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.float32, device=dev), (t_phys[:, 1:] - t_phys[:, :-1]).clamp_min(0.0)],
            dim=1,
        )
        dt_full = torch.where(same_doc_full, dt_full, torch.zeros_like(dt_full))

        e_anchor, eta_l1, kda_pre_states, kda_pre_carry = self._run_prelude_on_embeddings(
            x_embed,
            reset_mask=reset_mask,
            dt_full=dt_full,
            record_stats=record_stats,
            capture_kda_states=capture_kda_states,
            kda_carry_state=kda_carry_state,
            carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        return {
            "x_embed": x_embed,
            "e_anchor": e_anchor,
            "eta_l1": eta_l1,
            "doc_id": doc_id,
            "reset_mask": reset_mask,
            "modality_id": modality_id,
            "t_phys": t_phys,
            "dt_full": dt_full,
            "ddp_zero": ddp_zero,
            "vis_rms": vis_rms,
            "aud_rms": aud_rms,
            "has_mm_data": has_mm_data,
            "kda_pre_states": kda_pre_states,
            "kda_pre_carry": kda_pre_carry,
        }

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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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
        wte_bf16 = None
        if can_fp8_ce:
            ce_loss = _ChunkedFP8CrossEntropy.apply(
                out_h.reshape(-1, d), lm_weight, targets.reshape(-1), int(self.ce_chunk_size), grad_scale,
            )
        else:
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
            ce_loss = fused_cross_entropy_linear(
                out_h.reshape(-1, d),
                lm_weight,
                targets.reshape(-1),
                chunk_size=self.ce_chunk_size,
                ignore_index=-100,
                grad_scale=grad_scale,
                weight_bf16=wte_bf16,
            )
        return ce_loss, wte_bf16

    @torch.no_grad()
    def _compute_detached_token_nll(
        self,
        out_h: torch.Tensor,
        targets: torch.Tensor,
        wte_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Chunked detached per-token NLL `[B, T]` fp32 for decoupled `BoundaryScanner` MSE `L_ent`."""
        B, T, d = out_h.shape
        N = B * T
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight
        w_use = wte_bf16 if (wte_bf16 is not None and wte_bf16.dtype == out_h.dtype) else lm_weight.detach().to(dtype=out_h.dtype)
        h_flat = out_h.detach().reshape(N, d)
        t_flat = targets.reshape(N)
        nll = torch.zeros((N,), dtype=torch.float32, device=out_h.device)
        cs = max(64, int(self.ce_chunk_size))
        for start in range(0, N, cs):
            end = min(N, start + cs)
            logits_c = F.linear(h_flat[start:end], w_use).float()
            nll[start:end] = F.cross_entropy(logits_c, t_flat[start:end], reduction="none", ignore_index=-100)
        return nll.view(B, T)

    def _base_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        items: list[tuple[torch.Tensor, bool]] = list(self.loop_gate.step_reduction_items())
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

    def _extra_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        return []

    def _update_extra_controllers(self) -> None:
        pass

    @torch.no_grad()
    def post_step(
        self,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        _ = lr_mult
        self._opt_step.add_(1)
        if reduce_fn is not None:
            fused_reduce_tensors(self._base_reduction_items() + self._extra_reduction_items(), reduce_fn)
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
        self._update_extra_controllers()
        for m in self._moe_modules:
            m.update_bias(reduce_fn=None)
        for pkm in self._pkm_modules:
            pkm.update_bias()
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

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
                logits_pre, state = self.prefill(idx[:, -self.cfg.sequence_len:], loop_steps=loop_steps, **budget_kw)  # type: ignore[attr-defined]
                logits_last = logits_pre[:, -1, :]
                for step_i in range(max_new_tokens):
                    if step_i > 0:
                        logits_step, state = self.step_decode(next_id, state, loop_steps=loop_steps, **budget_kw)  # type: ignore[attr-defined]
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
                    pos = cur_lens[i]
                    buf[i, pos] = nid
                    doc_buf[i, pos] = 0
                    cur_lens[i] = pos + 1
                    seqs[i].append(int(nid))
        return seqs


# ---------------------------------------------------------------------------
# 4. Arm 1: StatelessCoreV5Model (4L Prelude + Stateless Core 4L + 1L Coda)
# ---------------------------------------------------------------------------

@dataclass
class StatelessCoreV5State:
    """Streaming state for `StatelessCoreV5Model` (zero Core KDA states!)."""

    batch_size: int
    kda_states: list[torch.Tensor]      # len = n_prelude + n_coda, [B, H, dh, dh] fp32
    dwconv_buf: list[torch.Tensor]      # len = n_prelude + n_coda, [B, 3*d, 3]
    pyramid: list[SlotPyramidState]     # len = 1
    k_raw_pool: torch.Tensor | None
    v_raw_pool: torch.Tensor | None
    doc_id_pool: torch.Tensor | None
    pos: torch.Tensor                   # [B] int64
    last_doc_id: torch.Tensor           # [B] int32
    last_t_phys: torch.Tensor           # [B] fp32
    doc_start_pos: torch.Tensor         # [B] int64

    @classmethod
    def empty(
        cls,
        cfg: LoopOmniV5Config,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "StatelessCoreV5State":
        B = int(batch_size)
        H, dh, d = cfg.n_head, cfg.head_dim, cfg.n_embd
        n_kda = int(cfg.prelude_layers) + int(cfg.coda_layers)
        return cls(
            batch_size=B,
            kda_states=[torch.zeros((B, H, dh, dh), dtype=torch.float32, device=device) for _ in range(n_kda)],
            dwconv_buf=[torch.zeros((B, 3 * d, 3), dtype=dtype, device=device) for _ in range(n_kda)],
            pyramid=[
                SlotPyramidState.empty(
                    B, H, dh, cfg.l2_page_size, device,
                    adaptive_pages=cfg.enable_adaptive_l2_pages,
                    page_min_slots=cfg.l2_page_min_slots,
                    page_max_slots=cfg.l2_page_max_slots,
                )
            ],
            k_raw_pool=None,
            v_raw_pool=None,
            doc_id_pool=None,
            pos=torch.zeros((B,), dtype=torch.int64, device=device),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_t_phys=torch.zeros((B,), dtype=torch.float32, device=device),
            doc_start_pos=torch.zeros((B,), dtype=torch.int64, device=device),
        )


class StatelessCoreV5Model(_LoopOmniV5Base):
    """Arm 1 (`StatelessCore-4P`): 4L Prelude + 4L Stateless Core + 1L Coda (~46.75M waking params)."""

    def __init__(self, cfg: LoopOmniV5Config, compute_dtype: torch.dtype | None = None) -> None:
        super().__init__(cfg, compute_dtype=compute_dtype)
        self.core = nn.ModuleList([
            StatelessCoreBlock(cfg, is_slot_layer=(i == 0))
            for i in range(cfg.core_layers)
        ])
        self.coda = nn.ModuleList([_KdaMoEBlock(cfg) for _ in range(cfg.coda_layers)])
        self._finalize_v5_init()

    def init_weights(self) -> None:
        self._init_common_weights()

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
        coda = _cnt(self.coda)
        core_slot = _cnt(self.core[0], self.w_raw_mqa, self.k_raw_norm)
        core_rest = _cnt(*self.core[1:])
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
            "core_slot_and_raw": core_slot,
            "core_stateless_3l": core_rest,
            "coda": coda,
            "dyn_pkm": pkm,
            "norms_and_loop": norms_and_loop,
        }

    def estimate_active_weight_bytes_per_tok(self) -> dict[str, Any]:
        total = self.num_params()
        depth_t = self.last_probes.get("depth_mean")
        eff_depth = (
            float(depth_t.detach().float().item())
            if (torch.is_tensor(depth_t) and depth_t.numel() == 1 and math.isfinite(float(depth_t.item())))
            else float(self.cfg.loop_target_depth)
        )
        pc_frac = float(self.cfg.moe_pc_topk) / float(max(1, self.cfg.moe_routed_pc))
        core_frac = float(self.cfg.moe_core_topk) / float(max(1, self.cfg.moe_routed_core))
        seen: set[int] = set()
        act_base = 0.0
        act_core_1r = 0.0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = float(p.numel())
            if name.startswith("core."):
                frac = core_frac if p.ndim == 3 else 1.0
                act_core_1r += n * frac
            else:
                frac = pc_frac if p.ndim == 3 else 1.0
                act_base += n * frac
        active_total = act_base + eff_depth * act_core_1r
        bpp = 2.0 if self.compute_dtype in (torch.bfloat16, torch.float16) else 4.0
        return {
            "total_params": int(total),
            "waking_params": int(total),
            "active_params_per_tok": round(active_total, 2),
            "core_active_params_per_tok": round(eff_depth * act_core_1r, 2),
            "bytes_per_param": bpp,
            "depth_mean": round(eff_depth, 4),
            "mean_k": 1.0,
            "est_active_weight_mb_per_tok": round(active_total * bpp / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_bf16": round(active_total * 2.0 / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_w4": round(active_total * 0.5 / float(1024 ** 2), 4),
        }

    def _run_stateless_core_layers_1d(
        self,
        h_flat: torch.Tensor,          # [N_run, d]
        dh_flat: torch.Tensor,         # [N_run, d]
        run_b: torch.Tensor,           # [N_run] int64
        run_t: torch.Tensor,           # [N_run] int64
        *,
        B: int,
        core_slot_cache: dict[str, Any],
        doc_id: torch.Tensor,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        use_slot_comp: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        tau_bw_t: torch.Tensor,
        raw_group_size: int | None,
        r: int,
        ht_w: float,
        record_stats: bool,
        l2_bw_real_sum: torch.Tensor,
    ) -> torch.Tensor:
        N_run, d = h_flat.shape
        dev = h_flat.device
        l0_blk = self.core[0]
        assert isinstance(l0_blk.attn, SlotPyramidAttentionV4)

        # Pack [N_run, d] -> [B, Q_max, d] ONLY for SlotMHA read port
        row_counts = torch.bincount(run_b, minlength=B)
        Q_max = int(row_counts.max().item())
        row_offsets = torch.cumsum(row_counts, dim=0) - row_counts
        pos_in_row = torch.arange(N_run, device=dev, dtype=torch.int64) - row_offsets[run_b]
        q_pack = h_flat.new_zeros((B, Q_max, d))
        q_pack[run_b, pos_in_row] = h_flat
        q_idx_pack = torch.full((B, Q_max), -1, dtype=torch.int32, device=dev)
        q_idx_pack[run_b, pos_in_row] = run_t.to(dtype=torch.int32)

        need_l2_bw = bool(use_l2_fetch and record_stats)
        bw_out: dict[str, torch.Tensor] | None = {} if need_l2_bw else None
        a0_pack, _, vf_r = l0_blk.attn(
            l0_blk.pre_attn_norm(q_pack),
            kv_cache=core_slot_cache,
            doc_id=doc_id,
            k_raw=k_raw,
            v_raw=v_raw,
            query_indices=q_idx_pack,
            enable_slot_compression=use_slot_comp,
            enable_raw_expand=use_raw_exp,
            enable_l2_fetch_gate=use_l2_fetch,
            tau_bw=tau_bw_t,
            raw_group_size=raw_group_size,
            record_stats=record_stats,
            record_slot_stats=(record_stats and r == 0),
            record_fetch_stats=record_stats,
            bw_out=bw_out,
        )
        if record_stats and bw_out is not None and vf_r is not None and "bw_slots_q" in bw_out and "want_fetch" in bw_out:
            with torch.no_grad():
                l2_bw_real_sum.add_((bw_out["want_fetch"].float() * vf_r.float() * ht_w * bw_out["bw_slots_q"]).sum())

        a0_flat = a0_pack[run_b, pos_in_row]  # [N_run, d]
        pa0 = l0_blk.post_attn_norm
        z = fused_residual_anchor_rmsnorm(h_flat, a0_flat, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)

        dh_feat = fused_soft_floor_norm_nvrtc(dh_flat, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_flat.dtype)
        z_3d = z.unsqueeze(0)
        dh_3d = dh_feat.unsqueeze(0)
        z_3d = self._run_moe_std(l0_blk, z_3d, delta_h_feat=dh_3d, record_stats=record_stats, valid_mask=None)
        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z_3d, h_flat.unsqueeze(0), floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z_3d.dtype)
            z_3d = self.dyn_pkm(z_3d, delta_h_feat=dz_pkm, stage="core", record_stats=record_stats)

        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk.attn, StatelessSwiGLUMixer)
            a_m = blk.attn(blk.pre_attn_norm(z_3d))
            pa = blk.post_attn_norm
            z_3d = fused_residual_anchor_rmsnorm(z_3d, a_m, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            z_3d = self._run_moe_std(blk, z_3d, delta_h_feat=dh_3d, record_stats=record_stats, valid_mask=None)
        return z_3d.squeeze(0)

    def _run_stateless_core_layers_dense(
        self,
        h_in: torch.Tensor,            # [B, T, d]
        dh_in: torch.Tensor,           # [B, T, d]
        run_mask: torch.Tensor,        # [B, T] bool
        *,
        core_slot_cache: dict[str, Any],
        doc_id: torch.Tensor,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        use_slot_comp: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        tau_bw_t: torch.Tensor,
        raw_group_size: int | None,
        r: int,
        ht_w: float,
        record_stats: bool,
        l2_bw_real_sum: torch.Tensor,
    ) -> torch.Tensor:
        l0_blk = self.core[0]
        assert isinstance(l0_blk.attn, SlotPyramidAttentionV4)
        need_l2_bw = bool(use_l2_fetch and record_stats)
        bw_out: dict[str, torch.Tensor] | None = {} if need_l2_bw else None
        a0, _, vf_r = l0_blk.attn(
            l0_blk.pre_attn_norm(h_in),
            kv_cache=core_slot_cache,
            doc_id=doc_id,
            k_raw=k_raw,
            v_raw=v_raw,
            query_indices=None,
            enable_slot_compression=use_slot_comp,
            enable_raw_expand=use_raw_exp,
            enable_l2_fetch_gate=use_l2_fetch,
            tau_bw=tau_bw_t,
            raw_group_size=raw_group_size,
            record_stats=record_stats,
            record_slot_stats=(record_stats and r == 0),
            record_fetch_stats=record_stats,
            bw_out=bw_out,
        )
        if record_stats and bw_out is not None and vf_r is not None and "bw_slots_q" in bw_out and "want_fetch" in bw_out:
            with torch.no_grad():
                l2_bw_real_sum.add_(
                    (bw_out["want_fetch"].float() * vf_r.float() * run_mask.float().unsqueeze(-1) * ht_w * bw_out["bw_slots_q"]).sum()
                )
        pa0 = l0_blk.post_attn_norm
        z = fused_residual_anchor_rmsnorm(h_in, a0, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)
        dh_feat = fused_soft_floor_norm_nvrtc(dh_in, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_in.dtype)
        z = self._run_moe_std(l0_blk, z, delta_h_feat=dh_feat, record_stats=record_stats, valid_mask=run_mask)
        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
            z = self.dyn_pkm(z, delta_h_feat=dz_pkm, stage="core", record_stats=record_stats, valid_mask=run_mask)
        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk.attn, StatelessSwiGLUMixer)
            a_m = blk.attn(blk.pre_attn_norm(z))
            pa = blk.post_attn_norm
            z = fused_residual_anchor_rmsnorm(z, a_m, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            z = self._run_moe_std(blk, z, delta_h_feat=dh_feat, record_stats=record_stats, valid_mask=run_mask)
        return z

    def _run_stateless_core(
        self,
        e_anchor: torch.Tensor,
        eta_l1: torch.Tensor,
        *,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        use_slot_comp: bool,
        use_core_skip: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        use_adaptive_l2: bool,
        raw_group_size: int | None,
        R_max: int,
        beta_compute: float,
        lb_tensor: torch.Tensor,
        tau_cold_tensor: torch.Tensor,
        tau_hot_tensor: torch.Tensor,
        tau_bw_tensor: torch.Tensor,
        b_scale: float,
        record_stats: bool,
        use_1d_compaction: bool,
    ) -> dict[str, Any]:
        B, T, d = e_anchor.shape
        dev = e_anchor.device
        H = self.cfg.n_head
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        l0_blk = self.core[0]
        assert isinstance(l0_blk.attn, SlotPyramidAttentionV4)

        core_slot_cache = l0_blk.attn.prepare_kv_cache(
            l0_blk.pre_attn_norm(e_anchor),
            eta_tilde=eta_l1,
            doc_id=doc_id,
            modality_id=modality_id,
            enable_slot_compression=use_slot_comp,
            enable_l2_pages=use_l2_fetch,
            enable_adaptive_l2=use_adaptive_l2,
            record_stats=record_stats,
            tau_cold=tau_cold_tensor,
            tau_hot=tau_hot_tensor,
            precompress=True,
        )

        T_comp, _, _, _ = self._budget_targets()
        step_cache = self.loop_gate.prepare_step_cache()
        loop_budget_acc = e_anchor.new_zeros((), dtype=torch.float32)
        l2_bw_real_sum = e_anchor.new_zeros((), dtype=torch.float32)
        ddp_zero = e_anchor.new_zeros(())

        h_cur = e_anchor
        dh_cur = torch.zeros_like(e_anchor)
        alive = torch.ones((B, T), dtype=torch.bool, device=dev)
        token_depth_policy = torch.zeros((B, T), dtype=torch.float32, device=dev)
        token_depth_raw = torch.zeros((B, T), dtype=torch.float32, device=dev)
        entered_real_0 = torch.zeros((B, T), dtype=torch.bool, device=dev)

        sat_num = e_anchor.new_zeros((), dtype=torch.float32)
        ambig_num = e_anchor.new_zeros((), dtype=torch.float32)
        gate_den = e_anchor.new_zeros((), dtype=torch.float32)
        steps_run = 0
        h_loop1: torch.Tensor | None = None
        used_loop_meta = False

        ckpt_mode_cur = self.ckpt_mode if in_train_grad else "none"

        for r in range(R_max):
            if not bool(alive.any().item()):
                break
            if use_core_skip:
                if r > 0:
                    used_loop_meta = True
                gr = self.loop_gate.forward_round(
                    h_cur,
                    dh_cur,
                    alive,
                    r=r,
                    lb_term=lb_tensor,
                    t_comp=T_comp,
                    beta_compute=beta_compute,
                    b_scale=b_scale,
                    total_tokens=B * T,
                    record_stats=record_stats,
                    step_cache=step_cache,
                )
                want = gr["want"]
                run_mask = gr["run_mask"]
                m_r = gr["m_r"]
                next_keep = gr["next_keep"]
                ht_w = float(gr["ht_w"])
                loop_budget_acc = loop_budget_acc + gr["budget_term"]
                ddp_zero = ddp_zero + (m_r.sum() * 0.0).to(dtype=e_anchor.dtype)
                with torch.no_grad():
                    s_raw = gr["s_raw"]
                    p_r_bud = gr["p_r_bud"]
                    sat_num.add_((((s_raw.detach().abs() / 4.0) > 2.0) & alive).float().sum())
                    ambig_num.add_((((p_r_bud.detach() >= 0.4) & (p_r_bud.detach() <= 0.6)) & alive).float().sum())
                    gate_den.add_(alive.float().sum())
                    token_depth_policy.add_(want.float() * ht_w)
                    token_depth_raw.add_(want.float())
                    if r == 0:
                        entered_real_0 = want.clone()
            else:
                ht_w = 1.0
                want = alive
                run_mask = alive
                m_r = alive.float()
                next_keep = alive
                with torch.no_grad():
                    token_depth_policy.add_(alive.float())
                    token_depth_raw.add_(alive.float())
                    if r == 0:
                        entered_real_0 = alive.clone()

            if not bool(run_mask.any().item()):
                break

            do_ckpt = (ckpt_mode_cur == "all" and r >= 1) or (ckpt_mode_cur in ("deep3", "kda+deep3") and r >= 2)
            if use_1d_compaction:
                nz = run_mask.nonzero(as_tuple=False)  # [N_run, 2]
                run_b = nz[:, 0]
                run_t = nz[:, 1]
                flat_idx = run_b * T + run_t
                h_flat = h_cur.reshape(B * T, d)[flat_idx]
                dh_flat = dh_cur.reshape(B * T, d)[flat_idx]
                m_flat = m_r.reshape(B * T)[flat_idx]

                if do_ckpt:
                    first_c = [True]

                    def _fn_1d(
                        hf: torch.Tensor,
                        dhf: torch.Tensor,
                        _rb: torch.Tensor = run_b,
                        _rt: torch.Tensor = run_t,
                        _r: int = r,
                        _ht: float = ht_w,
                        _fc: list[bool] = first_c,
                    ) -> torch.Tensor:
                        rec = _fc[0] and record_stats
                        _fc[0] = False
                        return self._run_stateless_core_layers_1d(
                            hf, dhf, _rb, _rt,
                            B=B, core_slot_cache=core_slot_cache, doc_id=doc_id,
                            k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                            tau_bw_t=tau_bw_tensor, raw_group_size=raw_group_size,
                            r=_r, ht_w=_ht, record_stats=rec, l2_bw_real_sum=l2_bw_real_sum,
                        )

                    z_flat = grad_ckpt(_fn_1d, h_flat, dh_flat, use_reentrant=False)
                else:
                    z_flat = self._run_stateless_core_layers_1d(
                        h_flat, dh_flat, run_b, run_t,
                        B=B, core_slot_cache=core_slot_cache, doc_id=doc_id,
                        k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                        use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                        tau_bw_t=tau_bw_tensor, raw_group_size=raw_group_size,
                        r=r, ht_w=ht_w, record_stats=record_stats, l2_bw_real_sum=l2_bw_real_sum,
                    )

                step_delta_flat = m_flat.unsqueeze(-1).to(dtype=h_flat.dtype) * (z_flat - h_flat)
                h_next_flat = h_cur.reshape(B * T, d).index_add(0, flat_idx, step_delta_flat)
                dh_next_flat = h_cur.new_zeros((B * T, d)).index_add(0, flat_idx, step_delta_flat)
                h_cur = h_next_flat.view(B, T, d)
                dh_cur = dh_next_flat.view(B, T, d)
            else:
                if do_ckpt:
                    first_c = [True]

                    def _fn_d(
                        hi: torch.Tensor,
                        dhi: torch.Tensor,
                        _rm: torch.Tensor = run_mask,
                        _r: int = r,
                        _ht: float = ht_w,
                        _fc: list[bool] = first_c,
                    ) -> torch.Tensor:
                        rec = _fc[0] and record_stats
                        _fc[0] = False
                        return self._run_stateless_core_layers_dense(
                            hi, dhi, _rm,
                            core_slot_cache=core_slot_cache, doc_id=doc_id,
                            k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                            tau_bw_t=tau_bw_tensor, raw_group_size=raw_group_size,
                            r=_r, ht_w=_ht, record_stats=rec, l2_bw_real_sum=l2_bw_real_sum,
                        )

                    z = grad_ckpt(_fn_d, h_cur, dh_cur, use_reentrant=False)
                else:
                    z = self._run_stateless_core_layers_dense(
                        h_cur, dh_cur, run_mask,
                        core_slot_cache=core_slot_cache, doc_id=doc_id,
                        k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                        use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                        tau_bw_t=tau_bw_tensor, raw_group_size=raw_group_size,
                        r=r, ht_w=ht_w, record_stats=record_stats, l2_bw_real_sum=l2_bw_real_sum,
                    )
                step_delta = m_r.unsqueeze(-1).to(dtype=h_cur.dtype) * (z - h_cur)
                h_cur = h_cur + step_delta
                dh_cur = step_delta

            steps_run += 1
            if r == 0:
                h_loop1 = h_cur.detach()
            alive = next_keep

        if in_train_grad and record_stats and use_core_skip:
            self.loop_gate.finalize_forward_stats(token_depth_policy, modality_id=modality_id, record_stats=True)

        if record_stats and use_l2_fetch:
            with torch.no_grad():
                bth_f = float(max(1, B * T * H))
                l0_blk.attn._last_bw_slots_per_tok.copy_(l2_bw_real_sum / bth_f)
                if in_train_grad:
                    l0_blk.attn._step_bw_slots_sum.add_(l2_bw_real_sum)
                    l0_blk.attn._step_bw_tok_cnt.add_(bth_f)

        if in_train_grad and use_core_skip and (not used_loop_meta):
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, self.loop_gate.w_loop_meta, self.loop_gate.w_loop)
        if steps_run == 0:
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, *self.core, self.w_raw_mqa, self.k_raw_norm, self.dyn_pkm)

        return {
            "h_post_core": h_cur + ddp_zero,
            "core_slot_cache": core_slot_cache,
            "token_depth_policy": token_depth_policy,
            "token_depth_raw": token_depth_raw,
            "entered_real_0": entered_real_0,
            "loop_budget_acc": loop_budget_acc,
            "steps_run": steps_run,
            "h_loop1": h_loop1,
            "sat_num": sat_num,
            "ambig_num": ambig_num,
            "gate_den": gate_den,
        }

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
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        use_1d_compaction: bool | None = None,
        record_stats: bool = True,
        mm_batch: dict[str, Any] | None = None,
        kda_carry_state: dict[str, Any] | None = None,
        kda_carry_mask: torch.Tensor | None = None,
        return_kda_carry: bool = False,
    ):
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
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

        B, T = idx.shape
        dev = idx.device
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)
        eff_1d = self.cfg.use_1d_compaction if use_1d_compaction is None else bool(use_1d_compaction)

        wb_l = self.w_beta_loop()
        if loop_bias_offset is None:
            lb_tensor = -wb_l * math.log(max(beta_compute, 1e-6))
        else:
            lb_tensor = wb_l.new_tensor(float(loop_bias_offset)) + (0.0 * wb_l if in_train_grad else 0.0)
        tau_cold_eff, tau_hot_eff, tau_bw_eff = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        b_scale = 1.0 if grad_scale is None else float(grad_scale)

        carry_bool: torch.Tensor | None = None
        if kda_carry_mask is not None:
            cm = kda_carry_mask.reshape(B).to(device=dev)
            carry_bool = (cm > 0.5) if cm.is_floating_point() else cm.to(torch.bool)
        collect_kda_carry = bool(return_kda_carry or (kda_carry_state is not None) or (kda_carry_mask is not None))

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        # 1. 4L Prelude
        pre = self.forward_waking_prelude(
            idx, modality_id=modality_id, doc_id=doc_id, reset_mask=reset_mask,
            frame_id=frame_id, t_phys=t_phys, h_pos=h_pos, w_pos=w_pos,
            vision_patches=vision_patches, vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels, audio_seg_id=audio_seg_id,
            enable_multimodal=use_mm, record_stats=record_stats,
            kda_carry_state=kda_carry_state, carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        e_anchor = pre["e_anchor"]
        eta_l1 = pre["eta_l1"]
        doc_id = pre["doc_id"]
        reset_mask = pre["reset_mask"]
        modality_id = pre["modality_id"]
        dt_full = pre["dt_full"]

        # 2. Global L0 raw MQA projection
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
        else:
            k_raw, v_raw = None, None

        # 3. 4L Stateless Core
        core_out = self._run_stateless_core(
            e_anchor, eta_l1,
            k_raw=k_raw, v_raw=v_raw, doc_id=doc_id, modality_id=modality_id,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch, use_adaptive_l2=use_adaptive_l2,
            raw_group_size=raw_group_size, R_max=R_max, beta_compute=beta_compute,
            lb_tensor=lb_tensor, tau_cold_tensor=tau_cold_eff, tau_hot_tensor=tau_hot_eff,
            tau_bw_tensor=tau_bw_eff, b_scale=b_scale, record_stats=record_stats,
            use_1d_compaction=eff_1d,
        )
        h_post_core = core_out["h_post_core"] + pre["ddp_zero"]
        token_depth = core_out["token_depth_policy"]
        token_depth_raw = core_out["token_depth_raw"]
        entered_real_0 = core_out["entered_real_0"]

        # 4. 1L Coda (KDA+ + PC MoE)
        h_coda = h_post_core
        coda_kda_carry: dict[str, dict[str, torch.Tensor]] = {}
        coda_base_idx = len(self.prelude)
        for ci, c_blk in enumerate(self.coda):
            xn_c = c_blk.pre_attn_norm(h_coda)
            c_key = f"coda.{ci}"
            init_s_c_raw, init_dw_c_raw = _extract_kda_carry_entry(kda_carry_state, c_key, coda_base_idx + ci, loop_r=0)
            init_s_c, init_dw_c = _mask_kda_carry_pair(
                init_s_c_raw, init_dw_c_raw, carry_bool, B=B, device=dev, conv_dtype=xn_c.dtype
            )
            if collect_kda_carry:
                a_c, _, st_c, cst_c = self._run_kda(
                    c_blk, xn_c, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_c, dwconv_state=init_dw_c,
                    return_final_state=True, return_final_conv_state=True,
                    record_stats=record_stats,
                )
                if st_c is not None and cst_c is not None:
                    coda_kda_carry[c_key] = {"S": st_c.detach(), "dwconv": cst_c.detach()}
            else:
                a_c, _ = self._run_kda(
                    c_blk, xn_c, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_c, dwconv_state=init_dw_c,
                    record_stats=record_stats,
                )
            pa_c = c_blk.post_attn_norm
            h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
            h_coda = self._run_moe_std(c_blk, h_coda, delta_h_feat=None, record_stats=record_stats)

        if collect_kda_carry:
            carry_out: dict[str, Any] = {}
            carry_out.update(pre["kda_pre_carry"])
            carry_out.update(coda_kda_carry)
            self.last_kda_carry = carry_out
        else:
            self.last_kda_carry = None

        out_h = self.norm_f(h_coda)

        if record_stats or (not self.last_probes):
            self._record_stateless_probes(
                out_h=out_h,
                h_post_core=h_post_core,
                core_out=core_out,
                modality_id=modality_id,
                entered_real_0=entered_real_0,
                token_depth=token_depth,
                token_depth_raw=token_depth_raw,
                vis_rms=pre["vis_rms"],
                aud_rms=pre["aud_rms"],
                record_stats=record_stats,
            )

        if targets is not None:
            ce_loss, _ = self._compute_ce_loss(out_h, targets, grad_scale=grad_scale)
            if in_train_grad:
                budget_loss = core_out["loop_budget_acc"] / float(max(1, B * T)) if use_core_skip else out_h.new_zeros((), dtype=torch.float32)
                loss = ce_loss + b_scale * (budget_loss - budget_loss.detach())
            else:
                loss = ce_loss
            return (None, loss, self.last_kda_carry) if return_kda_carry else (None, loss)

        if query_last_idx is not None:
            out_h = out_h[torch.arange(B, device=dev), query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        logits = self._project_logits(out_h)
        return (logits, None, self.last_kda_carry) if return_kda_carry else (logits, None)

    @torch.no_grad()
    def _record_stateless_probes(
        self,
        *,
        out_h: torch.Tensor,
        h_post_core: torch.Tensor,
        core_out: dict[str, Any],
        modality_id: torch.Tensor,
        entered_real_0: torch.Tensor,
        token_depth: torch.Tensor,
        token_depth_raw: torch.Tensor,
        vis_rms: torch.Tensor,
        aud_rms: torch.Tensor,
        record_stats: bool,
    ) -> None:
        dev = out_h.device
        B, T = modality_id.shape
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()
        act_f = entered_real_0.float()
        core_rate_all = act_f.mean() if act_f.numel() > 0 else act_f.new_zeros(())
        depth_mean_all = token_depth.mean() if token_depth.numel() > 0 else token_depth.new_zeros(())

        rate_per_mod: list[torch.Tensor] = []
        r0_per_mod: list[torch.Tensor] = []
        depth_per_mod: list[torch.Tensor] = []
        for m_idx in range(3):
            m_sel = (modality_id == m_idx).float()
            denom = m_sel.sum()
            num_a = (act_f * m_sel).sum()
            num_d = (token_depth * m_sel).sum()
            if record_stats:
                self._last_core_active_num[m_idx].copy_(num_a)
                self._last_core_active_den[m_idx].copy_(denom)
                self._last_loop_depth_num[m_idx].copy_(num_d)
                self._last_loop_depth_den[m_idx].copy_(denom)
            has_m = denom > 0.0
            r_m = torch.where(has_m, num_a / denom.clamp_min(1.0), act_f.new_full((), -1.0))
            rate_per_mod.append(r_m)
            r0_per_mod.append(torch.where(has_m, (1.0 - r_m).clamp(0.0, 1.0), act_f.new_full((), -1.0)))
            depth_per_mod.append(torch.where(has_m, num_d / denom.clamp_min(1.0), token_depth.new_full((), -1.0)))

        if T >= 2:
            va_bdy = (modality_id[:, :-1] != 0) & (modality_id[:, 1:] == 0)
            b_den = va_bdy.float().sum()
            b_num = (act_f[:, 1:] * va_bdy.float()).sum()
        else:
            b_den = act_f.new_zeros(())
            b_num = act_f.new_zeros(())
        if record_stats:
            self._last_va_to_text_num.copy_(b_num)
            self._last_va_to_text_den.copy_(b_den)
        va_bdy_rate = torch.where(b_den > 0.0, b_num / b_den.clamp_min(1.0), act_f.new_full((), -1.0))

        sat_frac = core_out["sat_num"] / core_out["gate_den"].clamp_min(1.0)
        ambig_frac = core_out["ambig_num"] / core_out["gate_den"].clamp_min(1.0)
        if record_stats:
            self._last_loop_gate_sat_frac.copy_(sat_frac)
            self._last_loop_gate_ambig_frac.copy_(ambig_frac)

        depth_int = token_depth_raw.clamp(0.0, 8.0).round().to(torch.int64).reshape(-1)
        loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
        if depth_int.numel() > 0:
            loop_depth_hist.scatter_add_(0, depth_int, torch.ones(depth_int.numel(), dtype=torch.float32, device=dev))
            loop_depth_hist.div_(float(depth_int.numel()))

        h_loop1 = core_out["h_loop1"]
        if core_out["steps_run"] >= 2 and h_loop1 is not None and h_loop1.numel() > 0:
            loop_rel_diff = (h_post_core.detach().float() - h_loop1.float()).norm() / (h_loop1.float().norm() + 1e-6)
        else:
            loop_rel_diff = out_h.new_zeros((), dtype=torch.float32)

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        head_rates = torch.stack([sm._last_head_hard_rates for sm in self._slot_modules])
        zero_f = out_h.new_zeros((), dtype=torch.float32)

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
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, StatelessCoreV5State]:
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        B, T = idx.shape
        dev = idx.device
        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)

        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * math.log(max(beta_compute, 1e-6))).item())
        lb_t = self.loop_gate.b_ctrl_loop.new_tensor(lb_f)
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        tau_hot_f = float(tau_hot_t.item())
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        state = StatelessCoreV5State.empty(self.cfg, B, device=dev, dtype=self.compute_dtype)
        state.pyramid[0].adaptive_pages = bool(use_l2_fetch and use_adaptive_l2)
        if T == 0:
            return torch.empty((B, 0, self.cfg.vocab_size), dtype=self.compute_dtype, device=dev), state

        pre = self.forward_waking_prelude(
            idx, modality_id=modality_id, doc_id=doc_id, t_phys=t_phys,
            enable_multimodal=False, record_stats=False, capture_kda_states=True,
        )
        e_anchor, eta_l1 = pre["e_anchor"], pre["eta_l1"]
        doc_id, reset_mask = pre["doc_id"], pre["reset_mask"]
        modality_id, t_phys, dt_full = pre["modality_id"], pre["t_phys"], pre["dt_full"]

        n_pre = len(self.prelude)
        for pi, (st_p, cst_p) in enumerate(pre["kda_pre_states"][:n_pre]):
            if st_p is not None:
                state.kda_states[pi].copy_(st_p)
            if cst_p is not None:
                state.dwconv_buf[pi].copy_(cst_p)

        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
            state.k_raw_pool = k_raw.clone()
            state.v_raw_pool = v_raw.clone()
        else:
            k_raw, v_raw = None, None
        state.doc_id_pool = doc_id.clone()

        core_out = self._run_stateless_core(
            e_anchor, eta_l1, k_raw=k_raw, v_raw=v_raw,
            doc_id=doc_id, modality_id=modality_id,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch, use_adaptive_l2=use_adaptive_l2,
            raw_group_size=self.raw_group_size, R_max=R_max, beta_compute=beta_compute,
            lb_tensor=lb_t, tau_cold_tensor=tau_cold_t, tau_hot_tensor=tau_hot_t, tau_bw_tensor=tau_bw_t,
            b_scale=1.0, record_stats=False, use_1d_compaction=self.cfg.use_1d_compaction,
        )

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        c_core = core_out["core_slot_cache"]
        state.pyramid[0].ingest_tokens(
            c_core["k"], c_core["v"], c_core["b_open"], c_core["w_eff"], doc_id,
            torch.zeros((B,), dtype=torch.int64, device=dev),
            sigma_slot=core_sm.sigma_slot(),
            tau_hot=(tau_hot_f if state.pyramid[0].adaptive_pages else None),
        )
        state.pyramid[0].last_doc_id.copy_(doc_id[:, -1])
        state.pyramid[0].last_mod_id.copy_(modality_id[:, -1].to(torch.int32))
        state.pyramid[0].has_any_token.fill_(True)

        h_coda = core_out["h_post_core"]
        for ci, c_blk in enumerate(self.coda):
            a_c, _, st_c, cst_c = self._run_kda(
                c_blk, c_blk.pre_attn_norm(h_coda),
                reset_mask=reset_mask, dt_phys=dt_full,
                return_final_state=True, return_final_conv_state=True,
                allow_ckpt=False, record_stats=False,
            )
            if st_c is not None:
                state.kda_states[n_pre + ci].copy_(st_c)
            if cst_c is not None:
                state.dwconv_buf[n_pre + ci].copy_(cst_c)
            pa_c = c_blk.post_attn_norm
            h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
            h_coda = self._run_moe_std(c_blk, h_coda, delta_h_feat=None, record_stats=False)

        out_h = self.norm_f(h_coda)
        state.pos.fill_(T)
        state.last_doc_id.copy_(doc_id[:, -1])
        state.last_t_phys.copy_(t_phys[:, -1])
        for bi in range(B):
            cur_d = int(doc_id[bi, -1].item())
            same_end = (doc_id[bi] == cur_d).nonzero(as_tuple=False)
            state.doc_start_pos[bi] = int(same_end[0].item()) if same_end.numel() > 0 else (T - 1)
        return self._project_logits(out_h), state

    @torch.no_grad()
    def step_decode(
        self,
        next_tok: torch.Tensor,
        state: StatelessCoreV5State,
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
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, StatelessCoreV5State]:
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if next_tok.ndim == 1:
            next_tok = next_tok.unsqueeze(1)
        B, T1 = next_tok.shape
        if T1 != 1:
            raise ValueError(f"step_decode expects T=1, got {tuple(next_tok.shape)}")
        dev = next_tok.device
        n_pre = len(self.prelude)

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        if enable_adaptive_l2_pages is not None:
            state.pyramid[0].adaptive_pages = bool(use_l2_fetch and enable_adaptive_l2_pages)

        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * math.log(max(beta_compute, 1e-6))).item())
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        tau_cold_f, tau_hot_f, tau_bw_f = float(tau_cold_t.item()), float(tau_hot_t.item()), float(tau_bw_t.item())
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        pos_cur = state.pos.clone()
        has_prev = pos_cur > 0
        if doc_id is None:
            is_bos = (
                (next_tok[:, 0] == self.cfg.bos_id)
                if self.cfg.bos_id is not None
                else torch.zeros((B,), dtype=torch.bool, device=dev)
            )
            doc_cur = torch.where(has_prev, state.last_doc_id + is_bos.to(torch.int32), is_bos.to(torch.int32))
        else:
            doc_cur = doc_id.reshape(B).to(device=dev, dtype=torch.int32)
        doc_step = doc_cur.unsqueeze(1)
        mod_step = (
            torch.zeros((B, 1), dtype=torch.int32, device=dev)
            if modality_id is None
            else modality_id.reshape(B, 1).to(device=dev, dtype=torch.int32)
        )
        is_new_doc = (~has_prev) | (doc_cur != state.last_doc_id)
        reset_step = is_new_doc.unsqueeze(1)
        state.doc_start_pos.copy_(torch.where(is_new_doc, pos_cur, state.doc_start_pos))
        tp_cur = torch.zeros((B,), dtype=torch.float32, device=dev) if t_phys is None else t_phys.reshape(B).to(device=dev, dtype=torch.float32)
        dt_step = torch.where(is_new_doc, torch.zeros_like(tp_cur), (tp_cur - state.last_t_phys).clamp_min(0.0)).unsqueeze(1)

        # 1. 4L Prelude
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x = self.text_norm(F.embedding(next_tok, wte_cached))
        else:
            x = self.text_norm(self.wte(next_tok).to(dtype=self.compute_dtype))
        e_t, eta_l1, pre_states, _ = self._run_prelude_on_embeddings(
            x, reset_mask=reset_step, dt_full=dt_step,
            record_stats=False, capture_kda_states=True,
            init_kda_states=state.kda_states[:n_pre], init_dwconv_buf=state.dwconv_buf[:n_pre],
        )
        for pi, (st_p, cst_p) in enumerate(pre_states[:n_pre]):
            if st_p is not None:
                state.kda_states[pi].copy_(st_p)
            if cst_p is not None:
                state.dwconv_buf[pi].copy_(cst_p)

        # 2. Raw pool & pyramid ingest
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_t)
            d_half = self.cfg.d_raw // 2
            kr_t = self.k_raw_norm(raw_kv[..., :d_half])
            vr_t = raw_kv[..., d_half:]
            state.k_raw_pool = kr_t if state.k_raw_pool is None else torch.cat([state.k_raw_pool, kr_t], dim=1)
            state.v_raw_pool = vr_t if state.v_raw_pool is None else torch.cat([state.v_raw_pool, vr_t], dim=1)
        state.doc_id_pool = doc_step if state.doc_id_pool is None else torch.cat([state.doc_id_pool, doc_step], dim=1)

        l0_blk = self.core[0]
        assert isinstance(l0_blk.attn, SlotPyramidAttentionV4)
        l0_blk.attn.ingest_step(
            state.pyramid[0], l0_blk.pre_attn_norm(e_t), eta_l1, doc_step, mod_step, pos_cur,
            enable_slot_compression=use_slot_comp, tau_cold=tau_cold_f,
            tau_hot=(tau_hot_f if state.pyramid[0].adaptive_pages else None),
        )

        # 3. 4L Stateless Core loop
        h_cur = e_t
        dh_cur = torch.zeros_like(e_t)
        alive = torch.ones((B, 1), dtype=torch.bool, device=dev)
        step_cache = self.loop_gate.prepare_step_cache()
        T_comp, _, _, _ = self._budget_targets()

        for r in range(R_max):
            if not bool(alive.any().item()):
                break
            if use_core_skip:
                gr = self.loop_gate.forward_round(
                    h_cur, dh_cur, alive, r=r, lb_term=lb_f, t_comp=T_comp,
                    beta_compute=beta_compute, record_stats=False, step_cache=step_cache,
                )
                want = gr["want"]
            else:
                want = alive
            if not bool(want.any().item()):
                break
            z = h_cur
            a0 = l0_blk.attn.attend_step(
                state.pyramid[0], l0_blk.pre_attn_norm(z),
                doc_cur, pos_cur, state.doc_start_pos,
                state.k_raw_pool, state.v_raw_pool, state.doc_id_pool,
                enable_raw_expand=use_raw_exp, enable_l2_fetch_gate=use_l2_fetch, tau_bw=tau_bw_f,
            )
            pa0 = l0_blk.post_attn_norm
            z = fused_residual_anchor_rmsnorm(z, a0, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)
            dh_feat = fused_soft_floor_norm_nvrtc(dh_cur, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_cur.dtype)
            z = self._run_moe_std(l0_blk, z, delta_h_feat=dh_feat, record_stats=False)
            if self.dyn_pkm is not None:
                dz_p = fused_soft_floor_norm_nvrtc(z, h_cur, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                z = self.dyn_pkm(z, delta_h_feat=dz_p, stage="core", record_stats=False)
            for li in range(1, len(self.core)):
                blk = self.core[li]
                assert isinstance(blk.attn, StatelessSwiGLUMixer)
                a_m = blk.attn(blk.pre_attn_norm(z))
                pa = blk.post_attn_norm
                z = fused_residual_anchor_rmsnorm(z, a_m, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
                z = self._run_moe_std(blk, z, delta_h_feat=dh_feat, record_stats=False)
            step_delta = want.unsqueeze(-1).to(dtype=h_cur.dtype) * (z - h_cur)
            h_cur = h_cur + step_delta
            dh_cur = step_delta
            alive = want

        # 4. 1L Coda
        h_coda = h_cur
        for ci, c_blk in enumerate(self.coda):
            a_c, _, st_c, cst_c = self._run_kda(
                c_blk, c_blk.pre_attn_norm(h_coda),
                reset_mask=reset_step, dt_phys=dt_step,
                initial_state=state.kda_states[n_pre + ci], dwconv_state=state.dwconv_buf[n_pre + ci],
                return_final_state=True, return_final_conv_state=True,
                allow_ckpt=False, record_stats=False,
            )
            state.kda_states[n_pre + ci].copy_(st_c)
            state.dwconv_buf[n_pre + ci].copy_(cst_c)
            pa_c = c_blk.post_attn_norm
            h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
            h_coda = self._run_moe_std(c_blk, h_coda, delta_h_feat=None, record_stats=False)

        out_h = self.norm_f(h_coda)
        state.pos.add_(1)
        state.last_doc_id.copy_(doc_cur)
        state.last_t_phys.copy_(tp_cur)
        return self._project_logits(out_h), state


# ---------------------------------------------------------------------------
# 5. Arm 2a & Arm 2b: SymPackerWideCoreV5Model (Fixed 4x4 & Dyn-KM Route B2)
# ---------------------------------------------------------------------------

@dataclass
class _PendingRowTokens:
    """Unclosed trailing tokens waiting for next causal close `c_t == True` (Route B2)."""

    x_embeds: list[torch.Tensor] = field(default_factory=list)   # each [1, 1, d]
    g_vals: list[float] = field(default_factory=list)
    doc_ids: list[int] = field(default_factory=list)
    mod_ids: list[int] = field(default_factory=list)
    reset_flags: list[bool] = field(default_factory=list)
    dt_vals: list[float] = field(default_factory=list)
    pos_vals: list[int] = field(default_factory=list)

    def clear(self) -> None:
        self.x_embeds.clear()
        self.g_vals.clear()
        self.doc_ids.clear()
        self.mod_ids.clear()
        self.reset_flags.clear()
        self.dt_vals.clear()
        self.pos_vals.clear()

    def __len__(self) -> int:
        return len(self.x_embeds)


@dataclass
class SymPackerWideCoreV5State:
    """Streaming state for `SymPackerWideCoreV5Model` (zero Core KDA states, cached 2L concept KV)."""

    batch_size: int
    prelude_kda_states: list[torch.Tensor]       # len = n_prelude, [B, H, dh, dh] fp32
    prelude_dwconv_buf: list[torch.Tensor]       # len = n_prelude, [B, 3*d, 3]
    pyramid: list[SlotPyramidState]              # len = 1
    k_raw_pool: list[torch.Tensor | None]        # per-row [1, T_ingested, dh]
    v_raw_pool: list[torch.Tensor | None]        # per-row [1, T_ingested, dh]
    doc_id_pool: list[torch.Tensor | None]       # per-row [1, T_ingested] int32
    scanner_state: BoundaryScannerState | None   # when dynamic_k=True
    fixed_s_run: torch.Tensor                    # [B] fp64 (when dynamic_k=False)
    fixed_q_prev: torch.Tensor                   # [B] int64 (when dynamic_k=False)
    fixed_last_doc: torch.Tensor                 # [B] int32
    fixed_last_mod: torch.Tensor                 # [B] int32
    fixed_has_any: torch.Tensor                  # [B] bool
    micro_coda_caches: list[MicroCodaBlockCache | None]  # per-row cached 2L concept+AR KV
    pending: list[_PendingRowTokens]             # per-row unclosed trailing tokens
    pos: torch.Tensor                            # [B] int64
    last_doc_id: torch.Tensor                    # [B] int32
    last_t_phys: torch.Tensor                    # [B] fp32
    doc_start_pos: torch.Tensor                  # [B] int64

    @classmethod
    def empty(
        cls,
        cfg: LoopOmniV5Config,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "SymPackerWideCoreV5State":
        B = int(batch_size)
        H, dh, d = cfg.n_head, cfg.head_dim, cfg.n_embd
        n_pre = int(cfg.prelude_layers)
        return cls(
            batch_size=B,
            prelude_kda_states=[torch.zeros((B, H, dh, dh), dtype=torch.float32, device=device) for _ in range(n_pre)],
            prelude_dwconv_buf=[torch.zeros((B, 3 * d, 3), dtype=dtype, device=device) for _ in range(n_pre)],
            pyramid=[
                SlotPyramidState.empty(
                    B, H, dh, cfg.l2_page_size, device,
                    adaptive_pages=cfg.enable_adaptive_l2_pages,
                    page_min_slots=cfg.l2_page_min_slots,
                    page_max_slots=cfg.l2_page_max_slots,
                )
            ],
            k_raw_pool=[None for _ in range(B)],
            v_raw_pool=[None for _ in range(B)],
            doc_id_pool=[None for _ in range(B)],
            scanner_state=(BoundaryScannerState.empty(B, cfg.scanner_dim, device=device) if cfg.dynamic_k else None),
            fixed_s_run=torch.zeros((B,), dtype=torch.float64, device=device),
            fixed_q_prev=torch.zeros((B,), dtype=torch.int64, device=device),
            fixed_last_doc=torch.full((B,), -1, dtype=torch.int32, device=device),
            fixed_last_mod=torch.full((B,), -1, dtype=torch.int32, device=device),
            fixed_has_any=torch.zeros((B,), dtype=torch.bool, device=device),
            micro_coda_caches=[None for _ in range(B)],
            pending=[_PendingRowTokens() for _ in range(B)],
            pos=torch.zeros((B,), dtype=torch.int64, device=device),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_t_phys=torch.zeros((B,), dtype=torch.float32, device=device),
            doc_start_pos=torch.zeros((B,), dtype=torch.int64, device=device),
        )


class SymPackerWideCoreV5Model(_LoopOmniV5Base):
    """Arm 2a (`Fixed K=4, M=4`) & Arm 2b (`Dyn-KM Route B2`) symmetric packer + wide Core + Micro-Coda."""

    def __init__(self, cfg: LoopOmniV5Config, compute_dtype: torch.dtype | None = None) -> None:
        super().__init__(cfg, compute_dtype=compute_dtype)
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        # Optional dynamic-K BoundaryScanner (omitted in Fixed 4x4 Arm 2a -> exact ~46.78M!)
        if cfg.dynamic_k:
            self.boundary_scanner: BoundaryScanner | None = BoundaryScanner(
                cfg.n_embd,
                d_scan=cfg.scanner_dim,
                k_max=cfg.k_max,
                k_target=cfg.k_target,
                eta_k=cfg.scanner_eta_k,
            )
        else:
            self.boundary_scanner = None

        # Optional dynamic-M WidthGate (omitted in Fixed 4x4 Arm 2a!)
        if cfg.dynamic_m:
            self.width_gate: WidthGate | None = WidthGate(
                cfg.n_embd,
                m_max=cfg.m_max,
                m_target=cfg.m_target,
                explore_prob=cfg.width_explore_prob,
            )
        else:
            self.width_gate = None

        # 1L dense TokenPacker (no MoE)
        self.packer = TokenPacker1L(
            cfg.n_embd,
            cfg.n_head,
            cfg.head_dim,
            k_max=cfg.k_max,
            m_max=cfg.m_max,
            ffn_dim=cfg.packer_ffn_dim,
            init_scale=beta_dl,
        )

        # 4L Stateless Wide Core (L0 pooled SlotMHA + L1-L3 WideIntraBlockMHA + SubBirkhoffMHC)
        self.core = nn.ModuleList([
            WideCoreBlock(cfg, is_mem_layer=(i == 0))
            for i in range(cfg.core_layers)
        ])

        # 2L dense Micro-Coda (no MoE, zero cross-block KV)
        self.micro_coda = MicroCoda2L(
            cfg.n_embd,
            cfg.n_head,
            cfg.head_dim,
            k_max=cfg.k_max,
            m_max=cfg.m_max,
            n_layers=cfg.micro_coda_layers,
            ffn_dim=cfg.micro_coda_ffn_dim,
            init_scale=beta_dl,
        )

        # Optional diagnostic capture hooks (off by default -> zero overhead)
        self._capture_h_final: bool = False
        self._capture_cap_stats: bool = False
        self._last_h_0: torch.Tensor | None = None
        self._last_h_final: torch.Tensor | None = None
        self._last_layout: dict[str, Any] | None = None
        self._last_m_act: torch.Tensor | None = None
        self._last_entered_real_0_blk: torch.Tensor | None = None
        self._last_max_expert_unions: list[int] = []
        self._phase_counter: int = 0

        self._finalize_v5_init()

    def init_weights(self) -> None:
        self._init_common_weights()
        n_eff = max(1, self.cfg.n_eff_layers)
        res_std = 0.02 / math.sqrt(2.0 * n_eff)
        if self.boundary_scanner is not None:
            self.boundary_scanner.init_weights()
        if self.width_gate is not None:
            self.width_gate.init_weights()
        self.packer.init_weights(res_std=res_std)
        self.micro_coda.init_weights(res_std=res_std)
        with torch.no_grad():
            for blk in self.core:
                if blk.is_mem_layer:
                    blk.q_pool_logits.zero_()
                    nn.init.normal_(blk.w_mgate.weight, mean=0.0, std=0.02)
                    blk.b_mem_slot.zero_()
                else:
                    assert blk.mhc_attn is not None and blk.mhc_moe is not None
                    blk.mhc_attn.init_weights()
                    blk.mhc_moe.init_weights()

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
        scanner = _cnt(self.boundary_scanner)
        width_g = _cnt(self.width_gate)
        packer = _cnt(self.packer)
        core_l0 = _cnt(self.core[0], self.w_raw_mqa, self.k_raw_norm)
        core_rest = _cnt(*self.core[1:])
        micro_coda = _cnt(self.micro_coda)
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
            "boundary_scanner": scanner,
            "width_gate": width_g,
            "packer": packer,
            "core_l0_mem_and_raw": core_l0,
            "core_wide_3l": core_rest,
            "micro_coda": micro_coda,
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
            return float(default)

        eff_depth = _lp_val("depth_mean", float(self.cfg.loop_target_depth))
        eff_k = max(1.0, _lp_val("mean_k_text", float(self.cfg.k_target if self.cfg.dynamic_k else self.cfg.fixed_k)))
        eff_m = max(1.0, _lp_val("mean_m_text", float(self.cfg.m_target if self.cfg.dynamic_m else self.cfg.fixed_m)))

        pc_frac = float(self.cfg.moe_pc_topk) / float(max(1, self.cfg.moe_routed_pc))
        # Block-shared CAP amortizes routed experts to <= CAP / E per block!
        blk_cap = min(self.cfg.moe_block_cap, self.cfg.moe_routed_core)
        core_exp_frac = (float(self.cfg.moe_core_topk) if eff_m <= 1.05 else float(blk_cap)) / float(max(1, self.cfg.moe_routed_core))

        seen: set[int] = set()
        per_tok_params = 0.0
        per_blk_pre_pack = 0.0
        per_blk_core_1r = 0.0
        for name, p in self.named_parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            n = float(p.numel())
            if name.startswith("micro_coda.") or name.startswith("boundary_scanner.") or name in ("wte.weight", "lm_head.weight", "norm_f.weight", "text_norm.weight"):
                per_tok_params += n
            elif name.startswith("core."):
                frac = core_exp_frac if p.ndim == 3 else 1.0
                per_blk_core_1r += n * frac
            elif name.startswith("prelude."):
                frac = pc_frac if p.ndim == 3 else 1.0
                per_blk_pre_pack += n * frac
            elif name.startswith("packer.") or name.startswith("width_gate.") or name.startswith("loop_gate.") or name.startswith("w_raw_mqa") or name.startswith("k_raw_norm") or name.startswith("dyn_pkm."):
                per_blk_pre_pack += n
            # vision_stem / audio_stem unused in text batch=1 decode

        core_active_per_tok = (eff_depth * per_blk_core_1r) / eff_k
        active_total = per_tok_params + (per_blk_pre_pack / eff_k) + core_active_per_tok
        bpp = 2.0 if self.compute_dtype in (torch.bfloat16, torch.float16) else 4.0
        return {
            "total_params": int(total),
            "waking_params": int(total),
            "active_params_per_tok": round(active_total, 2),
            "core_active_params_per_tok": round(core_active_per_tok, 2),
            "bytes_per_param": bpp,
            "depth_mean": round(eff_depth, 4),
            "mean_k": round(eff_k, 4),
            "mean_m": round(eff_m, 4),
            "moe_block_cap": int(self.cfg.moe_block_cap),
            "est_active_weight_mb_per_tok": round(active_total * bpp / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_bf16": round(active_total * 2.0 / float(1024 ** 2), 4),
            "est_active_weight_mb_per_tok_w4": round(active_total * 0.5 / float(1024 ** 2), 4),
        }

    def _extra_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        items: list[tuple[torch.Tensor, bool]] = []
        if self.boundary_scanner is not None:
            items.extend(self.boundary_scanner.step_reduction_items())
        if self.width_gate is not None:
            items.extend(self.width_gate.step_reduction_items())
        return items

    def _update_extra_controllers(self) -> None:
        if self.boundary_scanner is not None:
            self.boundary_scanner.update_controller(k_target=self.cfg.k_target, reduce_fn=None)
        if self.width_gate is not None:
            self.width_gate.update_controller(m_target=self.cfg.m_target, reduce_fn=None)

    def _block_loop_gate_round(
        self,
        h_alive: torch.Tensor,         # [N_alive, M_max, d]
        dh_alive: torch.Tensor,        # [N_alive, M_max, d]
        m_alive: torch.Tensor,         # [N_alive] int64
        alive_valid: torch.Tensor,     # [N_alive] bool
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
        """Split `r=0/r>=1` `LoopGate` with active-slot mean `h_bar` and active-slot Frobenius `log1p_rel`."""
        lg = self.loop_gate
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        N_a = int(h_alive.size(0))
        inv_m = 1.0 / m_alive.float().clamp_min(1.0).unsqueeze(-1)  # [N_a, 1]

        # Inactive slots m >= m_alive[i] are strictly 0.0 -> sum / m_alive == exact active-slot mean!
        h_det = h_alive.detach().float()
        dh_det = dh_alive.detach().float()
        h_bar = (h_det.sum(dim=1) * inv_m).to(dtype=h_alive.dtype)    # [N_a, d]
        dh_bar = (dh_det.sum(dim=1) * inv_m).to(dtype=h_alive.dtype)  # [N_a, d]

        h_n = lg.skip_norm(h_bar)
        h_c = h_n.float() - lg.loop_h_mean_ema
        proj_h = step_cache["sqrt_d"] * F.linear(F.normalize(h_c, dim=-1, eps=1e-6), step_cache["w_h_unit"]).squeeze(-1)

        if r == 0:
            z_raw = proj_h
            z_std = (z_raw - lg.loop_z0_mean_ema) * step_cache["z0_std_inv"]
            s_raw = step_cache["alpha_l"] * z_std
            u_r = 4.0 * torch.tanh(s_raw / 4.0) + step_cache["b_r0"] + lg.b_ctrl_loop + lb_term
            dh_n = None
            log1p_rel = None
        else:
            dh_n = fused_soft_floor_norm_nvrtc(dh_bar, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
            dh_c = dh_n.float() - lg.loop_dh_mean_ema
            # Active-slot Frobenius norm ||ΔH_{:M_b}||_F / (||H_{:M_b}||_F + eps) prevents inter-slot cancellation!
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

                def _accum_blk_g_ce(g: torch.Tensor, _b: torch.Tensor = _gce_buf) -> None:
                    _b.add_((-g.detach().float()).sum())

                u_r_ce.register_hook(_accum_blk_g_ce)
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

    def _run_wide_core_step(
        self,
        h_run: torch.Tensor,           # [N_act, M_max, d] (inactive slots strictly 0)
        dh_run: torch.Tensor,          # [N_act, M_max, d] (inactive slots strictly 0)
        m_run: torch.Tensor,           # [N_act] int64 in [1..M_max]
        act_b: torch.Tensor,           # [N_act] int64
        act_e: torch.Tensor,           # [N_act] int64
        *,
        B: int,
        core_slot_cache: dict[str, Any],
        doc_id: torch.Tensor,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        use_slot_comp: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        tau_bw_t: torch.Tensor,
        raw_group_size: int | None,
        r: int,
        ht_w: float,
        record_stats: bool,
        l2_bw_real_sum: torch.Tensor,
        cap_out: list[int] | None = None,
    ) -> torch.Tensor:
        N_act, M, d = h_run.shape
        dev = h_run.device
        dt = h_run.dtype
        if N_act == 0:
            return h_run

        blk_slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < m_run.unsqueeze(1)  # [N_act, M]
        sv_nz = blk_slot_valid.nonzero(as_tuple=False)  # [S_tot, 2] -> (blk_i, m_i)
        slot_to_blk = sv_nz[:, 0]
        slot_m_idx = sv_nz[:, 1]
        S_tot = int(slot_to_blk.size(0))

        # --- L0 (L4): Pooled single-port SlotPyramid read @ query_indices = e_b + slot-gated writeback ---
        l0_blk = self.core[0]
        assert isinstance(l0_blk, WideCoreBlock) and isinstance(l0_blk.attn, SlotPyramidAttentionV4)

        logits_pool = l0_blk.q_pool_logits.float().unsqueeze(0).masked_fill(~blk_slot_valid, float("-inf"))
        w_pool = F.softmax(logits_pool, dim=-1).to(dtype=dt)
        q_blk = (w_pool.unsqueeze(-1) * h_run).sum(dim=1)  # [N_act, d]

        row_counts = torch.bincount(act_b, minlength=B)
        Q_max = int(row_counts.max().item())
        row_offsets = torch.cumsum(row_counts, dim=0) - row_counts
        pos_in_row = torch.arange(N_act, device=dev, dtype=torch.int64) - row_offsets[act_b]
        q_pack = q_blk.new_zeros((B, Q_max, d))
        q_pack[act_b, pos_in_row] = q_blk
        q_idx_pack = torch.full((B, Q_max), -1, dtype=torch.int32, device=dev)
        q_idx_pack[act_b, pos_in_row] = act_e.to(dtype=torch.int32)

        need_l2_bw = bool(use_l2_fetch and record_stats)
        bw_out: dict[str, torch.Tensor] | None = {} if need_l2_bw else None
        o_pack, _, vf_r = l0_blk.attn(
            l0_blk.pre_attn_norm(q_pack),
            kv_cache=core_slot_cache,
            doc_id=doc_id,
            k_raw=k_raw,
            v_raw=v_raw,
            query_indices=q_idx_pack,
            enable_slot_compression=use_slot_comp,
            enable_raw_expand=use_raw_exp,
            enable_l2_fetch_gate=use_l2_fetch,
            tau_bw=tau_bw_t,
            raw_group_size=raw_group_size,
            record_stats=record_stats,
            record_slot_stats=(record_stats and r == 0),
            record_fetch_stats=record_stats,
            bw_out=bw_out,
        )
        if record_stats and bw_out is not None and vf_r is not None and "bw_slots_q" in bw_out and "want_fetch" in bw_out:
            with torch.no_grad():
                l2_bw_real_sum.add_((bw_out["want_fetch"].float() * vf_r.float() * ht_w * bw_out["bw_slots_q"]).sum())

        o_mem = o_pack[act_b, pos_in_row]  # [N_act, d]

        # 1D compacted active slots [S_tot, d]
        h_in_flat = h_run[blk_slot_valid]
        dh_flat_raw = dh_run[blk_slot_valid]
        dh_feat = fused_soft_floor_norm_nvrtc(dh_flat_raw, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)

        o_mem_flat = o_mem[slot_to_blk]
        b_slot_flat = l0_blk.b_mem_slot[slot_m_idx].to(dtype=dt)
        g_mem = torch.sigmoid(_run_bf16_linear(l0_blk.w_mgate, h_in_flat) + b_slot_flat)
        pa0 = l0_blk.post_attn_norm
        z_flat = fused_residual_anchor_rmsnorm(h_in_flat, g_mem * o_mem_flat, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)

        # L0 CAP=6 block-shared CoreMoE
        mn0 = l0_blk.pre_mlp_norm(z_flat)
        moe0 = _run_capped_block_shared_moe(
            l0_blk.moe, mn0, dh_feat, blk_slot_valid, slot_to_blk,
            cap=self.cfg.moe_block_cap, record_stats=record_stats, capture_cap_out=cap_out,
        )
        pm0 = l0_blk.post_mlp_norm
        z_flat = fused_residual_anchor_rmsnorm(z_flat, moe0, pm0.weight, eps=pm0.eps, init_scale=pm0.init_scale)

        # DynPKM #2 on 1D compacted [1, S_tot, d]
        if self.dyn_pkm is not None:
            dz_pkm = fused_soft_floor_norm_nvrtc(z_flat, h_in_flat, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)
            z_flat = self.dyn_pkm(
                z_flat.unsqueeze(0), delta_h_feat=dz_pkm.unsqueeze(0), stage="core", record_stats=record_stats
            ).squeeze(0)

        # --- L1..L3 (L5-L7): [m_b x m_b] intra-block MHA + SubBirkhoffMHC + CAP=6 CoreMoE ---
        z_pad = h_run.new_zeros((N_act, M, d))
        z_pad[blk_slot_valid] = z_flat

        for li in range(1, len(self.core)):
            blk = self.core[li]
            assert isinstance(blk, WideCoreBlock) and isinstance(blk.attn, WideIntraBlockMHA)
            assert blk.mhc_attn is not None and blk.mhc_moe is not None

            # Sublayer 1: Intra-block MHA + SubBirkhoffMHC
            xn_flat = blk.pre_attn_norm(z_flat)
            attn_flat = blk.attn.forward_compacted(xn_flat, blk_slot_valid)
            pa = blk.post_attn_norm
            z_mix_a = blk.mhc_attn(z_pad, m_run)
            z_flat = fused_residual_anchor_rmsnorm(
                z_mix_a[blk_slot_valid], attn_flat, pa.weight, eps=pa.eps, init_scale=pa.init_scale
            )
            z_pad = h_run.new_zeros((N_act, M, d))
            z_pad[blk_slot_valid] = z_flat

            # Sublayer 2: CAP=6 block-shared CoreMoE + SubBirkhoffMHC
            mn_flat = blk.pre_mlp_norm(z_flat)
            moe_flat = _run_capped_block_shared_moe(
                blk.moe, mn_flat, dh_feat, blk_slot_valid, slot_to_blk,
                cap=self.cfg.moe_block_cap, record_stats=record_stats, capture_cap_out=cap_out,
            )
            pm = blk.post_mlp_norm
            z_mix_m = blk.mhc_moe(z_pad, m_run)
            z_flat = fused_residual_anchor_rmsnorm(
                z_mix_m[blk_slot_valid], moe_flat, pm.weight, eps=pm.eps, init_scale=pm.init_scale
            )
            z_pad = h_run.new_zeros((N_act, M, d))
            z_pad[blk_slot_valid] = z_flat

        return z_pad

    def _run_wide_core_single_block_stream(
        self,
        h0_blk: torch.Tensor,          # [1, M_max, d]
        m_act: torch.Tensor,           # [1] int64
        *,
        pyr: SlotPyramidState,
        doc_cur: torch.Tensor,         # [1] int32
        pos_cur: torch.Tensor,         # [1] int64
        doc_start_pos: torch.Tensor,   # [1] int64
        k_raw_pool: torch.Tensor | None,
        v_raw_pool: torch.Tensor | None,
        doc_id_pool: torch.Tensor | None,
        use_core_skip: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        R_max: int,
        beta_compute: float,
        lb_f: float,
        tau_bw_f: float,
    ) -> torch.Tensor:
        """Streaming single-block Core execution (bit-exact with parallel `_run_wide_core_step`)."""
        M = self.cfg.m_max
        d = self.cfg.n_embd
        dev = h0_blk.device
        dt = h0_blk.dtype
        blk_slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < m_act.unsqueeze(1)  # [1, M]
        sv_nz = blk_slot_valid.nonzero(as_tuple=False)
        slot_to_blk = sv_nz[:, 0]
        slot_m_idx = sv_nz[:, 1]

        l0_blk = self.core[0]
        assert isinstance(l0_blk, WideCoreBlock) and isinstance(l0_blk.attn, SlotPyramidAttentionV4)

        h_cur = h0_blk
        dh_cur = torch.zeros_like(h0_blk)
        alive = torch.ones((1,), dtype=torch.bool, device=dev)
        step_cache = self.loop_gate.prepare_step_cache()
        T_comp, _, _, _ = self._budget_targets()

        for r in range(R_max):
            if not bool(alive.any().item()):
                break
            if use_core_skip:
                gr = self._block_loop_gate_round(
                    h_cur, dh_cur, m_act, alive,
                    r=r, lb_term=lb_f, t_comp=T_comp, beta_compute=beta_compute,
                    b_scale=1.0, total_blocks=1, record_stats=False, step_cache=step_cache,
                )
                want = gr["want"]
            else:
                want = alive
            if not bool(want.any().item()):
                break

            # L0 pooled SlotPyramid attend_step
            logits_pool = l0_blk.q_pool_logits.float().unsqueeze(0).masked_fill(~blk_slot_valid, float("-inf"))
            w_pool = F.softmax(logits_pool, dim=-1).to(dtype=dt)
            q_blk = (w_pool.unsqueeze(-1) * h_cur).sum(dim=1).unsqueeze(1)  # [1, 1, d]

            o_mem = l0_blk.attn.attend_step(
                pyr, l0_blk.pre_attn_norm(q_blk),
                doc_cur, pos_cur, doc_start_pos,
                k_raw_pool, v_raw_pool, doc_id_pool,
                enable_raw_expand=use_raw_exp, enable_l2_fetch_gate=use_l2_fetch, tau_bw=tau_bw_f,
            ).squeeze(1)  # [1, d]

            h_in_flat = h_cur[blk_slot_valid]
            dh_feat = fused_soft_floor_norm_nvrtc(dh_cur[blk_slot_valid], None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)
            o_mem_flat = o_mem[slot_to_blk]
            b_slot_flat = l0_blk.b_mem_slot[slot_m_idx].to(dtype=dt)
            g_mem = torch.sigmoid(_run_bf16_linear(l0_blk.w_mgate, h_in_flat) + b_slot_flat)
            pa0 = l0_blk.post_attn_norm
            z_flat = fused_residual_anchor_rmsnorm(h_in_flat, g_mem * o_mem_flat, pa0.weight, eps=pa0.eps, init_scale=pa0.init_scale)

            mn0 = l0_blk.pre_mlp_norm(z_flat)
            moe0 = _run_capped_block_shared_moe(
                l0_blk.moe, mn0, dh_feat, blk_slot_valid, slot_to_blk,
                cap=self.cfg.moe_block_cap, record_stats=False,
            )
            pm0 = l0_blk.post_mlp_norm
            z_flat = fused_residual_anchor_rmsnorm(z_flat, moe0, pm0.weight, eps=pm0.eps, init_scale=pm0.init_scale)

            if self.dyn_pkm is not None:
                dz_pkm = fused_soft_floor_norm_nvrtc(z_flat, h_in_flat, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=dt)
                z_flat = self.dyn_pkm(
                    z_flat.unsqueeze(0), delta_h_feat=dz_pkm.unsqueeze(0), stage="core", record_stats=False
                ).squeeze(0)

            z_pad = h_cur.new_zeros((1, M, d))
            z_pad[blk_slot_valid] = z_flat
            for li in range(1, len(self.core)):
                blk = self.core[li]
                assert isinstance(blk, WideCoreBlock) and isinstance(blk.attn, WideIntraBlockMHA)
                assert blk.mhc_attn is not None and blk.mhc_moe is not None
                xn_flat = blk.pre_attn_norm(z_flat)
                attn_flat = blk.attn.forward_compacted(xn_flat, blk_slot_valid)
                pa = blk.post_attn_norm
                z_mix_a = blk.mhc_attn(z_pad, m_act)
                z_flat = fused_residual_anchor_rmsnorm(
                    z_mix_a[blk_slot_valid], attn_flat, pa.weight, eps=pa.eps, init_scale=pa.init_scale
                )
                z_pad = h_cur.new_zeros((1, M, d))
                z_pad[blk_slot_valid] = z_flat

                mn_flat = blk.pre_mlp_norm(z_flat)
                moe_flat = _run_capped_block_shared_moe(
                    blk.moe, mn_flat, dh_feat, blk_slot_valid, slot_to_blk,
                    cap=self.cfg.moe_block_cap, record_stats=False,
                )
                pm = blk.post_mlp_norm
                z_mix_m = blk.mhc_moe(z_pad, m_act)
                z_flat = fused_residual_anchor_rmsnorm(
                    z_mix_m[blk_slot_valid], moe_flat, pm.weight, eps=pm.eps, init_scale=pm.init_scale
                )
                z_pad = h_cur.new_zeros((1, M, d))
                z_pad[blk_slot_valid] = z_flat

            step_delta = want.view(1, 1, 1).to(dtype=dt) * (z_pad - h_cur)
            h_cur = h_cur + step_delta
            dh_cur = step_delta
            alive = want
        return h_cur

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
        beta_k: float = 1.0,
        beta_m: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        fixed_phase: int | None = None,
        record_stats: bool = True,
        mm_batch: dict[str, Any] | None = None,
        kda_carry_state: dict[str, Any] | None = None,
        kda_carry_mask: torch.Tensor | None = None,
        return_kda_carry: bool = False,
    ):
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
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

        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        H = self.cfg.n_head
        in_train_grad = bool(self.training and torch.is_grad_enabled())

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)

        wb_l = self.w_beta_loop()
        if loop_bias_offset is None:
            lb_tensor = -wb_l * math.log(max(beta_compute, 1e-6))
        else:
            lb_tensor = wb_l.new_tensor(float(loop_bias_offset)) + (0.0 * wb_l if in_train_grad else 0.0)
        tau_cold_eff, tau_hot_eff, tau_bw_eff = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        b_scale = 1.0 if grad_scale is None else float(grad_scale)

        carry_bool: torch.Tensor | None = None
        if kda_carry_mask is not None:
            cm = kda_carry_mask.reshape(B).to(device=dev)
            carry_bool = (cm > 0.5) if cm.is_floating_point() else cm.to(torch.bool)
        collect_kda_carry = bool(return_kda_carry or (kda_carry_state is not None) or (kda_carry_mask is not None))

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        # 1. Multimodal frontend + 4L Prelude
        pre = self.forward_waking_prelude(
            idx, modality_id=modality_id, doc_id=doc_id, reset_mask=reset_mask,
            frame_id=frame_id, t_phys=t_phys, h_pos=h_pos, w_pos=w_pos,
            vision_patches=vision_patches, vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels, audio_seg_id=audio_seg_id,
            enable_multimodal=use_mm, record_stats=record_stats,
            kda_carry_state=kda_carry_state, carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        x_embed = pre["x_embed"]
        e_anchor = pre["e_anchor"]
        eta_l1 = pre["eta_l1"]
        doc_id = pre["doc_id"]
        modality_id = pre["modality_id"]
        ddp_zero = pre["ddp_zero"]

        if collect_kda_carry:
            self.last_kda_carry = dict(pre["kda_pre_carry"])
        else:
            self.last_kda_carry = None

        # 2. Single global SlotPyramid & L0 raw MQA cache (written by Prelude e_anchor)
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
        else:
            k_raw, v_raw = None, None

        l0_blk = self.core[0]
        assert isinstance(l0_blk, WideCoreBlock) and isinstance(l0_blk.attn, SlotPyramidAttentionV4)
        core_slot_cache = l0_blk.attn.prepare_kv_cache(
            l0_blk.pre_attn_norm(e_anchor),
            eta_tilde=eta_l1,
            doc_id=doc_id,
            modality_id=modality_id,
            enable_slot_compression=use_slot_comp,
            enable_l2_pages=use_l2_fetch,
            enable_adaptive_l2=use_adaptive_l2,
            record_stats=record_stats,
            tau_cold=tau_cold_eff,
            tau_hot=tau_hot_eff,
            precompress=True,
        )

        # 3. Dynamic-K BoundaryScanner (Route B2 on x_embed, or Route A on e_anchor) or Fixed K
        h_hat: torch.Tensor | None = None
        if self.boundary_scanner is not None and self.cfg.dynamic_k:
            scan_in = x_embed if self.cfg.boundary_route == "b2" else e_anchor
            scan_out = self.boundary_scanner(
                scan_in,
                doc_id=doc_id,
                modality_id=modality_id,
                beta_k=beta_k,
                dynamic_k=True,
                record_stats=record_stats,
                return_state=False,
            )
            c_t = scan_out["c_t"]
            g_t: torch.Tensor | None = scan_out["g_t"]
            h_hat = scan_out["h_hat"]
        else:
            if fixed_phase is not None:
                eff_phase = int(fixed_phase)
            elif in_train_grad and self.cfg.fixed_k > 1:
                eff_phase = self._phase_counter % int(self.cfg.fixed_k)
                self._phase_counter += 1
            else:
                eff_phase = 0
            c_t, _, _, _ = fp64_prefix_bucket_boundaries(
                None,
                doc_id,
                modality_id,
                k_max=self.cfg.k_max,
                dynamic_k=False,
                fixed_k=self.cfg.fixed_k,
                fixed_phase=eff_phase,
            )
            g_t = None

        layout = build_block_layout(c_t, doc_id, modality_id, self.cfg.k_max)
        n_blk = int(layout["n_blk"])
        blk_b = layout["blk_b"]
        blk_e = layout["blk_e"]
        blk_k_eff = layout["blk_k_eff"]
        blk_doc = layout["blk_doc"]
        blk_mod = layout["blk_mod"]
        in_pos_safe = layout["in_pos_safe"]
        in_valid = layout["in_valid"]
        ar_pos_safe = layout["ar_pos_safe"]
        ar_valid = layout["ar_valid"]
        ar_doc = layout["ar_doc"]
        ar_flat = layout["ar_flat"]
        tok_to_blk = layout["tok_to_blk"]

        # 4. Gather block inputs & compute WidthGate (or fixed M)
        e_in = e_anchor[blk_b.unsqueeze(1), in_pos_safe]  # [N_blk, K_max, d]
        inv_k = 1.0 / blk_k_eff.float().clamp_min(1.0)
        in_v_f = in_valid.float()
        e_bar = (e_in.float() * in_v_f.unsqueeze(-1)).sum(dim=1) * inv_k.unsqueeze(-1)  # [N_blk, d]

        width_budget_loss = e_anchor.new_zeros((), dtype=torch.float32)
        if self.width_gate is not None and self.cfg.dynamic_m:
            b_open_tok = core_slot_cache["b_open"].detach().float().mean(dim=-1)  # [B, T] in [0, 1]
            b_open_in = b_open_tok[blk_b.unsqueeze(1), in_pos_safe]
            n_l1_rate = (b_open_in * in_v_f).sum(dim=1) * inv_k
            if g_t is not None:
                g_in = g_t.detach().float()[blk_b.unsqueeze(1), in_pos_safe]
                g_bar = (g_in * in_v_f).sum(dim=1) * inv_k
                g_end = g_t.detach().float()[blk_b, blk_e]
            else:
                g_bar = inv_k.new_zeros((n_blk,))
                g_end = inv_k.new_zeros((n_blk,))
            k_ref = float(self.cfg.k_target if self.cfg.dynamic_k else self.cfg.fixed_k)
            meta_feat = torch.stack(
                [
                    torch.log(blk_k_eff.float().clamp_min(1.0) / max(k_ref, 1.0)),
                    torch.log1p(g_bar.clamp_min(0.0)),
                    torch.log1p(g_end.clamp_min(0.0)),
                    n_l1_rate,
                ],
                dim=-1,
            )  # [N_blk, 4]
            wg_out = self.width_gate(
                e_bar, meta_feat, blk_mod=blk_mod, beta_m=beta_m, b_scale=b_scale, record_stats=record_stats
            )
            m_policy = wg_out["m_policy"]
            m_act = wg_out["m_act"]
            slot_scale: torch.Tensor | None = wg_out["slot_scale"]
            width_budget_loss = wg_out["budget_loss"]
        else:
            m_policy = torch.full((n_blk,), int(self.cfg.fixed_m), dtype=torch.int64, device=dev)
            m_act = m_policy
            slot_scale = None

        # 5. TokenPacker1L -> H_0 [N_blk, M_max, d]
        h_0 = self.packer(e_in, in_valid, m_act, slot_scale=slot_scale)

        # 6. SplitLoopGate (active-slot Frobenius log1p_rel, R=0 strict identity passthrough) + Stateless Wide Core 4L
        T_comp, _, _, _ = self._budget_targets()
        step_cache = self.loop_gate.prepare_step_cache()
        loop_budget_acc = e_anchor.new_zeros((), dtype=torch.float32)
        l2_bw_real_sum = e_anchor.new_zeros((), dtype=torch.float32)

        h_final = h_0
        h_alive = h_0
        dh_alive = torch.zeros_like(h_0)
        alive_idx = torch.arange(n_blk, device=dev, dtype=torch.int64)
        blk_depth_policy = torch.zeros((n_blk,), dtype=torch.float32, device=dev)
        blk_depth_raw = torch.zeros((n_blk,), dtype=torch.float32, device=dev)
        entered_real_0_blk = torch.zeros((n_blk,), dtype=torch.bool, device=dev)

        sat_num = e_anchor.new_zeros((), dtype=torch.float32)
        ambig_num = e_anchor.new_zeros((), dtype=torch.float32)
        gate_den = e_anchor.new_zeros((), dtype=torch.float32)
        steps_run = 0
        h_loop1: torch.Tensor | None = None
        used_loop_meta = False
        cap_out: list[int] | None = [] if self._capture_cap_stats else None
        ckpt_mode_cur = self.ckpt_mode if in_train_grad else "none"

        for r in range(R_max):
            N_a = int(alive_idx.size(0))
            if N_a == 0:
                break
            m_alive = m_act[alive_idx]
            av_true = torch.ones((N_a,), dtype=torch.bool, device=dev)

            if use_core_skip:
                if r > 0:
                    used_loop_meta = True
                gr = self._block_loop_gate_round(
                    h_alive, dh_alive, m_alive, av_true,
                    r=r, lb_term=lb_tensor, t_comp=T_comp, beta_compute=beta_compute,
                    b_scale=b_scale, total_blocks=max(1, n_blk), record_stats=record_stats, step_cache=step_cache,
                )
                want = gr["want"]
                run_mask = gr["run_mask"]
                m_r = gr["m_r"]
                next_keep = gr["next_keep"]
                ht_w = float(gr["ht_w"])
                loop_budget_acc = loop_budget_acc + gr["budget_term"]
                ddp_zero = ddp_zero + (m_r.sum() * 0.0).to(dtype=e_anchor.dtype)
                with torch.no_grad():
                    s_raw = gr["s_raw"]
                    p_r_bud = gr["p_r_bud"]
                    sat_num.add_(((s_raw.detach().abs() / 4.0) > 2.0).float().sum())
                    ambig_num.add_(((p_r_bud.detach() >= 0.4) & (p_r_bud.detach() <= 0.6)).float().sum())
                    gate_den.add_(float(N_a))
                    blk_depth_policy.index_add_(0, alive_idx, want.float() * ht_w)
                    blk_depth_raw.index_add_(0, alive_idx, want.float())
                    if r == 0:
                        entered_real_0_blk = want.clone()
            else:
                ht_w = 1.0
                want = av_true
                run_mask = av_true
                m_r = av_true.float()
                next_keep = av_true
                with torch.no_grad():
                    blk_depth_policy.index_add_(0, alive_idx, av_true.float())
                    blk_depth_raw.index_add_(0, alive_idx, av_true.float())
                    if r == 0:
                        entered_real_0_blk = av_true.clone()

            run_sel = run_mask.nonzero(as_tuple=False).squeeze(-1)
            N_run = int(run_sel.size(0))
            if N_run == 0:
                break

            run_blk_idx = alive_idx[run_sel]
            h_run = h_alive[run_sel]
            dh_run = dh_alive[run_sel]
            m_run_w = m_alive[run_sel]
            mr_run = m_r[run_sel]
            act_b = blk_b[run_blk_idx]
            act_e = blk_e[run_blk_idx]

            do_ckpt = (ckpt_mode_cur == "all" and r >= 1) or (ckpt_mode_cur in ("deep3", "kda+deep3") and r >= 2)
            if do_ckpt:
                first_c = [True]

                def _core_fn(
                    hr: torch.Tensor,
                    dhr: torch.Tensor,
                    _mrw: torch.Tensor = m_run_w,
                    _ab: torch.Tensor = act_b,
                    _ae: torch.Tensor = act_e,
                    _r: int = r,
                    _ht: float = ht_w,
                    _fc: list[bool] = first_c,
                ) -> torch.Tensor:
                    rec = _fc[0] and record_stats
                    _fc[0] = False
                    return self._run_wide_core_step(
                        hr, dhr, _mrw, _ab, _ae,
                        B=B, core_slot_cache=core_slot_cache, doc_id=doc_id,
                        k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                        use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                        tau_bw_t=tau_bw_eff, raw_group_size=raw_group_size,
                        r=_r, ht_w=_ht, record_stats=rec, l2_bw_real_sum=l2_bw_real_sum,
                        cap_out=(cap_out if rec else None),
                    )

                z_run = grad_ckpt(_core_fn, h_run, dh_run, use_reentrant=False)
            else:
                z_run = self._run_wide_core_step(
                    h_run, dh_run, m_run_w, act_b, act_e,
                    B=B, core_slot_cache=core_slot_cache, doc_id=doc_id,
                    k_raw=k_raw, v_raw=v_raw, use_slot_comp=use_slot_comp,
                    use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                    tau_bw_t=tau_bw_eff, raw_group_size=raw_group_size,
                    r=r, ht_w=ht_w, record_stats=record_stats, l2_bw_real_sum=l2_bw_real_sum,
                    cap_out=cap_out,
                )

            step_delta = mr_run.view(N_run, 1, 1).to(dtype=h_run.dtype) * (z_run - h_run)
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

        if in_train_grad and record_stats and use_core_skip and n_blk > 0:
            self.loop_gate.finalize_forward_stats(
                blk_depth_policy.unsqueeze(0), modality_id=blk_mod.unsqueeze(0), record_stats=True
            )

        if record_stats and use_l2_fetch:
            with torch.no_grad():
                bth_f = float(max(1, n_blk * H))
                l0_blk.attn._last_bw_slots_per_tok.copy_(l2_bw_real_sum / bth_f)
                if in_train_grad:
                    l0_blk.attn._step_bw_slots_sum.add_(l2_bw_real_sum)
                    l0_blk.attn._step_bw_tok_cnt.add_(bth_f)

        if in_train_grad and use_core_skip and (not used_loop_meta):
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, self.loop_gate.w_loop_meta, self.loop_gate.w_loop)
        if steps_run == 0:
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, *self.core, self.w_raw_mqa, self.k_raw_norm, self.dyn_pkm)

        if self._capture_h_final:
            if h_final.requires_grad:
                h_final.retain_grad()
            self._last_h_0 = h_0.detach()
            self._last_h_final = h_final
            self._last_layout = layout
            self._last_m_act = m_act.detach()
            self._last_entered_real_0_blk = entered_real_0_blk.detach()
        if self._capture_cap_stats:
            self._last_max_expert_unions = list(cap_out or [])

        # 7. MicroCoda2L -> 1:1 exact scatter [B, T, d] -> norm_f
        x_ar_embed = x_embed[blk_b.unsqueeze(1), ar_pos_safe]  # [N_blk, K_max, d]
        out_ar = self.micro_coda(
            h_final, x_ar_embed, m_act, ar_valid, blk_doc, ar_doc, slot_scale=slot_scale
        )
        assert isinstance(out_ar, torch.Tensor)
        out_flat = x_embed.new_empty((B * T, d))
        out_flat[ar_flat[ar_valid]] = out_ar[ar_valid]
        out_h = self.norm_f(out_flat.view(B, T, d) + ddp_zero)

        # 8. Output head, exact AR CE + decoupled BoundaryScanner MSE L_ent
        scanner_ent_loss = out_h.new_zeros((), dtype=torch.float32)
        scanner_ent_r2 = out_h.new_zeros((), dtype=torch.float32)

        if targets is not None:
            ce_loss, wte_bf16 = self._compute_ce_loss(out_h, targets, grad_scale=grad_scale)
            if self.boundary_scanner is not None and h_hat is not None and (in_train_grad or record_stats):
                ell_tok = self._compute_detached_token_nll(out_h, targets, wte_bf16=wte_bf16)
                valid_txt = (modality_id == 0) & (targets >= 0) & (targets < self.cfg.vocab_size)
                scanner_ent_loss, scanner_ent_r2 = self.boundary_scanner.compute_entropy_loss(
                    h_hat, ell_tok, valid_txt
                )

            if record_stats or (not self.last_probes):
                self._record_wide_probes(
                    out_h=out_h,
                    h_final=h_final,
                    h_loop1=h_loop1,
                    steps_run=steps_run,
                    modality_id=modality_id,
                    tok_to_blk=tok_to_blk,
                    blk_k_eff=blk_k_eff,
                    m_policy=m_policy,
                    blk_depth_policy=blk_depth_policy,
                    blk_depth_raw=blk_depth_raw,
                    entered_real_0_blk=entered_real_0_blk,
                    sat_num=sat_num,
                    ambig_num=ambig_num,
                    gate_den=gate_den,
                    vis_rms=pre["vis_rms"],
                    aud_rms=pre["aud_rms"],
                    scanner_ent_loss=scanner_ent_loss,
                    scanner_ent_r2=scanner_ent_r2,
                    record_stats=record_stats,
                )

            if in_train_grad:
                budget_loss = out_h.new_zeros((), dtype=torch.float32)
                if use_core_skip:
                    budget_loss = budget_loss + loop_budget_acc / float(max(1, n_blk))
                if self.width_gate is not None and self.cfg.dynamic_m:
                    budget_loss = budget_loss + width_budget_loss
                aux_terms = (budget_loss - budget_loss.detach())
                if self.boundary_scanner is not None and h_hat is not None:
                    aux_terms = aux_terms + (scanner_ent_loss - scanner_ent_loss.detach())
                loss = ce_loss + b_scale * aux_terms
            else:
                loss = ce_loss
            return (None, loss, self.last_kda_carry) if return_kda_carry else (None, loss)

        if record_stats or (not self.last_probes):
            self._record_wide_probes(
                out_h=out_h,
                h_final=h_final,
                h_loop1=h_loop1,
                steps_run=steps_run,
                modality_id=modality_id,
                tok_to_blk=tok_to_blk,
                blk_k_eff=blk_k_eff,
                m_policy=m_policy,
                blk_depth_policy=blk_depth_policy,
                blk_depth_raw=blk_depth_raw,
                entered_real_0_blk=entered_real_0_blk,
                sat_num=sat_num,
                ambig_num=ambig_num,
                gate_den=gate_den,
                vis_rms=pre["vis_rms"],
                aud_rms=pre["aud_rms"],
                scanner_ent_loss=scanner_ent_loss,
                scanner_ent_r2=scanner_ent_r2,
                record_stats=record_stats,
            )

        if query_last_idx is not None:
            out_h = out_h[torch.arange(B, device=dev), query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        logits = self._project_logits(out_h)
        return (logits, None, self.last_kda_carry) if return_kda_carry else (logits, None)

    @torch.no_grad()
    def _record_wide_probes(
        self,
        *,
        out_h: torch.Tensor,
        h_final: torch.Tensor,
        h_loop1: torch.Tensor | None,
        steps_run: int,
        modality_id: torch.Tensor,
        tok_to_blk: torch.Tensor,
        blk_k_eff: torch.Tensor,
        m_policy: torch.Tensor,
        blk_depth_policy: torch.Tensor,
        blk_depth_raw: torch.Tensor,
        entered_real_0_blk: torch.Tensor,
        sat_num: torch.Tensor,
        ambig_num: torch.Tensor,
        gate_den: torch.Tensor,
        vis_rms: torch.Tensor,
        aud_rms: torch.Tensor,
        scanner_ent_loss: torch.Tensor,
        scanner_ent_r2: torch.Tensor,
        record_stats: bool,
    ) -> None:
        dev = out_h.device
        B, T = modality_id.shape
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()

        # Map block metrics to token resolution [B, T] for exact token-weighted modality stats
        tok_act = entered_real_0_blk[tok_to_blk].float()
        tok_depth = blk_depth_policy[tok_to_blk].float()
        tok_k = blk_k_eff[tok_to_blk].float()
        tok_m = m_policy[tok_to_blk].float()

        core_rate_all = tok_act.mean() if tok_act.numel() > 0 else tok_act.new_zeros(())
        depth_mean_all = tok_depth.mean() if tok_depth.numel() > 0 else tok_depth.new_zeros(())

        rate_per_mod: list[torch.Tensor] = []
        r0_per_mod: list[torch.Tensor] = []
        depth_per_mod: list[torch.Tensor] = []
        mean_k_mod: list[torch.Tensor] = []
        mean_m_mod: list[torch.Tensor] = []
        std_k_text = tok_k.new_zeros(())
        std_m_text = tok_m.new_zeros(())

        for m_idx in range(3):
            m_sel = (modality_id == m_idx)
            m_f = m_sel.float()
            denom = m_f.sum()
            num_a = (tok_act * m_f).sum()
            num_d = (tok_depth * m_f).sum()
            if record_stats:
                self._last_core_active_num[m_idx].copy_(num_a)
                self._last_core_active_den[m_idx].copy_(denom)
                self._last_loop_depth_num[m_idx].copy_(num_d)
                self._last_loop_depth_den[m_idx].copy_(denom)
            has_m = denom > 0.0
            r_m = torch.where(has_m, num_a / denom.clamp_min(1.0), tok_act.new_full((), -1.0))
            rate_per_mod.append(r_m)
            r0_per_mod.append(torch.where(has_m, (1.0 - r_m).clamp(0.0, 1.0), tok_act.new_full((), -1.0)))
            depth_per_mod.append(torch.where(has_m, num_d / denom.clamp_min(1.0), tok_depth.new_full((), -1.0)))

            mk = torch.where(has_m, (tok_k * m_f).sum() / denom.clamp_min(1.0), tok_k.new_full((), -1.0))
            mm = torch.where(has_m, (tok_m * m_f).sum() / denom.clamp_min(1.0), tok_m.new_full((), -1.0))
            mean_k_mod.append(mk)
            mean_m_mod.append(mm)
            if m_idx == 0:
                vk = ((tok_k - mk) ** 2 * m_f).sum() / denom.clamp_min(1.0)
                vm = ((tok_m - mm) ** 2 * m_f).sum() / denom.clamp_min(1.0)
                std_k_text = torch.where(has_m, vk.clamp_min(0.0).sqrt(), tok_k.new_zeros(()))
                std_m_text = torch.where(has_m, vm.clamp_min(0.0).sqrt(), tok_m.new_zeros(()))

        if T >= 2:
            va_bdy = (modality_id[:, :-1] != 0) & (modality_id[:, 1:] == 0)
            b_den = va_bdy.float().sum()
            b_num = (tok_act[:, 1:] * va_bdy.float()).sum()
        else:
            b_den = tok_act.new_zeros(())
            b_num = tok_act.new_zeros(())
        if record_stats:
            self._last_va_to_text_num.copy_(b_num)
            self._last_va_to_text_den.copy_(b_den)
        va_bdy_rate = torch.where(b_den > 0.0, b_num / b_den.clamp_min(1.0), tok_act.new_full((), -1.0))

        sat_frac = sat_num / gate_den.clamp_min(1.0)
        ambig_frac = ambig_num / gate_den.clamp_min(1.0)
        if record_stats:
            self._last_loop_gate_sat_frac.copy_(sat_frac)
            self._last_loop_gate_ambig_frac.copy_(ambig_frac)

        depth_int = blk_depth_raw.clamp(0.0, 8.0).round().to(torch.int64).reshape(-1)
        loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
        if depth_int.numel() > 0:
            loop_depth_hist.scatter_add_(0, depth_int, torch.ones(depth_int.numel(), dtype=torch.float32, device=dev))
            loop_depth_hist.div_(float(depth_int.numel()))

        if steps_run >= 2 and h_loop1 is not None and h_loop1.numel() > 0:
            loop_rel_diff = (h_final.detach().float() - h_loop1.float()).norm() / (h_loop1.float().norm() + 1e-6)
        else:
            loop_rel_diff = out_h.new_zeros((), dtype=torch.float32)

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        head_rates = torch.stack([sm._last_head_hard_rates for sm in self._slot_modules])
        zero_f = out_h.new_zeros((), dtype=torch.float32)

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
            "mean_k_text": mean_k_mod[0],
            "mean_k_vis": mean_k_mod[1],
            "mean_k_aud": mean_k_mod[2],
            "std_k_text": std_k_text,
            "mean_m_text": mean_m_mod[0],
            "mean_m_vis": mean_m_mod[1],
            "mean_m_aud": mean_m_mod[2],
            "std_m_text": std_m_text,
            "va_to_text_boundary_active_rate": va_bdy_rate,
            "scanner_ent_r2": scanner_ent_r2.detach().clone(),
            "boundary_scanner_loss": scanner_ent_loss.detach().clone(),
            "tau_k": (
                self.boundary_scanner.tau_k.detach().clone()
                if self.boundary_scanner is not None
                else out_h.new_full((), float(self.cfg.fixed_k), dtype=torch.float32)
            ),
            "width_gate_lambda": (
                self.width_gate.lambda_m.detach().clone()
                if self.width_gate is not None
                else zero_f.clone()
            ),
            "b_ctrl_width": (
                self.width_gate.b_ctrl_m.detach().clone()
                if self.width_gate is not None
                else zero_f.clone()
            ),
            "width_gate_tanh_saturation_frac": (
                self.width_gate._last_sat_frac.detach().clone()
                if self.width_gate is not None
                else zero_f.clone()
            ),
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

    # ----- Streaming prefill + step_decode (100% bit-exact, arbitrary prompt length) -----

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
        beta_k: float = 1.0,
        beta_m: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, SymPackerWideCoreV5State]:
        """Streaming prefill supporting arbitrary non-divisible prompt lengths and cached 2L concept KV."""
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        n_pre = len(self.prelude)

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)

        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * math.log(max(beta_compute, 1e-6))).item())
        lb_t = self.loop_gate.b_ctrl_loop.new_tensor(lb_f)
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        tau_hot_f = float(tau_hot_t.item())
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        state = SymPackerWideCoreV5State.empty(self.cfg, B, device=dev, dtype=self.compute_dtype)
        state.pyramid[0].adaptive_pages = bool(use_l2_fetch and use_adaptive_l2)
        if T == 0:
            return torch.empty((B, 0, self.cfg.vocab_size), dtype=self.compute_dtype, device=dev), state

        if modality_id is None:
            modality_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
        if doc_id is None:
            if self.cfg.bos_id is not None:
                doc_id = (idx == self.cfg.bos_id).to(torch.int32).cumsum(dim=1)
            else:
                doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
        else:
            doc_id = doc_id.to(device=dev, dtype=torch.int32)
        if t_phys is None:
            t_phys = torch.zeros((B, T), dtype=torch.float32, device=dev)
        else:
            t_phys = t_phys.to(device=dev, dtype=torch.float32)

        reset_mask = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), doc_id[:, 1:] != doc_id[:, :-1]], dim=1)
        same_doc_full = ~reset_mask
        dt_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.float32, device=dev), (t_phys[:, 1:] - t_phys[:, :-1]).clamp_min(0.0)], dim=1
        )
        dt_full = torch.where(same_doc_full, dt_full, torch.zeros_like(dt_full))

        x_embed, _, _, _, _ = self._embed_multimodal(idx, modality_id=modality_id, use_mm=False)

        # 1. Causal boundary detection over [0 .. T-1]
        if self.boundary_scanner is not None and self.cfg.dynamic_k:
            if self.cfg.boundary_route == "a":
                e_all, _, _, _ = self._run_prelude_on_embeddings(
                    x_embed, reset_mask=reset_mask, dt_full=dt_full, record_stats=False
                )
                scan_in = e_all
            else:
                scan_in = x_embed
            scan_out = self.boundary_scanner(
                scan_in, doc_id=doc_id, modality_id=modality_id,
                beta_k=beta_k, dynamic_k=True, record_stats=False, return_state=True,
            )
            c_t = scan_out["c_t"]
            g_t: torch.Tensor | None = scan_out["g_t"]
            state.scanner_state = scan_out["state"]
        else:
            c_t, _, s_t, q_t = fp64_prefix_bucket_boundaries(
                None, doc_id, modality_id,
                k_max=self.cfg.k_max, dynamic_k=False, fixed_k=self.cfg.fixed_k, fixed_phase=0,
            )
            g_t = None
            state.fixed_s_run.copy_(s_t[:, -1])
            state.fixed_q_prev.copy_(q_t[:, -1])
            state.fixed_last_doc.copy_(doc_id[:, -1])
            state.fixed_last_mod.copy_(modality_id[:, -1].to(torch.int32))
            state.fixed_has_any.fill_(True)

        # 2. Per-row exact prefill: ingest Prelude & SlotPyramid strictly up to e_last[bi]
        #    and buffer trailing unclosed tokens [e_last[bi]+1 .. T-1] in state.pending[bi]!
        out_logits_rows: list[torch.Tensor] = []
        l0_blk = self.core[0]
        assert isinstance(l0_blk, WideCoreBlock) and isinstance(l0_blk.attn, SlotPyramidAttentionV4)

        for bi in range(B):
            c_row = c_t[bi : bi + 1]                                  # [1, T]
            e_last = int(c_row[0].nonzero(as_tuple=False)[-1].item())  # guaranteed >= 0 since c_0 == True
            T_closed = e_last + 1

            e_row, eta_row, pre_st_row, _ = self._run_prelude_on_embeddings(
                x_embed[bi : bi + 1, :T_closed],
                reset_mask=reset_mask[bi : bi + 1, :T_closed],
                dt_full=dt_full[bi : bi + 1, :T_closed],
                record_stats=False,
                capture_kda_states=True,
            )
            for pi, (st_p, cst_p) in enumerate(pre_st_row[:n_pre]):
                if st_p is not None:
                    state.prelude_kda_states[pi][bi : bi + 1].copy_(st_p)
                if cst_p is not None:
                    state.prelude_dwconv_buf[pi][bi : bi + 1].copy_(cst_p)

            if use_raw_exp:
                raw_kv = _run_bf16_linear(self.w_raw_mqa, e_row)
                d_half = self.cfg.d_raw // 2
                kr_row = self.k_raw_norm(raw_kv[..., :d_half])
                vr_row = raw_kv[..., d_half:]
                state.k_raw_pool[bi] = kr_row.clone()
                state.v_raw_pool[bi] = vr_row.clone()
            else:
                kr_row, vr_row = None, None
            doc_closed = doc_id[bi : bi + 1, :T_closed]
            mod_closed = modality_id[bi : bi + 1, :T_closed]
            state.doc_id_pool[bi] = doc_closed.clone()

            # Prepare SlotPyramid cache over [0 .. e_last] and ingest into streaming pyramid[0] for row bi
            slot_cache_row = l0_blk.attn.prepare_kv_cache(
                l0_blk.pre_attn_norm(e_row),
                eta_tilde=eta_row,
                doc_id=doc_closed,
                modality_id=mod_closed,
                enable_slot_compression=use_slot_comp,
                enable_l2_pages=use_l2_fetch,
                enable_adaptive_l2=use_adaptive_l2,
                record_stats=False,
                tau_cold=tau_cold_t,
                tau_hot=tau_hot_t,
                precompress=True,
            )
            # Ingest row bi into state.pyramid[0]
            pyr_single = SlotPyramidState.empty(
                1, self.cfg.n_head, self.cfg.head_dim, self.cfg.l2_page_size, dev,
                adaptive_pages=bool(use_l2_fetch and use_adaptive_l2),
                page_min_slots=self.cfg.l2_page_min_slots,
                page_max_slots=self.cfg.l2_page_max_slots,
            )
            pyr_single.ingest_tokens(
                slot_cache_row["k"], slot_cache_row["v"], slot_cache_row["b_open"], slot_cache_row["w_eff"],
                doc_closed, torch.zeros((1,), dtype=torch.int64, device=dev),
                sigma_slot=l0_blk.attn.sigma_slot(),
                tau_hot=(tau_hot_f if pyr_single.adaptive_pages else None),
            )
            state.pyramid[0].heads[bi] = pyr_single.heads[0]
            state.pyramid[0].last_doc_id[bi] = doc_closed[0, -1]
            state.pyramid[0].last_mod_id[bi] = mod_closed[0, -1].to(torch.int32)
            state.pyramid[0].has_any_token[bi] = True

            # Build block layout over full [0 .. T-1] for row bi (all blk_e <= e_last!)
            layout_row = build_block_layout(c_row, doc_id[bi : bi + 1], modality_id[bi : bi + 1], self.cfg.k_max)
            n_blk_r = int(layout_row["n_blk"])
            blk_e_r = layout_row["blk_e"]
            blk_k_r = layout_row["blk_k_eff"]
            in_pos_r = layout_row["in_pos_safe"]
            in_val_r = layout_row["in_valid"]

            e_in_r = e_row[0, in_pos_r]  # [n_blk_r, K_max, d]
            inv_k_r = 1.0 / blk_k_r.float().clamp_min(1.0)
            in_vf_r = in_val_r.float()
            e_bar_r = (e_in_r.float() * in_vf_r.unsqueeze(-1)).sum(dim=1) * inv_k_r.unsqueeze(-1)

            if self.width_gate is not None and self.cfg.dynamic_m:
                b_open_tok_r = slot_cache_row["b_open"][0].detach().float().mean(dim=-1)  # [T_closed]
                n_l1_r = (b_open_tok_r[in_pos_r] * in_vf_r).sum(dim=1) * inv_k_r
                if g_t is not None:
                    g_row = g_t[bi].detach().float()
                    g_bar_r = (g_row[in_pos_r] * in_vf_r).sum(dim=1) * inv_k_r
                    g_end_r = g_row[blk_e_r]
                else:
                    g_bar_r = inv_k_r.new_zeros((n_blk_r,))
                    g_end_r = inv_k_r.new_zeros((n_blk_r,))
                k_ref = float(self.cfg.k_target if self.cfg.dynamic_k else self.cfg.fixed_k)
                meta_r = torch.stack(
                    [
                        torch.log(blk_k_r.float().clamp_min(1.0) / max(k_ref, 1.0)),
                        torch.log1p(g_bar_r.clamp_min(0.0)),
                        torch.log1p(g_end_r.clamp_min(0.0)),
                        n_l1_r,
                    ],
                    dim=-1,
                )
                m_act_r = self.width_gate(e_bar_r, meta_r, beta_m=beta_m, record_stats=False)["m_act"]
            else:
                m_act_r = torch.full((n_blk_r,), int(self.cfg.fixed_m), dtype=torch.int64, device=dev)

            h0_r = self.packer(e_in_r, in_val_r, m_act_r)

            # Run Stateless Wide Core over closed blocks of row bi
            h_fin_r = h0_r
            h_al_r = h0_r
            dh_al_r = torch.zeros_like(h0_r)
            al_idx_r = torch.arange(n_blk_r, device=dev, dtype=torch.int64)
            step_cache = self.loop_gate.prepare_step_cache()
            T_comp, _, _, _ = self._budget_targets()
            dummy_bw = e_row.new_zeros((), dtype=torch.float32)

            for r in range(R_max):
                if int(al_idx_r.size(0)) == 0:
                    break
                m_al_r = m_act_r[al_idx_r]
                av_r = torch.ones((int(al_idx_r.size(0)),), dtype=torch.bool, device=dev)
                if use_core_skip:
                    want_r = self._block_loop_gate_round(
                        h_al_r, dh_al_r, m_al_r, av_r,
                        r=r, lb_term=lb_t, t_comp=T_comp, beta_compute=beta_compute,
                        b_scale=1.0, total_blocks=n_blk_r, record_stats=False, step_cache=step_cache,
                    )["want"]
                else:
                    want_r = av_r
                sel_r = want_r.nonzero(as_tuple=False).squeeze(-1)
                if int(sel_r.size(0)) == 0:
                    break
                run_blk_r = al_idx_r[sel_r]
                h_run_r = h_al_r[sel_r]
                dh_run_r = dh_al_r[sel_r]
                z_run_r = self._run_wide_core_step(
                    h_run_r, dh_run_r, m_al_r[sel_r],
                    torch.zeros_like(run_blk_r), blk_e_r[run_blk_r],
                    B=1, core_slot_cache=slot_cache_row, doc_id=doc_closed,
                    k_raw=kr_row, v_raw=vr_row, use_slot_comp=use_slot_comp,
                    use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
                    tau_bw_t=tau_bw_t, raw_group_size=self.raw_group_size,
                    r=r, ht_w=1.0, record_stats=False, l2_bw_real_sum=dummy_bw,
                )
                delta_r = z_run_r - h_run_r
                h_fin_r = h_fin_r.index_add(0, run_blk_r, delta_r)
                al_idx_r = run_blk_r
                h_al_r = h_run_r + delta_r
                dh_al_r = delta_r

            # Run MicroCoda2L over [0 .. T-1] and capture exact 2L concept+AR cache of the last block!
            x_ar_r = x_embed[bi : bi + 1][0, layout_row["ar_pos_safe"]]
            out_ar_r, cache_last = self.micro_coda(
                h_fin_r, x_ar_r, m_act_r,
                layout_row["ar_valid"], layout_row["blk_doc"], layout_row["ar_doc"],
                return_last_cache_row=(n_blk_r - 1),
            )
            state.micro_coda_caches[bi] = cache_last
            out_flat_r = x_embed.new_empty((T, d))
            out_flat_r[layout_row["ar_flat"][layout_row["ar_valid"]]] = out_ar_r[layout_row["ar_valid"]]
            out_logits_rows.append(self._project_logits(self.norm_f(out_flat_r.unsqueeze(0))))

            # Store trailing unclosed tokens [e_last + 1 .. T - 1] in state.pending[bi]
            pend = state.pending[bi]
            pend.clear()
            for t_u in range(e_last + 1, T):
                pend.x_embeds.append(x_embed[bi : bi + 1, t_u : t_u + 1].detach().clone())
                pend.g_vals.append(float(g_t[bi, t_u].item()) if g_t is not None else 0.0)
                pend.doc_ids.append(int(doc_id[bi, t_u].item()))
                pend.mod_ids.append(int(modality_id[bi, t_u].item()))
                pend.reset_flags.append(bool(reset_mask[bi, t_u].item()))
                pend.dt_vals.append(float(dt_full[bi, t_u].item()))
                pend.pos_vals.append(t_u)

            cur_d = int(doc_id[bi, -1].item())
            same_end = (doc_id[bi] == cur_d).nonzero(as_tuple=False)
            state.doc_start_pos[bi] = int(same_end[0].item()) if same_end.numel() > 0 else (T - 1)

        state.pos.fill_(T)
        state.last_doc_id.copy_(doc_id[:, -1])
        state.last_t_phys.copy_(t_phys[:, -1])
        return torch.cat(out_logits_rows, dim=0), state

    @torch.no_grad()
    def step_decode(
        self,
        next_tok: torch.Tensor,
        state: SymPackerWideCoreV5State,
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
        beta_k: float = 1.0,
        beta_m: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, SymPackerWideCoreV5State]:
        """T=1 incremental streaming decode reusing cached 2L concept KV; flushes Prelude/Packer/Core ONLY on causal close `c_t == True`."""
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if next_tok.ndim == 1:
            next_tok = next_tok.unsqueeze(1)
        B, T1 = next_tok.shape
        if T1 != 1:
            raise ValueError(f"step_decode expects T=1, got {tuple(next_tok.shape)}")
        dev = next_tok.device
        n_pre = len(self.prelude)

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        if enable_adaptive_l2_pages is not None:
            state.pyramid[0].adaptive_pages = bool(use_l2_fetch and enable_adaptive_l2_pages)

        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * math.log(max(beta_compute, 1e-6))).item())
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        tau_cold_f, tau_hot_f, tau_bw_f = float(tau_cold_t.item()), float(tau_hot_t.item()), float(tau_bw_t.item())
        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        pos_cur = state.pos.clone()
        has_prev = pos_cur > 0
        if doc_id is None:
            is_bos = (
                (next_tok[:, 0] == self.cfg.bos_id)
                if self.cfg.bos_id is not None
                else torch.zeros((B,), dtype=torch.bool, device=dev)
            )
            doc_cur = torch.where(has_prev, state.last_doc_id + is_bos.to(torch.int32), is_bos.to(torch.int32))
        else:
            doc_cur = doc_id.reshape(B).to(device=dev, dtype=torch.int32)
        doc_step = doc_cur.unsqueeze(1)
        mod_step = (
            torch.zeros((B, 1), dtype=torch.int32, device=dev)
            if modality_id is None
            else modality_id.reshape(B, 1).to(device=dev, dtype=torch.int32)
        )
        is_new_doc = (~has_prev) | (doc_cur != state.last_doc_id)
        tp_cur = torch.zeros((B,), dtype=torch.float32, device=dev) if t_phys is None else t_phys.reshape(B).to(device=dev, dtype=torch.float32)
        dt_cur = torch.where(is_new_doc, torch.zeros_like(tp_cur), (tp_cur - state.last_t_phys).clamp_min(0.0))

        # 1. Embed current token
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x_embed_t = self.text_norm(F.embedding(next_tok, wte_cached))
        else:
            x_embed_t = self.text_norm(self.wte(next_tok).to(dtype=self.compute_dtype))

        # 2. Causal boundary step (Route B2 scanner or fixed FP64 integrator)
        if self.boundary_scanner is not None and self.cfg.dynamic_k:
            assert state.scanner_state is not None
            scan_out = self.boundary_scanner.step(
                x_embed_t, state.scanner_state,
                doc_id=doc_step, modality_id=mod_step, beta_k=beta_k, dynamic_k=True,
            )
            c_step = scan_out["c_t"]  # [B, 1] bool
            g_step: torch.Tensor | None = scan_out["g_t"]
            state.scanner_state = scan_out["state"]
        else:
            has_p = bool(state.fixed_has_any.any().item())
            c_step, _, s_st, q_st = fp64_prefix_bucket_boundaries(
                None, doc_step, mod_step,
                k_max=self.cfg.k_max, dynamic_k=False, fixed_k=self.cfg.fixed_k, fixed_phase=0,
                prev_doc_id=(state.fixed_last_doc if has_p else None),
                prev_mod_id=(state.fixed_last_mod if has_p else None),
                init_s_run=(state.fixed_s_run if has_p else None),
                init_q_prev=(state.fixed_q_prev if has_p else None),
            )
            g_step = None
            state.fixed_s_run.copy_(s_st[:, -1])
            state.fixed_q_prev.copy_(q_st[:, -1])
            state.fixed_last_doc.copy_(doc_cur)
            state.fixed_last_mod.copy_(mod_step[:, 0])
            state.fixed_has_any.fill_(True)

        state.doc_start_pos.copy_(torch.where(is_new_doc, pos_cur, state.doc_start_pos))

        l0_blk = self.core[0]
        assert isinstance(l0_blk, WideCoreBlock) and isinstance(l0_blk.attn, SlotPyramidAttentionV4)
        out_logits_rows: list[torch.Tensor] = []

        for bi in range(B):
            pend = state.pending[bi]
            pend.x_embeds.append(x_embed_t[bi : bi + 1].detach().clone())
            pend.g_vals.append(float(g_step[bi, 0].item()) if g_step is not None else 0.0)
            pend.doc_ids.append(int(doc_cur[bi].item()))
            pend.mod_ids.append(int(mod_step[bi, 0].item()))
            pend.reset_flags.append(bool(is_new_doc[bi].item()))
            pend.dt_vals.append(float(dt_cur[bi].item()))
            pend.pos_vals.append(int(pos_cur[bi].item()))

            if bool(c_step[bi, 0].item()):
                # Block closed at pos_cur[bi]! Flush pending [e_prev+1 .. pos_cur] in batch through Prelude -> Pyramid -> Packer -> Core!
                K_ch = len(pend)
                x_ch = torch.cat(pend.x_embeds, dim=1)  # [1, K_ch, d]
                rst_ch = torch.tensor([pend.reset_flags], dtype=torch.bool, device=dev)
                dt_ch = torch.tensor([pend.dt_vals], dtype=torch.float32, device=dev)

                init_s_bi = [state.prelude_kda_states[pi][bi : bi + 1] for pi in range(n_pre)]
                init_dw_bi = [state.prelude_dwconv_buf[pi][bi : bi + 1] for pi in range(n_pre)]
                e_ch, eta_ch, pre_st_bi, _ = self._run_prelude_on_embeddings(
                    x_ch, reset_mask=rst_ch, dt_full=dt_ch,
                    record_stats=False, capture_kda_states=True,
                    init_kda_states=init_s_bi, init_dwconv_buf=init_dw_bi,
                )
                for pi, (st_p, cst_p) in enumerate(pre_st_bi[:n_pre]):
                    if st_p is not None:
                        state.prelude_kda_states[pi][bi : bi + 1].copy_(st_p)
                    if cst_p is not None:
                        state.prelude_dwconv_buf[pi][bi : bi + 1].copy_(cst_p)

                doc_ch = torch.tensor([pend.doc_ids], dtype=torch.int32, device=dev)
                mod_ch = torch.tensor([pend.mod_ids], dtype=torch.int32, device=dev)
                if use_raw_exp:
                    raw_kv = _run_bf16_linear(self.w_raw_mqa, e_ch)
                    d_half = self.cfg.d_raw // 2
                    kr_ch = self.k_raw_norm(raw_kv[..., :d_half])
                    vr_ch = raw_kv[..., d_half:]
                    state.k_raw_pool[bi] = kr_ch if state.k_raw_pool[bi] is None else torch.cat([state.k_raw_pool[bi], kr_ch], dim=1)
                    state.v_raw_pool[bi] = vr_ch if state.v_raw_pool[bi] is None else torch.cat([state.v_raw_pool[bi], vr_ch], dim=1)
                state.doc_id_pool[bi] = doc_ch if state.doc_id_pool[bi] is None else torch.cat([state.doc_id_pool[bi], doc_ch], dim=1)

                # Single-row pyramid view for row bi
                pyr_bi = SlotPyramidState(
                    n_batch=1,
                    n_head=state.pyramid[0].n_head,
                    head_dim=state.pyramid[0].head_dim,
                    page_size=state.pyramid[0].page_size,
                    last_doc_id=state.pyramid[0].last_doc_id[bi : bi + 1],
                    last_mod_id=state.pyramid[0].last_mod_id[bi : bi + 1],
                    has_any_token=state.pyramid[0].has_any_token[bi : bi + 1],
                    heads=[state.pyramid[0].heads[bi]],
                    adaptive_pages=state.pyramid[0].adaptive_pages,
                    page_min_slots=state.pyramid[0].page_min_slots,
                    page_max_slots=state.pyramid[0].page_max_slots,
                )
                # Ingest each token of the chunk and track exact L1 slot opens for WidthGate metadata!
                b_open_rates: list[float] = []
                H_n = self.cfg.n_head
                for j_tok in range(K_ch):
                    cnt_before = [
                        len(pyr_bi.heads[0][h_i].slot_k) + (1 if pyr_bi.heads[0][h_i].has_open else 0)
                        for h_i in range(H_n)
                    ]
                    l0_blk.attn.ingest_step(
                        pyr_bi,
                        l0_blk.pre_attn_norm(e_ch[:, j_tok : j_tok + 1]),
                        eta_ch[:, j_tok : j_tok + 1],
                        doc_ch[:, j_tok : j_tok + 1],
                        mod_ch[:, j_tok : j_tok + 1],
                        torch.tensor([pend.pos_vals[j_tok]], dtype=torch.int64, device=dev),
                        enable_slot_compression=use_slot_comp,
                        tau_cold=tau_cold_f,
                        tau_hot=(tau_hot_f if pyr_bi.adaptive_pages else None),
                    )
                    cnt_after = [
                        len(pyr_bi.heads[0][h_i].slot_k) + (1 if pyr_bi.heads[0][h_i].has_open else 0)
                        for h_i in range(H_n)
                    ]
                    opened = sum(1 for a, b_c in zip(cnt_after, cnt_before) if a > b_c)
                    b_open_rates.append(float(opened) / float(H_n))

                # Build relative-to-end [1, K_max, d] input (offset 0 = e_ch[:, -1]) masked to same doc & mod
                km = self.cfg.k_max
                end_doc = pend.doc_ids[-1]
                end_mod = pend.mod_ids[-1]
                e_in_bi = e_ch.new_zeros((1, km, self.cfg.n_embd))
                in_val_bi = torch.zeros((1, km), dtype=torch.bool, device=dev)
                valid_g: list[float] = []
                valid_bopen: list[float] = []
                for off in range(min(K_ch, km)):
                    src_j = K_ch - 1 - off
                    if pend.doc_ids[src_j] == end_doc and pend.mod_ids[src_j] == end_mod:
                        e_in_bi[0, off] = e_ch[0, src_j]
                        in_val_bi[0, off] = True
                        valid_g.append(pend.g_vals[src_j])
                        valid_bopen.append(b_open_rates[src_j])

                k_eff_bi = max(1, len(valid_g))
                e_bar_bi = (e_in_bi.float() * in_val_bi.float().unsqueeze(-1)).sum(dim=1) / float(k_eff_bi)
                if self.width_gate is not None and self.cfg.dynamic_m:
                    g_bar_bi = sum(valid_g) / float(k_eff_bi)
                    g_end_bi = valid_g[0]
                    n_l1_bi = sum(valid_bopen) / float(k_eff_bi)
                    k_ref = float(self.cfg.k_target if self.cfg.dynamic_k else self.cfg.fixed_k)
                    meta_bi = torch.tensor(
                        [[math.log(float(k_eff_bi) / max(k_ref, 1.0)), math.log1p(max(0.0, g_bar_bi)), math.log1p(max(0.0, g_end_bi)), n_l1_bi]],
                        dtype=torch.float32,
                        device=dev,
                    )
                    m_act_bi = self.width_gate(e_bar_bi, meta_bi, beta_m=beta_m, record_stats=False)["m_act"]
                else:
                    m_act_bi = torch.full((1,), int(self.cfg.fixed_m), dtype=torch.int64, device=dev)

                h0_bi = self.packer(e_in_bi, in_val_bi, m_act_bi)
                h_fin_bi = self._run_wide_core_single_block_stream(
                    h0_bi, m_act_bi,
                    pyr=pyr_bi,
                    doc_cur=doc_cur[bi : bi + 1],
                    pos_cur=pos_cur[bi : bi + 1],
                    doc_start_pos=state.doc_start_pos[bi : bi + 1],
                    k_raw_pool=state.k_raw_pool[bi],
                    v_raw_pool=state.v_raw_pool[bi],
                    doc_id_pool=state.doc_id_pool[bi],
                    use_core_skip=use_core_skip,
                    use_raw_exp=use_raw_exp,
                    use_l2_fetch=use_l2_fetch,
                    R_max=R_max,
                    beta_compute=beta_compute,
                    lb_f=lb_f,
                    tau_bw_f=tau_bw_f,
                )
                state.micro_coda_caches[bi] = self.micro_coda.init_block_cache(
                    h_fin_bi, m_act_bi, doc_cur[bi : bi + 1]
                )
                pend.clear()

            cache_bi = state.micro_coda_caches[bi]
            assert cache_bi is not None, "step_decode called before any block was initialized (call prefill first or start at t=0)"
            y_bi, cache_bi = self.micro_coda.step(x_embed_t[bi : bi + 1], cache_bi, doc_cur[bi : bi + 1])
            state.micro_coda_caches[bi] = cache_bi
            out_logits_rows.append(self._project_logits(self.norm_f(y_bi)))

        state.pos.add_(1)
        state.last_doc_id.copy_(doc_cur)
        state.last_t_phys.copy_(tp_cur)
        return torch.cat(out_logits_rows, dim=0), state


# ---------------------------------------------------------------------------
# 6. Factory builder & registry verification
# ---------------------------------------------------------------------------

def build_loop_omni_v5_model(
    model_cfg: Any,
    compute_dtype: torch.dtype | None = None,
) -> StatelessCoreV5Model | SymPackerWideCoreV5Model:
    """Build and initialize a Loop-Omni v0.5.0 model (`stateless_core` or `sym_packer_wide_core`)."""
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")

    raw = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V5_PARAMS.items()
    }
    extra: dict[str, Any] = {}
    if hasattr(model_cfg, "get_arch_config") and callable(model_cfg.get_arch_config):
        sub = model_cfg.get_arch_config("loop_omni_v5")
        if isinstance(sub, dict):
            extra = sub
    if not extra:
        sub_attr = getattr(model_cfg, "loop_omni_v5", None)
        if isinstance(sub_attr, dict):
            extra = sub_attr
    raw.update(extra)

    valid_names = {f.name for f in fields(LoopOmniV5Config)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    cfg = LoopOmniV5Config(
        sequence_len=int(model_cfg.sequence_len),
        vocab_size=int(model_cfg.vocab_size),
        n_embd=int(model_cfg.n_embd),
        n_head=int(model_cfg.n_head),
        head_dim=int(model_cfg.head_dim),
        **filtered,
    )
    if cfg.variant == "stateless_core":
        model: StatelessCoreV5Model | SymPackerWideCoreV5Model = StatelessCoreV5Model(
            cfg, compute_dtype=compute_dtype
        )
    elif cfg.variant == "sym_packer_wide_core":
        model = SymPackerWideCoreV5Model(cfg, compute_dtype=compute_dtype)
    else:
        raise ValueError(f"Unsupported Loop-Omni v0.5.0 variant={cfg.variant!r}")
    model.init_weights()
    return model


if V5_MODEL_SPEC.name not in MODEL_REGISTRY:
    register_model(V5_MODEL_SPEC)


__all__ = [
    "DEFAULT_LOOP_OMNI_V5_PARAMS",
    "LOOP_OMNI_V5_VERSION",
    "LoopOmniV5Config",
    "StatelessCoreBlock",
    "StatelessCoreV5Model",
    "StatelessCoreV5State",
    "StatelessSwiGLUMixer",
    "SymPackerWideCoreV5Model",
    "SymPackerWideCoreV5State",
    "V5_MODEL_SPEC",
    "V5_OPTIM_POLICY",
    "WideCoreBlock",
    "WideIntraBlockMHA",
    "build_loop_omni_v5_model",
]
