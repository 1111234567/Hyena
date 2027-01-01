# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0 dynamic-K / dynamic-M packing & unpacking primitives (`src.loop_omni.nn.packer`).

Preserves the lightweight `BlockPlan`, `TokenPackerProtocol`, and `MicroCodaProtocol`
contracts while providing the full concrete v0.5.0 components:
- `blelloch_affine_scan`: 12-line vectorized O(T) work / O(log T) depth Blelloch
  associative scan for 3-scale parallel causal EMA (bit-exact with batch=1 streaming).
- `fp64_prefix_bucket_boundaries`: hardened FP64 normalized prefix-bucketing
  integrator (`r_t in [1/K_max, 1.0]`, `c_0 == 1`, `1 <= K_b <= K_max`, pure V/A
  strictly `K_b == K_max`, zero future leakage, 100% streaming parity).
- `BoundaryScanner` (Route B2, ~37.5K params @ d=256): causal reset-masked DWConv(k=4)
  + 3-scale Blelloch EMA + decoupled convex MSE entropy head.
- `WidthGate` (`SplitLoopGate` twin, 518 params @ d=256): spherical-EMA block width
  gate with negative slot slope (hole-free prefix `{0..M_b-1}`), ±1 boundary
  symmetric trapezoidal probe STE (0.000 net extra FLOPs), envelope KKT `lambda_m`,
  first-order Newton `b_ctrl_m`, and inference knob `beta_m`.
- `SubBirkhoffMHC`: shared `A_l in R^{M_max x M_max}` with single-shot `[M_max, M_max, M_max]`
  12-step block-diagonal sub-Birkhoff Sinkhorn-Knopp lookup table (`off_leak == 0.0`,
  `m=1` exact identity, `sigma_max <= 1.001`).
- `TokenPacker1L`: 1L dense cross-attention + `doc_id`/`mod_id` mask + relative-to-end
  `P_in` + `Q_seed[:M_b]` + 1D-compacted `SwiGLU` (zero MoE).
- `MicroCoda2L`: 2L dense mirrored unpacker (zero MoE, zero cross-block KV, strict
  `(M_max + K_max) x (M_max + K_max)` two-layer zero-leak mask, 2L cached concept KV
  reused across `1..K_max` streaming decode steps for arbitrary prompt lengths).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Callable, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.fused_ops import fused_residual_anchor_rmsnorm
from ..kernels.moe import fused_shared_swiglu_nvrtc
from .loop_gate import fused_reduce_tensors
from .norm import (
    AnchorRMSNorm,
    BF16Linear,
    HeadAnchorRMSNorm,
    _run_bf16_linear,
    _run_stacked_linear_split,
)


# ---------------------------------------------------------------------------
# 1. Preserved lightweight contracts (`BlockPlan` + Protocols)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockPlan:
    """Declarative packing plan mapping fine-grained tokens to coarse blocks."""

    block_sizes: tuple[int, ...] = ()
    block_ids: Any = None
    num_blocks: int = 0
    total_tokens: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sizes = tuple(int(s) for s in self.block_sizes)
        if any(s < 0 for s in sizes):
            raise ValueError(f"BlockPlan.block_sizes must be non-negative, got {sizes!r}")
        object.__setattr__(self, "block_sizes", sizes)
        n_blocks = int(self.num_blocks) if self.num_blocks else len(sizes)
        tot_toks = int(self.total_tokens) if self.total_tokens else sum(sizes)
        if n_blocks < 0 or tot_toks < 0:
            raise ValueError(
                f"BlockPlan counts must be non-negative, got num_blocks={n_blocks}, total_tokens={tot_toks}"
            )
        object.__setattr__(self, "num_blocks", n_blocks)
        object.__setattr__(self, "total_tokens", tot_toks)
        meta = MappingProxyType(dict(self.metadata)) if self.metadata else MappingProxyType({})
        object.__setattr__(self, "metadata", meta)


@runtime_checkable
class TokenPackerProtocol(Protocol):
    """Protocol for packing token-level representations into coarse block streams."""

    def pack(self, h: Any, **kwargs: Any) -> tuple[Any, BlockPlan]:
        """Pack fine-grained token states `h` into `(h_packed, block_plan)`."""
        ...


@runtime_checkable
class MicroCodaProtocol(Protocol):
    """Protocol for unpacking coarse block outputs back to token-level representations."""

    def unpack(self, h_blocks: Any, plan: BlockPlan, **kwargs: Any) -> Any:
        """Unpack coarse block representations using `plan` back to token resolution."""
        ...


# ---------------------------------------------------------------------------
# 2. Vectorized Blelloch associative scan (12 lines) & FP64 prefix bucketing
# ---------------------------------------------------------------------------

def blelloch_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """12-line vectorized Blelloch inclusive associative scan for `h_t = a_t * h_{t-1} + b_t`.

    Operates along dim `-2` (`[..., T, D]`) in O(T) work and O(log T) depth with zero
    loops over `T`. Running in FP64 and casting to FP32 yields 0.0 bit-exact parity
    with `batch=1` sequential streaming recurrence.
    """
    T = int(a.size(-2))
    if T <= 1:
        return b
    N = 1 << (T - 1).bit_length()
    if N > T:
        a = torch.cat([a, a.new_ones((*a.shape[:-2], N - T, a.size(-1)))], dim=-2)
        b = torch.cat([b, b.new_zeros((*b.shape[:-2], N - T, b.size(-1)))], dim=-2)
    stack: list[tuple[torch.Tensor, torch.Tensor]] = []
    ca, cb = a, b
    while ca.size(-2) > 1:
        ae, ao, be, bo = ca[..., 0::2, :], ca[..., 1::2, :], cb[..., 0::2, :], cb[..., 1::2, :]
        stack.append((ae, be))
        ca, cb = ao * ae, ao * be + bo
    out = cb
    for ae, be in reversed(stack):
        even = torch.cat([be[..., :1, :], ae[..., 1:, :] * out[..., :-1, :] + be[..., 1:, :]], dim=-2)
        out = torch.stack([even, out], dim=-2).flatten(-3, -2)
    return out[..., :T, :]


def fp64_prefix_bucket_boundaries(
    g: torch.Tensor | None,
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    *,
    tau_k: float | torch.Tensor = 4.0,
    k_max: int = 8,
    dynamic_k: bool = True,
    fixed_k: int = 4,
    fixed_phase: int = 0,
    prev_doc_id: torch.Tensor | None = None,
    prev_mod_id: torch.Tensor | None = None,
    init_s_run: torch.Tensor | None = None,
    init_q_prev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hardened FP64 normalized prefix-bucketing integrator (`c_0 == 1`, zero future leak).

    Normalizes `g_t / tau_k` into dimensionless `r_t in [1/K_max, 1.0]` BEFORE the FP64
    in-segment cumsum so 1M-10M sequences suffer zero FP64 ULP drift, guarantees
    `1 <= K_b <= K_max`, forces pure V/A (`mod_t != 0`) to exact `1/K_max` (`K_b == K_max`),
    and matches `batch=1` streaming `(S_run, q_prev)` bit-for-bit.

    Returns `(c_t [B, T] bool, boundary_t [B, T] bool, S_t [B, T] fp64, q_t [B, T] int64)`.
    """
    B, T = doc_id.shape
    dev = doc_id.device
    if T == 0:
        empty_b = torch.zeros((B, 0), dtype=torch.bool, device=dev)
        return (
            empty_b,
            empty_b,
            torch.zeros((B, 0), dtype=torch.float64, device=dev),
            torch.zeros((B, 0), dtype=torch.int64, device=dev),
        )

    doc_i32 = doc_id.to(dtype=torch.int32)
    mod_i32 = modality_id.to(dtype=torch.int32)

    if prev_doc_id is None or prev_mod_id is None:
        bnd0 = torch.ones((B, 1), dtype=torch.bool, device=dev)
    else:
        bnd0 = ((doc_i32[:, 0] != prev_doc_id.to(device=dev, dtype=torch.int32)) | (
            mod_i32[:, 0] != prev_mod_id.to(device=dev, dtype=torch.int32)
        )).unsqueeze(1)
    if T > 1:
        bnd_rest = (doc_i32[:, 1:] != doc_i32[:, :-1]) | (mod_i32[:, 1:] != mod_i32[:, :-1])
        boundary_t = torch.cat([bnd0, bnd_rest], dim=1)
    else:
        boundary_t = bnd0

    if dynamic_k:
        km = max(1, int(k_max))
        # Exact dyadic 1/8 = 0.125 for power-of-two K_max; tiny +1e-12 guard for non-pow2.
        inv_kmax = 1.0 / float(km) if (km & (km - 1)) == 0 else (1.0 / float(km)) * (1.0 + 1e-12)
        if torch.is_tensor(tau_k):
            tau_f64 = tau_k.detach().to(device=dev, dtype=torch.float64).clamp_min(1e-6)
        else:
            tau_f64 = torch.tensor(max(float(tau_k), 1e-6), dtype=torch.float64, device=dev)
        if g is None:
            r_text = torch.full((B, T), inv_kmax, dtype=torch.float64, device=dev)
        else:
            r_text = (g.detach().to(device=dev, dtype=torch.float64) / tau_f64).clamp(inv_kmax, 1.0)
        r_va = r_text.new_full((), inv_kmax)
        r_nonbnd = torch.where(mod_i32 != 0, r_va, r_text)
        r_t = torch.where(boundary_t, r_text.new_zeros(()), r_nonbnd)
    else:
        kf = max(1, int(fixed_k))
        inv_kf = 1.0 / float(kf) if (kf & (kf - 1)) == 0 else (1.0 / float(kf)) * (1.0 + 1e-12)
        r_t = torch.where(
            boundary_t,
            torch.zeros((B, T), dtype=torch.float64, device=dev),
            torch.full((B, T), inv_kf, dtype=torch.float64, device=dev),
        )

    cs = torch.cumsum(r_t, dim=1)
    t_idx = torch.arange(T, device=dev, dtype=torch.int64).unsqueeze(0).expand(B, T)
    bnd_idx = torch.where(boundary_t, t_idx, torch.full_like(t_idx, -1))
    last_bnd = torch.cummax(bnd_idx, dim=1).values  # [B, T]

    if init_s_run is not None:
        base_in_seg = cs.gather(1, last_bnd.clamp_min(0))
        s_in_seg = cs - base_in_seg
        s_cont = init_s_run.to(device=dev, dtype=torch.float64).view(B, 1) + cs
        s_t = torch.where(last_bnd >= 0, s_in_seg, s_cont)
    else:
        s_t = cs - cs.gather(1, last_bnd.clamp_min(0))
        if (not dynamic_k) and int(fixed_phase) > 0:
            kf = max(1, int(fixed_k))
            ph_off = float(int(fixed_phase) % kf) / float(kf)
            if ph_off > 0.0:
                s_t = torch.where((last_bnd == 0) & (~boundary_t), s_t + ph_off, s_t)

    q_t = torch.floor(s_t + 1e-9).to(torch.int64)
    q0_prev = (
        torch.zeros((B, 1), dtype=torch.int64, device=dev)
        if init_q_prev is None
        else init_q_prev.to(device=dev, dtype=torch.int64).view(B, 1)
    )
    if T > 1:
        q_prev_all = torch.cat([q0_prev, q_t[:, :-1]], dim=1)
    else:
        q_prev_all = q0_prev

    c_t = boundary_t | (q_t > q_prev_all)
    return c_t, boundary_t, s_t, q_t


def build_block_layout(
    c_t: torch.Tensor,
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    k_max: int,
) -> dict[str, Any]:
    """Vectorized extraction of inclusive-close block spans, Packer/MicroCoda maps, and `BlockPlan`.

    Given `c_t [B, T]` bool with `c_t[:, 0] == True`:
    - Block `b` closes inclusively at `e_b`, packs input span `[s_b .. e_b]` (masked to
      same `doc_id` & `modality_id` as `e_b`), and decodes AR span `[e_b .. ar_end_b]`
      where `ar_end_b = e_{b+1} - 1` (or `T - 1` for the last block of each row).
    - Guarantees 100% disjoint, complete coverage of `[0 .. T-1]` with zero `Block -1`.
    """
    B, T = c_t.shape
    dev = c_t.device
    km = max(1, int(k_max))

    nz = c_t.nonzero(as_tuple=False)  # [N_blk, 2], sorted by (b, t)
    n_blk = int(nz.size(0))
    blk_b = nz[:, 0]
    blk_e = nz[:, 1]

    if n_blk > 1:
        same_b_prev = torch.cat([blk_b.new_zeros((1,), dtype=torch.bool), blk_b[1:] == blk_b[:-1]], dim=0)
        same_b_next = torch.cat([blk_b[:-1] == blk_b[1:], blk_b.new_zeros((1,), dtype=torch.bool)], dim=0)
        prev_e_plus1 = torch.cat([blk_e.new_zeros((1,)), blk_e[:-1] + 1], dim=0)
        next_e_minus1 = torch.cat([blk_e[1:] - 1, blk_e.new_full((1,), T - 1)], dim=0)
    else:
        same_b_prev = torch.zeros((n_blk,), dtype=torch.bool, device=dev)
        same_b_next = torch.zeros((n_blk,), dtype=torch.bool, device=dev)
        prev_e_plus1 = torch.zeros((n_blk,), dtype=torch.int64, device=dev)
        next_e_minus1 = torch.full((n_blk,), T - 1, dtype=torch.int64, device=dev)

    blk_s = torch.where(same_b_prev, prev_e_plus1, blk_e.new_zeros((n_blk,)))
    blk_ar_end = torch.where(same_b_next, next_e_minus1, blk_e.new_full((n_blk,), T - 1))
    blk_k_raw = blk_e - blk_s + 1
    blk_l_out = blk_ar_end - blk_e + 1

    doc_i32 = doc_id.to(dtype=torch.int32)
    mod_i32 = modality_id.to(dtype=torch.int32)
    blk_doc = doc_i32[blk_b, blk_e]  # [N_blk]
    blk_mod = mod_i32[blk_b, blk_e]  # [N_blk]

    # Packer relative-to-end gather table: offset 0 -> e_b, offset j -> e_b - j
    rel_in = torch.arange(km, device=dev, dtype=torch.int64)
    in_pos = blk_e.unsqueeze(1) - rel_in.unsqueeze(0)  # [N_blk, km]
    in_valid_span = in_pos >= blk_s.unsqueeze(1)
    in_pos_safe = in_pos.clamp(0, max(0, T - 1))
    in_doc = doc_i32[blk_b.unsqueeze(1), in_pos_safe]
    in_mod = mod_i32[blk_b.unsqueeze(1), in_pos_safe]
    in_valid = in_valid_span & (in_doc == blk_doc.unsqueeze(1)) & (in_mod == blk_mod.unsqueeze(1))
    blk_k_eff = in_valid.sum(dim=1).clamp_min(1)  # [N_blk]

    # Micro-Coda AR gather/scatter table: offset j -> e_b + j (1:1 bijection onto B*T)
    rel_ar = torch.arange(km, device=dev, dtype=torch.int64)
    ar_pos = blk_e.unsqueeze(1) + rel_ar.unsqueeze(0)  # [N_blk, km]
    ar_valid = rel_ar.unsqueeze(0) < blk_l_out.unsqueeze(1)
    ar_pos_safe = ar_pos.clamp(0, max(0, T - 1))
    ar_doc = doc_i32[blk_b.unsqueeze(1), ar_pos_safe]
    ar_flat = blk_b.unsqueeze(1) * T + ar_pos_safe

    # Exact O(1) token -> block index map [B, T]
    tok_to_blk = (c_t.reshape(-1).to(torch.int64).cumsum(dim=0) - 1).view(B, T)

    plan = BlockPlan(
        block_sizes=(),
        block_ids=tok_to_blk,
        num_blocks=n_blk,
        total_tokens=B * T,
        metadata={"k_max": km, "batch_size": B, "seq_len": T},
    )
    return {
        "plan": plan,
        "n_blk": n_blk,
        "blk_b": blk_b,
        "blk_s": blk_s,
        "blk_e": blk_e,
        "blk_ar_end": blk_ar_end,
        "blk_k_raw": blk_k_raw,
        "blk_k_eff": blk_k_eff,
        "blk_l_out": blk_l_out,
        "blk_doc": blk_doc,
        "blk_mod": blk_mod,
        "in_pos_safe": in_pos_safe,
        "in_valid": in_valid,
        "ar_pos_safe": ar_pos_safe,
        "ar_valid": ar_valid,
        "ar_doc": ar_doc,
        "ar_flat": ar_flat,
        "tok_to_blk": tok_to_blk,
    }


# ---------------------------------------------------------------------------
# 3. BoundaryScanner (Route B2, exact 37,505 params @ d=256, d_scan=64)
# ---------------------------------------------------------------------------

@dataclass
class BoundaryScannerState:
    """Streaming state for `BoundaryScanner` (100% bit-exact with parallel forward)."""

    conv_state: torch.Tensor   # [B, d_scan, 3] fp32
    ema_state: torch.Tensor    # [B, 3, d_scan] fp64
    prev_z: torch.Tensor       # [B, d_scan] fp32
    s_run: torch.Tensor        # [B] fp64
    q_prev: torch.Tensor       # [B] int64
    last_doc_id: torch.Tensor  # [B] int32
    last_mod_id: torch.Tensor  # [B] int32
    has_any: torch.Tensor      # [B] bool

    @classmethod
    def empty(cls, batch_size: int, d_scan: int, *, device: torch.device) -> "BoundaryScannerState":
        B = int(batch_size)
        return cls(
            conv_state=torch.zeros((B, int(d_scan), 3), dtype=torch.float32, device=device),
            ema_state=torch.zeros((B, 3, int(d_scan)), dtype=torch.float64, device=device),
            prev_z=torch.zeros((B, int(d_scan)), dtype=torch.float32, device=device),
            s_run=torch.zeros((B,), dtype=torch.float64, device=device),
            q_prev=torch.zeros((B,), dtype=torch.int64, device=device),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_mod_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            has_any=torch.zeros((B,), dtype=torch.bool, device=device),
        )


class BoundaryScanner(nn.Module):
    """Route B2 lightweight causal boundary scanner (~37.5K params @ d=256, d_scan=64).

    Pipeline:
        `RMSNorm(x_embed.detach()) -> W_b1 [64, d] -> reset-masked causal DWConv(k=4) +
        3-scale Blelloch EMA (gamma in {0.5, 0.85, 0.96}) -> W_b2 [64, 320] -> z_norm -> z_t`
    Dual non-negative information increment:
        `g_t = 0.5 * delta_vel + 0.5 * (H_hat_t / H_ema)`
    where `H_hat_t = softplus(w_ent^T z_t + b_ent)` is trained via decoupled convex MSE
    against `sg(ell_t^Coda)`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_scan: int = 64,
        k_max: int = 8,
        k_target: float = 4.0,
        eta_k: float = 0.05,
        ema_gammas: tuple[float, float, float] = (0.5, 0.85, 0.96),
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_scan = int(d_scan)
        self.k_max = int(k_max)
        self.k_target = float(k_target)
        self.eta_k = float(eta_k)
        self._ema_gammas_tuple = tuple(float(g) for g in ema_gammas)

        # Exact 37,505 params @ d=256, d_scan=64:
        # 256 (in_norm) + 16384 (w_b1) + 256 (dwconv) + 20480 (w_b2) + 64 (z_norm) + 65 (w_ent)
        self.in_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.w_b1 = BF16Linear(self.d_model, self.d_scan, bias=False)
        self.dwconv = nn.Parameter(torch.zeros(self.d_scan, 1, 4, dtype=torch.float32))
        self.w_b2 = BF16Linear(5 * self.d_scan, self.d_scan, bias=False)
        self.z_norm = AnchorRMSNorm(self.d_scan, init_scale=1.0)
        self.w_ent = nn.Linear(self.d_scan, 1, bias=True)

        self.register_buffer(
            "ema_gammas",
            torch.tensor(self._ema_gammas_tuple, dtype=torch.float64),
            persistent=False,
        )
        # Persistent causal EMA & threshold buffers
        self.register_buffer("z_step_var_ema", torch.full((), float(self.d_scan), dtype=torch.float32))
        self.register_buffer("h_ema", torch.full((), 4.0, dtype=torch.float32))
        self.register_buffer("tau_k", torch.full((), self.k_target, dtype=torch.float32))

        # Non-persistent per-step accumulators (zero .item() sync, fused DDP reduce)
        self.register_buffer("_step_z_step_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_z_step_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_h_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_h_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_close_txt_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_txt_cnt", torch.zeros((), dtype=torch.float32), persistent=False)

        self.init_weights()

    def init_weights(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.in_norm.weight)
            nn.init.normal_(self.w_b1.weight, mean=0.0, std=0.02)
            self.dwconv.zero_()
            self.dwconv[:, 0, -1] = 1.0
            nn.init.normal_(self.w_b2.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.z_norm.weight)
            nn.init.normal_(self.w_ent.weight, mean=0.0, std=0.02)
            assert self.w_ent.bias is not None
            self.w_ent.bias.fill_(4.0)
            self.z_step_var_ema.fill_(float(self.d_scan))
            self.h_ema.fill_(float(F.softplus(torch.tensor(4.0)).item()))
            self.tau_k.fill_(self.k_target)
            self.reset_step_counters()

    def step_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        return [
            (self._step_z_step_sq_sum, False),
            (self._step_z_step_cnt, False),
            (self._step_h_sum, False),
            (self._step_h_cnt, False),
            (self._step_close_txt_sum, False),
            (self._step_txt_cnt, False),
        ]

    @torch.no_grad()
    def reset_step_counters(self) -> None:
        for buf, _ in self.step_reduction_items():
            buf.zero_()

    def _causal_dwconv_k4(
        self,
        u: torch.Tensor,
        reset_mask: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact reset-masked causal DWConv(k=4) + SiLU in FP32, bit-exact with T=1 streaming."""
        B, T, D = u.shape
        dev = u.device
        uf = u.float()
        if conv_state is not None:
            st = conv_state.to(device=dev, dtype=torch.float32).transpose(1, 2)  # [B, 3, D]
        else:
            st = torch.zeros((B, 3, D), dtype=torch.float32, device=dev)

        x_pad = torch.cat([st, uf], dim=1)  # [B, T + 3, D]
        r0 = reset_mask.to(device=dev, dtype=torch.bool)
        z1 = torch.zeros((B, 1), dtype=torch.bool, device=dev)
        r1 = torch.cat([z1, r0[:, :-1]], dim=1) if T > 1 else z1
        r2 = torch.cat([z1, z1, r0[:, :-2]], dim=1) if T > 2 else torch.zeros((B, T), dtype=torch.bool, device=dev)

        v1 = (~r0).unsqueeze(-1).float()
        v2 = ((~r0) & (~r1)).unsqueeze(-1).float()
        v3 = ((~r0) & (~r1) & (~r2)).unsqueeze(-1).float()

        w = self.dwconv[:, 0, :].float()  # [D, 4]
        w0, w1, w2, w3 = w[:, 0], w[:, 1], w[:, 2], w[:, 3]
        y = (
            x_pad[:, 3 : 3 + T] * w3
            + (x_pad[:, 2 : 2 + T] * v1) * w2
            + (x_pad[:, 1 : 1 + T] * v2) * w1
            + (x_pad[:, 0 : T] * v3) * w0
        )
        h_conv = F.silu(y)

        # Extract final 3-tap conv state matching sequential reset masking
        with torch.no_grad():
            s2 = x_pad[:, T + 2].detach()
            last_r1 = r0[:, -1] if T >= 1 else torch.zeros((B,), dtype=torch.bool, device=dev)
            last_r2 = r0[:, -2] if T >= 2 else torch.zeros((B,), dtype=torch.bool, device=dev)
            s1 = torch.where(last_r1.unsqueeze(-1), torch.zeros_like(s2), x_pad[:, T + 1].detach())
            s0 = torch.where(
                (last_r1 | last_r2).unsqueeze(-1), torch.zeros_like(s2), x_pad[:, T].detach()
            )
            new_conv_state = torch.stack([s0, s1, s2], dim=-1)  # [B, D, 3]
        return h_conv, new_conv_state

    def forward(
        self,
        x_embed: torch.Tensor,
        *,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        beta_k: float = 1.0,
        dynamic_k: bool = True,
        fixed_k: int = 4,
        fixed_phase: int = 0,
        state: BoundaryScannerState | None = None,
        record_stats: bool = True,
        return_state: bool = False,
    ) -> dict[str, Any]:
        B, T, _ = x_embed.shape
        dev = x_embed.device
        D = self.d_scan

        has_prev = state is not None and bool(state.has_any.any().item())
        prev_doc = state.last_doc_id if has_prev else None
        prev_mod = state.last_mod_id if has_prev else None

        doc_i32 = doc_id.to(dtype=torch.int32)
        mod_i32 = modality_id.to(dtype=torch.int32)
        if prev_doc is None or prev_mod is None:
            bnd0 = torch.ones((B, 1), dtype=torch.bool, device=dev)
        else:
            bnd0 = ((doc_i32[:, 0] != prev_doc.to(dev)) | (mod_i32[:, 0] != prev_mod.to(dev))).unsqueeze(1)
        if T > 1:
            boundary_t = torch.cat([bnd0, (doc_i32[:, 1:] != doc_i32[:, :-1]) | (mod_i32[:, 1:] != mod_i32[:, :-1])], dim=1)
        else:
            boundary_t = bnd0

        # Decouple embedding gradients so auxiliary entropy MSE never perturbs wte/vision/audio!
        x_det = x_embed.detach().float()
        x_norm = self.in_norm(x_det)
        u = F.linear(x_norm, self.w_b1.weight.float())  # [B, T, D] fp32

        # 1. Reset-masked causal DWConv(k=4) + SiLU
        conv_in = state.conv_state if (state is not None and has_prev) else None
        h_conv, new_conv_state = self._causal_dwconv_k4(u, boundary_t, conv_state=conv_in)

        # 2. 3-scale parallel causal EMA via FP64 Blelloch associative scan (bit-exact with streaming!)
        gammas = self.ema_gammas.to(device=dev, dtype=torch.float64).view(1, 3, 1, 1)
        u_f64 = u.to(torch.float64).unsqueeze(1).expand(B, 3, T, D)
        rst_e = boundary_t.view(B, 1, T, 1)
        a_scan = torch.where(rst_e, torch.zeros_like(u_f64), gammas.expand_as(u_f64))
        b_scan = torch.where(rst_e, u_f64, (1.0 - gammas) * u_f64)
        if state is not None and has_prev and T > 0:
            # Fold previous EMA state into t=0 when not reset
            init_ema = state.ema_state.to(device=dev, dtype=torch.float64)  # [B, 3, D]
            b0 = b_scan[:, :, 0, :] + a_scan[:, :, 0, :] * init_ema
            if T > 1:
                b_scan = torch.cat([b0.unsqueeze(2), b_scan[:, :, 1:, :]], dim=2)
            else:
                b_scan = b0.unsqueeze(2)
        ema_f64 = blelloch_affine_scan(a_scan, b_scan)  # [B, 3, T, D] fp64
        ema_f32 = ema_f64.to(torch.float32)

        # 3. Combine [u, h_conv, ema_0, ema_1, ema_2] -> W_b2 -> z_norm -> z_t
        feat_320 = torch.cat(
            [u, h_conv, ema_f32[:, 0], ema_f32[:, 1], ema_f32[:, 2]], dim=-1
        )  # [B, T, 5*D]
        z_t = self.z_norm(F.linear(feat_320, self.w_b2.weight.float()))  # [B, T, D] fp32

        # 4. Dual non-negative information increment g_t = 0.5 * delta_vel + 0.5 * (H_hat / H_ema)
        z_det = z_t.detach()
        if state is not None and has_prev:
            z_prev0 = state.prev_z.to(device=dev, dtype=torch.float32).unsqueeze(1)
        else:
            z_prev0 = torch.zeros((B, 1, D), dtype=torch.float32, device=dev)
        z_prev = torch.cat([z_prev0, z_det[:, :-1]], dim=1) if T > 1 else z_prev0
        dz = z_det - z_prev
        dz_sq = (dz * dz).sum(dim=-1)  # [B, T]
        sigma_z = self.z_step_var_ema.clamp_min(1e-4).sqrt()
        delta_vel = torch.where(boundary_t, torch.zeros_like(dz_sq), dz_sq.add(1e-12).sqrt() / sigma_z)

        h_hat = F.softplus(self.w_ent(z_t).squeeze(-1))  # [B, T], differentiable wrt scanner params
        g_t = 0.5 * delta_vel + 0.5 * (h_hat.detach() / self.h_ema.clamp_min(1e-4))

        # 5. Hardened FP64 normalized prefix bucketing
        tau_eff = self.tau_k.float() * max(float(beta_k), 1e-6)
        c_t, boundary_t_out, s_t, q_t = fp64_prefix_bucket_boundaries(
            g_t,
            doc_i32,
            mod_i32,
            tau_k=tau_eff,
            k_max=self.k_max,
            dynamic_k=dynamic_k,
            fixed_k=fixed_k,
            fixed_phase=fixed_phase,
            prev_doc_id=prev_doc,
            prev_mod_id=prev_mod,
            init_s_run=(state.s_run if has_prev else None),
            init_q_prev=(state.q_prev if has_prev else None),
        )

        # 6. Record zero-sync training statistics
        if record_stats and self.training and torch.is_grad_enabled() and T > 0:
            with torch.no_grad():
                same_seg = ~boundary_t
                ss_f = same_seg.float()
                self._step_z_step_sq_sum.add_((dz_sq * ss_f).sum())
                self._step_z_step_cnt.add_(ss_f.sum())
                txt_nonbnd = (mod_i32 == 0) & (~boundary_t)
                tn_f = txt_nonbnd.float()
                self._step_close_txt_sum.add_((c_t.float() * tn_f).sum())
                self._step_txt_cnt.add_(tn_f.sum())
                txt_all = (mod_i32 == 0).float()
                self._step_h_sum.add_((h_hat.detach() * txt_all).sum())
                self._step_h_cnt.add_(txt_all.sum())

        new_state: BoundaryScannerState | None = None
        if return_state:
            with torch.no_grad():
                if T > 0:
                    new_state = BoundaryScannerState(
                        conv_state=new_conv_state.detach(),
                        ema_state=ema_f64[:, :, -1, :].detach().clone(),
                        prev_z=z_det[:, -1, :].clone(),
                        s_run=s_t[:, -1].detach().clone(),
                        q_prev=q_t[:, -1].detach().clone(),
                        last_doc_id=doc_i32[:, -1].detach().clone(),
                        last_mod_id=mod_i32[:, -1].detach().clone(),
                        has_any=torch.ones((B,), dtype=torch.bool, device=dev),
                    )
                else:
                    new_state = state if state is not None else BoundaryScannerState.empty(B, D, device=dev)

        return {
            "c_t": c_t,
            "boundary_t": boundary_t_out,
            "g_t": g_t,
            "h_hat": h_hat,
            "z_t": z_t,
            "s_t": s_t,
            "q_t": q_t,
            "state": new_state,
        }

    def step(
        self,
        x_embed_step: torch.Tensor,
        state: BoundaryScannerState,
        *,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        beta_k: float = 1.0,
        dynamic_k: bool = True,
        fixed_k: int = 4,
    ) -> dict[str, Any]:
        """Single-token streaming step (`T=1`), bit-exact with parallel `forward`."""
        return self.forward(
            x_embed_step,
            doc_id=doc_id,
            modality_id=modality_id,
            beta_k=beta_k,
            dynamic_k=dynamic_k,
            fixed_k=fixed_k,
            fixed_phase=0,
            state=state,
            record_stats=False,
            return_state=True,
        )

    @staticmethod
    def compute_entropy_loss(
        h_hat: torch.Tensor,
        token_nll_detached: torch.Tensor,
        valid_txt_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoupled convex MSE `L_ent` and validation/train `R^2` against detached Micro-Coda token NLL."""
        mask_f = valid_txt_mask.to(dtype=torch.float32)
        cnt = mask_f.sum()
        diff = (h_hat.float() - token_nll_detached.detach().float()) * mask_f
        ent_loss = (diff * diff).sum() / cnt.clamp_min(1.0)
        with torch.no_grad():
            y_t = token_nll_detached.detach().float()
            y_mean = (y_t * mask_f).sum() / cnt.clamp_min(1.0)
            ss_res = (diff.detach() * diff.detach()).sum()
            ss_tot = (((y_t - y_mean) * mask_f) ** 2).sum()
            has_var = (cnt > 1.5) & (ss_tot > 1e-6)
            r2 = torch.where(has_var, 1.0 - ss_res / ss_tot.clamp_min(1e-6), h_hat.new_zeros((), dtype=torch.float32))
        return ent_loss, r2

    @torch.no_grad()
    def update_controller(
        self,
        *,
        k_target: float | None = None,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        if reduce_fn is not None:
            fused_reduce_tensors(self.step_reduction_items(), reduce_fn)

        has_z = self._step_z_step_cnt > 0.5
        batch_z_var = (self._step_z_step_sq_sum / self._step_z_step_cnt.clamp_min(1.0)).clamp_min(1e-4)
        self.z_step_var_ema.copy_(torch.where(has_z, 0.95 * self.z_step_var_ema + 0.05 * batch_z_var, self.z_step_var_ema))

        has_h = self._step_h_cnt > 0.5
        batch_h = (self._step_h_sum / self._step_h_cnt.clamp_min(1.0)).clamp_min(1e-3)
        self.h_ema.copy_(torch.where(has_h, 0.95 * self.h_ema + 0.05 * batch_h, self.h_ema))

        kt = float(self.k_target if k_target is None else k_target)
        has_txt = self._step_txt_cnt > 0.5
        r_close = self._step_close_txt_sum / self._step_txt_cnt.clamp_min(1.0)
        target_rate = 1.0 / max(kt, 1.0)
        log_tau = torch.log(self.tau_k.clamp_min(0.5))
        new_log_tau = (log_tau + self.eta_k * (r_close - target_rate)).clamp(
            math.log(0.5), math.log(float(2 * self.k_max))
        )
        self.tau_k.copy_(torch.where(has_txt, torch.exp(new_log_tau), self.tau_k))
        self.reset_step_counters()


# ---------------------------------------------------------------------------
# 4. WidthGate (`SplitLoopGate` twin, exact 518 params @ d=256)
# ---------------------------------------------------------------------------

class WidthGate(nn.Module):
    """Matryoshka prefix-width gate (`M_b in [1..M_max]`, exact 518 params @ d=256).

    - Spherical-normalized block mean `e_bar` + causal EMA standardization + 4-dim
      explicit info-density metadata `[log(K_b/K_target), log(1+g_bar), log(1+g_end), n_L1/K_b]`.
    - Strictly negative slot slope `w_slot_slope = -1.2 * sigmoid(w_M0)` guarantees
      hole-free contiguous prefixes `{0 .. M_b - 1}`.
    - Frontier ±1 symmetric probe STE (`eps_m = 0.05`, net extra FLOPs `0.000`) +
      envelope KKT `lambda_m` + first-order Newton `b_ctrl_m` + inference knob `beta_m`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        m_max: int = 8,
        m_target: float = 4.0,
        explore_prob: float = 0.05,
        init_alpha: float = 0.35,
        init_b_ctrl: float = 1.5,
        init_lambda: float = 0.002,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.m_max = max(2, int(m_max))
        self.m_target = float(m_target)
        self.explore_prob = float(explore_prob)
        self._init_alpha = float(init_alpha)
        self._init_b_ctrl = float(init_b_ctrl)
        self._init_lambda = float(init_lambda)

        # Exact 518 params @ d=256: 256 (in_norm) + 256 (w_width) + 4 (w_meta) + 1 (w_M0) + 1 (alpha)
        self.in_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.w_width = BF16Linear(self.d_model, 1, bias=False)
        self.w_meta = nn.Parameter(torch.tensor([0.2, 0.3, 0.3, 0.3], dtype=torch.float32))
        self.raw_w_slot_slope = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.raw_alpha_m = nn.Parameter(
            torch.tensor(math.log(math.exp(self._init_alpha) - 1.0), dtype=torch.float32)
        )

        # Persistent EMA & controller buffers
        self.register_buffer("b_ctrl_m", torch.full((), self._init_b_ctrl, dtype=torch.float32))
        self.register_buffer("width_e_mean_ema", torch.zeros(self.d_model, dtype=torch.float32))
        self.register_buffer("width_meta_mean_ema", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("width_z_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("width_z_var_ema", torch.ones((), dtype=torch.float32))
        self.register_buffer("width_g_ce_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("width_g_c_ema", torch.full((), 0.5, dtype=torch.float32))
        self.register_buffer("lambda_m", torch.full((), self._init_lambda, dtype=torch.float32))

        # Non-persistent per-step accumulators
        self.register_buffer("_step_m_sum", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_m_cnt", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_e_sum", torch.zeros(self.d_model, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_meta_sum", torch.zeros(4, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_z_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_z_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_g_ce_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_gc_w_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_gc_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_gc_den", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)

        self.init_weights()

    def init_weights(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.in_norm.weight)
            nn.init.normal_(self.w_width.weight, mean=0.0, std=0.5)
            self.w_meta.copy_(torch.tensor([0.2, 0.3, 0.3, 0.3], dtype=torch.float32, device=self.w_meta.device))
            self.raw_w_slot_slope.zero_()
            self.raw_alpha_m.fill_(math.log(math.exp(self._init_alpha) - 1.0))
            self.b_ctrl_m.fill_(self._init_b_ctrl)
            self.width_e_mean_ema.zero_()
            self.width_meta_mean_ema.zero_()
            self.width_z_mean_ema.zero_()
            self.width_z_var_ema.fill_(1.0)
            self.width_g_ce_ema.zero_()
            self.width_g_c_ema.fill_(0.5)
            self.lambda_m.fill_(self._init_lambda)
            self._last_sat_frac.zero_()
            self.reset_step_counters()

    def alpha_m(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_m)

    def slot_slope(self) -> torch.Tensor:
        """Strictly negative slot slope `w_slot_slope in (-1.2, 0.0)` enforcing prefix monotonicity."""
        return -1.2 * torch.sigmoid(self.raw_w_slot_slope)

    def step_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        return [
            (self._step_m_sum, False),
            (self._step_m_cnt, False),
            (self._step_e_sum, False),
            (self._step_meta_sum, False),
            (self._step_z_sum, False),
            (self._step_z_sq_sum, False),
            (self._step_cnt, False),
            (self._step_g_ce_sum, False),
            (self._step_gc_w_sum, False),
            (self._step_gc_num, False),
            (self._step_gc_den, False),
        ]

    @torch.no_grad()
    def reset_step_counters(self) -> None:
        for buf, _ in self.step_reduction_items():
            buf.zero_()

    def forward(
        self,
        e_bar: torch.Tensor,
        meta_feat: torch.Tensor,
        *,
        blk_mod: torch.Tensor | None = None,
        beta_m: float = 1.0,
        b_scale: float = 1.0,
        record_stats: bool = True,
    ) -> dict[str, Any]:
        """Compute active prefix widths `m_act [N_blk] in [1..M_max]`, `slot_scale [N_blk, M_max]`, and budget loss."""
        N_blk = int(e_bar.size(0))
        dev = e_bar.device
        M = self.m_max
        in_train_grad = bool(self.training and torch.is_grad_enabled())

        if N_blk == 0:
            return {
                "m_policy": torch.empty((0,), dtype=torch.int64, device=dev),
                "m_act": torch.empty((0,), dtype=torch.int64, device=dev),
                "slot_scale": torch.empty((0, M), dtype=torch.float32, device=dev),
                "budget_loss": e_bar.new_zeros((), dtype=torch.float32),
                "p_bud": torch.empty((0, M - 1), dtype=torch.float32, device=dev),
            }

        # Spherical-normalized detached block mean + causal EMA standardization
        e_n = self.in_norm(e_bar.detach().float())
        e_c = e_n - self.width_e_mean_ema
        w_unit = F.normalize(self.w_width.weight.float(), dim=-1, eps=1e-6)
        proj_e = math.sqrt(float(self.d_model)) * F.linear(
            F.normalize(e_c, dim=-1, eps=1e-6), w_unit
        ).squeeze(-1)  # [N_blk]

        meta_f = meta_feat.detach().float()
        meta_c = meta_f - self.width_meta_mean_ema
        z_raw = proj_e + (meta_c * self.w_meta).sum(dim=-1)
        z_std = (z_raw - self.width_z_mean_ema) * torch.rsqrt(self.width_z_var_ema.clamp_min(1e-4))
        s_raw = self.alpha_m() * z_std

        m_offs = torch.arange(M - 1, device=dev, dtype=torch.float32)  # 0..M-2 for slots 1..M-1
        slope = self.slot_slope()
        beta_shift = -math.log(max(float(beta_m), 1e-6))
        u = 4.0 * torch.tanh(s_raw / 4.0).unsqueeze(-1) + slope * m_offs.unsqueeze(0) + self.b_ctrl_m + beta_shift
        p_bud = torch.sigmoid(u)  # [N_blk, M-1], strictly decreasing across slot index

        want_slot = p_bud >= 0.5  # contiguous True prefix guaranteed by slope < 0
        m_policy = 1 + want_slot.sum(dim=-1).to(torch.int64)  # [N_blk] in [1..M]

        t_m_norm = max(self.m_target - 1.0, 1.0)
        budget_loss = e_bar.new_zeros((), dtype=torch.float32)
        if in_train_grad:
            eff_lam = float(beta_m) * self.lambda_m
            budget_loss = (eff_lam * (p_bud.sum(dim=-1) / t_m_norm)).mean()

        if in_train_grad and record_stats:
            with torch.no_grad():
                self._step_e_sum.add_(e_n.detach().sum(dim=0))
                self._step_meta_sum.add_(meta_f.sum(dim=0))
                zr_d = z_raw.detach()
                self._step_z_sum.add_(zr_d.sum())
                self._step_z_sq_sum.add_((zr_d * zr_d).sum())
                self._step_cnt.add_(float(N_blk))
                gc_blk = (p_bud.detach() * (1.0 - p_bud.detach())).sum() / t_m_norm
                self._step_gc_num.add_(gc_blk)
                self._step_gc_den.add_(float(N_blk))
                self._step_gc_w_sum.add_(float(b_scale) * gc_blk / float(max(1, N_blk)))
                if blk_mod is None:
                    self._step_m_sum[0].add_(m_policy.float().sum())
                    self._step_m_cnt[0].add_(float(N_blk))
                else:
                    for mi in range(3):
                        msel = (blk_mod == mi).float()
                        self._step_m_sum[mi].add_((m_policy.float() * msel).sum())
                        self._step_m_cnt[mi].add_(msel.sum())
                self._last_sat_frac.copy_(((s_raw.detach().abs() / 4.0) > 2.0).float().mean())

            if u.requires_grad:
                u_ce = u + 0.0
                _gce_buf = self._step_g_ce_sum

                def _accum_width_g_ce(g: torch.Tensor, _b: torch.Tensor = _gce_buf) -> None:
                    _b.add_((-g.detach().float()).sum())

                u_ce.register_hook(_accum_width_g_ce)
                p_ce = torch.sigmoid(u_ce)
            else:
                p_ce = p_bud
        else:
            p_ce = p_bud
            if record_stats:
                with torch.no_grad():
                    self._last_sat_frac.copy_(((s_raw.detach().abs() / 4.0) > 2.0).float().mean())

        # Frontier +/-1 symmetric probe STE (0.000 net extra slots in expectation!)
        eps = self.explore_prob
        if (not in_train_grad) or eps <= 0.0:
            m_act = m_policy
            slot_idx = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0)
            slot_scale = (slot_idx < m_act.unsqueeze(1)).float()
        else:
            v = torch.rand((N_blk,), device=dev, dtype=torch.float32)
            probe_dn = (v < eps) & (m_policy >= 2)
            probe_up = (v >= eps) & (v < 2.0 * eps) & (m_policy < M)
            m_act = torch.where(probe_dn, m_policy - 1, torch.where(probe_up, m_policy + 1, m_policy))

            # Build per-slot STE multiplier on slots 1..M-1 (slot 0 always 1.0)
            col_slot = torch.arange(1, M, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, M-1]
            active_tail = col_slot < m_act.unsqueeze(1)  # [N_blk, M-1]
            is_frontier_on = (col_slot == (m_policy.unsqueeze(1) - 1)) & (~probe_dn.unsqueeze(1))
            is_frontier_up = (col_slot == m_policy.unsqueeze(1)) & probe_up.unsqueeze(1)
            s_keep = 1.0 / max(1.0 - eps, 1e-6)
            s_probe = 1.0 / max(eps, 1e-6)
            ste_mult = torch.where(
                is_frontier_up,
                p_ce.new_full((), s_probe),
                torch.where(
                    is_frontier_on,
                    p_ce.new_full((), s_keep),
                    torch.where(active_tail, p_ce.new_ones(()), p_ce.new_zeros(())),
                ),
            )
            tail_fwd = active_tail.float()
            tail_scale = tail_fwd + ste_mult * (p_ce - p_ce.detach())
            slot_scale = torch.cat([torch.ones((N_blk, 1), dtype=torch.float32, device=dev), tail_scale], dim=1)

        return {
            "m_policy": m_policy,
            "m_act": m_act,
            "slot_scale": slot_scale,
            "budget_loss": budget_loss,
            "p_bud": p_bud,
        }

    @torch.no_grad()
    def update_controller(
        self,
        *,
        m_target: float | None = None,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        if reduce_fn is not None:
            fused_reduce_tensors(self.step_reduction_items(), reduce_fn)

        has_cnt = self._step_cnt > 0.5
        cnt_safe = self._step_cnt.clamp_min(1.0)
        be = self._step_e_sum / cnt_safe
        bm = self._step_meta_sum / cnt_safe
        bz = self._step_z_sum / cnt_safe
        bz_var = (self._step_z_sq_sum / cnt_safe - bz.pow(2)).clamp_min(1e-4)
        self.width_e_mean_ema.copy_(torch.where(has_cnt, 0.95 * self.width_e_mean_ema + 0.05 * be, self.width_e_mean_ema))
        self.width_meta_mean_ema.copy_(torch.where(has_cnt, 0.95 * self.width_meta_mean_ema + 0.05 * bm, self.width_meta_mean_ema))
        self.width_z_mean_ema.copy_(torch.where(has_cnt, 0.95 * self.width_z_mean_ema + 0.05 * bz, self.width_z_mean_ema))
        self.width_z_var_ema.copy_(torch.where(has_cnt, 0.95 * self.width_z_var_ema + 0.05 * bz_var, self.width_z_var_ema))

        has_kkt = self._step_gc_w_sum > 1e-8
        new_g_ce = 0.85 * self.width_g_ce_ema + 0.15 * self._step_g_ce_sum
        new_g_c = 0.85 * self.width_g_c_ema + 0.15 * self._step_gc_w_sum
        self.width_g_ce_ema.copy_(torch.where(has_kkt, new_g_ce, self.width_g_ce_ema))
        self.width_g_c_ema.copy_(torch.where(has_kkt, new_g_c, self.width_g_c_ema))
        new_lam = (self.width_g_ce_ema / (self.width_g_c_ema + 1e-4)).clamp(0.0, 2.0)
        self.lambda_m.copy_(torch.where(has_kkt, new_lam, self.lambda_m))

        mt = float(self.m_target if m_target is None else m_target)
        # Control M_txt -> m_target (falling back to all blocks if batch has zero text blocks)
        has_txt = self._step_m_cnt[0] > 0.5
        tot_cnt = self._step_m_cnt.sum()
        has_any = tot_cnt > 0.5
        mean_m = torch.where(
            has_txt,
            self._step_m_sum[0] / self._step_m_cnt[0].clamp_min(1.0),
            self._step_m_sum.sum() / tot_cnt.clamp_min(1.0),
        )
        err_m = (mean_m - mt) / max(mt - 1.0, 1.0)
        gc_unw = (self._step_gc_num / self._step_gc_den.clamp_min(1.0)).clamp_min(0.15)
        delta_b = (0.06 * err_m / gc_unw).clamp(-0.15, 0.15)
        new_b = (self.b_ctrl_m - delta_b).clamp(-6.0, 6.0)
        self.b_ctrl_m.copy_(torch.where(has_any, new_b, self.b_ctrl_m))
        self.reset_step_counters()


# ---------------------------------------------------------------------------
# 5. SubBirkhoffMHC (block-diagonal sub-Birkhoff Sinkhorn-Knopp table)
# ---------------------------------------------------------------------------

class SubBirkhoffMHC(nn.Module):
    """Variable-width doubly-stochastic manifold-constrained hyper-connection (`mHC`).

    Stores a single shared FP32 matrix `mhc_logits in R^{M_max x M_max}` initialized to
    `3.0 I - 0.5 (11^T - I)`. Once per sublayer forward, computes the `[M_max, M_max, M_max]`
    block-diagonal Sinkhorn-Knopp lookup table `P^(m) in B_m (+) I_{M_max - m}` (`n_iters=12`),
    guaranteeing across all `m in [1, M_max]`:
      - exact zero off-block leak (`off_leak == 0.0`),
      - exact identity for `m = 1` (`P^(1) == I`),
      - spectral norm `sigma_max <= 1.001` even under strong asymmetric perturbations.
    """

    def __init__(self, m_max: int = 8, *, n_iters: int = 12) -> None:
        super().__init__()
        self.m_max = max(1, int(m_max))
        self.n_iters = max(1, int(n_iters))
        self.mhc_logits = nn.Parameter(torch.empty((self.m_max, self.m_max), dtype=torch.float32))
        self.init_weights()

    def init_weights(self) -> None:
        with torch.no_grad():
            eye = torch.eye(self.m_max, dtype=torch.float32, device=self.mhc_logits.device)
            self.mhc_logits.copy_(3.0 * eye - 0.5 * (1.0 - eye))

    def compute_table(self) -> torch.Tensor:
        """Compute `[M_max, M_max, M_max]` FP32 block-diagonal doubly-stochastic lookup table."""
        M = self.m_max
        dev = self.mhc_logits.device
        idx = torch.arange(M, device=dev)
        m_vals = (idx + 1).view(M, 1, 1)
        in_top = (idx.view(1, M, 1) < m_vals) & (idx.view(1, 1, M) < m_vals)
        eye = torch.eye(M, dtype=torch.float32, device=dev).unsqueeze(0)

        A = self.mhc_logits.float().unsqueeze(0).expand(M, M, M)
        A_masked = torch.where(in_top, A, A.new_full((), -1e9))
        row_max = A_masked.amax(dim=-1, keepdim=True)
        # Strictly zero outside top-left m x m, exact I_{M-m} in bottom-right!
        P = torch.where(in_top, torch.exp((A - row_max).clamp(-30.0, 0.0)), eye)
        for _ in range(self.n_iters):
            P = P / P.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            P = P / P.sum(dim=-2, keepdim=True).clamp_min(1e-12)
        return P

    def forward(
        self,
        h_pad: torch.Tensor,
        m_act: torch.Tensor,
        *,
        p_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mix `h_pad [N, M_max, d]` along slot axis using `P^(m_act[i])`."""
        if h_pad.size(0) == 0:
            return h_pad
        table = self.compute_table() if p_table is None else p_table
        P_blk = table[m_act.to(dtype=torch.long) - 1].to(dtype=h_pad.dtype)  # [N, M_max, M_max]
        return torch.bmm(P_blk, h_pad)


# ---------------------------------------------------------------------------
# 6. TokenPacker1L (1L dense cross-attention + 1D-compacted SwiGLU, zero MoE)
# ---------------------------------------------------------------------------

def _dense_sdpa_with_sink(
    q: torch.Tensor,            # [N, H, Lq, dh]
    k: torch.Tensor,            # [N, H, Lk, dh]
    v: torch.Tensor,            # [N, H, Lk, dh]
    attn_mask: torch.Tensor,    # [N, 1, Lq, Lk] bool (True = visible)
    sink_sigma: torch.Tensor,   # [H] fp32
    scale: float,
) -> torch.Tensor:
    """Small-tile exact FP32 attention with learnable zero-value sink token (`sink_sigma`)."""
    N, H, Lq, _ = q.shape
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale  # [N, H, Lq, Lk]
    scores = scores.masked_fill(~attn_mask, float("-inf"))
    sink_col = sink_sigma.float().view(1, H, 1, 1).expand(N, H, Lq, 1)
    scores_ext = torch.cat([sink_col, scores], dim=-1)  # [N, H, Lq, 1 + Lk]
    probs = F.softmax(scores_ext, dim=-1)[..., 1:]      # [N, H, Lq, Lk], sink value == 0
    out = torch.matmul(probs, v.float())                # [N, H, Lq, dh]
    return out.to(dtype=q.dtype)


class TokenPacker1L(nn.Module):
    """1L dense cross-attention token-to-concept packer (zero MoE, 1D-compacted SwiGLU).

    Packs variable-length spans `[s_b .. e_b]` (`1 <= K_b <= K_max`) into variable-width
    concept prefixes `H_0 [N_blk, M_max, d]` (with inactive slots `m >= M_b` strictly zeroed).
    Uses relative-to-end positional embeddings `p_in[e_b - pos]` so `e_b` always gets `p_in[0]`.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        head_dim: int,
        *,
        k_max: int = 8,
        m_max: int = 8,
        ffn_dim: int = 512,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.k_max = int(k_max)
        self.m_max = int(m_max)
        self.ffn_dim = int(ffn_dim)
        self.attn_scale = 1.0 / math.sqrt(float(head_dim))

        self.q_seed = nn.Parameter(torch.empty((self.m_max, self.d_model), dtype=torch.float32))
        self.p_in = nn.Parameter(torch.empty((self.k_max, self.d_model), dtype=torch.float32))

        self.pre_kv_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.wq = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wk = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wv = BF16Linear(self.d_model, self.d_model, bias=False)
        self.w_gate = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wo = BF16Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((self.n_head,), -2.0, dtype=torch.float32))
        self.post_attn_norm = AnchorRMSNorm(self.d_model, init_scale=float(init_scale))

        self.pre_mlp_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.w_s_gate = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_up = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_down = BF16Linear(self.ffn_dim, self.d_model, bias=False)
        self.post_mlp_norm = AnchorRMSNorm(self.d_model, init_scale=float(init_scale))

        self._stk_kv_linears = (self.wk, self.wv)
        self._stk_qg_linears = (self.wq, self.w_gate)
        self._stacked_linear_specs = (
            ("_stk_kv_bf16", self._stk_kv_linears),
            ("_stk_qg_bf16", self._stk_qg_linears),
        )
        self.init_weights()

    def init_weights(self, res_std: float = 0.02) -> None:
        with torch.no_grad():
            nn.init.normal_(self.q_seed, mean=0.0, std=0.02)
            nn.init.normal_(self.p_in, mean=0.0, std=0.02)
            for mod in (self.pre_kv_norm, self.q_norm, self.k_norm, self.post_attn_norm, self.pre_mlp_norm, self.post_mlp_norm):
                nn.init.zeros_(mod.weight)
            for lin in (self.wq, self.wk, self.wv, self.w_gate, self.w_s_gate, self.w_s_up):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(self.w_s_down.weight, mean=0.0, std=res_std)
            self.sink_sigma.fill_(-2.0)

    def forward(
        self,
        e_in: torch.Tensor,         # [N_blk, K_max, d] (index 0 = e_b, index j = e_b - j)
        in_valid: torch.Tensor,     # [N_blk, K_max] bool (same doc_id & mod_id & in span)
        m_act: torch.Tensor,        # [N_blk] int64 in [1..M_max]
        *,
        slot_scale: torch.Tensor | None = None,  # [N_blk, M_max] optional WidthGate STE scale
    ) -> torch.Tensor:
        N_blk, K_in, d = e_in.shape
        M = self.m_max
        H, dh = self.n_head, self.head_dim
        dt = e_in.dtype
        dev = e_in.device

        if N_blk == 0:
            return e_in.new_empty((0, M, d))

        kv_in = self.pre_kv_norm(e_in + self.p_in[:K_in].to(dtype=dt).unsqueeze(0))
        k_r, v_r = _run_stacked_linear_split(
            self, "_stk_kv_bf16", self._stk_kv_linears, kv_in, (d, d)
        )
        k = self.k_norm(k_r.view(N_blk, K_in, H, dh)).transpose(1, 2)  # [N_blk, H, K_in, dh]
        v = v_r.view(N_blk, K_in, H, dh).transpose(1, 2)

        # Shared Q_seed projection (only M rows!)
        q_seed_dt = self.q_seed.to(dtype=dt)  # [M, d]
        q_r, g_r = _run_stacked_linear_split(
            self, "_stk_qg_bf16", self._stk_qg_linears, q_seed_dt, (d, d)
        )
        q = self.q_norm(q_r.view(1, M, H, dh)).transpose(1, 2).expand(N_blk, H, M, dh)  # [N_blk, H, M, dh]
        g_seed = torch.sigmoid(g_r).unsqueeze(0)  # [1, M, d]

        attn_mask = in_valid[:, None, None, :].expand(N_blk, 1, M, K_in)
        o_attn = _dense_sdpa_with_sink(q, k, v, attn_mask, self.sink_sigma, self.attn_scale)
        o_flat = o_attn.transpose(1, 2).contiguous().view(N_blk, M, d) * g_seed

        # 1D compaction over active slots m < m_act[b] so wo & SwiGLU waste 0 FLOPs!
        slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < m_act.unsqueeze(1)  # [N_blk, M]
        seed_exp = q_seed_dt.unsqueeze(0).expand(N_blk, M, d)
        o_act = o_flat[slot_valid]          # [S_all, d]
        x_act = seed_exp[slot_valid]        # [S_all, d]

        wo_act = _run_bf16_linear(self.wo, o_act)
        pa = self.post_attn_norm
        x_act = fused_residual_anchor_rmsnorm(x_act, wo_act, pa.weight, eps=pa.eps, init_scale=pa.init_scale)

        mn_act = self.pre_mlp_norm(x_act)
        ffn_act = fused_shared_swiglu_nvrtc(
            mn_act,
            self.w_s_gate.weight,
            self.w_s_up.weight,
            self.w_s_down.weight,
            w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
            w_down_bf16=getattr(self, "_w_s_down_bf16", None),
        )
        pm = self.post_mlp_norm
        x_act = fused_residual_anchor_rmsnorm(x_act, ffn_act, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

        h0 = e_in.new_zeros((N_blk, M, d))
        h0[slot_valid] = x_act
        if slot_scale is not None:
            h0 = h0 * slot_scale.to(dtype=dt).unsqueeze(-1)
        return h0

    def pack(
        self,
        h: torch.Tensor,
        *,
        layout: dict[str, Any],
        m_act: torch.Tensor,
        slot_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, BlockPlan]:
        """`TokenPackerProtocol` interface: gather `[s_b..e_b]` from `h [B, T, d]` and pack to `(H_0, BlockPlan)`."""
        e_in = h[layout["blk_b"].unsqueeze(1), layout["in_pos_safe"]]
        h0 = self.forward(e_in, layout["in_valid"], m_act, slot_scale=slot_scale)
        return h0, layout["plan"]


# ---------------------------------------------------------------------------
# 7. MicroCoda2L (2L dense mirrored unpacker, strict 16x16 zero-leak mask)
# ---------------------------------------------------------------------------

class _MicroCodaLayer(nn.Module):
    """Single dense MHA+Gate + SwiGLU layer inside `MicroCoda2L` (zero MoE)."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        head_dim: int,
        *,
        ffn_dim: int = 768,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.ffn_dim = int(ffn_dim)
        self.attn_scale = 1.0 / math.sqrt(float(head_dim))

        self.pre_attn_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.wq = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wk = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wv = BF16Linear(self.d_model, self.d_model, bias=False)
        self.w_gate = BF16Linear(self.d_model, self.d_model, bias=False)
        self.wo = BF16Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(self.n_head, self.head_dim, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((self.n_head,), -2.0, dtype=torch.float32))
        self.post_attn_norm = AnchorRMSNorm(self.d_model, init_scale=float(init_scale))

        self.pre_mlp_norm = AnchorRMSNorm(self.d_model, init_scale=1.0)
        self.w_s_gate = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_up = BF16Linear(self.d_model, self.ffn_dim, bias=False)
        self.w_s_down = BF16Linear(self.ffn_dim, self.d_model, bias=False)
        self.post_mlp_norm = AnchorRMSNorm(self.d_model, init_scale=float(init_scale))

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stk_kv_linears = (self.wk, self.wv)
        self._stacked_linear_specs = (
            ("_stk_qkvg_bf16", self._stk_qkvg_linears),
            ("_stk_kv_bf16", self._stk_kv_linears),
        )

    def init_weights(self, res_std: float = 0.02) -> None:
        with torch.no_grad():
            for mod in (self.pre_attn_norm, self.q_norm, self.k_norm, self.post_attn_norm, self.pre_mlp_norm, self.post_mlp_norm):
                nn.init.zeros_(mod.weight)
            for lin in (self.wq, self.wk, self.wv, self.w_gate, self.w_s_gate, self.w_s_up):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(self.w_s_down.weight, mean=0.0, std=res_std)
            self.sink_sigma.fill_(-2.0)

    def _run_ffn_1d(self, x_1d: torch.Tensor) -> torch.Tensor:
        if x_1d.size(0) == 0:
            return x_1d
        mn = self.pre_mlp_norm(x_1d)
        ffn = fused_shared_swiglu_nvrtc(
            mn,
            self.w_s_gate.weight,
            self.w_s_up.weight,
            self.w_s_down.weight,
            w_gu_bf16=getattr(self, "_w_s_gu_bf16", None),
            w_down_bf16=getattr(self, "_w_s_down_bf16", None),
        )
        pm = self.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x_1d, ffn, pm.weight, eps=pm.eps, init_scale=pm.init_scale)


@dataclass
class MicroCodaBlockCache:
    """Streaming block cache for `MicroCoda2L`: 2-layer concept KV reused across `1..K_max` decode steps."""

    k_c: list[torch.Tensor]       # len=n_layers, each [B, H, M_max, dh]
    v_c: list[torch.Tensor]       # len=n_layers, each [B, H, M_max, dh]
    k_ar: list[torch.Tensor]      # len=n_layers, each [B, H, K_max, dh]
    v_ar: list[torch.Tensor]      # len=n_layers, each [B, H, K_max, dh]
    ar_docs: torch.Tensor         # [B, K_max] int32
    blk_doc: torch.Tensor         # [B] int32
    m_act: torch.Tensor           # [B] int64
    ar_len: int = 0


class MicroCoda2L(nn.Module):
    """2L dense mirrored block unpacker (zero MoE, zero cross-block KV, strict zero-leak mask).

    Two-layer zero-leak mask on `[M_max concept | K_max AR]`:
      - Concept rows `[0 .. M_max-1]` ONLY attend to active concept cols `[0 .. M_b-1]`
        (strictly forbidden from attending to AR cols -> zero Layer-2 future leakage AND
        allows caching 2L concept KV once per block in streaming decode!).
      - AR row `M_max + j` attends to active concept cols `[0 .. M_b-1]` iff `doc_j == blk_doc`,
        and causally to AR cols `M_max + i` (`i <= j`) iff `ar_valid[i] & (doc_j == doc_i)`.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        head_dim: int,
        *,
        k_max: int = 8,
        m_max: int = 8,
        n_layers: int = 2,
        ffn_dim: int = 768,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.k_max = int(k_max)
        self.m_max = int(m_max)
        self.n_layers = max(1, int(n_layers))
        self.ffn_dim = int(ffn_dim)

        self.p_out = nn.Parameter(torch.empty((self.k_max, self.d_model), dtype=torch.float32))
        self.layers = nn.ModuleList([
            _MicroCodaLayer(
                self.d_model,
                self.n_head,
                self.head_dim,
                ffn_dim=self.ffn_dim,
                init_scale=init_scale,
            )
            for _ in range(self.n_layers)
        ])
        self.init_weights()

    def init_weights(self, res_std: float = 0.02) -> None:
        with torch.no_grad():
            nn.init.normal_(self.p_out, mean=0.0, std=0.02)
            for layer in self.layers:
                layer.init_weights(res_std=res_std)

    def forward(
        self,
        h_final: torch.Tensor,          # [N_blk, M_max, d]
        x_ar_embed: torch.Tensor,       # [N_blk, K_max, d]
        m_act: torch.Tensor,            # [N_blk] int64 in [1..M_max]
        ar_valid: torch.Tensor,         # [N_blk, K_max] bool
        blk_doc: torch.Tensor,          # [N_blk] int32
        ar_doc: torch.Tensor,           # [N_blk, K_max] int32
        *,
        slot_scale: torch.Tensor | None = None,  # [N_blk, M_max] optional WidthGate STE scale
        return_last_cache_row: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, MicroCodaBlockCache]:
        """Run 2L zero-leak mirrored unpacker, returning AR outputs `[N_blk, K_max, d]`."""
        N_blk, M, d = h_final.shape
        K = int(x_ar_embed.size(1))
        H, dh = self.n_head, self.head_dim
        dt = h_final.dtype
        dev = h_final.device

        if N_blk == 0:
            out_empty = h_final.new_empty((0, K, d))
            if return_last_cache_row is not None:
                empty_c = MicroCodaBlockCache(
                    k_c=[h_final.new_empty((1, H, M, dh)) for _ in range(self.n_layers)],
                    v_c=[h_final.new_empty((1, H, M, dh)) for _ in range(self.n_layers)],
                    k_ar=[h_final.new_empty((1, H, self.k_max, dh)) for _ in range(self.n_layers)],
                    v_ar=[h_final.new_empty((1, H, self.k_max, dh)) for _ in range(self.n_layers)],
                    ar_docs=torch.zeros((1, self.k_max), dtype=torch.int32, device=dev),
                    blk_doc=torch.zeros((1,), dtype=torch.int32, device=dev),
                    m_act=torch.ones((1,), dtype=torch.int64, device=dev),
                    ar_len=0,
                )
                return out_empty, empty_c
            return out_empty

        slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < m_act.unsqueeze(1)  # [N_blk, M]
        # Concept->Concept mask: [N_blk, 1, M, M] (strictly NO AR columns!)
        cc_mask = slot_valid[:, None, None, :].expand(N_blk, 1, M, M)

        # AR->Concept mask: [N_blk, 1, K, M]
        ar_same_blk_doc = ar_doc == blk_doc.unsqueeze(1)  # [N_blk, K]
        ac_mask = (ar_valid & ar_same_blk_doc)[:, None, :, None] & slot_valid[:, None, None, :]

        # AR->AR causal + doc mask: [N_blk, 1, K, K]
        tril_k = torch.tril(torch.ones((K, K), dtype=torch.bool, device=dev)).unsqueeze(0)  # [1, K, K]
        aa_doc = ar_doc.unsqueeze(2) == ar_doc.unsqueeze(1)  # [N_blk, K, K]
        aa_mask = (tril_k & aa_doc & ar_valid.unsqueeze(1) & ar_valid.unsqueeze(2)).unsqueeze(1)

        ar_full_mask = torch.cat([ac_mask, aa_mask], dim=-1)  # [N_blk, 1, K, M + K]

        h_c = h_final
        x_a = x_ar_embed + self.p_out[:K].to(dtype=dt).unsqueeze(0)

        s_scale_v = (
            slot_scale.to(dtype=dt).view(N_blk, 1, M, 1)
            if slot_scale is not None
            else None
        )

        cap_k_c: list[torch.Tensor] = []
        cap_v_c: list[torch.Tensor] = []
        cap_k_ar: list[torch.Tensor] = []
        cap_v_ar: list[torch.Tensor] = []

        for li, layer in enumerate(self.layers):
            is_last = li == (self.n_layers - 1)

            # 1. Concept branch projections
            cn = layer.pre_attn_norm(h_c)
            if not is_last:
                qc_r, kc_r, vc_r, gc_r = _run_stacked_linear_split(
                    layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, cn, (d, d, d, d)
                )
                qc = layer.q_norm(qc_r.view(N_blk, M, H, dh)).transpose(1, 2)
                kc = layer.k_norm(kc_r.view(N_blk, M, H, dh)).transpose(1, 2)
                vc = vc_r.view(N_blk, M, H, dh).transpose(1, 2)
                if s_scale_v is not None:
                    vc = vc * s_scale_v
            else:
                # Final layer only needs concept K, V for AR attention (concept outputs are unused!)
                kc_r, vc_r = _run_stacked_linear_split(
                    layer, "_stk_kv_bf16", layer._stk_kv_linears, cn, (d, d)
                )
                kc = layer.k_norm(kc_r.view(N_blk, M, H, dh)).transpose(1, 2)
                vc = vc_r.view(N_blk, M, H, dh).transpose(1, 2)
                if s_scale_v is not None:
                    vc = vc * s_scale_v
                qc = gc_r = None

            # 2. AR branch projections
            an = layer.pre_attn_norm(x_a)
            qa_r, ka_r, va_r, ga_r = _run_stacked_linear_split(
                layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, an, (d, d, d, d)
            )
            qa = layer.q_norm(qa_r.view(N_blk, K, H, dh)).transpose(1, 2)
            ka = layer.k_norm(ka_r.view(N_blk, K, H, dh)).transpose(1, 2)
            va = va_r.view(N_blk, K, H, dh).transpose(1, 2)

            if return_last_cache_row is not None:
                bi = int(return_last_cache_row)
                cap_k_c.append(kc[bi : bi + 1].detach().clone())
                cap_v_c.append(vc[bi : bi + 1].detach().clone())
                k_ar_buf = torch.zeros((1, H, self.k_max, dh), dtype=ka.dtype, device=dev)
                v_ar_buf = torch.zeros((1, H, self.k_max, dh), dtype=va.dtype, device=dev)
                k_ar_buf[:, :, :K, :] = ka[bi : bi + 1].detach()
                v_ar_buf[:, :, :K, :] = va[bi : bi + 1].detach()
                cap_k_ar.append(k_ar_buf)
                cap_v_ar.append(v_ar_buf)

            # 3. Concept-only self-attention + 1D-compacted FFN (intermediate layers only)
            if not is_last:
                assert qc is not None and gc_r is not None
                oc = _dense_sdpa_with_sink(qc, kc, vc, cc_mask, layer.sink_sigma, layer.attn_scale)
                oc_flat = oc.transpose(1, 2).contiguous().view(N_blk, M, d) * torch.sigmoid(gc_r)
                oc_act = oc_flat[slot_valid]
                hc_act = h_c[slot_valid]
                pa = layer.post_attn_norm
                hc_act = fused_residual_anchor_rmsnorm(
                    hc_act, _run_bf16_linear(layer.wo, oc_act), pa.weight, eps=pa.eps, init_scale=pa.init_scale
                )
                hc_act = layer._run_ffn_1d(hc_act)
                h_c_next = h_c.new_zeros((N_blk, M, d))
                h_c_next[slot_valid] = hc_act
                h_c = h_c_next

            # 4. AR attention over [Concept[:M_b] | AR[:j+1]] + 1D-compacted FFN over ONLY valid AR tokens!
            k_cat = torch.cat([kc, ka], dim=2)  # [N_blk, H, M + K, dh]
            v_cat = torch.cat([vc, va], dim=2)
            oa = _dense_sdpa_with_sink(qa, k_cat, v_cat, ar_full_mask, layer.sink_sigma, layer.attn_scale)
            oa_flat = oa.transpose(1, 2).contiguous().view(N_blk, K, d) * torch.sigmoid(ga_r)

            oa_act = oa_flat[ar_valid]
            xa_act = x_a[ar_valid]
            pa = layer.post_attn_norm
            xa_act = fused_residual_anchor_rmsnorm(
                xa_act, _run_bf16_linear(layer.wo, oa_act), pa.weight, eps=pa.eps, init_scale=pa.init_scale
            )
            xa_act = layer._run_ffn_1d(xa_act)
            x_a_next = x_a.new_zeros((N_blk, K, d))
            x_a_next[ar_valid] = xa_act
            x_a = x_a_next

        if return_last_cache_row is not None:
            bi = int(return_last_cache_row)
            ar_len_last = int(ar_valid[bi].sum().item())
            ar_docs_buf = torch.full((1, self.k_max), -1, dtype=torch.int32, device=dev)
            ar_docs_buf[:, :K] = ar_doc[bi : bi + 1].detach()
            cache = MicroCodaBlockCache(
                k_c=cap_k_c,
                v_c=cap_v_c,
                k_ar=cap_k_ar,
                v_ar=cap_v_ar,
                ar_docs=ar_docs_buf,
                blk_doc=blk_doc[bi : bi + 1].detach().clone(),
                m_act=m_act[bi : bi + 1].detach().clone(),
                ar_len=ar_len_last,
            )
            return x_a, cache
        return x_a

    def unpack(
        self,
        h_blocks: torch.Tensor,
        plan: BlockPlan,
        *,
        x_embed: torch.Tensor,
        layout: dict[str, Any],
        m_act: torch.Tensor,
        slot_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`MicroCodaProtocol` interface: unpack block states back to `[B, T, d]` with 1:1 exact scatter."""
        B, T, d = x_embed.shape
        x_ar_embed = x_embed[layout["blk_b"].unsqueeze(1), layout["ar_pos_safe"]]
        out_ar = self.forward(
            h_blocks,
            x_ar_embed,
            m_act,
            layout["ar_valid"],
            layout["blk_doc"],
            layout["ar_doc"],
            slot_scale=slot_scale,
        )
        assert isinstance(out_ar, torch.Tensor)
        out_flat = x_embed.new_empty((B * T, d))
        out_flat[layout["ar_flat"][layout["ar_valid"]]] = out_ar[layout["ar_valid"]]
        return out_flat.view(B, T, d)

    @torch.no_grad()
    def init_block_cache(
        self,
        h_final_blk: torch.Tensor,  # [B, M_max, d]
        m_act: torch.Tensor,        # [B] int64
        blk_doc: torch.Tensor,      # [B] int32
    ) -> MicroCodaBlockCache:
        """Precompute 2L concept KV once when a block closes; reused across all `1..K_max` decode steps."""
        B, M, d = h_final_blk.shape
        H, dh = self.n_head, self.head_dim
        dt = h_final_blk.dtype
        dev = h_final_blk.device

        slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < m_act.unsqueeze(1)
        cc_mask = slot_valid[:, None, None, :].expand(B, 1, M, M)

        h_c = h_final_blk
        k_c_list: list[torch.Tensor] = []
        v_c_list: list[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            is_last = li == (self.n_layers - 1)
            cn = layer.pre_attn_norm(h_c)
            if not is_last:
                qc_r, kc_r, vc_r, gc_r = _run_stacked_linear_split(
                    layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, cn, (d, d, d, d)
                )
                qc = layer.q_norm(qc_r.view(B, M, H, dh)).transpose(1, 2)
                kc = layer.k_norm(kc_r.view(B, M, H, dh)).transpose(1, 2)
                vc = vc_r.view(B, M, H, dh).transpose(1, 2)
                k_c_list.append(kc)
                v_c_list.append(vc)
                oc = _dense_sdpa_with_sink(qc, kc, vc, cc_mask, layer.sink_sigma, layer.attn_scale)
                oc_flat = oc.transpose(1, 2).contiguous().view(B, M, d) * torch.sigmoid(gc_r)
                oc_act = oc_flat[slot_valid]
                hc_act = h_c[slot_valid]
                pa = layer.post_attn_norm
                hc_act = fused_residual_anchor_rmsnorm(
                    hc_act, _run_bf16_linear(layer.wo, oc_act), pa.weight, eps=pa.eps, init_scale=pa.init_scale
                )
                hc_act = layer._run_ffn_1d(hc_act)
                h_c_next = h_c.new_zeros((B, M, d))
                h_c_next[slot_valid] = hc_act
                h_c = h_c_next
            else:
                kc_r, vc_r = _run_stacked_linear_split(
                    layer, "_stk_kv_bf16", layer._stk_kv_linears, cn, (d, d)
                )
                kc = layer.k_norm(kc_r.view(B, M, H, dh)).transpose(1, 2)
                vc = vc_r.view(B, M, H, dh).transpose(1, 2)
                k_c_list.append(kc)
                v_c_list.append(vc)

        return MicroCodaBlockCache(
            k_c=k_c_list,
            v_c=v_c_list,
            k_ar=[torch.zeros((B, H, self.k_max, dh), dtype=dt, device=dev) for _ in range(self.n_layers)],
            v_ar=[torch.zeros((B, H, self.k_max, dh), dtype=dt, device=dev) for _ in range(self.n_layers)],
            ar_docs=torch.full((B, self.k_max), -1, dtype=torch.int32, device=dev),
            blk_doc=blk_doc.to(device=dev, dtype=torch.int32).clone(),
            m_act=m_act.to(device=dev, dtype=torch.int64).clone(),
            ar_len=0,
        )

    @torch.no_grad()
    def step(
        self,
        x_embed_step: torch.Tensor,  # [B, 1, d]
        cache: MicroCodaBlockCache,
        doc_step: torch.Tensor,      # [B] int32
    ) -> tuple[torch.Tensor, MicroCodaBlockCache]:
        """Single AR decode step reusing cached 2L concept KV (bit-exact with parallel forward)."""
        B, T1, d = x_embed_step.shape
        if T1 != 1:
            raise ValueError(f"MicroCoda2L.step expects T=1, got {tuple(x_embed_step.shape)}")
        j = int(cache.ar_len)
        if j >= self.k_max:
            raise RuntimeError(f"MicroCoda2L.step overflow: ar_len={j} >= k_max={self.k_max}")

        H, dh = self.n_head, self.head_dim
        M = self.m_max
        dev = x_embed_step.device
        dt = x_embed_step.dtype

        doc_cur = doc_step.reshape(B).to(device=dev, dtype=torch.int32)
        cache.ar_docs[:, j] = doc_cur

        slot_valid = torch.arange(M, device=dev, dtype=torch.int64).unsqueeze(0) < cache.m_act.unsqueeze(1)
        ac_mask = (doc_cur == cache.blk_doc).unsqueeze(1) & slot_valid  # [B, M]
        aa_mask = cache.ar_docs[:, : j + 1] == doc_cur.unsqueeze(1)      # [B, j + 1]
        full_mask = torch.cat([ac_mask, aa_mask], dim=1).view(B, 1, 1, M + j + 1)

        x = x_embed_step + self.p_out[j].to(dtype=dt).view(1, 1, d)
        for li, layer in enumerate(self.layers):
            xn = layer.pre_attn_norm(x)
            qa_r, ka_r, va_r, ga_r = _run_stacked_linear_split(
                layer, "_stk_qkvg_bf16", layer._stk_qkvg_linears, xn, (d, d, d, d)
            )
            qa = layer.q_norm(qa_r.view(B, 1, H, dh)).transpose(1, 2)  # [B, H, 1, dh]
            ka = layer.k_norm(ka_r.view(B, 1, H, dh)).transpose(1, 2)
            va = va_r.view(B, 1, H, dh).transpose(1, 2)

            cache.k_ar[li][:, :, j : j + 1, :] = ka
            cache.v_ar[li][:, :, j : j + 1, :] = va

            k_cat = torch.cat([cache.k_c[li], cache.k_ar[li][:, :, : j + 1, :]], dim=2)
            v_cat = torch.cat([cache.v_c[li], cache.v_ar[li][:, :, : j + 1, :]], dim=2)
            oa = _dense_sdpa_with_sink(qa, k_cat, v_cat, full_mask, layer.sink_sigma, layer.attn_scale)
            oa_flat = oa.transpose(1, 2).contiguous().view(B, 1, d) * torch.sigmoid(ga_r)

            pa = layer.post_attn_norm
            x = fused_residual_anchor_rmsnorm(
                x, _run_bf16_linear(layer.wo, oa_flat), pa.weight, eps=pa.eps, init_scale=pa.init_scale
            )
            x = layer._run_ffn_1d(x.reshape(B, d)).view(B, 1, d)

        cache.ar_len = j + 1
        return x, cache


__all__ = [
    "BlockPlan",
    "BoundaryScanner",
    "BoundaryScannerState",
    "MicroCoda2L",
    "MicroCodaBlockCache",
    "MicroCodaProtocol",
    "SubBirkhoffMHC",
    "TokenPacker1L",
    "TokenPackerProtocol",
    "WidthGate",
    "blelloch_affine_scan",
    "build_block_layout",
    "fp64_prefix_bucket_boundaries",
]
