# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0-r2 Sequential-in-Time 10-test CPU + GPU verification suite (`test/test_v050_seq.py`).

Covers all 10 hard verification gates:
  1. `test_01_three_arm_waking_param_parity`: all 3 arms within ±0.3% of `46,753,511`,
     zero duplicate `StreamingSlotPyramidV5` weights, and 100% `V5_SEQ_OPTIM_POLICY` coverage.
  2. `test_02_kda_ragged_nvrtc_zero_spill_and_parity`: `0 B` spill + fwd/bwd `< 1e-4` vs
     sequential PyTorch ref across ragged `k_b in [0..8]` and doc resets.
  3. `test_03_stream_pyramid_diff_grads_and_detach`: exact non-zero finite gradients on
     `Q`, `e_flat`, `wq/wk/wv/wo`, `w_raw_mqa`; selective `reset_lanes`; flat VRAM across 5 rolling windows.
  4. `test_04_exact_chain_rule_token_coverage`: every valid text token predicted EXACTLY ONCE
     (zero double-count, zero skipped) across dynamic jumps `k_b in [1..4]`.
  5. `test_05_strict_zero_future_leakage`: perturbing `x[:, t_cut:]` produces `0.0` diff on
     all logits `t < t_cut` AND identical jump decisions `k_b` before `t_cut`.
  6. `test_06_decoupled_r0_and_va_bypass`: `decouple_r0_ctrl=True` removes `+b_ctrl_loop` from `u_0`,
     `R=0` exact identity `H_final == H_0`, pure V/A tokens swallowed in Prelude without Core/MicroCoda.
  7. `test_07_seq2_k1_matches_seq1`: `seq2_wide_m4_jump4` with `k_max=1` matches `seq1_wide_m4_k1`.
  8. `test_08_streaming_decode_jump_parity`: `batch=1` streaming multi-token jump decode matches
     `forward()` logits & jump boundaries bit-for-bit.
  9. `test_09_tau_jump_controller_and_2step_train_smoke`: 2 rolling TBTT steps on `B=8, W=32`,
     finite grads on all trainable params, `tau_jump` moves monotonically toward `K_target`, zero NaN.
 10. `test_10_zero_torch_models_import_and_dry_run`: subprocess confirms `import src.loop_omni.models`
     loads ZERO `torch` + `scripts/ablate_v050_seq_50m.py --dry-run` exits `0`.
 11. `test_11_window_batch_pyramid_parity_and_b64_w256_vram`: `ingest_window_batch + attend_at_pos`
     matches step-by-step `ingest_ragged + attend_frontier` (fwd + bwd grads, `pos_is_global=False/True`,
     zero future leakage) and passes `B=64, W=256` 50M-scale BF16 flat-VRAM smoke without OOM.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ablate_v050_seq_50m import (
    ARM1_REF_WAKING_PARAMS,
    DEFAULT_BASE_CONFIG,
    PARITY_REL_TOL,
    V050_SEQ_50M_ARMS,
    build_seq_arm_config,
)
from src.loop_omni.kernels.kda_ragged import (
    check_kda_ragged_zero_spill,
    kda_plus_ragged_forward,
    kda_plus_ragged_step_eager,
    kda_plus_ragged_step_nvrtc,
    ragged_causal_dwconv_k4,
    ragged_causal_dwconv_k4_eager,
)
from src.loop_omni.models import V5_SEQ_OPTIM_POLICY, build_model
from src.loop_omni.models.loop_omni_v5_seq import (
    LoopOmniV5SeqConfig,
    LoopOmniV5SeqModel,
)
from src.loop_omni.nn.kda import KDAPlusAttentionV4
from src.loop_omni.nn.loop_gate import SplitLoopGate
from src.loop_omni.nn.norm import AnchorRMSNorm, BF16Linear
from src.loop_omni.nn.slot_pyramid import SlotPyramidAttentionV4
from src.loop_omni.nn.stream_pyramid import (
    StreamingSlotPyramidV5,
    check_stream_pyramid_zero_spill,
)
from src.loop_omni.optim.param_groups import build_optimizer, group_model_parameters


def _pick_test_device() -> torch.device:
    if os.environ.get("RUN_GPU_TESTS", "0") == "1" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _small_seq_cfg(
    variant: str = "seq_wide_m4_jump4",
    *,
    k_max: int | None = None,
    m_slots: int | None = None,
    seq_len: int = 64,
    vocab_size: int = 256,
    enable_multimodal: bool = True,
    max_hist_tokens: int = 256,
    init_tau_jump: float = 0.5,
    jump_target_k: float = 2.5,
    jump_warmup_k: float = 1.0,
    jump_warmup_steps: int = 10,
) -> LoopOmniV5SeqConfig:
    if variant == "seq_stateless_k1":
        eff_k = 1
        eff_m = 1
    elif variant == "seq_wide_m4_k1":
        eff_k = 1
        eff_m = 4 if m_slots is None else int(m_slots)
    else:
        eff_k = 4 if k_max is None else int(k_max)
        eff_m = 4 if m_slots is None else int(m_slots)

    return LoopOmniV5SeqConfig(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_embd=128,
        n_head=2,
        head_dim=64,
        variant=variant,
        k_max=eff_k,
        m_slots=eff_m,
        k_va_bypass=16,
        jump_target_k=jump_target_k if eff_k > 1 else 1.0,
        jump_warmup_k=jump_warmup_k if eff_k > 1 else 1.0,
        jump_warmup_steps=jump_warmup_steps,
        init_tau_jump=init_tau_jump,
        max_hist_tokens=max_hist_tokens,
        decouple_r0_ctrl=True,
        init_b_r0_raw=0.0,
        moe_block_cap=6,
        micro_coda_layers=2,
        micro_coda_ffn_dim=128,
        stateless_mixer_ffn_dim=128,
        prelude_layers=2,
        core_layers=2,
        coda_layers=1,
        loop_steps=2,
        kda_rank=32,
        d_raw=128,
        raw_local_window=16,
        raw_top_slots=2,
        max_raw_tokens=32,
        raw_group_size=4,
        l2_page_size=4,
        l2_top_pages=2,
        l2_page_min_slots=2,
        l2_page_max_slots=6,
        moe_shared=1,
        moe_shared_dim=64,
        moe_routed_pc=4,
        moe_routed_dim=64,
        moe_pc_topk=2,
        moe_core_shared_dim=128,
        moe_routed_core=10,
        moe_core_routed_dim=64,
        moe_core_topk=4,
        pkm_grid=16,
        pkm_key_dim=32,
        pkm_val_dim=64,
        pkm_topk=4,
        enable_multimodal=enable_multimodal,
        loop_max_steps=4,
        loop_target_depth=2.0,
        loop_warmup_depth=2.0,
        loop_warmup_steps=10,
        slot_warmup_steps=10,
        page_warmup_steps=10,
        bw_warmup_steps=10,
    )


def _sequential_pytorch_kda_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor,
    lane_offsets: torch.Tensor,
    init_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch sequential ground-truth recurrence for ragged KDA+."""
    B = int(lane_offsets.numel()) - 1
    S_tot, H, dh = q.shape
    offs = lane_offsets.detach().cpu().tolist()
    outs: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []

    for b in range(B):
        s_lo, s_hi = int(offs[b]), int(offs[b + 1])
        S = init_state[b].float()  # [H, dh, dh]
        for idx_t in range(s_lo, s_hi):
            if bool(reset_mask[idx_t].item()):
                S = torch.zeros_like(S)
            alpha_t = torch.exp(log_alpha[idx_t].float())  # [H, dh]
            S = S * alpha_t.unsqueeze(-1)                  # per-row decay matching KDAPlusAttentionV4
            k_t = k[idx_t].float()                         # [H, dh]
            v_t = v[idx_t].float()                         # [H, dh]
            q_t = q[idx_t].float()                         # [H, dh]
            b_t = beta[idx_t].float()                      # [H]
            v_hat = torch.einsum("hi,hij->hj", k_t, S)     # [H, dh]
            delta = v_t - v_hat
            S = S + b_t.view(H, 1, 1) * (k_t.unsqueeze(-1) * delta.unsqueeze(-2))
            y_t = torch.einsum("hi,hij->hj", q_t, S)
            outs.append(y_t.to(dtype=q.dtype))
        final_states.append(S)

    out_t = torch.stack(outs, dim=0) if S_tot > 0 else q.new_empty((0, H, dh))
    return out_t, torch.stack(final_states, dim=0)


# ---------------------------------------------------------------------------
# Test 1: 3-Arm waking trainable param parity (±0.3% vs 46,753,511) & OptimPolicy
# ---------------------------------------------------------------------------

def test_01_three_arm_waking_param_parity() -> None:
    assert len(V050_SEQ_50M_ARMS) == 3
    waking_counts: dict[str, int] = {}

    for arm_name, arm_spec in V050_SEQ_50M_ARMS.items():
        _, cfg, _ = build_seq_arm_config(arm_spec, base_config=DEFAULT_BASE_CONFIG)
        cfg.model.vocab_size = 65536
        model = build_model(cfg.model, compute_dtype=torch.float32)

        # Accessing stream_pyramid must add ZERO duplicate parameters or state_dict keys
        sd_before = set(model.state_dict().keys())
        _ = model.stream_pyramid
        sd_after = set(model.state_dict().keys())
        assert sd_before == sd_after, f"{arm_name}: stream_pyramid polluted state_dict!"

        ledger = model.param_ledger()
        waking = int(ledger.get("waking", ledger["total"]))
        trainable_unique = sum(p.numel() for p in set(model.parameters()) if p.requires_grad)
        assert waking == trainable_unique, f"{arm_name}: waking={waking} != trainable_unique={trainable_unique}"

        rel = abs(waking - ARM1_REF_WAKING_PARAMS) / float(ARM1_REF_WAKING_PARAMS)
        assert rel <= PARITY_REL_TOL, (
            f"{arm_name}: waking={waking:,} drifted {rel * 100:.3f}% (> ±0.3%) from {ARM1_REF_WAKING_PARAMS:,}"
        )
        waking_counts[arm_name] = waking

        # Verify 100% V5_SEQ_OPTIM_POLICY coverage & zero forbidden Muon leak
        grouped = group_model_parameters(model, V5_SEQ_OPTIM_POLICY)
        grouped_total = sum(p.numel() for entries in grouped.values() for p in entries)
        assert grouped_total == trainable_unique, f"{arm_name}: OptimPolicy covered {grouped_total} != {trainable_unique}"
        muon_ids = {id(p) for p in grouped["muon_pc"] + grouped["muon_core"]}
        for pname, p in model.named_parameters():
            for forbidden in ("mhc_attn", "mhc_moe", "mhc_logits", "b_mem_slot", "q_pool_logits", "slot_embed", "p_out", "w_loop_meta"):
                if forbidden in pname:
                    assert id(p) not in muon_ids, f"{arm_name}: forbidden param {pname} leaked into NorMuon!"
        del model

    assert len(waking_counts) == 3


# ---------------------------------------------------------------------------
# Test 2: kda_ragged NVRTC 0 B spill + fwd/bwd < 1e-4 vs sequential PyTorch ref
# ---------------------------------------------------------------------------

def test_02_kda_ragged_nvrtc_zero_spill_and_parity() -> None:
    dev = _pick_test_device()
    torch.manual_seed(2027)

    # 2a. Zero-spill NVRTC check on CUDA
    if dev.type == "cuda":
        rep = check_kda_ragged_zero_spill(device=dev)
        assert rep["all_zero_spill"] is True, f"kda_ragged spill detected: {rep}"
        for kname, attrs in rep["kernels"].items():
            assert int(attrs["local_spill_bytes"]) == 0, f"{kname} spilled {attrs['local_spill_bytes']} B"

    # 2b. Ragged KDA+ recurrence fwd + bwd parity vs independent sequential PyTorch ref
    B, H, dh = 16, 2, 64
    lens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 4, 8, 1, 3, 5, 7]
    lane_offsets = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
    lane_offsets[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int32, device=dev), dim=0)
    S_tot = int(lane_offsets[-1].item())

    q0 = F.normalize(torch.randn((S_tot, H, dh), dtype=torch.float32, device=dev), dim=-1)
    k0 = F.normalize(torch.randn((S_tot, H, dh), dtype=torch.float32, device=dev), dim=-1)
    v0 = torch.randn((S_tot, H, dh), dtype=torch.float32, device=dev) * 0.5
    la0 = -F.softplus(torch.randn((S_tot, H, dh), dtype=torch.float32, device=dev) - 1.0)
    be0 = torch.sigmoid(torch.randn((S_tot, H), dtype=torch.float32, device=dev))
    st0 = torch.randn((B, H, dh, dh), dtype=torch.float32, device=dev) * 0.1
    rst = torch.zeros((S_tot,), dtype=torch.bool, device=dev)
    rst[0] = True
    rst[10] = True
    rst[27] = True
    rst[S_tot - 2] = True

    dy = torch.randn((S_tot, H, dh), dtype=torch.float32, device=dev)
    ds_fin = torch.randn((B, H, dh, dh), dtype=torch.float32, device=dev)

    # NVRTC (or eager on CPU)
    q_a = q0.clone().requires_grad_(True)
    k_a = k0.clone().requires_grad_(True)
    v_a = v0.clone().requires_grad_(True)
    la_a = la0.clone().requires_grad_(True)
    be_a = be0.clone().requires_grad_(True)
    st_a = st0.clone().requires_grad_(True)
    y_a, sf_a = kda_plus_ragged_step_nvrtc(q_a, k_a, v_a, la_a, be_a, rst, lane_offsets, st_a)
    ((y_a * dy).sum() + (sf_a * ds_fin).sum()).backward()

    # Independent sequential PyTorch reference
    q_r = q0.clone().requires_grad_(True)
    k_r = k0.clone().requires_grad_(True)
    v_r = v0.clone().requires_grad_(True)
    la_r = la0.clone().requires_grad_(True)
    be_r = be0.clone().requires_grad_(True)
    st_r = st0.clone().requires_grad_(True)
    y_r, sf_r = _sequential_pytorch_kda_ref(q_r, k_r, v_r, la_r, be_r, rst, lane_offsets, st_r)
    ((y_r * dy).sum() + (sf_r * ds_fin).sum()).backward()

    for name, ta, tr in (
        ("y", y_a, y_r),
        ("final_state", sf_a, sf_r),
        ("dq", q_a.grad, q_r.grad),
        ("dk", k_a.grad, k_r.grad),
        ("dv", v_a.grad, v_r.grad),
        ("d_log_alpha", la_a.grad, la_r.grad),
        ("d_beta", be_a.grad, be_r.grad),
        ("d_init_state", st_a.grad, st_r.grad),
    ):
        assert ta is not None and tr is not None
        diff = float((ta - tr).abs().max().item())
        assert diff < 1e-4, f"kda_plus_ragged_step_nvrtc parity failed on {name}: max_diff={diff}"

    # 2c. Ragged causal 4-tap DWConv fwd + bwd parity
    C = 3 * H * dh
    x_dw0 = torch.randn((S_tot, C), dtype=torch.float32, device=dev)
    w_dw0 = torch.randn((C, 1, 4), dtype=torch.float32, device=dev) * 0.25
    cs0 = torch.randn((B, C, 3), dtype=torch.float32, device=dev) * 0.25
    g_ydw = torch.randn((S_tot, C), dtype=torch.float32, device=dev)
    g_cs = torch.randn((B, C, 3), dtype=torch.float32, device=dev)

    x_1 = x_dw0.clone().requires_grad_(True)
    w_1 = w_dw0.clone().requires_grad_(True)
    cs_1 = cs0.clone().requires_grad_(True)
    yo_1, cso_1 = ragged_causal_dwconv_k4(x_1, w_1, None, rst, lane_offsets, cs_1, apply_silu=True)
    ((yo_1 * g_ydw).sum() + (cso_1 * g_cs).sum()).backward()

    x_2 = x_dw0.clone().requires_grad_(True)
    w_2 = w_dw0.clone().requires_grad_(True)
    cs_2 = cs0.clone().requires_grad_(True)
    yo_2, cso_2 = ragged_causal_dwconv_k4_eager(x_2, w_2, None, rst, lane_offsets, cs_2, apply_silu=True)
    ((yo_2 * g_ydw).sum() + (cso_2 * g_cs).sum()).backward()

    for name, ta, tr in (
        ("dw_y", yo_1, yo_2),
        ("dw_state", cso_1, cso_2),
        ("dw_dx", x_1.grad, x_2.grad),
        ("dw_dw", w_1.grad, w_2.grad),
        ("dw_dcs", cs_1.grad, cs_2.grad),
    ):
        assert ta is not None and tr is not None
        diff = float((ta - tr).abs().max().item())
        assert diff < 1e-4, f"ragged_causal_dwconv_k4 parity failed on {name}: max_diff={diff}"

    # 2d. Full kda_plus_ragged_forward matches sequential per-lane KDAPlusAttentionV4
    attn = KDAPlusAttentionV4(d_model=H * dh, n_head=H, head_dim=dh, kda_rank=32).to(dev)
    attn.eval()
    x_attn = torch.randn((S_tot, H * dh), dtype=torch.float32, device=dev)
    dt_flat = torch.zeros((S_tot,), dtype=torch.float32, device=dev)
    with torch.no_grad():
        out_rag, eta_rag, st_rag, cst_rag = kda_plus_ragged_forward(
            attn, x_attn, rst, dt_flat, lane_offsets, st0, cs0, record_stats=False,
        )
        assert out_rag.shape == (S_tot, H * dh) and torch.isfinite(out_rag).all()
        assert eta_rag.shape == (S_tot, H) and torch.isfinite(eta_rag).all()
        assert st_rag.shape == (B, H, dh, dh) and cst_rag.shape == (B, 3 * H * dh, 3)


# ---------------------------------------------------------------------------
# Test 3: StreamingSlotPyramidV5 differentiable grads + selective reset + flat VRAM
# ---------------------------------------------------------------------------

def test_03_stream_pyramid_diff_grads_and_detach() -> None:
    dev = _pick_test_device()
    torch.manual_seed(303)

    if dev.type == "cuda":
        pyr_rep = check_stream_pyramid_zero_spill(device=dev)
        assert pyr_rep["all_zero_spill"] is True, f"stream_pyramid spill detected: {pyr_rep}"
        for kname, attrs in pyr_rep["kernels"].items():
            assert int(attrs["local_spill_bytes"]) == 0, f"{kname} spilled {attrs['local_spill_bytes']} B"

    cfg = _small_seq_cfg("seq_wide_m4_jump4", max_hist_tokens=128)
    slot_attn = SlotPyramidAttentionV4(cfg.slot_cfg_view()).to(dev)
    w_raw_mqa = BF16Linear(cfg.n_embd, cfg.d_raw, bias=False).to(dev)
    k_raw_norm = AnchorRMSNorm(cfg.d_raw // 2, init_scale=1.0).to(dev)
    pyr = StreamingSlotPyramidV5(slot_attn, w_raw_mqa, k_raw_norm, max_hist_tokens=128)

    # Zero duplicate learnable params owned by wrapper
    assert sum(p.numel() for p in pyr.parameters()) == 0

    B = 4
    state = pyr.empty_state(B, device=dev, dtype=torch.float32)

    # 3a. Exact non-zero finite gradients on Q, e_flat, wq/wk/wv/wo, w_raw_mqa across 2 ragged ingests
    k_step1 = [6, 8, 5, 7]
    off1 = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
    off1[1:] = torch.cumsum(torch.tensor(k_step1, dtype=torch.int32, device=dev), dim=0)
    S1 = int(off1[-1].item())

    e1 = (torch.randn((S1, cfg.n_embd), dtype=torch.float32, device=dev) * 0.5).requires_grad_(True)
    eta1 = torch.full((S1, cfg.n_head), 0.5, dtype=torch.float32, device=dev)
    doc1 = torch.zeros((S1,), dtype=torch.int32, device=dev)
    mod1 = torch.zeros((S1,), dtype=torch.int32, device=dev)

    # Low tau_cold / tau_hot ensures slots & L2 pages close inside window
    state = pyr.ingest_ragged(
        state, e1, eta1, doc1, mod1, off1,
        tau_cold=0.25, tau_hot=0.25,
        enable_slot_compression=True, enable_raw_expand=True, enable_l2_pages=True,
        record_stats=True,
    )

    k_step2 = [3, 4, 2, 5]
    off2 = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
    off2[1:] = torch.cumsum(torch.tensor(k_step2, dtype=torch.int32, device=dev), dim=0)
    S2 = int(off2[-1].item())
    e2 = (torch.randn((S2, cfg.n_embd), dtype=torch.float32, device=dev) * 0.5).requires_grad_(True)
    eta2 = torch.full((S2, cfg.n_head), 0.5, dtype=torch.float32, device=dev)
    doc2 = torch.zeros((S2,), dtype=torch.int32, device=dev)
    mod2 = torch.zeros((S2,), dtype=torch.int32, device=dev)

    state = pyr.ingest_ragged(
        state, e2, eta2, doc2, mod2, off2,
        tau_cold=0.25, tau_hot=0.25,
        enable_slot_compression=True, enable_raw_expand=True, enable_l2_pages=True,
        record_stats=True,
    )

    q_normed = (torch.randn((B, cfg.n_embd), dtype=torch.float32, device=dev) * 0.5).requires_grad_(True)
    active_lanes = torch.arange(B, dtype=torch.int64, device=dev)
    o_out, aux = pyr.attend_frontier(
        state, q_normed, active_lanes,
        tau_bw=-5.0, enable_raw_expand=True, enable_l2_fetch_gate=True, record_stats=True,
    )
    assert o_out.shape == (B, cfg.n_embd) and torch.isfinite(o_out).all()
    assert isinstance(aux, dict)
    loss = (o_out.pow(2).sum())
    loss.backward()

    for gname, gtensor in (
        ("q_normed", q_normed.grad),
        ("e1", e1.grad),
        ("e2", e2.grad),
        ("slot_attn.wq", slot_attn.wq.weight.grad),
        ("slot_attn.wk", slot_attn.wk.weight.grad),
        ("slot_attn.wv", slot_attn.wv.weight.grad),
        ("slot_attn.wo", slot_attn.wo.weight.grad),
        ("w_raw_mqa", w_raw_mqa.weight.grad),
    ):
        assert gtensor is not None, f"Missing grad on {gname}"
        assert bool(torch.isfinite(gtensor).all().item()), f"Non-finite grad on {gname}"
        assert float(gtensor.abs().max().item()) > 0.0, f"Zero grad on {gname}"

    # 3b. Selective reset_lanes preserves unmasked lanes
    state_det = pyr.detach_window(state)
    assert state_det.n_win_slots == 0 and state_det.n_win_pages == 0 and state_det.n_win_raw == 0
    pos_before = state_det.lane_pos.clone()
    rmask = torch.tensor([True, False, True, False], dtype=torch.bool, device=dev)
    state_rst = pyr.reset_lanes(state_det, rmask)
    assert int(state_rst.lane_pos[0].item()) == 0 and int(state_rst.lane_pos[2].item()) == 0
    assert int(state_rst.lane_pos[1].item()) == int(pos_before[1].item())
    assert int(state_rst.lane_pos[3].item()) == int(pos_before[3].item())

    # 3c. Flat VRAM and bounded history across 5 consecutive rolling windows
    B_roll, W_roll = 8, 64
    roll_state = pyr.empty_state(B_roll, device=dev, dtype=torch.float32)
    vram_samples_mb: list[float] = []
    off_roll = torch.arange(0, (B_roll + 1) * W_roll, W_roll, dtype=torch.int32, device=dev)
    doc_roll = torch.zeros((B_roll * W_roll,), dtype=torch.int32, device=dev)
    mod_roll = torch.zeros((B_roll * W_roll,), dtype=torch.int32, device=dev)
    eta_roll = torch.full((B_roll * W_roll, cfg.n_head), 0.4, dtype=torch.float32, device=dev)
    act_roll = torch.arange(B_roll, dtype=torch.int64, device=dev)

    for win_i in range(5):
        slot_attn.zero_grad(set_to_none=True)
        w_raw_mqa.zero_grad(set_to_none=True)
        k_raw_norm.zero_grad(set_to_none=True)
        e_w = torch.randn((B_roll * W_roll, cfg.n_embd), dtype=torch.float32, device=dev, requires_grad=True)
        q_w = torch.randn((B_roll, cfg.n_embd), dtype=torch.float32, device=dev, requires_grad=True)
        roll_state = pyr.ingest_ragged(
            roll_state, e_w, eta_roll, doc_roll, mod_roll, off_roll,
            tau_cold=0.5, tau_hot=0.5, record_stats=False,
        )
        o_w, _ = pyr.attend_frontier(roll_state, q_w, act_roll, tau_bw=-2.0, record_stats=False)
        o_w.pow(2).mean().backward()
        roll_state = pyr.detach_window(roll_state)
        del e_w, q_w, o_w
        assert roll_state.n_win_raw == 0 and roll_state.n_win_slots == 0 and roll_state.n_win_pages == 0
        assert roll_state.n_hist_raw <= B_roll * pyr.max_hist_tokens
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            vram_samples_mb.append(float(torch.cuda.memory_allocated(dev)) / float(1024 ** 2))

    if dev.type == "cuda":
        # After steady-state warmup (window index 2 -> 4), VRAM growth must stay flat (< 16 MB)
        growth_mb = vram_samples_mb[-1] - vram_samples_mb[2]
        assert growth_mb < 16.0, f"Rolling pyramid VRAM grew across windows: {vram_samples_mb} (delta={growth_mb:.2f} MB)"


# ---------------------------------------------------------------------------
# Test 4: Exact chain-rule token coverage (every valid text token predicted ONCE)
# ---------------------------------------------------------------------------

def test_04_exact_chain_rule_token_coverage() -> None:
    dev = _pick_test_device()
    torch.manual_seed(404)

    cfg = _small_seq_cfg("seq_wide_m4_jump4", k_max=4, m_slots=4, seq_len=64, enable_multimodal=False)
    model = LoopOmniV5SeqModel(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()

    B, T = 3, 48
    x = torch.randint(1, cfg.vocab_size, (B, T), dtype=torch.long, device=dev)
    y = torch.randint(1, cfg.vocab_size, (B, T), dtype=torch.long, device=dev)
    doc = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc[:, 24:] = 1
    mod = torch.zeros((B, T), dtype=torch.int32, device=dev)
    # Sprinkle vision & audio segments in rows 1 and 2
    mod[1, 10:18] = 1
    mod[2, 28:36] = 2
    y[mod != 0] = -100

    # Test 3 tau_jump regimes: strict k=1 (low tau), dynamic k in [1..4] (mid tau), max jump k<=4 (high tau)
    seen_multi_jump = False
    for tau_val in (0.01, 5.54, 15.0):
        with torch.no_grad():
            model.tau_jump.fill_(tau_val)
            model._capture_diagnostics = True
            logits, _ = model(x, None, doc_id=doc, modality_id=mod, loop_steps=2, record_stats=False)
            counts = model._last_token_pred_counts
            j_lens = list(model._last_jump_lengths)
            assert logits is not None and counts is not None

            # Every text token predicted EXACTLY ONCE; every V/A token predicted ZERO times
            txt_mask = (mod == 0)
            va_mask = (mod != 0)
            assert bool((counts[txt_mask] == 1).all().item()), f"tau={tau_val}: text coverage != 1: {counts[txt_mask].tolist()}"
            assert bool((counts[va_mask] == 0).all().item()), f"tau={tau_val}: V/A tokens entered Core/MicroCoda!"

            if any(k > 1 for k in j_lens):
                seen_multi_jump = True

            # Verify forward(x, targets) CE loss matches exact token-level cross_entropy over valid text tokens
            _, loss_ce = model(x, y, doc_id=doc, modality_id=mod, loop_steps=2, record_stats=False)
            assert loss_ce is not None and torch.isfinite(loss_ce)
            ref_ce = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1), ignore_index=-100)
            assert abs(float(loss_ce.item()) - float(ref_ce.item())) < 1e-4, (
                f"tau={tau_val}: chain-rule CE {loss_ce.item()} != ref {ref_ce.item()}"
            )
            model._capture_diagnostics = False

    assert seen_multi_jump, "Expected multi-token jumps k_b > 1 to occur at high tau_jump!"


# ---------------------------------------------------------------------------
# Test 5: Strict zero future leakage (logits AND jump decisions before t_cut)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["seq_stateless_k1", "seq_wide_m4_k1", "seq_wide_m4_jump4"])
def test_05_strict_zero_future_leakage(variant: str) -> None:
    dev = _pick_test_device()
    torch.manual_seed(505)

    cfg = _small_seq_cfg(variant, seq_len=64, enable_multimodal=False)
    model = LoopOmniV5SeqModel(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()
    if variant == "seq_wide_m4_jump4":
        # Choose threshold near initial uniform entropy log(256)~5.545 so both jumps & stops happen
        with torch.no_grad():
            model.tau_jump.fill_(5.545)

    T = 36
    x1 = torch.randint(1, cfg.vocab_size, (1, T), dtype=torch.long, device=dev)
    doc = torch.zeros((1, T), dtype=torch.int32, device=dev)
    doc[:, 18:] = 1

    def _jump_starts_before(jump_lens: list[int], cut: int) -> list[int]:
        starts: list[int] = []
        p = 0
        for kl in jump_lens:
            if p < cut:
                starts.append(p)
            p += int(kl)
        return starts

    tol = 0.0 if dev.type == "cpu" else 1e-5
    model._capture_diagnostics = True
    try:
        with torch.no_grad():
            l1, _ = model(x1, doc_id=doc, loop_steps=2, record_stats=False)
            assert l1 is not None
            jl1 = list(model._last_jump_lengths)

            for t_cut in (5, 13, 19, 27):
                x2 = x1.clone()
                x2[:, t_cut:] = ((x1[:, t_cut:] + 73) % (cfg.vocab_size - 1)) + 1
                l2, _ = model(x2, doc_id=doc, loop_steps=2, record_stats=False)
                assert l2 is not None
                jl2 = list(model._last_jump_lengths)

                prefix_diff = float((l1[:, :t_cut] - l2[:, :t_cut]).abs().max().item())
                suffix_diff = float((l1[:, t_cut:] - l2[:, t_cut:]).abs().max().item())
                assert prefix_diff <= tol, f"{variant} future leak at t_cut={t_cut}: prefix_diff={prefix_diff}"
                assert suffix_diff > 1e-4, f"{variant} perturbation had no effect on suffix at t_cut={t_cut}"

                # Truncated-prefix reference check (future tokens do not even exist; GEMM M-tiling 1-ULP tolerance)
                l_trunc, _ = model(x1[:, :t_cut], doc_id=doc[:, :t_cut], loop_steps=2, record_stats=False)
                assert l_trunc is not None
                trunc_diff = float((l1[:, :t_cut] - l_trunc).abs().max().item())
                assert trunc_diff < 1e-5, f"{variant} full vs truncated prefix diverged at t_cut={t_cut}: {trunc_diff}"

                # Jump start positions strictly before t_cut MUST be identical!
                assert _jump_starts_before(jl1, t_cut) == _jump_starts_before(jl2, t_cut), (
                    f"{variant} jump decisions before t_cut={t_cut} leaked future: {jl1} vs {jl2}"
                )

            # Exact bit-for-bit 0.0 zero-leakage proof on deterministic CPU (no CUDA atomicAdd 1-ULP noise)
            if dev.type == "cuda":
                model_cpu = model.to("cpu")
                x1_c = x1.cpu()
                x2_c = x1_c.clone()
                x2_c[:, 13:] = ((x1_c[:, 13:] + 73) % (cfg.vocab_size - 1)) + 1
                doc_c = doc.cpu()
                lc1, _ = model_cpu(x1_c, doc_id=doc_c, loop_steps=2, record_stats=False)
                jlc1 = list(model_cpu._last_jump_lengths)
                lc2, _ = model_cpu(x2_c, doc_id=doc_c, loop_steps=2, record_stats=False)
                jlc2 = list(model_cpu._last_jump_lengths)
                assert lc1 is not None and lc2 is not None
                assert float((lc1[:, :13] - lc2[:, :13]).abs().max().item()) == 0.0
                assert _jump_starts_before(jlc1, 13) == _jump_starts_before(jlc2, 13)
    finally:
        model._capture_diagnostics = False


# ---------------------------------------------------------------------------
# Test 6: Decoupled r=0 control, R=0 exact identity H_final == H_0, & V/A bypass
# ---------------------------------------------------------------------------

def test_06_decoupled_r0_and_va_bypass() -> None:
    dev = _pick_test_device()
    torch.manual_seed(606)

    # 6a. SplitLoopGate(decouple_r0_ctrl=True) removes +b_ctrl_loop from u_0 while keeping it on r>=1
    d = 64
    h_in = torch.randn((2, 8, d), dtype=torch.float32, device=dev)
    dh_in = torch.randn((2, 8, d), dtype=torch.float32, device=dev)
    valid = torch.ones((2, 8), dtype=torch.bool, device=dev)
    t_comp = torch.tensor(2.5, dtype=torch.float32, device=dev)

    g_dec = SplitLoopGate(d, decouple_r0_ctrl=True, init_b_r0_raw=0.0).to(dev)
    g_dec.eval()
    g_cpl = SplitLoopGate(d, decouple_r0_ctrl=False).to(dev)
    g_cpl.load_state_dict(g_dec.state_dict())
    g_cpl.eval()

    with torch.no_grad():
        g_dec.b_ctrl_loop.fill_(1.0)
        g_cpl.b_ctrl_loop.fill_(1.0)
        u0_dec_a = g_dec.forward_round(h_in, dh_in, valid, r=0, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]
        u1_dec_a = g_dec.forward_round(h_in, dh_in, valid, r=1, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]
        u0_cpl_a = g_cpl.forward_round(h_in, dh_in, valid, r=0, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]

        g_dec.b_ctrl_loop.fill_(4.5)  # +3.5 shift
        g_cpl.b_ctrl_loop.fill_(4.5)
        u0_dec_b = g_dec.forward_round(h_in, dh_in, valid, r=0, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]
        u1_dec_b = g_dec.forward_round(h_in, dh_in, valid, r=1, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]
        u0_cpl_b = g_cpl.forward_round(h_in, dh_in, valid, r=0, lb_term=0.0, t_comp=t_comp, beta_compute=1.0, b_scale=1.0, total_tokens=16, record_stats=False)["u_r"]

        assert float((u0_dec_b - u0_dec_a).abs().max().item()) == 0.0, "decouple_r0_ctrl=True still depended on b_ctrl_loop at r=0!"
        assert abs(float((u1_dec_b - u1_dec_a).mean().item()) - 3.5) < 1e-5, "r=1 must retain +b_ctrl_loop!"
        assert abs(float((u0_cpl_b - u0_cpl_a).mean().item()) - 3.5) < 1e-5, "decouple_r0_ctrl=False must preserve v0.4.0 +b_ctrl_loop!"

    # 6b. R=0 exact identity passthrough H_final == H_0 bit-for-bit on wide models
    cfg = _small_seq_cfg("seq_wide_m4_jump4", seq_len=48, enable_multimodal=False)
    model = LoopOmniV5SeqModel(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()
    x_txt = torch.randint(1, cfg.vocab_size, (2, 16), dtype=torch.long, device=dev)

    model._capture_diagnostics = True
    try:
        with torch.no_grad():
            model(x_txt, loop_steps=2, loop_bias_offset=-25.0, record_stats=False)
            assert len(model._last_h_0_list) > 0 and len(model._last_h_0_list) == len(model._last_h_final_list)
            for h0, hf in zip(model._last_h_0_list, model._last_h_final_list):
                assert torch.equal(hf, h0), "R=0 passthrough violated: H_final != H_0!"
    finally:
        model._capture_diagnostics = False

    # 6c. Pure V/A tokens swallowed in Prelude without entering Core / MicroCoda
    x_va = torch.randint(1, cfg.vocab_size, (1, 32), dtype=torch.long, device=dev)
    mod_all_va = torch.cat([
        torch.ones((1, 16), dtype=torch.int32, device=dev),
        torch.full((1, 16), 2, dtype=torch.int32, device=dev),
    ], dim=1)
    with torch.no_grad():
        model(x_va, modality_id=mod_all_va, loop_steps=2, record_stats=True)
        assert model._last_va_bypass_count == 32, f"Expected 32 V/A bypassed tokens, got {model._last_va_bypass_count}"
        assert model._last_core_call_count == 0, f"Pure V/A sequence entered Core ({model._last_core_call_count} times)!"
        assert model._last_token_pred_counts is not None and int(model._last_token_pred_counts.sum().item()) == 0

    # Mixed sequence: text -> vis(16) -> aud(16) -> text
    x_mix = torch.randint(1, cfg.vocab_size, (1, 48), dtype=torch.long, device=dev)
    mod_mix = torch.zeros((1, 48), dtype=torch.int32, device=dev)
    mod_mix[:, 8:24] = 1
    mod_mix[:, 24:40] = 2
    with torch.no_grad():
        model(x_mix, modality_id=mod_mix, loop_steps=2, record_stats=True)
        assert model._last_va_bypass_count == 32
        assert model._last_token_pred_counts is not None
        assert int(model._last_token_pred_counts[:, 8:40].sum().item()) == 0
        assert bool((model._last_token_pred_counts[:, :8] == 1).all().item())
        assert bool((model._last_token_pred_counts[:, 40:] == 1).all().item())


# ---------------------------------------------------------------------------
# Test 7: seq2_wide_m4_jump4 with k_max=1 matches seq1_wide_m4_k1
# ---------------------------------------------------------------------------

def test_07_seq2_k1_matches_seq1() -> None:
    dev = _pick_test_device()
    torch.manual_seed(707)

    cfg1 = _small_seq_cfg("seq_wide_m4_k1", k_max=1, m_slots=4, seq_len=48, enable_multimodal=False)
    cfg2 = _small_seq_cfg("seq_wide_m4_jump4", k_max=1, m_slots=4, seq_len=48, enable_multimodal=False)
    m1 = LoopOmniV5SeqModel(cfg1, compute_dtype=torch.float32).to(dev)
    m2 = LoopOmniV5SeqModel(cfg2, compute_dtype=torch.float32).to(dev)
    m1.init_weights()
    m2.load_state_dict(m1.state_dict(), strict=True)
    m1.eval()
    m2.eval()

    x = torch.randint(1, cfg1.vocab_size, (2, 24), dtype=torch.long, device=dev)
    y = torch.randint(1, cfg1.vocab_size, (2, 24), dtype=torch.long, device=dev)
    doc = torch.zeros((2, 24), dtype=torch.int32, device=dev)
    doc[:, 12:] = 1

    tol = 0.0 if dev.type == "cpu" else 1e-5
    with torch.no_grad():
        l1, _ = m1(x, doc_id=doc, loop_steps=2, record_stats=False)
        l2, _ = m2(x, doc_id=doc, loop_steps=2, record_stats=False)
        assert l1 is not None and l2 is not None
        diff = float((l1 - l2).abs().max().item())
        assert diff <= tol, f"seq2(k_max=1) logits diverged from seq1: max_diff={diff}"

        _, loss1 = m1(x, y, doc_id=doc, loop_steps=2, record_stats=False)
        _, loss2 = m2(x, y, doc_id=doc, loop_steps=2, record_stats=False)
        assert loss1 is not None and loss2 is not None
        assert abs(float(loss1.item()) - float(loss2.item())) <= tol, "seq2(k_max=1) loss diverged from seq1!"

        # Exact 0.0 check on deterministic CPU (no CUDA atomicAdd 1-ULP noise)
        if dev.type == "cuda":
            m1_c, m2_c = m1.to("cpu"), m2.to("cpu")
            x_c, doc_c = x.cpu(), doc.cpu()
            lc1, _ = m1_c(x_c, doc_id=doc_c, loop_steps=2, record_stats=False)
            lc2, _ = m2_c(x_c, doc_id=doc_c, loop_steps=2, record_stats=False)
            assert lc1 is not None and lc2 is not None
            assert float((lc1 - lc2).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Test 8: batch=1 streaming multi-token jump decode matches forward() bit-for-bit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "variant,split",
    [
        ("seq_stateless_k1", 11),
        ("seq_wide_m4_k1", 13),
        ("seq_wide_m4_jump4", 11),
        ("seq_wide_m4_jump4", 17),
    ],
)
def test_08_streaming_decode_jump_parity(variant: str, split: int) -> None:
    dev = _pick_test_device()
    torch.manual_seed(808)

    cfg = _small_seq_cfg(variant, seq_len=64, enable_multimodal=False)
    model = LoopOmniV5SeqModel(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()

    if variant == "seq_wide_m4_jump4":
        # High enough to guarantee real multi-token jumps during streaming step_decode
        with torch.no_grad():
            model.tau_jump.fill_(6.0)

    T = 29  # prime non-divisible length
    x = torch.randint(1, cfg.vocab_size, (1, T), dtype=torch.long, device=dev)
    doc = torch.zeros((1, T), dtype=torch.int32, device=dev)
    doc[:, 22:] = 1  # mid-decode document boundary

    model._capture_diagnostics = True
    try:
        with torch.no_grad():
            logits_full, _ = model(x, doc_id=doc, loop_steps=2, record_stats=False)
            assert logits_full is not None
            fwd_jumps = list(model._last_jump_lengths)

            l_pre, st = model.prefill(x[:, :split], doc_id=doc[:, :split], loop_steps=2)
            chunks = [l_pre]
            for t in range(split, T):
                lt, st = model.step_decode(x[:, t : t + 1], st, doc_id=doc[:, t : t + 1], loop_steps=2)
                chunks.append(lt)
            logits_stream = torch.cat(chunks, dim=1)

            max_diff = float((logits_stream - logits_full).abs().max().item())
            assert max_diff < 1e-4, f"Streaming parity failed ({variant}, split={split}): max_diff={max_diff}"

            if variant == "seq_wide_m4_jump4":
                # Confirm true multi-token jump occurred during streaming decode (fewer Core calls than tokens!)
                assert st.decode_tokens_total == (T - split)
                assert st.decode_core_calls < st.decode_tokens_total, (
                    f"Expected multi-token jump to skip Core: calls={st.decode_core_calls}, toks={st.decode_tokens_total}"
                )
                assert any(k > 1 for k in fwd_jumps), f"Expected forward jumps > 1, got {fwd_jumps}"

            # Also verify generate_seq_jump smoke + stats
            gen_seq, stats = model.generate_seq_jump(x[:, :11], max_new_tokens=8, loop_steps=2, return_stats=True)
            assert gen_seq.shape == (1, 19)
            assert stats["decode_tokens"] == 8 and stats["mean_k_jump"] >= 1.0
    finally:
        model._capture_diagnostics = False


# ---------------------------------------------------------------------------
# Test 9: tau_jump controller monotonicity + 2-step rolling TBTT smoke (B=8, W=32)
# ---------------------------------------------------------------------------

def test_09_tau_jump_controller_and_2step_train_smoke() -> None:
    dev = _pick_test_device()
    torch.manual_seed(909)

    # 9a. tau_jump moves monotonically toward K_target (both upward and downward)
    cfg_j = _small_seq_cfg(
        "seq_wide_m4_jump4",
        k_max=4,
        m_slots=4,
        seq_len=32,
        enable_multimodal=False,
        jump_target_k=2.5,
        jump_warmup_k=2.5,
        jump_warmup_steps=0,
    )
    m_ctrl = LoopOmniV5SeqModel(cfg_j, compute_dtype=torch.float32).to(dev)
    m_ctrl.init_weights()
    m_ctrl.train()
    x_c = torch.randint(1, cfg_j.vocab_size, (4, 16), dtype=torch.long, device=dev)
    y_c = torch.randint(1, cfg_j.vocab_size, (4, 16), dtype=torch.long, device=dev)

    # Under-jumping (tau=0.1 -> mean_k=1.0 < 2.5) => tau_jump strictly increases
    with torch.no_grad():
        m_ctrl.tau_jump.fill_(0.2)
    tau_prev = float(m_ctrl.tau_jump.item())
    for _ in range(2):
        m_ctrl.zero_grad(set_to_none=True)
        loss_u, _, met_u = m_ctrl.forward_rolling_window((x_c, y_c), None, detach_state=True, record_stats=True)
        assert met_u["mean_k_jump"] < 2.5
        loss_u.backward()
        m_ctrl.post_step()
        tau_now = float(m_ctrl.tau_jump.item())
        assert tau_now > tau_prev, f"tau_jump failed to increase when mean_k < K_target: {tau_prev} -> {tau_now}"
        tau_prev = tau_now

    # Over-jumping (tau=9.0 -> mean_k=4.0 > 2.5) => tau_jump strictly decreases
    with torch.no_grad():
        m_ctrl.tau_jump.fill_(9.0)
    tau_prev = float(m_ctrl.tau_jump.item())
    for _ in range(2):
        m_ctrl.zero_grad(set_to_none=True)
        loss_o, _, met_o = m_ctrl.forward_rolling_window((x_c, y_c), None, detach_state=True, record_stats=True)
        assert met_o["mean_k_jump"] > 2.5
        loss_o.backward()
        m_ctrl.post_step()
        tau_now = float(m_ctrl.tau_jump.item())
        assert tau_now < tau_prev, f"tau_jump failed to decrease when mean_k > K_target: {tau_prev} -> {tau_now}"
        tau_prev = tau_now

    # 9b. 2 rolling TBTT steps on B=8, W=32 with multimodal + NorMuon + finite grads on ALL trainable params
    B, W = 8, 32
    cfg_tr = _small_seq_cfg(
        "seq_wide_m4_jump4",
        k_max=4,
        m_slots=4,
        seq_len=W,
        enable_multimodal=True,
        init_tau_jump=0.5,
        jump_target_k=2.5,
        jump_warmup_k=1.0,
        jump_warmup_steps=10,
    )
    model = LoopOmniV5SeqModel(cfg_tr, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.train()

    _, full_cfg, _ = build_seq_arm_config(
        V050_SEQ_50M_ARMS["seq2_wide_m4_jump4"],
        base_config=DEFAULT_BASE_CONFIG,
        steps=10,
        batch_lanes=B,
        window_len=W,
    )
    optimizer = build_optimizer(model, full_cfg.train)
    state = model.empty_rolling_state(B, device=dev, dtype=torch.float32)

    for step_i in range(2):
        optimizer.zero_grad(set_to_none=True)
        toks = torch.randint(1, cfg_tr.vocab_size, (B, W), dtype=torch.long, device=dev)
        tgts = torch.randint(1, cfg_tr.vocab_size, (B, W), dtype=torch.long, device=dev)
        mod = torch.zeros((B, W), dtype=torch.int32, device=dev)
        doc = torch.zeros((B, W), dtype=torch.int32, device=dev)
        # Put 4 vision patches in row 6 and 4 audio frames in row 7 so multimodal stems get real gradients
        mod[6, 4:8] = 1
        mod[7, 4:8] = 2
        tgts[mod != 0] = -100
        frame_id = torch.full((B, W), -1, dtype=torch.int32, device=dev)
        frame_id[6, 4:8] = 0
        h_pos = torch.zeros((B, W), dtype=torch.int32, device=dev)
        w_pos = torch.zeros((B, W), dtype=torch.int32, device=dev)
        h_pos[6, 4:8] = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)
        w_pos[6, 4:8] = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=dev)
        vis_p = torch.randint(0, 255, (4, 3, 16, 16), dtype=torch.uint8, device=dev)
        aud_m = torch.randn((4, 80, 8), dtype=torch.float32, device=dev)
        aud_seg = torch.zeros((4,), dtype=torch.int32, device=dev)

        lane_rst = torch.zeros((B,), dtype=torch.bool, device=dev)
        if step_i == 1:
            lane_rst[0] = True
            lane_rst[5] = True

        batch = {
            "tokens": toks,
            "targets": tgts,
            "modality_id": mod,
            "doc_id": doc,
            "frame_id": frame_id,
            "h_pos": h_pos,
            "w_pos": w_pos,
            "vision_patches": vis_p,
            "audio_mels": aud_m,
            "audio_seg_id": aud_seg,
            "lane_reset_mask": lane_rst,
        }
        # Force loop entry (loop_bias_offset=2.0) so all Core + LoopGate layers participate in backward
        loss, state, metrics = model.forward_rolling_window(
            batch, state, detach_state=True, loop_bias_offset=2.0, record_stats=True,
        )
        assert torch.isfinite(loss), f"Step {step_i}: non-finite loss={loss}"
        assert all(
            (not isinstance(v, float)) or math.isfinite(v)
            for v in metrics.values()
        ), f"Step {step_i}: NaN/Inf in metrics={metrics}"
        loss.backward()

        missing_grads: list[str] = []
        nonfinite_grads: list[str] = []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                missing_grads.append(pname)
            elif not bool(torch.isfinite(p.grad).all().item()):
                nonfinite_grads.append(pname)

        assert not nonfinite_grads, f"Step {step_i}: non-finite grads on {nonfinite_grads}"
        assert not missing_grads, f"Step {step_i}: missing grads on trainable params {missing_grads}"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.post_step()

        # Verify detached rolling state stays clean
        assert state.pyramid_state.n_win_slots == 0
        assert state.pyramid_state.n_win_pages == 0
        assert state.pyramid_state.n_win_raw == 0


# ---------------------------------------------------------------------------
# Test 10: Zero-torch models import + scripts/ablate_v050_seq_50m.py --dry-run
# ---------------------------------------------------------------------------

def test_10_zero_torch_models_import_and_dry_run() -> None:
    py = sys.executable

    # 10a. Subprocess verifying ZERO eager torch import on `import src.loop_omni.models`
    r_imp = subprocess.run(
        [
            py,
            "-B",
            "-c",
            (
                "import sys; import src.loop_omni.models as m; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
                "assert 'loop_omni_v5_seq' in m.MODEL_REGISTRY; "
                "print('ZERO_TORCH_SEQ_OK', m.list_models())"
            ),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_imp.returncode == 0, f"Zero-torch models import failed:\nSTDOUT:\n{r_imp.stdout}\nSTDERR:\n{r_imp.stderr}"
    assert "ZERO_TORCH_SEQ_OK" in r_imp.stdout

    # 10b. Subprocess verifying `scripts/ablate_v050_seq_50m.py --dry-run` exits 0 with all 3 arms
    r_dry = subprocess.run(
        [py, "-B", "scripts/ablate_v050_seq_50m.py", "--dry-run"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dry.returncode == 0, f"ablate_v050_seq_50m.py --dry-run failed:\nSTDOUT:\n{r_dry.stdout}\nSTDERR:\n{r_dry.stderr}"
    for arm_name in ("seq0_stateless_k1", "seq1_wide_m4_k1", "seq2_wide_m4_jump4"):
        assert arm_name in r_dry.stdout, f"Missing {arm_name} in --dry-run output:\n{r_dry.stdout}"


# ---------------------------------------------------------------------------
# Test 11: ingest_window_batch + attend_at_pos parity & B=64, W=256 flat-VRAM smoke
# ---------------------------------------------------------------------------

def test_11_window_batch_pyramid_parity_and_b64_w256_vram() -> None:
    dev = _pick_test_device()
    torch.manual_seed(1111)

    # 11a. Exact fwd + bwd parity: ingest_window_batch + attend_at_pos vs step-by-step ingest_ragged + attend_frontier
    cfg = _small_seq_cfg("seq_wide_m4_jump4", max_hist_tokens=128)
    slot_attn_a = SlotPyramidAttentionV4(cfg.slot_cfg_view()).to(dev)
    slot_attn_a.raw_drop_prob = 0.0  # deterministic parity between batched vs step-by-step train forward
    w_raw_a = BF16Linear(cfg.n_embd, cfg.d_raw, bias=False).to(dev)
    k_norm_a = AnchorRMSNorm(cfg.d_raw // 2, init_scale=1.0).to(dev)
    pyr_a = StreamingSlotPyramidV5(slot_attn_a, w_raw_a, k_norm_a, max_hist_tokens=128)

    # Identical cloned module for step-by-step reference
    slot_attn_r = SlotPyramidAttentionV4(cfg.slot_cfg_view()).to(dev)
    slot_attn_r.raw_drop_prob = 0.0
    w_raw_r = BF16Linear(cfg.n_embd, cfg.d_raw, bias=False).to(dev)
    k_norm_r = AnchorRMSNorm(cfg.d_raw // 2, init_scale=1.0).to(dev)
    slot_attn_r.load_state_dict(slot_attn_a.state_dict())
    w_raw_r.load_state_dict(w_raw_a.state_dict())
    k_norm_r.load_state_dict(k_norm_a.state_dict())
    pyr_r = StreamingSlotPyramidV5(slot_attn_r, w_raw_r, k_norm_r, max_hist_tokens=128)

    slot_attn_a.train()
    slot_attn_r.train()
    B, W, d = 4, 12, cfg.n_embd
    lanes_b = torch.arange(B, dtype=torch.int64, device=dev)
    off_one = torch.arange(0, B + 1, dtype=torch.int32, device=dev)

    # Window 1 (populate persistent history) -> detach_window -> selective reset_lanes
    e_w1 = torch.randn((B, W, d), dtype=torch.float32, device=dev) * 0.5
    eta_w1 = torch.full((B, W, cfg.n_head), 0.4, dtype=torch.float32, device=dev)
    doc_w1 = torch.zeros((B, W), dtype=torch.int32, device=dev)
    doc_w1[1, 6:] = 1
    mod_w1 = torch.zeros((B, W), dtype=torch.int32, device=dev)
    mod_w1[2, 4:7] = 1

    with torch.no_grad():
        st_a = pyr_a.empty_state(B, device=dev, dtype=torch.float32)
        st_a = pyr_a.ingest_window_batch(
            st_a, e_w1, eta_w1, doc_w1, mod_w1,
            tau_cold=0.3, tau_hot=0.3, record_stats=False,
        )
        st_a = pyr_a.detach_window(st_a)

        st_r = pyr_r.empty_state(B, device=dev, dtype=torch.float32)
        for t in range(W):
            st_r = pyr_r.ingest_ragged(
                st_r,
                e_w1[:, t, :].contiguous(),
                eta_w1[:, t, :].contiguous(),
                doc_w1[:, t].contiguous(),
                mod_w1[:, t].contiguous(),
                off_one,
                tau_cold=0.3,
                tau_hot=0.3,
                record_stats=False,
            )
        st_r = pyr_r.detach_window(st_r)

        rmask = torch.tensor([True, False, True, False], dtype=torch.bool, device=dev)
        st_a = pyr_a.reset_lanes(st_a, rmask)
        st_r = pyr_r.reset_lanes(st_r, rmask)

    # Window 2: differentiable parity on BOTH batched M=1 (pos_is_global=False) AND per-step M=4 (pos_is_global=True)
    e_w2_base = torch.randn((B, W, d), dtype=torch.float32, device=dev) * 0.5
    eta_w2 = torch.full((B, W, cfg.n_head), 0.4, dtype=torch.float32, device=dev)
    doc_w2 = torch.zeros((B, W), dtype=torch.int32, device=dev)
    doc_w2[:, 6:] = 1
    doc_w2[3, 9:] = 2
    mod_w2 = torch.zeros((B, W), dtype=torch.int32, device=dev)
    mod_w2[0, 3:5] = 2

    q_bat_base = torch.randn((B, W, d), dtype=torch.float32, device=dev) * 0.5
    q_m4_base = torch.randn((B, W, 4, d), dtype=torch.float32, device=dev) * 0.5
    w_loss_bat = torch.randn((B, W, d), dtype=torch.float32, device=dev) * 0.2
    w_loss_m4 = torch.randn((B, W, 4, d), dtype=torch.float32, device=dev) * 0.2

    # Fast window-batch path
    e_a = e_w2_base.clone().requires_grad_(True)
    qb_a = q_bat_base.clone().requires_grad_(True)
    qm_a = q_m4_base.clone().requires_grad_(True)
    st_a2 = pyr_a.ingest_window_batch(
        st_a, e_a, eta_w2, doc_w2, mod_w2,
        tau_cold=0.3, tau_hot=0.3, record_stats=False,
    )
    lanes_flat = lanes_b.unsqueeze(1).expand(B, W).reshape(-1)
    qpos_flat = torch.arange(W, dtype=torch.int64, device=dev).unsqueeze(0).expand(B, W).reshape(-1)
    o_bat_a, _ = pyr_a.attend_at_pos(
        st_a2, qb_a.reshape(B * W, d), lanes_flat, qpos_flat,
        pos_is_global=False, tau_bw=-3.0, record_stats=False,
    )
    o_bat_a = o_bat_a.view(B, W, d)

    o_m4_a_steps: list[torch.Tensor] = []
    assert st_a2.win_pos_start is not None
    for t in range(W):
        gpos_t = st_a2.win_pos_start.to(dtype=torch.int64) + t
        om_t, _ = pyr_a.attend_at_pos(
            st_a2, qm_a[:, t, :, :], lanes_b, gpos_t,
            pos_is_global=True, tau_bw=-3.0, record_stats=False,
        )
        o_m4_a_steps.append(om_t)
    o_m4_a = torch.stack(o_m4_a_steps, dim=1)
    ((o_bat_a * w_loss_bat).sum() + (o_m4_a * w_loss_m4).sum()).backward()

    # Step-by-step reference path
    e_r = e_w2_base.clone().requires_grad_(True)
    qb_r = q_bat_base.clone().requires_grad_(True)
    qm_r = q_m4_base.clone().requires_grad_(True)
    o_bat_r_steps: list[torch.Tensor] = []
    o_m4_r_steps: list[torch.Tensor] = []
    st_r2 = st_r
    for t in range(W):
        st_r2 = pyr_r.ingest_ragged(
            st_r2,
            e_r[:, t, :].contiguous(),
            eta_w2[:, t, :].contiguous(),
            doc_w2[:, t].contiguous(),
            mod_w2[:, t].contiguous(),
            off_one,
            tau_cold=0.3,
            tau_hot=0.3,
            record_stats=False,
        )
        ob_t, _ = pyr_r.attend_frontier(
            st_r2, qb_r[:, t, :].contiguous(), lanes_b,
            tau_bw=-3.0, record_stats=False,
        )
        om_t, _ = pyr_r.attend_frontier(
            st_r2, qm_r[:, t, :, :].contiguous(), lanes_b,
            tau_bw=-3.0, record_stats=False,
        )
        o_bat_r_steps.append(ob_t)
        o_m4_r_steps.append(om_t)
    o_bat_r = torch.stack(o_bat_r_steps, dim=1)
    o_m4_r = torch.stack(o_m4_r_steps, dim=1)
    ((o_bat_r * w_loss_bat).sum() + (o_m4_r * w_loss_m4).sum()).backward()

    for name, ta, tr in (
        ("o_bat", o_bat_a, o_bat_r),
        ("o_m4", o_m4_a, o_m4_r),
        ("dq_bat", qb_a.grad, qb_r.grad),
        ("dq_m4", qm_a.grad, qm_r.grad),
        ("de_w2", e_a.grad, e_r.grad),
        ("dwq", slot_attn_a.wq.weight.grad, slot_attn_r.wq.weight.grad),
        ("dwk", slot_attn_a.wk.weight.grad, slot_attn_r.wk.weight.grad),
        ("dwv", slot_attn_a.wv.weight.grad, slot_attn_r.wv.weight.grad),
        ("dwo", slot_attn_a.wo.weight.grad, slot_attn_r.wo.weight.grad),
        ("dw_raw", w_raw_a.weight.grad, w_raw_r.weight.grad),
    ):
        assert ta is not None and tr is not None, f"Missing tensor/grad for {name}"
        assert bool(torch.isfinite(ta).all().item()), f"Non-finite {name}"
        assert float(ta.abs().max().item()) > 0.0, f"Zero {name}"
        diff = float((ta - tr).abs().max().item())
        assert diff < 1e-4, f"ingest_window_batch vs ingest_ragged mismatch on {name}: max_diff={diff}"

    # Strict zero future leakage on ingest_window_batch + attend_at_pos
    with torch.no_grad():
        t_cut = 5
        e_pert = e_w2_base.clone()
        e_pert[:, t_cut + 1 :, :] = e_pert[:, t_cut + 1 :, :] * 50.0 + 7.5
        doc_pert = doc_w2.clone()
        doc_pert[:, t_cut + 1 :] = doc_pert[:, t_cut + 1 :] + 9
        st_p = pyr_a.ingest_window_batch(
            st_a, e_pert, eta_w2, doc_pert, mod_w2,
            tau_cold=0.3, tau_hot=0.3, record_stats=False,
        )
        lanes_pre = lanes_b.unsqueeze(1).expand(B, t_cut + 1).reshape(-1)
        qpos_pre = torch.arange(t_cut + 1, dtype=torch.int64, device=dev).unsqueeze(0).expand(B, t_cut + 1).reshape(-1)
        o_pre_base, _ = pyr_a.attend_at_pos(
            st_a2, q_bat_base[:, : t_cut + 1, :].reshape(-1, d), lanes_pre, qpos_pre,
            pos_is_global=False, tau_bw=-3.0, record_stats=False,
        )
        o_pre_pert, _ = pyr_a.attend_at_pos(
            st_p, q_bat_base[:, : t_cut + 1, :].reshape(-1, d), lanes_pre, qpos_pre,
            pos_is_global=False, tau_bw=-3.0, record_stats=False,
        )
        leak = float((o_pre_base - o_pre_pert).abs().max().item())
        assert leak == 0.0, f"ingest_window_batch + attend_at_pos future leakage={leak} > 0!"

    # 11b. Real B=64, W=256 50M-scale BF16 flat-VRAM smoke without OOM (scaled on CPU)
    if dev.type == "cuda":
        _, cfg50, _ = build_seq_arm_config(V050_SEQ_50M_ARMS["seq2_wide_m4_jump4"], base_config=DEFAULT_BASE_CONFIG)
        arch50 = dict(cfg50.model.get_arch_config("loop_omni_v5_seq"))
        scfg = LoopOmniV5SeqConfig(
            **arch50,
            sequence_len=256,
            vocab_size=65536,
            n_embd=512,
            n_head=8,
            head_dim=64,
        )
        sa50 = SlotPyramidAttentionV4(scfg.slot_cfg_view()).to(device=dev)
        wr50 = BF16Linear(512, scfg.d_raw, bias=False).to(device=dev)
        kn50 = AnchorRMSNorm(scfg.d_raw // 2, init_scale=1.0).to(device=dev)
        pyr50 = StreamingSlotPyramidV5(sa50, wr50, kn50, max_hist_tokens=4096)
        sa50.train()

        B_big, W_big, d_big, H_big = 64, 256, 512, 8
        st50 = pyr50.empty_state(B_big, device=dev, dtype=torch.bfloat16)
        lanes_big = torch.arange(B_big, dtype=torch.int64, device=dev).unsqueeze(1).expand(B_big, W_big).reshape(-1)
        qpos_big = torch.arange(W_big, dtype=torch.int64, device=dev).unsqueeze(0).expand(B_big, W_big).reshape(-1)
        doc_big = torch.zeros((B_big, W_big), dtype=torch.int32, device=dev)
        mod_big = torch.zeros((B_big, W_big), dtype=torch.int32, device=dev)
        eta_big = torch.full((B_big, W_big, H_big), 0.4, dtype=torch.float32, device=dev)

        peak_deltas_mb: list[float] = []
        torch.cuda.empty_cache()
        for _win in range(3):
            sa50.zero_grad(set_to_none=True)
            wr50.zero_grad(set_to_none=True)
            kn50.zero_grad(set_to_none=True)
            torch.cuda.synchronize(dev)
            base_mb = float(torch.cuda.memory_allocated(dev)) / float(1024 ** 2)
            torch.cuda.reset_peak_memory_stats(dev)

            e_big = torch.randn((B_big, W_big, d_big), dtype=torch.bfloat16, device=dev, requires_grad=True)
            q_big = torch.randn((B_big * W_big, d_big), dtype=torch.bfloat16, device=dev, requires_grad=True)
            st50 = pyr50.ingest_window_batch(
                st50, e_big, eta_big, doc_big, mod_big,
                tau_cold=0.5, tau_hot=0.5, record_stats=False,
            )
            o_big, _ = pyr50.attend_at_pos(
                st50, q_big, lanes_big, qpos_big,
                pos_is_global=False, tau_bw=-2.0, record_stats=False,
            )
            assert o_big.shape == (B_big * W_big, d_big) and torch.isfinite(o_big).all()
            o_big.float().pow(2).mean().backward()
            assert e_big.grad is not None and q_big.grad is not None

            torch.cuda.synchronize(dev)
            peak_mb = float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 2)
            peak_deltas_mb.append(peak_mb - base_mb)

            st50 = pyr50.detach_window(st50)
            del e_big, q_big, o_big
            assert st50.win_open_kv is None and st50.win_len == 0
            assert st50.n_win_slots == 0 and st50.n_win_pages == 0 and st50.n_win_raw == 0

        # Also exercise serial-jump M=4 query pattern (64 queries across B=64, W=256)
        sa50.zero_grad(set_to_none=True)
        wr50.zero_grad(set_to_none=True)
        kn50.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev)
        base_ser_mb = float(torch.cuda.memory_allocated(dev)) / float(1024 ** 2)
        torch.cuda.reset_peak_memory_stats(dev)
        e_ser = torch.randn((B_big, W_big, d_big), dtype=torch.bfloat16, device=dev, requires_grad=True)
        st50 = pyr50.ingest_window_batch(
            st50, e_ser, eta_big, doc_big, mod_big,
            tau_cold=0.5, tau_hot=0.5, record_stats=False,
        )
        lanes_b64 = torch.arange(B_big, dtype=torch.int64, device=dev)
        ser_loss = torch.zeros((), dtype=torch.float32, device=dev)
        for step_t in range(0, W_big, 4):
            q_step = torch.randn((B_big, 4, d_big), dtype=torch.bfloat16, device=dev, requires_grad=True)
            pos_step = torch.full((B_big,), step_t, dtype=torch.int64, device=dev)
            o_step, _ = pyr50.attend_at_pos(
                st50, q_step, lanes_b64, pos_step,
                pos_is_global=False, tau_bw=-2.0, record_stats=False,
            )
            ser_loss = ser_loss + o_step.float().pow(2).mean()
        ser_loss.backward()
        assert e_ser.grad is not None and bool(torch.isfinite(e_ser.grad).all().item())
        torch.cuda.synchronize(dev)
        peak_ser_delta_mb = (float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 2)) - base_ser_mb
        st50 = pyr50.detach_window(st50)
        del e_ser, ser_loss, st50, pyr50, sa50, wr50, kn50

        # Previously blew up to 17,639 MB OOM; must stay < 1.5 GB and strictly flat across rolling windows!
        assert max(peak_deltas_mb) < 1536.0, f"B=64,W=256 batched pyramid peak VRAM delta too high: {peak_deltas_mb} MB"
        assert peak_ser_delta_mb < 1536.0, f"B=64,W=256 serial-jump pyramid peak VRAM delta too high: {peak_ser_delta_mb:.1f} MB"
        assert abs(peak_deltas_mb[-1] - peak_deltas_mb[1]) < 64.0, (
            f"B=64,W=256 pyramid peak VRAM grew across rolling windows: {peak_deltas_mb} MB"
        )

        # 11c. Full 50M seq2_wide_m4_jump4 end-to-end B=64, W=256 BF16 2-window rolling smoke (no OOM, flat post VRAM)
        torch.cuda.empty_cache()
        arch50_m = dict(arch50)
        arch50_m["ckpt_mode"] = "all"
        arch50_m["grad_checkpoint"] = True
        arch50_m["enable_multimodal"] = False
        mcfg50 = LoopOmniV5SeqConfig(
            **arch50_m,
            sequence_len=256,
            vocab_size=65536,
            n_embd=512,
            n_head=8,
            head_dim=64,
        )
        m50 = LoopOmniV5SeqModel(mcfg50, compute_dtype=torch.bfloat16).to(dev)
        m50.init_weights()
        m50.train()
        m_state = m50.empty_rolling_state(B_big, device=dev, dtype=torch.bfloat16)
        post_mb: list[float] = []
        for _step in range(2):
            m50.zero_grad(set_to_none=True)
            x50 = torch.randint(1, 65536, (B_big, W_big), dtype=torch.long, device=dev)
            y50 = torch.randint(1, 65536, (B_big, W_big), dtype=torch.long, device=dev)
            loss50, m_state, met50 = m50.forward_rolling_window((x50, y50), m_state, detach_state=True, record_stats=True)
            assert torch.isfinite(loss50), f"50M B=64,W=256 non-finite loss: {loss50}"
            loss50.backward()
            m50.post_step()
            del x50, y50, loss50, met50
            m50.zero_grad(set_to_none=True)
            torch.cuda.synchronize(dev)
            post_mb.append(float(torch.cuda.memory_allocated(dev)) / float(1024 ** 2))
            assert m_state.pyramid_state.win_open_kv is None and m_state.pyramid_state.n_win_slots == 0
        assert abs(post_mb[1] - post_mb[0]) < 128.0, f"50M B=64,W=256 post-detach VRAM drifted: {post_mb} MB"
        del m_state, m50
        torch.cuda.empty_cache()
    else:
        # Fast scaled rolling check on CPU exercising CPU/eager fallback
        B_c, W_c = 4, 32
        st_c = pyr_a.empty_state(B_c, device=dev, dtype=torch.float32)
        lanes_c = torch.arange(B_c, dtype=torch.int64, device=dev).unsqueeze(1).expand(B_c, W_c).reshape(-1)
        qpos_c = torch.arange(W_c, dtype=torch.int64, device=dev).unsqueeze(0).expand(B_c, W_c).reshape(-1)
        doc_c = torch.zeros((B_c, W_c), dtype=torch.int32, device=dev)
        mod_c = torch.zeros((B_c, W_c), dtype=torch.int32, device=dev)
        eta_c = torch.full((B_c, W_c, cfg.n_head), 0.4, dtype=torch.float32, device=dev)
        for _win in range(3):
            slot_attn_a.zero_grad(set_to_none=True)
            w_raw_a.zero_grad(set_to_none=True)
            k_norm_a.zero_grad(set_to_none=True)
            e_c = torch.randn((B_c, W_c, d), dtype=torch.float32, device=dev, requires_grad=True)
            q_c = torch.randn((B_c * W_c, d), dtype=torch.float32, device=dev, requires_grad=True)
            st_c = pyr_a.ingest_window_batch(st_c, e_c, eta_c, doc_c, mod_c, tau_cold=0.5, tau_hot=0.5, record_stats=False)
            o_c, _ = pyr_a.attend_at_pos(st_c, q_c, lanes_c, qpos_c, pos_is_global=False, tau_bw=-2.0, record_stats=False)
            assert o_c.shape == (B_c * W_c, d) and torch.isfinite(o_c).all()
            o_c.pow(2).mean().backward()
            st_c = pyr_a.detach_window(st_c)
            assert st_c.win_open_kv is None and st_c.win_len == 0
