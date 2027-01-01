# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0 Dynamic-K + Dynamic-M 11-test hard verification suite (`test/test_v050_proto.py`).

Covers all 7 tests from #598 + 4 Dynamic-K/M tests from #605:
  1. 4-arm waking trainable parameter parity (±0.3%) + BoundaryScanner (~37.5K) & WidthGate (518) exact counts.
  2. Arbitrary `t_cut` future-token perturbation zero-leakage (`max_diff == 0.0`) on Arm 2a & Arm 2b.
  3. Parallel vs `batch=1` streaming `BoundaryScanner` bit-exact parity + Blelloch EMA + FP64 bucketing invariants.
  4. `SubBirkhoffMHC` all `m in [1, 8]`: `off_leak == 0.0`, `m=1` exact identity `1.0`, `sigma_max <= 1.002`.
  5. Pure V/A blocks strictly `K=8`, `dL_CE / dH_final[pure_va] == 0.0`, and `evaluate_mm_r0_probe` telemetry.
  6. `val_bpb` mask identity across all 4 arms (`evaluate_bpb_split` full/body token & byte counts identical).
  7. Arm 1 `StatelessCoreV5Model` cross-row 1D flat compaction vs uncompacted numerical equivalence.
  8. Arm 2a/2b `R=0` strict identity passthrough `H_final == H_0`, `CAP=6` expert union `<= 6`, finite grads & `post_step()`.
  9. All 3 v5 variants `batch=1` streaming `prefill + step_decode` parity with non-divisible prompt lengths & doc boundary.
 10. `run_preflight` + `OptimPolicy` 100% coverage & zero Muon leak + `kda_carry_state` round-trip on all 3 v5 variants.
 11. Zero-torch `import src.loop_omni.models` subprocess gate + `scripts/ablate_v050_50m.py --dry-run` subprocess gate.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ablate_v050_50m import DEFAULT_BASE_CONFIG, V050_50M_ARMS
from src.config import derive
from src.loop_omni.engine.ablation import build_arm_intent_from_spec
from src.loop_omni.engine.preflight import run_preflight
from src.loop_omni.models import V5_OPTIM_POLICY, build_model
from src.loop_omni.models.loop_omni_v4 import LoopOmniV4Config, LoopOmniV4Model
from src.loop_omni.models.loop_omni_v5 import (
    LoopOmniV5Config,
    StatelessCoreV5Model,
    SymPackerWideCoreV5Model,
)
from src.loop_omni.nn.packer import (
    BoundaryScanner,
    BoundaryScannerState,
    SubBirkhoffMHC,
    WidthGate,
    blelloch_affine_scan,
    build_block_layout,
    fp64_prefix_bucket_boundaries,
)
from src.loop_omni.optim.param_groups import build_optimizer, group_model_parameters
from src.loop_omni.probes.pareto_and_mm import evaluate_mm_r0_probe
from src.loop_omni.probes.val_bpb import evaluate_bpb_split


def _pick_test_device() -> torch.device:
    if os.environ.get("RUN_GPU_TESTS", "0") == "1" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _small_v5_cfg(
    variant: str,
    *,
    dynamic_k: bool = True,
    dynamic_m: bool = True,
    k_max: int = 8,
    m_max: int = 8,
    fixed_k: int = 4,
    fixed_m: int = 4,
    seq_len: int = 64,
    vocab_size: int = 256,
    enable_multimodal: bool = True,
) -> LoopOmniV5Config:
    return LoopOmniV5Config(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_embd=128,
        n_head=2,
        head_dim=64,
        variant=variant,
        dynamic_k=dynamic_k,
        dynamic_m=dynamic_m,
        k_max=k_max,
        m_max=m_max,
        k_target=4.0,
        m_target=4.0,
        fixed_k=fixed_k,
        fixed_m=fixed_m,
        moe_block_cap=6,
        boundary_route="b2",
        scanner_dim=32,
        packer_ffn_dim=128,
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
        l2_page_size=8,
        l2_top_pages=2,
        l2_page_min_slots=2,
        l2_page_max_slots=8,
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


def _small_v4_cfg(seq_len: int = 64, vocab_size: int = 256) -> LoopOmniV4Config:
    return LoopOmniV4Config(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_embd=128,
        n_head=2,
        head_dim=64,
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
        l2_page_size=8,
        l2_top_pages=2,
        l2_page_min_slots=2,
        l2_page_max_slots=8,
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
        enable_multimodal=True,
        enable_sleep=False,
        loop_max_steps=4,
        loop_target_depth=2.0,
        loop_warmup_depth=2.0,
        loop_warmup_steps=10,
        slot_warmup_steps=10,
        page_warmup_steps=10,
        bw_warmup_steps=10,
    )


# ---------------------------------------------------------------------------
# Test 1: 4-Arm waking trainable param parity (±0.3%) + Scanner/WidthGate counts
# ---------------------------------------------------------------------------

def test_01_four_arm_waking_param_parity() -> None:
    scanner = BoundaryScanner(d_model=256, d_scan=64, k_max=8)
    scanner_p = sum(p.numel() for p in scanner.parameters())
    assert scanner_p == 37_505, f"Expected BoundaryScanner=37,505 params @ d=256, got {scanner_p}"

    wgate = WidthGate(d_model=256, m_max=8)
    wgate_p = sum(p.numel() for p in wgate.parameters())
    assert wgate_p == 518, f"Expected WidthGate=518 params @ d=256, got {wgate_p}"

    waking_counts: dict[str, int] = {}
    for arm_name, arm_spec in V050_50M_ARMS.items():
        _, cfg, _ = build_arm_intent_from_spec(arm_spec, base_config=DEFAULT_BASE_CONFIG, project_root=_REPO_ROOT)
        cfg.model.vocab_size = 65536
        model = build_model(cfg.model, compute_dtype=torch.float32)
        ledger = model.param_ledger()
        waking = int(ledger.get("waking", ledger["total"]))
        trainable_unique = sum(p.numel() for p in set(model.parameters()) if p.requires_grad)
        assert waking == trainable_unique, f"{arm_name}: waking={waking} != trainable_unique={trainable_unique}"
        waking_counts[arm_name] = waking
        del model

    ref = waking_counts["arm0_v040"]
    assert ref == 46_735_119, f"Expected Arm 0 waking=46,735,119, got {ref}"
    assert waking_counts["arm1_stateless"] == 46_753_511, f"Expected Arm 1 waking=46,753,511, got {waking_counts['arm1_stateless']}"
    for name, cnt in waking_counts.items():
        rel = abs(cnt - ref) / float(ref)
        assert rel <= 0.003, f"{name} waking={cnt:,} drifted {rel*100:.3f}% (> 0.3%) from Arm 0={ref:,}"


# ---------------------------------------------------------------------------
# Test 2: Arbitrary t_cut future-token perturbation zero-leakage (== 0.0)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dynamic_km", [False, True], ids=["arm2a_fixed44", "arm2b_dyn_km"])
def test_02_zero_future_leakage_arbitrary_tcut(dynamic_km: bool) -> None:
    dev = _pick_test_device()
    torch.manual_seed(2026)
    cfg = _small_v5_cfg(
        "sym_packer_wide_core",
        dynamic_k=dynamic_km,
        dynamic_m=dynamic_km,
        k_max=(8 if dynamic_km else 4),
        m_max=(8 if dynamic_km else 4),
        seq_len=64,
        enable_multimodal=False,
    )
    model = SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()

    T = 36
    x1 = torch.randint(1, cfg.vocab_size, (1, T), device=dev, dtype=torch.long)
    doc = torch.zeros((1, T), dtype=torch.int32, device=dev)
    doc[:, 18:] = 1

    with torch.no_grad():
        l1, _ = model(x1, doc_id=doc, loop_steps=2, record_stats=False)
        assert l1 is not None

        for t_cut in (5, 13, 19, 27):
            x2 = x1.clone()
            x2[:, t_cut:] = ((x1[:, t_cut:] + 73) % (cfg.vocab_size - 1)) + 1
            l2, _ = model(x2, doc_id=doc, loop_steps=2, record_stats=False)
            assert l2 is not None
            prefix_diff = float((l1[:, :t_cut] - l2[:, :t_cut]).abs().max().item())
            suffix_diff = float((l1[:, t_cut:] - l2[:, t_cut:]).abs().max().item())
            # End-to-end full model (includes MoE grouped GEMM 1-ULP FP32 rounding ~2e-7)
            assert prefix_diff < 1e-5, f"Future leak at t_cut={t_cut}: prefix_diff={prefix_diff}"
            assert suffix_diff > 1e-4, f"Perturbation had no effect on suffix at t_cut={t_cut}"

            # Truncated-prefix reference check (future tokens do not even exist)
            l_trunc, _ = model(x1[:, :t_cut], doc_id=doc[:, :t_cut], loop_steps=2, record_stats=False)
            assert l_trunc is not None
            trunc_diff = float((l1[:, :t_cut] - l_trunc).abs().max().item())
            assert trunc_diff < 1e-5, f"Full vs truncated prefix diverged at t_cut={t_cut}: {trunc_diff}"

        # Component-level exact 0.0 bit-exact zero-leakage under +50.0 future perturbation
        xe1 = model.text_norm(model.wte(x1))
        xe2 = xe1.clone()
        xe2[:, 13:] = xe2[:, 13:] + 50.0
        mod0 = torch.zeros((1, T), dtype=torch.uint8, device=dev)
        if dynamic_km and model.boundary_scanner is not None:
            s1 = model.boundary_scanner(xe1, doc_id=doc, modality_id=mod0, dynamic_k=True, record_stats=False)
            s2 = model.boundary_scanner(xe2, doc_id=doc, modality_id=mod0, dynamic_k=True, record_stats=False)
            assert torch.equal(s1["c_t"][:, :13], s2["c_t"][:, :13]), "BoundaryScanner c_t leaked future!"
            assert float((s1["g_t"][:, :13] - s2["g_t"][:, :13]).abs().max().item()) == 0.0
        # MicroCoda2L exact 0.0 zero-leakage when perturbing future AR positions inside the same block!
        h_blk = torch.randn((2, cfg.m_max, cfg.n_embd), device=dev)
        m_act = torch.full((2,), cfg.m_max, dtype=torch.int64, device=dev)
        ar_val = torch.ones((2, cfg.k_max), dtype=torch.bool, device=dev)
        b_doc = torch.zeros((2,), dtype=torch.int32, device=dev)
        a_doc = torch.zeros((2, cfg.k_max), dtype=torch.int32, device=dev)
        xa1 = torch.randn((2, cfg.k_max, cfg.n_embd), device=dev)
        xa2 = xa1.clone()
        xa2[:, 2:] = xa2[:, 2:] + 50.0
        mc1 = model.micro_coda(h_blk, xa1, m_act, ar_val, b_doc, a_doc)
        mc2 = model.micro_coda(h_blk, xa2, m_act, ar_val, b_doc, a_doc)
        assert isinstance(mc1, torch.Tensor) and isinstance(mc2, torch.Tensor)
        mc_diff = float((mc1[:, :2] - mc2[:, :2]).abs().max().item())
        assert mc_diff == 0.0, f"MicroCoda2L leaked future AR tokens across 2L concept-AR mask: {mc_diff}"


# ---------------------------------------------------------------------------
# Test 3: BoundaryScanner parallel vs batch=1 streaming bit-exact + Blelloch + FP64
# ---------------------------------------------------------------------------

def test_03_boundary_scanner_parallel_vs_streaming_bit_exact() -> None:
    dev = _pick_test_device()
    torch.manual_seed(123)

    # 3a. Blelloch associative scan FP64 -> FP32 bit-exact vs sequential loop
    B, G, T, D = 2, 3, 67, 16
    a = torch.rand((B, G, T, D), dtype=torch.float64, device=dev) * 0.95
    b = torch.randn((B, G, T, D), dtype=torch.float64, device=dev)
    y_scan = blelloch_affine_scan(a, b).to(torch.float32)
    h = torch.zeros((B, G, D), dtype=torch.float64, device=dev)
    seq_list = []
    for t in range(T):
        h = a[:, :, t] * h + b[:, :, t]
        seq_list.append(h.to(torch.float32))
    y_seq = torch.stack(seq_list, dim=2)
    assert torch.equal(y_scan, y_seq), f"Blelloch scan drifted: max={(y_scan - y_seq).abs().max().item()}"

    # 3b. BoundaryScanner parallel vs batch=1 step() across multi-doc + multi-modality
    scanner = BoundaryScanner(d_model=128, d_scan=32, k_max=8, k_target=4.0).to(dev)
    scanner.eval()
    T_s = 75
    x = torch.randn((1, T_s, 128), dtype=torch.float32, device=dev)
    doc = torch.zeros((1, T_s), dtype=torch.int32, device=dev)
    doc[:, 37:] = 1
    mod = torch.zeros((1, T_s), dtype=torch.int32, device=dev)
    mod[:, 15:31] = 1  # vision
    mod[:, 50:66] = 2  # audio

    with torch.no_grad():
        par = scanner(x, doc_id=doc, modality_id=mod, dynamic_k=True, record_stats=False, return_state=True)
        st = BoundaryScannerState.empty(1, 32, device=dev)
        c_steps = []
        g_steps = []
        for t in range(T_s):
            out_t = scanner.step(x[:, t : t + 1], st, doc_id=doc[:, t : t + 1], modality_id=mod[:, t : t + 1], dynamic_k=True)
            st = out_t["state"]
            c_steps.append(out_t["c_t"])
            g_steps.append(out_t["g_t"])
        c_stream = torch.cat(c_steps, dim=1)
        g_stream = torch.cat(g_steps, dim=1)

    assert torch.equal(par["c_t"], c_stream), "Parallel vs streaming BoundaryScanner boundaries diverged!"
    assert float((par["g_t"] - g_stream).abs().max().item()) < 1e-5
    assert bool(par["c_t"][0, 0].item()) is True, "c_0 must be strictly True (no Block -1)"

    layout = build_block_layout(par["c_t"], doc, mod, k_max=8)
    assert int(layout["blk_k_eff"].min().item()) >= 1
    assert int(layout["blk_k_eff"].max().item()) <= 8
    assert int(layout["blk_l_out"].min().item()) >= 1
    assert int(layout["blk_l_out"].max().item()) <= 8
    # Exact 1:1 bijection check on ar_flat
    ar_covered = layout["ar_flat"][layout["ar_valid"]].sort().values
    assert torch.equal(ar_covered, torch.arange(T_s, device=dev, dtype=torch.int64))

    # 3c. FP64 prefix bucketing zero-future-leakage invariant
    g_rand = torch.rand((2, 64), dtype=torch.float32, device=dev) * 6.0
    doc2 = torch.zeros((2, 64), dtype=torch.int32, device=dev)
    mod2 = torch.zeros((2, 64), dtype=torch.int32, device=dev)
    c_a, _, _, _ = fp64_prefix_bucket_boundaries(g_rand, doc2, mod2, tau_k=4.0, k_max=8, dynamic_k=True)
    g_pert = g_rand.clone()
    g_pert[:, 33:] = 99.0
    c_b, _, _, _ = fp64_prefix_bucket_boundaries(g_pert, doc2, mod2, tau_k=4.0, k_max=8, dynamic_k=True)
    assert torch.equal(c_a[:, :33], c_b[:, :33]), "FP64 prefix bucketing leaked future g_t!"


# ---------------------------------------------------------------------------
# Test 4: SubBirkhoffMHC invariants across all m in [1, 8]
# ---------------------------------------------------------------------------

def test_04_sub_birkhoff_mhc_invariants() -> None:
    dev = _pick_test_device()
    mhc = SubBirkhoffMHC(m_max=8, n_iters=12).to(dev)

    for label, noise_scale in (("init", 0.0), ("asymmetric_noise_0.8", 0.8)):
        if noise_scale > 0.0:
            gen = torch.Generator(device="cpu").manual_seed(42)
            with torch.no_grad():
                mhc.mhc_logits.add_(torch.randn((8, 8), generator=gen).to(dev) * noise_scale)
        P = mhc.compute_table()  # [8, 8, 8]
        assert P.shape == (8, 8, 8)
        eye8 = torch.eye(8, dtype=torch.float32, device=dev)
        # m = 1 exact identity
        assert torch.equal(P[0], eye8), f"{label}: P^(1) is not exact identity!"

        for m in range(1, 9):
            Pm = P[m - 1]
            # Strictly 0.0 off-block leak
            if m < 8:
                top_right = float(Pm[:m, m:].abs().max().item())
                bot_left = float(Pm[m:, :m].abs().max().item())
                bot_right_err = float((Pm[m:, m:] - torch.eye(8 - m, device=dev)).abs().max().item())
                assert top_right == 0.0 and bot_left == 0.0, f"{label} m={m}: off_leak != 0.0"
                assert bot_right_err == 0.0, f"{label} m={m}: inactive diagonal != I"
            # Doubly stochastic & spectral norm <= 1.002
            row_err = float((Pm.sum(dim=-1) - 1.0).abs().max().item())
            col_err = float((Pm.sum(dim=-2) - 1.0).abs().max().item())
            smax = float(torch.linalg.matrix_norm(Pm, ord=2).item())
            row_tol = 1e-4 if noise_scale == 0.0 else 0.025
            assert row_err < row_tol and col_err < 1e-5, f"{label} m={m}: row_err={row_err}, col_err={col_err}"
            assert smax <= 1.002, f"{label} m={m}: sigma_max={smax} > 1.002"


# ---------------------------------------------------------------------------
# Test 5: Pure V/A K=8, dL_CE/dH_final == 0.0, and evaluate_mm_r0_probe telemetry
# ---------------------------------------------------------------------------

def test_05_pure_va_k8_zero_grad_and_mm_r0_probe() -> None:
    dev = _pick_test_device()
    torch.manual_seed(77)
    cfg = _small_v5_cfg("sym_packer_wide_core", dynamic_k=True, dynamic_m=True, seq_len=80, enable_multimodal=False)
    model = SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.train()

    # Sequence layout: [0..15] text | [16..39] vision (24 tok) | [40..63] audio (24 tok) | [64..79] text
    B, T = 1, 80
    x = torch.randint(1, cfg.vocab_size, (B, T), device=dev, dtype=torch.long)
    y = torch.randint(1, cfg.vocab_size, (B, T), device=dev, dtype=torch.long)
    mod = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    mod[:, 16:40] = 1
    mod[:, 40:64] = 2
    y[:, 16:64] = -100  # pure V/A targets are strictly -100
    doc = torch.zeros((B, T), dtype=torch.int32, device=dev)

    model._capture_h_final = True
    try:
        _, loss = model(x, y, modality_id=mod, doc_id=doc, loop_steps=2, record_stats=True)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

        layout = model._last_layout
        h_fin = model._last_h_final
        assert layout is not None and h_fin is not None and h_fin.grad is not None

        blk_e = layout["blk_e"]
        blk_k = layout["blk_k_eff"]
        blk_l = layout["blk_l_out"]
        blk_mod = layout["blk_mod"]

        # Interior pure V/A blocks (e > segment start 16 or 40) MUST have K == 8 and L_out == 8
        va_interior = ((blk_mod == 1) & (blk_e > 16)) | ((blk_mod == 2) & (blk_e > 40))
        assert bool(va_interior.any().item()), "Expected interior pure V/A blocks"
        assert (blk_k[va_interior] == 8).all().item(), f"Pure V/A interior K != 8: {blk_k[va_interior].tolist()}"
        assert (blk_l[va_interior] == 8).all().item(), f"Pure V/A interior L_out != 8: {blk_l[va_interior].tolist()}"

        # All pure V/A blocks (all targets in their AR spans == -100) MUST have strictly 0.0 gradient wrt H_final!
        va_all = (blk_mod != 0)
        va_grad_max = float(h_fin.grad[va_all].abs().max().item())
        assert va_grad_max == 0.0, f"Pure V/A block received non-zero CE gradient: {va_grad_max}"

        txt_all = (blk_mod == 0)
        txt_grad_max = float(h_fin.grad[txt_all].abs().max().item())
        assert txt_grad_max > 0.0, "Text blocks received zero CE gradient!"
        assert "scanner_ent_r2" in model.last_probes
    finally:
        model._capture_h_final = False
        model.zero_grad(set_to_none=True)

    # Verify evaluate_mm_r0_probe integration
    mm_batch = {"tokens": x, "targets": y, "modality_id": mod, "doc_id": doc}
    probe_res = evaluate_mm_r0_probe(model, [mm_batch], device=dev)
    assert probe_res["has_dynamic_km"] is True
    for k in (
        "r0_frac_text", "r0_frac_vis", "r0_frac_aud",
        "loop_depth_mean_text", "loop_depth_mean_vis", "loop_depth_mean_aud",
        "mean_k_text", "mean_k_vis", "mean_k_aud", "std_k_text",
        "mean_m_text", "mean_m_vis", "mean_m_aud", "std_m_text",
        "va_to_text_boundary_active_rate",
    ):
        assert k in probe_res and probe_res[k] is not None, f"Missing/None key in mm_r0 probe: {k}"


# ---------------------------------------------------------------------------
# Test 6: val_bpb mask identity across all 4 arms
# ---------------------------------------------------------------------------

def test_06_val_bpb_mask_identity_four_arms() -> None:
    dev = _pick_test_device()
    torch.manual_seed(99)
    V, T = 256, 48
    x = torch.randint(1, V, (2, T), device=dev, dtype=torch.long)
    y = torch.randint(1, V, (2, T), device=dev, dtype=torch.long)
    y[0, 10:14] = -100
    tb = torch.full((V,), 2.0, dtype=torch.float32, device=dev)

    models = {
        "arm0": LoopOmniV4Model(_small_v4_cfg(seq_len=T, vocab_size=V), compute_dtype=torch.float32).to(dev),
        "arm1": StatelessCoreV5Model(_small_v5_cfg("stateless_core", seq_len=T, vocab_size=V), compute_dtype=torch.float32).to(dev),
        "arm2a": SymPackerWideCoreV5Model(_small_v5_cfg("sym_packer_wide_core", dynamic_k=False, dynamic_m=False, k_max=4, m_max=4, seq_len=T, vocab_size=V), compute_dtype=torch.float32).to(dev),
        "arm2b": SymPackerWideCoreV5Model(_small_v5_cfg("sym_packer_wide_core", dynamic_k=True, dynamic_m=True, seq_len=T, vocab_size=V), compute_dtype=torch.float32).to(dev),
    }

    ref_counts: tuple[int, int, float, float] | None = None
    for name, m in models.items():
        m.init_weights()
        m.eval()
        res = evaluate_bpb_split(m, [(x, y)], tb, body_start_idx=4, loop_steps=2)
        assert math.isfinite(res["val_bpb_full"]) and math.isfinite(res["val_bpb_body"]), f"{name}: non-finite bpb"
        counts = (res["full_tokens"], res["body_tokens"], res["full_bytes"], res["body_bytes"])
        if ref_counts is None:
            ref_counts = counts
        else:
            assert counts == ref_counts, f"{name} val_bpb mask counts {counts} != Arm 0 {ref_counts}"


# ---------------------------------------------------------------------------
# Test 7: Arm 1 StatelessCoreV5Model 1D flat compaction equivalence
# ---------------------------------------------------------------------------

def test_07_arm1_1d_compaction_equivalence() -> None:
    dev = _pick_test_device()
    torch.manual_seed(321)
    cfg = _small_v5_cfg("stateless_core", seq_len=48, enable_multimodal=False)
    model = StatelessCoreV5Model(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()

    x = torch.randint(1, cfg.vocab_size, (2, 32), device=dev, dtype=torch.long)
    doc = torch.zeros((2, 32), dtype=torch.int32, device=dev)
    doc[:, 16:] = 1

    # Use loop_bias_offset=-1.5 so only a partial subset of tokens enter Core (exercising true compaction!)
    with torch.no_grad():
        l_1d, _ = model(x, doc_id=doc, loop_steps=2, loop_bias_offset=-1.5, raw_group_size=1, use_1d_compaction=True, record_stats=False)
        l_dense, _ = model(x, doc_id=doc, loop_steps=2, loop_bias_offset=-1.5, raw_group_size=1, use_1d_compaction=False, record_stats=False)
        assert l_1d is not None and l_dense is not None
        diff = float((l_1d - l_dense).abs().max().item())
        assert diff < 1e-4, f"Arm 1 1D compaction vs dense diverged: max_diff={diff}"


# ---------------------------------------------------------------------------
# Test 8: Arm 2a/2b R=0 strict identity passthrough, CAP=6 <= 6, finite grads & post_step
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dynamic_km", [False, True], ids=["arm2a_fixed44", "arm2b_dyn_km"])
def test_08_arm2_r0_passthrough_cap6_and_finite_grads(dynamic_km: bool) -> None:
    dev = _pick_test_device()
    torch.manual_seed(555)
    cfg = _small_v5_cfg(
        "sym_packer_wide_core",
        dynamic_k=dynamic_km,
        dynamic_m=dynamic_km,
        k_max=(8 if dynamic_km else 4),
        m_max=(8 if dynamic_km else 4),
        seq_len=48,
        enable_multimodal=False,
    )
    model = SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32).to(dev)
    model.init_weights()

    x = torch.randint(1, cfg.vocab_size, (2, 32), device=dev, dtype=torch.long)
    y = torch.randint(1, cfg.vocab_size, (2, 32), device=dev, dtype=torch.long)

    # 8a. R=0 strict identity passthrough: H_final == H_0 bit-for-bit!
    model.eval()
    model._capture_h_final = True
    try:
        with torch.no_grad():
            model(x, loop_steps=2, loop_bias_offset=-25.0, record_stats=False)
            assert model._last_h_0 is not None and model._last_h_final is not None
            assert torch.equal(model._last_h_final, model._last_h_0), "R=0 passthrough violated: H_final != H_0!"
            assert not bool(model._last_entered_real_0_blk.any().item())  # type: ignore[union-attr]
    finally:
        model._capture_h_final = False

    # 8b. CAP=6 expert union <= 6 + finite gradients across all trainable modules + post_step()
    model.train()
    model._capture_cap_stats = True
    try:
        for _step in range(2):
            model.zero_grad(set_to_none=True)
            _, loss = model(x, y, loop_steps=2, loop_bias_offset=8.0, record_stats=True)
            assert loss is not None and torch.isfinite(loss)
            assert model._last_max_expert_unions, "Expected CAP expert union telemetry"
            assert max(model._last_max_expert_unions) <= cfg.moe_block_cap, (
                f"Block expert union exceeded CAP={cfg.moe_block_cap}: {model._last_max_expert_unions}"
            )
            loss.backward()
            nonfinite = [
                n for n, p in model.named_parameters()
                if p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
            ]
            assert not nonfinite, f"Non-finite gradients: {nonfinite}"
            if dynamic_km:
                assert model.boundary_scanner is not None and model.boundary_scanner.w_b1.weight.grad is not None
                assert float(model.boundary_scanner.w_b1.weight.grad.abs().max().item()) > 0.0
                assert model.width_gate is not None and model.width_gate.w_width.weight.grad is not None
                assert float(model.width_gate.w_width.weight.grad.abs().max().item()) > 0.0
            model.post_step()
    finally:
        model._capture_cap_stats = False
        model.zero_grad(set_to_none=True)


# ---------------------------------------------------------------------------
# Test 9: All 3 v5 variants batch=1 streaming prefill + step_decode parity (non-divisible prompt!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "variant,dynamic_km,split",
    [
        ("stateless_core", False, 13),
        ("sym_packer_wide_core", False, 13),
        ("sym_packer_wide_core", False, 19),
        ("sym_packer_wide_core", True, 13),
        ("sym_packer_wide_core", True, 19),
    ],
)
def test_09_all_three_v5_variants_streaming_parity(variant: str, dynamic_km: bool, split: int) -> None:
    dev = _pick_test_device()
    torch.manual_seed(909)
    cfg = _small_v5_cfg(
        variant,
        dynamic_k=dynamic_km,
        dynamic_m=dynamic_km,
        k_max=(8 if dynamic_km else 4),
        m_max=(8 if dynamic_km else 4),
        seq_len=64,
        enable_multimodal=False,
    )
    model = (
        StatelessCoreV5Model(cfg, compute_dtype=torch.float32)
        if variant == "stateless_core"
        else SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32)
    ).to(dev)
    model.init_weights()
    model.eval()

    T = 29  # prime non-divisible length
    x = torch.randint(1, cfg.vocab_size, (1, T), device=dev, dtype=torch.long)
    doc = torch.zeros((1, T), dtype=torch.int32, device=dev)
    doc[:, 22:] = 1  # mid-decode document boundary

    with torch.no_grad():
        logits_full, _ = model(x, doc_id=doc, loop_steps=2, record_stats=False)
        assert logits_full is not None

        l_pre, st = model.prefill(x[:, :split], doc_id=doc[:, :split], loop_steps=2)
        chunks = [l_pre]
        for t in range(split, T):
            lt, st = model.step_decode(x[:, t : t + 1], st, doc_id=doc[:, t : t + 1], loop_steps=2)
            chunks.append(lt)
        logits_stream = torch.cat(chunks, dim=1)

        max_diff = float((logits_stream - logits_full).abs().max().item())
        assert max_diff < 1e-3, f"Streaming parity failed ({variant}, dyn={dynamic_km}, split={split}): max_diff={max_diff}"

        # Quick generate() smoke
        gen_out = model.generate(x[:, :11], max_new_tokens=5, temperature=1.0, top_k=10, loop_steps=2)
        assert gen_out.shape == (1, 16)


# ---------------------------------------------------------------------------
# Test 10: run_preflight + OptimPolicy 100% coverage & zero Muon leak + kda_carry round-trip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm_name", ["arm1_stateless", "arm2a_fixed44", "arm2b_dyn_km"])
def test_10_preflight_optim_policy_and_kda_carry(arm_name: str) -> None:
    dev = _pick_test_device()
    torch.manual_seed(1010)
    variant = "stateless_core" if arm_name == "arm1_stateless" else "sym_packer_wide_core"
    dyn = (arm_name == "arm2b_dyn_km")
    cfg = _small_v5_cfg(
        variant,
        dynamic_k=dyn,
        dynamic_m=dyn,
        k_max=(8 if dyn else 4),
        m_max=(8 if dyn else 4),
        seq_len=48,
        enable_multimodal=True,
    )
    model = (
        StatelessCoreV5Model(cfg, compute_dtype=torch.float32)
        if variant == "stateless_core"
        else SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32)
    ).to(dev)
    model.init_weights()

    # 10a. OptimPolicy 100% trainable coverage & strict Muon isolation
    grouped = group_model_parameters(model, V5_OPTIM_POLICY)
    muon_ids = {id(p) for p in grouped["muon_pc"] + grouped["muon_core"]}
    for pname, p in model.named_parameters():
        for forbidden in ("boundary_scanner", "width_gate", "mhc_attn", "mhc_moe", "b_mem_slot", "q_pool_logits", "q_seed", "p_in", "p_out"):
            if forbidden in pname:
                assert id(p) not in muon_ids, f"{arm_name}: forbidden param {pname} leaked into NorMuon!"

    # Build real NorMuon optimizer via derived TrainConfig
    _, full_cfg, _ = build_arm_intent_from_spec(V050_50M_ARMS[arm_name], base_config=DEFAULT_BASE_CONFIG, project_root=_REPO_ROOT)
    opt = build_optimizer(model, full_cfg.train)
    opt_params = sum(p.numel() for g in opt.param_groups for p in g["params"])
    trainable_params = sum(p.numel() for p in set(model.parameters()) if p.requires_grad)
    assert opt_params == trainable_params, f"{arm_name}: opt_params={opt_params} != trainable={trainable_params}"

    # 10b. Stage-0 run_preflight (ledger + causality + 1-step fwd/bwd + streaming parity)
    rep = run_preflight(
        model,
        device=dev,
        compute_dtype=torch.float32,
        check_kernels=(dev.type == "cuda"),
        check_causality=True,
        check_one_step=True,
        check_streaming=True,
        seq_len=24,
        batch_size=2,
        strict=False,
    )
    assert rep["ok"] is True, f"{arm_name} run_preflight failed: failed_gates={rep['failed_gates']} details={rep['details']}"

    # 10c. kda_carry_state round-trip (Prelude + optional Coda carry)
    model.eval()
    x_seg1 = torch.randint(1, cfg.vocab_size, (2, 16), device=dev, dtype=torch.long)
    x_seg2 = torch.randint(1, cfg.vocab_size, (2, 16), device=dev, dtype=torch.long)
    with torch.no_grad():
        _, _, carry1 = model(x_seg1, loop_steps=2, return_kda_carry=True, record_stats=False)
        assert isinstance(carry1, dict) and "prelude.0" in carry1
        l_carry, _, carry2 = model(
            x_seg2,
            loop_steps=2,
            kda_carry_state=carry1,
            kda_carry_mask=torch.tensor([True, False], device=dev),
            return_kda_carry=True,
            record_stats=False,
        )
        l_reset, _ = model(x_seg2, loop_steps=2, record_stats=False)
        assert l_carry is not None and l_reset is not None and isinstance(carry2, dict)
        # Row 0 carried state (differs from reset), Row 1 masked off (matches reset!)
        row0_diff = float((l_carry[0] - l_reset[0]).abs().max().item())
        row1_diff = float((l_carry[1] - l_reset[1]).abs().max().item())
        assert row0_diff > 1e-4, f"{arm_name}: kda_carry had zero effect on carried row 0"
        assert row1_diff < 1e-5, f"{arm_name}: kda_carry leaked onto non-carried row 1 (diff={row1_diff})"


# ---------------------------------------------------------------------------
# Test 11: Zero-torch models import + scripts/ablate_v050_50m.py --dry-run
# ---------------------------------------------------------------------------

def test_11_ablate_dry_run_and_zero_torch_models_import() -> None:
    py = sys.executable
    # 11a. Fresh subprocess verifying zero eager torch load on `import src.loop_omni.models`
    r_imp = subprocess.run(
        [
            py,
            "-B",
            "-c",
            (
                "import sys; import src.loop_omni.models as m; "
                "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
                "assert 'loop_omni_v5' in m.MODEL_REGISTRY; "
                "print('ZERO_TORCH_OK', m.list_models())"
            ),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_imp.returncode == 0, f"Zero-torch check failed:\nSTDOUT:\n{r_imp.stdout}\nSTDERR:\n{r_imp.stderr}"
    assert "ZERO_TORCH_OK" in r_imp.stdout

    # 11b. Fresh subprocess verifying `scripts/ablate_v050_50m.py --dry-run`
    r_dry = subprocess.run(
        [py, "-B", "scripts/ablate_v050_50m.py", "--dry-run"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dry.returncode == 0, f"ablate_v050_50m.py --dry-run failed:\nSTDOUT:\n{r_dry.stdout}\nSTDERR:\n{r_dry.stderr}"
    for arm_name in ("arm0_v040", "arm1_stateless", "arm2a_fixed44", "arm2b_dyn_km"):
        assert arm_name in r_dry.stdout, f"Missing {arm_name} in --dry-run output:\n{r_dry.stdout}"


# ---------------------------------------------------------------------------
# Test 12: grad_checkpoint (`ckpt_mode="deep3"`) backward across dynamic shrinking loops
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm_name", ["arm1_stateless", "arm2a_fixed44", "arm2b_dyn_km"])
def test_12_grad_checkpoint_deep3_backward(arm_name: str) -> None:
    """Guard against closure late-binding bugs when `grad_checkpoint=True` across shrinking Core loops."""
    dev = _pick_test_device()
    torch.manual_seed(1212)
    variant = "stateless_core" if arm_name == "arm1_stateless" else "sym_packer_wide_core"
    dyn = (arm_name == "arm2b_dyn_km")
    cfg = _small_v5_cfg(
        variant,
        dynamic_k=dyn,
        dynamic_m=dyn,
        k_max=(8 if dyn else 4),
        m_max=(8 if dyn else 4),
        seq_len=32,
        enable_multimodal=False,
    )
    cfg.grad_checkpoint = True
    cfg.ckpt_mode = "deep3"
    model = (
        StatelessCoreV5Model(cfg, compute_dtype=torch.float32)
        if variant == "stateless_core"
        else SymPackerWideCoreV5Model(cfg, compute_dtype=torch.float32)
    ).to(dev)
    model.init_weights()
    model.train()

    x = torch.randint(1, cfg.vocab_size, (2, 32), device=dev, dtype=torch.long)
    y = torch.randint(1, cfg.vocab_size, (2, 32), device=dev, dtype=torch.long)
    _, loss = model(x, y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    model.post_step()
    n_finite = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert n_finite > 0

