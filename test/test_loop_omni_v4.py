# -*- coding: utf-8 -*-
"""Comprehensive verification suite for Loop-Omni v0.4.0.

Covers:
1. Spec & parameter ledger audit (`docs/loop_omni_v0.4.0_spec.md` vs `LoopOmniV4Model(200M)`).
2. NVRTC kernel parity & safety (`slot_mha_nvrtc.py` BF16 qsub fix, `kda_plus_v4_nvrtc.py`,
   `slot_mha_v4_nvrtc.py` L0/L1/L2 + MAX_RAW_CAP=96).
3. Full `LoopOmniV4Model` architectural, mathematical, sleep, vision, and streaming invariants.
4. Optimizer (`NorMuon`) audit, v0.3.0 zero-regression, config/checkpoint/generate/train E2E.
"""
from __future__ import annotations

import ast
import ctypes
import json
import math
import pathlib
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


# ===========================================================================
# 1. Spec & Cleanliness Audit
# ===========================================================================

def test_v040_spec_cleanliness_and_ledger():
    """Verify docs/loop_omni_v0.4.0_spec.md hygiene, links, KaTeX, and exact ledger sums."""
    spec_path = ROOT / "docs" / "loop_omni_v0.4.0_spec.md"
    assert spec_path.is_file(), f"Missing spec: {spec_path}"
    text = spec_path.read_text(encoding="utf-8")

    # No forbidden KaTeX macros
    assert r"\bm" not in text, "Forbidden \\bm macro found in spec"
    assert r"\DeclareMathOperator" not in text, "Forbidden \\DeclareMathOperator found in spec"

    # Balanced $$ display math blocks (ignore fenced code blocks)
    no_code = re.sub(r"```.*?```", "", text, flags=re.S)
    dd_count = no_code.count("$$")
    assert dd_count > 0 and dd_count % 2 == 0, f"Unbalanced $$ count: {dd_count}"

    # Verify all relative markdown links resolve to existing files
    for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", no_code):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#", 1)[0]
        resolved = (spec_path.parent / rel).resolve()
        assert resolved.exists(), f"Broken relative link in spec: {target} -> {resolved}"

    # Parse §2.1 parameter ledger table and verify exact numbers
    sec21_start = text.index("### 2.1")
    sec22_start = text.index("### 2.2", sec21_start)
    sec21 = text[sec21_start:sec22_start]
    row_nums: list[int] = []
    total_row_num: int | None = None
    for line in sec21.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) < 4:
            continue
        num_str = cols[2].replace("`", "").replace("*", "").replace(",", "").strip()
        if not num_str.isdigit():
            continue
        val = int(num_str)
        if "唯一总参数" in cols[0]:
            total_row_num = val
        else:
            row_nums.append(val)

    assert len(row_nums) == 10, f"Expected 10 ledger rows, got {len(row_nums)}: {row_nums}"
    assert sum(row_nums) == 211_830_213
    assert total_row_num == 211_830_213
    assert row_nums[0] == 33_554_432  # tied wte/lm_head
    assert row_nums[3] == 9_254_168   # 7L KDA+
    assert row_nums[4] == 1_677_424   # 1L geometric SlotMHA (0 learned mem gates) + W_raw
    assert row_nums[8] == 11_816_462  # sleep dual-wing (Phase 3A 6-group teacher heads)
    assert row_nums[9] == 20_485      # Norms + LoopGate (w_loop + w_loop_meta[3] + raw_alpha_loop) + raw_w_beta_loop
    assert total_row_num - row_nums[0] == 178_275_781  # non-emb
    assert total_row_num - row_nums[8] == 200_013_751  # waking (single-pyramid)
    assert "211,830,213" in sec21
    assert "178,275,781" in sec21
    assert "200,013,751" in sec21
    assert "11,816,462" in sec21
    assert "9,254,168" in sec21
    assert "1,677,424" in sec21
    assert "20,485" in sec21


# ===========================================================================
# 2. NVRTC Kernel Parity & Safety
# ===========================================================================

def _check_nvrtc_hygiene(mod, rel_path: str) -> None:
    mod._init_cuda_and_nvrtc()
    nvrtc = mod._NVRTC_LIB
    cu = mod._CU_LIB
    assert nvrtc.nvrtcGetCUBIN.argtypes[-1] is ctypes.c_void_p
    assert nvrtc.nvrtcGetPTX.argtypes[-1] is ctypes.c_void_p
    assert nvrtc.nvrtcGetProgramLog.argtypes[-1] is ctypes.c_void_p
    assert cu.cuModuleLoadData.argtypes[-1] is ctypes.c_void_p

    src_text = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("cupy", "triton")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert node.module.split(".")[0] not in ("cupy", "triton")
    for line in src_text.splitlines():
        if "#pragma unroll" in line:
            assert not line.lstrip().startswith("#define")
            assert not re.search(r"#define.*#pragma\s+unroll", line)


@pytest.mark.parametrize("dh", [64, 128])
def test_v030_slot_mha_bf16_qsub_fix_parity_and_zero_spill(dh: int):
    """Verify src/slot_mha_nvrtc.py BF16 slot_attn_bwd_kv qsub fix across T_q > 64 (dh=64 & dh=128)."""
    _require_cuda()
    import src.legacy.slot_mha_nvrtc as slot3

    assert slot3.slot_mha_available() is True
    info = slot3.get_slot_mha_kernel_info(head_dim=dh)
    assert info["available"] is True
    assert info["bin_kind"] == "cubin"
    assert info["local_spill_bytes"] == 0, f"slot_mha_nvrtc dh={dh} spilled: {info}"

    torch.manual_seed(700 + dh)
    dev = "cuda"
    # T_q=96 > TC_KV_BQ (64 for dh=64, 48 for dh=128) forces full qsub=0,16,32,48 loop coverage!
    B, T, T_q, H = 2, 128, 96, 2
    q = torch.randn(B, T_q, H, dh, device=dev, dtype=torch.bfloat16)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16) * 0.5
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 64:] = 1
    frm = -torch.ones(B, T, dtype=torch.int32, device=dev)
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3
    qidx = torch.linspace(0, T - 1, T_q, device=dev).round().to(torch.int32).unsqueeze(0).expand(B, T_q).contiguous()

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    oe, aux_e = slot3.slot_compress_and_attn_eager(
        ae[0], ae[1], ae[2], ae[3], ae[4], fo, ro, doc, frm, ae[5], ae[6],
        query_indices=qidx, s_cap_ratio=3.0,
    )
    go = torch.randn_like(oe) * 0.3
    ga = torch.randn_like(aux_e["top_slot_alpha"]) * 0.2
    ((oe * go).sum() + (aux_e["top_slot_alpha"] * ga).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    on, aux_n = slot3.slot_compress_and_attn(
        an[0], an[1], an[2], an[3], an[4], fo, ro, doc, frm, an[5], an[6],
        query_indices=qidx, s_cap_ratio=3.0,
    )
    ((on * go).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    assert (on.float() - oe.float()).abs().max().item() < 2e-2
    names = ("q", "k", "v", "u_b", "w_raw", "sink", "gam")
    for name, ge, gn in zip(names, ae, an):
        assert torch.isfinite(gn.grad).all(), f"{name} non-finite grad"
        rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-6)
        assert rel < 0.03, f"BF16 qsub parity failed for dh={dh} {name}: rel_err={rel:.4f}"


def test_v030_model_smoke_zero_regression():
    """Verify v0.3.0 LoopOmniV3Model forward+backward on CUDA has zero regression after slot_mha_nvrtc fix."""
    _require_cuda()
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, LoopOmniV3Model

    torch.manual_seed(11)
    dev = torch.device("cuda")
    cfg = LoopOmniV3Config(
        sequence_len=128, vocab_size=512, n_embd=256, n_head=4, head_dim=64,
        kda_rank=64, d_raw=128, moe_shared_dim=128, moe_routed_pc=4, moe_routed_dim=128,
        moe_pc_topk=2, moe_core_shared_dim=256, moe_routed_core=8, moe_core_routed_dim=64,
        moe_core_topk=2, pkm_grid=16, pkm_key_dim=32, pkm_val_dim=128, pkm_topk=4,
        enable_multimodal=False, slot_warmup_steps=0,
    )
    model = LoopOmniV3Model(cfg, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    model.train()
    idx = torch.randint(1, 512, (2, 128), device=dev)
    tgt = torch.randint(1, 512, (2, 128), device=dev)
    _, loss = model(idx, tgt)
    assert torch.isfinite(loss).item()
    loss.backward()
    grad_cnt = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_cnt > 50


def test_kda_plus_v4_zero_spill_and_hygiene():
    _require_cuda()
    import src.kda_plus_v4_nvrtc as k4

    assert k4.kda_plus_v4_available() is True
    _check_nvrtc_hygiene(k4, "src/kda_plus_v4_nvrtc.py")
    for dh in (64, 128):
        info = k4.get_kda_plus_v4_kernel_info(head_dim=dh)
        assert info["available"] is True
        assert info["bin_kind"] == "cubin"
        assert info["local_spill_bytes"] == 0, f"kda_plus_v4 dh={dh} spilled: {info}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kda_plus_v4_wy_parity_and_explore_write_grad(dh: int, dtype: torch.dtype):
    """Verify KDA+ v4 direct rhs FP32/BF16 parity + non-zero beta_w grad at explore (be=bw=0)."""
    _require_cuda()
    import src.kda_plus_v4_nvrtc as k4

    torch.manual_seed(800 + dh + (1 if dtype == torch.bfloat16 else 0))
    dev = "cuda"
    B, T, H = 2, 133, 3

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    log_alpha = -F.softplus(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32) + 1.0)
    beta_e = torch.rand(B, T, H, device=dev, dtype=torch.float32) * 1.9
    beta_w = torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.95
    # Mark explicit explore positions with exact beta_e = beta_w = 0.0
    explore_pos = [5, 17, 64, 99, 130]
    for p in explore_pos:
        beta_e[:, p, :] = 0.0
        beta_w[:, p, :] = 0.0
    beta_e[:, 20:30, :] = 1.8  # reflective beta_e > 1
    reset_mask = torch.zeros(B, T, dtype=torch.bool, device=dev)
    reset_mask[0, 33] = True
    reset_mask[1, 64] = True
    s0 = torch.randn(B, H, dh, dh, device=dev, dtype=torch.float32) * 0.1

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, log_alpha, beta_e, beta_w, s0)]
    ye, ee, fe = k4.kda_plus_chunk_wy_v4_eager(
        ae[0], ae[1], ae[2], ae[3], ae[4], ae[5], reset_mask, ae[6], return_final_state=True,
    )
    gy = torch.randn_like(ye) * 0.3
    gf = torch.randn_like(fe) * 0.3
    ((ye * gy).sum() + (fe * gf).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, log_alpha, beta_e, beta_w, s0)]
    yn, en, fn = k4.kda_plus_chunk_wy_v4_nvrtc(
        an[0], an[1], an[2], an[3], an[4], an[5], reset_mask, an[6], return_final_state=True,
    )
    ((yn * gy).sum() + (fn * gf).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 2e-2
    assert (yn.float() - ye.float()).abs().max().item() < tol
    assert (en - ee).abs().max().item() < tol
    assert (fn - fe).abs().max().item() < tol
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        assert (gn.grad.float() - ge.grad.float()).abs().max().item() < tol, f"grad mismatch arg {idx_i}"

    # Crucially: explore (be=bw=0) MUST have non-zero beta_w gradient!
    dbw_explore = an[5].grad[:, explore_pos, :].abs().mean().item()
    assert dbw_explore > 1e-3, f"Explore beta_w grad vanished: {dbw_explore}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kda_plus_v4_fused_dwconv_parity_zero_leak_and_streaming(dh: int, dtype: torch.dtype):
    """Verify fused_kda_qkv_dwconv_l2norm_v4 parity, m_fwd explore zero-leak, and streaming dwconv_state."""
    _require_cuda()
    import src.kda_plus_v4_nvrtc as k4

    torch.manual_seed(900 + dh + (1 if dtype == torch.bfloat16 else 0))
    dev = "cuda"
    B, T, H = 2, 36, 4
    D = H * dh

    qkv = torch.randn(B, T, 3 * D, device=dev, dtype=dtype)
    qc = torch.randn(D, 1, 4, device=dev, dtype=torch.float32) * 0.25
    kc = torch.randn(D, 1, 4, device=dev, dtype=torch.float32) * 0.25
    vc = torch.randn(D, 1, 4, device=dev, dtype=torch.float32) * 0.25
    rm = torch.zeros(B, T, dtype=torch.bool, device=dev)
    rm[:, 0] = True
    rm[0, 14] = True
    rm[1, 33] = True
    qz = torch.zeros(B, T, dtype=torch.bool, device=dev)
    qz[0, 9] = True
    m_fwd = torch.ones(B, T, dtype=torch.bool, device=dev)
    explore_pos = [4, 11, 22, 31]
    for p in explore_pos:
        m_fwd[:, p] = False
    init_state = torch.randn(B, 3 * D, 3, device=dev, dtype=torch.float32) * 0.2

    # 1. NVRTC vs Eager fwd + bwd + final_conv_state parity
    ae = [t.clone().detach().requires_grad_(True) for t in (qkv, qc, kc, vc)]
    qe, ke, ve, ste = k4.fused_kda_qkv_dwconv_l2norm_v4_eager(
        ae[0], ae[1], ae[2], ae[3], rm, q_zero_mask=qz, m_fwd_mask=m_fwd,
        H=H, dh=dh, dwconv_state=init_state, return_final_conv_state=True,
    )
    gq, gk, gv = torch.randn_like(qe) * 0.2, torch.randn_like(ke) * 0.2, torch.randn_like(ve) * 0.2
    ((qe * gq).sum() + (ke * gk).sum() + (ve * gv).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (qkv, qc, kc, vc)]
    qn, kn, vn, stn = k4.fused_kda_qkv_dwconv_l2norm_v4(
        an[0], an[1], an[2], an[3], rm, q_zero_mask=qz, m_fwd_mask=m_fwd,
        H=H, dh=dh, dwconv_state=init_state, return_final_conv_state=True,
    )
    ((qn * gq).sum() + (kn * gk).sum() + (vn * gv).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (qn.float() - qe.float()).abs().max().item() < tol
    assert (kn.float() - ke.float()).abs().max().item() < tol
    assert (vn.float() - ve.float()).abs().max().item() < tol
    assert (stn.float() - ste.float()).abs().max().item() < tol
    assert an[0].grad[0, 9, :D].abs().max().item() == 0.0  # q_zero_mask zeroes q_proj input before DWConv
    for i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-4
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-5)
            assert rel < 0.03, f"dwconv BF16 grad mismatch arg {i}: rel={rel}"

    # 2. Explore zero-leak test: perturb qkv at m_fwd==False by +100 -> real tokens bit-identical, explore changes
    with torch.no_grad():
        qkv_pert = qkv.clone()
        for p in explore_pos:
            qkv_pert[:, p, :] += 100.0
        q0, k0, v0 = k4.fused_kda_qkv_dwconv_l2norm_v4(
            qkv, qc, kc, vc, rm, q_zero_mask=qz, m_fwd_mask=m_fwd, H=H, dh=dh,
        )
        q1, k1, v1 = k4.fused_kda_qkv_dwconv_l2norm_v4(
            qkv_pert, qc, kc, vc, rm, q_zero_mask=qz, m_fwd_mask=m_fwd, H=H, dh=dh,
        )
        assert (q1[m_fwd] - q0[m_fwd]).abs().max().item() == 0.0
        assert (k1[m_fwd] - k0[m_fwd]).abs().max().item() == 0.0
        assert (v1[m_fwd] - v0[m_fwd]).abs().max().item() == 0.0
        assert (v1[~m_fwd] - v0[~m_fwd]).abs().mean().item() > 1.0  # explore self-tap preserved

    # 3. Streaming dwconv_state equivalence: prefill T-4 + 4x T=1 steps == full T
    with torch.no_grad():
        q_full, k_full, v_full, st_full = k4.fused_kda_qkv_dwconv_l2norm_v4(
            qkv, qc, kc, vc, rm, q_zero_mask=qz, m_fwd_mask=m_fwd,
            H=H, dh=dh, dwconv_state=None, return_final_conv_state=True,
        )
        split = T - 4
        q_pre, k_pre, v_pre, st = k4.fused_kda_qkv_dwconv_l2norm_v4(
            qkv[:, :split], qc, kc, vc, rm[:, :split], q_zero_mask=qz[:, :split],
            m_fwd_mask=m_fwd[:, :split], H=H, dh=dh, dwconv_state=None,
            return_final_conv_state=True,
        )
        qs, ks, vs = [q_pre], [k_pre], [v_pre]
        for t in range(split, T):
            qt, kt, vt, st = k4.fused_kda_qkv_dwconv_l2norm_v4(
                qkv[:, t : t + 1], qc, kc, vc, rm[:, t : t + 1],
                q_zero_mask=qz[:, t : t + 1], m_fwd_mask=m_fwd[:, t : t + 1],
                H=H, dh=dh, dwconv_state=st, return_final_conv_state=True,
            )
            qs.append(qt)
            ks.append(kt)
            vs.append(vt)
        q_cat = torch.cat(qs, dim=1)
        k_cat = torch.cat(ks, dim=1)
        v_cat = torch.cat(vs, dim=1)
        st_tol = 1e-5 if dtype == torch.float32 else 2e-2
        assert (q_cat.float() - q_full.float()).abs().max().item() < st_tol
        assert (k_cat.float() - k_full.float()).abs().max().item() < st_tol
        assert (v_cat.float() - v_full.float()).abs().max().item() < st_tol
        assert (st.float() - st_full.float()).abs().max().item() < st_tol


def test_slot_mha_v4_zero_spill_hygiene_and_invariants():
    """Verify slot_mha_v4_nvrtc zero spill, pure w_eff, pure causal SSMax(N_vis), M_1=inf, alpha/len ExpandScore."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    assert s4.slot_mha_v4_available() is True
    _check_nvrtc_hygiene(s4, "src/slot_mha_v4_nvrtc.py")
    for dh in (64, 128):
        info = s4.get_slot_mha_v4_kernel_info(head_dim=dh)
        assert info["available"] is True
        assert info["bin_kind"] == "cubin"
        assert info["local_spill_bytes"] == 0, f"slot_mha_v4 dh={dh} spilled: {info}"

    torch.manual_seed(1001)
    dev = "cuda"

    # 1. Pure w_eff = sigmoid(w_raw) (b=1 still has non-zero dw_raw!), pure causal SSMax(N_vis), M_1=inf
    B, T, H, dh = 1, 128, 2, 64
    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    k_fill = F.normalize(torch.randn(1, 1, H, dh, device=dev), dim=-1).expand(B, T, H, dh).contiguous()
    v_fill = torch.randn(1, 1, H, dh, device=dev).expand(B, T, H, dh).contiguous()
    u_low = torch.full((B, T, H), -6.0, device=dev)
    u_high = torch.full((B, T, H), +4.0, device=dev)
    w_raw = torch.full((B, T, H), -1.5, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0, :] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    sink = torch.full((H,), -1.5, device=dev)
    gam = torch.full((H,), 0.4, device=dev)

    # Pure causal SSMax(N_vis) + pure w_eff -> sweeping slot_bias -6 to +4 gives ~0 drift on identical filler!
    o_low, _ = s4.slot_compress_and_attn_v4(q, k_fill, v_fill, u_low, w_raw, fo, ro, doc, sink, gam)
    o_high, _ = s4.slot_compress_and_attn_v4(q, k_fill, v_fill, u_high, w_raw, fo, ro, doc, sink, gam)
    assert (o_low - o_high).abs().max().item() < 5e-5

    # M_1=inf: 128 identical filler tokens with m_max=1_000_000 produces 0 closed slots (only open tail) vs m_max=32
    o_m32, aux_m32 = s4.slot_compress_and_attn_v4(q, k_fill, v_fill, u_low, w_raw, fo, ro, doc, sink, gam, m_max=32)
    o_minf, aux_minf = s4.slot_compress_and_attn_v4(q, k_fill, v_fill, u_low, w_raw, fo, ro, doc, sink, gam, m_max=1_000_000)
    assert int(aux_minf["slot_head_offs"][-1].item()) == 0
    assert int(aux_m32["slot_head_offs"][-1].item()) > 0
    assert (o_m32 - o_minf).abs().max().item() < 5e-5

    # Pure w_eff decoupled from b: at b=1 positions, dw_raw MUST be non-zero!
    k_var = F.normalize(torch.randn(B, 16, H, dh, device=dev), dim=-1)
    v_var = torch.randn(B, 16, H, dh, device=dev)
    q_var = torch.randn(B, 16, H, dh, device=dev)
    u_var = torch.full((B, 16, H), -5.0, device=dev)
    u_var[:, 4, :] = +5.0
    u_var[:, 8, :] = +5.0
    w_var = torch.randn(B, 16, H, device=dev, requires_grad=True)
    fo_var = torch.zeros(B, 16, H, dtype=torch.bool, device=dev)
    fo_var[:, 0, :] = True
    ro_var = torch.zeros(B, 16, H, dtype=torch.bool, device=dev)
    doc_var = torch.zeros(B, 16, dtype=torch.int32, device=dev)
    o_var, _ = s4.slot_compress_and_attn_v4(q_var, k_var, v_var, u_var, w_var, fo_var, ro_var, doc_var, sink, gam)
    (o_var * torch.randn_like(o_var)).sum().backward()
    assert w_var.grad[:, 0, :].abs().mean().item() > 1e-4
    assert w_var.grad[:, 4, :].abs().mean().item() > 1e-4
    assert w_var.grad[:, 8, :].abs().mean().item() > 1e-4

    # 2. alpha/len fractional knapsack ExpandScore: short needle slot (len=2) beats long filler slot (len=30)
    # Slot 0: [0..29] (len=30, k=e0), Slot 1: [30..31] (len=2, k=e0), Open tail: [32..33]
    # Because Slot 0 has 15x mass, alpha_0 > alpha_1, yet alpha_1/len_1 == alpha_0/len_0; if k_1 slightly closer to q,
    # alpha_1/len_1 > alpha_0/len_0 even though alpha_0 >> alpha_1 -> Slot 1 MUST rank #1!
    T_kn = 34
    k_kn = torch.zeros(1, T_kn, 1, dh, device=dev)
    k_kn[0, :30, 0, 0] = 1.0  # long slot (len=30)
    k_kn[0, 30:32, 0, 0] = 1.0
    k_kn[0, 30:32, 0, 1] = 0.25  # short needle slot (len=2) aligned with q
    k_kn = F.normalize(k_kn, dim=-1)
    v_kn = torch.randn(1, T_kn, 1, dh, device=dev)
    q_kn = torch.zeros(1, T_kn, 1, dh, device=dev)
    q_kn[0, 33, 0, 0] = 1.0
    q_kn[0, 33, 0, 1] = 2.0
    u_kn = torch.full((1, T_kn, 1), -8.0, device=dev)
    u_kn[0, 30, 0] = +8.0
    u_kn[0, 32, 0] = +8.0
    w_kn = torch.zeros(1, T_kn, 1, device=dev)  # uniform w_eff=0.5
    fo_kn = torch.zeros(1, T_kn, 1, dtype=torch.bool, device=dev)
    fo_kn[0, 0, 0] = True
    ro_kn = torch.zeros(1, T_kn, 1, dtype=torch.bool, device=dev)
    doc_kn = torch.zeros(1, T_kn, dtype=torch.int32, device=dev)
    _, aux_kn = s4.slot_compress_and_attn_v4(
        q_kn, k_kn, v_kn, u_kn, w_kn, fo_kn, ro_kn, doc_kn,
        torch.tensor([-10.0], device=dev), torch.tensor([0.0], device=dev),
        expand_beta0=torch.tensor([1.0], device=dev), expand_beta1=torch.tensor([0.0], device=dev),
        top_k=2,
    )
    # At query t=33, both slot 0 (start=0, len=30) and slot 1 (start=30, len=2) are visible:
    # alpha_0 > alpha_1 due to 15x mass, yet slot 1 has higher alpha/len -> ranked #1!
    assert int(aux_kn["top_slot_starts"][0, 33, 0, 0].item()) == 30
    assert int(aux_kn["top_slot_lens"][0, 33, 0, 0].item()) == 2
    assert int(aux_kn["top_slot_starts"][0, 33, 0, 1].item()) == 0
    assert aux_kn["top_slot_alpha"][0, 33, 0, 1].item() > aux_kn["top_slot_alpha"][0, 33, 0, 0].item()


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slot_mha_v4_nvrtc_vs_eager_parity(dh: int, dtype: torch.dtype):
    """Verify slot_compress_and_attn_v4 FP32 & BF16 fwd+bwd parity (T_q=80 exercises full qsub loop)."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    torch.manual_seed(1100 + dh + (1 if dtype == torch.bfloat16 else 0))
    dev = "cuda"
    B, T, T_q, H = 2, 112, 80, 2

    q = torch.randn(B, T_q, H, dh, device=dev, dtype=dtype)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    ro[0, 15, 1] = True
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 56:] = 1
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3
    qidx = torch.linspace(0, T - 1, T_q, device=dev).round().to(torch.int32).unsqueeze(0).expand(B, T_q).contiguous()

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    oe, aux_e = s4.slot_compress_and_attn_v4_eager(
        ae[0], ae[1], ae[2], ae[3], ae[4], fo, ro, doc, ae[5], ae[6], query_indices=qidx,
    )
    go = torch.randn_like(oe) * 0.3
    ga = torch.randn_like(aux_e["top_slot_alpha"]) * 0.2
    ((oe * go).sum() + (aux_e["top_slot_alpha"] * ga).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    on, aux_n = s4.slot_compress_and_attn_v4(
        an[0], an[1], an[2], an[3], an[4], fo, ro, doc, an[5], an[6], query_indices=qidx,
    )
    ((on * go).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (on.float() - oe.float()).abs().max().item() < tol
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-4, f"FP32 grad mismatch {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-5)
            assert rel < 0.03, f"BF16 grad mismatch {idx_i}: rel={rel:.4f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("group_size", [10, 16])
def test_raw_mqa_v4_max_cap_96_nvrtc_no_fallback(dtype: torch.dtype, group_size: int, monkeypatch):
    """Verify MAX_RAW_CAP=96 runs strictly on NVRTC (no eager fallback) and matches eager parity."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    torch.manual_seed(1200 + group_size + (1 if dtype == torch.bfloat16 else 0))
    dev = "cuda"
    B, T, T_q, H, K = 2, 128, 32, 4, 5

    qr = torch.randn(B, T_q, H, 64, device=dev, dtype=dtype)
    kr = torch.randn(B, T, 64, device=dev, dtype=dtype)
    vr = torch.randn(B, T, 64, device=dev, dtype=dtype)
    qp = torch.arange(96, 96 + T_q, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, T_q).contiguous()
    # Select 5 disjoint slots spanning 80 tokens (> 64, <= 96!) before query_pos
    ts = torch.zeros((B, T_q, H, K), device=dev, dtype=torch.int32)
    tl = torch.zeros((B, T_q, H, K), device=dev, dtype=torch.int32)
    for k_i in range(K):
        ts[..., k_i] = k_i * 16
        tl[..., k_i] = 16  # 5 * 16 = 80 raw tokens (> 64!)
    ta = (torch.rand(B, T_q, H, K, device=dev, dtype=torch.float32) * 0.2 + 0.05)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    th = torch.randn(H, device=dev, dtype=torch.float32) * 0.1

    # Eager reference first
    ae = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    oe, aux_e = s4.raw_mqa_micro_attn_v4_eager(
        ae[0], ae[1], ae[2], ts, tl, ae[3], qp, doc, ae[4],
        max_raw_tokens=96, group_size=group_size,
    )
    go = torch.randn_like(oe) * 0.3
    (oe * go).sum().backward()

    # Poison eager fallback so NVRTC path is strictly enforced!
    def _forbid_eager(*args, **kwargs):
        raise AssertionError("raw_mqa_micro_attn_v4 unexpectedly fell back to eager!")

    monkeypatch.setattr(s4, "raw_mqa_micro_attn_eager", _forbid_eager)

    an = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    on, aux_n = s4.raw_mqa_micro_attn_v4(
        an[0], an[1], an[2], ts, tl, an[3], qp, doc, an[4],
        max_raw_tokens=96, group_size=group_size,
    )
    (on * go).sum().backward()

    assert int(aux_n["raw_token_counts"].max().item()) == 80  # strictly > 64 and <= 96!
    assert torch.equal(aux_n["raw_token_counts"], aux_e["raw_token_counts"])
    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (on.float() - oe.float()).abs().max().item() < tol
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-4, f"FP32 raw grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-5)
            assert rel < 0.03, f"BF16 raw grad {idx_i}: rel={rel:.4f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_l2_pack_hot_read_and_twohop_equivalence(dtype: torch.dtype):
    """Verify l2_pack_pages_v4 mass/bbox invariants + l2_hot_read_v4 vs l2_twohop_expand_attn_v4 equivalence."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    torch.manual_seed(1300 + (1 if dtype == torch.bfloat16 else 0))
    dev = "cuda"
    B, T, H, dh = 2, 192, 2, 64
    page_size = 16

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    u_b = torch.full((B, T, H), +1.2, device=dev, dtype=torch.float32)  # ~75% open -> many L1 slots & L2 pages
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 96:] = 1
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3

    # 1. Pack pages & verify mass conservation, doc boundary respect, and single-scalar page_disp (no AABB)
    comp = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc)
    pages_n = s4.l2_pack_pages_v4(
        comp["K_slot"], comp["V_slot"], comp["M_slot"], comp["slot_docs"], comp["head_offs"],
        page_size=page_size,
    )
    pages_e = s4.l2_pack_pages_v4_eager(
        comp["K_slot"], comp["V_slot"], comp["M_slot"], comp["slot_docs"], comp["head_offs"],
        page_size=page_size,
    )
    assert "page_disp" in pages_n and "page_k_min" not in pages_n and "page_k_max" not in pages_n
    P_tot = int(pages_n["page_m"].numel())
    assert P_tot >= 4, f"Expected >= 4 L2 pages, got {P_tot}"
    assert torch.equal(pages_n["page_head_offs"], pages_e["page_head_offs"])
    assert torch.equal(pages_n["page_slot_start"], pages_e["page_slot_start"])
    assert torch.equal(pages_n["page_slot_cnt"], pages_e["page_slot_cnt"])
    assert torch.equal(pages_n["page_docs"], pages_e["page_docs"])
    assert (pages_n["page_m"] - pages_e["page_m"]).abs().max().item() < 1e-4
    assert (pages_n["page_k_mean"] - pages_e["page_k_mean"]).abs().max().item() < 1e-4
    assert (pages_n["page_v_mean"] - pages_e["page_v_mean"]).abs().max().item() < 1e-4
    assert (pages_n["page_disp"] - pages_e["page_disp"]).abs().max().item() < 1e-4

    # Verify doc purity, exact mass conservation, and exact centered-variance page_disp on every page
    slot_k = comp["K_slot"].float()
    slot_m = comp["M_slot"].float()
    slot_docs = comp["slot_docs"]
    for p_i in range(P_tot):
        s0 = int(pages_n["page_slot_start"][p_i].item())
        cnt = int(pages_n["page_slot_cnt"][p_i].item())
        assert 1 <= cnt <= page_size
        # Strictly single doc_id per page
        assert (slot_docs[s0 : s0 + cnt] == pages_n["page_docs"][p_i]).all().item()
        # Exact mass conservation
        m_sub = slot_m[s0 : s0 + cnt]
        m_sum = m_sub.sum().item()
        assert abs(pages_n["page_m"][p_i].item() - m_sum) < 1e-4
        # Exact centered-variance page_disp == sqrt(sum m_s ||k_s - k_mean||^2 / sum m_s)
        k_sub = slot_k[s0 : s0 + cnt]
        km = pages_n["page_k_mean"][p_i]
        if cnt <= 1:
            exp_disp = 0.0
        else:
            diff_k = k_sub - km.unsqueeze(0)
            exp_disp = math.sqrt(max(0.0, ((m_sub * (diff_k * diff_k).sum(dim=-1)).sum().item()) / max(m_sum, 1e-12)))
        assert abs(pages_n["page_disp"][p_i].item() - exp_disp) < 1e-4

    # 2. l2_hot_read_v4 & l2_twohop_expand_attn_v4 parity (fwd + bwd) with zero overflow (u_b ~ N(0,1))
    u_b_no_ovf = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b_no_ovf, w_raw, sink, gam)]
    comp_e = s4.slot_compress_kv_v4_eager(ae[1], ae[2], ae[3], ae[4], fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(
        comp_e["K_slot"], comp_e["V_slot"], comp_e["M_slot"], comp_e["slot_docs"], comp_e["head_offs"],
        page_size=page_size,
    )
    oh_e, voi_e, tpi_e = s4.l2_hot_read_v4_eager(ae[0], comp_e, pe, doc, ae[5], ae[6], top_k2=4)
    of_e, aux_e = s4.l2_twohop_expand_attn_v4_eager(ae[0], comp_e, pe, tpi_e, doc, ae[5], ae[6], top_k=4)
    gh = torch.randn_like(oh_e) * 0.2
    gf = torch.randn_like(of_e) * 0.2
    ((oh_e * gh).sum() + (of_e * gf).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b_no_ovf, w_raw, sink, gam)]
    comp_n = s4.slot_compress_kv_v4(an[1], an[2], an[3], an[4], fo, ro, doc, s_cap_ratio=4.0)
    assert int(comp_n["overflow_count"].item()) == 0
    pn = s4.l2_pack_pages_v4(
        comp_n["K_slot"], comp_n["V_slot"], comp_n["M_slot"], comp_n["slot_docs"], comp_n["head_offs"],
        page_size=page_size,
    )
    oh_n, voi_n, tpi_n = s4.l2_hot_read_v4(an[0], comp_n, pn, doc, an[5], an[6], top_k2=4)
    of_n, aux_n = s4.l2_twohop_expand_attn_v4(an[0], comp_n, pn, tpi_n, doc, an[5], an[6], top_k=4)
    ((oh_n * gh).sum() + (of_n * gf).sum()).backward()

    assert torch.isfinite(voi_n).all()
    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (oh_n.float() - oh_e.float()).abs().max().item() < tol
    assert (voi_n - voi_e).abs().max().item() < tol
    assert (of_n.float() - of_e.float()).abs().max().item() < tol
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-3, f"L2 FP32 grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-4)
            assert rel < 0.05, f"L2 BF16 grad {idx_i}: rel={rel:.4f}"

    # 2b. Verify eager vs NVRTC parity EVEN UNDER OVERFLOW (u_b=+1.2, s_cap_ratio=3.0) incl. overflow_count & u_b grad!
    if dtype == torch.float32:
        aoe = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
        coe = s4.slot_compress_kv_v4_eager(aoe[1], aoe[2], aoe[3], aoe[4], fo, ro, doc, s_cap_ratio=3.0)
        poe = s4.l2_pack_pages_v4_eager(
            coe["K_slot"], coe["V_slot"], coe["M_slot"], coe["slot_docs"], coe["head_offs"], page_size=page_size,
        )
        ohe, ente, tpie = s4.l2_hot_read_v4_eager(aoe[0], coe, poe, doc, aoe[5], aoe[6], top_k2=4)
        ofe, _ = s4.l2_twohop_expand_attn_v4_eager(aoe[0], coe, poe, tpie, doc, aoe[5], aoe[6], top_k=4)
        ((ohe * gh).sum() + (ofe * gf).sum()).backward()

        aon = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
        con = s4.slot_compress_kv_v4(aon[1], aon[2], aon[3], aon[4], fo, ro, doc, s_cap_ratio=3.0)
        pon = s4.l2_pack_pages_v4(
            con["K_slot"], con["V_slot"], con["M_slot"], con["slot_docs"], con["head_offs"], page_size=page_size,
        )
        ohn, entn, tpin = s4.l2_hot_read_v4(aon[0], con, pon, doc, aon[5], aon[6], top_k2=4)
        ofn, _ = s4.l2_twohop_expand_attn_v4(aon[0], con, pon, tpin, doc, aon[5], aon[6], top_k=4)
        ((ohn * gh).sum() + (ofn * gf).sum()).backward()

        assert int(con["overflow_count"].item()) > 0
        assert int(coe["overflow_count"].item()) == int(con["overflow_count"].item())
        assert (ohn - ohe).abs().max().item() < 1e-4
        assert (entn - ente).abs().max().item() < 1e-4
        assert (ofn - ofe).abs().max().item() < 1e-4
        for idx_i, (ge, gn) in enumerate(zip(aoe, aon)):
            assert (gn.grad - ge.grad).abs().max().item() < 1e-3, f"Overflow L2 grad mismatch {idx_i}"

    # 3. Exact equivalences when top_k2 >= n_pages (and top_page_idx == -1):
    # (a) l2_twohop_expand_attn_v4(top_k2 >= n_pages) == slot_compress_and_attn_v4_eager (fwd + ALL bwd incl u_b!)
    # (b) l2_twohop_expand_attn_v4(top_page_idx == -1) == l2_hot_read_v4
    # (c) On uniform-key/value sequence, l2_hot_read_v4 == l2_twohop_expand_attn_v4 == slot_attend_cached_v4!
    if dtype == torch.float32:
        # Full L1 + merge-STE grad equivalence when top_k2 >= n_pages
        ar = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b_no_ovf, w_raw, sink, gam)]
        or_, _ = s4.slot_compress_and_attn_v4_eager(ar[0], ar[1], ar[2], ar[3], ar[4], fo, ro, doc, ar[5], ar[6], s_cap_ratio=4.0)
        (or_ * gf).sum().backward()

        al = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b_no_ovf, w_raw, sink, gam)]
        comp_l = s4.slot_compress_kv_v4(al[1], al[2], al[3], al[4], fo, ro, doc, s_cap_ratio=4.0)
        pl = s4.l2_pack_pages_v4(
            comp_l["K_slot"], comp_l["V_slot"], comp_l["M_slot"], comp_l["slot_docs"], comp_l["head_offs"],
            page_size=page_size,
        )
        _, _, tpi_all = s4.l2_hot_read_v4(al[0].detach(), comp_l, pl, doc, al[5].detach(), al[6].detach(), top_k2=64)
        of_all, _ = s4.l2_twohop_expand_attn_v4(al[0], comp_l, pl, tpi_all, doc, al[5], al[6])
        (of_all * gf).sum().backward()
        assert (of_all - or_).abs().max().item() < 1e-5
        for idx_i, (gr, gl) in enumerate(zip(ar, al)):
            assert (gl.grad - gr.grad).abs().max().item() < 1e-4, f"L2 top_k2>=n_pages grad mismatch arg {idx_i}"

        with torch.no_grad():
            o_l1, _ = s4.slot_attend_cached_v4(q, comp, doc, sink, gam)
            oh_c, _, tpi_c = s4.l2_hot_read_v4(q, comp, pages_n, doc, sink, gam, top_k2=64)
            o_2hop_c, _ = s4.l2_twohop_expand_attn_v4(q, comp, pages_n, tpi_c, doc, sink, gam)
            assert (o_2hop_c - o_l1).abs().max().item() < 1e-5

            # top_page_idx == -1 (no pages expanded) == l2_hot_read_v4
            tpi_none = torch.full_like(tpi_c[:, :, :, :4], -1)
            o_2hop_none, _ = s4.l2_twohop_expand_attn_v4(q, comp, pages_n, tpi_none, doc, sink, gam)
            assert (o_2hop_none - oh_c).abs().max().item() < 1e-5

            # Uniform K, V per doc: L2 hot read MUST equal L2 two-hop expand (and L1)!
            k_uni = F.normalize(torch.randn(1, 1, H, dh, device=dev), dim=-1).expand(B, T, H, dh).contiguous()
            v_uni = torch.randn(1, 1, H, dh, device=dev).expand(B, T, H, dh).contiguous()
            comp_u = s4.slot_compress_kv_v4(k_uni, v_uni, u_b_no_ovf, w_raw, fo, ro, doc, s_cap_ratio=4.0)
            pages_u = s4.l2_pack_pages_v4(
                comp_u["K_slot"], comp_u["V_slot"], comp_u["M_slot"], comp_u["slot_docs"], comp_u["head_offs"],
                page_size=page_size,
            )
            oh_u, _, tpi_u = s4.l2_hot_read_v4(q, comp_u, pages_u, doc, sink, gam, top_k2=64)
            of_u, _ = s4.l2_twohop_expand_attn_v4(q, comp_u, pages_u, tpi_u, doc, sink, gam)
            assert (oh_u - of_u).abs().max().item() < 1e-5


# ===========================================================================
# 3. Full Model Invariants (`LoopOmniV4Model`)
# ===========================================================================

def _small_v4_model_cfg(seq_len: int = 96, vocab_size: int = 512, **overrides):
    from src.config import DEFAULT_LOOP_OMNI_V4_PARAMS, ModelConfig

    params = dict(DEFAULT_LOOP_OMNI_V4_PARAMS)
    params.update({
        "prelude_layers": 3,
        "core_layers": 4,
        "coda_layers": 1,
        "kda_rank": 64,
        "d_raw": 128,
        "moe_shared_dim": 128,
        "moe_routed_pc": 4,
        "moe_routed_dim": 128,
        "moe_pc_topk": 2,
        "moe_core_shared_dim": 256,
        "moe_routed_core": 8,
        "moe_core_routed_dim": 64,
        "moe_core_topk": 2,
        "pkm_grid": 16,
        "pkm_key_dim": 32,
        "pkm_val_dim": 128,
        "pkm_topk": 4,
        "enable_multimodal": False,
        "enable_sleep": False,
        "enable_l2_fetch_gate": True,
        "enable_adaptive_l2_pages": True,
        "l2_page_size": 4,
        "l2_page_max_slots": 16,
        "l2_top_pages": 4,
        "loop_warmup_steps": 10,
        "slot_warmup_steps": 10,
        "page_warmup_steps": 10,
        "bw_warmup_steps": 10,
        "raw_drop_prob": 0.0,
    })
    params.update(overrides)
    return ModelConfig(
        depth=params["prelude_layers"] + params["core_layers"] + params["coda_layers"],
        sequence_len=seq_len,
        aspect_ratio=32,
        head_dim=64,
        n_kv_heads=None,
        vocab_size=vocab_size,
        n_embd=256,
        n_head=4,
        n_head_kv=4,
        arch="loop_omni_v4",
        loop_omni_v4=params,
    )


def test_v040_200m_exact_param_ledger_matches_spec_and_cleanliness():
    """Verify LoopOmniV4Model(200M) matches spec §2.1 to the single parameter & has zero forbidden legacy items."""
    from src.config import load_config
    from src.loop_omni_v4 import (
        KDAPlusAttentionV4,
        LoopOmniV4Config,
        SlotPyramidAttentionV4,
        build_loop_omni_v4_model,
    )

    cfg = load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json")
    cfg.model.vocab_size = 65536
    model = build_loop_omni_v4_model(cfg.model, compute_dtype=torch.float32)

    ledger = model.param_ledger()
    assert model.num_params() == 211_830_213
    assert model.num_scaling_params() == 178_275_781
    assert ledger == {
        "total": 211_830_213,
        "non_emb": 178_275_781,
        "waking": 200_013_751,
        "sleep": 11_816_462,
        "emb": 33_554_432,
        "vision": 2_416_424,
        "audio": 980_224,
        "kda": 9_254_168,
        "slot_and_raw": 1_677_424,
        "pc_moe": 22_036_480,
        "core_moe": 110_362_624,
        "dyn_pkm": 19_711_490,
        "norms_and_loop": 20_485,
    }

    # Verify anchor_orth_decay == 0.0 locked (reject non-zero) & coda_layers >= 1 allowed
    assert model.cfg.anchor_orth_decay == 0.0
    with pytest.raises(ValueError, match="anchor_orth_decay"):
        LoopOmniV4Config(sequence_len=64, vocab_size=512, n_embd=256, n_head=4, head_dim=64, anchor_orth_decay=0.25)
    with pytest.raises(ValueError, match="coda"):
        LoopOmniV4Config(sequence_len=64, vocab_size=512, n_embd=256, n_head=4, head_dim=64, coda_layers=0)

    # Verify exact 3+4+1 (7 KDA+ : 1 SlotMHA) single-pyramid waking layout
    assert len(model.prelude) == 3 and len(model.core) == 4 and len(model.coda) == 1
    assert isinstance(model.prelude[0].attn, KDAPlusAttentionV4)
    assert isinstance(model.prelude[1].attn, KDAPlusAttentionV4)
    assert isinstance(model.prelude[2].attn, KDAPlusAttentionV4)
    assert isinstance(model.core[0].attn, SlotPyramidAttentionV4)
    assert isinstance(model.core[1].attn, KDAPlusAttentionV4)
    assert isinstance(model.core[2].attn, KDAPlusAttentionV4)
    assert isinstance(model.core[3].attn, KDAPlusAttentionV4)
    assert isinstance(model.coda[0].attn, KDAPlusAttentionV4)
    assert len(model._kda_modules) == 7
    assert len(model._slot_modules) == 1

    # Verify zero forbidden legacy components & deleted mixed EMAs / learned memory gates / PI buffers
    all_names = (
        [n for n, _ in model.named_modules()]
        + [n for n, _ in model.named_parameters()]
        + [n for n, _ in model.named_buffers()]
    )
    all_segs = {seg for n in all_names for seg in n.split(".")}
    for forbidden in (
        "infi_scorer", "gamma_r", "mu_loop_mod", "mu_slot_head", "sliding_window", "l1_window",
        "w_b", "w_eta0", "w_eta1", "w_s", "b_slot",
        "w_page_k", "w_page_m", "w_page_cos", "b_page",
        "w_fetch", "w_ent", "b_fetch",
        "b_loop", "raw_w_beta_slot", "raw_w_beta_page", "raw_w_beta_bw",
        "lambda_slot", "lambda_page", "lambda_bw", "lambda_loop_eff",
        "loop_x_mean_ema", "loop_z_mean_ema", "loop_z_var_ema", "k_mean_ema",
    ):
        assert forbidden not in all_segs, f"Forbidden legacy symbol found: {forbidden}"
    assert not any("e_ema_" in n for n in all_names), "Forbidden PI buffer e_ema_* found"
    # Verify exact 6-group sleep matrices in 3+4+1 (136 matrices, 196,543,488 params)
    from src.sleep_v4 import sleep_waking_group_map
    gmap_200m = sleep_waking_group_map(model)
    assert len(gmap_200m) == 136
    assert sum(model.get_parameter(n).numel() for n in gmap_200m) == 196_543_488
    v4_src = (ROOT / "src" / "loop_omni_v4.py").read_text(encoding="utf-8")
    assert "2.0 * p_r - 1.0" not in v4_src and "2 * p_r - 1" not in v4_src


def test_trapezoidal_probe_ste_exactness_and_beta_gradients():
    """Verify Trapezoidal Probe STE exactness (E[dL/dp] = f(1)-f(0)) & live LoopGate/w_beta_loop/w_w grads."""
    from src.loop_omni_v4 import _symmetric_trapezoidal_ste, build_loop_omni_v4_model

    # 1. Analytic Monte-Carlo quadratic proof for _symmetric_trapezoidal_ste (want=1 & want=0)
    torch.manual_seed(0)
    N = 150_000
    eps = 0.05
    a = 2.0
    valid = torch.ones(N, dtype=torch.bool)
    for m_star in (1.0, 0.85, 0.30):
        true_delta = 0.5 * a * ((1.0 - m_star) ** 2 - m_star ** 2)
        for p_val in (0.80, 0.20):  # want=1 and want=0
            p = torch.full((N,), p_val, requires_grad=True)
            want, run_mask, m_fwd, m_ste, next_keep = _symmetric_trapezoidal_ste(
                p, valid, eps=eps, training_grad=True,
            )
            dh = torch.ones(N, requires_grad=True)
            loss = (0.5 * a * (m_ste * dh - m_star) ** 2).sum()
            loss.backward()
            emp_dp = p.grad.mean().item()
            assert abs(emp_dp - true_delta) < 0.03, f"m*={m_star} p={p_val}: got {emp_dp}, true {true_delta}"
            # Crucially: even when want=0 (p=0.20), explore_1 delivers non-zero grad to Core (dh)
            # whenever f'(1) = a * (1 - m_star) != 0!
            if abs(1.0 - m_star) > 1e-3:
                assert dh.grad.abs().mean().item() > 1e-3

    # 2. Live CUDA model gradients into LoopGate, raw_w_beta_loop, and smooth non-STE w_w
    _require_cuda()
    torch.manual_seed(42)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(seq_len=96, vocab_size=512, l2_page_size=4, enable_l2_fetch_gate=True)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    model.train()

    with torch.no_grad():
        model.tau_cold.fill_(0.7)
        model.tau_hot.fill_(0.8)
        model.tau_bw.fill_(-4.0)

    idx = torch.randint(1, 512, (2, 96), device=dev)
    tgt = torch.randint(1, 512, (2, 96), device=dev)

    # At beta_compute != 1.0, raw_w_beta_loop + LoopGate + smooth w_w MUST get finite non-zero gradients
    model.zero_grad(set_to_none=True)
    _, loss = model(idx, tgt, beta_compute=0.5, beta_cold=0.5, beta_hot=0.5, beta_bw=0.5, record_stats=False)
    assert torch.isfinite(loss).item()
    loss.backward()

    for pname, param in (
        ("raw_w_beta_loop", model.raw_w_beta_loop),
        ("raw_alpha_loop", model.raw_alpha_loop),
        ("w_loop.weight", model.w_loop.weight),
        ("w_loop_meta", model.w_loop_meta),
        ("L3.w_w.weight", model._slot_modules[0].w_w.weight),
        ("L3.w_w.bias", model._slot_modules[0].w_w.bias),
    ):
        assert param.grad is not None, f"Missing grad on {pname}"
        assert torch.isfinite(param.grad).all().item(), f"Non-finite grad on {pname}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad on {pname}"

    # At beta_compute == 1.0 (log(1.0) == 0.0), raw_w_beta_loop should have zero/None grad
    model.zero_grad(set_to_none=True)
    _, loss_b1 = model(idx, tgt, beta_compute=1.0, beta_cold=1.0, beta_hot=1.0, beta_bw=1.0, record_stats=True)
    loss_b1.backward()
    assert model.raw_w_beta_loop.grad is None or model.raw_w_beta_loop.grad.abs().item() == 0.0

    # Verify loop_depth_hist uses raw unweighted integer depths (bucket 5 MUST be reachable during training,
    # not skipped due to Horvitz-Thompson (1-eps)^(-r) rounding sum_{r<5} = 5.55 -> 6!)
    with torch.no_grad():
        model.w_loop.weight.zero_()
        model.w_loop_meta.zero_()
        model.b_ctrl_loop.fill_(6.0)  # all tokens want=1 -> ~5% probe_skip per step -> exact d=5 tokens exist!
    torch.manual_seed(123)
    idx_big = torch.randint(1, 512, (4, 96), device=dev)
    tgt_big = torch.randint(1, 512, (4, 96), device=dev)
    _, _ = model(idx_big, tgt_big, record_stats=True)
    hist = model.last_probes["loop_depth_hist"]
    assert hist.shape == (9,) and abs(hist.sum().item() - 1.0) < 1e-5
    assert hist[5].item() > 0.0, f"loop_depth_hist[5] was skipped (HT rounding bug): {hist.tolist()}"


def test_post_step_damped_pi_single_ddp_reduce_and_record_stats_isolation():
    """Verify 1st-order Newton b_ctrl_loop + KKT lambda_loop + geometric tau_{cold,hot,bw} + k_var_ema,
    1 fused DDP reduce call, record_stats=False zero mutation, and fixed-L2 tau_hot freeze."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(77)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(seq_len=96, vocab_size=512, l2_page_size=4, enable_l2_fetch_gate=True)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    model.train()
    with torch.no_grad():
        model.tau_cold.fill_(0.8)
        model.tau_hot.fill_(0.9)
        model.tau_bw.fill_(-2.0)

    idx = torch.randint(1, 512, (2, 96), device=dev)
    tgt = torch.randint(1, 512, (2, 96), device=dev)

    def _snapshot():
        return {
            "b_ctrl": model.b_ctrl_loop.clone(),
            "tau_c": model.tau_cold.clone(),
            "tau_h": model.tau_hot.clone(),
            "tau_b": model.tau_bw.clone(),
            "lam_l": model.lambda_loop.clone(),
            "h_ema": model.loop_h_mean_ema.clone(),
            "dh_ema": model.loop_dh_mean_ema.clone(),
            "z0_var": model.loop_z0_var_ema.clone(),
            "zr_var": model.loop_zr_var_ema.clone(),
            "g_ce": model.loop_g_ce_ema.clone(),
            "g_c": model.loop_g_c_ema.clone(),
            "step_l": model._step_loop_tok_cnt.clone(),
            "step_gce": model._step_loop_g_ce_sum.clone(),
            "step_gcn": model._step_loop_gc_num.clone(),
            "k_var": [sm.k_var_ema.clone() for sm in model._slot_modules],
            "sl_var": [sm.slot_var_ema.clone() for sm in model._slot_modules],
            "step_k": [sm._step_k_step_cnt.clone() for sm in model._slot_modules],
            "step_sl": [sm._step_slot_step_cnt.clone() for sm in model._slot_modules],
            "step_s": [sm._step_nonforced_cnt.clone() for sm in model._slot_modules],
            "step_p": [sm._step_page_nonforced_cnt.clone() for sm in model._slot_modules],
            "step_pt": [sm._step_page_tok_cnt.clone() for sm in model._slot_modules],
            "step_f": [sm._step_fetch_cnt.clone() for sm in model._slot_modules],
            "step_bws": [sm._step_bw_slots_sum.clone() for sm in model._slot_modules],
            "step_bwt": [sm._step_bw_tok_cnt.clone() for sm in model._slot_modules],
            "moe_b": [m.expert_bias.clone() for m in model._moe_modules],
            "moe_c": [m._step_counts.clone() for m in model._moe_modules],
            "pkm_b": [p.slot_bias.clone() for p in model._pkm_modules],
            "pkm_c": [p._step_slot_counts.clone() for p in model._pkm_modules],
        }

    # 1. record_stats=False MUST cause strictly zero mutation to waking accumulators/thresholds/EMAs/MoE/PKM biases
    snap0 = _snapshot()
    model.zero_grad(set_to_none=True)
    _, loss_nr = model(idx, tgt, beta_compute=0.4, beta_cold=1.5, beta_hot=0.5, beta_bw=0.3, record_stats=False)
    loss_nr.backward()
    snap1 = _snapshot()
    for k in ("b_ctrl", "tau_c", "tau_h", "tau_b", "lam_l", "h_ema", "dh_ema", "z0_var", "zr_var", "g_ce", "g_c", "step_l", "step_gce", "step_gcn"):
        assert torch.equal(snap0[k], snap1[k]), f"record_stats=False mutated {k}"
    for k in ("k_var", "sl_var", "step_k", "step_sl", "step_s", "step_p", "step_pt", "step_f", "step_bws", "step_bwt", "moe_b", "moe_c", "pkm_b", "pkm_c"):
        for a, b in zip(snap0[k], snap1[k]):
            assert torch.equal(a, b), f"record_stats=False mutated {k}"

    # post_step() when ALL microbatches had record_stats=False must leave thresholds & EMAs untouched!
    model.post_step(reduce_fn=None, lr_mult=1.0)
    snap2 = _snapshot()
    for k in ("b_ctrl", "tau_c", "tau_h", "tau_b", "lam_l", "h_ema", "dh_ema", "z0_var", "zr_var", "g_ce", "g_c"):
        assert torch.equal(snap0[k], snap2[k]), f"empty post_step mutated {k}"
    for a, b in zip(snap0["k_var"], snap2["k_var"]):
        assert torch.equal(a, b), "empty post_step mutated k_var_ema"
    for a, b in zip(snap0["sl_var"], snap2["sl_var"]):
        assert torch.equal(a, b), "empty post_step mutated slot_var_ema"

    # 2. record_stats=True + post_step(reduce_fn=...) invokes reduce_fn EXACTLY ONCE and updates all controllers smoothly
    reduce_calls = [0]

    def _counting_reduce(t: torch.Tensor) -> torch.Tensor:
        reduce_calls[0] += 1
        return t

    prev_ctrl = (
        model.b_ctrl_loop.item(),
        model.tau_cold.item(),
        model.tau_hot.item(),
        model.tau_bw.item(),
        model.lambda_loop.item(),
    )
    prev_kvar = [sm.k_var_ema.clone() for sm in model._slot_modules]
    prev_slvar = [sm.slot_var_ema.clone() for sm in model._slot_modules]
    for step_i in range(5):
        model.zero_grad(set_to_none=True)
        _, loss_r = model(idx, tgt, record_stats=True)
        assert torch.isfinite(loss_r).item()
        loss_r.backward()
        model.post_step(reduce_fn=_counting_reduce, lr_mult=1.0)
        assert reduce_calls[0] == step_i + 1, f"Expected 1 fused reduce_fn call per step, got {reduce_calls[0]}"
        for buf in (
            model.b_ctrl_loop, model.tau_cold, model.tau_hot, model.tau_bw,
            model.lambda_loop, model.loop_h_mean_ema, model.loop_dh_mean_ema,
            model.loop_z0_mean_ema, model.loop_z0_var_ema,
            model.loop_zr_mean_ema, model.loop_zr_var_ema,
            model.loop_g_ce_ema, model.loop_g_c_ema,
        ):
            assert torch.isfinite(buf).all().item()

    cur_ctrl = (
        model.b_ctrl_loop.item(),
        model.tau_cold.item(),
        model.tau_hot.item(),
        model.tau_bw.item(),
        model.lambda_loop.item(),
    )
    assert cur_ctrl[0] != prev_ctrl[0], "1st-order Newton did not update b_ctrl_loop"
    assert cur_ctrl[1] != prev_ctrl[1], "1st-order update did not update tau_cold"
    assert cur_ctrl[2] != prev_ctrl[2], "1st-order update did not update tau_hot"
    assert cur_ctrl[3] != prev_ctrl[3], "1st-order update did not update tau_bw"
    assert -6.0 <= cur_ctrl[0] <= 6.0
    assert 0.05 <= cur_ctrl[1] <= 4.0
    assert 0.05 <= cur_ctrl[2] <= 4.0
    assert -10.0 <= cur_ctrl[3] <= 10.0
    assert 0.0 <= cur_ctrl[4] <= 2.0
    assert any(not torch.equal(sm.k_var_ema, pv) for sm, pv in zip(model._slot_modules, prev_kvar))
    assert any(not torch.equal(sm.slot_var_ema, pv) for sm, pv in zip(model._slot_modules, prev_slvar))

    # 3. With enable_adaptive_l2_pages=False, tau_hot MUST remain frozen
    model.set_stage_flags(enable_adaptive_l2_pages=False)
    th_snap = model.tau_hot.clone()
    model.zero_grad(set_to_none=True)
    _, loss_fix = model(idx, tgt, record_stats=True)
    loss_fix.backward()
    model.post_step(reduce_fn=None, lr_mult=1.0)
    assert torch.equal(model.tau_hot, th_snap)


def test_vision_2d_axial_rope_invariance_isolation_and_hp1_ocr():
    """Verify 2D Axial RoPE (base=100) translation invariance, frame isolation, H_p=1 OCR, & multimodal fwd+bwd."""
    _require_cuda()
    from src.loop_omni_v4 import VisionFrontendV4, apply_2d_axial_rope, build_loop_omni_v4_model

    torch.manual_seed(19)
    dev = torch.device("cuda")

    # 1. Exact relative (dy, dx) translation invariance for base=100.0
    dh = 64
    half = dh // 2
    n_pairs = half // 2
    inv_freq = 100.0 ** (-2.0 * torch.arange(n_pairs, device=dev, dtype=torch.float32) / float(half))
    q0 = torch.randn(1, 4, dh, device=dev)
    k0 = torch.randn(1, 4, dh, device=dev)
    y1, x1 = torch.tensor([3], device=dev), torch.tensor([5], device=dev)
    y2, x2 = torch.tensor([11], device=dev), torch.tensor([2], device=dev)
    dot1 = (apply_2d_axial_rope(q0, y1, x1, inv_freq) * apply_2d_axial_rope(k0, y2, x2, inv_freq)).sum(dim=-1)
    dot2 = (apply_2d_axial_rope(q0, y1 + 7, x1 + 11, inv_freq) * apply_2d_axial_rope(k0, y2 + 7, x2 + 11, inv_freq)).sum(dim=-1)
    assert (dot1 - dot2).abs().max().item() < 1e-5

    # 2. VisionFrontendV4: strict single-frame isolation + H_p=1 single-line OCR finite (fwd+bwd)
    vf = VisionFrontendV4(d_model=256, n_head=4, head_dim=64, rope_base=100.0).to(dev)
    patches = torch.randint(0, 256, (16, 3, 16, 16), device=dev, dtype=torch.uint8)
    h_pos = torch.zeros(16, dtype=torch.int64, device=dev)  # H_p = 1 single-line OCR!
    w_pos = torch.cat([torch.arange(8, device=dev), torch.arange(8, device=dev)])
    fg = torch.cat([torch.zeros(8, dtype=torch.int64, device=dev), torch.ones(8, dtype=torch.int64, device=dev)])

    out_a = vf(patches, h_pos=h_pos, w_pos=w_pos, frame_group_id=fg)
    assert out_a.shape == (16, 256) and torch.isfinite(out_a).all().item()

    # Perturb frame 1 completely -> frame 0 must be identical!
    patches_b = patches.clone()
    patches_b[8:] = (patches_b[8:].to(torch.int32) ^ 0xFF).to(torch.uint8)
    out_b = vf(patches_b, h_pos=h_pos, w_pos=w_pos, frame_group_id=fg)
    assert (out_a[:8] - out_b[:8]).abs().max().item() < 1e-5

    # Full-image H_p=1 OCR (16x384 -> 1x24 patches) finite fwd+bwd
    img_ocr = torch.randn(1, 3, 16, 384, device=dev, requires_grad=True)
    out_ocr = vf.forward_images(img_ocr)
    assert out_ocr.shape == (1, 24, 256) and torch.isfinite(out_ocr).all().item()
    out_ocr.pow(2).mean().backward()
    assert torch.isfinite(img_ocr.grad).all().item()

    # 3. Full multimodal LoopOmniV4Model fwd+bwd (text + H_p=1 vision + audio + skip_mm)
    mc = _small_v4_model_cfg(seq_len=32, vocab_size=512, enable_multimodal=True, enable_l2_fetch_gate=False)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    model.train()
    B, T = 2, 32
    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)
    mod_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    mod_id[:, 4:10] = 1
    mod_id[:, 14:18] = 2
    tgt[:, 4:10] = -100
    tgt[:, 14:18] = -100
    frm_id = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    frm_id[:, 4:10] = 0
    hp_m = torch.zeros((B, T), dtype=torch.int32, device=dev)  # H_p=1
    wp_m = torch.zeros((B, T), dtype=torch.int32, device=dev)
    wp_m[:, 4:10] = torch.arange(6, device=dev, dtype=torch.int32)
    vp = torch.randint(0, 256, (12, 3, 16, 16), device=dev, dtype=torch.uint8)
    am = torch.randn(8, 80, 8, device=dev, dtype=torch.float16)
    aseg = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=dev)

    _, loss_mm = model(
        idx, tgt, modality_id=mod_id, frame_id=frm_id, h_pos=hp_m, w_pos=wp_m,
        vision_patches=vp, audio_mels=am, audio_seg_id=aseg,
    )
    assert torch.isfinite(loss_mm).item()
    loss_mm.backward()
    assert model.vision_stem.coord_mlp.fc1.weight.grad is not None
    assert torch.isfinite(model.vision_stem.coord_mlp.fc1.weight.grad).all().item()
    aud_grads = [p.grad for p in model.audio_stem.parameters() if p.grad is not None]
    assert aud_grads and all(torch.isfinite(g).all().item() for g in aud_grads)


def test_butterfly_sleep_freeze_identity_and_phase3_meta_e2e():
    """Verify Phase 3A 6-group Full-Model Sleep-Teacher: freeze/unfreeze, matrix-only exclusion,
    exact step-0 KL==0, Hidden-Space Clairaut-JVP FD check, Phase 3 E2E grads & zero stats pollution."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model
    from src.sleep_v4 import (
        SLEEP_FUNC_GROUPS,
        chunked_kl_scalar,
        evaluate_sleep_head,
        forward_waking_hidden_v4,
        run_sleep_wings_hidden,
        sleep_waking_group_map,
    )

    torch.manual_seed(2026)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(seq_len=48, vocab_size=128, enable_sleep=False, enable_l2_fetch_gate=True)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()

    sleep_named = [
        ("sleep_prelude", model.sleep_prelude),
        ("sleep_coda", model.sleep_coda),
        ("norm_sleep", model.norm_sleep),
        ("sleep_w_teach", model.sleep_w_teach),
        ("sleep_w_obs", model.sleep_w_obs),
        ("sleep_w_distill", model.sleep_w_distill),
        ("sleep_w_plast", model.sleep_w_plast),
        ("sleep_w_decay", model.sleep_w_decay),
    ]
    # 1. enable_sleep=False freezes ALL sleep wing & head params
    for sname, smod in sleep_named:
        for pn, p in smod.named_parameters():
            assert p.requires_grad is False, f"{sname}.{pn} should be frozen when enable_sleep=False"

    # 2. Matrix-only 6-group partition strictly excludes 1D scalars (ssmax_gamma), depthwise convs, & STE gates
    from src.sleep_v4 import classify_sleep_param_6grp
    assert classify_sleep_param_6grp("raw_alpha_loop", None) is None
    gmap = sleep_waking_group_map(model)
    assert set(gmap.values()) == set(SLEEP_FUNC_GROUPS)
    for name in gmap:
        p = model.get_parameter(name)
        assert p.ndim >= 2, f"1D scalar/norm leaked into sleep delta: {name} {tuple(p.shape)}"
        assert not (p.ndim == 3 and p.shape[1] == 1), f"Depthwise 1D conv leaked into sleep delta: {name}"
        for forbidden in (
            "ssmax_gamma", "w_loop", "raw_alpha_loop", "raw_w_beta", "sleep_",
        ):
            assert forbidden not in name, f"Protected param leaked into sleep delta: {name}"

    # 3. Step-0 SleepPrelude exact identity & exact step-0 KL(q_teach || p_wake) == 0.0 (W_teach == 0, temp == 1.0)
    model.eval()
    x1 = torch.randint(1, 128, (1, 48), device=dev)
    y1 = torch.randint(1, 128, (1, 48), device=dev)
    x2 = torch.randint(1, 128, (1, 48), device=dev)
    y2 = torch.randint(1, 128, (1, 48), device=dev)
    x_anc = torch.randint(1, 128, (1, 48), device=dev)
    with torch.no_grad():
        e_probe = torch.randn(1, 16, mc.n_embd, device=dev, dtype=torch.float32)
        h_p = e_probe
        for sblk in model.sleep_prelude:
            h_p = sblk(h_p)
        assert (h_p - e_probe).abs().max().item() == 0.0

        h_ref, _ = forward_waking_hidden_v4(model, x1)
        h_sl = run_sleep_wings_hidden(model, x1, beta_sleep=0.2, max_sleep_steps=4)
        assert isinstance(h_sl, torch.Tensor)
        t0 = evaluate_sleep_head(model, h_sl, h_ref)
        kl0 = chunked_kl_scalar(h_ref, t0["h_teach"], model.wte.weight, model.wte.weight, ce_chunk=32)
        assert kl0 == 0.0, f"Expected exact step-0 KL == 0.0, got {kl0}"

    # 4. Flip enable_sleep=True -> unfreezes all sleep wing & head params
    model.set_stage_flags(enable_sleep=True)
    for sname, smod in sleep_named:
        for pn, p in smod.named_parameters():
            assert p.requires_grad is True, f"{sname}.{pn} should be trainable when enable_sleep=True"

    # 5. Frozen-mask Hidden-Space Clairaut-Swap JVP finite-difference gradient verification on real NVRTC model
    with torch.no_grad():
        for blk in model.sleep_prelude:
            blk.post_attn_norm.weight.fill_(0.15)
            blk.post_mlp_norm.weight.fill_(0.15)
        torch.nn.init.normal_(model.sleep_w_teach.weight, std=0.05)
    model.eval()
    model.refresh_bf16_shadows()

    delta0 = {k: torch.randn_like(v, dtype=torch.float32) * 0.01 for k, v in model.zero_sleep_delta(device=dev, dtype=torch.float32).items()}
    nd, _, cache = model.sleep_consolidate_step(
        x1, y1, delta0, x_anchor=x_anc, beta_sleep=0.2, max_sleep_steps=4,
        n_inner_steps=1, anchor_weight=0.5, ce_chunk=32, record_jvp_masks=True,
    )
    x2_masks: dict[str, Any] = {}
    waking_names = cache["waking_names"]
    waking_params = [model.get_parameter(n) for n in waking_names]
    with model.apply_sleep_delta(nd, scale=1.0):
        h2_b, _ = forward_waking_hidden_v4(model, x2, record_masks=x2_masks)
        l2 = F.cross_entropy((h2_b.float() @ model.wte.weight.float().T).reshape(-1, 128), y2.reshape(-1))
        u_tup = torch.autograd.grad(l2, waking_params, allow_unused=True)
        u_map = {
            n: (torch.zeros_like(p, dtype=torch.float32) if g is None else g.detach().float())
            for n, p, g in zip(waking_names, waking_params, u_tup)
        }
    model.zero_grad(set_to_none=True)
    model.sleep_meta_backward(
        x1, y1, u_map, cache, beta_sleep=0.2, max_sleep_steps=4,
        jvp_eps=1e-3, include_sleep_budget=False,
    )

    def _eval_outer() -> float:
        d_new, _, _ = model.sleep_consolidate_step(
            x1, y1, delta0, x_anchor=x_anc, beta_sleep=0.2, max_sleep_steps=4,
            n_inner_steps=1, anchor_weight=0.5, ce_chunk=32, record_jvp_masks=False,
        )
        with torch.no_grad(), model.apply_sleep_delta(d_new, scale=1.0):
            h2e, _ = forward_waking_hidden_v4(model, x2, frozen_masks=x2_masks)
            z64 = (h2e.double() @ model.wte.weight.double().T).reshape(-1, 128)
            return float(F.cross_entropy(z64, y2.reshape(-1)).item())

    fd_groups = [
        ("sleep_w_teach", list(model.sleep_w_teach.parameters()), 1e-3, 0.20),
        ("sleep_w_obs", list(model.sleep_w_obs.parameters()), 2e-4, 0.15),
        ("sleep_w_distill", list(model.sleep_w_distill.parameters()), 2e-4, 0.15),
        ("sleep_w_plast", list(model.sleep_w_plast.parameters()), 2e-4, 0.20),
        ("sleep_w_decay", list(model.sleep_w_decay.parameters()), 2e-4, 0.15),
        ("sleep_coda", list(model.sleep_coda.parameters()), 2e-4, 0.15),
    ]
    saved_gv = {gn: [p.grad.detach().clone() for p in ps] for gn, ps, _, _ in fd_groups}
    for gn, ps, h_fd, max_rel in fd_groups:
        gv = saved_gv[gn]
        gnorm = math.sqrt(sum(float(g.pow(2).sum().item()) for g in gv))
        assert gnorm > 1e-6, f"Zero JVP grad on {gn}"
        dirs = [g / gnorm for g in gv]
        with torch.no_grad():
            for p, dp in zip(ps, dirs):
                p.data.add_(dp, alpha=h_fd)
        lp = _eval_outer()
        with torch.no_grad():
            for p, dp in zip(ps, dirs):
                p.data.add_(dp, alpha=-2.0 * h_fd)
        lm = _eval_outer()
        with torch.no_grad():
            for p, dp in zip(ps, dirs):
                p.data.add_(dp, alpha=h_fd)
        fd = (lp - lm) / (2.0 * h_fd)
        rel = abs(gnorm - fd) / max(abs(gnorm), abs(fd), 1e-9)
        assert gnorm * fd > 0, f"Hidden-JVP sign mismatch on {gn}: JVP={gnorm} vs FD={fd}"
        assert rel < max_rel, f"Hidden-JVP rel_err too high on {gn}: {rel:.4f} (JVP={gnorm}, FD={fd})"

    # 6. Phase 3A E2E step: preserves prior waking grads, zero waking stats pollution, non-zero grads on ALL sleep heads!
    model.train()
    phi0_snap = {n: model.get_parameter(n).detach().clone() for n in waking_names[:6]}
    ctrl_before = (
        model.lambda_loop.clone(),
        model.b_ctrl_loop.clone(),
        model.tau_cold.clone(),
        model.tau_hot.clone(),
        model.tau_bw.clone(),
    )
    step_cnt_before = (
        model._step_loop_tok_cnt.clone(),
        [m._step_counts.clone() for m in model._moe_modules],
        [p._step_slot_counts.clone() for p in model._pkm_modules],
    )

    model.zero_grad(set_to_none=True)
    res = model.phase3_meta_sleep_step(
        x1, y1, x2, y2,
        sleep_delta=delta0,
        x_anchor=x_anc,
        backward_seg1=True,
        backward_seg2_waking=True,
        beta_sleep=0.2,
        max_sleep_steps=4,
        record_stats_seg1=False,
        record_stats_seg2=False,
    )
    assert torch.isfinite(res["loss1"]).item()
    assert torch.isfinite(res["loss2"]).item()

    # Verify phi_0 weights themselves were restored cleanly (within FP32 add/sub ULP)
    for n, v0 in phi0_snap.items():
        assert (model.get_parameter(n).detach() - v0).abs().max().item() < 1e-6

    # Verify zero waking stats pollution
    assert torch.equal(model.lambda_loop, ctrl_before[0])
    assert torch.equal(model.b_ctrl_loop, ctrl_before[1])
    assert torch.equal(model.tau_cold, ctrl_before[2])
    assert torch.equal(model.tau_hot, ctrl_before[3])
    assert torch.equal(model.tau_bw, ctrl_before[4])
    assert torch.equal(model._step_loop_tok_cnt, step_cnt_before[0])
    for m, prev in zip(model._moe_modules, step_cnt_before[1]):
        assert torch.equal(m._step_counts, prev)
    for p, prev in zip(model._pkm_modules, step_cnt_before[2]):
        assert torch.equal(p._step_slot_counts, prev)

    for gname, param in (
        ("sleep_prelude.0", model.sleep_prelude[0].post_attn_norm.weight),
        ("sleep_coda.0", model.sleep_coda[0].wq.weight),
        ("norm_sleep", model.norm_sleep.weight),
        ("sleep_w_teach", model.sleep_w_teach.weight),
        ("sleep_w_obs.weight", model.sleep_w_obs.weight),
        ("sleep_w_distill.weight", model.sleep_w_distill.weight),
        ("sleep_w_plast.weight", model.sleep_w_plast.weight),
        ("sleep_w_decay.weight", model.sleep_w_decay.weight),
        ("wte.weight", model.wte.weight),
    ):
        assert param.grad is not None, f"Missing Phase 3A grad on {gname}"
        assert torch.isfinite(param.grad).all().item(), f"Non-finite Phase 3A grad on {gname}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero Phase 3A grad on {gname}"

    # 7. apply_sleep_delta context matches permanent merge_sleep_delta_ in eval mode and restores exact phi_0
    model.eval()
    with torch.no_grad():
        det_delta = {k: v.detach().clone() for k, v in res["sleep_delta"].items()}
        logits_ctx, _ = model(x2, sleep_delta=det_delta, loop_steps=2)
        model.merge_sleep_delta_(det_delta, scale=1.0)
        logits_merged, _ = model(x2, sleep_delta=None, loop_steps=2)
        assert (logits_ctx.float() - logits_merged.float()).abs().max().item() < 1e-4
        model.merge_sleep_delta_(det_delta, scale=-1.0)  # restore clean weights
        for n, v0 in phi0_snap.items():
            assert (model.get_parameter(n).detach() - v0).abs().max().item() < 1e-6

    # 8. BF16 training safety: phase3_meta_sleep_step with non-zero sleep_delta & waking backward inside context
    model.compute_dtype = torch.bfloat16
    model.refresh_bf16_shadows()
    model.train()
    bf16_delta = {k: v.detach().to(torch.bfloat16) for k, v in det_delta.items()}
    model.zero_grad(set_to_none=True)
    res_bf16 = model.phase3_meta_sleep_step(
        x1, y1, x2, y2,
        sleep_delta=bf16_delta,
        x_anchor=x_anc,
        backward_seg1=True,
        backward_seg2_waking=True,
        beta_sleep=0.2,
        max_sleep_steps=4,
        record_stats_seg1=False,
        record_stats_seg2=False,
    )
    assert torch.isfinite(res_bf16["loss1"]).item() and torch.isfinite(res_bf16["loss2"]).item()
    with pytest.raises(RuntimeError, match="apply_sleep_delta"):
        model(x1, y1, sleep_delta=bf16_delta)
    model.zero_grad(set_to_none=True)
    with model.apply_sleep_delta(bf16_delta, scale=1.0):
        _, l_ctx = model(x1, y1, record_stats=False)
        l_ctx.backward()
    assert torch.isfinite(l_ctx).item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("enable_l2_fetch_gate", [False, True])
def test_streaming_state_prefill_and_step_decode_equivalence(dtype: torch.dtype, enable_l2_fetch_gate: bool):
    """Verify LoopOmniV4State prefill(T-4) + 4x step_decode matches full T-token forward (incl doc boundary)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(314 + (1 if dtype == torch.bfloat16 else 0) + (2 if enable_l2_fetch_gate else 0))
    dev = torch.device("cuda")
    T = 80
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_top_pages=4,
        enable_l2_fetch_gate=enable_l2_fetch_gate,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=dtype).to(dev)
    model.init_weights()
    model.eval()
    with torch.no_grad():
        model.tau_cold.fill_(0.7)  # force multiple L1 slots & L2 pages across T=80
        model.tau_hot.fill_(0.8)
        model.tau_bw.fill_(-4.0)

    idx = torch.randint(1, 512, (2, T), device=dev)
    doc_id = torch.zeros((2, T), dtype=torch.int32, device=dev)
    doc_id[:, 36:] = 1
    doc_id[1, T - 2 :] = 2  # mid-decode doc boundary reset test!

    # Dynamic LoopGate (loop_steps=None) + Fixed-depth (loop_steps=2) streaming equivalence
    with torch.no_grad():
        if dtype == torch.float32:
            # FP32: exact dynamic LoopGate equivalence (< 1e-4 max)
            logits_full, _ = model(idx, doc_id=doc_id, enable_l2_fetch_gate=enable_l2_fetch_gate)
            split = T - 4
            logits_pre, state = model.prefill(
                idx[:, :split], doc_id=doc_id[:, :split], enable_l2_fetch_gate=enable_l2_fetch_gate,
            )
            step_logits = [logits_pre]
            for t in range(split, T):
                lt, state = model.step_decode(
                    idx[:, t : t + 1], state, doc_id=doc_id[:, t : t + 1],
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                )
                step_logits.append(lt)
            logits_stream = torch.cat(step_logits, dim=1)
            diff = (logits_stream.float() - logits_full.float()).abs()
            assert diff.max().item() < 1e-4, f"FP32 streaming max_err={diff.max().item()}"
        else:
            # BF16: (a) fixed loop_steps=2 avoids discrete 1-ULP p=0.5 knife-edge flips in cuBLAS M-tile
            logits_full_f, _ = model(idx, doc_id=doc_id, loop_steps=2, enable_l2_fetch_gate=enable_l2_fetch_gate)
            split = T - 4
            logits_pre_f, state_f = model.prefill(
                idx[:, :split], doc_id=doc_id[:, :split], loop_steps=2, enable_l2_fetch_gate=enable_l2_fetch_gate,
            )
            step_logits_f = [logits_pre_f]
            for t in range(split, T):
                lt, state_f = model.step_decode(
                    idx[:, t : t + 1], state_f, doc_id=doc_id[:, t : t + 1],
                    loop_steps=2, enable_l2_fetch_gate=enable_l2_fetch_gate,
                )
                step_logits_f.append(lt)
            diff_f = (torch.cat(step_logits_f, dim=1).float() - logits_full_f.float()).abs()
            assert diff_f.max().item() < 0.08, f"BF16 fixed-depth streaming max_err={diff_f.max().item()}"
            assert diff_f.mean().item() < 0.01, f"BF16 fixed-depth streaming mean_err={diff_f.mean().item()}"

            # (b) Dynamic LoopGate in BF16 (check mean/99th percentile + decode steps match closely)
            logits_full_d, _ = model(idx, doc_id=doc_id, enable_l2_fetch_gate=enable_l2_fetch_gate)
            logits_pre_d, state_d = model.prefill(
                idx[:, :split], doc_id=doc_id[:, :split], enable_l2_fetch_gate=enable_l2_fetch_gate,
            )
            step_logits_d = [logits_pre_d]
            for t in range(split, T):
                lt, state_d = model.step_decode(
                    idx[:, t : t + 1], state_d, doc_id=doc_id[:, t : t + 1],
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                )
                step_logits_d.append(lt)
            diff_d = (torch.cat(step_logits_d, dim=1).float() - logits_full_d.float()).abs()
            assert diff_d.mean().item() < 0.02, f"BF16 dynamic streaming mean_err={diff_d.mean().item()}"
            assert diff_d[:, split:].mean().item() < 0.02, f"BF16 dynamic decode mean_err={diff_d[:, split:].mean().item()}"

    # Smoke test generate / generate_iter / generate_batch with beta & bias knobs (once on BF16+L2)
    if dtype == torch.bfloat16 and enable_l2_fetch_gate:
        prompt = idx[:1, :12]
        gen_out = model.generate(
            prompt, max_new_tokens=4, temperature=0.8, top_k=16,
            beta_compute=0.5, beta_storage=0.5, beta_bw=0.5, use_streaming=True,
        )
        assert gen_out.shape == (1, 16)
        streamed_toks = list(model.generate_iter(
            prompt, max_new_tokens=4, temperature=0.0, loop_bias_offset=0.2,
            slot_bias_offset=0.0, bw_bias_offset=-0.2, use_streaming=True,
        ))
        assert len(streamed_toks) == 4
        batched = model.generate_batch([[10, 20, 30], [5, 6, 7, 8]], max_new_tokens=3, beta_compute=0.7)
        assert len(batched) == 2 and len(batched[0]) == 6 and len(batched[1]) == 7


# ===========================================================================
# 4. Optimizer Audit, Configs, v0.3.0 Regression & E2E Train/Resume/Generate
# ===========================================================================

def test_v040_optimizer_audit_configs_and_v030_regression():
    """Verify NorMuon group audit for v4 (enable_sleep=False/True), all 3 JSON configs, & v0.3.0 zero regression."""
    from src.config import load_config
    from src.legacy.loop_omni_v3 import build_loop_omni_v3_model
    from src.loop_omni_v4 import build_loop_omni_v4_model
    from src.optim import (
        V4_MUON_ALLOWED_LEAVES,
        _V4_FORBIDDEN_MUON_SEGMENTS,
        build_optimizer,
        optimizer_group_ledger,
    )

    # 1. All 3 new v0.4.0 configs load cleanly
    c50 = load_config(ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json")
    c200_smoke = load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-smoke.json")
    c200_20b = load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json")
    for c in (c50, c200_smoke, c200_20b):
        assert c.model.arch == "loop_omni_v4"
        assert c.train.pareto_beta_prob == pytest.approx(0.20)
        assert c.train.pareto_beta_min == pytest.approx(0.2)
        assert c.train.pareto_beta_max == pytest.approx(2.0)
    assert c200_20b.train.ddp_bf16_compress is True

    # 2. Build 200M v0.4.0 model and audit NorMuon groups on BOTH enable_sleep=False and enable_sleep=True
    c200_20b.model.vocab_size = 65536
    model = build_loop_omni_v4_model(c200_20b.model, compute_dtype=torch.float32)
    name_by_id = {id(p): n for n, p in model.named_parameters()}

    for sleep_flag, expected_trainable in ((False, 200_013_751), (True, 211_830_213)):
        model.set_stage_flags(enable_sleep=sleep_flag)
        opt = build_optimizer(model, c200_20b.train)
        rows = optimizer_group_ledger(opt)
        by_name = {r["name"]: r for r in rows}
        assert set(by_name) == {
            "muon_pc", "muon_core", "adamw_embed", "adamw_ctrl", "adamw_nodcy", "adamw_mem_table",
        }
        assert sum(r["params"] for r in rows) == expected_trainable
        if not sleep_flag:
            assert by_name["muon_pc"]["params"] == 28_901_376
            assert by_name["muon_core"]["params"] == 115_638_272
            assert by_name["adamw_embed"]["params"] == 33_554_432
            assert by_name["adamw_ctrl"]["params"] == 1_181_952
            assert by_name["adamw_nodcy"]["params"] == 1_863_351
            assert by_name["adamw_mem_table"]["params"] == 18_874_368
        else:
            assert by_name["muon_pc"]["params"] == 40_435_712
            assert by_name["adamw_ctrl"]["params"] == 1_451_264
            assert by_name["adamw_nodcy"]["params"] == 1_876_165

        muon_names: list[str] = []
        ctrl_names: set[str] = set()
        nodcy_names: set[str] = set()
        for g in opt.param_groups:
            gname = g["name"]
            for p in g["params"]:
                pn = name_by_id[id(p)]
                if g["kind"] == "muon":
                    muon_names.append(pn)
                    assert p.ndim >= 2, f"Scalar/1D leaked into NorMuon: {pn}"
                    parts = pn.split(".")
                    leaf = ".".join(parts[-2:]) if len(parts) >= 2 else pn
                    assert leaf in V4_MUON_ALLOWED_LEAVES, f"Unlisted leaf in NorMuon: {pn}"
                    assert not (set(parts) & set(_V4_FORBIDDEN_MUON_SEGMENTS)), f"Forbidden segment in NorMuon: {pn}"
                    for bad in (
                        "bias", "norm", "conv", "raw_alpha_loop", "raw_w_beta", "coord_mlp", "router", "w_loop", "w_w", "gamma_logit",
                    ):
                        assert bad not in pn, f"Control/bias/norm/conv leaked into NorMuon: {pn}"
                elif gname == "adamw_ctrl":
                    ctrl_names.add(pn)
                elif gname == "adamw_nodcy":
                    assert g["weight_decay"] == 0.0
                    nodcy_names.add(pn)

        # Control params explicitly in adamw_ctrl
        assert "w_loop.weight" in ctrl_names
        assert any("w_w.weight" in n for n in ctrl_names)
        assert any("w_beta.weight" in n for n in ctrl_names)
        assert any("coord_mlp.fc1.weight" in n for n in ctrl_names)
        # 0D/1D control scalars explicitly in adamw_nodcy (wd=0)
        for req_nodcy in ("raw_alpha_loop", "raw_w_beta_loop", "w_loop_meta"):
            assert req_nodcy in nodcy_names, f"{req_nodcy} missing from adamw_nodcy"
        assert any("a_log" in n for n in nodcy_names)
        assert any("a_bias" in n for n in nodcy_names)
        assert any("w_beta.bias" in n for n in nodcy_names)
        assert any("w_w.bias" in n for n in nodcy_names)
        assert any("ssmax_gamma" in n for n in nodcy_names)
        assert any("sink_sigma" in n for n in nodcy_names)

        if sleep_flag:
            assert any(n.startswith("sleep_prelude.") for n in muon_names)
            assert any(n.startswith("sleep_coda.") for n in muon_names)
            for req_ctrl in (
                "sleep_w_teach.weight",
                "sleep_w_obs.weight",
                "sleep_w_distill.weight",
                "sleep_w_plast.weight",
                "sleep_w_decay.weight",
            ):
                assert req_ctrl in ctrl_names, f"{req_ctrl} must be in adamw_ctrl (not NorMuon)"
                assert req_ctrl not in muon_names
            for req_nodcy in (
                "sleep_w_obs.bias",
                "sleep_w_distill.bias",
                "sleep_w_plast.bias",
                "sleep_w_decay.bias",
            ):
                assert req_nodcy in nodcy_names, f"{req_nodcy} must be in adamw_nodcy"
        else:
            assert not any("sleep" in n for n in muon_names)
            assert not any("sleep" in n for n in ctrl_names)
            assert not any("sleep" in n for n in nodcy_names)

    # 3. Existing v0.3.0 optimizer audit still passes cleanly (zero regression)
    c_v3 = load_config(ROOT / "archived" / "configs" / "loop-omni-200m-v0.3.0-50b.json")
    c_v3.model.vocab_size = 65536
    m_v3 = build_loop_omni_v3_model(c_v3.model, compute_dtype=torch.float32)
    opt_v3 = build_optimizer(m_v3, c_v3.train)
    assert sum(r["params"] for r in optimizer_group_ledger(opt_v3)) == 198_976_886


def test_v040_e2e_local_gpu_train_resume_pareto_and_generate(tmp_path, capsys):
    """Real local GPU 5-step smoke test with configs/loop-omni-50m-v0.4.0-local.json: train -> save -> resume -> generate."""
    _require_cuda()
    import src.generate as generate_mod
    import src.train as train_mod

    src_cfg_path = ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json"
    raw = json.loads(src_cfg_path.read_text(encoding="utf-8"))
    # Adjust only logging/eval cadence so all 5 steps log & evaluate cleanly while keeping exact 50M v0.4.0 arch & corpus
    raw["train"]["log_every"] = 1
    raw["train"]["pareto_beta_prob"] = 0.25  # guarantee Pareto beta sampling fires across 5 steps * 4 ga = 20 microbatches
    raw["eval"]["eval_every"] = 5
    raw["eval"]["eval_batches"] = 2
    raw["eval"]["sample_every"] = -1
    raw["checkpoint"]["save_every"] = 3

    cfg_path = tmp_path / "local50m_smoke.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    run_dir = tmp_path / "run_50m_v4"

    # Phase 1: Train steps 1..3 and save checkpoint
    train_mod.main([
        "--config", str(cfg_path),
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--max-steps", "3",
    ])
    ckpt3 = run_dir / "checkpoints" / "step_000003.pt"
    assert ckpt3.is_file(), "Checkpoint step_000003.pt not saved"
    payload3 = torch.load(ckpt3, map_location="cpu", weights_only=True)
    for req_key in (
        "b_ctrl_loop", "tau_cold", "tau_hot", "tau_bw", "lambda_loop",
        "raw_alpha_loop", "raw_w_beta_loop",
        "loop_h_mean_ema", "loop_dh_mean_ema", "loop_rel_mean_ema",
        "loop_z0_mean_ema", "loop_z0_var_ema", "loop_zr_mean_ema", "loop_zr_var_ema",
        "loop_g_ce_ema", "loop_g_c_ema",
        "core.0.attn.k_var_ema", "core.0.attn.slot_var_ema",
    ):
        assert req_key in payload3["model"], f"Missing v4 state key in checkpoint: {req_key}"

    # Phase 2: Resume steps 4..5
    train_mod.main([
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--resume",
        "--max-steps", "5",
    ])
    assert (run_dir / "checkpoints" / "step_000005.pt").is_file()

    metrics = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    step_events = [m for m in metrics if m.get("event") == "step"]
    eval_events = [m for m in metrics if m.get("event") == "eval"]
    exit_events = [m for m in metrics if m.get("event") == "exit"]
    assert len(step_events) == 5, f"Expected 5 step events, got {len(step_events)}"
    assert eval_events and math.isfinite(eval_events[-1]["val_bpb"])
    assert exit_events and exit_events[-1]["reason"] == "done"

    for se in step_events:
        assert math.isfinite(se["loss"])
        for probe_k in (
            "depth_mean", "slot_rate", "page_rate", "avg_page_slots", "fetch_rate",
            "b_ctrl_loop", "alpha_loop", "tau_cold", "tau_hot", "tau_bw",
            "lambda_loop", "lambda_loop_kkt", "w_beta_loop", "kda_beta_e_max",
        ):
            assert probe_k in se and math.isfinite(se[probe_k]), f"Missing/non-finite v4 probe {probe_k} in {se}"

    # Phase 3: src.generate smoke test with all v4 hardware control flags (standard & --stream)
    capsys.readouterr()
    generate_mod.main([
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--prompt", "关于量子计算的本质",
        "--max-new-tokens", "6",
        "--beta-compute", "0.5",
        "--beta-storage", "0.5",
        "--beta-bw", "0.5",
        "--loop-bias-offset", "0.1",
        "--slot-bias-offset", "0.0",
        "--bw-bias-offset", "-0.1",
    ])
    out_std = [ln for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    gen_json = json.loads(out_std[-1])
    assert gen_json["output_tokens"] == 6 and gen_json["step"] == 5

    generate_mod.main([
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--prompt", "def binary_search(",
        "--max-new-tokens", "4",
        "--beta-compute", "1.5",
        "--stream",
    ])
    stream_events = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    assert stream_events[0]["event"] == "start" and stream_events[-1]["event"] == "done"
    assert stream_events[-1]["output_tokens"] == 4


# ===========================================================================
# 5. P0 Fix Regression Suite (Workstreams A / B / C)
# ===========================================================================

def test_p0_bias_offset_strict_override_and_autograd_train():
    """Verify *_bias_offset strictly overrides beta_{compute,cold,hot,bw} in forward/prefill/step_decode,
    while keeping raw_w_beta_loop in autograd during training (DDP find_unused_parameters=False safe)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(5001)
    dev = torch.device("cuda")
    T = 64
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_page_min_slots=2, l2_top_pages=4,
        enable_l2_fetch_gate=True, loop_explore_prob=0.0, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    with torch.no_grad():
        model.b_ctrl_loop.fill_(0.2)
        model.tau_cold.fill_(0.8)
        model.tau_hot.fill_(0.9)
        model.tau_bw.fill_(-3.5)

    idx = torch.randint(1, 512, (2, T), device=dev)
    tgt = torch.randint(1, 512, (2, T), device=dev)

    # 1. Eval forward: fixing *_bias_offset makes beta_compute/cold/hot/bw completely inert (strict override, not additive)
    model.eval()
    with torch.no_grad():
        l_no_off_lo, _ = model(idx, beta_compute=0.2, beta_cold=0.2, beta_hot=0.2, beta_bw=0.5)
        l_no_off_hi, _ = model(idx, beta_compute=2.0, beta_cold=2.0, beta_hot=2.0, beta_bw=2.0)
        assert (l_no_off_lo - l_no_off_hi).abs().max().item() > 1e-3, "beta sweep had no effect (vacuous test)"

        lb_off, sb_off, pb_off, bb_off = 0.25, -0.15, 0.20, 0.35
        l_ov_lo, _ = model(
            idx, beta_compute=0.2, beta_cold=0.2, beta_hot=0.2, beta_bw=0.5,
            loop_bias_offset=lb_off, slot_bias_offset=sb_off, page_bias_offset=pb_off, bw_bias_offset=bb_off,
        )
        l_ov_hi, _ = model(
            idx, beta_compute=2.0, beta_cold=2.0, beta_hot=2.0, beta_bw=2.0,
            loop_bias_offset=lb_off, slot_bias_offset=sb_off, page_bias_offset=pb_off, bw_bias_offset=bb_off,
        )
        assert (l_ov_lo - l_ov_hi).abs().max().item() < 1e-6, "forward *_bias_offset leaked beta scaling"

        # Explicit offsets matching exact geometric formulas:
        # tau_cold * exp(-0.5 * sb_eq) == tau_cold * 0.2**0.5  => sb_eq = -log(0.2)
        # tau_hot  * exp(-0.5 * pb_eq) == tau_hot  * 0.2**0.5  => pb_eq = -log(0.2)
        # tau_bw - bb_eq == tau_bw + log(0.5)                  => bb_eq = -log(0.5)
        lb_eq = float((-model.w_beta_loop() * math.log(0.2)).item())
        sb_eq = -math.log(0.2)
        pb_eq = -math.log(0.2)
        bb_eq = -math.log(0.5)
        l_eq, _ = model(
            idx, beta_compute=2.0, beta_cold=2.0, beta_hot=2.0, beta_bw=2.0,
            loop_bias_offset=lb_eq, slot_bias_offset=sb_eq, page_bias_offset=pb_eq, bw_bias_offset=bb_eq,
        )
        assert (l_eq - l_no_off_lo).abs().max().item() < 1e-6

        # 2. Streaming prefill + step_decode: strict override parity across beta=0.2 vs beta=2.0 AND vs full forward
        split = T - 4
        def _run_stream(beta_v: float) -> torch.Tensor:
            lp, st = model.prefill(
                idx[:, :split], beta_compute=beta_v, beta_cold=beta_v, beta_hot=beta_v, beta_bw=beta_v,
                loop_bias_offset=lb_off, slot_bias_offset=sb_off, page_bias_offset=pb_off, bw_bias_offset=bb_off,
            )
            outs = [lp]
            for t in range(split, T):
                lt, st = model.step_decode(
                    idx[:, t:t + 1], st, beta_compute=beta_v, beta_cold=beta_v, beta_hot=beta_v, beta_bw=beta_v,
                    loop_bias_offset=lb_off, slot_bias_offset=sb_off, page_bias_offset=pb_off, bw_bias_offset=bb_off,
                )
                outs.append(lt)
            return torch.cat(outs, dim=1)

        st_lo = _run_stream(0.2)
        st_hi = _run_stream(2.0)
        assert (st_lo - st_hi).abs().max().item() < 1e-6, "prefill/step_decode *_bias_offset leaked beta scaling"
        assert (st_lo - l_ov_lo).abs().max().item() < 1e-4, "prefill/step_decode mismatch vs forward under *_bias_offset"

    # 3. Training mode: *_bias_offset keeps raw_w_beta_loop in autograd (grad is not None, exact 0.0)
    model.train()
    model.zero_grad(set_to_none=True)
    _, loss = model(
        idx, tgt, beta_compute=0.5, beta_cold=0.5, beta_hot=0.5, beta_bw=0.5,
        loop_bias_offset=0.25, slot_bias_offset=-0.15, page_bias_offset=0.20, bw_bias_offset=0.35,
        record_stats=False,
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert model.raw_w_beta_loop.grad is not None, "raw_w_beta_loop.grad dropped from autograd when loop_bias_offset passed"
    assert torch.isfinite(model.raw_w_beta_loop.grad).all().item()
    assert model.raw_w_beta_loop.grad.abs().item() == 0.0, f"raw_w_beta_loop.grad leaked log(beta): {model.raw_w_beta_loop.grad.item()}"


def test_p0_post_step_preserves_fractional_dynpkm_fp32_counts():
    """Verify post_step() preserves fractional DynPKM FP32 counts after mean reduce_fn (0.25 is NOT rounded to 0)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(5002)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(seq_len=32, vocab_size=512, pkm_grid=16)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()

    assert len(model._pkm_modules) >= 1
    pkm = model._pkm_modules[0]
    M = pkm.n_slots  # 16 * 16 = 256
    assert pkm._step_k1_counts.dtype == torch.float32
    assert pkm._step_k2_counts.dtype == torch.float32
    assert pkm._step_slot_counts.dtype == torch.float32

    with torch.no_grad():
        pkm.bias1.zero_()
        pkm.bias2.zero_()
        pkm.slot_bias.zero_()
        pkm._step_k1_counts.fill_(1.0)
        pkm._step_k1_counts[0] = 400.0
        pkm._step_k2_counts.fill_(1.0)
        pkm._step_k2_counts[0] = 400.0
        # After /4 mean reduction: slot 0 -> 1000.0, slot 1 -> 0.0, slots 2..M-1 -> exact 0.25!
        # Total = 1000 + 254 * 0.25 = 1063.5 >= 4 * M (1024) so slot_bias update triggers.
        pkm._step_slot_counts.fill_(1.0)
        pkm._step_slot_counts[0] = 4000.0
        pkm._step_slot_counts[1] = 0.0

    captured: dict[str, torch.Tensor] = {}
    orig_update_bias = pkm.update_bias

    def _spy_update_bias():
        captured["k1"] = pkm._step_k1_counts.detach().clone()
        captured["k2"] = pkm._step_k2_counts.detach().clone()
        captured["slot"] = pkm._step_slot_counts.detach().clone()
        return orig_update_bias()

    pkm.update_bias = _spy_update_bias
    try:
        model.post_step(reduce_fn=lambda t: t / 4.0, lr_mult=1.0)
    finally:
        pkm.update_bias = orig_update_bias

    assert captured["k1"].dtype == torch.float32
    assert captured["k2"].dtype == torch.float32
    assert captured["slot"].dtype == torch.float32
    assert torch.allclose(captured["k1"][1:], torch.full_like(captured["k1"][1:], 0.25))
    assert torch.allclose(captured["k2"][1:], torch.full_like(captured["k2"][1:], 0.25))
    assert captured["slot"][0].item() == pytest.approx(1000.0)
    assert captured["slot"][1].item() == pytest.approx(0.0)
    assert torch.allclose(captured["slot"][2:], torch.full_like(captured["slot"][2:], 0.25))

    # Fractional 0.25 vs 0.0 MUST produce strictly distinct slot_bias updates (would tie if rounded to 0!)
    assert pkm.slot_bias[1].item() > pkm.slot_bias[2].item() + 1e-6


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_p0_kda_plus_v4_cpu_vs_cuda_q_zero_mask_and_detach_final_state(dh: int, dtype: torch.dtype):
    """Verify KDA+ v4 CPU eager fallback vs CUDA NVRTC q_zero_mask parity + 11-arg _KDAPlusChunkWYNVRTC detach_final_state."""
    _require_cuda()
    import src.kda_plus_v4_nvrtc as k4
    from src.loop_omni_v4 import KDAPlusAttentionV4, LoopOmniV4Config

    torch.manual_seed(5003 + dh + (1 if dtype == torch.bfloat16 else 0))
    B, T, H = 2, 70, 3
    D = H * dh

    # 1. CPU fallback vs CUDA NVRTC fused_kda_qkv_dwconv_l2norm_v4 with q_zero_mask + reset_mask + m_fwd + dwconv_state
    qkv_cpu = torch.randn(B, T, 3 * D, dtype=dtype)
    qc_cpu = torch.randn(D, 1, 4, dtype=torch.float32) * 0.25
    kc_cpu = torch.randn(D, 1, 4, dtype=torch.float32) * 0.25
    vc_cpu = torch.randn(D, 1, 4, dtype=torch.float32) * 0.25
    st0_cpu = torch.randn(B, 3 * D, 3, dtype=torch.float32) * 0.2
    rm_cpu = torch.zeros(B, T, dtype=torch.bool)
    rm_cpu[0, 17] = True
    rm_cpu[1, 40] = True
    qz_cpu = torch.zeros(B, T, dtype=torch.bool)
    qz_cpu[0, [0, 5, 6, 7, 33, T - 1]] = True
    qz_cpu[1, [2, 19, 20, 65]] = True
    mf_cpu = torch.ones(B, T, dtype=torch.bool)
    mf_cpu[:, [10, 29, 55]] = False

    ac = [t.clone().detach().requires_grad_(True) for t in (qkv_cpu, qc_cpu, kc_cpu, vc_cpu, st0_cpu)]
    q_c, k_c, v_c, st_c = k4.fused_kda_qkv_dwconv_l2norm_v4(
        ac[0], ac[1], ac[2], ac[3], rm_cpu,
        q_zero_mask=qz_cpu, m_fwd_mask=mf_cpu, H=H, dh=dh,
        dwconv_state=ac[4], return_final_conv_state=True,
    )
    gq = torch.randn_like(q_c) * 0.2
    gk = torch.randn_like(k_c) * 0.2
    gv = torch.randn_like(v_c) * 0.2
    gst = torch.randn_like(st_c) * 0.2
    ((q_c * gq).sum() + (k_c * gk).sum() + (v_c * gv).sum() + (st_c * gst).sum()).backward()

    ag = [t.to("cuda").detach().requires_grad_(True) for t in (qkv_cpu, qc_cpu, kc_cpu, vc_cpu, st0_cpu)]
    q_g, k_g, v_g, st_g = k4.fused_kda_qkv_dwconv_l2norm_v4(
        ag[0], ag[1], ag[2], ag[3], rm_cpu.cuda(),
        q_zero_mask=qz_cpu.cuda(), m_fwd_mask=mf_cpu.cuda(), H=H, dh=dh,
        dwconv_state=ag[4], return_final_conv_state=True,
    )
    ((q_g * gq.cuda()).sum() + (k_g * gk.cuda()).sum() + (v_g * gv.cuda()).sum() + (st_g * gst.cuda()).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (q_g.cpu().float() - q_c.float()).abs().max().item() < tol
    assert (k_g.cpu().float() - k_c.float()).abs().max().item() < tol
    assert (v_g.cpu().float() - v_c.float()).abs().max().item() < tol
    assert (st_g.cpu().float() - st_c.float()).abs().max().item() < tol
    # q_zero_mask positions strictly zero q slice grad while keeping k/v grads alive on both CPU & CUDA
    assert ac[0].grad[qz_cpu][:, :D].abs().max().item() == 0.0
    assert ag[0].grad.cpu()[qz_cpu][:, :D].abs().max().item() == 0.0
    assert ag[0].grad.cpu()[qz_cpu][:, D:].abs().mean().item() > 1e-4
    for idx_i, (gc, gg) in enumerate(zip(ac, ag)):
        assert torch.isfinite(gg.grad).all().item()
        if dtype == torch.float32:
            assert (gg.grad.cpu() - gc.grad).abs().max().item() < 1e-4, f"CPU vs CUDA q_zero_mask grad {idx_i}"
        else:
            rel = (gg.grad.cpu().float() - gc.grad.float()).norm().item() / (gc.grad.float().norm().item() + 1e-5)
            assert rel < 0.03, f"CPU vs CUDA BF16 q_zero_mask grad {idx_i}: rel={rel:.4f}"

    # 1b. Full KDAPlusAttentionV4 CPU vs CUDA parity with q_zero_mask (FP32)
    if dtype == torch.float32 and dh == 64:
        kcfg = LoopOmniV4Config(sequence_len=T, vocab_size=256, n_embd=D, n_head=H, head_dim=dh, kda_rank=32)
        mod_cpu = KDAPlusAttentionV4(kcfg).float()
        mod_gpu = KDAPlusAttentionV4(kcfg).float().cuda()
        mod_gpu.load_state_dict(mod_cpu.state_dict())
        x_in = torch.randn(B, T, D, dtype=torch.float32)
        xc = x_in.clone().requires_grad_(True)
        xg = x_in.cuda().requires_grad_(True)
        oc, ec, sc = mod_cpu(xc, reset_mask=rm_cpu, q_zero_mask=qz_cpu, return_final_state=True)
        og, eg, sg = mod_gpu(xg, reset_mask=rm_cpu.cuda(), q_zero_mask=qz_cpu.cuda(), return_final_state=True)
        assert (og.cpu() - oc).abs().max().item() < 1e-4
        assert (eg.cpu() - ec).abs().max().item() < 1e-4
        assert (sg.cpu() - sc).abs().max().item() < 1e-4
        go = torch.randn_like(oc) * 0.2
        (oc * go).sum().backward()
        (og * go.cuda()).sum().backward()
        assert (xg.grad.cpu() - xc.grad).abs().max().item() < 1e-4

    # 2. _KDAPlusChunkWYNVRTC 11-arg detach_final_state=True and False (direct apply + unified wrapper)
    dev = "cuda"
    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    la = -F.softplus(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32) + 1.0)
    be = torch.rand(B, T, H, device=dev, dtype=torch.float32) * 1.6
    bw = torch.rand(B, T, H, device=dev, dtype=torch.float32) * 0.9
    rm_g = rm_cpu.cuda()
    s0 = torch.randn(B, H, dh, dh, device=dev, dtype=torch.float32) * 0.1
    gy = torch.randn_like(v) * 0.3
    gf = torch.randn_like(s0) * 0.3

    for detach_flag in (False, True):
        ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, la, be, bw, s0)]
        ye, ee, fe = k4.kda_plus_chunk_wy_v4_eager(
            ae[0], ae[1], ae[2], ae[3], ae[4], ae[5], rm_g, ae[6],
            chunk_size=64, return_final_state=True, detach_final_state=detach_flag,
        )
        assert fe is not None and (fe.requires_grad is (not detach_flag))
        loss_e = (ye * gy).sum() + ((fe * gf).sum() if not detach_flag else 0.0)
        loss_e.backward()

        # Unified nvrtc wrapper (tests _KDAPlusChunkWYNVRTC and _KDAPlusChunkWYBF16NVRTC)
        an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, la, be, bw, s0)]
        yn, en, fn = k4.kda_plus_chunk_wy_v4_nvrtc(
            an[0], an[1], an[2], an[3], an[4], an[5], rm_g, an[6],
            chunk_size=64, return_final_state=True, detach_final_state=detach_flag,
        )
        assert fn is not None and (fn.requires_grad is (not detach_flag))
        loss_n = (yn * gy).sum() + ((fn * gf).sum() if not detach_flag else 0.0)
        loss_n.backward()

        # Direct 11-arg _KDAPlusChunkWYNVRTC.apply call
        ad = [t.clone().detach().requires_grad_(True) for t in (q, k, v, la, be, bw, s0)]
        yd, ed, fd = k4._KDAPlusChunkWYNVRTC.apply(
            ad[0], ad[1], ad[2], ad[3], ad[4], ad[5], rm_g, ad[6], 64, True, detach_flag,
        )
        assert fd.requires_grad is (not detach_flag)
        loss_d = (yd * gy).sum() + ((fd * gf).sum() if not detach_flag else 0.0)
        loss_d.backward()

        for (y_t, e_t, f_t, args_t) in ((yn, en, fn, an), (yd, ed, fd, ad)):
            assert (y_t.float() - ye.float()).abs().max().item() < tol
            assert (e_t - ee).abs().max().item() < tol
            assert (f_t - fe).abs().max().item() < tol
            for idx_i, (ge, gn) in enumerate(zip(ae, args_t)):
                assert gn.grad is not None and torch.isfinite(gn.grad).all().item()
                assert (gn.grad.float() - ge.grad.float()).abs().max().item() < tol, (
                    f"detach={detach_flag} grad mismatch arg {idx_i}"
                )

    # Specifically prove detach_final_state=False propagates non-zero grad from final_state ALONE
    # (batch 0 has reset_mask -> s0[0] grad == 0; batch 1 has no reset + mild decay -> s0[1] grad > 1e-4)
    rm_half = rm_g.clone()
    rm_half[1, :] = False
    la_mild = -0.02 * F.softplus(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32))
    af = [t.clone().detach().requires_grad_(True) for t in (q, k, v, la_mild, be, bw, s0)]
    _, _, ff = k4._KDAPlusChunkWYNVRTC.apply(
        af[0], af[1], af[2], af[3], af[4], af[5], rm_half, af[6], 64, True, False,
    )
    (ff * gf).sum().backward()
    assert af[1].grad.abs().mean().item() > 1e-4  # k
    assert af[2].grad.abs().mean().item() > 1e-4  # v
    assert af[6].grad[0].abs().max().item() == 0.0  # reset wiped initial_state on batch 0
    assert af[6].grad[1].abs().mean().item() > 1e-4  # initial_state flows to final_state on batch 1


def test_p0_raw_top_slots_8_streaming_and_negative_expand_score_softplus():
    """Verify raw_top_slots=8 prefill vs step_decode parity + ExpandScore softplus parity when beta0+beta1*disp < 0."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(5004)
    dev = torch.device("cuda")

    # 1. Kernel-level ExpandScore softplus parity when beta0 + beta1 * disp < 0 (both L1 & L2, top_k=8)
    B, T, H, dh = 2, 128, 2, 64
    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    u_b = torch.full((B, T, H), 0.7, device=dev)
    w_raw = torch.randn(B, T, H, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    sink = torch.randn(H, device=dev) * 0.2
    gam = torch.rand(H, device=dev) * 0.3
    eb0 = torch.full((H,), -2.5, device=dev)
    eb1 = torch.full((H,), 0.8, device=dev)  # disp <= ~1.5 -> eb0 + eb1*disp < 0 everywhere!

    o_e, aux_e = s4.slot_compress_and_attn_v4_eager(
        q, k, v, u_b, w_raw, fo, ro, doc, sink, gam, expand_beta0=eb0, expand_beta1=eb1, top_k=8,
    )
    o_n, aux_n = s4.slot_compress_and_attn_v4(
        q, k, v, u_b, w_raw, fo, ro, doc, sink, gam, expand_beta0=eb0, expand_beta1=eb1, top_k=8,
    )
    assert aux_n["top_slot_starts"].shape == (B, T, H, 8)
    assert (o_n - o_e).abs().max().item() < 1e-4
    assert torch.equal(aux_n["top_slot_starts"], aux_e["top_slot_starts"])
    assert torch.equal(aux_n["top_slot_lens"], aux_e["top_slot_lens"])
    assert (aux_n["top_slot_alpha"] - aux_e["top_slot_alpha"]).abs().max().item() < 1e-4

    # L2 two-hop with top_k=8 and negative beta0 + beta1 * disp
    comp_e = s4.slot_compress_kv_v4_eager(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(comp_e["K_slot"], comp_e["V_slot"], comp_e["M_slot"], comp_e["slot_docs"], comp_e["head_offs"], page_size=4)
    _, _, tpi_e = s4.l2_hot_read_v4_eager(q, comp_e, pe, doc, sink, gam, top_k2=4)
    o2_e, aux2_e = s4.l2_twohop_expand_attn_v4_eager(
        q, comp_e, pe, tpi_e, doc, sink, gam, expand_beta0=eb0, expand_beta1=eb1, top_k=8,
    )
    comp_n = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=4.0)
    pn = s4.l2_pack_pages_v4(comp_n["K_slot"], comp_n["V_slot"], comp_n["M_slot"], comp_n["slot_docs"], comp_n["head_offs"], page_size=4)
    _, _, tpi_n = s4.l2_hot_read_v4(q, comp_n, pn, doc, sink, gam, top_k2=4)
    o2_n, aux2_n = s4.l2_twohop_expand_attn_v4(
        q, comp_n, pn, tpi_n, doc, sink, gam, expand_beta0=eb0, expand_beta1=eb1, top_k=8,
    )
    assert aux2_n["top_slot_starts"].shape == (B, T, H, 8)
    assert (o2_n - o2_e).abs().max().item() < 1e-4
    assert torch.equal(aux2_n["top_slot_starts"], aux2_e["top_slot_starts"])
    assert torch.equal(aux2_n["top_slot_lens"], aux2_e["top_slot_lens"])

    # Targeted negative-z softplus ordering proof:
    # Slot 0 ([0..1], len=2, identical k -> disp=0 -> z=-2.5, softplus=0.079)
    # Slot 1 ([2..3], len=2, orthogonal pair whose unit-mean aligns with q -> disp>0.7 -> z>-1.8, softplus>0.15)
    # Equal mass & equal dot(q, k_mean), both z < 0 -> softplus strictly ranks Slot 1 > Slot 0!
    k_sp = torch.zeros(1, 6, 1, dh, device=dev)
    k_sp[0, 0, 0, 0] = 1.0
    k_sp[0, 1, 0, 0] = 1.0  # mean=[1,0,...], disp=0
    k_sp[0, 2, 0, 0] = math.sqrt(0.5)
    k_sp[0, 2, 0, 1] = math.sqrt(0.5)
    k_sp[0, 3, 0, 0] = math.sqrt(0.5)
    k_sp[0, 3, 0, 1] = -math.sqrt(0.5)  # mean=[sqrt(0.5),0,...], disp=sqrt(0.5)
    k_sp[0, 4:6, 0, 2] = 1.0
    v_sp = torch.randn(1, 6, 1, dh, device=dev)
    q_sp = torch.zeros(1, 6, 1, dh, device=dev)
    q_sp[0, 5, 0, 0] = 0.0  # q dot k = 0 for both slots -> identical alpha, identical len=2, only disp differs!
    u_sp = torch.full((1, 6, 1), -8.0, device=dev)
    u_sp[0, 2, 0] = +8.0
    u_sp[0, 4, 0] = +8.0
    w_sp = torch.zeros(1, 6, 1, device=dev)
    fo_sp = torch.zeros(1, 6, 1, dtype=torch.bool, device=dev)
    fo_sp[0, 0, 0] = True
    ro_sp = torch.zeros(1, 6, 1, dtype=torch.bool, device=dev)
    doc_sp = torch.zeros(1, 6, dtype=torch.int32, device=dev)
    _, aux_sp_n = s4.slot_compress_and_attn_v4(
        q_sp, k_sp, v_sp, u_sp, w_sp, fo_sp, ro_sp, doc_sp,
        torch.tensor([-10.0], device=dev), torch.tensor([0.0], device=dev),
        expand_beta0=torch.tensor([-2.5], device=dev), expand_beta1=torch.tensor([1.0], device=dev),
        top_k=2,
    )
    _, aux_sp_e = s4.slot_compress_and_attn_v4_eager(
        q_sp, k_sp, v_sp, u_sp, w_sp, fo_sp, ro_sp, doc_sp,
        torch.tensor([-10.0], device=dev), torch.tensor([0.0], device=dev),
        expand_beta0=torch.tensor([-2.5], device=dev), expand_beta1=torch.tensor([1.0], device=dev),
        top_k=2,
    )
    assert int(aux_sp_n["top_slot_starts"][0, 5, 0, 0].item()) == 2
    assert int(aux_sp_e["top_slot_starts"][0, 5, 0, 0].item()) == 2
    assert int(aux_sp_n["top_slot_starts"][0, 5, 0, 1].item()) == 0
    assert int(aux_sp_e["top_slot_starts"][0, 5, 0, 1].item()) == 0

    # 2. Full model prefill vs step_decode parity with raw_top_slots=8 AND negative beta0+beta1*disp
    T_m = 80
    for use_l2 in (False, True):
        mc = _small_v4_model_cfg(
            seq_len=T_m, vocab_size=512, raw_top_slots=8, l2_page_size=4, l2_top_pages=4,
            enable_l2_fetch_gate=use_l2, enable_raw_expand=True,
        )
        model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
        model.init_weights()
        model.eval()
        with torch.no_grad():
            model.tau_cold.fill_(0.5)   # force > 12 closed slots so top-8 expansion is active
            model.tau_bw.fill_(-12.0)   # force cold L2+L0 expansion during decode
            for sm in model._slot_modules:
                sm.beta0.fill_(-2.5)
                sm.beta1.fill_(-1.0)       # strictly negative beta0 + beta1 * disp < 0!

        idx = torch.randint(1, 512, (2, T_m), device=dev)
        split = T_m - 4
        with torch.no_grad():
            l_full, _ = model(idx, enable_l2_fetch_gate=use_l2)
            l_pre, st = model.prefill(idx[:, :split], enable_l2_fetch_gate=use_l2)
            steps = [l_pre]
            for t in range(split, T_m):
                lt, st = model.step_decode(idx[:, t:t + 1], st, enable_l2_fetch_gate=use_l2)
                steps.append(lt)
            l_stream = torch.cat(steps, dim=1)
            assert (l_stream - l_full).abs().max().item() < 1e-4, (
                f"raw_top_slots=8 negative softplus streaming mismatch (use_l2={use_l2})"
            )


def test_p0_l2_twohop_bwd_kv_smem_tiled_zero_spill():
    """Verify SMEM-tiled l2_twohop_bwd_kv_kernel has local_spill_bytes == 0 across dh=64/128 and top_k=4/8."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    for dh in (64, 128):
        info = s4.get_slot_mha_v4_kernel_info(head_dim=dh)
        assert info["available"] is True
        assert info["bin_kind"] == "cubin"
        assert info["local_spill_bytes"] == 0, f"slot_mha_v4 dh={dh} spilled: {info}"
        l2_k = info["l2_kernels"]
        for tk in (4, 8):
            kname = f"dh{dh}_k{tk}_l2_twohop_bwd_kv_kernel"
            assert kname in l2_k, f"Missing {kname} in l2_kernels"
            assert l2_k[kname]["local_spill_bytes"] == 0, f"{kname} spilled: {l2_k[kname]}"
            assert l2_k[kname]["shared_bytes"] > 0, f"{kname} expected SMEM tiling: {l2_k[kname]}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_mode", ["rand25", "all_false"])
def test_p0_l2_twohop_expand_active_mask_parity(dh: int, dtype: torch.dtype, mask_mode: str):
    """Verify l2_twohop_expand_attn_v4 exact fwd+bwd parity with active_mask (25% random & all-False)."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    torch.manual_seed(5005 + dh + (1 if dtype == torch.bfloat16 else 0) + (10 if mask_mode == "all_false" else 0))
    dev = "cuda"
    B, T, H = 2, 128, 2
    page_size = 8

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32) + 0.3
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 64:] = 1
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3
    if mask_mode == "rand25":
        amask = torch.rand(B, T, H, device=dev) < 0.25
        amask[0, 20, 0] = True  # guarantee non-empty
    else:
        amask = torch.zeros(B, T, H, dtype=torch.bool, device=dev)

    go = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.3
    ga = torch.randn(B, T, H, 4, device=dev, dtype=torch.float32) * 0.2

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    ce = s4.slot_compress_kv_v4_eager(ae[1], ae[2], ae[3], ae[4], fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(ce["K_slot"], ce["V_slot"], ce["M_slot"], ce["slot_docs"], ce["head_offs"], page_size=page_size)
    _, _, tpi_e = s4.l2_hot_read_v4_eager(ae[0].detach(), ce, pe, doc, ae[5].detach(), ae[6].detach(), top_k2=4)
    oe, aux_e = s4.l2_twohop_expand_attn_v4_eager(ae[0], ce, pe, tpi_e, doc, ae[5], ae[6], top_k=4, active_mask=amask)
    loss_e = (oe * go).sum() + (aux_e["top_slot_alpha"] * ga).sum()
    if loss_e.requires_grad:
        loss_e.backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    cn = s4.slot_compress_kv_v4(an[1], an[2], an[3], an[4], fo, ro, doc, s_cap_ratio=4.0)
    pn = s4.l2_pack_pages_v4(cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"], page_size=page_size)
    _, _, tpi_n = s4.l2_hot_read_v4(an[0].detach(), cn, pn, doc, an[5].detach(), an[6].detach(), top_k2=4)
    on, aux_n = s4.l2_twohop_expand_attn_v4(an[0], cn, pn, tpi_n, doc, an[5], an[6], top_k=4, active_mask=amask)
    ((on * go).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (on.float() - oe.float()).abs().max().item() < tol
    assert (on[~amask].float().abs().max().item() if (~amask).any() else 0.0) == 0.0
    assert (an[0].grad[~amask].float().abs().max().item() if (~amask).any() else 0.0) == 0.0

    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert gn.grad is not None and torch.isfinite(gn.grad).all().item()
        if mask_mode == "all_false":
            assert gn.grad.abs().max().item() == 0.0, f"all_false L2 non-zero grad arg {idx_i}"
        elif dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-3, f"L2 active_mask FP32 grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-4)
            assert rel < 0.05, f"L2 active_mask BF16 grad {idx_i}: rel={rel:.4f}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_mode", ["rand25", "all_false"])
def test_p0_raw_mqa_v4_active_mask_parity(dtype: torch.dtype, mask_mode: str, monkeypatch):
    """Verify raw_mqa_micro_attn_v4 NVRTC exact fwd+bwd parity with active_mask (25% random & all-False)."""
    _require_cuda()
    import src.slot_mha_v4_nvrtc as s4

    torch.manual_seed(5006 + (1 if dtype == torch.bfloat16 else 0) + (10 if mask_mode == "all_false" else 0))
    dev = "cuda"
    B, T, T_q, H, K = 2, 128, 32, 4, 4

    qr = torch.randn(B, T_q, H, 64, device=dev, dtype=dtype)
    kr = torch.randn(B, T, 64, device=dev, dtype=dtype)
    vr = torch.randn(B, T, 64, device=dev, dtype=dtype)
    qp = torch.arange(96, 96 + T_q, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, T_q).contiguous()
    ts = torch.zeros((B, T_q, H, K), device=dev, dtype=torch.int32)
    tl = torch.zeros((B, T_q, H, K), device=dev, dtype=torch.int32)
    for k_i in range(K):
        ts[..., k_i] = k_i * 16
        tl[..., k_i] = 16
    ta = torch.rand(B, T_q, H, K, device=dev, dtype=torch.float32) * 0.2 + 0.05
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    th = torch.randn(H, device=dev, dtype=torch.float32) * 0.1
    if mask_mode == "rand25":
        amask = torch.rand(B, T_q, H, device=dev) < 0.25
        amask[0, 5, 1] = True
    else:
        amask = torch.zeros(B, T_q, H, dtype=torch.bool, device=dev)

    go = torch.randn(B, T_q, H, 64, device=dev, dtype=dtype) * 0.3

    ae = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    oe, aux_e = s4.raw_mqa_micro_attn_v4_eager(
        ae[0], ae[1], ae[2], ts, tl, ae[3], qp, doc, ae[4],
        max_raw_tokens=96, group_size=10, active_mask=amask,
    )
    loss_e = (oe * go).sum()
    if loss_e.requires_grad:
        loss_e.backward()

    def _forbid_eager(*args, **kwargs):
        raise AssertionError("raw_mqa_micro_attn_v4 unexpectedly fell back to eager!")

    monkeypatch.setattr(s4, "raw_mqa_micro_attn_eager", _forbid_eager)

    an = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    on, aux_n = s4.raw_mqa_micro_attn_v4(
        an[0], an[1], an[2], ts, tl, an[3], qp, doc, an[4],
        max_raw_tokens=96, group_size=10, active_mask=amask,
    )
    (on * go).sum().backward()

    assert torch.equal(aux_n["raw_token_counts"], aux_e["raw_token_counts"])
    tol = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (on.float() - oe.float()).abs().max().item() < tol
    assert (on[~amask].float().abs().max().item() if (~amask).any() else 0.0) == 0.0
    assert (an[0].grad[~amask].float().abs().max().item() if (~amask).any() else 0.0) == 0.0
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert gn.grad is not None and torch.isfinite(gn.grad).all().item()
        if mask_mode == "all_false":
            assert gn.grad.abs().max().item() == 0.0, f"all_false raw MQA non-zero grad arg {idx_i}"
        elif dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-4, f"raw MQA active_mask FP32 grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-5)
            assert rel < 0.03, f"raw MQA active_mask BF16 grad {idx_i}: rel={rel:.4f}"


def test_p0_probes_record_stats_guard_l2_fetch_accum_and_deep3_ckpt_parity():
    """Verify last_probes untouched when record_stats=False, fetch_gate_tanh_saturation_frac emitted,
    L2 FetchGate accumulates across loops r>=1, and ckpt_mode='deep3' exact fwd/bwd parity vs 'none'."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(5007)
    dev = torch.device("cuda")
    B, T = 2, 64
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_top_pages=4,
        enable_l2_fetch_gate=True, loop_explore_prob=0.0, slot_rand_open_prob=0.0,
        page_rand_open_prob=0.0, bw_explore_prob=0.0, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.train()
    with torch.no_grad():
        model.b_ctrl_loop.fill_(6.0)
        model.tau_cold.fill_(0.7)
        model.tau_hot.fill_(0.8)
        model.tau_bw.fill_(-4.0)

    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)
    H = mc.n_head

    # 1. Baseline record_stats=True: check saturation probes == 0.0 + L2 VOI fetch accumulates across r=0,1,2
    l2_sm = model._slot_modules[0]
    l2_sm._step_fetch_cnt.zero_()
    l2_sm._step_fetch_hard.zero_()
    model.zero_grad(set_to_none=True)
    _, loss_base = model(idx, tgt, loop_steps=3, record_stats=True)
    loss_base.backward()

    assert "fetch_gate_tanh_saturation_frac" in model.last_probes
    assert "page_gate_tanh_saturation_frac" in model.last_probes
    assert "slot_gate_tanh_saturation_frac" in model.last_probes
    assert "page_rate" in model.last_probes
    assert "avg_page_slots" in model.last_probes
    assert model.last_probes["fetch_gate_tanh_saturation_frac"].item() == 0.0
    assert model.last_probes["page_gate_tanh_saturation_frac"].item() == 0.0
    assert model.last_probes["slot_gate_tanh_saturation_frac"].item() == 0.0
    # All B*T tokens ran r=0,1,2 -> L2 VOI fetch MUST accumulate 3 * B * T * H (not just r=0!)
    assert l2_sm._fwd_fetch_cnt.item() == pytest.approx(3.0 * B * T * H)
    assert l2_sm._step_fetch_cnt.item() == pytest.approx(3.0 * B * T * H)

    # 2. record_stats=False MUST leave last_probes completely untouched (bit-identical)
    snap_probes = {k: v.detach().clone() for k, v in model.last_probes.items()}
    idx2 = torch.randint(1, 512, (B, T), device=dev)
    tgt2 = torch.randint(1, 512, (B, T), device=dev)
    model.zero_grad(set_to_none=True)
    _, loss_nr = model(idx2, tgt2, beta_compute=0.2, beta_bw=0.2, loop_steps=1, record_stats=False)
    loss_nr.backward()
    assert set(model.last_probes.keys()) == set(snap_probes.keys())
    for k, prev in snap_probes.items():
        assert torch.equal(model.last_probes[k], prev), f"record_stats=False overwrote last_probes[{k!r}]"

    # 3. ckpt_mode="deep3" vs "none": exact fwd/bwd parity across 4 loops (r=2,3 checkpointed) + zero double-count
    with torch.no_grad():
        model.tau_bw.fill_(-4.0)

    model.set_ckpt_mode("none")
    l2_sm._step_fetch_cnt.zero_()
    model.zero_grad(set_to_none=True)
    _, loss_none = model(idx, tgt, loop_steps=4, record_stats=True)
    loss_none.backward()
    grads_none = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    cnt_none = l2_sm._step_fetch_cnt.item()
    logits_none, _ = model(idx, None, loop_steps=4, record_stats=False)

    model.set_ckpt_mode("deep3")
    l2_sm._step_fetch_cnt.zero_()
    model.zero_grad(set_to_none=True)
    _, loss_d3 = model(idx, tgt, loop_steps=4, record_stats=True)
    loss_d3.backward()
    grads_d3 = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    cnt_d3 = l2_sm._step_fetch_cnt.item()
    logits_d3, _ = model(idx, None, loop_steps=4, record_stats=False)

    assert cnt_none == pytest.approx(4.0 * B * T * H)
    assert cnt_d3 == pytest.approx(4.0 * B * T * H), f"deep3 recompute double-counted L2 FetchGate: {cnt_d3}"
    assert logits_none is not None and logits_d3 is not None
    assert (logits_d3 - logits_none).abs().max().item() < 1e-5
    assert abs(loss_d3.item() - loss_none.item()) < 1e-6
    assert set(grads_d3.keys()) == set(grads_none.keys())
    for n, gn in grads_none.items():
        assert torch.isfinite(grads_d3[n]).all().item(), f"deep3 non-finite grad on {n}"
        assert (grads_d3[n] - gn).abs().max().item() < 1e-4, f"deep3 grad mismatch on {n}"


def test_p0_multimodal_all_skipped_zero_unused_params_ddp_safe():
    """Verify multimodal all-skipped batch (T_act == 0 and steps_run == 0) leaves 0 unused params with missing .grad."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(5008)
    dev = torch.device("cuda")
    B, T = 2, 24
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_top_pages=4,
        enable_multimodal=True, enable_l2_fetch_gate=True, enable_raw_expand=True,
        enable_slot_compression=True, enable_core_skip=True, enable_sleep=False,
        loop_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    model.train()
    with torch.no_grad():
        # Force every token to skip Core at r=0 (want=False, explore=False -> steps_run == 0, entered_real_0 all-False)
        model.w_loop.weight.zero_()
        model.w_loop_meta.zero_()
        model.b_ctrl_loop.fill_(-12.0)

    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)

    # Case 1: Vision + Audio covering 100% of tokens (0 text tokens -> skip_mm all-True -> T_act == 0 & steps_run == 0)
    mod_id = torch.ones((B, T), dtype=torch.uint8, device=dev)
    mod_id[:, T // 2:] = 2
    frm_id = torch.full((B, T), -1, dtype=torch.int32, device=dev)
    frm_id[:, :T // 2] = 0
    hp_m = torch.zeros((B, T), dtype=torch.int32, device=dev)
    wp_m = torch.zeros((B, T), dtype=torch.int32, device=dev)
    wp_m[:, :T // 2] = torch.arange(T // 2, device=dev, dtype=torch.int32)
    vp = torch.randint(0, 256, (B * (T // 2), 3, 16, 16), device=dev, dtype=torch.uint8)
    am = torch.randn(B * (T // 2), 80, 8, device=dev, dtype=torch.float16)
    aseg = torch.cat([
        torch.zeros(T // 2, dtype=torch.int32, device=dev),
        torch.ones(T // 2, dtype=torch.int32, device=dev),
    ])

    model.zero_grad(set_to_none=True)
    _, loss = model(
        idx, tgt, modality_id=mod_id, frame_id=frm_id, h_pos=hp_m, w_pos=wp_m,
        vision_patches=vp, audio_mels=am, audio_seg_id=aseg,
    )
    assert torch.isfinite(loss).item()
    assert int(model.last_probes["mm_active_count"].item()) == 0
    assert int(model.last_probes["mm_skip_count"].item()) == B * T
    loss.backward()

    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"All-skipped MM (vis+aud) left unused trainable params (DDP unsafe): {missing}"
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all().item(), f"Non-finite grad on {n}"

    # Case 2: Vision-only covering 100% of tokens (audio_mels=None -> audio_stem also unused)
    mod_vis = torch.ones((B, T), dtype=torch.uint8, device=dev)
    frm_vis = torch.zeros((B, T), dtype=torch.int32, device=dev)
    wp_vis = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(0).expand(B, T).contiguous()
    vp_all = torch.randint(0, 256, (B * T, 3, 16, 16), device=dev, dtype=torch.uint8)

    model.zero_grad(set_to_none=True)
    _, loss2 = model(
        idx, tgt, modality_id=mod_vis, frame_id=frm_vis, h_pos=hp_m, w_pos=wp_vis,
        vision_patches=vp_all, audio_mels=None, audio_seg_id=None,
    )
    assert torch.isfinite(loss2).item()
    loss2.backward()
    missing2 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing2, f"All-skipped MM (vis-only) left unused trainable params (DDP unsafe): {missing2}"


def test_p0_phase3_sleep_budget_loss_differentiable_and_wired():
    """Verify Phase 3A run_sleep_wings_hidden & phase3_meta_sleep_step wire sleep_budget_loss into STE gates."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model
    from src.sleep_v4 import run_sleep_wings_hidden

    torch.manual_seed(5009)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(
        seq_len=48, vocab_size=128, l2_page_size=4, l2_top_pages=4,
        enable_sleep=True, enable_l2_fetch_gate=True, enable_slot_compression=True,
        enable_core_skip=True,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.train()
    with torch.no_grad():
        model.tau_cold.fill_(0.8)
        model.tau_hot.fill_(0.9)
        model.tau_bw.fill_(-3.0)

    x1 = torch.randint(1, 128, (1, 48), device=dev)
    y1 = torch.randint(1, 128, (1, 48), device=dev)
    x2 = torch.randint(1, 128, (1, 48), device=dev)
    y2 = torch.randint(1, 128, (1, 48), device=dev)

    # 1. Direct run_sleep_wings_hidden emits differentiable sleep_budget_loss with non-zero LoopGate & w_beta_loop grads
    model.zero_grad(set_to_none=True)
    _, extra = run_sleep_wings_hidden(
        model, x1, beta_sleep=0.2, max_sleep_steps=4, enable_l2_fetch_gate=True,
        return_budget_and_stats=True,
    )
    assert "sleep_budget_loss" in extra
    sbl = extra["sleep_budget_loss"]
    assert isinstance(sbl, torch.Tensor) and sbl.requires_grad and torch.isfinite(sbl).item()
    sbl.backward()
    for pname, param in (
        ("w_loop.weight", model.w_loop.weight),
        ("w_loop_meta", model.w_loop_meta),
        ("raw_alpha_loop", model.raw_alpha_loop),
        ("raw_w_beta_loop", model.raw_w_beta_loop),
    ):
        assert param.grad is not None, f"sleep_budget_loss missing grad on {pname}"
        assert torch.isfinite(param.grad).all().item()
        assert param.grad.abs().sum().item() > 0.0, f"sleep_budget_loss zero grad on {pname}"

    # 2. phase3_meta_sleep_step propagates sleep_budget_loss cleanly to LoopGate even with backward_seg1=False
    model.zero_grad(set_to_none=True)
    res = model.phase3_meta_sleep_step(
        x1, y1, x2, y2,
        backward_seg1=False, backward_seg2_waking=False,
        beta_sleep=0.2, max_sleep_steps=4,
        include_sleep_budget=True,
        enable_l2_fetch_gate=True, record_stats_seg1=False, record_stats_seg2=False,
    )
    assert math.isfinite(res["sleep_info"]["sleep_budget_loss"])
    for pname, param in (
        ("w_loop.weight", model.w_loop.weight),
        ("w_loop_meta", model.w_loop_meta),
        ("raw_alpha_loop", model.raw_alpha_loop),
        ("raw_w_beta_loop", model.raw_w_beta_loop),
    ):
        assert param.grad is not None and param.grad.abs().sum().item() > 0.0, (
            f"phase3_meta_sleep_step did not propagate sleep_budget_loss to {pname}"
        )


def test_p0_checkpoint_abort_filter_dashboard_health_abort_and_200m_20b_config(tmp_path):
    """Verify latest_checkpoint ignores *_abort.pt, dashboard maps health_abort cleanly w/ 0 torch, & 200M-20B config."""
    from src import dashboard
    from src.checkpoint import latest_checkpoint
    from src.config import load_config

    # 1. latest_checkpoint strictly ignores step_002000_abort.pt & picks step_002000.pt
    run_ckpt = tmp_path / "run_ckpt"
    ckpt_dir = run_ckpt / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for fname in (
        "step_001000.pt",
        "step_002000.pt",
        "step_002000_abort.pt",
        "step_009999_abort.pt",
        "step_005000.pt.tmp",
    ):
        (ckpt_dir / fname).write_bytes(b"stub")
    assert latest_checkpoint(run_ckpt) == ckpt_dir / "step_002000.pt"

    run_abort_only = tmp_path / "run_abort_only"
    abort_dir = run_abort_only / "checkpoints"
    abort_dir.mkdir(parents=True)
    (abort_dir / "step_002000_abort.pt").write_bytes(b"stub")
    assert latest_checkpoint(run_abort_only) is None

    # 2. dashboard.py imports zero torch (AST + fresh subprocess) and maps health_abort cleanly
    dash_src = (ROOT / "src" / "dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(dash_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "torch", "dashboard.py must not import torch"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                assert node.module.split(".")[0] != "torch", "dashboard.py must not import from torch"
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.dashboard; assert 'torch' not in sys.modules"],
        cwd=str(ROOT), capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"dashboard imported torch transitively: {proc.stderr}"

    runs_dir = tmp_path / "runs"
    abort_run = runs_dir / "v4_health_abort_run"
    abort_run.mkdir(parents=True)
    (abort_run / "metrics.jsonl").write_text(
        json.dumps({"event": "step", "step": 10, "loss": 3.5}) + "\n"
        + json.dumps({"event": "exit", "reason": "health_abort"}) + "\n",
        encoding="utf-8",
    )
    stats = dashboard.metrics_stats(abort_run)
    assert dashboard.terminal_status_from_stats(stats) == "health_abort"
    assert dashboard.classify_status(abort_run, stats) == "health_abort"
    assert dashboard.queue_run_status(runs_dir, "v4_health_abort_run") == "error"
    assert dashboard.run_terminal_status(runs_dir, "v4_health_abort_run") == "error"

    # 3. configs/loop-omni-200m-v0.4.0-20b.json loads cleanly with exact production fields (incl. Plan A + Tier-1)
    cfg_20b = load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json")
    assert cfg_20b.model.arch == "loop_omni_v4"
    assert cfg_20b.model.loop_omni_v4["ckpt_mode"] == "deep3"
    assert cfg_20b.model.loop_omni_v4["l2_top_pages"] == 4
    assert cfg_20b.model.loop_omni_v4["enable_adaptive_l2_pages"] is True
    assert cfg_20b.model.loop_omni_v4["l2_page_min_slots"] == 4
    assert cfg_20b.model.loop_omni_v4["l2_page_max_slots"] == 32
    assert cfg_20b.model.loop_omni_v4["page_rand_open_prob"] == pytest.approx(0.005)
    assert cfg_20b.model.loop_omni_v4["page_target_rate"] == pytest.approx(0.0625)
    assert cfg_20b.train.multi_lane_batch is True
    assert cfg_20b.train.kda_carry is True
    assert cfg_20b.train.long_books_dir == "data/derived/loop-omni-v0.4.0-sleep-books"
    assert cfg_20b.train.long_seq_len == 32768
    assert cfg_20b.train.long_book_ratio == pytest.approx(0.25)
    assert cfg_20b.train.long_ckpt_mode == "all"
    assert cfg_20b.data.corpus == "data/derived/loop-omni-v0.4.0-books-mm"
    assert cfg_20b.train.batch_tokens == 491520
    assert cfg_20b.train.total_tokens == 19999948800
    assert cfg_20b.train.num_steps == 19999948800 // 491520


# ===========================================================================
# 5. P1 Regression Tests (Eval Checks, --delta-e CLI, Card-Count Resume,
#    Safe __init__, Valid-Mask Padding Exclusion, WebUI Sync)
# ===========================================================================

def test_p1_v4_eval_checks_bpe_tuple_raw_drop_and_beta_sweep():
    """Verify _run_v4_eval_checks runs raw_drop_eval & beta_sweep cleanly on bpe tuple batches without mutating probes."""
    import src.train as train_mod
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(6101)
    mc = _small_v4_model_cfg(
        seq_len=32, vocab_size=256, l2_page_size=4, l2_top_pages=4,
        enable_multimodal=False, enable_raw_expand=True, enable_core_skip=True,
        enable_slot_compression=True, enable_l2_fetch_gate=True,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32)
    sentinel_probe = {"sentinel": torch.tensor(42.0)}
    model.last_probes = sentinel_probe
    model._step_loop_tok_cnt.zero_()
    for sm in model._slot_modules:
        sm._step_fetch_cnt.zero_()

    x = torch.randint(1, 256, (2, 32))
    y = torch.randint(1, 256, (2, 32))
    checks = train_mod._run_v4_eval_checks(model, (x, y), mc.loop_omni_v4)

    # Raw-Drop eval must run on bpe tuple batches (not only mm_v3 dicts)
    for k in (
        "raw_drop_eval_loss_with_raw",
        "raw_drop_eval_loss_no_raw",
        "raw_drop_eval_loss_diff",
        "raw_drop_eval_ppl_diff",
    ):
        assert k in checks and math.isfinite(checks[k]), f"Missing/non-finite {k}: {checks}"

    # Beta sweep probe on B=1 row for beta_compute in (2.0, 1.0, 0.5, 0.2)
    assert checks.get("beta_sweep_finite") is True
    assert set(checks["beta_sweep_losses"].keys()) == {"2.0", "1.0", "0.5", "0.2"}
    assert set(checks["beta_sweep_depths"].keys()) == {"2.0", "1.0", "0.5", "0.2"}
    for bk in ("2.0", "1.0", "0.5", "0.2"):
        assert math.isfinite(checks["beta_sweep_losses"][bk])
        assert math.isfinite(checks["beta_sweep_depths"][bk])

    # record_stats=False & probe restoration guard
    assert model.last_probes is sentinel_probe
    assert model._step_loop_tok_cnt.sum().item() == 0.0
    assert all(sm._step_fetch_cnt.item() == 0.0 for sm in model._slot_modules)


def test_p1_generate_delta_e_cli_and_stream(tmp_path, capsys):
    """Verify src.generate --delta-e loads L5 delta_e.pt cleanly for both standard and --stream generation."""
    import src.generate as generate_mod
    from src.checkpoint import save_checkpoint
    from src.config import derive
    from src.loop_omni_v4 import build_loop_omni_v4_model
    from src.tokenizer import load_tokenizer

    torch.manual_seed(6102)
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("hello loop omni v4 sleep delta test " * 50, encoding="utf-8")
    intent = {
        "name": "gen-v4-delta-e",
        "model": {
            "arch": "loop_omni_v4",
            "depth": 8,
            "sequence_len": 32,
            "aspect_ratio": 32,
            "head_dim": 64,
            "n_kv_heads": None,
            "loop_omni_v4": {
                "prelude_layers": 3, "core_layers": 4, "coda_layers": 1,
                "loop_steps": 2, "kda_rank": 64, "d_raw": 128,
                "l2_page_size": 4, "l2_top_pages": 4,
                "moe_shared_dim": 128, "moe_routed_pc": 4, "moe_routed_dim": 128, "moe_pc_topk": 2,
                "moe_core_shared_dim": 256, "moe_routed_core": 8, "moe_core_routed_dim": 64, "moe_core_topk": 2,
                "pkm_grid": 16, "pkm_key_dim": 32, "pkm_val_dim": 128, "pkm_topk": 4,
                "enable_multimodal": False, "enable_sleep": False,
                "loop_max_steps": 4, "loop_warmup_depth": 3.0, "loop_target_depth": 2.0,
            },
        },
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 128, "batch_tokens": 64, "micro_batch_size": 1,
            "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.0, "log_every": 1, "seed": 0, "compute": "bf16",
        },
        "eval": {"eval_every": 100, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    run_dir = tmp_path / "run_v4_gen"
    run_dir.mkdir(parents=True)
    (run_dir / "intent.json").write_text(json.dumps(intent), encoding="utf-8")

    cfg = derive(intent)
    tok = load_tokenizer("byte", None)
    cfg.model.vocab_size = tok.vocab_size
    model = build_loop_omni_v4_model(cfg.model, compute_dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        run_dir / "checkpoints" / "step_000001.pt",
        step=1, model=model, optimizer=opt,
        data_state={"kind": "stream-position", "pos": 0, "epoch": 0},
        cfg=cfg, tokenizer=tok,
    )

    sleep_delta = {k: torch.randn_like(v) * 1e-3 for k, v in model.zero_sleep_delta(device="cpu", dtype=torch.float32).items()}
    delta_path = tmp_path / "sleep_delta.pt"
    torch.save(sleep_delta, delta_path)

    # 1. Standard JSON output with --sleep-delta
    capsys.readouterr()
    generate_mod.main([
        "--run-dir", str(run_dir), "--device", "cpu",
        "--prompt", "hello", "--max-new-tokens", "2",
        "--sleep-delta", str(delta_path),
    ])
    res_std = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert res_std["output_tokens"] == 2
    assert res_std["step"] == 1

    # 2. Streaming NDJSON output with legacy --delta-e alias + --stream
    generate_mod.main([
        "--run-dir", str(run_dir), "--device", "cpu",
        "--prompt", "hello", "--max-new-tokens", "2",
        "--delta-e", str(delta_path), "--stream",
    ])
    events = [json.loads(ln) for ln in capsys.readouterr().out.strip().splitlines() if ln.strip()]
    assert events[0]["event"] == "start"
    assert events[-1]["event"] == "done" and events[-1]["output_tokens"] == 2

    # 3. Protected 1D scalar / STE gate key in sleep_delta.pt raises SystemExit cleanly
    bad_delta_path = tmp_path / "bad_sleep_delta.pt"
    torch.save({"raw_w_beta_loop": torch.zeros(())}, bad_delta_path)
    with pytest.raises(SystemExit, match="非法或受保护"):
        generate_mod.main([
            "--run-dir", str(run_dir), "--device", "cpu",
            "--prompt", "hello", "--max-new-tokens", "2",
            "--sleep-delta", str(bad_delta_path),
        ])

    # 4. Passing --sleep-delta to a non-v4 GPT model raises SystemExit clearly
    from src.model import GPT, GPTConfig

    gpt_m = GPT(GPTConfig(sequence_len=32, vocab_size=257, n_layer=1, n_head=2, n_head_kv=2, n_embd=32, head_dim=16))
    dummy_args = type("Args", (), {
        "temperature": 0.8, "top_k": 50, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
        "beta_compute": None, "beta_storage": None, "beta_bw": None,
        "loop_bias_offset": None, "slot_bias_offset": None, "bw_bias_offset": None,
        "sleep_delta": str(delta_path), "stream": False, "run_dir": str(run_dir),
    })()
    with pytest.raises(SystemExit, match="--sleep-delta"):
        generate_mod._build_generate_kwargs(gpt_m, dummy_args, run_dir=run_dir, device=torch.device("cpu"))


def test_p1_card_count_resume_remaining_tokens_and_wsd_schedule(tmp_path, monkeypatch):
    """Verify card-count change resume remaining-token budget & WSD warmup/cooldown preservation."""
    import src.train as train_mod
    from src.checkpoint import load_checkpoint
    from src.config import TrainConfig

    # 1. Pure step-plan helper: 5->4 card change (491520 -> 524288) on 20B target
    target_20b = 19_999_948_800
    old_bt, new_bt = 491_520, 524_288
    naive_steps = target_20b // new_bt  # 38,146 (ignores tokens_seen under old_bt!)

    # Mid-run switch at step 20,000
    seen_20k = 20_000 * old_bt
    rem_20k, tot_20k = train_mod._compute_resume_step_plan(
        start_step=20_000, tokens_seen=seen_20k,
        old_batch_tokens=old_bt, new_batch_tokens=new_bt,
        target_total_tokens=target_20b, cfg_num_steps=naive_steps,
    )
    assert rem_20k == math.ceil((target_20b - seen_20k) / new_bt)
    assert tot_20k == 20_000 + rem_20k == 39_397
    assert tot_20k > naive_steps

    # Late-run switch at step 39,000 (> naive_steps=38,146!) must NOT falsely finish
    seen_39k = 39_000 * old_bt
    rem_39k, tot_39k = train_mod._compute_resume_step_plan(
        start_step=39_000, tokens_seen=seen_39k,
        old_batch_tokens=old_bt, new_batch_tokens=new_bt,
        target_total_tokens=target_20b, cfg_num_steps=naive_steps,
    )
    assert rem_39k == math.ceil((target_20b - seen_39k) / new_bt) == 1_585
    assert tot_39k == 40_585 > 39_000

    # 2. Pure WSD schedule helper: preserve total-run decay_steps & never re-run warmup after warmup_steps
    base_wsd = TrainConfig(
        total_tokens=tot_20k * new_bt, batch_tokens=new_bt, micro_batch_size=8,
        lr=0.008, warmup_steps=1000, warmdown_ratio=0.1, final_lr_frac=0.01,
        grad_clip=1.0, weight_decay=0.1, log_every=20, seed=0, compute="bf16",
        num_steps=tot_20k, rows_per_batch=128, grad_accum_steps=16,
        optimizer="normuon", lr_schedule="wsd", wsd_decay_ratio=0.1,
    )
    expected_decay_len = int(round(tot_20k * 0.1))  # 3,940

    # (a) Mid-plateau resume (start_step=20,000 >= warmup_steps=1,000)
    lr_mid, plat_mid, _ = train_mod._build_lr_schedule(
        base_wsd, start_step=20_000, plan_diffs=["train.batch_tokens: changed"], saved_num_steps=40_690,
    )
    assert lr_mid(20_000) == pytest.approx(1.0)  # NO warmup re-run
    assert tot_20k - plat_mid == expected_decay_len  # full 3,940-step cooldown preserved (NOT 0.1 * 19,397!)
    assert lr_mid(plat_mid - 1) == pytest.approx(1.0)
    assert lr_mid(tot_20k - 1) == pytest.approx(0.01)

    # (b) Near-cooldown resume (start_step=36,000, rem=3,397 < 3,940) -> full remaining steps decay, NO 340-step shrink
    lr_near, plat_near, _ = train_mod._build_lr_schedule(
        base_wsd, start_step=36_000, plan_diffs=["train.batch_tokens: changed"], saved_num_steps=40_690,
    )
    assert plat_near == 36_000
    assert lr_near(36_000) == pytest.approx(1.0)
    assert lr_near(36_000 + 1698) == pytest.approx(0.505, abs=0.01)
    assert lr_near(tot_20k - 1) == pytest.approx(0.01)

    # (c) Mid-cooldown resume (start_step=38,000 inside old 40,690 cooldown -> start_frac < 1.0): NO warmup & NO jump to 1.0
    lr_dec, plat_dec, _ = train_mod._build_lr_schedule(
        base_wsd, start_step=38_000, plan_diffs=["train.batch_tokens: changed"], saved_num_steps=40_690,
    )
    assert plat_dec == 38_000
    first_dec = lr_dec(38_000)
    assert 0.01 < first_dec < 0.85
    assert lr_dec(38_500) < first_dec
    assert lr_dec(tot_20k - 1) == pytest.approx(0.01)

    # (d) Mid-warmup resume (start_step=400 < 1,000): finish remaining 600 steps smoothly, preserve 3,940-step cooldown
    lr_wu, plat_wu, _ = train_mod._build_lr_schedule(
        base_wsd, start_step=400, plan_diffs=["train.batch_tokens: changed"], saved_num_steps=40_690,
    )
    assert lr_wu(400) == pytest.approx(401 / 1000.0, abs=1e-6)
    assert lr_wu(999) == pytest.approx(1.0, abs=1e-6)
    assert tot_20k - plat_wu == expected_decay_len

    # 3. End-to-end mini CPU resume with WSD + batch_tokens change (256 -> 192)
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = tmp_path / "wsd_resume.txt"
    corpus.write_text("wsd card count change resume test " * 400, encoding="utf-8")
    intent = {
        "name": "wsd-card-switch",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64, "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 1536, "batch_tokens": 256, "micro_batch_size": 2,
            "lr": 0.004, "warmup_steps": 1, "warmdown_ratio": 0.25, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.0, "log_every": 1, "seed": 0,
            "compute": "bf16", "lr_schedule": "wsd", "wsd_decay_ratio": 0.25,
        },
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    intent_path = tmp_path / "intent_wsd.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "wsd-sw"

    # Run 2 steps at bt=256 (tokens_seen=512, past warmup_steps=1)
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir), "--device", "cpu", "--max-steps", "2"])
    ck2 = load_checkpoint(run_dir / "checkpoints" / "step_000002.pt")
    assert ck2["data_state"]["tokens_seen"] == 512

    # Resume at bt=192 with --allow-batch-change: remaining_tokens=1024 -> ceil(1024/192)=6 -> total_steps=8
    train_mod.main([
        "--run-dir", str(run_dir), "--device", "cpu", "--resume",
        "--batch-tokens", "192", "--allow-batch-change",
    ])
    ck8 = load_checkpoint(run_dir / "checkpoints" / "step_000008.pt")
    assert ck8["step"] == 8
    assert ck8["data_state"]["tokens_seen"] == 512 + 6 * 192
    metrics = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [m for m in metrics if m.get("event") == "step"]
    assert len(steps) == 8
    # Step 3 (index 2, first resumed step) stays at plateau 1.0 (no warmup re-run)
    assert steps[2]["lr"] == pytest.approx(0.004)
    # Final step reaches final_lr_frac=0.1 -> 0.0004
    assert steps[-1]["lr"] == pytest.approx(0.0004)


def test_p1_loop_omni_v4_init_without_init_weights_finite_and_webui_sync():
    """Verify LoopOmniV4Model(cfg) without init_weights() has 100% finite params/buffers & forward, plus WebUI sync."""
    from src.config import DEFAULT_LOOP_OMNI_V4_PARAMS
    from src.loop_omni_v4 import LoopOmniV4Config, LoopOmniV4Model

    torch.manual_seed(6103)
    cfg = LoopOmniV4Config(
        sequence_len=32, vocab_size=256, n_embd=128, n_head=2, head_dim=64,
        kda_rank=64, d_raw=128, l2_page_size=4, l2_top_pages=4,
        moe_shared_dim=64, moe_routed_pc=4, moe_routed_dim=64, moe_pc_topk=2,
        moe_core_shared_dim=128, moe_routed_core=8, moe_core_routed_dim=64, moe_core_topk=2,
        pkm_grid=16, pkm_key_dim=32, pkm_val_dim=64, pkm_topk=4,
        enable_multimodal=False, enable_sleep=True,
        loop_max_steps=4, loop_warmup_depth=3.0, loop_target_depth=2.0,
    )
    # Deliberately DO NOT call model.init_weights()!
    model = LoopOmniV4Model(cfg, compute_dtype=torch.float32)
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all().item(), f"Non-finite param without init_weights(): {name}"
    for name, b in model.named_buffers():
        if b.is_floating_point():
            assert torch.isfinite(b).all().item(), f"Non-finite buffer without init_weights(): {name}"

    idx = torch.randint(1, 256, (1, 16))
    tgt = torch.randint(1, 256, (1, 16))
    _, loss = model(idx, tgt)
    assert loss is not None and torch.isfinite(loss).item()

    # Verify WebUI run-detail.js & train-drawer.js support loop_omni_v4 + mm_v3 + sequence_len
    rd_js = (ROOT / "webui" / "run-detail.js").read_text(encoding="utf-8")
    assert "m.sequence_len ?? m.seq_len" in rd_js
    td_js = (ROOT / "webui" / "train-drawer.js").read_text(encoding="utf-8")
    assert '"loop_omni_v4"' in td_js and '"mm_v3"' in td_js
    s_idx = td_js.index("const DEFAULT_LOOP_OMNI_V4 = {") + len("const DEFAULT_LOOP_OMNI_V4 = {")
    e_idx = td_js.index("};", s_idx)
    js_v4_keys = {
        ln.split(":", 1)[0].strip()
        for ln in td_js[s_idx:e_idx].splitlines()
        if ":" in ln and not ln.strip().startswith("//")
    }
    assert js_v4_keys == set(DEFAULT_LOOP_OMNI_V4_PARAMS)


def test_p1_t_run_padding_stat_exclusion_moe_and_pkm():
    """Verify valid_mask in V3IsoExpMoE & V3DynPKM strictly excludes T_run padding tokens from all routing/EMA stats."""
    from src.layers_common import V3DynPKM, V3IsoExpMoE

    torch.manual_seed(6104)
    B, T, d = 2, 8, 64
    valid_mask = torch.zeros((B, T), dtype=torch.bool)
    valid_mask[0, :5] = True
    valid_mask[1, :4] = True
    n_valid = int(valid_mask.sum().item())  # 9 valid tokens, 7 padding tokens

    # 1. V3IsoExpMoE valid_mask exclusion
    moe = V3IsoExpMoE(
        d, n_shared=1, d_shared=64, n_routed=8, d_routed=32,
        topk=2, is_core=True, bias_lr=0.002, unnorm_gate=True,
    )
    moe.train()
    x_base = torch.randn(B, T, d, requires_grad=True)
    dh_base = torch.randn(B, T, d)

    moe._step_counts.zero_()
    moe._window_counts.zero_()
    _ = moe(x_base, delta_h_feat=dh_base, record_stats=True, valid_mask=valid_mask)
    step_c1 = moe._step_counts.clone()
    win_c1 = moe._window_counts.clone()
    assert int(step_c1.sum().item()) == n_valid * moe.topk
    assert int(win_c1.sum().item()) == n_valid * moe.topk

    # Perturb padded tokens heavily -> routing counts MUST remain bit-identical!
    x_pert = x_base.detach().clone()
    x_pert[~valid_mask] += 250.0
    x_pert.requires_grad_(True)
    moe._step_counts.zero_()
    moe._window_counts.zero_()
    _ = moe(x_pert, delta_h_feat=dh_base, record_stats=True, valid_mask=valid_mask)
    assert torch.equal(moe._step_counts, step_c1)
    assert torch.equal(moe._window_counts, win_c1)

    # All-False valid_mask -> zero stats accumulated
    moe._step_counts.zero_()
    moe._window_counts.zero_()
    _ = moe(x_pert, delta_h_feat=dh_base, record_stats=True, valid_mask=torch.zeros_like(valid_mask))
    assert int(moe._step_counts.sum().item()) == 0
    assert int(moe._window_counts.sum().item()) == 0

    # 2. V3DynPKM valid_mask exclusion
    pkm = V3DynPKM(d, k_grid=8, key_dim=16, val_dim=64, topk=4, bias_lr=0.005)
    pkm.train()
    h_base = torch.randn(B, T, d, requires_grad=True)

    for buf in (
        pkm._step_q_core_sum, pkm._step_q_core_cnt,
        pkm._step_k1_counts, pkm._step_k2_counts,
        pkm._step_slot_counts, pkm._window_slot_counts,
    ):
        buf.zero_()
    _ = pkm(h_base, delta_h_feat=dh_base, stage="core", record_stats=True, valid_mask=valid_mask)
    qsum_1 = pkm._step_q_core_sum.clone()
    qcnt_1 = pkm._step_q_core_cnt.clone()
    k1_1 = pkm._step_k1_counts.clone()
    k2_1 = pkm._step_k2_counts.clone()
    slot_1 = pkm._step_slot_counts.clone()
    win_1 = pkm._window_slot_counts.clone()

    assert qcnt_1.item() == pytest.approx(1.0)
    assert k1_1.sum().item() == pytest.approx(float(n_valid * pkm.topk))
    assert k2_1.sum().item() == pytest.approx(float(n_valid * pkm.topk))
    assert slot_1.sum().item() == pytest.approx(float(n_valid * pkm.topk))
    assert int(win_1.sum().item()) == n_valid * pkm.topk

    # Perturb padded tokens heavily -> all 6 PKM stat buffers MUST stay bit-identical!
    h_pert = h_base.detach().clone()
    h_pert[~valid_mask] += 250.0
    h_pert.requires_grad_(True)
    for buf in (
        pkm._step_q_core_sum, pkm._step_q_core_cnt,
        pkm._step_k1_counts, pkm._step_k2_counts,
        pkm._step_slot_counts, pkm._window_slot_counts,
    ):
        buf.zero_()
    _ = pkm(h_pert, delta_h_feat=dh_base, stage="core", record_stats=True, valid_mask=valid_mask)
    assert torch.allclose(pkm._step_q_core_sum, qsum_1, atol=1e-5, rtol=1e-5)
    assert torch.equal(pkm._step_q_core_cnt, qcnt_1)
    assert torch.equal(pkm._step_k1_counts, k1_1)
    assert torch.equal(pkm._step_k2_counts, k2_1)
    assert torch.equal(pkm._step_slot_counts, slot_1)
    assert torch.equal(pkm._window_slot_counts, win_1)

    # All-False valid_mask -> zero stats accumulated
    for buf in (
        pkm._step_q_core_sum, pkm._step_q_core_cnt,
        pkm._step_k1_counts, pkm._step_k2_counts,
        pkm._step_slot_counts, pkm._window_slot_counts,
    ):
        buf.zero_()
    _ = pkm(h_pert, delta_h_feat=dh_base, stage="core", record_stats=True, valid_mask=torch.zeros_like(valid_mask))
    assert pkm._step_q_core_cnt.item() == 0.0
    assert pkm._step_slot_counts.sum().item() == 0.0
    assert int(pkm._window_slot_counts.sum().item()) == 0


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_v040_kda_original_paper_gate_prep_parity_zero_spill_and_invariants(dh: int, dtype: torch.dtype):
    """Verify all 4 original Kimi Linear KDA root fixes in fused_kda_gate_prep_v4 & KDAPlusAttentionV4:
    1) Mamba2/KDA -exp(a_log)*softplus(a_raw + a_bias) with step-0 half-life up to ~693 tok & zero span cap;
    2) dn_extra = max(dn_skip - 1, 0) -> strict 0.0 w_n grad on consecutive tokens;
    3) Coupled beta = c_t * sigmoid(beta_logits) in (0, 1) -> Delta-Rule fixed point;
    4) Full c_t ghost-token isolation (c_t==0 -> log_alpha==0, beta==0, exact right-hand STE grad on c_t, state unchanged).
    """
    _require_cuda()
    import src.fused_ops_nvrtc as fops
    from src.loop_omni_v4 import KDAPlusAttentionV4, LoopOmniV4Config

    dev = "cuda"
    B, T, H = 2, 24, 4
    D = H * dh

    # 1. Zero-spill native .cubin check
    mod = fops._get_kda_gate_prep_v4_module(dtype, torch.device(dev))
    assert mod["bin_kind"] == "cubin"
    for kname, km in mod["meta"].items():
        assert km["local_spill_bytes"] == 0, f"fused_kda_gate_prep_v4 {kname} spilled: {km}"

    # 2. Exact NVRTC vs eager forward + backward parity (including c_t == 0 & dn_skip == 1)
    torch.manual_seed(7040 + dh + (1 if dtype == torch.bfloat16 else 0))
    a_raw = torch.randn(B, T, D, device=dev, dtype=dtype) * 0.5
    beta_logits = torch.randn(B, T, H, device=dev, dtype=dtype) * 0.5
    a_log = torch.linspace(0.0, math.log(16.0), H, device=dev, dtype=torch.float32)
    a_bias = torch.randn(D, device=dev, dtype=torch.float32) * 0.5 - 2.0
    w_dt = torch.full((H,), -3.0, device=dev, dtype=torch.float32)
    dt_scale = torch.zeros((H,), device=dev, dtype=torch.float32)
    w_n = torch.full((H,), -3.0, device=dev, dtype=torch.float32)
    dt_phys = torch.rand(B, T, device=dev, dtype=torch.float32) * 3.0
    dn_skip = torch.ones(B, T, device=dev, dtype=torch.float32)
    dn_skip[0, 7] = 5.0  # real Core skip
    dn_skip[1, 14] = 9.0  # ghost token with huge dn_skip -> must still produce 0 decay!
    c_t = torch.ones(B, T, device=dev, dtype=torch.float32)
    c_t[0, [3, 11, 19]] = 0.0  # ghost probe tokens!
    c_t[1, [0, 14]] = 0.0

    ae = [t.clone().detach().requires_grad_(True) for t in (a_raw, beta_logits, a_log, a_bias, w_dt, dt_scale, w_n, c_t)]
    la_e, b_e = fops._kda_gate_prep_v4_eager(
        ae[0], ae[1], ae[2], ae[3], ae[4], ae[5], ae[6], dt_phys, dn_skip, ae[7], H, dh,
    )
    gla = torch.randn_like(la_e) * 0.3
    gb = torch.randn_like(b_e) * 0.3
    ((la_e * gla).sum() + (b_e * gb).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (a_raw, beta_logits, a_log, a_bias, w_dt, dt_scale, w_n, c_t)]
    la_n, b_n = fops.fused_kda_gate_prep_v4(
        an[0], an[1], an[2], an[3], an[4], an[5], an[6], dt_phys, dn_skip, an[7], H, dh,
    )
    ((la_n * gla).sum() + (b_n * gb).sum()).backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (la_n - la_e).abs().max().item() < tol
    assert (b_n - b_e).abs().max().item() < tol
    for idx_i, (te, tn) in enumerate(zip(ae, an)):
        assert torch.isfinite(tn.grad).all()
        assert (tn.grad.float() - te.grad.float()).abs().max().item() < tol, f"grad mismatch arg {idx_i}"

    # 3. Ghost tokens (c_t==0) MUST have exact 0 log_alpha, exact 0 beta, AND live non-zero STE grad on c_t
    assert la_n[0, 3].abs().max().item() == 0.0
    assert b_n[0, 3].abs().max().item() == 0.0
    assert la_n[1, 14].abs().max().item() == 0.0  # even with dn_skip=9 and large dt_phys!
    assert an[7].grad[0, 3].abs().item() > 1e-5, "Ghost c_t==0 lost right-hand STE gradient!"

    # 4. Consecutive tokens (all dn_skip == 1) MUST produce exact 0.0 gradient on w_n
    dn_ones = torch.ones(B, T, device=dev, dtype=torch.float32)
    w_n_test = w_n.clone().detach().requires_grad_(True)
    la_1, _ = fops.fused_kda_gate_prep_v4(
        a_raw.detach(), beta_logits.detach(), a_log.detach(), a_bias.detach(),
        w_dt.detach(), dt_scale.detach(), w_n_test,
        torch.zeros_like(dt_phys), dn_ones, torch.ones_like(c_t), H, dh,
    )
    la_1.sum().backward()
    assert w_n_test.grad.abs().max().item() == 0.0

    # 5. End-to-end KDAPlusAttentionV4 step-0 half-life spectrum (> 600 tok) & ghost-token state invariance
    if dh == 64 and dtype == torch.float32:
        cfg = LoopOmniV4Config(
            sequence_len=32, vocab_size=256, n_embd=H * dh, n_head=H, head_dim=dh,
            kda_rank=64, d_raw=2 * dh, l2_page_size=4, l2_top_pages=4,
            moe_shared_dim=64, moe_routed_pc=4, moe_routed_dim=64, moe_pc_topk=2,
            moe_core_shared_dim=128, moe_routed_core=8, moe_core_routed_dim=64, moe_core_topk=2,
            pkm_grid=16, pkm_key_dim=32, pkm_val_dim=64, pkm_topk=4,
            enable_multimodal=False, enable_sleep=False,
        )
        kda = KDAPlusAttentionV4(cfg).to(dev)
        kda.eval()
        # Step-0 half-life at x=0 covers ~0.43 .. ~693 tok (no 14.3-tok dn_skip ceiling!)
        log_a0 = -torch.exp(kda.a_log.clamp(-6.0, 6.0)).view(H, 1) * F.softplus(kda.a_bias.view(H, dh))
        hl0 = -math.log(2.0) / log_a0.clamp_max(-1e-8)
        assert hl0.max().item() > 600.0, f"Step-0 max half-life too small: {hl0.max().item()}"
        assert hl0.min().item() < 2.0, f"Step-0 min half-life too large: {hl0.min().item()}"

        # Inserting a ghost token (c_t=0, m_fwd=0) with huge dt_phys & dn_skip must leave subsequent outputs & S invariant
        x_clean = torch.randn(1, 5, D, device=dev)
        rm_clean = torch.zeros(1, 5, dtype=torch.bool, device=dev)
        rm_clean[:, 0] = True
        out_clean, _, st_clean = kda(x_clean, reset_mask=rm_clean, return_final_state=True)

        x_ghost = torch.cat([x_clean[:, :3], torch.randn(1, 1, D, device=dev) * 5.0, x_clean[:, 3:]], dim=1)
        rm_ghost = torch.zeros(1, 6, dtype=torch.bool, device=dev)
        rm_ghost[:, 0] = True
        c_g = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 1.0]], device=dev)
        mf_g = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 1.0]], device=dev)
        dt_g = torch.tensor([[0.0, 0.0, 0.0, 10.0, 0.0, 0.0]], device=dev)
        dn_g = torch.tensor([[1.0, 1.0, 1.0, 12.0, 1.0, 1.0]], device=dev)
        out_ghost, _, st_ghost = kda(
            x_ghost, reset_mask=rm_ghost, c_t=c_g, m_fwd_mask=mf_g, dt_phys=dt_g, dn_skip=dn_g, return_final_state=True,
        )
        out_ghost_real = torch.cat([out_ghost[:, :3], out_ghost[:, 4:]], dim=1)
        assert (out_ghost_real - out_clean).abs().max().item() < 1e-4
        assert (st_ghost - st_clean).abs().max().item() < 1e-4


def test_v040_init_priors_a0_stat_a0_copy_and_polar_express(tmp_path):
    """Verify A0_stat (zero val leakage, 256 control-slot protection, mm_v3+npy),
    A0_copy (lag-1 [0,0,0.99,0.05] zero step-1 spike, exact 200M ledger),
    and A1_polar_only (true 5-step minimax Polar Express coefficients) + config/checkpoint/WebUI sync.
    """
    import numpy as np
    import src.optim as optim_mod
    from src.checkpoint import _filled_saved_config
    from src.config import ConfigError, derive, load_config
    from src.init_priors import (
        DEFAULT_CONTROL_TOKEN_START,
        apply_copy_induction_prior,
        apply_vocab_stat_prior,
        sample_train_tokens_for_stat_prior,
    )
    from src.loop_omni_v4 import build_loop_omni_v4_model
    from src.mm_dataloader import DOC_INDEX_DTYPE

    # 1. True 5-step Polar Express coefficients (5 distinct triples, sharper orthogonalization)
    coeffs = optim_mod._POLAR_EXPRESS_COEFFS
    assert len(coeffs) == 5
    assert len(set(coeffs)) == 5
    assert coeffs[0][0] != pytest.approx(3.4445)
    torch.manual_seed(11)
    g = torch.randn(64, 64)
    u = optim_mod._polar_express_5(g).float()
    orth_err = (u.T @ u - torch.eye(64)).norm().item() / 8.0
    assert orth_err < 0.25, f"Polar Express orthogonalization too loose: {orth_err}"

    # 2. A0_stat zero val leakage on .npy & mm_v3 shards
    npy_path = tmp_path / "shard_000.npy"
    arr = np.concatenate([
        np.random.default_rng(0).integers(0, 100, size=2000, dtype=np.int64),
        np.full(500, 999, dtype=np.int64),  # val-only sentinel token!
    ])
    np.save(npy_path, arr)
    toks_npy = sample_train_tokens_for_stat_prior(
        {"kind": "encoded", "files": [npy_path], "val_start": (0, 2000)},
        sample_tokens=10_000,
    )
    assert toks_npy.size == 2000
    assert 999 not in toks_npy

    # Synthetic mm_v3 shard with val_start_doc_local=2 (3rd doc is val-only sentinel!)
    mm_dir = tmp_path / "mm_test"
    s0_dir = mm_dir / "shard_text_000"
    s0_dir.mkdir(parents=True)
    mm_toks = np.concatenate([
        np.random.default_rng(1).integers(0, 120, size=600, dtype=np.uint16),
        np.full(300, 777, dtype=np.uint16),  # doc 2 = val-only!
    ])
    mm_toks.tofile(s0_dir / "tokens.bin")
    di = np.zeros(3, dtype=DOC_INDEX_DTYPE)
    di[0]["tok_start"], di[0]["tok_len"] = 0, 300
    di[1]["tok_start"], di[1]["tok_len"] = 300, 300
    di[2]["tok_start"], di[2]["tok_len"] = 600, 300
    di.tofile(s0_dir / "doc_index.bin")
    (mm_dir / "shards.json").write_text(json.dumps({
        "version": 2,
        "vocab_size": 65536,
        "shards": [{
            "shard": 0,
            "dir": "shard_text_000",
            "mod_group": "text",
            "tokens": 900,
            "docs": 3,
            "vis_patches": 0,
            "aud_mels": 0,
            "val_start_doc_local": 2,
        }],
    }), encoding="utf-8")
    toks_mm = sample_train_tokens_for_stat_prior({"derived_dir": mm_dir}, sample_tokens=10_000)
    assert toks_mm.size == 600
    assert 777 not in toks_mm

    # 3. A0_stat preserves SuperBPE-64k 256 control slots [65280..65535] bit-exactly
    class _ToyWte(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = torch.nn.Embedding(65536, 128)
            torch.nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)

    toy = _ToyWte()
    ctrl_before = toy.wte.weight.data[DEFAULT_CONTROL_TOKEN_START:].clone()
    active_before = toy.wte.weight.data[:DEFAULT_CONTROL_TOKEN_START].clone()
    stat_info = apply_vocab_stat_prior(
        toy,
        {"kind": "encoded", "files": [npy_path], "val_start": (0, 2000)},
        device=torch.device("cpu"),
    )
    assert stat_info["applied"] is True
    assert stat_info["protected_control_slots"] == 256
    assert torch.equal(toy.wte.weight.data[DEFAULT_CONTROL_TOKEN_START:], ctrl_before)
    assert not torch.equal(toy.wte.weight.data[:DEFAULT_CONTROL_TOKEN_START], active_before)
    assert abs(toy.wte.weight.data[:DEFAULT_CONTROL_TOKEN_START].std().item() - 0.02) < 1e-3

    # 4. Config / checkpoint / WebUI sync
    for cfg_name in (
        "loop-omni-50m-v0.4.0-local.json",
        "loop-omni-200m-v0.4.0-smoke.json",
        "loop-omni-200m-v0.4.0-20b.json",
    ):
        c = load_config(ROOT / "configs" / cfg_name)
        assert c.train.init_vocab_stat_prior is True
        assert c.train.init_copy_prior is True

    gpt_intent = json.loads((ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json").read_text(encoding="utf-8"))
    gpt_intent["model"] = {"depth": 2, "sequence_len": 32, "aspect_ratio": 32, "head_dim": 32, "n_kv_heads": None, "arch": "gpt"}
    gpt_intent["train"]["batch_tokens"] = 64
    gpt_intent["train"]["total_tokens"] = 256
    gpt_intent["train"]["micro_batch_size"] = 1
    with pytest.raises(ConfigError, match="init_copy_prior"):
        derive(gpt_intent)

    filled = _filled_saved_config({"model": {}, "train": {"lr": 1e-3}})
    assert filled["train"]["init_vocab_stat_prior"] is False
    assert filled["train"]["init_copy_prior"] is False

    td_js = (ROOT / "webui" / "train-drawer.js").read_text(encoding="utf-8")
    assert '"init_vocab_stat_prior"' in td_js and '"init_copy_prior"' in td_js

    # 5. A0_copy on CUDA LoopOmniV4Model: exact 200M ledger preserved + zero step-1 grad spike!
    _require_cuda()
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(seq_len=128, vocab_size=512, l2_page_size=4, enable_l2_fetch_gate=True)
    m = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    m.init_weights()
    n_before = m.num_params()
    c_info = apply_copy_induction_prior(m)
    assert m.num_params() == n_before
    assert c_info["lag1_conv_kernel"] == [0.0, 0.0, 0.99, 0.05]
    assert c_info["kda_induction_layers"] == ["prelude.2:h0", "coda.0:h0"]
    assert c_info["slot_induction_chain"] == "prelude.0:h1 -> core.0:h1"

    m.train()
    torch.manual_seed(0)
    idx = torch.randint(1, 512, (2, 128), device=dev)
    tgt = torch.randint(1, 512, (2, 128), device=dev)
    _, loss = m(idx, tgt)
    loss.backward()
    tot_gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1e9).item()
    assert math.isfinite(tot_gn) and tot_gn < 10.0, f"A0_copy step-1 grad spike not eliminated: {tot_gn}"


# ===========================================================================
# 6. Geometric 3-Level Pyramid: 4D Monotonicity, 8-Head Survival, Streaming & Cold-Skip DDP Safety
# ===========================================================================

def test_geo_4d_budget_monotonicity_beta_storage_alias_8head_survival_and_ddp_cold_skip():
    """Verify parameter-free geometric L1/L2 cohesion + GaussMax + VOI:
    1) beta_storage backward-compat alias & beta_cold priority;
    2) Strict 4-axis monotonicity & orthogonality across beta_compute / beta_cold / beta_hot / beta_bw;
    3) Zero 1/8 head collapse on H=8 (all 8 heads stay alive via per-head sigma_k normalization);
    4) Unified train+eval cold skip (want_fetch all-False skips cold L1/L0 cleanly with 0 unused params for DDP);
    5) DDP safety under enable_adaptive_l2_pages=False (per-forward override & config flag)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(8040)
    dev = torch.device("cuda")
    B, T = 2, 128
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512,
        l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8, l2_top_pages=2,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.0, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()

    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[:, 64:] = 1

    # Warm up causal EMA stats (k_var_ema + LoopGate z_var_ema) for 3 steps so sigma_k reflects live keys
    model.train()
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        _, lw = model(idx, tgt, doc_id=doc_id, record_stats=True)
        lw.backward()
        model.post_step(reduce_fn=None, lr_mult=1.0)

    with torch.no_grad():
        model.b_ctrl_loop.fill_(0.0)
        model.tau_cold.fill_(0.90)
        model.tau_hot.fill_(0.85)
        model.tau_bw.fill_(-1.5)

    # 1. beta_storage backward-compat alias: beta_storage=0.4 == beta_cold=0.4; beta_cold takes priority if both passed
    model.eval()
    with torch.no_grad():
        l_cold, _ = model(idx, doc_id=doc_id, beta_cold=0.4, record_stats=False)
        l_alias, _ = model(idx, doc_id=doc_id, beta_storage=0.4, record_stats=False)
        assert (l_cold - l_alias).abs().max().item() == 0.0, "beta_storage alias diverged from beta_cold"

        l_prio, _ = model(idx, doc_id=doc_id, beta_cold=0.4, beta_storage=2.0, record_stats=False)
        assert (l_prio - l_cold).abs().max().item() == 0.0, "beta_cold must take priority over beta_storage"

        l_def, _ = model(idx, doc_id=doc_id, record_stats=False)
        l_one, _ = model(idx, doc_id=doc_id, beta_cold=1.0, beta_hot=1.0, record_stats=False)
        assert (l_def - l_one).abs().max().item() == 0.0

        # 2. Orthogonal 4-axis monotonicity across (beta_compute, beta_cold, beta_hot, beta_bw)
        # (a) beta_compute -> strictly lowers depth_mean
        depths = []
        for bc in (0.2, 1.0, 5.0):
            model.last_probes = {}
            model(idx, doc_id=doc_id, beta_compute=bc, record_stats=True)
            depths.append(float(model.last_probes["depth_mean"].item()))
        assert depths[0] > depths[1] > depths[2], f"beta_compute not strictly monotone: {depths}"

        # (b) beta_cold -> strictly lowers slot_rate
        srates_c = []
        for bcold in (0.25, 1.0, 3.0):
            model.last_probes = {}
            model(idx, doc_id=doc_id, beta_cold=bcold, record_stats=True)
            srates_c.append(float(model.last_probes["slot_rate"].item()))
        assert srates_c[0] > srates_c[1] > srates_c[2], f"beta_cold not strictly monotone: {srates_c}"

        # (c) beta_hot -> strictly lowers page_rate & hot_pages_per_tok with 0 drift on slot_rate
        prates = []
        hp_tok = []
        srates_h = []
        for bh in (0.2, 1.0, 4.0):
            model.last_probes = {}
            model(idx, doc_id=doc_id, beta_cold=0.5, beta_hot=bh, record_stats=True)
            prates.append(float(model.last_probes["page_rate"].item()))
            hp_tok.append(float(model.last_probes["hot_pages_per_tok"].item()))
            srates_h.append(float(model.last_probes["slot_rate"].item()))
        assert prates[0] > prates[1] > prates[2], f"beta_hot did not strictly separate page_rate: {prates}"
        assert hp_tok[0] > hp_tok[1] > hp_tok[2], f"beta_hot did not strictly separate hot_pages_per_tok: {hp_tok}"
        assert abs(srates_h[0] - srates_h[2]) < 1e-6, f"beta_hot leaked into L1 slot_rate: {srates_h}"

        # (d) beta_bw -> strictly lowers fetch_rate & bw_slots_per_tok with 0 drift on slot_rate & page_rate
        # Pick tau_bw centered around the live VOI score distribution so beta_bw spans partial fetch cleanly
        model.tau_bw.fill_(-1.0)
        frates = []
        bw_tok = []
        srates_b = []
        prates_b = []
        for bb in (0.1, 1.0, 10.0):
            model.last_probes = {}
            model(idx, doc_id=doc_id, beta_cold=0.5, beta_hot=0.5, beta_bw=bb, record_stats=True)
            frates.append(float(model.last_probes["fetch_rate"].item()))
            bw_tok.append(float(model.last_probes["bw_slots_per_tok"].item()))
            srates_b.append(float(model.last_probes["slot_rate"].item()))
            prates_b.append(float(model.last_probes["page_rate"].item()))
        assert frates[0] > frates[1] > frates[2], f"beta_bw did not strictly separate fetch_rate: {frates}"
        assert bw_tok[0] > bw_tok[1] > bw_tok[2], f"beta_bw did not strictly separate bw_slots_per_tok: {bw_tok}"
        assert abs(srates_b[0] - srates_b[2]) < 1e-6, f"beta_bw leaked into L1 slot_rate: {srates_b}"
        assert abs(prates_b[0] - prates_b[2]) < 1e-6, f"beta_bw leaked into L2 page_rate: {prates_b}"

    # 3. 8-Head Zero-Collapse Survival Test (H=8, n_embd=512 -> all 8 heads stay alive via per-head sigma_k!)
    mc8 = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
    )
    mc8.n_embd = 512
    mc8.n_head = 8
    mc8.n_head_kv = 8
    model8 = build_loop_omni_v4_model(mc8, compute_dtype=torch.bfloat16).to(dev)
    model8.init_weights()
    # (a) Standard init: all 8 heads non-collapsed at step 0 and balanced under 1st-order tau_cold control
    model8.eval()
    with torch.no_grad():
        model8.last_probes = {}
        model8(idx, doc_id=doc_id, record_stats=True)
    assert float(model8.last_probes["slot_min_head_rate"].item()) > 0.0
    assert float(model8.last_probes["slot_max_head_rate"].item()) < 0.99
    model8.train()
    for _ in range(15):
        model8.zero_grad(set_to_none=True)
        _, _ = model8(idx, tgt, doc_id=doc_id, loop_steps=1, record_stats=True)
        model8.post_step(reduce_fn=None, lr_mult=1.0)
    model8.eval()
    with torch.no_grad():
        model8.last_probes = {}
        model8(idx, doc_id=doc_id, record_stats=True)
    assert float(model8.last_probes["slot_min_head_rate"].item()) > 0.02
    assert float(model8.last_probes["slot_max_head_rate"].item()) < 0.99
    assert 0.04 < float(model8.last_probes["slot_rate"].item()) < 0.35

    # (b) Deliberately scale k_norm weight 4x asymmetrically across the 8 heads (0.5x..2.0x -> 16x variance gap)
    #     and let causal EMA k_var_ema + 1st-order tau_cold settle -> per-head sigma_k tracks the 4x scale gap
    #     so ALL 8 heads stay alive (zero 1/8 head collapse)!
    with torch.no_grad():
        scales8 = torch.linspace(0.5, 2.0, 8, device=dev)
        for sm in model8._slot_modules:
            sm.k_norm.weight.copy_((scales8 - 1.0).view(8, 1).expand(8, 64).reshape(-1))
    model8.train()
    for _ in range(80):
        model8.zero_grad(set_to_none=True)
        _, _ = model8(idx, tgt, doc_id=doc_id, loop_steps=1, record_stats=True)
        model8.post_step(reduce_fn=None, lr_mult=1.0)
    model8.eval()
    with torch.no_grad():
        model8.last_probes = {}
        model8(idx, doc_id=doc_id, record_stats=True)
    min_hr = float(model8.last_probes["slot_min_head_rate"].item())
    max_hr = float(model8.last_probes["slot_max_head_rate"].item())
    sk_l2 = model8._slot_modules[0].sigma_k()
    assert float((sk_l2[-1] / sk_l2[0]).item()) > 3.0, f"Per-head sigma_k failed to track 4x scale gap: {sk_l2.tolist()}"
    assert min_hr > 0.0, f"Head collapse detected on H=8 geometric L1 under 4x scale asymmetry: min={min_hr:.4f}, max={max_hr:.4f}"
    assert max_hr < 0.99, f"Head saturation detected on H=8 geometric L1: min={min_hr:.4f}, max={max_hr:.4f}"

    # 4. Unified train+eval cold skip + DDP find_unused_parameters=False safety when want_fetch is 100% False!
    model.train()
    with torch.no_grad():
        model.tau_bw.fill_(20.0)  # strictly above any VOI score -> want_fetch all-False -> 100% cold skip!
    model.zero_grad(set_to_none=True)
    _, loss_skip = model(idx, tgt, doc_id=doc_id, loop_steps=2, record_stats=True)
    assert torch.isfinite(loss_skip).item()
    assert model.last_probes["fetch_rate"].item() == 0.0
    assert model.last_probes["bw_slots_per_tok"].item() == 0.0
    loss_skip.backward()
    missing_skip = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_skip, f"100% cold skip during training left unused trainable params (DDP unsafe): {missing_skip}"

    # 5. DDP safety when enable_adaptive_l2_pages=False (per-forward override & config flag)
    with torch.no_grad():
        model.tau_bw.fill_(-3.5)
    model.zero_grad(set_to_none=True)
    _, loss_ov = model(idx, tgt, doc_id=doc_id, enable_adaptive_l2_pages=False, record_stats=False)
    loss_ov.backward()
    missing_ov = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_ov, f"Per-forward enable_adaptive_l2_pages=False left unused params: {missing_ov}"

    model.set_stage_flags(enable_adaptive_l2_pages=False)
    model.zero_grad(set_to_none=True)
    _, loss_off = model(idx, tgt, doc_id=doc_id, record_stats=True)
    loss_off.backward()
    missing_off = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_off, f"Config enable_adaptive_l2_pages=False left unused params: {missing_off}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_plan_a_adaptive_l2_streaming_step_decode_strict_equivalence(dtype: torch.dtype):
    """Verify prefill(T-6) + 6x step_decode strictly matches parallel forward under adaptive geometric L1/L2
    + GaussMax + VOI with dynamic page splits, page_min_slots/page_max_slots hits, doc boundaries, and beta/offsets."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(8041 + (1 if dtype == torch.bfloat16 else 0))
    dev = torch.device("cuda")
    B, T = 2, 96
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512,
        l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=6, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.0, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=dtype).to(dev)
    model.init_weights()
    model.eval()
    with torch.no_grad():
        model.tau_cold.fill_(0.65)  # dense L1 slots -> both dynamic geometric L2 splits AND max_slots=6 cap hits!
        model.tau_hot.fill_(0.95)
        model.tau_bw.fill_(-3.5)

    idx = torch.randint(1, 512, (B, T), device=dev)
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[:, 44:] = 1
    doc_id[1, T - 3:] = 2  # mid-decode doc boundary triggers _flush_doc_boundary with adaptive geometric L2!

    split = T - 6
    with torch.no_grad():
        for kw in (
            {"beta_hot": 0.4, "beta_cold": 0.8},
            {"beta_hot": 0.5, "beta_bw": 2.0},
            {"beta_hot": 2.0, "page_bias_offset": 0.35},
        ):
            loop_kw = {"loop_steps": 2} if dtype == torch.bfloat16 else {}
            l_full, _ = model(idx, doc_id=doc_id, **loop_kw, **kw)
            l_pre, st = model.prefill(idx[:, :split], doc_id=doc_id[:, :split], **loop_kw, **kw)
            assert len(st.pyramid) == 1 and st.pyramid[0].adaptive_pages is True
            # Verify adaptive pages actually formed with non-trivial variable counts (including >1 page)
            n_pages_l2 = sum(len(st.pyramid[0].heads[b][h].page_slot_cnt) for b in range(B) for h in range(mc.n_head))
            assert n_pages_l2 >= 4, f"Too few adaptive L2 pages formed during prefill: {n_pages_l2}"
            outs = [l_pre]
            for t in range(split, T):
                lt, st = model.step_decode(idx[:, t : t + 1], st, doc_id=doc_id[:, t : t + 1], **loop_kw, **kw)
                outs.append(lt)
            l_stream = torch.cat(outs, dim=1)
            diff = (l_stream.float() - l_full.float()).abs()
            if dtype == torch.float32:
                assert diff.max().item() < 1e-4, f"FP32 adaptive L2 streaming max_err={diff.max().item()} ({kw})"
            else:
                assert diff.max().item() < 0.08, f"BF16 adaptive L2 streaming max_err={diff.max().item()} ({kw})"
                assert diff.mean().item() < 0.01, f"BF16 adaptive L2 streaming mean_err={diff.mean().item()} ({kw})"


# ===========================================================================
# 7. Phase-2 Core Audit Regressions (P0-1, P0-2, P0-4, P0-5, P0-6, P1-1, P1-4)
# ===========================================================================

def test_p0_6_beta_validation_rejects_nonpositive_nan_inf():
    """Verify forward/prefill/step_decode strictly reject <=0, NaN, and Inf for all 4D budget betas."""
    from src.loop_omni_v4 import DEFAULT_LOOP_OMNI_V4_PARAMS, LoopOmniV4Config, build_loop_omni_v4_model

    assert DEFAULT_LOOP_OMNI_V4_PARAMS["l2_page_min_slots"] == 4
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["l2_page_max_slots"] == 32
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["page_rand_open_prob"] == pytest.approx(0.005)
    assert LoopOmniV4Config(sequence_len=32, vocab_size=256, n_embd=128, n_head=2, head_dim=64).l2_page_min_slots == 4
    assert LoopOmniV4Config(sequence_len=32, vocab_size=256, n_embd=128, n_head=2, head_dim=64).l2_page_max_slots == 32

    torch.manual_seed(9001)
    mc = _small_v4_model_cfg(seq_len=16, vocab_size=256)
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32)
    model.eval()
    idx = torch.randint(1, 256, (1, 8))
    _, st = model.prefill(idx[:, :4])

    bad_vals = (0.0, -0.5, float("nan"), float("inf"), float("-inf"))
    beta_keys = ("beta_compute", "beta_cold", "beta_storage", "beta_hot", "beta_bw")
    for key in beta_keys:
        for bv in bad_vals:
            with pytest.raises(ValueError, match=key):
                model(idx, **{key: bv})
            with pytest.raises(ValueError, match=key):
                model.prefill(idx[:, :4], **{key: bv})
            with pytest.raises(ValueError, match=key):
                model.step_decode(idx[:, 4:5], st, **{key: bv})


def test_p0_4_sleep_v4_ignore_index_neg100_safe_and_jvp_exact():
    """Verify sleep_consolidate_step, sleep_meta_backward & phase3_meta_sleep_step handle ignore_index=-100 cleanly."""
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9002)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc = _small_v4_model_cfg(
        seq_len=16, vocab_size=256, enable_sleep=True, enable_multimodal=False,
        l2_page_size=4, l2_top_pages=2, loop_max_steps=3, loop_warmup_depth=2.5, loop_target_depth=2.0,
        loop_explore_prob=0.0, slot_rand_open_prob=0.0, page_rand_open_prob=0.0, bw_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    with torch.no_grad():
        torch.nn.init.normal_(model.sleep_w_teach.weight, std=0.05)

    B, T = 2, 16
    x1 = torch.randint(1, 256, (B, T), device=dev)
    y1 = torch.randint(1, 256, (B, T), device=dev)
    y1[:, :8] = -100  # vision/audio/padding ignored targets
    x2 = torch.randint(1, 256, (B, T), device=dev)
    y2 = torch.randint(1, 256, (B, T), device=dev)
    y2[:, :4] = -100
    x_anc = torch.randint(1, 256, (1, 8), device=dev)

    # 1. Mixed -100 batch end-to-end phase3_meta_sleep_step
    model.train()
    model.zero_grad(set_to_none=True)
    res = model.phase3_meta_sleep_step(
        x1, y1, x2, y2, x_anchor=x_anc, beta_sleep=0.2, max_sleep_steps=2,
        include_sleep_budget=False,
    )
    assert torch.isfinite(res["loss1"]).item() and torch.isfinite(res["loss2"]).item()
    for n, d_t in res["sleep_delta"].items():
        assert torch.isfinite(d_t).all().item(), f"Non-finite sleep_delta[{n}] with -100 targets"
    for pname, p in (
        ("sleep_w_obs.weight", model.sleep_w_obs.weight),
        ("sleep_w_distill.weight", model.sleep_w_distill.weight),
        ("sleep_w_teach.weight", model.sleep_w_teach.weight),
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all().item(), f"Invalid grad on {pname}"

    # 2. All -100 targets in y1: must NOT crash and must keep exact zero-obs / pure-distill JVP parity
    y1_all_ign = torch.full((B, T), -100, dtype=torch.long, device=dev)
    delta0 = model.zero_sleep_delta(device=dev, dtype=torch.float32)
    nd_ign, _, cache_ign = model.sleep_consolidate_step(
        x1, y1_all_ign, delta0, beta_sleep=0.2, max_sleep_steps=2, record_jvp_masks=True,
    )
    for d_t in nd_ign.values():
        assert torch.isfinite(d_t).all().item()
    u_map = {n: torch.randn_like(d_t, dtype=torch.float32) * 0.05 for n, d_t in nd_ign.items()}
    model.zero_grad(set_to_none=True)
    model.sleep_meta_backward(
        x1, y1_all_ign, u_map, cache_ign, beta_sleep=0.2, max_sleep_steps=2,
        jvp_eps=1e-3, include_sleep_budget=False,
    )
    assert model.sleep_w_obs.weight.grad is not None and torch.isfinite(model.sleep_w_obs.weight.grad).all().item()
    assert model.sleep_w_distill.weight.grad is not None and torch.isfinite(model.sleep_w_distill.weight.grad).all().item()

    # 3. Analytic JVP gradient wrt sleep_w_obs matches finite-difference under mixed -100 targets
    nd_m, _, cache_m = model.sleep_consolidate_step(
        x1, y1, delta0, beta_sleep=0.2, max_sleep_steps=2, record_jvp_masks=True,
    )
    u_m = {n: torch.randn_like(d_t, dtype=torch.float32) * 0.05 for n, d_t in nd_m.items()}
    model.zero_grad(set_to_none=True)
    model.sleep_meta_backward(
        x1, y1, u_m, cache_m, beta_sleep=0.2, max_sleep_steps=2,
        jvp_eps=1e-3, include_sleep_budget=False,
    )
    g_obs_b = float(model.sleep_w_obs.bias.grad.item())
    eps_fd = 1e-3

    def _eval_obj() -> float:
        d_cur, _, _ = model.sleep_consolidate_step(
            x1, y1, delta0, beta_sleep=0.2, max_sleep_steps=2, record_jvp_masks=False,
        )
        return sum(float((u_m[n] * d_cur[n].float()).sum().item()) for n in u_m)

    with torch.no_grad():
        orig_b = model.sleep_w_obs.bias.detach().clone()
        model.sleep_w_obs.bias.copy_(orig_b + eps_fd)
        f_p = _eval_obj()
        model.sleep_w_obs.bias.copy_(orig_b - eps_fd)
        f_m = _eval_obj()
        model.sleep_w_obs.bias.copy_(orig_b)
    fd_obs_b = (f_p - f_m) / (2.0 * eps_fd)
    assert abs(g_obs_b - fd_obs_b) <= 0.15 * max(abs(fd_obs_b), 1e-3) + 1e-4, (
        f"Mixed -100 sleep_w_obs JVP mismatch: analytic={g_obs_b:.6f}, fd={fd_obs_b:.6f}"
    )


def test_p0_5_sleep_v4_jvp_exception_rollback_restores_weights_and_dtype(monkeypatch):
    """Verify sleep_meta_backward restores 100% of waking weights, compute_dtype, and train mode on JVP OOM/error."""
    import src.sleep_v4 as sleep_mod
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9003)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_dt = torch.bfloat16 if dev.type == "cuda" else torch.float16
    mc = _small_v4_model_cfg(
        seq_len=16, vocab_size=256, enable_sleep=True, enable_multimodal=False,
        l2_page_size=4, l2_top_pages=2, loop_max_steps=2, loop_warmup_depth=1.5, loop_target_depth=1.5,
        loop_explore_prob=0.0, slot_rand_open_prob=0.0, page_rand_open_prob=0.0, bw_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=orig_dt).to(dev)
    model.init_weights()
    model.train()

    x1 = torch.randint(1, 256, (1, 16), device=dev)
    y1 = torch.randint(1, 256, (1, 16), device=dev)
    delta0 = {
        n: torch.randn_like(v, dtype=torch.float32) * 0.01
        for n, v in model.zero_sleep_delta(device=dev, dtype=torch.float32).items()
    }
    nd, _, cache = model.sleep_consolidate_step(
        x1, y1, delta0, beta_sleep=0.2, max_sleep_steps=2, record_jvp_masks=True,
    )
    u_map = {n: torch.randn_like(d_t, dtype=torch.float32) * 0.1 for n, d_t in nd.items()}
    waking_snap = {n: model.get_parameter(n).detach().clone() for n in cache["waking_names"]}

    orig_fwd = sleep_mod.forward_waking_hidden_v4
    for fail_on_call in (1, 2):
        call_cnt = [0]

        def _failing_fwd(*args, **kwargs):
            call_cnt[0] += 1
            if call_cnt[0] == fail_on_call:
                raise RuntimeError(f"simulated JVP OOM at probe {fail_on_call}")
            return orig_fwd(*args, **kwargs)

        monkeypatch.setattr(sleep_mod, "forward_waking_hidden_v4", _failing_fwd)
        model.compute_dtype = orig_dt
        model.train()
        with pytest.raises(RuntimeError, match="simulated JVP OOM"):
            model.sleep_meta_backward(
                x1, y1, u_map, cache, beta_sleep=0.2, max_sleep_steps=2,
                jvp_eps=1e-3, include_sleep_budget=False,
            )
        assert model.compute_dtype == orig_dt, f"compute_dtype not restored after probe-{fail_on_call} error"
        assert model.training is True, f"training mode not restored after probe-{fail_on_call} error"
        for n, orig_w in waking_snap.items():
            cur_w = model.get_parameter(n).detach()
            diff = (cur_w - orig_w).abs().max().item()
            assert diff < 1e-6, f"Waking param {n} drifted by {diff} after probe-{fail_on_call} error"


def test_p1_1_and_p1_4_slotgate_eval_fallback_and_step_decode_dynamic_r_max():
    """Verify P1-1 (SlotGate eval fallback counts pure nonforced policy rate) and P1-4 (step_decode grows state.r_max)."""
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9004)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc = _small_v4_model_cfg(
        seq_len=32, vocab_size=256, l2_page_size=4, l2_top_pages=2,
        loop_max_steps=2, loop_steps=2, loop_warmup_depth=1.5, loop_target_depth=1.5,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.0, slot_rand_open_prob=0.0, page_rand_open_prob=0.0, bw_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()

    # P1-1: Force VOI cold fetch OFF (aux == {} in eval) and geometric L1 seal OFF (tau_cold huge)
    with torch.no_grad():
        model.tau_bw.fill_(20.0)
        model.tau_cold.fill_(20.0)
    idx = torch.randint(1, 256, (2, 24), device=dev)
    doc = torch.zeros((2, 24), dtype=torch.int32, device=dev)
    doc[:, 12:] = 1
    with torch.no_grad():
        model.last_probes = {}
        _, _ = model(idx, doc_id=doc, loop_steps=1, record_stats=True)
    # Must report pure nonforced policy rate == 0.0 (NOT forced_open rate 2/24 = 0.0833!)
    assert model.last_probes["slot_rate"].item() == 0.0
    assert model.last_probes["slot_max_head_rate"].item() == 0.0

    # P1-4: prefill with state.r_max=2, then step_decode with explicit loop_steps=5 (> state.r_max)
    with torch.no_grad():
        model.b_ctrl_loop.fill_(6.0)
        model.tau_cold.fill_(0.8)
        model.tau_hot.fill_(0.9)
        model.tau_bw.fill_(-3.5)
        logits_full, _ = model(idx[:, :12], doc_id=doc[:, :12], loop_steps=5, record_stats=False)
        l_pre, st = model.prefill(idx[:, :10], doc_id=doc[:, :10], loop_steps=2)
        assert st.r_max == 2
        assert len(st.pyramid) == 1
        assert len(st.kda_states) == 4 + 3 * 2
        # Step with loop_steps=5 must dynamically grow state.r_max to 5 without IndexError
        l_step1, st = model.step_decode(idx[:, 10:11], st, doc_id=doc[:, 10:11], loop_steps=5)
        l_step2, st = model.step_decode(idx[:, 11:12], st, doc_id=doc[:, 11:12], loop_steps=5)
        assert st.r_max == 5
        assert len(st.kda_states) == 4 + 3 * 5
        assert len(st.dwconv_buf) == 4 + 3 * 5
        assert len(st.last_active_pos) == 5
        assert torch.isfinite(l_step1).all().item() and torch.isfinite(l_step2).all().item()

        # Exact parity check when both prefill and step_decode use the expanded loop_steps=5
        l_pre5, st5 = model.prefill(idx[:, :10], doc_id=doc[:, :10], loop_steps=5)
        assert st5.r_max == 5
        s1, st5 = model.step_decode(idx[:, 10:11], st5, doc_id=doc[:, 10:11], loop_steps=5)
        s2, st5 = model.step_decode(idx[:, 11:12], st5, doc_id=doc[:, 11:12], loop_steps=5)
        l_stream5 = torch.cat([l_pre5, s1, s2], dim=1)
        assert (l_stream5 - logits_full).abs().max().item() < 1e-4


# ===========================================================================
# 8. Core Control Upgrade: Causal EMA Spherical LoopGate, 1st-Order Newton + KKT, ckpt Parity
# ===========================================================================

def test_spherical_loop_gate_width_invariance_100x_scale_and_zero_saturation():
    """Verify causal EMA standardized spherical LoopGate:
    1) Width invariance across d=128, 256, 512 (z_std keeps O(1) std, zero 1/sqrt(d) collapse);
    2) Exact weight-norm invariance when w_loop.weight is scaled 100x;
    3) Low/zero tanh saturation and finite non-zero gradients on w_loop.weight & w_loop_meta at 100x."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9101)
    dev = torch.device("cuda")
    B, T = 2, 64
    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)

    # 1. Cross-width invariance: d = 128, 256, 512 all converge to O(1) z0/zr std & non-degenerate LoopGate spread
    z0_stds: list[float] = []
    zr_stds: list[float] = []
    for d_w in (128, 256, 512):
        mc_w = _small_v4_model_cfg(
            seq_len=T, vocab_size=512, l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8,
            enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True, loop_explore_prob=0.0,
        )
        mc_w.n_embd = d_w
        mc_w.n_head = d_w // 64
        mc_w.n_head_kv = d_w // 64
        m_w = build_loop_omni_v4_model(mc_w, compute_dtype=torch.float32).to(dev)
        m_w.init_weights()
        m_w.train()
        for _ in range(15):
            m_w.zero_grad(set_to_none=True)
            _, lw = m_w(idx, tgt, loop_steps=2, record_stats=True)
            lw.backward()
            m_w.post_step(reduce_fn=None, lr_mult=1.0)
        z0_std_w = math.sqrt(max(float(m_w.loop_z0_var_ema.item()), 1e-8))
        zr_std_w = math.sqrt(max(float(m_w.loop_zr_var_ema.item()), 1e-8))
        z0_stds.append(z0_std_w)
        zr_stds.append(zr_std_w)
        assert 0.3 <= z0_std_w <= 4.0, f"LoopGate z0_std collapsed or exploded at d={d_w}: {z0_std_w}"
        assert 0.3 <= zr_std_w <= 5.0, f"LoopGate zr_std collapsed or exploded at d={d_w}: {zr_std_w}"
        assert m_w.last_probes["loop_gate_tanh_saturation_frac"].item() < 0.05

    # Ratio of z0/zr std between d=128 and d=512 must stay O(1) (naive unscaled cosine would shrink by 2x+)
    assert max(z0_stds) / min(z0_stds) < 2.2, f"LoopGate z0_std not width-invariant across d=128..512: {z0_stds}"
    assert max(zr_stds) / min(zr_stds) < 2.2, f"LoopGate zr_std not width-invariant across d=128..512: {zr_stds}"

    # 2. Exact 100x weight-scale invariance & live non-zero grads on LoopGate
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True, loop_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    model.eval()
    with torch.no_grad():
        logits_1x, _ = model(idx, loop_steps=3, record_stats=False)
        model.w_loop.weight.mul_(100.0)
        logits_100x, _ = model(idx, loop_steps=3, record_stats=False)
    assert (logits_100x - logits_1x).abs().max().item() < 1e-5, "Spherical LoopGate not scale-invariant at 100x"

    model.train()
    model.zero_grad(set_to_none=True)
    _, loss = model(idx, tgt, loop_steps=2, record_stats=True)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert model.last_probes["loop_gate_tanh_saturation_frac"].item() < 0.05
    assert model.last_probes["slot_gate_tanh_saturation_frac"].item() == 0.0
    assert model.last_probes["page_gate_tanh_saturation_frac"].item() == 0.0
    assert model.last_probes["fetch_gate_tanh_saturation_frac"].item() == 0.0
    for pname, param in (
        ("w_loop.weight", model.w_loop.weight),
        ("w_loop_meta", model.w_loop_meta),
        ("raw_alpha_loop", model.raw_alpha_loop),
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all().item(), f"Invalid grad on {pname}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad on {pname} at 100x weight scale"


def test_first_order_newton_b_ctrl_kkt_isolation_and_lr_mult_invariance():
    """Verify:
    1) Exact 200M _budget_targets() values;
    2) 1st-order Newton b_ctrl_loop + 1st-order tau_{cold,hot,bw} strictly monotone zero-oscillation updates;
    3) Exact decoupling from lr_mult (lr_mult=0.01 vs 1.0 yields bit-identical updates — zero cooldown drift!);
    4) Pure CE backward hook isolation for envelope KKT lambda_loop (varying lambda_loop does NOT contaminate _step_loop_g_ce_sum!);
    5) reset_dual_step_counters() clears ALL new step buffers & post_step packs all counters into 1 fused DDP reduce."""
    _require_cuda()
    from src.loop_omni_v4 import LoopOmniV4Config, LoopOmniV4Model, build_loop_omni_v4_model

    # 1. Exact 200M steady-state physical targets from _budget_targets()
    cfg_200m = LoopOmniV4Config(
        sequence_len=4096, vocab_size=512, n_embd=512, n_head=8, head_dim=64,
        l2_page_size=16, l2_page_min_slots=4, l2_page_max_slots=32, l2_top_pages=4,
        d_raw=128, max_raw_tokens=96, raw_local_window=32,
        loop_target_depth=2.5, slot_target_rate=0.125, page_target_rate=0.0625, bw_target_rate=0.15,
    )
    m200 = LoopOmniV4Model(cfg_200m, compute_dtype=torch.float32)
    with torch.no_grad():
        m200._opt_step.fill_(10000)
    t_comp, t_cold, t_hot, t_bw = m200._budget_targets()
    assert t_comp.item() == pytest.approx(2.5, rel=1e-6)
    assert t_cold.item() == pytest.approx(0.125, rel=1e-6)
    assert t_hot.item() == pytest.approx(0.0078125, rel=1e-6)
    assert t_bw.item() == pytest.approx(25.5, rel=1e-6)

    # 2. Monotonic zero-oscillation 1st-order Newton & geometric updates + exact lr_mult=0.01 invariance
    mc = _small_v4_model_cfg(
        seq_len=32, vocab_size=256,
        loop_warmup_steps=0, slot_warmup_steps=0, page_warmup_steps=0, bw_warmup_steps=0,
    )
    m_hi = build_loop_omni_v4_model(mc, compute_dtype=torch.float32)
    m_lo = build_loop_omni_v4_model(mc, compute_dtype=torch.float32)
    m_lo.load_state_dict(m_hi.state_dict())

    def _inject_over_budget(m: LoopOmniV4Model, mult: float) -> None:
        with torch.no_grad():
            T_c, T_s, T_h, T_b = m._budget_targets()
            m._step_loop_tok_cnt[0].fill_(100.0)
            m._step_loop_depth_sum[0].fill_(100.0 * mult * T_c.item())
            m._step_loop_gc_num.fill_(40.0)
            m._step_loop_gc_den.fill_(100.0)
            m._step_loop_gc_w_sum.fill_(0.40)
            m._step_loop_g_ce_sum.fill_(0.12)
            for sm in m._slot_modules:
                sm._step_nonforced_cnt.fill_(100.0)
                sm._step_nonforced_hard.fill_(100.0 * mult * T_s.item())
                sm._step_page_tok_cnt.fill_(400.0)
                sm._step_page_nonforced_hard.fill_(400.0 * mult * T_h.item())
                sm._step_bw_tok_cnt.fill_(400.0)
                sm._step_bw_slots_sum.fill_(400.0 * mult * T_b.item())

    # Over-budget (1.5x): b_ctrl_loop decreases monotonically; tau_cold, tau_hot, tau_bw increase monotonically;
    # and lr_mult=0.01 MUST produce bit-identical updates to lr_mult=1.0!
    b_hist, tc_hist, th_hist, tb_hist = [], [], [], []
    for _ in range(8):
        _inject_over_budget(m_hi, 1.5)
        _inject_over_budget(m_lo, 1.5)
        m_hi.update_dual_lambdas(lr_mult=1.0)
        m_lo.update_dual_lambdas(lr_mult=0.01)
        assert m_lo.b_ctrl_loop.item() == pytest.approx(m_hi.b_ctrl_loop.item(), abs=1e-7)
        assert m_lo.tau_cold.item() == pytest.approx(m_hi.tau_cold.item(), abs=1e-7)
        assert m_lo.tau_hot.item() == pytest.approx(m_hi.tau_hot.item(), abs=1e-7)
        assert m_lo.tau_bw.item() == pytest.approx(m_hi.tau_bw.item(), abs=1e-7)
        assert m_lo.lambda_loop.item() == pytest.approx(m_hi.lambda_loop.item(), abs=1e-7)
        b_hist.append(m_hi.b_ctrl_loop.item())
        tc_hist.append(m_hi.tau_cold.item())
        th_hist.append(m_hi.tau_hot.item())
        tb_hist.append(m_hi.tau_bw.item())

    assert all(b_hist[i + 1] < b_hist[i] for i in range(len(b_hist) - 1)), f"b_ctrl_loop oscillated: {b_hist}"
    assert all(tc_hist[i + 1] > tc_hist[i] for i in range(len(tc_hist) - 1)), f"tau_cold oscillated: {tc_hist}"
    assert all(th_hist[i + 1] > th_hist[i] for i in range(len(th_hist) - 1)), f"tau_hot oscillated: {th_hist}"
    assert all(tb_hist[i + 1] > tb_hist[i] for i in range(len(tb_hist) - 1)), f"tau_bw oscillated: {tb_hist}"

    # Verify Ratio-of-EMAs KKT shadow price converges toward g_ce / g_c = 0.12 / 0.40 = 0.30
    for _ in range(40):
        _inject_over_budget(m_hi, 1.0)
        m_hi.update_dual_lambdas(lr_mult=0.01)
    assert m_hi.lambda_loop.item() == pytest.approx(0.30, abs=0.01)

    # Under-budget (0.5x): reverses cleanly without oscillation
    b_prev, tc_prev, th_prev, tb_prev = m_hi.b_ctrl_loop.item(), m_hi.tau_cold.item(), m_hi.tau_hot.item(), m_hi.tau_bw.item()
    _inject_over_budget(m_hi, 0.5)
    m_hi.update_dual_lambdas(lr_mult=0.01)
    assert m_hi.b_ctrl_loop.item() > b_prev
    assert m_hi.tau_cold.item() < tc_prev
    assert m_hi.tau_hot.item() < th_prev
    assert m_hi.tau_bw.item() < tb_prev

    # 3. Pure CE Hook Isolation on live CUDA model: varying lambda_loop (0.0 vs 1.5) MUST NOT contaminate _step_loop_g_ce_sum!
    dev = torch.device("cuda")
    mc_g = _small_v4_model_cfg(
        seq_len=64, vocab_size=256, l2_page_size=4, l2_page_min_slots=2,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True, loop_explore_prob=0.05, raw_drop_prob=0.0,
    )
    mg = build_loop_omni_v4_model(mc_g, compute_dtype=torch.float32).to(dev)
    mg.init_weights()
    mg.train()
    idx_g = torch.randint(1, 256, (2, 64), device=dev)
    tgt_g = torch.randint(1, 256, (2, 64), device=dev)

    g_ce_vals = []
    for lam_v in (0.0, 1.5):
        torch.manual_seed(9191)
        with torch.no_grad():
            mg.lambda_loop.fill_(lam_v)
        mg.reset_dual_step_counters()
        mg.zero_grad(set_to_none=True)
        _, lg = mg(idx_g, tgt_g, record_stats=True)
        lg.backward()
        g_ce_vals.append(float(mg._step_loop_g_ce_sum.item()))
    assert abs(g_ce_vals[0]) > 1e-6, f"Pure CE hook captured zero gradient: {g_ce_vals}"
    assert abs(g_ce_vals[0] - g_ce_vals[1]) < 1e-6, (
        f"Envelope KKT pure-CE hook contaminated by loop_budget_acc: lam=0 -> {g_ce_vals[0]}, lam=1.5 -> {g_ce_vals[1]}"
    )

    # 4. reset_dual_step_counters() clears ALL LoopGate & SlotPyramid buffers, and post_step packs all in 1 reduce_fn call
    with torch.no_grad():
        mg._step_loop_depth_sum.fill_(5.0)
        mg._step_loop_tok_cnt.fill_(2.0)
        mg._step_loop_h_sum.fill_(1.0)
        mg._step_loop_h_cnt.fill_(1.0)
        mg._step_loop_dh_sum.fill_(1.0)
        mg._step_loop_rel_sum.fill_(1.0)
        mg._step_loop_z0_sum.fill_(1.0)
        mg._step_loop_z0_sq_sum.fill_(1.0)
        mg._step_loop_z0_cnt.fill_(1.0)
        mg._step_loop_zr_sum.fill_(1.0)
        mg._step_loop_zr_sq_sum.fill_(1.0)
        mg._step_loop_zr_cnt.fill_(1.0)
        mg._step_loop_g_ce_sum.fill_(1.0)
        mg._step_loop_gc_w_sum.fill_(1.0)
        mg._step_loop_gc_num.fill_(1.0)
        mg._step_loop_gc_den.fill_(1.0)
        for sm in mg._slot_modules:
            sm._step_k_step_sq_sum.fill_(1.0)
            sm._step_k_step_cnt.fill_(1.0)
            sm._step_slot_step_sq_sum.fill_(1.0)
            sm._step_slot_step_cnt.fill_(1.0)
            sm._step_nonforced_cnt.fill_(3.0)
            sm._step_nonforced_hard.fill_(1.0)
            sm._step_page_nonforced_cnt.fill_(4.0)
            sm._step_page_nonforced_hard.fill_(2.0)
            sm._step_page_tok_cnt.fill_(16.0)
            sm._step_fetch_cnt.fill_(8.0)
            sm._step_fetch_hard.fill_(3.0)
            sm._step_bw_slots_sum.fill_(64.0)
            sm._step_bw_tok_cnt.fill_(16.0)
    mg.reset_dual_step_counters()
    for bname in (
        "_step_loop_depth_sum", "_step_loop_tok_cnt",
        "_step_loop_h_sum", "_step_loop_h_cnt", "_step_loop_dh_sum", "_step_loop_rel_sum",
        "_step_loop_z0_sum", "_step_loop_z0_sq_sum", "_step_loop_z0_cnt",
        "_step_loop_zr_sum", "_step_loop_zr_sq_sum", "_step_loop_zr_cnt",
        "_step_loop_g_ce_sum", "_step_loop_gc_w_sum", "_step_loop_gc_num", "_step_loop_gc_den",
    ):
        assert getattr(mg, bname).abs().max().item() == 0.0, f"reset_dual_step_counters missed {bname}"
    for sm in mg._slot_modules:
        for bname in (
            "_step_k_step_sq_sum", "_step_k_step_cnt",
            "_step_slot_step_sq_sum", "_step_slot_step_cnt",
            "_step_nonforced_cnt", "_step_nonforced_hard",
            "_step_page_nonforced_cnt", "_step_page_nonforced_hard", "_step_page_tok_cnt",
            "_step_fetch_cnt", "_step_fetch_hard", "_step_bw_slots_sum", "_step_bw_tok_cnt",
        ):
            assert getattr(sm, bname).abs().max().item() == 0.0, f"reset_dual_step_counters missed {bname}"

    # Verify post_step single fused reduce_fn scales sum buffers identically across 2 ranks (ratios invariant!)
    n_red = [0]
    def _ddp_sum2(t: torch.Tensor) -> torch.Tensor:
        n_red[0] += 1
        return t * 2.0

    with torch.no_grad():
        mg._opt_step.fill_(100)  # past warmup so T_h / T_b stay steady across _opt_step += 1 inside post_step
        mg.tau_hot.fill_(1.0)
        mg.tau_bw.fill_(-1.5)
        T_c, T_s, T_h, T_b = mg._budget_targets()
        for sm in mg._slot_modules:
            sm._step_page_tok_cnt.fill_(200.0)
            sm._step_page_nonforced_hard.fill_(200.0 * 2.0 * T_h.item())
            sm._step_bw_tok_cnt.fill_(200.0)
            sm._step_bw_slots_sum.fill_(200.0 * 2.0 * T_b.item())
    mg.post_step(reduce_fn=_ddp_sum2, lr_mult=1.0)
    assert n_red[0] == 1
    assert mg.tau_hot.item() == pytest.approx(1.0 * math.exp(0.05 * 1.0), rel=1e-5)
    assert mg.tau_bw.item() == pytest.approx(-1.5 + 0.15 * 1.0, rel=1e-5)


def test_geo_physical_probes_and_ckpt_all_vs_none_parity():
    """Verify:
    1) All single-pyramid physical & geometric probes (incl. alpha_loop, *_l2 alias, NO *_l6);
    2) ckpt_mode='all' vs 'none' exact gradient parity on LoopGate + SlotPyramid params AND zero double-counting
       on ALL step counters (split LoopGate + step-variance k/slot + page_tok/bw_tok/bw_slots)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9103)
    dev = torch.device("cuda")
    B, T = 2, 80
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512, l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=12, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.05, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()
    H = mc.n_head
    T_comp, T_cold, T_hot, T_bw = model._budget_targets()

    with torch.no_grad():
        model.b_ctrl_loop.fill_(0.6)
        model.lambda_loop.fill_(0.05)
        model.tau_cold.fill_(0.8)
        model.tau_hot.fill_(0.9)
        model.tau_bw.fill_(-3.5)

    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[:, 40:] = 1

    # 1. Verify all single-pyramid physical & geometric probes emit cleanly with exact consistency (no *_l6)
    model.train()
    model.zero_grad(set_to_none=True)
    _, loss_p = model(idx, tgt, doc_id=doc_id, loop_steps=2, record_stats=True)
    assert torch.isfinite(loss_p).item()
    for pk in (
        "hot_pages_per_tok", "hot_pages_per_tok_l2",
        "bw_slots_per_tok", "bw_slots_per_tok_l2",
        "target_comp", "target_cold", "target_hot", "target_bw",
        "b_ctrl_loop", "b_loop", "alpha_loop", "loop_w_depth", "loop_b_r0", "tau_cold", "tau_hot", "tau_bw",
        "lambda_loop", "lambda_loop_kkt", "w_beta_loop",
    ):
        assert pk in model.last_probes, f"Missing probe {pk}"
        assert torch.isfinite(model.last_probes[pk]).all().item(), f"Non-finite probe {pk}"
    for absent_l6 in (
        "slot_hard_rate_l6", "page_rate_l6", "hot_pages_per_tok_l6",
        "avg_page_slots_l6", "fetch_rate_l6", "bw_slots_per_tok_l6",
    ):
        assert absent_l6 not in model.last_probes, f"Unexpected L6 probe in single-pyramid 3+4+1: {absent_l6}"
    assert model.last_probes["hot_pages_per_tok"].item() == pytest.approx(
        model.last_probes["hot_pages_per_tok_l2"].item(), rel=1e-6,
    )
    assert model.last_probes["bw_slots_per_tok"].item() == pytest.approx(
        model.last_probes["bw_slots_per_tok_l2"].item(), rel=1e-6,
    )
    assert model.last_probes["target_hot"].item() == pytest.approx(T_hot.item(), rel=1e-6)
    assert model.last_probes["target_bw"].item() == pytest.approx(T_bw.item(), rel=1e-6)
    assert model.last_probes["alpha_loop"].item() == pytest.approx(0.35, rel=1e-5)
    assert torch.equal(model.last_probes["b_loop"], model.last_probes["b_ctrl_loop"])
    assert torch.equal(model.last_probes["lambda_loop_kkt"], model.last_probes["lambda_loop"])

    # 2. ckpt_mode="all" vs ckpt_mode="none": exact gradient parity & zero double-count on ALL step counters!
    checked_param_names = (
        "w_loop.weight", "w_loop_meta", "raw_alpha_loop", "raw_w_beta_loop",
        "core.0.attn.w_w.weight", "core.0.attn.w_w.bias", "core.0.attn.beta0", "core.0.attn.ssmax_gamma",
    )

    def _run_mode(mode: str):
        torch.manual_seed(9193)
        model.set_ckpt_mode(mode)
        model.reset_dual_step_counters()
        model.zero_grad(set_to_none=True)
        _, loss = model(
            idx, tgt, doc_id=doc_id, loop_steps=4,
            beta_compute=0.7, beta_cold=0.8, beta_hot=0.5, beta_bw=1.4,
            record_stats=True,
        )
        loss.backward()
        grads = {n: model.get_parameter(n).grad.detach().clone() for n in checked_param_names}
        sm0 = model._slot_modules[0]
        counters = {
            "loop_g_ce": model._step_loop_g_ce_sum.item(),
            "loop_gc_num": model._step_loop_gc_num.item(),
            "loop_gc_den": model._step_loop_gc_den.item(),
            "loop_h_cnt": model._step_loop_h_cnt.item(),
            "loop_z0_cnt": model._step_loop_z0_cnt.item(),
            "loop_zr_cnt": model._step_loop_zr_cnt.item(),
            "l3_k_step_cnt": sm0._step_k_step_cnt.item(),
            "l3_slot_step_cnt": sm0._step_slot_step_cnt.sum().item(),
            "l3_bw_slots": sm0._step_bw_slots_sum.item(),
            "l3_bw_tok": sm0._step_bw_tok_cnt.item(),
            "l3_page_tok": sm0._step_page_tok_cnt.item(),
        }
        return loss.item(), grads, counters

    loss_none, grads_none, cnt_none = _run_mode("none")
    loss_all, grads_all, cnt_all = _run_mode("all")

    assert abs(loss_all - loss_none) < 1e-6
    assert cnt_none["l3_bw_tok"] == pytest.approx(float(B * T * H))
    assert cnt_all["l3_bw_tok"] == pytest.approx(float(B * T * H))
    assert cnt_all["l3_page_tok"] == pytest.approx(float(B * T * H))
    # B=2, T=80 with 1 doc boundary at t=40 per row -> 2 * (79 - 1) = 156 same-doc adjacent pairs
    assert cnt_all["l3_k_step_cnt"] == pytest.approx(float(B * (T - 2)))
    assert cnt_all["l3_slot_step_cnt"] == pytest.approx(cnt_none["l3_slot_step_cnt"], rel=1e-5)
    assert cnt_all["l3_bw_slots"] == pytest.approx(cnt_none["l3_bw_slots"], rel=1e-5)
    assert cnt_all["loop_g_ce"] == pytest.approx(cnt_none["loop_g_ce"], rel=1e-5, abs=1e-6)
    assert cnt_all["loop_gc_num"] == pytest.approx(cnt_none["loop_gc_num"], rel=1e-5)
    assert cnt_all["loop_gc_den"] == pytest.approx(cnt_none["loop_gc_den"], rel=1e-5)
    assert cnt_all["loop_h_cnt"] == pytest.approx(cnt_none["loop_h_cnt"], rel=1e-5)
    assert cnt_all["loop_z0_cnt"] == pytest.approx(float(B * T))
    assert cnt_all["loop_zr_cnt"] == pytest.approx(cnt_none["loop_zr_cnt"], rel=1e-5)

    for n in checked_param_names:
        assert torch.isfinite(grads_all[n]).all().item(), f"ckpt_mode='all' non-finite grad on {n}"
        assert (grads_all[n] - grads_none[n]).abs().max().item() < 1e-4, (
            f"ckpt_mode='all' vs 'none' grad mismatch on {n}: "
            f"max_diff={(grads_all[n] - grads_none[n]).abs().max().item()}"
        )


# ===========================================================================
# 9. Plan A Verification: Split r=0/r>=1 LoopGate + Step Variance + Single-Pyramid R=0/skip_mm Streaming
# ===========================================================================

def test_plan_a_loop_gate_step1_no_u_shape_split_r0_vs_rge1_and_rmax1_ddp():
    """Verify Plan A LoopGate (outside-tanh bounded linear depth + independent bounded r=0 intercept):
    1) Step-1 default init (alpha_loop=0.35, w_loop_meta=[0.0, 0.3, 0.65] -> w_depth=-0.60, b_r0=+0.628, b_ctrl_loop=+1.6):
       healthy unimodal depth ~4.1, R=0 < 5%, R=8 < 5% (zero startup blackout, zero U-shape bimodal collapse);
    2) R in [0, 8] still allows tokens to exit at R=0 when b_ctrl_loop shifts lower (or beta_compute rises);
    3) Strict outside-tanh depth invariance (extreme w_loop_meta[0] keeps w_depth in (-1.2, 0) & sat == 0)
       and strict r=0 vs r>=1 decoupling (b_r0 never affects r>=1, w_depth/dh/rel/zr never affect r=0;
       R_max=1 leaves 0 unused params for DDP)."""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9201)
    dev = torch.device("cuda")
    B, T = 4, 128
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512,
        loop_max_steps=8, l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.05, raw_drop_prob=0.0,
    )
    mc.n_embd = 512
    mc.n_head = 8
    mc.n_head_kv = 8
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.float32).to(dev)
    model.init_weights()

    # Check exact initial scalar values
    assert model.w_loop_meta.shape == (3,)
    assert model.alpha_loop().item() == pytest.approx(0.35, rel=1e-5)
    assert model.w_loop_meta[0].item() == pytest.approx(0.0, abs=1e-6)
    assert model.w_loop_meta[1].item() == pytest.approx(0.3, rel=1e-6)
    assert model.w_loop_meta[2].item() == pytest.approx(0.65, rel=1e-6)
    assert model.loop_depth_slope().item() == pytest.approx(-0.60, rel=1e-5)
    assert model.loop_r0_bias().item() == pytest.approx(2.0 * math.tanh(0.65 / 2.0), rel=1e-5)
    assert model.b_ctrl_loop.item() == pytest.approx(1.6, rel=1e-6)
    assert model.w_beta_loop().item() == pytest.approx(1.0, rel=1e-5)
    assert model.tau_cold.item() == pytest.approx(1.0, rel=1e-6)
    assert model.tau_hot.item() == pytest.approx(1.0, rel=1e-6)

    idx = torch.randint(1, 512, (B, T), device=dev)
    tgt = torch.randint(1, 512, (B, T), device=dev)

    # 1. Step-0 & EMA-calibrated distribution: healthy middle depth ~3.9-4.5, zero startup blackout, zero U-shape collapse
    model.eval()
    with torch.no_grad():
        model.last_probes = {}
        _, _ = model(idx, record_stats=True)
    hist0 = model.last_probes["loop_depth_hist"]
    d_mean0 = float(model.last_probes["depth_mean"].item())
    assert 2.5 <= d_mean0 <= 5.5, f"Unexpected step-0 mean depth: {d_mean0} (hist={hist0.tolist()})"
    assert hist0[0].item() < 0.05, f"Step-0 startup blackout (R=0 too high): {hist0.tolist()}"
    assert hist0[8].item() < 0.20, f"Step-0 U-shape collapse (R=8 too high): {hist0.tolist()}"
    assert hist0[2:7].sum().item() > 0.65, f"Step-0 depth not concentrated in middle range: {hist0.tolist()}"

    # Warm up causal LoopGate EMAs (no optimizer step) -> z0_var stays ~1.0, zr_var calibrates to ~2.0, bell curve sharpens!
    b_init = model.b_ctrl_loop.clone()
    lam_init = model.lambda_loop.clone()
    model.train()
    for _ in range(30):
        model.zero_grad(set_to_none=True)
        _, _ = model(idx, tgt, record_stats=True)
        model.post_step(reduce_fn=None, lr_mult=1.0)
    assert 0.5 < float(model.loop_z0_var_ema.item()) < 1.6, f"Unexpected z0_var_ema: {model.loop_z0_var_ema.item()}"
    assert float(model.loop_zr_var_ema.item()) > 1.5, f"Expected zr_var_ema > 1.5 (h+dh+rel), got {model.loop_zr_var_ema.item()}"
    model.eval()
    with torch.no_grad():
        model.b_ctrl_loop.copy_(b_init)
        model.lambda_loop.copy_(lam_init)
        model.last_probes = {}
        _, _ = model(idx, record_stats=True)
    hist = model.last_probes["loop_depth_hist"]
    d_mean = float(model.last_probes["depth_mean"].item())
    assert 3.0 <= d_mean <= 5.0, f"Unexpected EMA-calibrated mean depth: {d_mean} (hist={hist.tolist()})"
    assert hist[0].item() < 0.05, f"EMA-calibrated startup blackout (R=0 too high): {hist.tolist()}"
    assert hist[8].item() < 0.05, f"EMA-calibrated U-shape collapse (R=8 too high): {hist.tolist()}"
    assert hist[2:7].sum().item() > 0.85, f"EMA-calibrated depth not concentrated in middle range: {hist.tolist()}"

    # Reset LoopGate EMAs back to fresh init before checking exact r=0 vs r>=1 isolation below
    with torch.no_grad():
        model.loop_h_mean_ema.zero_()
        model.loop_dh_mean_ema.zero_()
        model.loop_rel_mean_ema.zero_()
        model.loop_z0_mean_ema.zero_()
        model.loop_z0_var_ema.fill_(1.0)
        model.loop_zr_mean_ema.zero_()
        model.loop_zr_var_ema.fill_(1.0)

    # 2. R=0 remains reachable when b_ctrl_loop is lowered (tokens can skip Core completely to save compute)
    with torch.no_grad():
        b_orig = model.b_ctrl_loop.clone()
        model.b_ctrl_loop.fill_(-0.7)
        model.last_probes = {}
        _, _ = model(idx, record_stats=True)
        r0_low = float(model.last_probes["loop_depth_hist"][0].item())
        model.b_ctrl_loop.copy_(b_orig)
    assert r0_low > 0.30, f"R=0 not reachable when b_ctrl_loop lowered: r0_frac={r0_low}"

    # 3. Outside-tanh depth boundedness + strict r=0 vs r>=1 decoupling:
    # (a) Extreme w_loop_meta[0] stays strictly in (-1.2, 0.0), NEVER pushes s_raw into tanh saturation,
    #     AND perturbing w_loop_meta[0], w_loop_meta[1], or dh/rel/zr EMAs MUST NOT change r=0!
    with torch.no_grad():
        wm_orig = model.w_loop_meta.clone()
        model.w_loop_meta[0] = 50.0
        assert model.loop_depth_slope().item() == pytest.approx(-1.2, abs=1e-5)
        model.last_probes = {}
        _, _ = model(idx, loop_steps=8, record_stats=True)
        assert model.last_probes["loop_gate_tanh_saturation_frac"].item() == 0.0, (
            "Depth term leaked inside tanh and caused saturation!"
        )
        model.w_loop_meta[0] = -50.0
        assert model.loop_depth_slope().item() == pytest.approx(0.0, abs=1e-5)
        model.w_loop_meta[2] = 50.0
        assert model.loop_r0_bias().item() == pytest.approx(2.0, abs=1e-5)
        model.w_loop_meta[2] = -50.0
        assert model.loop_r0_bias().item() == pytest.approx(-2.0, abs=1e-5)
        model.w_loop_meta.copy_(wm_orig)

        model.b_ctrl_loop.fill_(-0.6)
        l_r0_base, _ = model(idx, loop_steps=1, record_stats=False)
        model.w_loop_meta[0] = 25.0
        model.w_loop_meta[1] = -9.0
        model.loop_dh_mean_ema.fill_(9.5)
        model.loop_rel_mean_ema.fill_(3.7)
        model.loop_zr_mean_ema.fill_(-4.2)
        model.loop_zr_var_ema.fill_(25.0)
        l_r0_pert, _ = model(idx, loop_steps=1, record_stats=False)
        assert torch.equal(l_r0_base, l_r0_pert), "r>=1 params/EMAs leaked into r=0 LoopGate!"

        # (b) Conversely, perturbing w_loop_meta[2] (b_r0) while keeping all tokens entering Core at r=0
        #     MUST NOT alter r>=1 gating decisions at all!
        model.w_loop_meta.copy_(wm_orig)
        model.loop_dh_mean_ema.zero_()
        model.loop_rel_mean_ema.zero_()
        model.loop_zr_mean_ema.zero_()
        model.loop_zr_var_ema.fill_(1.0)
        model.b_ctrl_loop.fill_(2.2)
        model.w_loop_meta[2] = 0.2   # b_r0 ~ +0.2 -> u_0 ~ +2.4 -> 100% enter r=0
        l_ge1_a, _ = model(idx, loop_steps=6, record_stats=False)
        model.w_loop_meta[2] = 4.0   # b_r0 ~ +1.93 -> u_0 ~ +4.13 -> still 100% enter r=0
        l_ge1_b, _ = model(idx, loop_steps=6, record_stats=False)
        assert torch.equal(l_ge1_a, l_ge1_b), "w_loop_meta[2] (b_r0) leaked into r>=1 LoopGate!"
        model.w_loop_meta.copy_(wm_orig)
        model.b_ctrl_loop.copy_(b_orig)

    # (b) Training with R_max=1: updates h & z0 EMAs ONLY, leaves dh/rel/zr EMAs untouched, AND 0 unused params (DDP safe!)
    model.train()
    model.reset_dual_step_counters()
    model.zero_grad(set_to_none=True)
    _, loss_r1 = model(idx, tgt, loop_steps=1, record_stats=True)
    assert torch.isfinite(loss_r1).item()
    loss_r1.backward()
    missing_r1 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing_r1, f"R_max=1 left unused trainable params (DDP unsafe): {missing_r1}"
    assert model.w_loop_meta.grad is not None and torch.isfinite(model.w_loop_meta.grad).all().item()

    h_before = model.loop_h_mean_ema.clone()
    z0_m_before = model.loop_z0_mean_ema.clone()
    z0_v_before = model.loop_z0_var_ema.clone()
    dh_before = model.loop_dh_mean_ema.clone()
    rel_before = model.loop_rel_mean_ema.clone()
    zr_m_before = model.loop_zr_mean_ema.clone()
    zr_v_before = model.loop_zr_var_ema.clone()
    model.post_step(reduce_fn=None, lr_mult=1.0)
    assert not torch.equal(model.loop_h_mean_ema, h_before), "R_max=1 failed to update loop_h_mean_ema"
    assert not torch.equal(model.loop_z0_mean_ema, z0_m_before), "R_max=1 failed to update loop_z0_mean_ema"
    assert not torch.equal(model.loop_z0_var_ema, z0_v_before), "R_max=1 failed to update loop_z0_var_ema"
    assert torch.equal(model.loop_dh_mean_ema, dh_before), "R_max=1 contaminated loop_dh_mean_ema"
    assert torch.equal(model.loop_rel_mean_ema, rel_before), "R_max=1 contaminated loop_rel_mean_ema"
    assert torch.equal(model.loop_zr_mean_ema, zr_m_before), "R_max=1 contaminated loop_zr_mean_ema"
    assert torch.equal(model.loop_zr_var_ema, zr_v_before), "R_max=1 contaminated loop_zr_var_ema"

    # (c) Training with R_max=3 updates BOTH z0 and dh/rel/zr EMAs independently
    model.reset_dual_step_counters()
    model.zero_grad(set_to_none=True)
    _, loss_r3 = model(idx, tgt, loop_steps=3, record_stats=True)
    loss_r3.backward()
    model.post_step(reduce_fn=None, lr_mult=1.0)
    assert not torch.equal(model.loop_dh_mean_ema, dh_before)
    assert not torch.equal(model.loop_rel_mean_ema, rel_before)
    assert not torch.equal(model.loop_zr_mean_ema, zr_m_before)
    assert not torch.equal(model.loop_zr_var_ema, zr_v_before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_plan_a_step_variance_l1_l2_and_single_pyramid_streaming_r0_skip_mm(dtype: torch.dtype):
    """Verify:
    1) Exact L1 adjacent-token step variance k_var_ema (respecting doc & modality boundaries) and
       exact L2 adjacent-closed-slot step variance slot_var_ema (per-head [H], respecting head & doc boundaries);
    2) Decoupled sigma_slot() drives L2 page cohesion independently of sigma_k();
    3) Single-pyramid streaming prefill + T=1 step_decode strict equivalence (FP32 < 1e-4 & BF16)
       covering BOTH R=0 tokens and multimodal skip_mm tokens across prefill & decode!"""
    _require_cuda()
    from src.loop_omni_v4 import build_loop_omni_v4_model

    torch.manual_seed(9202 + (1 if dtype == torch.bfloat16 else 0))
    dev = torch.device("cuda")
    B, T = 2, 72
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=512,
        l2_page_size=4, l2_page_min_slots=2, l2_page_max_slots=8, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        enable_multimodal=False, loop_explore_prob=0.0, raw_drop_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=dtype).to(dev)
    model.init_weights()
    sm = model._slot_modules[0]
    H, dh = sm.n_head, sm.head_dim

    # 1. Exact L1 & L2 step-variance formula verification (FP32)
    if dtype == torch.float32:
        assert torch.allclose(sm.k_var_ema, torch.full((H,), float(2 * dh), device=dev))
        assert torch.allclose(sm.slot_var_ema, torch.full((H,), float(2 * dh), device=dev))

        model.train()
        model.reset_dual_step_counters()
        x_kv = torch.randn(B, T, mc.n_embd, device=dev, dtype=torch.float32, requires_grad=True)
        doc_m = torch.zeros((B, T), dtype=torch.int32, device=dev)
        doc_m[:, 36:] = 1
        mod_m = torch.zeros((B, T), dtype=torch.uint8, device=dev)
        mod_m[0, 12:20] = 1  # modality segment boundary inside doc 0!
        mod_m[1, 48:56] = 2

        cache = sm.prepare_kv_cache(
            x_kv, doc_id=doc_m, modality_id=mod_m,
            enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
            record_stats=True, tau_cold=0.5, tau_hot=0.8, precompress=True,
        )
        # Manual L1 step variance: E[||k_t - k_{t-1}||^2 | same_doc & same_mod]
        kf = cache["k"].detach().float()
        same_seg = (doc_m[:, 1:] == doc_m[:, :-1]) & (mod_m[:, 1:] == mod_m[:, :-1])
        exp_k_cnt = same_seg.float().sum()
        exp_k_sq = (((kf[:, 1:] - kf[:, :-1]).pow(2).sum(dim=-1)) * same_seg.float().unsqueeze(-1)).sum(dim=(0, 1))
        assert sm._step_k_step_cnt.item() == pytest.approx(exp_k_cnt.item(), abs=1e-5)
        assert torch.allclose(sm._step_k_step_sq_sum, exp_k_sq, atol=1e-4, rtol=1e-5)

        # Manual L2 closed-slot step variance per head h: E[||k_s - k_{s-1}||^2 | same_bh & same_doc]
        comp = cache["compressed"]
        ho = comp["head_offs"].cpu().tolist()
        sk = comp["K_slot"].detach().float()
        sdoc = comp["slot_docs"].cpu().tolist()
        exp_sl_sq = torch.zeros(H, dtype=torch.float32, device=dev)
        exp_sl_cnt = torch.zeros(H, dtype=torch.float32, device=dev)
        for bh in range(B * H):
            h_i = bh % H
            s0, s1 = ho[bh], ho[bh + 1]
            for s in range(s0 + 1, s1):
                if sdoc[s] == sdoc[s - 1]:
                    exp_sl_sq[h_i] += (sk[s] - sk[s - 1]).pow(2).sum()
                    exp_sl_cnt[h_i] += 1.0
        assert (exp_sl_cnt > 0).all().item(), f"Expected closed-slot pairs on all heads, got {exp_sl_cnt.tolist()}"
        assert torch.allclose(sm._step_slot_step_cnt, exp_sl_cnt, atol=1e-5)
        assert torch.allclose(sm._step_slot_step_sq_sum, exp_sl_sq, atol=1e-4, rtol=1e-5)

        # Decoupling check: scaling slot_var_ema changes L2 page_rate with ZERO change to L1 slot_rate!
        model.eval()
        idx_c = torch.randint(1, 512, (B, T), device=dev)
        with torch.no_grad():
            model.tau_cold.fill_(0.55)
            model.tau_hot.fill_(0.85)
            sm.slot_var_ema.fill_(float(0.5 * dh))
            model.last_probes = {}
            model(idx_c, doc_id=doc_m, record_stats=True)
            sr_a = model.last_probes["slot_rate"].item()
            pr_a = model.last_probes["page_rate"].item()

            sm.slot_var_ema.fill_(float(8.0 * dh))
            model.last_probes = {}
            model(idx_c, doc_id=doc_m, record_stats=True)
            sr_b = model.last_probes["slot_rate"].item()
            pr_b = model.last_probes["page_rate"].item()
        assert sr_a == pytest.approx(sr_b, abs=1e-7), f"slot_var_ema leaked into L1 slot_rate: {sr_a} vs {sr_b}"
        assert pr_a > pr_b, f"slot_var_ema did not control L2 page_rate: {pr_a} vs {pr_b}"

    # 2. Single-pyramid streaming equivalence covering R=0 AND multimodal skip_mm across prefill & decode!
    model.eval()
    with torch.no_grad():
        # Non-trivial w_loop_meta[0,1,2] + b_ctrl_loop so a healthy mix of tokens hit R=0 AND R>=1 in prefill & decode!
        model.w_loop_meta.copy_(torch.tensor([0.7, -0.25, -0.4], device=dev))
        model.b_ctrl_loop.fill_(0.35)
        model.tau_cold.fill_(0.65)
        model.tau_hot.fill_(0.85)
        model.tau_bw.fill_(-3.5)
        # Distinct k_var_ema vs slot_var_ema per head to test both sigmas in streaming simultaneously
        sm.k_var_ema.copy_(torch.linspace(float(dh), float(3 * dh), H, device=dev))
        sm.slot_var_ema.copy_(torch.linspace(float(2.5 * dh), float(0.8 * dh), H, device=dev))

    idx = torch.randint(1, 512, (B, T), device=dev)
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[:, 34:] = 1
    doc_id[1, T - 3:] = 2
    mod_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    # Place non-zero modality segments in BOTH prefill and the last 6 decoded tokens (so skip_mm fires in both!)
    mod_id[0, 10:22] = 1
    mod_id[0, T - 6 : T - 2] = 1
    mod_id[1, 40:52] = 2
    mod_id[1, T - 4 :] = 2

    split = T - 6
    with torch.no_grad():
        model.last_probes = {}
        l_full, _ = model(idx, doc_id=doc_id, modality_id=mod_id, record_stats=True)
        assert model.last_probes["loop_depth_hist"][0].item() > 0.05, "Test must exercise R=0 tokens!"
        assert model.last_probes["mm_skip_count"].item() > 0, "Test must exercise skip_mm tokens!"

        l_pre, st = model.prefill(
            idx[:, :split], doc_id=doc_id[:, :split], modality_id=mod_id[:, :split],
        )
        assert len(st.pyramid) == 1
        assert len(st.kda_states) == 4 + 3 * st.r_max
        outs = [l_pre]
        for t in range(split, T):
            lt, st = model.step_decode(
                idx[:, t : t + 1], st,
                doc_id=doc_id[:, t : t + 1],
                modality_id=mod_id[:, t : t + 1],
            )
            outs.append(lt)
        l_stream = torch.cat(outs, dim=1)
        diff = (l_stream.float() - l_full.float()).abs()
        if dtype == torch.float32:
            assert diff.max().item() < 1e-4, f"FP32 R=0/skip_mm streaming max_err={diff.max().item()}"
        else:
            assert diff.mean().item() < 0.02, f"BF16 R=0/skip_mm streaming mean_err={diff.mean().item()}"
            assert diff[:, split:].mean().item() < 0.02, f"BF16 R=0/skip_mm decode mean_err={diff[:, split:].mean().item()}"








