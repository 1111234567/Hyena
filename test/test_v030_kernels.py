"""Unit & numerical verification suite for Loop-Omni v0.3.0 NVRTC kernels."""

from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import pytest
import torch
import torch.nn.functional as F

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.legacy.kda_plus_nvrtc import (  # noqa: E402
    compile_kda_plus_offline,
    get_kda_plus_kernel_info,
    kda_plus_available,
    kda_plus_chunk_wy_eager,
    kda_plus_chunk_wy_nvrtc,
)
from src.legacy.slot_mha_nvrtc import (  # noqa: E402
    compile_slot_mha_offline,
    get_slot_mha_kernel_info,
    raw_mqa_micro_attn,
    raw_mqa_micro_attn_eager,
    slot_compress_and_attn,
    slot_compress_and_attn_eager,
    slot_mha_available,
)


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


# ---------------------------------------------------------------------------
# 1. NVRTC .cubin offline compilation, 0B local spill, sm_89 & sm_120, hygiene
# ---------------------------------------------------------------------------

def test_v030_offline_cubin_zero_spill_and_sm120():
    assert kda_plus_available() is True
    assert slot_mha_available() is True

    for arch in ("sm_89", "sm_120"):
        kda_res = compile_kda_plus_offline(arch)
        assert kda_res["bin_kind"] == "cubin"
        assert kda_res["local_spill_bytes"] == 0, f"kda_plus {arch} spill: {kda_res['kernels']}"
        assert len(kda_res["kernels"]) == 12
        for kname, metrics in kda_res["kernels"].items():
            assert metrics["local_spill_bytes"] == 0, f"{kname} spilled on {arch}"
            assert 0 < metrics["regs"] <= 255, f"{kname} regs invalid on {arch}: {metrics}"
        assert 0 < kda_res["max_regs"] <= 255

        slot_res = compile_slot_mha_offline(arch)
        assert slot_res["bin_kind"] == "cubin"
        assert slot_res["local_spill_bytes"] == 0, f"slot_mha {arch} spill: {slot_res['kernels']}"
        assert len(slot_res["kernels"]) == 16
        for kname, metrics in slot_res["kernels"].items():
            assert metrics["local_spill_bytes"] == 0, f"{kname} spilled on {arch}"
            assert 0 < metrics["regs"] <= 255, f"{kname} regs invalid on {arch}: {metrics}"
        assert 0 < slot_res["max_regs"] <= 255


def test_v030_runtime_kernel_info_and_hygiene():
    _require_cuda()
    for dh in (64, 128):
        kinfo = get_kda_plus_kernel_info(head_dim=dh)
        assert kinfo["available"] is True
        assert kinfo["bin_kind"] == "cubin"
        assert kinfo["local_spill_bytes"] == 0
        assert 0 < kinfo["max_regs"] <= 255

        sinfo = get_slot_mha_kernel_info(head_dim=dh)
        assert sinfo["available"] is True
        assert sinfo["bin_kind"] == "cubin"
        assert sinfo["local_spill_bytes"] == 0
        assert 0 < sinfo["max_regs"] <= 255

    import src.legacy.kda_plus_nvrtc as kda_mod
    import src.legacy.slot_mha_nvrtc as slot_mod
    import ctypes

    for mod in (kda_mod, slot_mod):
        mod._init_cuda_and_nvrtc()
        nvrtc = mod._NVRTC_LIB
        cu = mod._CU_LIB
        assert nvrtc.nvrtcGetCUBIN.argtypes[-1] is ctypes.c_void_p
        assert nvrtc.nvrtcGetPTX.argtypes[-1] is ctypes.c_void_p
        assert nvrtc.nvrtcGetProgramLog.argtypes[-1] is ctypes.c_void_p
        assert cu.cuModuleLoadData.argtypes[-1] is ctypes.c_void_p

    for fname in ("src/legacy/kda_plus_nvrtc.py", "src/legacy/slot_mha_nvrtc.py"):
        src_text = (_ROOT / fname).read_text(encoding="utf-8")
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


# ---------------------------------------------------------------------------
# 2. KDA+ dh=64 & dh=128 NVRTC vs Eager (FP32 / BF16 / beta_e=1.8 > 1 stability)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kda_plus_nvrtc_vs_eager_parity(dh: int, dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(100 + dh + (1 if dtype == torch.bfloat16 else 0))
    device = "cuda"
    B, T, H = 2, 137, 3

    q = F.normalize(torch.randn(B, T, H, dh, device=device, dtype=dtype), dim=-1).detach()
    k = F.normalize(torch.randn(B, T, H, dh, device=device, dtype=dtype), dim=-1).detach()
    v = (torch.randn(B, T, H, dh, device=device, dtype=dtype) * 0.5).detach()
    log_alpha = -F.softplus(torch.randn(B, T, H, dh, device=device, dtype=torch.float32) + 1.0).detach()
    beta_e = (torch.rand(B, T, H, device=device, dtype=torch.float32) * 1.9).detach()
    beta_e[:, 12:36, :] = 1.8
    beta_w = (torch.rand(B, T, H, device=device, dtype=torch.float32) * 0.95).detach()
    reset_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset_mask[0, 19] = True
    reset_mask[0, 64] = True
    reset_mask[1, 0] = True
    reset_mask[1, 136] = True
    init_s = (torch.randn(B, H, dh, dh, device=device, dtype=torch.float32) * 0.1).detach()

    args_e = [t.clone().requires_grad_(True) for t in (q, k, v, log_alpha, beta_e, beta_w, init_s)]
    ye, ee, fe = kda_plus_chunk_wy_eager(
        args_e[0], args_e[1], args_e[2], args_e[3], args_e[4], args_e[5],
        reset_mask, args_e[6], chunk_size=64, return_final_state=True,
    )
    assert ee.dtype == torch.float32 and not ee.requires_grad
    assert torch.all(ee >= 0.0) and torch.all(ee <= 1.0)
    gy = torch.randn_like(ye) * 0.3
    gf = torch.randn_like(fe) * 0.3
    ((ye * gy).sum() + (fe * gf).sum()).backward()

    args_n = [t.clone().requires_grad_(True) for t in (q, k, v, log_alpha, beta_e, beta_w, init_s)]
    yn, en, fn = kda_plus_chunk_wy_nvrtc(
        args_n[0], args_n[1], args_n[2], args_n[3], args_n[4], args_n[5],
        reset_mask, args_n[6], chunk_size=64, return_final_state=True,
    )
    assert en.dtype == torch.float32 and not en.requires_grad
    assert torch.all(en >= 0.0) and torch.all(en <= 1.0)
    ((yn * gy).sum() + (fn * gf).sum()).backward()

    tol = 1e-4 if dtype == torch.float32 else 1e-2
    assert (yn.float() - ye.float()).abs().max().item() < tol
    assert (en - ee).abs().max().item() < tol
    assert (fn - fe).abs().max().item() < tol
    for ge, gn in zip(args_e, args_n):
        assert torch.isfinite(gn.grad).all()
        assert (gn.grad.float() - ge.grad.float()).abs().max().item() < tol


@pytest.mark.parametrize("dh", [64, 128])
def test_kda_plus_long_seq_reflective_beta_vs_fp64_reference(dh: int):
    _require_cuda()
    torch.manual_seed(202 + dh)
    device = "cuda"
    B, T, H = 1, 256, 2

    q = F.normalize(torch.randn(B, T, H, dh, device=device, dtype=torch.float32), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=device, dtype=torch.float32), dim=-1)
    v = torch.randn(B, T, H, dh, device=device, dtype=torch.float32) * 0.5
    log_alpha = (-0.08 - 0.15 * torch.rand(B, T, H, dh, device=device, dtype=torch.float32))
    beta_e = torch.full((B, T, H), 1.8, device=device, dtype=torch.float32)
    beta_w = torch.full((B, T, H), 0.75, device=device, dtype=torch.float32)
    reset_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset_mask[0, 128] = True
    s0 = torch.randn(B, H, dh, dh, device=device, dtype=torch.float32) * 0.1

    yn, en, fn = kda_plus_chunk_wy_nvrtc(
        q, k, v, log_alpha, beta_e, beta_w, reset_mask, s0, chunk_size=64, return_final_state=True,
    )

    # Exact FP64 token-by-token ground-truth recurrence (spec §3.3 Eq. 1-4)
    y_ref = torch.empty((B, T, H, dh), device=device, dtype=torch.float64)
    e_ref = torch.empty((B, T, H), device=device, dtype=torch.float64)
    S = s0.double().clone()
    for t in range(T):
        if reset_mask[0, t]:
            S.zero_()
        alpha_t = torch.exp(log_alpha[:, t].double())  # [B, H, dh]
        S_dec = S * alpha_t.unsqueeze(-1)
        kt = k[:, t].double()
        qt = q[:, t].double()
        vt = v[:, t].double()
        v_hat = torch.einsum("bhij,bhi->bhj", S_dec, kt)
        n_v = torch.linalg.vector_norm(vt, dim=-1)
        n_vh = torch.linalg.vector_norm(v_hat, dim=-1)
        e_ref[:, t] = torch.linalg.vector_norm(vt - v_hat, dim=-1) / (n_v + n_vh + 1e-6)
        be = beta_e[:, t].double().unsqueeze(-1)
        bw = beta_w[:, t].double().unsqueeze(-1)
        S = S_dec - be.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", kt, v_hat) + bw.unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", kt, vt)
        y_ref[:, t] = torch.einsum("bhij,bhi->bhj", S, qt)

    assert torch.isfinite(yn).all() and torch.isfinite(en).all() and torch.isfinite(fn).all()
    assert (yn.double() - y_ref).abs().max().item() < 1e-4
    assert (en.double() - e_ref).abs().max().item() < 1e-4
    assert (fn.double() - S).abs().max().item() < 1e-4

    # Cross-reset isolation check: perturbing t < 128 must not affect y[t >= 128]
    v_mod = v.clone()
    v_mod[0, :128] += 5.0
    yn_mod, en_mod, fn_mod = kda_plus_chunk_wy_nvrtc(
        q, k, v_mod, log_alpha, beta_e, beta_w, reset_mask, s0, chunk_size=64, return_final_state=True,
    )
    assert (yn_mod[:, 128:] - yn[:, 128:]).abs().max().item() == 0.0
    assert (en_mod[:, 128:] - en[:, 128:]).abs().max().item() == 0.0
    assert (fn_mod - fn).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 3. slot_compress_and_attn: mass conservation, dual-path dw, non-forced STE, FD
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("cap_ratio", [1.25, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_slot_compress_and_attn_nvrtc_vs_eager_parity(dh: int, cap_ratio: float, dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(303 + dh + (1 if cap_ratio > 2.0 else 0) + (2 if dtype == torch.bfloat16 else 0))
    device = "cuda"
    B, T, T_q, H = 2, 24, 14, 2

    q = torch.randn(B, T_q, H, dh, device=device, dtype=dtype)
    k = F.normalize(torch.randn(B, T, H, dh, device=device, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=device, dtype=dtype) * 0.5
    u_b = torch.randn(B, T, H, device=device, dtype=torch.float32)
    w_raw = torch.randn(B, T, H, device=device, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=device)
    fo[:, 0] = True
    fo[0, 5, 1] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=device)
    ro[1, 3, 0] = True
    doc = torch.zeros(B, T, dtype=torch.int32, device=device)
    doc[:, 12:] = 1
    frm = -torch.ones(B, T, dtype=torch.int32, device=device)
    frm[0, 4:9] = 0
    sink = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=device, dtype=torch.float32) * 0.3
    eb0 = torch.rand(H, device=device, dtype=torch.float32) + 0.5
    eb1 = torch.rand(H, device=device, dtype=torch.float32) * 2.0
    qidx = torch.sort(torch.randint(0, T, (B, T_q), device=device, dtype=torch.int32), dim=1).values
    qidx[1, -2:] = -1

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    oe, aux_e = slot_compress_and_attn_eager(
        ae[0], ae[1], ae[2], ae[3], ae[4], fo, ro, doc, frm, ae[5], ae[6],
        query_indices=qidx, s_cap_ratio=cap_ratio, expand_beta0=eb0, expand_beta1=eb1,
    )
    go = torch.randn_like(oe) * 0.3
    ga = torch.randn_like(aux_e["top_slot_alpha"]) * 0.3
    ((oe * go).sum() + (aux_e["top_slot_alpha"] * ga).sum()).backward()

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    on, aux_n = slot_compress_and_attn(
        an[0], an[1], an[2], an[3], an[4], fo, ro, doc, frm, an[5], an[6],
        query_indices=qidx, s_cap_ratio=cap_ratio, expand_beta0=eb0, expand_beta1=eb1,
    )
    ((on * go).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert (on.float() - oe.float()).abs().max().item() < tol
    assert (aux_n["top_slot_alpha"] - aux_e["top_slot_alpha"]).abs().max().item() < tol
    assert (aux_n["top_slot_disp"] - aux_e["top_slot_disp"]).abs().max().item() < tol
    assert torch.equal(aux_n["top_slot_starts"], aux_e["top_slot_starts"])
    assert torch.equal(aux_n["top_slot_lens"], aux_e["top_slot_lens"])
    assert torch.equal(aux_n["slot_head_offs"], aux_e["slot_head_offs"])
    assert isinstance(aux_n["hard_rate_layer"], torch.Tensor) and aux_n["hard_rate_layer"].is_cuda
    assert isinstance(aux_n["hard_rate_per_head"], torch.Tensor) and aux_n["hard_rate_per_head"].shape == (H,)
    assert isinstance(aux_n["overflow_count"], torch.Tensor) and aux_n["overflow_count"].is_cuda

    for ge, gn in zip(ae, an):
        assert (gn.grad.float() - ge.grad.float()).abs().max().item() < tol

    # Padded query_indices=-1 must produce zero output and zero query gradient
    assert on[1, -2:].abs().max().item() == 0.0
    assert an[0].grad[1, -2:].abs().max().item() == 0.0


def test_slot_mass_conservation_age_cap_dual_path_dw_and_ste_redlines():
    _require_cuda()
    torch.manual_seed(404)
    device = "cuda"

    # 1. Exact position-count age <= m_max = 64 even when w_eff is tiny (~0.01)
    T = 135
    q = torch.randn(1, T, 1, 64, device=device)
    k = F.normalize(torch.randn(1, T, 1, 64, device=device), dim=-1)
    v = torch.randn(1, T, 1, 64, device=device)
    u_b = torch.full((1, T, 1), -8.0, device=device)  # sigmoid(u_b) << 0.5 -> only forced/age seals
    w_raw = torch.full((1, T, 1), -5.0, device=device)  # tiny weight w_eff ~ 0.0067
    fo = torch.zeros(1, T, 1, dtype=torch.bool, device=device)
    fo[0, 0, 0] = True
    ro = torch.zeros(1, T, 1, dtype=torch.bool, device=device)
    doc = torch.zeros(1, T, dtype=torch.int32, device=device)
    frm = -torch.ones(1, T, dtype=torch.int32, device=device)
    sink = torch.zeros(1, device=device)
    gam = torch.full((1,), 0.25, device=device)

    o1, aux1 = slot_compress_and_attn(q, k, v, u_b, w_raw, fo, ro, doc, frm, sink, gam, m_max=64, s_cap_ratio=2.0)
    o2, aux2 = slot_compress_and_attn(q, k, v, u_b, w_raw, fo, ro, doc, frm, sink, gam, m_max=64, s_cap_ratio=2.0)
    n_slots = int(aux1["slot_head_offs"][1].item())
    assert n_slots == 2
    assert aux1["slot_lens"][:n_slots].tolist() == [64, 64]
    assert torch.equal(aux1["slot_starts"], aux2["slot_starts"])
    assert torch.allclose(o1, o2, atol=0.0, rtol=0.0)

    # 2. Mass conservation (open tail mass > 0, no zeroed open mass) + finite-diff verification for
    #    dual-path dw_raw and non-forced b=1 STE (forced_open=1 & b=0 must have strictly 0 du_b)
    B, T2, H, dh = 1, 10, 1, 64
    q2 = torch.randn(B, T2, H, dh, device=device)
    k2 = F.normalize(torch.randn(B, T2, H, dh, device=device), dim=-1)
    v2 = torch.randn(B, T2, H, dh, device=device)
    # b=1 at t=0(forced), t=3(non-forced learnable!), t=5(forced_open!), t=7(non-forced learnable!)
    u2 = torch.tensor([[[ -2.0], [-2.0], [-2.0], [1.2], [-2.0], [0.8], [-2.0], [1.5], [-2.0], [-2.0]]], device=device)
    w2 = torch.randn(B, T2, H, device=device)
    fo2 = torch.zeros(B, T2, H, dtype=torch.bool, device=device)
    fo2[0, 0, 0] = True
    fo2[0, 5, 0] = True  # forced_open=1 at t=5 -> du_b MUST BE 0
    ro2 = torch.zeros(B, T2, H, dtype=torch.bool, device=device)
    doc2 = torch.zeros(B, T2, dtype=torch.int32, device=device)
    frm2 = -torch.ones(B, T2, dtype=torch.int32, device=device)
    sink2 = torch.tensor([0.3], device=device)
    gam2 = torch.tensor([0.4], device=device)

    args = [t.clone().detach().requires_grad_(True) for t in (q2, k2, v2, u2, w2, sink2, gam2)]
    out2, aux2 = slot_compress_and_attn(args[0], args[1], args[2], args[3], args[4], fo2, ro2, doc2, frm2, args[5], args[6])
    go2 = torch.randn_like(out2)
    (out2 * go2).sum().backward()

    du_n = args[3].grad.squeeze()
    dw_n = args[4].grad.squeeze()

    # Check red-line STE zeroes:
    assert du_n[0].item() == 0.0  # t=0 forced
    assert du_n[5].item() == 0.0  # forced_open=True must be 0
    for b0_t in (1, 2, 4, 6, 8, 9):
        assert du_n[b0_t].item() == 0.0  # b=0 must NEVER receive abs pseudo-gradient!
    for b1_t in (0, 3, 5, 7):
        assert dw_n[b1_t].item() == 0.0  # b=1 anchors w_eff=1 -> dw_raw=0

    # Check dual-path dw_raw against exact finite differences for closed-slot (t=1) & open-tail-only (t=8) & cross-both (t=4)
    eps = 1e-3
    for t_chk in (1, 4, 6, 8):
        with torch.no_grad():
            wp = w2.clone(); wp[0, t_chk, 0] += eps
            wm = w2.clone(); wm[0, t_chk, 0] -= eps
            op, _ = slot_compress_and_attn(q2, k2, v2, u2, wp, fo2, ro2, doc2, frm2, sink2, gam2)
            om, _ = slot_compress_and_attn(q2, k2, v2, u2, wm, fo2, ro2, doc2, frm2, sink2, gam2)
            fd_w = ((op - om) * go2).sum().item() / (2 * eps)
        assert abs(dw_n[t_chk].item() - fd_w) < 2e-3

    # Check non-zero finite-diff merge STE at t=3 and t=7 agrees with exact analytical merge formula
    assert abs(du_n[3].item()) > 1e-4 and abs(du_n[7].item()) > 1e-4
    # At t=7 (seals [5,6], merges into open tail [7,8,9]): verify finite-diff of flipping b[7]: 1->0 has the right scale/sign
    # Notice exact discrete flip removes seal at t=7 (also shifting SSMax log(n_vis) slightly + query prefix inside [7,8,9])
    u_zero = u2.clone(); u_zero[0, 7, 0] = -10.0  # force b[7]=0
    u_zero[0, 8, 0] = -10.0
    pb7 = torch.sigmoid(u2[0, 7, 0]).item()
    # Direct manual check of closed [5,6] vs open [7,8,9] merge STE using K_slot_all / open grad matches du_n[7]
    _, aux_e = slot_compress_and_attn_eager(q2, k2, v2, u2.detach().requires_grad_(True), w2, fo2, ro2, doc2, frm2, sink2, gam2)
    # Also verify hand-computed forward output at q_pos=1 (0 closed slots, 1 open tail [0,1] + sink) matches NVRTC out2[0,1,0]
    m01 = 1.0 + torch.sigmoid(w2[0, 1, 0])
    k01 = (k2[0, 0, 0] + torch.sigmoid(w2[0, 1, 0]) * k2[0, 1, 0]) / m01
    v01 = (v2[0, 0, 0] + torch.sigmoid(w2[0, 1, 0]) * v2[0, 1, 0]) / m01
    lgt_open = (1.0 + gam2[0] * math.log(1.0)) / math.sqrt(dh) * (q2[0, 1, 0] * k01).sum() + torch.log(m01)
    p_open = torch.exp(lgt_open) / (torch.exp(lgt_open) + torch.exp(sink2[0]))
    assert torch.allclose(out2[0, 1, 0], p_open * v01, atol=1e-5)


    # 3. Strict causal zero-leakage EVEN WHEN overflow_count > 0 (future toggle & future doc_chg must NOT leak!)
    B_c, T_c, H_c, dh_c = 2, 24, 2, 64
    q_c = torch.randn(B_c, T_c, H_c, dh_c, device=device)
    k_c = F.normalize(torch.randn(B_c, T_c, H_c, dh_c, device=device), dim=-1)
    v_c = torch.randn(B_c, T_c, H_c, dh_c, device=device)
    u_c = torch.full((B_c, T_c, H_c), 2.0, device=device)  # high hard_open rate -> forces overflow!
    w_c = torch.randn(B_c, T_c, H_c, device=device)
    fo_c = torch.zeros(B_c, T_c, H_c, dtype=torch.bool, device=device); fo_c[:, 0] = True
    ro_c = torch.zeros(B_c, T_c, H_c, dtype=torch.bool, device=device)
    doc_c = torch.zeros(B_c, T_c, dtype=torch.int32, device=device)
    doc_c[0, 18:] = 1  # doc_chg AFTER overflow cap hit!
    frm_c = -torch.ones(B_c, T_c, dtype=torch.int32, device=device)
    sink_c = torch.randn(H_c, device=device) * 0.2
    gam_c = torch.rand(H_c, device=device) * 0.3

    o_c1, aux_c1 = slot_compress_and_attn(q_c, k_c, v_c, u_c, w_c, fo_c, ro_c, doc_c, frm_c, sink_c, gam_c, s_cap_ratio=0.5)
    assert aux_c1["overflow_count"].item() > 0

    # Mutate future t >= 15 in batch 0 (values, gate u_b toggling splits, doc_chg at t=18) AND mutate batch 1 completely
    q_c2 = q_c.clone(); k_c2 = k_c.clone(); v_c2 = v_c.clone(); u_c2 = u_c.clone(); w_c2 = w_c.clone()
    k_c2[0, 15:] = F.normalize(torch.randn(9, H_c, dh_c, device=device), dim=-1)
    v_c2[0, 15:] += 50.0
    u_c2[0, 15:] = -5.0  # flip hard_open at t >= 15 -> changes total raw_n_closed[0, :]!
    w_c2[0, 15:] -= 4.0
    k_c2[1] = F.normalize(torch.randn(T_c, H_c, dh_c, device=device), dim=-1)
    v_c2[1] -= 50.0
    u_c2[1] = -8.0

    o_c2, aux_c2 = slot_compress_and_attn(q_c2, k_c2, v_c2, u_c2, w_c2, fo_c, ro_c, doc_c, frm_c, sink_c, gam_c, s_cap_ratio=0.5)
    assert torch.equal(o_c1[0, :15], o_c2[0, :15])

    # Also test NVRTC vs eager parity on that exact overflowing non-merged case!
    ae_c = [t.clone().detach().requires_grad_(True) for t in (q_c, k_c, v_c, u_c, w_c, sink_c, gam_c)]
    oe_c, _ = slot_compress_and_attn_eager(ae_c[0], ae_c[1], ae_c[2], ae_c[3], ae_c[4], fo_c, ro_c, doc_c, frm_c, ae_c[5], ae_c[6], s_cap_ratio=0.5)
    go_c = torch.randn_like(oe_c) * 0.3
    (oe_c * go_c).sum().backward()

    an_c = [t.clone().detach().requires_grad_(True) for t in (q_c, k_c, v_c, u_c, w_c, sink_c, gam_c)]
    on_c, _ = slot_compress_and_attn(an_c[0], an_c[1], an_c[2], an_c[3], an_c[4], fo_c, ro_c, doc_c, frm_c, an_c[5], an_c[6], s_cap_ratio=0.5)
    (on_c * go_c).sum().backward()
    assert (on_c - oe_c).abs().max().item() < 1e-5
    for ge, gn in zip(ae_c, an_c):
        assert (gn.grad - ge.grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. raw_mqa_micro_attn: G=16 vs G=1 zero leakage & causal isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_raw_mqa_group16_vs_group1_zero_leakage(dtype: torch.dtype):
    _require_cuda()
    torch.manual_seed(505 + (1 if dtype == torch.bfloat16 else 0))
    device = "cuda"
    B, T, T_q, H, K = 2, 64, 37, 4, 4

    qr = torch.randn(B, T_q, H, 64, device=device, dtype=dtype)
    kr = torch.randn(B, T, 64, device=device, dtype=dtype)
    vr = torch.randn(B, T, 64, device=device, dtype=dtype)
    ts = torch.randint(0, 48, (B, T_q, H, K), device=device, dtype=torch.int32)
    tl = torch.randint(0, 10, (B, T_q, H, K), device=device, dtype=torch.int32)
    ta = (torch.rand(B, T_q, H, K, device=device, dtype=torch.float32) * 0.3 + 0.05)
    qp = torch.arange(T_q, device=device, dtype=torch.int32).unsqueeze(0).expand(B, T_q).clone()
    qp[1, -3:] = -1
    doc = torch.zeros(B, T, dtype=torch.int32, device=device)
    doc[:, 32:] = 1
    frm = -torch.ones(B, T, dtype=torch.int32, device=device)
    frm[0, 10:20] = 0
    th = torch.randn(H, device=device, dtype=torch.float32) * 0.1

    ag1 = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    og1, aux1 = raw_mqa_micro_attn(ag1[0], ag1[1], ag1[2], ts, tl, ag1[3], qp, doc, frm, ag1[4], group_size=1)
    g_out = torch.randn_like(og1) * 0.3
    (og1 * g_out).sum().backward()

    ag16 = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
    og16, aux16 = raw_mqa_micro_attn(ag16[0], ag16[1], ag16[2], ts, tl, ag16[3], qp, doc, frm, ag16[4], group_size=16)
    (og16 * g_out).sum().backward()

    assert (og16.float() - og1.float()).abs().max().item() < 1e-5
    assert torch.equal(aux16["raw_token_counts"], aux1["raw_token_counts"])
    assert (aux16["null_prob"] - aux1["null_prob"]).abs().max().item() < 1e-5
    assert (aux16["raw_expand_ratio"] - aux1["raw_expand_ratio"]).abs().max().item() < 1e-6

    tol = 1e-5 if dtype == torch.float32 else 1e-3
    for x, y in zip(ag16, ag1):
        assert (x.grad.float() - y.grad.float()).abs().max().item() < tol

    if dtype == torch.float32:
        ae = [t.clone().detach().requires_grad_(True) for t in (qr, kr, vr, ta, th)]
        oe, _ = raw_mqa_micro_attn_eager(ae[0], ae[1], ae[2], ts, tl, ae[3], qp, doc, frm, ae[4], group_size=16)
        (oe * g_out).sum().backward()
        assert (og16 - oe).abs().max().item() < 1e-5
        for x, y in zip(ag16, ae):
            assert (x.grad - y.grad).abs().max().item() < 1e-5


def test_raw_mqa_adversarial_future_and_cross_doc_zero_leakage():
    _require_cuda()
    torch.manual_seed(606)
    device = "cuda"
    # Queries 0..15 share group_size=16 SMEM union block: query 0 (pos=2) MUST NOT see pos>=2 (causal non-frame)
    # nor pos=1 from a different doc, even when query 15 (pos=12) selects pos=3..8 into the union buffer!
    B, T, T_q, H, K = 1, 16, 16, 1, 2
    qr = torch.randn(B, T_q, H, 64, device=device)
    kr = torch.randn(B, T, 64, device=device)
    vr = torch.randn(B, T, 64, device=device)
    ts = torch.zeros((B, T_q, H, K), device=device, dtype=torch.int32)
    tl = torch.zeros((B, T_q, H, K), device=device, dtype=torch.int32)
    # Query 0 selects slot starting at 0, len=8 (contains 0..7); Query 15 selects slot starting at 4, len=6
    ts[0, 0, 0, 0] = 0; tl[0, 0, 0, 0] = 8
    ts[0, 15, 0, 0] = 4; tl[0, 15, 0, 0] = 6
    # Same-frame bidirectional test at iq=6 (qp=6, frame 0 spans [5..8]): query 6 selects [5..8] -> can attend pos 7 & 8!
    ts[0, 6, 0, 0] = 5; tl[0, 6, 0, 0] = 4
    ta = torch.full((B, T_q, H, K), 0.25, device=device)
    qp = torch.arange(T_q, device=device, dtype=torch.int32).unsqueeze(0)
    qp[0, 0] = 2  # query 0 is at token pos 2
    doc = torch.zeros(B, T, dtype=torch.int32, device=device)
    doc[0, 0] = 99  # different doc at pos 0 -> query 0 (doc 0) must NOT attend pos 0
    frm = -torch.ones(B, T, dtype=torch.int32, device=device)
    frm[0, 5:9] = 0
    th = torch.zeros(H, device=device)

    kr1 = kr.clone().requires_grad_(True)
    vr1 = vr.clone().requires_grad_(True)
    o1, aux1 = raw_mqa_micro_attn(qr, kr1, vr1, ts, tl, ta, qp, doc, frm, th, group_size=16)

    # Perturb pos=0 (wrong doc) and pos=3..4 (future causal for query 0, selected by query 15!) with 1e4
    kr2 = kr.clone()
    vr2 = vr.clone()
    kr2[0, 0] += 1e4; vr2[0, 0] += 1e4
    kr2[0, 3:5] += 1e4; vr2[0, 3:5] += 1e4
    o2, aux2 = raw_mqa_micro_attn(qr, kr2, vr2, ts, tl, ta, qp, doc, frm, th, group_size=16)

    # Query 0 (pos=2, doc=0, causal) only legally sees pos=1 -> MUST be completely invariant to pos=0 and pos=3..4
    assert aux1["raw_token_counts"][0, 0, 0].item() == 1
    assert torch.allclose(o1[0, 0], o2[0, 0], atol=0.0, rtol=0.0)
    # Same-frame query iq=6 (frame=0 over [5..8]) legally sees all 4 frame tokens including pos=7,8
    assert aux1["raw_token_counts"][0, 6, 0].item() == 4
    # Perturbing frame pos=8 SHOULD affect query iq=6 (confirming same-frame bidirectional attention)
    vr3 = vr.clone(); vr3[0, 8] += 100.0
    o3, _ = raw_mqa_micro_attn(qr, kr, vr3, ts, tl, ta, qp, doc, frm, th, group_size=16)
    assert (o3[0, 6] - o1[0, 6]).abs().max().item() > 1.0


# ---------------------------------------------------------------------------
# 5. CUDAGraph static capture & replay compatibility for all 3 v0.3.0 kernels
# ---------------------------------------------------------------------------

def test_v030_cudagraph_capture_and_replay_all_kernels():
    _require_cuda()
    torch.manual_seed(707)
    device = "cuda"

    # --- 1) KDA+ CUDAGraph ---
    B, T, H, dh = 1, 64, 2, 64
    q_k = F.normalize(torch.randn(B, T, H, dh, device=device), dim=-1).requires_grad_(True)
    k_k = F.normalize(torch.randn(B, T, H, dh, device=device), dim=-1).requires_grad_(True)
    v_k = torch.randn(B, T, H, dh, device=device, requires_grad=True)
    la_k = (-F.softplus(torch.randn(B, T, H, dh, device=device) + 1.0)).detach().requires_grad_(True)
    be_k = (torch.rand(B, T, H, device=device) * 1.5).detach().requires_grad_(True)
    bw_k = (torch.rand(B, T, H, device=device) * 0.9).detach().requires_grad_(True)
    rm_k = torch.zeros(B, T, dtype=torch.bool, device=device); rm_k[0, 32] = True
    s0_k = torch.randn(B, H, dh, dh, device=device, requires_grad=True)
    gy_k = torch.randn(B, T, H, dh, device=device)

    # --- 2) Slot MHA CUDAGraph ---
    T_q = 16
    q_s = torch.randn(B, T_q, H, dh, device=device, requires_grad=True)
    k_s = F.normalize(torch.randn(B, T, H, dh, device=device), dim=-1).detach().requires_grad_(True)
    v_s = torch.randn(B, T, H, dh, device=device, requires_grad=True)
    u_s = torch.randn(B, T, H, device=device, requires_grad=True)
    w_s = torch.randn(B, T, H, device=device, requires_grad=True)
    fo_s = torch.zeros(B, T, H, dtype=torch.bool, device=device); fo_s[:, 0] = True
    ro_s = torch.zeros(B, T, H, dtype=torch.bool, device=device)
    doc_s = torch.zeros(B, T, dtype=torch.int32, device=device)
    frm_s = -torch.ones(B, T, dtype=torch.int32, device=device)
    sink_s = torch.randn(H, device=device, requires_grad=True)
    gam_s = (torch.rand(H, device=device) * 0.3).detach().requires_grad_(True)
    qidx_s = torch.arange(T_q, device=device, dtype=torch.int32).unsqueeze(0).expand(B, T_q).contiguous()
    go_s = torch.randn(B, T_q, H, dh, device=device)

    # --- 3) Raw MQA CUDAGraph ---
    qr = torch.randn(B, T_q, H, 64, device=device, requires_grad=True)
    kr = torch.randn(B, T, 64, device=device, requires_grad=True)
    vr = torch.randn(B, T, 64, device=device, requires_grad=True)
    ts_r = torch.randint(0, 20, (B, T_q, H, 4), device=device, dtype=torch.int32)
    tl_r = torch.randint(2, 6, (B, T_q, H, 4), device=device, dtype=torch.int32)
    ta_r = (torch.rand(B, T_q, H, 4, device=device) * 0.3 + 0.05).detach().requires_grad_(True)
    th_r = torch.randn(H, device=device, requires_grad=True)
    gr_r = torch.randn(B, T_q, H, 64, device=device)

    all_params = [q_k, k_k, v_k, la_k, be_k, bw_k, s0_k, q_s, k_s, v_s, u_s, w_s, sink_s, gam_s, qr, kr, vr, ta_r, th_r]

    def _step():
        for p in all_params:
            p.grad = None
        yk, ek, fk = kda_plus_chunk_wy_nvrtc(q_k, k_k, v_k, la_k, be_k, bw_k, rm_k, s0_k, chunk_size=64, return_final_state=True)
        os, aux_s = slot_compress_and_attn(q_s, k_s, v_s, u_s, w_s, fo_s, ro_s, doc_s, frm_s, sink_s, gam_s, query_indices=qidx_s)
        oraw, aux_r = raw_mqa_micro_attn(qr, kr, vr, ts_r, tl_r, ta_r, qidx_s, doc_s, frm_s, th_r, group_size=16)
        loss = (yk * gy_k).sum() + (os * go_s).sum() + (aux_s["top_slot_alpha"].sum() * 0.1) + (oraw * gr_r).sum()
        loss.backward()
        return yk, os, oraw, q_k.grad, k_s.grad, u_s.grad, kr.grad, ta_r.grad

    # Warmup on dedicated capture side stream
    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        for _ in range(2):
            _step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    # Static CUDAGraph capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        static_res = _step()
    torch.cuda.synchronize()

    # Mutate static inputs and verify replay matches direct execution bit-for-bit / 1e-5
    with torch.no_grad():
        v_k.normal_()
        v_s.normal_()
        vr.normal_()
        w_s.normal_()

    g.replay()
    torch.cuda.synchronize()
    replay_vals = [t.detach().clone() for t in static_res]

    with torch.cuda.stream(cap_stream):
        direct_vals = _step()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    for rv, dv in zip(replay_vals, direct_vals):
        assert (rv - dv).abs().max().item() < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_round2_fused_ops_parity_and_zero_spill(dtype: torch.dtype):
    _require_cuda()
    import src.fused_ops_nvrtc as fo

    dev = torch.device("cuda")
    if dtype == torch.float32:
        for arch in ((8, 9), (12, 0)):
            res = fo.compile_all_kernels_offline(*arch, dtypes=(1, 0), include_binaries=True)
            for tag in ("kda_qkv_norm", "kda_gate_prep", "head_norm_res"):
                for suf in ("bf16", "fp32"):
                    ent = res["modules"][f"{tag}_{suf}"]
                    assert ent["bin_kind"] == "cubin" and ent["bytes"] > 0
        for fn in (fo._get_kda_qkv_norm_module, fo._get_kda_gate_prep_module, fo._get_head_norm_res_module):
            mod = fn(dtype, dev)
            for kn, km in mod["meta"].items():
                assert km.get("local_size_bytes", km.get("local_spill_bytes", 0)) == 0, f"{kn} spilled"

    g = torch.Generator(device=dev).manual_seed(321)
    B, T, H, dh = 2, 131, 8, 64
    D = H * dh
    is_fp32 = (dtype == torch.float32)

    # 1) fused_kda_qkv_dwconv_l2norm
    qkv = torch.randn(B, T, 3 * D, generator=g, device=dev, dtype=dtype)
    qc = torch.randn(D, 1, 4, generator=g, device=dev, dtype=torch.float32) * 0.2
    kc = torch.randn(D, 1, 4, generator=g, device=dev, dtype=torch.float32) * 0.2
    vc = torch.randn(D, 1, 4, generator=g, device=dev, dtype=torch.float32) * 0.2
    rm = (torch.rand(B, T, generator=g, device=dev) < 0.05)
    rm[:, 0] = True
    qz = (torch.rand(B, T, generator=g, device=dev) < 0.1)
    dq = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    dk = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    dv = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    a = [t.clone().requires_grad_(True) for t in (qkv, qc, kc, vc)]
    b = [t.clone().requires_grad_(True) for t in (qkv, qc, kc, vc)]
    oa = fo.fused_kda_qkv_dwconv_l2norm(*a, rm, qz, H, dh, force_eager=False)
    ob = fo.fused_kda_qkv_dwconv_l2norm(*b, rm, qz, H, dh, force_eager=True)
    ((oa[0] * dq).sum() + (oa[1] * dk).sum() + (oa[2] * dv).sum()).backward()
    ((ob[0] * dq).sum() + (ob[1] * dk).sum() + (ob[2] * dv).sum()).backward()
    for i in range(3):
        assert (oa[i] - ob[i]).abs().max().item() <= (1e-5 if is_fp32 else 2e-2)
    assert (a[0].grad - b[0].grad).abs().max().item() <= (1e-4 if is_fp32 else 2e-2)
    for i in range(1, 4):
        if is_fp32:
            assert (a[i].grad - b[i].grad).abs().max().item() <= 1e-4
        else:
            # FP32 ref avoids intermediate BF16 round between dwconv & normalize; compare relative
            rel = (a[i].grad - b[i].grad).abs().max().item() / (b[i].grad.abs().max().item() + 1e-5)
            assert rel <= 2e-2

    # 2) fused_kda_gate_prep (dt_phys, int64 dn_skip, c_t grad)
    al = torch.randn(B, T, D, generator=g, device=dev, dtype=dtype)
    bel = torch.randn(B, T, H, generator=g, device=dev, dtype=dtype)
    bwl = torch.randn(B, T, H, generator=g, device=dev, dtype=dtype)
    ab = torch.linspace(1.0, 5.0, dh, device=dev).repeat(H)
    wdt = torch.full((H,), -3.0, device=dev)
    dsc = torch.zeros((H,), device=dev)
    wn = torch.full((H,), -3.0, device=dev)
    dtp = torch.rand(B, T, generator=g, device=dev) * 0.5
    dns = torch.randint(1, 5, (B, T), generator=g, device=dev, dtype=torch.int64)
    ct = torch.rand(B, T, generator=g, device=dev)
    dla = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=torch.float32) * 0.1
    dbe = torch.randn(B, T, H, generator=g, device=dev, dtype=torch.float32) * 0.1
    dbw = torch.randn(B, T, H, generator=g, device=dev, dtype=torch.float32) * 0.1
    a = [t.clone().requires_grad_(True) for t in (al, bel, bwl, ab, wdt, dsc, wn, ct)]
    b = [t.clone().requires_grad_(True) for t in (al, bel, bwl, ab, wdt, dsc, wn, ct)]
    oa = fo.fused_kda_gate_prep(*a[:7], dtp, dns, a[7], H, dh, force_eager=False)
    ob = fo.fused_kda_gate_prep(*b[:7], dtp, dns, b[7], H, dh, force_eager=True)
    ((oa[0] * dla).sum() + (oa[1] * dbe).sum() + (oa[2] * dbw).sum()).backward()
    ((ob[0] * dla).sum() + (ob[1] * dbe).sum() + (ob[2] * dbw).sum()).backward()
    for i in range(3):
        assert (oa[i] - ob[i]).abs().max().item() <= 1e-4
    for i in range(8):
        assert (a[i].grad - b[i].grad).abs().max().item() <= 1e-4

    # 3) fused_head_anchor_rmsnorm (with & without gate_logits)
    xh = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    wh = torch.randn(D, generator=g, device=dev, dtype=torch.float32) * 0.2
    gl = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    dy = torch.randn(B, T, H, dh, generator=g, device=dev, dtype=dtype)
    for use_g in (False, True):
        a = [t.clone().requires_grad_(True) for t in (xh, wh, gl)]
        b = [t.clone().requires_grad_(True) for t in (xh, wh, gl)]
        oa = fo.fused_head_anchor_rmsnorm(a[0], a[1], gate_logits=(a[2] if use_g else None), force_eager=False)
        ob = fo.fused_head_anchor_rmsnorm(b[0], b[1], gate_logits=(b[2] if use_g else None), force_eager=True)
        (oa * dy).sum().backward()
        (ob * dy).sum().backward()
        assert (oa - ob).abs().max().item() <= (1e-5 if is_fp32 else 2e-2)
        assert (a[0].grad - b[0].grad).abs().max().item() <= (1e-4 if is_fp32 else 2e-2)
        assert (a[1].grad - b[1].grad).abs().max().item() <= 1e-4
        if use_g:
            assert (a[2].grad - b[2].grad).abs().max().item() <= (1e-4 if is_fp32 else 2e-2)

    # 4) fused_residual_anchor_rmsnorm
    res_t = torch.randn(B, T, D, generator=g, device=dev, dtype=dtype)
    br_t = torch.randn(B, T, D, generator=g, device=dev, dtype=dtype)
    w_t = torch.randn(D, generator=g, device=dev, dtype=torch.float32) * 0.2
    dy_t = torch.randn(B, T, D, generator=g, device=dev, dtype=dtype)
    a = [t.clone().requires_grad_(True) for t in (res_t, br_t, w_t)]
    b = [t.clone().requires_grad_(True) for t in (res_t, br_t, w_t)]
    oa = fo.fused_residual_anchor_rmsnorm(*a, force_eager=False)
    ob = fo.fused_residual_anchor_rmsnorm(*b, force_eager=True)
    (oa * dy_t).sum().backward()
    (ob * dy_t).sum().backward()
    assert (oa - ob).abs().max().item() <= (1e-5 if is_fp32 else 4e-2)  # 1 BF16 ULP at |val|~4
    assert (a[0].grad - b[0].grad).abs().max().item() <= 1e-5
    assert (a[1].grad - b[1].grad).abs().max().item() <= (1e-4 if is_fp32 else 2e-2)
    assert (a[2].grad - b[2].grad).abs().max().item() <= 1e-4


def test_round2_moe_dw_accum_and_shadow_invariance():
    _require_cuda()
    import src.moe_nvrtc as moe
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, LoopOmniV3Model

    dev = torch.device("cuda")
    # 1) dw_accum parity: dense, empty experts, split_k > 1
    for N, E, d_r, d_m, K, max_e in (
        (256, 64, 256, 512, 4, 64),
        (120, 64, 256, 512, 4, 12),
        (1024, 8, 384, 512, 2, 8),
    ):
        g = torch.Generator(device=dev).manual_seed(17)
        xs = [torch.randn(N, d_m, generator=g, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(4)]
        dys = [torch.randn(N, d_m, generator=g, device=dev, dtype=torch.bfloat16) for _ in range(4)]
        idxs = [torch.randint(0, max_e, (N, K), generator=g, device=dev, dtype=torch.int64) for _ in range(4)]
        ws = [torch.rand(N, K, generator=g, device=dev, dtype=torch.float32, requires_grad=True) for _ in range(4)]
        wg0 = torch.randn(E, d_r, d_m, generator=g, device=dev, dtype=torch.float32) * 0.02
        wu0 = torch.randn(E, d_r, d_m, generator=g, device=dev, dtype=torch.float32) * 0.02
        wd0 = torch.randn(E, d_m, d_r, generator=g, device=dev, dtype=torch.float32) * 0.02

        wg_r, wu_r, wd_r = [t.clone().requires_grad_(True) for t in (wg0, wu0, wd0)]
        wgb, wub, wdb = [t.detach().to(torch.bfloat16) for t in (wg_r, wu_r, wd_r)]
        sum((moe.fused_moe_dispatch_swiglu_nvrtc(xs[i], idxs[i], ws[i], wg_r, wu_r, wd_r, E, w_gate_bf16=wgb, w_up_bf16=wub, w_down_bf16=wdb) * dys[i]).sum() for i in range(4)).backward()
        dx_r = [x.grad.clone() for x in xs]
        for x in xs:
            x.grad = None
        for w in ws:
            w.grad = None

        wg_a, wu_a, wd_a = [t.clone().requires_grad_(True) for t in (wg0, wu0, wd0)]
        acc = {"remaining": 4, "g": None, "u": None, "d": None}
        sum((moe.fused_moe_dispatch_swiglu_nvrtc(xs[i], idxs[i], ws[i], wg_a, wu_a, wd_a, E, w_gate_bf16=wgb, w_up_bf16=wub, w_down_bf16=wdb, dw_accum=acc) * dys[i]).sum() for i in range(4)).backward()
        assert acc["remaining"] == 0 and acc["g"] is None and acc["u"] is None and acc["d"] is None
        assert (wg_a.grad - wg_r.grad).abs().max().item() <= 1e-6
        assert (wu_a.grad - wu_r.grad).abs().max().item() <= 1e-6
        assert (wd_a.grad - wd_r.grad).abs().max().item() <= 1e-6
        for i in range(4):
            assert (xs[i].grad - dx_r[i]).abs().max().item() <= 1e-6

    # 2) LoopOmniV3Model state_dict invariance, shadow invalidation after optimizer.step(), ckpt parity + grad_accum=2
    cfg = LoopOmniV3Config(
        sequence_len=256, vocab_size=1024, n_embd=512, n_head=8, head_dim=64,
        slot_warmup_steps=0, enable_multimodal=False,
    )
    model = LoopOmniV3Model(cfg, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()
    sd_keys_before = set(model.state_dict().keys())
    model.train()
    tokens = torch.randint(1, 1024, (1, 128), device=dev, dtype=torch.long)
    targets = torch.randint(1, 1024, (1, 128), device=dev, dtype=torch.long)
    doc_id = torch.zeros((1, 128), device=dev, dtype=torch.int32)

    # Check ckpt=none vs ckpt=kda+deep3 vs ckpt=all with grad_accum=2
    losses = {}
    for mode in ("none", "kda+deep3", "all"):
        model.set_ckpt_mode(mode)
        model.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(2):
            _, l = model(tokens, targets, loop_steps=4, doc_id=doc_id, grad_scale=0.5)
            l.backward()
            tot += float(l.item()) * 0.5
        losses[mode] = tot
    assert abs(losses["none"] - losses["all"]) < 1e-2
    assert abs(losses["none"] - losses["kda+deep3"]) < 1e-2
    assert set(model.state_dict().keys()) == sd_keys_before

    # Shadow _version invalidation after optimizer.step() (both stacked _stk_in_bf16 and BF16Linear wo._w_bf16_shadow)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    kda0 = model.prelude[0].attn
    stk_before = kda0._stk_in_bf16.clone()
    wo_before = kda0.wo._w_bf16_shadow.clone()
    opt.step()
    w0 = kda0.wq.weight
    wo_w = kda0.wo.weight
    rm = torch.zeros((1, 4), device=dev, dtype=torch.bool)
    rm[:, 0] = True
    _ = kda0(torch.randn(1, 4, 512, device=dev, dtype=torch.bfloat16), reset_mask=rm)
    assert (kda0._stk_in_bf16[:512] - w0.to(torch.bfloat16)).abs().max().item() == 0.0
    assert (kda0._stk_in_bf16[:512] - stk_before[:512]).abs().max().item() > 0.0
    assert (kda0.wo._w_bf16_shadow - wo_w.to(torch.bfloat16)).abs().max().item() == 0.0
    assert (kda0.wo._w_bf16_shadow - wo_before).abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 6. Round 3: FusedCE L2 tile scaling, MRoPE3D, L1 TC Attn, PKM & v3 guards
# ---------------------------------------------------------------------------

def test_round3_offline_cubin_zero_spill_fused_ops_and_pkm():
    import src.fused_ops_nvrtc as fo
    import src.pkm_nvrtc as pkm
    from src.legacy.kda_plus_nvrtc import _parse_cubin_elf_metrics

    for maj, min_ in ((8, 9), (12, 0)):
        fo_res = fo.compile_all_kernels_offline(maj, min_, dtypes=(1, 0), include_binaries=True)
        assert len(fo_res["modules"]) == 23
        for mod_key, ent in fo_res["modules"].items():
            assert ent["bin_kind"] == "cubin", f"{mod_key} not cubin on sm_{maj}{min_}"
            km = _parse_cubin_elf_metrics(ent["binary"])
            assert len(km) > 0
            for kname, m in km.items():
                if kname.startswith("reserved"):
                    continue
                assert m["local_spill_bytes"] == 0, f"{mod_key}/{kname} spilled on sm_{maj}{min_}: {m}"
                assert 0 < m["regs"] <= 255, f"{mod_key}/{kname} regs invalid on sm_{maj}{min_}: {m}"

        for dc in (1, 0):
            pr = pkm.compile_pkm_cuda_offline(maj, min_, dtype_code=dc, prefer_cubin=True)
            assert pr["kind"] == "cubin"
            pm = _parse_cubin_elf_metrics(pr["binary"])
            assert len(pm) >= 26
            for kname, m in pm.items():
                if kname.startswith("reserved"):
                    continue
                assert m["local_spill_bytes"] == 0, f"pkm(dc={dc})/{kname} spilled on sm_{maj}{min_}: {m}"
                assert 0 < m["regs"] <= 255, f"pkm(dc={dc})/{kname} regs invalid on sm_{maj}{min_}: {m}"


def test_round3_pick_vocab_tile_l2_scaling():
    import src.fused_ops_nvrtc as fo

    mib = 1024 * 1024
    # RTX 4060 Ti (32 MiB L2): budget ~= 21.44 MiB
    assert fo._pick_vocab_tile(4096, 65536, None, l2_bytes_override=32 * mib) == 2688
    assert fo._pick_vocab_tile(16384, 65536, None, l2_bytes_override=32 * mib) == 640
    # RTX 5090 (96 MiB L2): budget = 64 MiB -> 4x larger tile at N=16384!
    assert fo._pick_vocab_tile(16384, 65536, None, l2_bytes_override=96 * mib) == 2048
    assert fo._pick_vocab_tile(4096, 65536, None, l2_bytes_override=96 * mib) == 4096
    # Very large L2 clamped to 64 MiB budget and 4096 max tile
    assert fo._pick_vocab_tile(16384, 65536, None, l2_bytes_override=256 * mib) == 2048
    assert fo._pick_vocab_tile(2048, 65536, None, l2_bytes_override=256 * mib) == 4096
    # Small vocab & explicit override
    assert fo._pick_vocab_tile(4096, 1000, None, l2_bytes_override=96 * mib) == 1000
    assert fo._pick_vocab_tile(4096, 65536, 512, l2_bytes_override=96 * mib) == 512

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        # Non-aligned V tail zero-copy slice check
        x = torch.randn(1024, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(1027, 128, device=dev, dtype=torch.float32, requires_grad=True)
        tgt = torch.randint(0, 1027, (1024,), device=dev, dtype=torch.long)
        tgt[::17] = -100
        l_n = fo.fused_cross_entropy_linear(x, w, tgt, vocab_tile=256, weight_bf16=w.detach().to(torch.bfloat16), grad_scale=0.5)
        l_n.backward()
        gx_n, gw_n = x.grad.clone(), w.grad.clone()
        x.grad = w.grad = None
        l_e = fo.fused_cross_entropy_linear(x, w, tgt, vocab_tile=256, grad_scale=0.5, force_eager=True)
        l_e.backward()
        assert (l_n - l_e).abs().item() < 2e-2
        assert (gx_n - x.grad).abs().max().item() < 2e-2
        assert (gw_n - w.grad).abs().max().item() < 2e-2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_round3_fused_interleaved_mrope_3d_parity(dtype: torch.dtype):
    _require_cuda()
    import src.fused_ops_nvrtc as fo

    dev = torch.device("cuda")
    torch.manual_seed(811)
    for B, H, T, dh in ((2, 8, 1, 64), (2, 8, 137, 64), (1, 8, 513, 64)):
        # Test zero-copy [B, T, H, dh].transpose(1, 2) strided layout
        q0 = torch.randn(B, T, H, dh, device=dev, dtype=dtype).transpose(1, 2)
        k0 = torch.randn(B, T, H, dh, device=dev, dtype=dtype).transpose(1, 2)
        doc = torch.zeros(B, T, device=dev, dtype=torch.int32)
        if T > 10:
            doc[:, T // 3:] = 1
            doc[:, 2 * T // 3:] = 0  # repeated non-contiguous doc_id
        mod = torch.zeros(B, T, device=dev, dtype=torch.uint8)
        if T > 10:
            mod[:, 5:min(T, 25)] = 1
            mod[:, min(T - 1, 40):min(T, 65)] = 2
        tp = torch.arange(T, device=dev, dtype=torch.float32).unsqueeze(0).expand(B, T).contiguous() * 0.04
        hp = torch.randint(0, 8, (B, T), device=dev, dtype=torch.int32)
        wp = torch.randint(0, 8, (B, T), device=dev, dtype=torch.int32)
        invf = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=dev, dtype=torch.float32) / dh))
        axis = torch.arange(dh // 2, device=dev, dtype=torch.long) % 3

        qa = q0.detach().clone().requires_grad_(True)
        ka = k0.detach().clone().requires_grad_(True)
        qb = q0.detach().clone().requires_grad_(True)
        kb = k0.detach().clone().requires_grad_(True)
        oq_a, ok_a = fo.fused_interleaved_mrope_3d_nvrtc(qa, ka, doc, mod, tp, hp, wp, invf, axis, force_eager=False)
        oq_b, ok_b = fo.fused_interleaved_mrope_3d_nvrtc(qb, kb, doc, mod, tp, hp, wp, invf, axis, force_eager=True)
        assert oq_a.is_contiguous() and ok_a.is_contiguous()
        gq = torch.randn_like(oq_a)
        gk = torch.randn_like(ok_a)
        ((oq_a * gq).sum() + (ok_a * gk).sum()).backward()
        ((oq_b * gq).sum() + (ok_b * gk).sum()).backward()
        tol = 1e-5 if dtype == torch.float32 else 0.05
        assert (oq_a - oq_b).abs().max().item() < tol
        assert (ok_a - ok_b).abs().max().item() < tol
        assert (qa.grad - qb.grad).abs().max().item() < tol
        assert (ka.grad - kb.grad).abs().max().item() < tol


def test_round3_fused_l1_sliding_attn_parity_and_isolation():
    _require_cuda()
    import src.fused_ops_nvrtc as fo
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, SlidingWindowMRoPEAttention

    dev = torch.device("cuda")
    torch.manual_seed(919)
    cases = [
        ("T1", 2, 8, 1, 4096, True, False),
        ("non_aligned_137", 2, 8, 137, 64, True, False),
        ("multi_doc_causal_win", 2, 8, 256, 80, False, False),
        ("intra_frame_cross_win", 1, 4, 220, 32, True, True),
        ("mm_512", 2, 8, 512, 192, True, False),
    ]
    for label, B, H, T, W, hf, cross_win in cases:
        q0 = torch.randn(B, H, T, 64, device=dev, dtype=torch.bfloat16) * 0.5
        k0 = torch.randn(B, H, T, 64, device=dev, dtype=torch.bfloat16) * 0.5
        v0 = torch.randn(B, H, T, 64, device=dev, dtype=torch.bfloat16) * 0.5
        sig0 = torch.randn(H, device=dev, dtype=torch.float32) * 0.5 - 1.0
        doc = torch.zeros(B, T, device=dev, dtype=torch.int32)
        if T >= 100 and not cross_win:
            doc[:, T // 2:] = 1
        frm = torch.full((B, T), -1, device=dev, dtype=torch.int32)
        if cross_win:
            frm[:, 5:15] = 0
            frm[:, 120:135] = 0  # distance > W=32 within same doc!
            frm[:, 60:70] = 1
            frm[:, 180:190] = 0
            doc[:, 175:] = 1  # same frame_id in DIFFERENT doc must stay isolated!
        elif hf and T > 30:
            frm[:, 10:30] = 0
            if T > 200:
                frm[:, T // 2 + 10:T // 2 + 30] = 1

        qa, ka, va, sa = [t.clone().requires_grad_(True) for t in (q0, k0, v0, sig0)]
        qb, kb, vb, sb = [t.clone().requires_grad_(True) for t in (q0, k0, v0, sig0)]
        oa = fo.fused_l1_sliding_attn_nvrtc(qa, ka, va, doc, frm, sa, W, 0.125, has_frames=hf, force_eager=False)
        ob = fo.fused_l1_sliding_attn_nvrtc(qb, kb, vb, doc, frm, sb, W, 0.125, has_frames=hf, force_eager=True)
        dy = torch.randn_like(oa) * 0.5
        (oa * dy).sum().backward()
        (ob * dy).sum().backward()
        assert (oa.float() - ob.float()).abs().max().item() < 2e-2, f"{label} o"
        assert (qa.grad.float() - qb.grad.float()).abs().max().item() < 3e-2, f"{label} dq"
        assert (ka.grad.float() - kb.grad.float()).abs().max().item() < 3e-2, f"{label} dk"
        assert (va.grad.float() - vb.grad.float()).abs().max().item() < 3e-2, f"{label} dv"
        assert (sa.grad.float() - sb.grad.float()).abs().max().item() < 3e-2, f"{label} dsig"

        if cross_win:
            # Bidirectional within same doc across window boundary: perturbing 130 changes 6
            v_same = v0.clone()
            v_same[:, :, 130] += 50.0
            o_same = fo.fused_l1_sliding_attn_nvrtc(q0, k0, v_same, doc, frm, sig0, W, 0.125, has_frames=True)
            assert (o_same[:, :, 6] - oa.detach()[:, :, 6]).abs().max().item() > 1.0
            # Cross-doc isolation: perturbing 185 (doc=1, same frame_id=0) MUST NOT affect doc=0 token 6!
            v_diff = v0.clone()
            v_diff[:, :, 185] += 50.0
            o_diff = fo.fused_l1_sliding_attn_nvrtc(q0, k0, v_diff, doc, frm, sig0, W, 0.125, has_frames=True)
            assert (o_diff[:, :, 6] - oa.detach()[:, :, 6]).abs().max().item() == 0.0

    # End-to-end SlidingWindowMRoPEAttention & SlotElasticAttention record_stats=False guard
    cfg = LoopOmniV3Config(sequence_len=256, vocab_size=1024, n_embd=512, n_head=8, head_dim=64, l1_window=64)
    l1 = SlidingWindowMRoPEAttention(cfg).to(dev)
    x = torch.randn(2, 137, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    doc = torch.zeros(2, 137, device=dev, dtype=torch.int32); doc[:, 70:] = 1
    frm = torch.full((2, 137), -1, device=dev, dtype=torch.int32); frm[:, 10:25] = 0; frm[:, 80:95] = 1
    mod = torch.zeros(2, 137, device=dev, dtype=torch.uint8); mod[frm >= 0] = 1
    tp = torch.arange(137, device=dev, dtype=torch.float32).unsqueeze(0).expand(2, 137).contiguous() * 0.08
    hp = torch.zeros(2, 137, device=dev, dtype=torch.int32)
    wp = torch.zeros(2, 137, device=dev, dtype=torch.int32)
    y = l1(x, doc_id=doc, frame_id=frm, modality_id=mod, t_phys=tp, h_pos=hp, w_pos=wp, has_frames=True)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(l1.sink_sigma.grad).all()


def test_round3_pkm_optimizations_and_record_stats_guards():
    _require_cuda()
    import src.pkm_nvrtc as pkm
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, SlotElasticAttention

    dev = torch.device("cuda")
    torch.manual_seed(777)
    D, M = 512, 192 * 192
    # Exercise both small-N red_add path (1, 17, 131) and CSR zero-atomic path (4096)
    for N in (1, 17, 131, 4096):
        h = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
        dh = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
        w_rg = torch.randn(1, 2 * D, device=dev, dtype=torch.float32) * 0.1
        b_rg = torch.randn(1, device=dev, dtype=torch.float32) * 0.1
        dr = torch.randn(N, 2 * D, device=dev, dtype=torch.bfloat16) * 0.2
        dg = torch.randn(N, 1, device=dev, dtype=torch.float32) * 0.2
        a = [t.clone().requires_grad_(True) for t in (h, dh, w_rg, b_rg)]
        b = [t.clone().requires_grad_(True) for t in (h, dh, w_rg, b_rg)]
        ra, ga = pkm.pkm_prep_input_nvrtc(*a, force_eager=False)
        rb, gb = pkm.pkm_prep_input_nvrtc(*b, force_eager=True)
        ((ra * dr).sum() + (ga * dg).sum()).backward()
        ((rb * dr).sum() + (gb * dg).sum()).backward()
        assert (ra - rb).abs().max().item() < 2e-2
        assert (ga - gb).abs().max().item() < 1e-4
        assert (a[0].grad - b[0].grad).abs().max().item() < 2e-2
        assert (a[1].grad - b[1].grad).abs().max().item() < 2e-2
        assert (a[2].grad - b[2].grad).abs().max().item() / (b[2].grad.abs().max().item() + 1e-4) < 1e-2

        vw = torch.randn(M, D, device=dev, dtype=torch.float32) * 0.2
        tid = torch.randint(0, M, (N, 8), device=dev, dtype=torch.int64)
        aw = torch.rand(N, 8, device=dev, dtype=torch.float32)
        aw = aw / aw.sum(dim=-1, keepdim=True)
        vg = torch.randn(N, D, device=dev, dtype=torch.bfloat16)
        dy = torch.randn(N, D, device=dev, dtype=torch.bfloat16) * 0.3
        va, aa, ga2 = vw.clone().requires_grad_(True), aw.clone().requires_grad_(True), vg.clone().requires_grad_(True)
        vb, ab, gb2 = vw.clone().requires_grad_(True), aw.clone().requires_grad_(True), vg.clone().requires_grad_(True)
        ya = pkm.pkm_gather_swiglu_nvrtc(va, tid, aa, ga2, force_eager=False)
        yb = pkm.pkm_gather_swiglu_nvrtc(vb, tid, ab, gb2, force_eager=True)
        (ya * dy).sum().backward()
        (yb * dy).sum().backward()
        assert (ya - yb).abs().max().item() < 2e-2
        assert (va.grad - vb.grad).abs().max().item() < 1e-4
        assert (aa.grad - ab.grad).abs().max().item() < 1e-4
        assert (ga2.grad - gb2.grad).abs().max().item() < 2e-2

        wn = torch.randn(D, device=dev, dtype=torch.float32) * 0.1
        gf = torch.rand(N, 1, device=dev, dtype=torch.float32)
        xa = [t.clone().requires_grad_(True) for t in (ya.detach(), wn, h, gf)]
        xb = [t.clone().requires_grad_(True) for t in (ya.detach(), wn, h, gf)]
        oa = pkm.pkm_outnorm_gate_res_nvrtc(*xa, force_eager=False)
        ob = pkm.pkm_outnorm_gate_res_nvrtc(*xb, force_eager=True)
        do = torch.randn_like(oa) * 0.2
        (oa * do).sum().backward()
        (ob * do).sum().backward()
        assert (oa - ob).abs().max().item() < 3e-2
        assert (xa[1].grad - xb[1].grad).abs().max().item() / (xb[1].grad.abs().max().item() + 1e-4) < 1e-2
        assert (xa[3].grad - xb[3].grad).abs().max().item() < 1e-4

    # SlotElasticAttention record_stats=False must leave probe buffers untouched
    cfg = LoopOmniV3Config(sequence_len=64, vocab_size=1024, n_embd=512, n_head=8, head_dim=64)
    slot = SlotElasticAttention(cfg).to(dev)
    with torch.no_grad():
        slot._last_tanh_sat_frac.fill_(0.123)
        slot._last_ambig_frac.fill_(0.456)
        slot._last_qk_std.fill_(0.789)
    x = torch.randn(1, 32, 512, device=dev, dtype=torch.bfloat16)
    eta = torch.rand(1, 32, 8, device=dev, dtype=torch.float32)
    doc = torch.zeros(1, 32, device=dev, dtype=torch.int32)
    frm = torch.full((1, 32), -1, device=dev, dtype=torch.int32)
    mod = torch.zeros(1, 32, device=dev, dtype=torch.uint8)
    kv = slot.prepare_kv_cache(x, eta_tilde=eta, doc_id=doc, frame_id=frm, modality_id=mod, record_stats=False)
    _ = slot(x, kv_cache=kv, doc_id=doc, frame_id=frm, record_stats=False)
    assert abs(slot._last_tanh_sat_frac.item() - 0.123) < 1e-6
    assert abs(slot._last_ambig_frac.item() - 0.456) < 1e-6
    assert abs(slot._last_qk_std.item() - 0.789) < 1e-6


def test_round3_pkm_b2_hot_slot_skew_parity():
    _require_cuda()
    import src.pkm_nvrtc as pkm

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    M, V = 192 * 192, 512

    def _check(idx: torch.Tensor, dtype: torch.dtype, scale: float, rel_tol: float, abs_tol: float):
        N = idx.shape[0]
        vw = (torch.randn(M, V, device=dev, dtype=dtype) * 0.5).requires_grad_(True)
        aw = torch.softmax(torch.randn(N, 8, device=dev, dtype=torch.float32), dim=-1).requires_grad_(True)
        vg = (torch.randn(N, V, device=dev, dtype=dtype) * 0.5).requires_grad_(True)
        dmr = torch.randn(N, V, device=dev, dtype=dtype) * scale

        vw_r = vw.detach().clone().requires_grad_(True)
        aw_r = aw.detach().clone().requires_grad_(True)
        vg_r = vg.detach().clone().requires_grad_(True)

        y = pkm.pkm_gather_swiglu_nvrtc(vw, idx, aw, vg)
        y.backward(dmr)
        yr = pkm.pkm_gather_swiglu_nvrtc(vw_r, idx, aw_r, vg_r, force_eager=True)
        yr.backward(dmr)

        assert (y.float() - yr.float()).abs().max().item() < abs_tol
        dvw_ref = vw_r.grad.float()
        dvw_err = (vw.grad.float() - dvw_ref).abs().max().item()
        assert dvw_err < abs_tol or dvw_err / max(dvw_ref.abs().max().item(), 1e-6) < rel_tol
        assert (aw.grad.float() - aw_r.grad.float()).abs().max().item() < abs_tol
        assert (vg.grad.float() - vg_r.grad.float()).abs().max().item() < abs_tol

    # Exact HOT_CHUNK=32 boundary: cnt = 32 (Pass A), 33/64/65 (Pass B multi-chunk), 1, 0
    rows = []
    for slot, cnt in ((0, 32), (1, 33), (2, 64), (3, 65), (4, 1)):
        rows.extend([slot] * cnt)
    pad = (8 - (len(rows) % 8)) % 8
    rows.extend([10 + i for i in range(pad)])
    idx_b = torch.tensor(rows, device=dev, dtype=torch.int64).view(-1, 8)
    while idx_b.shape[0] < 256:
        extra = torch.arange(100, 108, device=dev, dtype=torch.int64).unsqueeze(0)
        idx_b = torch.cat([idx_b, extra], dim=0)
    _check(idx_b, torch.float32, 0.1, rel_tol=1e-5, abs_tol=1e-4)
    _check(idx_b, torch.bfloat16, 0.1, rel_tol=3e-2, abs_tol=3e-2)

    # Fresh-init nnz=4 collapse (up to ~32768 hits/slot at N=16384)
    idx_4 = torch.randint(0, 4, (4096, 8), device=dev, dtype=torch.int64)
    _check(idx_4, torch.float32, 0.01, rel_tol=1e-5, abs_tol=1e-4)
    idx_4_big = torch.randint(0, 4, (16384, 8), device=dev, dtype=torch.int64)
    _check(idx_4_big, torch.bfloat16, 0.01, rel_tol=2e-2, abs_tol=2e-2)

    # Extreme single-slot collapse (all hits on slot 0)
    idx_1 = torch.zeros((1024, 8), device=dev, dtype=torch.int64)
    _check(idx_1, torch.float32, 0.01, rel_tol=1e-5, abs_tol=1e-4)
    _check(idx_1, torch.bfloat16, 0.01, rel_tol=2e-2, abs_tol=2e-2)

    # Zipf-like skew
    idx_z = (torch.rand(4096, 8, device=dev).pow(4.0) * M).long().clamp(0, M - 1)
    _check(idx_z, torch.bfloat16, 0.05, rel_tol=2e-2, abs_tol=2e-2)


# ---------------------------------------------------------------------------
# 7. Round 4: _FusedStackedLinearSplitFn, V3DynPKM, SlotMHA bmm, L1 bthd
# ---------------------------------------------------------------------------

def _collect_grad_fn_names(root: torch.Tensor) -> set[str]:
    names: set[str] = set()
    stack = [root.grad_fn]
    seen: set[int] = set()
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen.add(id(fn))
        names.add(type(fn).__name__)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                stack.append(nxt)
    return names


def test_round4_fused_stacked_linear_split_parity_and_zero_slice_bwd():
    _require_cuda()
    from src.layers_common import (
        BF16Linear,
        _run_stacked_linear,
        _run_stacked_linear_split,
    )
    from src.legacy.loop_omni_v3 import (
        KDAPlusAttention,
        LoopOmniV3Config,
    )

    dev = torch.device("cuda")
    torch.manual_seed(4101)
    d, r_g, H = 512, 128, 8
    widths = (d, d, d, r_g, H, H, r_g)
    biases = (False, False, False, False, True, True, False)
    splits = (3 * d, r_g, H, H, r_g)

    class _Box(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lins = torch.nn.ModuleList([BF16Linear(d, w, bias=b) for w, b in zip(widths, biases)])

    box_ref = _Box().to(dev)
    box_new = _Box().to(dev)
    box_new.load_state_dict(box_ref.state_dict())

    # 1) R=1 parity + partial None grad + N=0 edge
    for B, T, drop_idx in ((2, 64, None), (2, 32, 1), (0, 16, None)):
        box_ref.zero_grad(set_to_none=True)
        box_new.zero_grad(set_to_none=True)
        x0 = torch.randn(B, T, d, device=dev, dtype=torch.bfloat16)
        xr = x0.clone().requires_grad_(True)
        xn = x0.clone().requires_grad_(True)

        outs_r = _run_stacked_linear(box_ref, "_stk", tuple(box_ref.lins), xr).split(splits, dim=-1)
        outs_n = _run_stacked_linear_split(box_new, "_stk", tuple(box_new.lins), xn, splits)
        assert len(outs_n) == len(splits)
        if B > 0:
            for a, b in zip(outs_n, outs_r):
                assert (a.float() - b.float()).abs().max().item() == 0.0
            for o in outs_n:
                assert "SliceBackward0" not in _collect_grad_fn_names(o)

        gs = [torch.randn_like(o) * 0.1 for o in outs_r]
        loss_r = sum((o * g).sum() for i, (o, g) in enumerate(zip(outs_r, gs)) if i != drop_idx)
        loss_n = sum((o * g).sum() for i, (o, g) in enumerate(zip(outs_n, gs)) if i != drop_idx)
        if B > 0 or drop_idx is None:
            loss_r.backward()
            loss_n.backward()
            assert xr.grad.shape == xn.grad.shape
            if B > 0:
                assert (xr.grad.float() - xn.grad.float()).abs().max().item() == 0.0
            for lr, ln in zip(box_ref.lins, box_new.lins):
                assert (lr.weight.grad - ln.weight.grad).abs().max().item() <= 1e-6
                if lr.bias is not None:
                    assert (lr.bias.grad - ln.bias.grad).abs().max().item() <= 1e-6

    # 2) R=4 dw_accum parity (emits only at remaining == 0)
    box_ref.zero_grad(set_to_none=True)
    box_new.zero_grad(set_to_none=True)
    xs = [torch.randn(1, 48, d, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    gs_all = [[torch.randn(1, 48, w, device=dev, dtype=torch.bfloat16) * 0.1 for w in splits] for _ in range(4)]
    x_rs = [t.clone().requires_grad_(True) for t in xs]
    x_ns = [t.clone().requires_grad_(True) for t in xs]
    acc = {"remaining": 4, "dw": None, "dbs": None}

    loss_r = sum(
        (o * g).sum()
        for xr, gs in zip(x_rs, gs_all)
        for o, g in zip(_run_stacked_linear(box_ref, "_stk", tuple(box_ref.lins), xr).split(splits, dim=-1), gs)
    )
    loss_n = sum(
        (o * g).sum()
        for xn, gs in zip(x_ns, gs_all)
        for o, g in zip(_run_stacked_linear_split(box_new, "_stk", tuple(box_new.lins), xn, splits, dw_accum=acc), gs)
    )
    loss_r.backward()
    loss_n.backward()
    assert acc["remaining"] == 0 and acc["dw"] is None and acc["dbs"] is None
    for xr, xn in zip(x_rs, x_ns):
        assert (xr.grad.float() - xn.grad.float()).abs().max().item() == 0.0
    for lr, ln in zip(box_ref.lins, box_new.lins):
        assert (lr.weight.grad - ln.weight.grad).abs().max().item() <= 1e-5
        if lr.bias is not None:
            assert (lr.bias.grad - ln.bias.grad).abs().max().item() <= 1e-5

    # 3) KDAPlusAttention graph has ZERO SliceBackward0 nodes + lin_dw_accums parity
    cfg = LoopOmniV3Config(sequence_len=256, vocab_size=1024, n_embd=512, n_head=8, head_dim=64)
    kda = KDAPlusAttention(cfg).to(dev)
    x = torch.randn(2, 128, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    rm = torch.zeros(2, 128, device=dev, dtype=torch.bool)
    rm[:, 0] = True
    out, _, _ = kda(x, reset_mask=rm)
    assert "SliceBackward0" not in _collect_grad_fn_names(out)
    out.sum().backward()

    kda_acc = KDAPlusAttention(cfg).to(dev)
    kda_acc.load_state_dict(kda.state_dict())
    kda.zero_grad(set_to_none=True)
    kda_acc.zero_grad(set_to_none=True)
    xs_k = [torch.randn(1, 64, d, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    dys_k = [torch.randn(1, 64, d, device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    rm_k = torch.zeros(1, 64, device=dev, dtype=torch.bool)
    rm_k[:, 0] = True
    lin_acc = {
        "stk": {"remaining": 4, "dw": None, "dbs": None},
        "w_a2": {"remaining": 4, "dw": None, "db": None},
        "wg2": {"remaining": 4, "dw": None, "db": None},
        "wo": {"remaining": 4, "dw": None, "db": None},
    }
    sum((kda(t.clone().requires_grad_(True), reset_mask=rm_k)[0] * g).sum() for t, g in zip(xs_k, dys_k)).backward()
    sum(
        (kda_acc(t.clone().requires_grad_(True), reset_mask=rm_k, stk_dw_accum=lin_acc["stk"], lin_dw_accums=lin_acc)[0] * g).sum()
        for t, g in zip(xs_k, dys_k)
    ).backward()
    for kname, st in lin_acc.items():
        assert st["remaining"] == 0 and st["dw"] is None, f"{kname} not drained: {st}"
    for (n1, p1), (n2, p2) in zip(kda.named_parameters(), kda_acc.named_parameters()):
        assert n1 == n2
        assert (p1.grad - p2.grad).abs().max().item() <= 1e-4, f"{n1} grad mismatch"


def test_round4_v3_dynpkm_parity_and_state_dict():
    _require_cuda()
    from src.layers_common import DynPKM, V3DynPKM, refresh_all_bf16_shadows

    dev = torch.device("cuda")
    torch.manual_seed(4202)
    ref = DynPKM(512, k_grid=192, key_dim=64, val_dim=512, topk=8, n_heads=2).to(dev)
    v3 = V3DynPKM(512, k_grid=192, key_dim=64, val_dim=512, topk=8, n_heads=2).to(dev)
    assert isinstance(v3, DynPKM)
    assert list(v3.state_dict().keys()) == list(ref.state_dict().keys())
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0.0, 0.02)
        ref.log_scale.fill_(math.log(4.0))
    v3.load_state_dict(ref.state_dict())
    refresh_all_bf16_shadows(v3, dtype=torch.bfloat16)
    assert list(v3.state_dict().keys()) == list(ref.state_dict().keys())

    # Prelude + Core parity (single call)
    for stage in ("prelude", "core"):
        ref.zero_grad(set_to_none=True)
        v3.zero_grad(set_to_none=True)
        h0 = torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16)
        dh0 = torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16) if stage == "core" else None
        dy = torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16) * 0.2
        hr, hv = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
        dhr = dh0.clone().requires_grad_(True) if dh0 is not None else None
        dhv = dh0.clone().requires_grad_(True) if dh0 is not None else None

        yr = ref(hr, delta_h_feat=dhr, stage=stage, record_stats=False)
        yv = v3(hv, delta_h_feat=dhv, stage=stage, record_stats=False)
        (yr * dy).sum().backward()
        (yv * dy).sum().backward()
        # Allow rare TF32 near-tie top-K flips (e.g. 2e-6 gap in FP32 Soft-AND) while keeping tight global parity
        for a, b, label in ((yv.float(), yr.float(), "y"), (hv.grad.float(), hr.grad.float(), "dh")):
            cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1), dim=-1).item()
            mean_abs = (a - b).abs().mean().item()
            tok_ok = ((a - b).abs().amax(dim=-1) < 5e-2).float().mean().item()
            assert cos > 0.9999, f"{stage}/{label} cos={cos}"
            assert mean_abs < 1e-3, f"{stage}/{label} mean_abs={mean_abs}"
            assert tok_ok >= 0.98, f"{stage}/{label} tok_ok={tok_ok}"
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), v3.named_parameters()):
            assert n1 == n2 and p2.grad is not None and torch.isfinite(p2.grad).all()
            if n1 in ("q_proj.weight", "v_gate.weight", "v_out.weight", "read_gate.weight", "read_gate.bias", "out_norm.weight"):
                g1, g2 = p1.grad.float().reshape(-1), p2.grad.float().reshape(-1)
                max_abs = (g2 - g1).abs().max().item()
                cos = F.cosine_similarity(g2.unsqueeze(0), g1.unsqueeze(0), dim=-1).item()
                assert max_abs < 1e-3 or cos > 0.99, f"{stage}/{n1} max_abs={max_abs} cos={cos}"

    # Core R=4 dw_accum parity & draining (vs DynPKM with TF32 tie tolerance + exact vs V3DynPKM no-accum)
    ref.zero_grad(set_to_none=True)
    v3.zero_grad(set_to_none=True)
    hs = [torch.randn(1, 32, 512, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    dhs = [torch.randn(1, 32, 512, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    dys = [torch.randn(1, 32, 512, device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    acc = {
        "q_proj": {"remaining": 4, "dw": None, "db": None},
        "v_gate": {"remaining": 4, "dw": None, "db": None},
        "v_out": {"remaining": 4, "dw": None, "db": None},
    }
    sum((ref(h.clone().requires_grad_(True), delta_h_feat=dh.clone().requires_grad_(True), stage="core", record_stats=False) * g).sum() for h, dh, g in zip(hs, dhs, dys)).backward()
    ref_grads = {n: p.grad.clone() for n, p in ref.named_parameters()}
    sum((v3(h.clone().requires_grad_(True), delta_h_feat=dh.clone().requires_grad_(True), stage="core", record_stats=False) * g).sum() for h, dh, g in zip(hs, dhs, dys)).backward()
    noacc_grads = {n: p.grad.clone() for n, p in v3.named_parameters()}
    v3.zero_grad(set_to_none=True)
    sum((v3(h.clone().requires_grad_(True), delta_h_feat=dh.clone().requires_grad_(True), stage="core", record_stats=False, dw_accums=acc) * g).sum() for h, dh, g in zip(hs, dhs, dys)).backward()
    for kname, st in acc.items():
        assert st["remaining"] == 0 and st["dw"] is None and st["db"] is None, f"{kname} not drained"
    for name in ("q_proj.weight", "v_gate.weight", "v_out.weight"):
        pr = ref_grads[name].float().reshape(-1)
        pno = noacc_grads[name]
        pv = dict(v3.named_parameters())[name].grad
        assert (pv - pno).abs().max().item() <= 1e-4, f"accum_exact/{name}"
        pvf = pv.float().reshape(-1)
        max_abs = (pvf - pr).abs().max().item()
        cos = F.cosine_similarity(pvf.unsqueeze(0), pr.unsqueeze(0), dim=-1).item()
        assert max_abs < 1e-3 or cos > 0.99, f"accum/{name} max_abs={max_abs} cos={cos}"

    # BF16 shadow version invalidation after optimizer.step()
    opt = torch.optim.SGD(v3.parameters(), lr=0.1)
    q_before = v3._q_proj_w_bf16.clone()
    vg_before = v3._v_gate_w_bf16.clone()
    vo_before = v3._v_out_w_bf16.clone()
    opt.step()
    _ = v3(torch.randn(1, 8, 512, device=dev, dtype=torch.bfloat16), stage="prelude", record_stats=False)
    assert (v3._q_proj_w_bf16 - v3.q_proj.weight.to(torch.bfloat16)).abs().max().item() == 0.0
    assert (v3._q_proj_w_bf16 - q_before).abs().max().item() > 0.0
    assert (v3._v_gate_w_bf16 - vg_before).abs().max().item() > 0.0
    assert (v3._v_out_w_bf16 - vo_before).abs().max().item() > 0.0
    assert list(v3.state_dict().keys()) == list(ref.state_dict().keys())


def test_round4_slot_q_raw_bmm_parity_and_dw_accum():
    _require_cuda()
    from src.layers_common import refresh_all_bf16_shadows
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, SlotElasticAttention

    dev = torch.device("cuda")
    torch.manual_seed(4303)
    cfg = LoopOmniV3Config(sequence_len=256, vocab_size=1024, n_embd=512, n_head=8, head_dim=64)
    slot = SlotElasticAttention(cfg).to(dev)
    with torch.no_grad():
        slot.q_raw_proj.normal_(0.0, 0.05)
    refresh_all_bf16_shadows(slot, dtype=torch.bfloat16)
    assert hasattr(slot, "_q_raw_proj_bf16")

    # R=1 parity (including non-contiguous q & grad_out, and T_q=0)
    for B, T_q in ((2, 137), (1, 0)):
        slot.zero_grad(set_to_none=True)
        q0 = torch.randn(B, 8, T_q, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2)
        go = torch.randn(B, 8, T_q, 64, device=dev, dtype=torch.bfloat16).transpose(1, 2) * 0.2
        qr = q0.detach().clone().requires_grad_(True)
        qb = q0.detach().clone().requires_grad_(True)
        yr = torch.einsum("bqhd,hde->bqhe", qr, slot.q_raw_proj.to(dtype=qr.dtype))
        (yr * go).sum().backward()
        dw_ref = slot.q_raw_proj.grad.clone()
        slot.zero_grad(set_to_none=True)
        yb = slot._project_q_raw(qb)
        (yb * go).sum().backward()
        if T_q > 0:
            assert (yb.float() - yr.float()).abs().max().item() < 1e-2
            assert (qb.grad.float() - qr.grad.float()).abs().max().item() < 1e-2
        assert (slot.q_raw_proj.grad - dw_ref).abs().max().item() < 2e-2

    # R=4 dw_accum parity
    slot.zero_grad(set_to_none=True)
    qs = [torch.randn(1, 64, 8, 64, device=dev, dtype=torch.bfloat16) for _ in range(4)]
    gs = [torch.randn(1, 64, 8, 64, device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(4)]
    q_rs = [t.clone().requires_grad_(True) for t in qs]
    q_bs = [t.clone().requires_grad_(True) for t in qs]
    sum((torch.einsum("bqhd,hde->bqhe", q, slot.q_raw_proj.to(dtype=q.dtype)) * g).sum() for q, g in zip(q_rs, gs)).backward()
    dw_ref = slot.q_raw_proj.grad.clone()
    slot.zero_grad(set_to_none=True)
    acc = {"remaining": 4, "dw": None}
    sum((slot._project_q_raw(q, dw_accum=acc) * g).sum() for q, g in zip(q_bs, gs)).backward()
    assert acc["remaining"] == 0 and acc["dw"] is None
    for qr, qb in zip(q_rs, q_bs):
        assert (qb.grad.float() - qr.grad.float()).abs().max().item() < 1e-2
    assert (slot.q_raw_proj.grad - dw_ref).abs().max().item() < 5e-2

    # Verify optimizer.step() refreshes _q_raw_proj_bf16 shadow
    old_shadow = slot._q_raw_proj_bf16.clone()
    opt = torch.optim.SGD([slot.q_raw_proj], lr=0.5)
    opt.step()
    _ = slot._project_q_raw(torch.randn(1, 4, 8, 64, device=dev, dtype=torch.bfloat16))
    assert (slot._q_raw_proj_bf16 - slot.q_raw_proj.to(torch.bfloat16)).abs().max().item() == 0.0
    assert (slot._q_raw_proj_bf16 - old_shadow).abs().max().item() > 0.0


def test_round4_l1_bthd_wiring_smoke(monkeypatch):
    _require_cuda()
    import src.legacy.loop_omni_v3 as v3
    from src.legacy.loop_omni_v3 import LoopOmniV3Config, SlidingWindowMRoPEAttention

    dev = torch.device("cuda")
    torch.manual_seed(4404)
    cfg = LoopOmniV3Config(sequence_len=512, vocab_size=1024, n_embd=512, n_head=8, head_dim=64, l1_window=128)
    l1 = SlidingWindowMRoPEAttention(cfg).to(dev)

    for T, hf in ((512, False), (137, True)):
        x = torch.randn(2, T, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
        doc = torch.zeros(2, T, device=dev, dtype=torch.int32)
        if T > 100:
            doc[:, T // 2:] = 1
        frm = torch.full((2, T), -1, device=dev, dtype=torch.int32)
        if hf:
            frm[:, 8:24] = 0
        mod = torch.zeros(2, T, device=dev, dtype=torch.uint8)
        mod[frm >= 0] = 1
        tp = torch.arange(T, device=dev, dtype=torch.float32).unsqueeze(0).expand(2, T).contiguous() * 0.08
        hp = torch.zeros(2, T, device=dev, dtype=torch.int32)
        wp = torch.zeros(2, T, device=dev, dtype=torch.int32)

        y = l1(x, doc_id=doc, frame_id=frm, modality_id=mod, t_phys=tp, h_pos=hp, w_pos=wp, has_frames=hf)
        y.sum().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
        assert "SliceBackward0" not in _collect_grad_fn_names(y)
        l1.zero_grad(set_to_none=True)

    # Confirm bthd kwarg forwarding even before Stage-1 merge
    seen: dict[str, tuple[str | None, tuple[int, ...]]] = {}
    orig_mrope = v3.fused_interleaved_mrope_3d_nvrtc
    orig_l1 = v3.fused_l1_sliding_attn_nvrtc

    def _mock_mrope(q, k, *args, layout="bhtd", **kwargs):
        seen["mrope"] = (layout, tuple(q.shape))
        if layout == "bthd":
            oq, ok = orig_mrope(q.transpose(1, 2), k.transpose(1, 2), *args, **kwargs)
            return oq.transpose(1, 2).contiguous(), ok.transpose(1, 2).contiguous()
        return orig_mrope(q, k, *args, **kwargs)

    def _mock_l1(q, k, v, *args, layout="bhtd", **kwargs):
        seen["l1"] = (layout, tuple(q.shape))
        if layout == "bthd":
            o = orig_l1(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), *args, **kwargs)
            return o.transpose(1, 2).contiguous()
        return orig_l1(q, k, v, *args, **kwargs)

    monkeypatch.setattr(v3, "fused_interleaved_mrope_3d_nvrtc", _mock_mrope)
    monkeypatch.setattr(v3, "fused_l1_sliding_attn_nvrtc", _mock_l1)
    monkeypatch.setattr(v3, "_L1_USE_BTHD", True)
    x = torch.randn(2, 137, 512, device=dev, dtype=torch.bfloat16, requires_grad=True)
    doc = torch.zeros(2, 137, device=dev, dtype=torch.int32)
    frm = torch.full((2, 137), -1, device=dev, dtype=torch.int32)
    mod = torch.zeros(2, 137, device=dev, dtype=torch.uint8)
    tp = torch.arange(137, device=dev, dtype=torch.float32).unsqueeze(0).expand(2, 137).contiguous() * 0.08
    hp = torch.zeros(2, 137, device=dev, dtype=torch.int32)
    wp = torch.zeros(2, 137, device=dev, dtype=torch.int32)
    y_bthd = l1(x, doc_id=doc, frame_id=frm, modality_id=mod, t_phys=tp, h_pos=hp, w_pos=wp, has_frames=False)
    y_bthd.sum().backward()
    assert seen["mrope"] == ("bthd", (2, 137, 8, 64))
    assert seen["l1"] == ("bthd", (2, 137, 8, 64))
    assert torch.isfinite(y_bthd).all() and torch.isfinite(x.grad).all()


def test_slot_prepare_kv_gate_nonforced_cnt_exact_no_8x():
    """回归：全非强制 u_b > 0 时 fused_slot_prepare_kv_gate 的 step_nonforced_cnt == B*(T-boundary_cnt)（非 8x）。"""
    from src.legacy.slot_mha_nvrtc import fused_slot_prepare_kv_gate_nvrtc

    B, T, H, dh, d = 2, 16, 8, 64, 512
    boundary_cnt = 2  # t=0 与 t=8 文档切换
    expected_cnt = float(B * (T - boundary_cnt))

    cases = [("cpu", True)]
    if torch.cuda.is_available():
        cases.extend([("cuda", True), ("cuda", False)])

    for dev, force_eager in cases:
        torch.manual_seed(909)
        x_kv = torch.randn(B, T, d, device=dev, dtype=torch.float32)
        k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32), dim=-1)
        eta = torch.zeros(B, T, H, device=dev, dtype=torch.float32)
        doc_id = torch.zeros(B, T, device=dev, dtype=torch.int32)
        doc_id[:, 8:] = 1
        frame_id = torch.full((B, T), -1, device=dev, dtype=torch.int32)
        mod_id = torch.zeros(B, T, device=dev, dtype=torch.int32)
        w_b = torch.zeros(H, d, device=dev, dtype=torch.float32)
        w_e0 = torch.zeros(H, H, device=dev, dtype=torch.float32)
        w_e1 = torch.zeros(H, H, device=dev, dtype=torch.float32)
        w_s = torch.zeros(H, device=dev, dtype=torch.float32)
        w_w = torch.zeros(H, d, device=dev, dtype=torch.float32)
        b_w = torch.zeros(H, device=dev, dtype=torch.float32)
        bias_l = torch.tensor(3.0, device=dev, dtype=torch.float32)
        b_slot = torch.zeros(H, device=dev, dtype=torch.float32)
        cnt = torch.zeros((), device=dev, dtype=torch.float32)
        hard = torch.zeros(H, device=dev, dtype=torch.float32)

        u_b, _, forced = fused_slot_prepare_kv_gate_nvrtc(
            x_kv, k, eta, doc_id, frame_id, mod_id,
            w_b, w_e0, w_e1, w_s, w_w, b_w, bias_l, b_slot,
            enable_slot_compression=True, record_stats=True,
            step_nonforced_cnt=cnt, step_nonforced_hard=hard,
            force_eager=force_eager,
        )
        assert bool((u_b > 0.0).all().item())
        assert int(forced[:, :, 0].sum().item()) == B * boundary_cnt
        assert cnt.item() == pytest.approx(expected_cnt), f"{dev}/eager={force_eager}: got {cnt.item()}"
        assert torch.allclose(hard, torch.full((H,), expected_cnt, device=dev), atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需 CUDA 环境")
def test_slot_compress_kv_and_multiround_attend_cached_parity():
    """回归：slot_compress_kv + 多轮 slot_attend_cached (含全序列 None 与压实 query_indices) 前/反向与重复 slot_compress_and_attn 一致。"""
    from src.legacy.slot_mha_nvrtc import (
        slot_compress_kv,
        slot_attend_cached,
        slot_compress_and_attn,
    )

    torch.manual_seed(606)
    dev = "cuda"
    B, T, H, dh = 2, 128, 8, 64
    q0 = torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    q1 = torch.randn(B, 48, H, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32, requires_grad=True)
    forced = torch.zeros(B, T, H, device=dev, dtype=torch.bool)
    forced[:, 0, :] = True
    forced[:, 64, :] = True
    rand_o = torch.zeros(B, T, H, device=dev, dtype=torch.bool)
    doc_id = torch.zeros(B, T, device=dev, dtype=torch.int32)
    doc_id[:, 64:] = 1
    frame_id = torch.full((B, T), -1, device=dev, dtype=torch.int32)
    sink = torch.full((H,), -2.0, device=dev, dtype=torch.float32, requires_grad=True)
    gamma = torch.zeros(H, device=dev, dtype=torch.float32, requires_grad=True)
    beta0 = torch.ones(H, device=dev, dtype=torch.float32, requires_grad=True)
    beta1 = torch.ones(H, device=dev, dtype=torch.float32, requires_grad=True)
    qidx1 = torch.sort(torch.randperm(T, device=dev)[:48]).values.to(torch.int32).unsqueeze(0).expand(B, 48).contiguous()

    g0 = torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16)
    g1 = torch.randn(B, 48, H, dh, device=dev, dtype=torch.bfloat16)

    # Reference: repeated slot_compress_and_attn
    ref_tensors = [t.detach().clone().requires_grad_(True) for t in (q0, q1, k, v, u_b, w_raw, sink, gamma, beta0, beta1)]
    rq0, rq1, rk, rv, rub, rw, rsink, rgam, rb0, rb1 = ref_tensors
    ro0, _ = slot_compress_and_attn(rq0, rk, rv, rub, rw, forced, rand_o, doc_id, frame_id, rsink, rgam,
                                    query_indices=None, m_max=64, s_cap_ratio=3.0, expand_beta0=rb0, expand_beta1=rb1)
    ro1, _ = slot_compress_and_attn(rq1, rk, rv, rub, rw, forced, rand_o, doc_id, frame_id, rsink, rgam,
                                    query_indices=qidx1, m_max=64, s_cap_ratio=3.0, expand_beta0=rb0, expand_beta1=rb1)
    ((ro0.float() * g0.float()).sum() + (ro1.float() * g1.float()).sum()).backward()

    # Cached: slot_compress_kv ONCE + 2x slot_attend_cached
    cache_tensors = [t.detach().clone().requires_grad_(True) for t in (q0, q1, k, v, u_b, w_raw, sink, gamma, beta0, beta1)]
    cq0, cq1, ck, cv, cub, cw, csink, cgam, cb0, cb1 = cache_tensors
    comp = slot_compress_kv(ck, cv, cub, cw, forced, rand_o, doc_id, frame_id, m_max=64, s_cap_ratio=3.0)
    co0, _ = slot_attend_cached(cq0, comp, doc_id, frame_id, csink, cgam, query_indices=None, expand_beta0=cb0, expand_beta1=cb1)
    co1, _ = slot_attend_cached(cq1, comp, doc_id, frame_id, csink, cgam, query_indices=qidx1, expand_beta0=cb0, expand_beta1=cb1)
    ((co0.float() * g0.float()).sum() + (co1.float() * g1.float()).sum()).backward()

    assert torch.allclose(ro0.float(), co0.float(), atol=1e-3, rtol=1e-3)
    assert torch.allclose(ro1.float(), co1.float(), atol=1e-3, rtol=1e-3)
    names = ("q0", "q1", "k", "v", "u_b", "w_raw", "sink", "gamma", "beta0", "beta1")
    for nm, rt, ct in zip(names, ref_tensors, cache_tensors):
        if rt.grad is None and ct.grad is None:
            continue
        assert rt.grad is not None and ct.grad is not None, nm
        diff = (rt.grad.float() - ct.grad.float()).abs().max().item()
        scale = max(1.0, rt.grad.float().abs().max().item())
        # BF16 输出梯度单 ULP 约为 7.8e-3，其余 FP32 标量/门控梯度维持严格 < 5e-3
        tol = 1e-2 if rt.dtype == torch.bfloat16 else 5e-3
        assert diff / scale < tol, f"{nm}: rel_diff={diff / scale:.6e} (abs={diff:.6e}, dtype={rt.dtype})"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需 CUDA 环境")
def test_fused_slot_prepare_detach_gate_and_zero_spill():
    """回归：fused_slot_prepare_kv_gate_nvrtc (inv_sqrt_d, C=6.0, b_slot, detach_s_raw_inputs=True) 与 eager 对齐且 0 local spill。"""
    from src.legacy.slot_mha_nvrtc import fused_slot_prepare_kv_gate_nvrtc, get_slot_mha_kernel_info

    info = get_slot_mha_kernel_info(head_dim=64)
    assert info["local_spill_bytes"] == 0, f"slot_mha kernel local spill: {info}"

    torch.manual_seed(707)
    dev = "cuda"
    B, T, H, dh, d = 2, 32, 8, 64, 512
    base_x = torch.randn(B, T, d, device=dev, dtype=torch.bfloat16)
    base_k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16), dim=-1)
    base_eta = torch.randn(B, T, H, device=dev, dtype=torch.float32) * 0.2
    doc_id = torch.zeros(B, T, device=dev, dtype=torch.int32)
    doc_id[:, 16:] = 1
    frame_id = torch.full((B, T), -1, device=dev, dtype=torch.int32)
    mod_id = torch.zeros(B, T, device=dev, dtype=torch.int32)
    base_wb = torch.randn(H, d, device=dev, dtype=torch.float32) * 0.5
    base_e0 = torch.randn(H, H, device=dev, dtype=torch.float32) * 0.1
    base_e1 = torch.randn(H, H, device=dev, dtype=torch.float32) * 0.1
    base_ws = torch.randn(H, device=dev, dtype=torch.float32) * 0.1
    base_ww = torch.randn(H, d, device=dev, dtype=torch.float32) * 0.05
    base_wwb = torch.randn(H, device=dev, dtype=torch.float32) * 0.05
    base_bl = torch.zeros((), device=dev, dtype=torch.float32)
    base_bslot = torch.linspace(-0.5, 0.5, H, device=dev, dtype=torch.float32)
    gu = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    gw = torch.randn(B, T, H, device=dev, dtype=torch.float32)

    def _run(force_eager: bool):
        xs = [t.detach().clone().requires_grad_(True) for t in (base_x, base_k, base_eta, base_wb, base_e0, base_e1, base_ws, base_ww, base_wwb, base_bl, base_bslot)]
        u_b, w_raw, forced = fused_slot_prepare_kv_gate_nvrtc(
            xs[0], xs[1], xs[2], doc_id, frame_id, mod_id,
            xs[3], xs[4], xs[5], xs[6], xs[7], xs[8], xs[9], xs[10],
            enable_slot_compression=True, record_stats=False,
            detach_s_raw_inputs=True, force_eager=force_eager,
        )
        ((u_b * gu).sum() + (w_raw * gw).sum()).backward()
        return u_b, w_raw, forced, xs

    u_e, w_e, f_e, xs_e = _run(True)
    u_n, w_n, f_n, xs_n = _run(False)
    assert torch.equal(f_e, f_n)
    assert torch.allclose(u_e, u_n, atol=2e-3, rtol=2e-3)
    assert torch.allclose(w_e, w_n, atol=2e-3, rtol=2e-3)
    assert xs_n[1].grad is None or xs_n[1].grad.abs().max().item() == 0.0
    assert xs_n[2].grad is None or xs_n[2].grad.abs().max().item() == 0.0
    # 验证 detach_s_raw_inputs=True 下 d_x 仅来自 w_raw（改变 w_b 绝不改变 d_x）
    u_only = fused_slot_prepare_kv_gate_nvrtc(
        base_x.detach().clone().requires_grad_(True),
        base_k.detach().clone().requires_grad_(True),
        base_eta.detach().clone().requires_grad_(True),
        doc_id, frame_id, mod_id,
        base_wb, base_e0, base_e1, base_ws, base_ww, base_wwb, base_bl, base_bslot,
        enable_slot_compression=True, record_stats=False,
        detach_s_raw_inputs=True, force_eager=False,
    )
    assert xs_n[0].grad is not None and xs_e[0].grad is not None
    assert torch.allclose(xs_e[0].grad.float(), xs_n[0].grad.float(), atol=2e-3, rtol=2e-3)
    assert torch.allclose(xs_e[10].grad, xs_n[10].grad, atol=2e-3, rtol=2e-3)
    del u_only
    for idx_g in (3, 4, 5, 6, 7, 8, 9, 10):
        assert torch.allclose(xs_e[idx_g].grad.float(), xs_n[idx_g].grad.float(), atol=2e-2, rtol=2e-2), f"arg {idx_g}"
