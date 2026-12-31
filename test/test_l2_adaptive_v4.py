# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 全几何金字塔核单元测试：L1/L2 零参在线几何凝聚、单标量 page_disp、GaussMax 选页、精确 VOI、两跳展开与 300k 网格。"""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

import src.slot_mha_v4_nvrtc as s4


def _require_cuda() -> None:
    if not torch.cuda.is_available() or not s4.slot_mha_v4_available():
        pytest.skip("需要支持 CUDA + NVRTC 的 GPU 环境")


def test_v4_kernels_online_and_offline_zero_spill() -> None:
    """1. 验证在线 sm_89 (dh=64, 128) 与离线 sm_89 / sm_120 (dh=64) 全部核 local_spill_bytes == 0 及新核寄存器上限。"""
    _require_cuda()
    info = s4.get_slot_mha_v4_kernel_info()
    assert info["available"] is True
    assert info["bin_kind"] == "cubin"
    assert info["local_spill_bytes"] == 0, f"在线编译存在栈溢出：{info}"

    for dh in (64, 128):
        assert f"dh{dh}_k4_slot_cohesion_seal_kernel" in info["l2_kernels"]
        assert f"dh{dh}_k4_l2_cohesion_seal_kernel" in info["l2_kernels"]
        assert f"dh{dh}_k4_l2_pack_bwd_ste_kernel" not in info["l2_kernels"]
    for kname, meta in info["l2_kernels"].items():
        assert meta["local_spill_bytes"] == 0, f"{kname} 在线编译栈溢出：{meta}"

    # Verify cohesion seal kernels are lean (<= 48 regs and 0B spill for dh=64 & 128)
    for kbase in ("slot_cohesion_seal_kernel", "l2_cohesion_seal_kernel"):
        m64 = info["l2_kernels"][f"dh64_k4_{kbase}"]
        assert m64["local_spill_bytes"] == 0
        assert m64["regs"] <= 48, f"dh64 {kbase} 寄存器偏高：{m64}"

    # Offline local arch (e.g. sm_89) zero spill
    off_local = s4.compile_slot_mha_v4_offline()
    assert off_local["local_spill_bytes"] == 0, f"本机架构离线编译存在栈溢出：{off_local}"
    for kname, meta in off_local["l2_kernels"].items():
        assert meta["local_spill_bytes"] == 0, f"{kname} 离线编译栈溢出：{meta}"

    # Offline sm_120 (dh=64 & dh=128) zero spill
    off_120 = s4.compile_slot_mha_v4_offline(arch="sm_120")
    assert off_120["local_spill_bytes"] == 0, f"sm_120 离线编译存在栈溢出：{off_120}"
    for kname, meta in off_120["l2_kernels"].items():
        assert meta["local_spill_bytes"] == 0, f"sm_120 {kname} 离线编译栈溢出：{meta}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tau_kind", ["float", "gpu_0d", "gpu_per_head"])
def test_slot_cohesion_seal_v4_parity_causality_and_cudagraph(
    dh: int, dtype: torch.dtype, tau_kind: str
) -> None:
    """2. 验证 slot_cohesion_seal_v4 与 eager 逐位等价、严格因果性、tau_cold 单调性及 0D GPU Tensor CUDA Graph 捕获。"""
    _require_cuda()
    torch.manual_seed(1100 + dh + (10 if dtype == torch.bfloat16 else (20 if dtype == torch.float16 else 0)))
    dev = "cuda"
    B, T, H = 2, 160, 4

    # Construct piecewise-clustered keys so seal opens at genuine cluster jumps and merges inside clusters
    centers = F.normalize(torch.randn(B, 20, H, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    seg_idx = torch.arange(T, device=dev) // 8
    k = (centers[:, seg_idx] + 0.35 * torch.randn(B, T, H, dh, device=dev)).to(dtype=dtype)
    w_eff = torch.sigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32))  # mixed fp32 w_eff with bf16/fp16 k
    doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc_id[:, 60:110] = 1
    doc_id[:, 110:] = 2
    modality_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)  # verify uint8 auto-cast
    modality_id[:, 33:45] = 1
    sigma_k = torch.linspace(0.8, 1.4, H, device=dev, dtype=torch.float32) * math.sqrt(float(dh))

    if tau_kind == "float":
        tau_cold: float | torch.Tensor = 1.15
    elif tau_kind == "gpu_0d":
        tau_cold = torch.tensor(1.15, device=dev, dtype=torch.float32)
    else:
        tau_cold = torch.linspace(0.85, 1.45, H, device=dev, dtype=torch.float32)

    b_nvrtc = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, modality_id, sigma_k, tau_cold)
    b_eager = s4.slot_cohesion_seal_v4_eager(k, w_eff, doc_id, modality_id, sigma_k, tau_cold)
    assert b_nvrtc.dtype == torch.bool and b_nvrtc.shape == (B, T, H)
    assert torch.equal(b_nvrtc, b_eager), "slot_cohesion_seal_v4 与 eager 结果不一致"

    # Forced boundaries (t=0, doc transitions, modality transitions) MUST be True
    assert b_nvrtc[:, 0].all().item()
    assert b_nvrtc[:, 60].all().item()
    assert b_nvrtc[:, 110].all().item()
    assert b_nvrtc[:, 33].all().item()
    assert b_nvrtc[:, 45].all().item()

    # enable_compression=False -> all True
    b_off = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, modality_id, sigma_k, tau_cold, enable_compression=False)
    assert b_off.all().item()

    # Monotonicity wrt tau_cold: larger tau_cold opens <= smaller tau_cold
    b_lo = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, modality_id, sigma_k, 0.5)
    b_hi = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, modality_id, sigma_k, 2.5)
    assert int(b_lo.sum().item()) > int(b_hi.sum().item())

    # Strict causality: tampering t > t_cut causes 0 change to [:t_cut + 1] & matches prefix run
    t_cut = 77
    k_mod = k.clone()
    w_mod = w_eff.clone()
    d_mod = doc_id.clone()
    m_mod = modality_id.clone()
    k_mod[:, t_cut + 1:] = torch.randn_like(k_mod[:, t_cut + 1:])
    w_mod[:, t_cut + 1:] = torch.rand_like(w_mod[:, t_cut + 1:])
    d_mod[:, t_cut + 1:] = 99
    m_mod[:, t_cut + 1:] = 7
    b_mod = s4.slot_cohesion_seal_v4(k_mod, w_mod, d_mod, m_mod, sigma_k, tau_cold)
    assert torch.equal(b_mod[:, :t_cut + 1], b_nvrtc[:, :t_cut + 1])
    b_pref = s4.slot_cohesion_seal_v4(
        k[:, :t_cut + 1], w_eff[:, :t_cut + 1], doc_id[:, :t_cut + 1], modality_id[:, :t_cut + 1], sigma_k, tau_cold
    )
    assert torch.equal(b_pref, b_nvrtc[:, :t_cut + 1])

    # Edge sizes: T=1 and T=0
    b_t1 = s4.slot_cohesion_seal_v4(k[:, :1], w_eff[:, :1], doc_id[:, :1], modality_id[:, :1], sigma_k, tau_cold)
    assert b_t1.shape == (B, 1, H) and b_t1.all().item()
    b_t0 = s4.slot_cohesion_seal_v4(k[:, :0], w_eff[:, :0], doc_id[:, :0], modality_id[:, :0], sigma_k, tau_cold)
    assert b_t0.shape == (B, 0, H)

    # CUDA Graph capture + replay with in-place GPU 0D tau_cold update
    if tau_kind == "gpu_0d" and dtype == torch.bfloat16:
        tau_buf = torch.tensor(0.6, device=dev, dtype=torch.float32)
        mod_i32 = modality_id.to(dtype=torch.int32).contiguous()
        # Warmup on side stream
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            _ = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, mod_i32, sigma_k, tau_buf)
        torch.cuda.current_stream().wait_stream(s_cap)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = s4.slot_cohesion_seal_v4(k, w_eff, doc_id, mod_i32, sigma_k, tau_buf)
        g.replay()
        ref_06 = s4.slot_cohesion_seal_v4_eager(k, w_eff, doc_id, mod_i32, sigma_k, 0.6)
        assert torch.equal(out_g, ref_06)

        tau_buf.fill_(2.0)
        g.replay()
        ref_20 = s4.slot_cohesion_seal_v4_eager(k, w_eff, doc_id, mod_i32, sigma_k, 2.0)
        assert torch.equal(out_g, ref_20)
        assert int(ref_06.sum().item()) > int(ref_20.sum().item())


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("with_slot_ends", [False, True])
def test_l2_fixed_mode_and_page_disp_parity(dh: int, with_slot_ends: bool) -> None:
    """3. 验证 tau_hot=None 固定 page_size 模式：产出精确单标量 page_disp、无 k_min/k_max、热路 VOI 与两跳前反向对齐 eager。"""
    _require_cuda()
    torch.manual_seed(2026 + dh + (10 if with_slot_ends else 0))
    dev = "cuda"
    B, T, H = 2, 128, 2
    page_size = 8

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.float32), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=torch.float32) * 0.5
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32) + 0.5
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 64:] = 1
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3

    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    ce = s4.slot_compress_kv_v4_eager(ae[1], ae[2], ae[3], ae[4], fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(
        ce["K_slot"], ce["V_slot"], ce["M_slot"], ce["slot_docs"], ce["head_offs"],
        page_size=page_size,
        slot_ends=ce["slot_ends"] if with_slot_ends else None,
    )
    oh_e, voi_e, tpi_e = s4.l2_hot_read_v4_eager(ae[0], ce, pe, doc, ae[5], ae[6], top_k2=4)
    of_e, _ = s4.l2_twohop_expand_attn_v4_eager(ae[0], ce, pe, tpi_e, doc, ae[5], ae[6], top_k=4)

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    cn = s4.slot_compress_kv_v4(an[1], an[2], an[3], an[4], fo, ro, doc, s_cap_ratio=4.0)
    pn = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        page_size=page_size,
        slot_ends=cn["slot_ends"] if with_slot_ends else None,
    )
    oh_n, voi_n, tpi_n = s4.l2_hot_read_v4(an[0], cn, pn, doc, an[5], an[6], top_k2=4)
    of_n, _ = s4.l2_twohop_expand_attn_v4(an[0], cn, pn, tpi_n, doc, an[5], an[6], top_k=4)

    expected_keys = {
        "page_k_mean", "page_v_mean", "page_m", "page_log_m", "page_disp",
        "page_docs", "page_slot_start", "page_slot_cnt", "page_head_offs", "page_bh",
        "page_size", "page_max_slots", "page_min_slots", "adaptive_pages", "page_hard_open",
    }
    if with_slot_ends:
        expected_keys.add("page_close_pos")
    assert set(pn.keys()) == expected_keys
    assert set(pe.keys()) == expected_keys
    assert "page_k_min" not in pn and "page_k_max" not in pn
    assert pn["adaptive_pages"] is False
    assert pe["adaptive_pages"] is False
    assert pn["page_max_slots"] == page_size
    assert torch.equal(pn["page_head_offs"], pe["page_head_offs"])
    assert torch.equal(pn["page_slot_start"], pe["page_slot_start"])
    assert torch.equal(pn["page_slot_cnt"], pe["page_slot_cnt"])
    assert torch.equal(pn["page_docs"], pe["page_docs"])
    used_s = int(cn["head_offs"][-1].item())
    assert torch.equal(pn["page_hard_open"][:used_s], pe["page_hard_open"][:used_s])
    assert not pn["page_hard_open"][used_s:].any().item()

    if with_slot_ends:
        assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
        ho = cn["head_offs"].cpu().tolist()
        sdocs = cn["slot_docs"].cpu().tolist()
        sends = cn["slot_ends"].cpu().tolist()
        for p_i in range(int(pn["page_m"].numel())):
            bh = int(pn["page_bh"][p_i].item())
            bh_end = ho[bh + 1]
            st = int(pn["page_slot_start"][p_i].item())
            cnt = int(pn["page_slot_cnt"][p_i].item())
            s_end = st + cnt - 1
            p_doc = int(pn["page_docs"][p_i].item())
            cpos = int(pn["page_close_pos"][p_i].item())
            if cnt == page_size or (s_end + 1 < bh_end and sdocs[s_end + 1] != p_doc):
                assert cpos == sends[s_end]
            else:
                assert cpos == 2147483647

    for key in ("page_k_mean", "page_v_mean", "page_m", "page_log_m", "page_disp"):
        assert (pn[key] - pe[key]).abs().max().item() < 1e-5, f"fixed mode mismatch: {key}"

    # Verify page_disp matches explicit weighted RMS distance from page_k_mean
    with torch.no_grad():
        for p_i in range(int(pn["page_m"].numel())):
            st = int(pn["page_slot_start"][p_i].item())
            cnt = int(pn["page_slot_cnt"][p_i].item())
            ks = cn["K_slot"][st:st + cnt].float()
            ms = cn["M_slot"][st:st + cnt].float()
            km = pn["page_k_mean"][p_i]
            ref_var = (ms * (ks - km.unsqueeze(0)).square().sum(dim=-1)).sum() / ms.sum().clamp_min(1e-12)
            ref_disp = 0.0 if cnt <= 1 else float(torch.sqrt(ref_var.clamp_min(0.0)).item())
            assert abs(float(pn["page_disp"][p_i].item()) - ref_disp) < 1e-4

    gh = torch.randn_like(oh_e) * 0.2
    gf = torch.randn_like(of_e) * 0.2
    ((oh_e * gh).sum() + (of_e * gf).sum()).backward()
    ((oh_n * gh).sum() + (of_n * gf).sum()).backward()

    assert torch.equal(tpi_n, tpi_e)
    assert (oh_n - oh_e).abs().max().item() < 1e-5
    assert (voi_n - voi_e).abs().max().item() < 1e-4
    assert (of_n - of_e).abs().max().item() < 1e-5
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        assert (gn.grad - ge.grad).abs().max().item() < 1e-4, f"fixed mode grad {idx_i}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("tau_kind", ["float", "gpu_0d", "sigma_none"])
def test_l2_pack_cohesion_standalone_fwd_and_bwd_parity(dh: int, tau_kind: str) -> None:
    """4. 独立测试几何凝聚 l2_pack_pages_v4：min/max 槽数约束、单标量 page_disp 及 4 路输出全量反向对齐 eager。"""
    _require_cuda()
    torch.manual_seed(3100 + dh + (10 if tau_kind == "gpu_0d" else (20 if tau_kind == "sigma_none" else 0)))
    dev = "cuda"

    # 4 heads (BH = B*H = 2*2 = 4), including 1 empty head + trailing unused Arena padding slots
    H = 2
    n0, n1, n2, n3 = 30, 0, 26, 18
    S_used = n0 + n1 + n2 + n3
    S_cap = S_used + 11

    head_offs = torch.tensor([0, n0, n0 + n1, n0 + n1 + n2, S_used], dtype=torch.int32, device=dev)
    slot_docs = torch.zeros((S_cap,), dtype=torch.int32, device=dev)
    slot_docs[15:n0] = 1
    slot_docs[n0 + 12:n0 + n2] = 2
    slot_docs[n0 + n2:n0 + n2 + 1] = 3  # 1-slot document!
    slot_docs[n0 + n2 + 1:S_used] = 4
    slot_ends = torch.arange(S_cap, dtype=torch.int32, device=dev) * 3 + 2

    # Build clustered keys with sudden jumps so cohesion sealing splits between clusters
    sk_base = torch.randn((S_cap, dh), dtype=torch.float32, device=dev) * 0.25
    # Cluster shifts inside head 0 (hits cap at 12 if homogeneous, splits at jump >= min_slots=4)
    sk_base[0:6] += 2.0
    sk_base[6:15] -= 2.0
    sk_base[15:n0] = 1.5  # uniform block -> triggers page_max_slots=10 cap split AND zero page_disp!
    sk_base[n0:n0 + 5] += 1.8
    sk_base[n0 + 5:n0 + 12] -= 1.8
    sv_base = torch.randn((S_cap, dh), dtype=torch.float32, device=dev)
    sm_base = torch.rand((S_cap,), dtype=torch.float32, device=dev) * 2.0 + 0.2

    sigma_k = None if tau_kind == "sigma_none" else torch.tensor([1.0, 1.3], dtype=torch.float32, device=dev) * math.sqrt(float(dh))
    tau_val = 0.8 if tau_kind != "sigma_none" else 5.0
    tau_hot: float | torch.Tensor = torch.tensor(tau_val, device=dev, dtype=torch.float32) if tau_kind == "gpu_0d" else tau_val

    def _run(fn):
        sk = sk_base.clone().detach().requires_grad_(True)
        sv = sv_base.clone().detach().requires_grad_(True)
        sm = sm_base.clone().detach().requires_grad_(True)
        out = fn(
            sk, sv, sm, slot_docs, head_offs,
            page_size=16,
            slot_ends=slot_ends,
            sigma_k=sigma_k,
            tau_hot=tau_hot,
            page_min_slots=4,
            page_max_slots=10,
        )
        return out, (sk, sv, sm)

    pe, in_e = _run(s4.l2_pack_pages_v4_eager)
    pn, in_n = _run(s4.l2_pack_pages_v4)

    assert pn["adaptive_pages"] is True
    assert pn["page_min_slots"] == 4
    assert pn["page_max_slots"] == 10
    assert "page_k_min" not in pn and "page_k_max" not in pn
    assert torch.equal(pn["page_head_offs"], pe["page_head_offs"])
    assert torch.equal(pn["page_slot_start"], pe["page_slot_start"])
    assert torch.equal(pn["page_slot_cnt"], pe["page_slot_cnt"])
    assert torch.equal(pn["page_docs"], pe["page_docs"])
    assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
    assert torch.equal(pn["page_hard_open"], pe["page_hard_open"])
    assert int(pn["page_hard_open"].sum().item()) == int(pn["page_m"].numel())
    assert not pn["page_hard_open"][S_used:].any().item()

    # Check page_min_slots=4 invariant: any non-doc-end, non-head-end page MUST have cnt >= 4 and <= 10!
    cnts = pn["page_slot_cnt"].cpu().tolist()
    starts = pn["page_slot_start"].cpu().tolist()
    pdocs = pn["page_docs"].cpu().tolist()
    pbhs = pn["page_bh"].cpu().tolist()
    ho_cpu = head_offs.cpu().tolist()
    sdocs_cpu = slot_docs.cpu().tolist()
    for p_i, (st, cnt, pd, bh) in enumerate(zip(starts, cnts, pdocs, pbhs)):
        assert 1 <= cnt <= 10
        s_end = st + cnt - 1
        bh_end = ho_cpu[bh + 1]
        is_doc_end = (s_end + 1 == bh_end) or (sdocs_cpu[s_end + 1] != pd)
        if not is_doc_end:
            assert cnt >= 4, f"页 {p_i} 未到文档尾却违反 page_min_slots=4: cnt={cnt}"
        # 1-slot doc page must have exact page_disp == 0.0
        if cnt == 1:
            assert pn["page_disp"][p_i].item() == 0.0

    # Uniform block [15:n0] pages must have ~0 page_disp
    for p_i, st in enumerate(starts):
        if 15 <= st < n0:
            assert pn["page_disp"][p_i].item() < 1e-4

    for key in ("page_k_mean", "page_v_mean", "page_m", "page_log_m", "page_disp"):
        assert (pn[key] - pe[key]).abs().max().item() < 1e-5, f"pack fwd mismatch: {key}"

    # Full 4-output backward parity (page_k_mean, page_v_mean, page_m, page_log_m)
    g_km = torch.randn_like(pn["page_k_mean"])
    g_vm = torch.randn_like(pn["page_v_mean"])
    g_m = torch.randn_like(pn["page_m"])
    g_lm = torch.randn_like(pn["page_log_m"])

    loss_e = (
        (pe["page_k_mean"] * g_km).sum()
        + (pe["page_v_mean"] * g_vm).sum()
        + (pe["page_m"] * g_m).sum()
        + (pe["page_log_m"] * g_lm).sum()
    )
    loss_e.backward()

    loss_n = (
        (pn["page_k_mean"] * g_km).sum()
        + (pn["page_v_mean"] * g_vm).sum()
        + (pn["page_m"] * g_m).sum()
        + (pn["page_log_m"] * g_lm).sum()
    )
    loss_n.backward()

    for name, te, tn in zip(("slot_k", "slot_v", "slot_m"), in_e, in_n):
        assert tn.grad is not None and torch.isfinite(tn.grad).all(), f"{name} grad invalid"
        assert tn.grad[S_used:].abs().max().item() == 0.0, f"{name} padding grad non-zero"
        assert (tn.grad - te.grad).abs().max().item() < 1e-4, f"{name} grad mismatch"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_active_mask", [False, True])
def test_l2_cohesion_end_to_end_hot_voi_and_twohop_fwd_bwd_parity(
    dh: int, dtype: torch.dtype, use_active_mask: bool
) -> None:
    """5. 端到端几何金字塔：slot_cohesion_seal + slot_compress + l2_pack(cohesion) + l2_hot_read(GaussMax+VOI) + l2_twohop 前反向严格对齐 eager。"""
    _require_cuda()
    torch.manual_seed(4200 + dh + (1 if dtype == torch.bfloat16 else 0) + (10 if use_active_mask else 0))
    dev = "cuda"
    B, T, H = 2, 144, 2

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1) * math.sqrt(float(dh))
    # Piecewise correlated keys so L1 and L2 cohesion both produce rich multi-token slots & multi-slot pages
    raw_k = torch.randn(B, T, H, dh, device=dev, dtype=torch.float32)
    for t in range(1, T):
        if t % 5 != 0:
            raw_k[:, t] = 0.7 * raw_k[:, t - 1] + 0.7 * raw_k[:, t]
    k = (F.normalize(raw_k, dim=-1) * math.sqrt(float(dh))).to(dtype=dtype)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 72:] = 1
    mod = torch.zeros(B, T, dtype=torch.int32, device=dev)
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    fo[:, 72] = True
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3
    eb0 = torch.randn(H, device=dev, dtype=torch.float32) * 0.3 + 1.0
    eb1 = torch.randn(H, device=dev, dtype=torch.float32) * 0.3 + 1.0
    sigma_k = torch.full((H,), math.sqrt(float(dh)), device=dev, dtype=torch.float32)
    tau_cold = torch.tensor(1.05, device=dev, dtype=torch.float32)
    tau_hot = torch.tensor(1.15, device=dev, dtype=torch.float32)
    amask = (torch.rand(B, T, H, device=dev) < 0.4) if use_active_mask else None

    # Compute L1 geometric seal (no grad) -> u_b = +-1.0 (detached, zero STE)
    b_open_e = s4.slot_cohesion_seal_v4_eager(k.detach(), torch.sigmoid(w_raw.detach()), doc, mod, sigma_k, tau_cold)
    b_open_n = s4.slot_cohesion_seal_v4(k.detach(), torch.sigmoid(w_raw.detach()), doc, mod, sigma_k, tau_cold)
    assert torch.equal(b_open_n, b_open_e)
    u_b = torch.where(b_open_n, torch.ones_like(w_raw), -torch.ones_like(w_raw))

    # Eager run
    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, w_raw, sink, gam)]
    ce = s4.slot_compress_kv_v4_eager(ae[1], ae[2], u_b, ae[3], fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(
        ce["K_slot"], ce["V_slot"], ce["M_slot"], ce["slot_docs"], ce["head_offs"],
        slot_ends=ce["slot_ends"], sigma_k=sigma_k, tau_hot=tau_hot,
        page_min_slots=4, page_max_slots=10,
    )
    oh_e, voi_e, tpi_e = s4.l2_hot_read_v4_eager(ae[0], ce, pe, doc, ae[4], ae[5], top_k2=4)
    of_e, aux_e = s4.l2_twohop_expand_attn_v4_eager(
        ae[0], ce, pe, tpi_e, doc, ae[4], ae[5],
        expand_beta0=eb0, expand_beta1=eb1, top_k=4, active_mask=amask,
    )

    # NVRTC run
    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, w_raw, sink, gam)]
    cn = s4.slot_compress_kv_v4(an[1], an[2], u_b, an[3], fo, ro, doc, s_cap_ratio=4.0)
    assert int(cn["overflow_count"].item()) == 0
    pn = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        slot_ends=cn["slot_ends"], sigma_k=sigma_k, tau_hot=tau_hot,
        page_min_slots=4, page_max_slots=10,
    )
    oh_n, voi_n, tpi_n = s4.l2_hot_read_v4(an[0], cn, pn, doc, an[4], an[5], top_k2=4)
    of_n, aux_n = s4.l2_twohop_expand_attn_v4(
        an[0], cn, pn, tpi_n, doc, an[4], an[5],
        expand_beta0=eb0, expand_beta1=eb1, top_k=4, active_mask=amask,
    )

    assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
    assert torch.equal(pn["page_slot_start"], pe["page_slot_start"])
    assert torch.equal(pn["page_slot_cnt"], pe["page_slot_cnt"])
    assert (pn["page_disp"] - pe["page_disp"]).abs().max().item() < 1e-4

    gh = torch.randn_like(oh_e) * 0.2
    gf = torch.randn_like(of_e) * 0.2
    ga = torch.randn_like(aux_e["top_slot_alpha"]) * 0.1
    ((oh_e * gh).sum() + (of_e * gf).sum() + (aux_e["top_slot_alpha"] * ga).sum()).backward()
    ((oh_n * gh).sum() + (of_n * gf).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    tol_fwd = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (oh_n.float() - oh_e.float()).abs().max().item() < tol_fwd
    assert (voi_n - voi_e).abs().max().item() < (2e-4 if dtype == torch.float32 else 5e-2)
    assert torch.isfinite(voi_n).all()
    if dtype == torch.float32:
        assert torch.equal(tpi_n, tpi_e)
    assert (of_n.float() - of_e.float()).abs().max().item() < tol_fwd
    assert (aux_n["top_slot_alpha"] - aux_e["top_slot_alpha"]).abs().max().item() < tol_fwd

    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert gn.grad is not None and torch.isfinite(gn.grad).all(), f"grad {idx_i} non-finite"
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-3, f"FP32 grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-4)
            assert rel < 0.05, f"BF16 grad {idx_i}: rel={rel:.4f}"


def test_l2_gaussmax_no_aabb_size_hijack_and_voi_properties() -> None:
    """6. 验证 64D 异质页下 GaussMax 无 AABB 尺寸劫持（精准召回小页针槽）、精确 VOI 与未闭合多词 L1 细槽贡献。"""
    _require_cuda()
    torch.manual_seed(5123)
    dev = "cuda"
    B, H, dh = 1, 1, 64

    # Construct 1 small target page (4 slots aligned with 0.5*q_dir)
    # and 4 large distractor pages (32 slots each of isotropic keys strictly orthogonal to q_dir).
    # Put cluster separator on dim 0 with q_dir[0] == 0 so ±12*e0 changes NEITHER dot nor AABB!
    n_target = 4
    n_dist = 32
    n_dist_pages = 4
    n_slots_total = n_target + n_dist_pages * n_dist
    T = n_slots_total + 4 + 1  # 4 tokens in unclosed L1 slot + 1 query token

    q_dir = torch.randn(dh, device=dev)
    q_dir[0] = 0.0
    q_dir = F.normalize(q_dir, dim=-1) * math.sqrt(float(dh))
    e0 = torch.zeros(dh, device=dev)
    e0[0] = 1.0

    def _orth_unit() -> torch.Tensor:
        rk = torch.randn(dh, device=dev)
        rk[0] = 0.0
        rk = rk - (torch.dot(rk, q_dir) / torch.dot(q_dir, q_dir)) * q_dir
        return F.normalize(rk, dim=-1)

    k = torch.zeros((B, T, H, dh), device=dev, dtype=torch.float32)

    # Target page (slots 0..3): 4 slots with strong component 0.5*q_dir (true dot = 32.0!)
    for i in range(n_target):
        k[0, i, 0] = 12.0 * e0 + 0.5 * q_dir + 0.866 * _orth_unit() * math.sqrt(float(dh))

    # 4 distractor pages (32 slots each): isotropic RMS=1 keys strictly orthogonal to q_dir (true dot = 0.0!)
    off = n_target
    for _dp in range(n_dist_pages):
        for i in range(n_dist):
            k[0, off + i, 0] = -12.0 * e0 + _orth_unit() * math.sqrt(float(dh))
        off += n_dist

    # Unclosed L1 slot (tokens off .. off+3, 4 tokens with heterogeneous keys)
    k[0, off:off + 4, 0] = F.normalize(torch.randn(4, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    # Query token at T-1
    k[0, T - 1, 0] = F.normalize(torch.randn(dh, device=dev), dim=-1) * math.sqrt(float(dh))

    v = torch.randn((B, T, H, dh), device=dev, dtype=torch.float32)
    w_raw = torch.zeros((B, T, H), device=dev, dtype=torch.float32)
    u_b = torch.full((B, T, H), 5.0, device=dev, dtype=torch.float32)
    u_b[:, off + 1:off + 4, :] = -5.0  # merge off..off+3 into 1 L1 slot of len=4
    fo = torch.zeros((B, T, H), dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros((B, T, H), dtype=torch.bool, device=dev)
    doc = torch.zeros((B, T), dtype=torch.int32, device=dev)
    sink = torch.zeros((H,), device=dev, dtype=torch.float32)
    gam = torch.full((H,), 0.2, device=dev, dtype=torch.float32)

    q = torch.zeros((B, T, H, dh), device=dev, dtype=torch.float32)
    q[0, T - 1, 0] = q_dir
    q[0, 0, 0] = q_dir

    sigma_k = torch.ones((H,), device=dev, dtype=torch.float32)
    comp_e = s4.slot_compress_kv_v4_eager(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=5.0)
    comp_n = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=5.0)
    # Cross-cluster jump at slot 4 is ~24.5 > 12.0; within-cluster distance is ~8.2 < 12.0 -> pages [4, 32, 32, 32, 32, 1]!
    pe = s4.l2_pack_pages_v4_eager(
        comp_e["K_slot"], comp_e["V_slot"], comp_e["M_slot"], comp_e["slot_docs"], comp_e["head_offs"],
        slot_ends=comp_e["slot_ends"], sigma_k=sigma_k, tau_hot=12.0, page_min_slots=4, page_max_slots=32,
    )
    pn = s4.l2_pack_pages_v4(
        comp_n["K_slot"], comp_n["V_slot"], comp_n["M_slot"], comp_n["slot_docs"], comp_n["head_offs"],
        slot_ends=comp_n["slot_ends"], sigma_k=sigma_k, tau_hot=12.0, page_min_slots=4, page_max_slots=32,
    )
    assert pn["page_slot_cnt"].cpu().tolist() == [4, 32, 32, 32, 32, 1], f"Unexpected pages: {pn['page_slot_cnt'].cpu().tolist()}"

    # Demonstrate 64D AABB WOULD hijack page 0: all 4 large 32-slot distractor pages outscore true target page 0!
    K_s = comp_n["K_slot"]
    aabb_scores = []
    for p_i in range(5):
        st = int(pn["page_slot_start"][p_i].item())
        cnt = int(pn["page_slot_cnt"][p_i].item())
        ks = K_s[st:st + cnt]
        kmin, kmax = ks.amin(dim=0), ks.amax(dim=0)
        aabb_scores.append(float(torch.maximum(q_dir * kmin, q_dir * kmax).sum().item()))
    assert min(aabb_scores[1:]) > aabb_scores[0], f"Expected AABB size hijack on 32-slot distractors, got {aabb_scores}"

    # Under GaussMax (l2_hot_read_v4), page 0 MUST be ranked #1 (rank 0)!
    oh_e, voi_e, tpi_e = s4.l2_hot_read_v4_eager(q, comp_e, pe, doc, sink, gam, top_k2=4)
    oh_n, voi_n, tpi_n = s4.l2_hot_read_v4(q, comp_n, pn, doc, sink, gam, top_k2=4)
    assert torch.equal(tpi_n, tpi_e)
    assert int(tpi_n[0, T - 1, 0, 0].item()) == 0, f"GaussMax failed to rank needle page 0 first: {tpi_n[0, T - 1, 0].tolist()}"
    assert (voi_n - voi_e).abs().max().item() < 1e-4
    assert (oh_n - oh_e).abs().max().item() < 1e-4

    # At q_pos=0: no closed pages and no closed L1 slots -> voi_score MUST be exactly -20.0!
    assert voi_n[0, 0, 0].item() == pytest.approx(-20.0)
    assert voi_e[0, 0, 0].item() == pytest.approx(-20.0)

    # Verify unclosed multi-token L1 slot (slot_lens >= 2) contribution to VOI when NO closed L2 pages exist!
    T_u = 12
    q_u = F.normalize(torch.randn(1, T_u, 1, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    k_u = F.normalize(torch.randn(1, T_u, 1, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    v_u = torch.randn(1, T_u, 1, dh, device=dev)
    w_u = torch.zeros(1, T_u, 1, device=dev)
    # Create 2 closed L1 slots of length 4 each ([0..3], [4..7]) and open tail [8..11], page_size=16 -> NO closed L2 page!
    ub_u = torch.full((1, T_u, 1), -5.0, device=dev)
    ub_u[:, [0, 4, 8], :] = 5.0
    fo_u = torch.zeros(1, T_u, 1, dtype=torch.bool, device=dev)
    fo_u[:, 0] = True
    ro_u = torch.zeros(1, T_u, 1, dtype=torch.bool, device=dev)
    doc_u = torch.zeros(1, T_u, dtype=torch.int32, device=dev)

    cu_e = s4.slot_compress_kv_v4_eager(k_u, v_u, ub_u, w_u, fo_u, ro_u, doc_u, s_cap_ratio=4.0)
    cu_n = s4.slot_compress_kv_v4(k_u, v_u, ub_u, w_u, fo_u, ro_u, doc_u, s_cap_ratio=4.0)
    pu_e = s4.l2_pack_pages_v4_eager(cu_e["K_slot"], cu_e["V_slot"], cu_e["M_slot"], cu_e["slot_docs"], cu_e["head_offs"], page_size=16, slot_ends=cu_e["slot_ends"])
    pu_n = s4.l2_pack_pages_v4(cu_n["K_slot"], cu_n["V_slot"], cu_n["M_slot"], cu_n["slot_docs"], cu_n["head_offs"], page_size=16, slot_ends=cu_n["slot_ends"])
    _, voiu_e, tpiu_e = s4.l2_hot_read_v4_eager(q_u, cu_e, pu_e, doc_u, sink, gam, top_k2=4)
    _, voiu_n, tpiu_n = s4.l2_hot_read_v4(q_u, cu_n, pu_n, doc_u, sink, gam, top_k2=4)
    assert (tpiu_n == -1).all().item()  # no closed pages at all!
    assert (voiu_n[:, :4, :] == -20.0).all().item()  # before slot 0 closes at t=3 (visible at t>=4)
    assert (voiu_n[:, 4:, :] > -19.0).all().item()   # unclosed L1 slots of len=4 contribute real VOI!
    assert (voiu_n - voiu_e).abs().max().item() < 1e-4


def test_l2_cohesion_exact_equivalences_and_strict_causality() -> None:
    """7. 验证几何金字塔全展开==L1、零展开==热路，以及端到端严格因果无未来泄漏与前缀流式等价。"""
    _require_cuda()
    torch.manual_seed(5500)
    dev = "cuda"
    B, T, H, dh = 2, 160, 2, 64

    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    raw_k = torch.randn(B, T, H, dh, device=dev)
    for t in range(1, T):
        if t % 4 != 0:
            raw_k[:, t] = 0.65 * raw_k[:, t - 1] + 0.75 * raw_k[:, t]
    k = F.normalize(raw_k, dim=-1) * math.sqrt(float(dh))
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    w_raw = torch.randn(B, T, H, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 100:] = 1
    mod = torch.zeros(B, T, dtype=torch.int32, device=dev)
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    sink = torch.randn(H, device=dev) * 0.2
    gam = torch.rand(H, device=dev) * 0.3
    sigma_k = torch.full((H,), math.sqrt(float(dh)), device=dev, dtype=torch.float32)

    def _run_pipeline(q_in, k_in, v_in, wr_in, doc_in, mod_in):
        Ti = int(k_in.shape[1])
        b_open = s4.slot_cohesion_seal_v4(k_in, torch.sigmoid(wr_in), doc_in, mod_in, sigma_k, 1.0)
        u_b = torch.where(b_open, torch.ones_like(wr_in), -torch.ones_like(wr_in))
        fo = torch.zeros((B, Ti, H), dtype=torch.bool, device=dev)
        fo[:, 0] = True
        if Ti > 1:
            fo[:, 1:] = ((doc_in[:, 1:] != doc_in[:, :-1]) | (mod_in[:, 1:] != mod_in[:, :-1])).unsqueeze(-1)
        comp = s4.slot_compress_kv_v4(k_in, v_in, u_b, wr_in, fo, ro[:, :Ti], doc_in, s_cap_ratio=4.0)
        pages = s4.l2_pack_pages_v4(
            comp["K_slot"], comp["V_slot"], comp["M_slot"], comp["slot_docs"], comp["head_offs"],
            slot_ends=comp["slot_ends"], sigma_k=sigma_k, tau_hot=1.1,
            page_min_slots=4, page_max_slots=10,
        )
        oh, voi, tpi = s4.l2_hot_read_v4(q_in, comp, pages, doc_in, sink, gam, top_k2=4)
        of, _ = s4.l2_twohop_expand_attn_v4(q_in, comp, pages, tpi, doc_in, sink, gam, top_k=4)
        return oh, voi, tpi, of, comp, pages

    with torch.no_grad():
        oh_ref, voi_ref, tpi_ref, of_ref, comp_ref, pages_ref = _run_pipeline(q, k, v, w_raw, doc, mod)

        # (A) Full expansion == L1; zero expansion == hot read
        o_l1, _ = s4.slot_attend_cached_v4(q, comp_ref, doc, sink, gam)
        _, _, tpi_all = s4.l2_hot_read_v4(q, comp_ref, pages_ref, doc, sink, gam, top_k2=64)
        o_2hop_all, _ = s4.l2_twohop_expand_attn_v4(q, comp_ref, pages_ref, tpi_all, doc, sink, gam)
        assert (o_2hop_all - o_l1).abs().max().item() < 1e-5
        tpi_none = torch.full_like(tpi_ref, -1)
        o_2hop_none, _ = s4.l2_twohop_expand_attn_v4(q, comp_ref, pages_ref, tpi_none, doc, sink, gam)
        assert (o_2hop_none - oh_ref).abs().max().item() < 1e-5

        # (B) Strict causality: tamper ALL tokens t > q_tok + streaming prefix equivalence
        cpos_vals = [int(x) for x in pages_ref["page_close_pos"].cpu().tolist() if 5 < int(x) < T - 2]
        test_qtoks = sorted(
            {15, 45, 79, 99, 100, 125}
            | {min(T - 2, x) for x in cpos_vals[:4]}
            | {min(T - 2, x + 1) for x in cpos_vals[:4]}
        )

        for q_tok in test_qtoks:
            q_m = q.clone()
            k_m = k.clone()
            v_m = v.clone()
            wr_m = w_raw.clone()
            doc_m = doc.clone()
            mod_m = mod.clone()
            if q_tok + 1 < T:
                q_m[:, q_tok + 1:] = torch.randn_like(q_m[:, q_tok + 1:])
                k_m[:, q_tok + 1:] = torch.randn_like(k_m[:, q_tok + 1:])
                v_m[:, q_tok + 1:] = torch.randn_like(v_m[:, q_tok + 1:])
                wr_m[:, q_tok + 1:] = torch.randn_like(wr_m[:, q_tok + 1:]) * 3.0
                doc_m[:, q_tok + 1:] = doc_m[:, q_tok:q_tok + 1] + 5
                mod_m[:, q_tok + 1:] = 3

            oh_m, voi_m, _, of_m, _, _ = _run_pipeline(q_m, k_m, v_m, wr_m, doc_m, mod_m)
            assert (oh_m[:, :q_tok + 1] - oh_ref[:, :q_tok + 1]).abs().max().item() < 1e-5, f"hot leak at {q_tok}"
            assert (voi_m[:, :q_tok + 1] - voi_ref[:, :q_tok + 1]).abs().max().item() < 1e-5, f"voi leak at {q_tok}"
            assert (of_m[:, :q_tok + 1] - of_ref[:, :q_tok + 1]).abs().max().item() < 1e-5, f"twohop leak at {q_tok}"

            oh_p, voi_p, _, of_p, _, _ = _run_pipeline(
                q[:, :q_tok + 1], k[:, :q_tok + 1], v[:, :q_tok + 1],
                w_raw[:, :q_tok + 1], doc[:, :q_tok + 1], mod[:, :q_tok + 1],
            )
            assert (oh_p[:, q_tok] - oh_ref[:, q_tok]).abs().max().item() < 1e-5, f"hot stream mismatch at {q_tok}"
            assert (voi_p[:, q_tok] - voi_ref[:, q_tok]).abs().max().item() < 1e-5, f"voi stream mismatch at {q_tok}"
            assert (of_p[:, q_tok] - of_ref[:, q_tok]).abs().max().item() < 1e-5, f"twohop stream mismatch at {q_tok}"


def test_l2_cohesion_boundary_extremes_and_300k_grid() -> None:
    """8. 边界极限测试（max=32 满页截断、min=4 防碎片、单槽文档、S_used==0）与 T=300,000 (grid.x=75,000) 超长核发射。"""
    _require_cuda()
    torch.manual_seed(6600)
    dev = "cuda"

    # Part A: Boundary extremes
    B, T, H, dh = 1, 140, 2, 64
    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    k = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1) * math.sqrt(float(dh))
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    u_b = torch.full((B, T, H), 4.0, device=dev)  # every token opens a slot -> 139 closed slots/head
    w_raw = torch.zeros(B, T, H, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    sink = torch.zeros(H, device=dev)
    gam = torch.full((H,), 0.2, device=dev)
    sigma_k = torch.full((H,), math.sqrt(float(dh)), device=dev)

    cn = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=5.0)
    # Huge tau_hot -> forced cap truncation at page_max_slots=32: 139 = 32+32+32+32+11
    pn_hi = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        slot_ends=cn["slot_ends"], sigma_k=sigma_k, tau_hot=1e4, page_min_slots=4, page_max_slots=32,
    )
    assert pn_hi["page_slot_cnt"].cpu().tolist() == [32, 32, 32, 32, 11, 32, 32, 32, 32, 11]

    # Tiny tau_hot -> forced fragment protection at page_min_slots=4: every non-tail page has cnt == 4!
    pn_lo = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        slot_ends=cn["slot_ends"], sigma_k=sigma_k, tau_hot=1e-5, page_min_slots=4, page_max_slots=32,
    )
    expected_lo = [4] * 34 + [3]
    assert pn_lo["page_slot_cnt"].cpu().tolist() == expected_lo + expected_lo

    # S_used == 0 boundary (T=1 -> 0 closed slots -> 0 pages)
    cn_z = s4.slot_compress_kv_v4(k[:, :1], v[:, :1], u_b[:, :1], w_raw[:, :1], fo[:, :1], ro[:, :1], doc[:, :1])
    assert int(cn_z["head_offs"][-1].item()) == 0
    pn_z = s4.l2_pack_pages_v4(
        cn_z["K_slot"], cn_z["V_slot"], cn_z["M_slot"], cn_z["slot_docs"], cn_z["head_offs"],
        slot_ends=cn_z["slot_ends"], sigma_k=sigma_k, tau_hot=1.2, page_min_slots=4, page_max_slots=32,
    )
    assert int(pn_z["page_m"].numel()) == 0
    assert int(pn_z["page_disp"].numel()) == 0
    oh_z, voi_z, tpi_z = s4.l2_hot_read_v4(q[:, :1], cn_z, pn_z, doc[:, :1], sink, gam, top_k2=4)
    assert torch.isfinite(oh_z).all()
    assert (voi_z == -20.0).all().item()
    assert (tpi_z == -1).all().item()

    # Part B: Ultra-long T = 300,000 (n_q_blks = 75,000 > 65,535)
    B_l, T_l, H_l = 1, 300_000, 1
    assert (T_l + 3) // 4 > 65535
    q_l = F.normalize(torch.randn(B_l, T_l, H_l, dh, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k_l = F.normalize(torch.randn(B_l, T_l, H_l, dh, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    v_l = (torch.randn(B_l, T_l, H_l, dh, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w_l = torch.zeros((B_l, T_l, H_l), device=dev, dtype=torch.float32, requires_grad=True)
    doc_l = torch.zeros((B_l, T_l), dtype=torch.int32, device=dev)
    doc_l[:, 150_000:] = 1
    mod_l = torch.zeros((B_l, T_l), dtype=torch.int32, device=dev)
    fo_l = torch.zeros((B_l, T_l, H_l), dtype=torch.bool, device=dev)
    fo_l[:, ::4096] = True
    ro_l = torch.zeros((B_l, T_l, H_l), dtype=torch.bool, device=dev)
    sink_l = torch.zeros(H_l, device=dev, dtype=torch.float32, requires_grad=True)
    gam_l = torch.full((H_l,), 0.2, device=dev, dtype=torch.float32, requires_grad=True)
    sig_l = torch.ones(H_l, device=dev, dtype=torch.float32)

    # Exercise slot_cohesion_seal_v4 at T=300,000 (high tau so sparse opens -> fast)
    b_open_l = s4.slot_cohesion_seal_v4(k_l.detach(), torch.sigmoid(w_l.detach()), doc_l, mod_l, sig_l, 10.0)
    assert b_open_l.shape == (B_l, T_l, H_l) and b_open_l[:, 0].all().item() and b_open_l[:, 150_000].all().item()

    u_b_l = torch.full((B_l, T_l, H_l), -8.0, device=dev, dtype=torch.float32)
    comp_l = s4.slot_compress_kv_v4(k_l, v_l, u_b_l, w_l, fo_l, ro_l, doc_l, s_cap_ratio=0.01)
    assert int(comp_l["head_offs"][-1].item()) >= 70

    pages_l = s4.l2_pack_pages_v4(
        comp_l["K_slot"], comp_l["V_slot"], comp_l["M_slot"], comp_l["slot_docs"], comp_l["head_offs"],
        slot_ends=comp_l["slot_ends"], sigma_k=sig_l, tau_hot=0.01, page_min_slots=4, page_max_slots=32,
    )
    assert int(pages_l["page_m"].numel()) >= 6
    assert torch.isfinite(pages_l["page_disp"]).all()

    o_hot_l, voi_l, top_pidx_l = s4.l2_hot_read_v4(q_l, comp_l, pages_l, doc_l, sink_l, gam_l, top_k2=4)
    assert o_hot_l.shape == (B_l, T_l, H_l, dh)
    assert torch.isfinite(o_hot_l).all() and torch.isfinite(voi_l).all()

    amask_l = torch.zeros((B_l, T_l, H_l), dtype=torch.bool, device=dev)
    amask_l[:, ::1000] = True
    amask_l[:, -1] = True
    o_full_l, _ = s4.l2_twohop_expand_attn_v4(q_l, comp_l, pages_l, top_pidx_l, doc_l, sink_l, gam_l, top_k=4, active_mask=amask_l)
    assert torch.isfinite(o_full_l).all()

    o_l1_l, _ = s4.slot_attend_cached_v4(q_l, comp_l, doc_l, sink_l, gam_l)
    assert torch.isfinite(o_l1_l).all()

    loss = o_hot_l[:, -64:].float().mean() + o_full_l[:, -64:].float().mean() + o_l1_l[:, -64:].float().mean()
    loss.backward()
    for name, t in (("q", q_l), ("k", k_l), ("v", v_l), ("w_raw", w_l), ("sink", sink_l), ("gam", gam_l)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"300k grad {name} invalid"
    torch.cuda.synchronize()
