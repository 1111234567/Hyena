# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 自适应 L2 章页打包、显式因果闭合位、无偏 Merge-STE 与超长 300k 核网格发射单元测试。"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import src.slot_mha_v4_nvrtc as s4


def _require_cuda() -> None:
    if not torch.cuda.is_available() or not s4.slot_mha_v4_available():
        pytest.skip("需要支持 CUDA + NVRTC 的 GPU 环境")


def test_v4_kernels_online_and_offline_zero_spill() -> None:
    """1. 验证离线与在线编译所有 v4 NVRTC 核均满足 local_spill_bytes == 0。"""
    _require_cuda()
    info = s4.get_slot_mha_v4_kernel_info()
    assert info["available"] is True
    assert info["bin_kind"] == "cubin"
    assert info["local_spill_bytes"] == 0, f"在线编译存在栈溢出：{info}"
    assert "dh64_k4_l2_pack_bwd_ste_kernel" in info["l2_kernels"]
    assert "dh128_k8_l2_pack_bwd_ste_kernel" in info["l2_kernels"]
    for kname, meta in info["l2_kernels"].items():
        assert meta["local_spill_bytes"] == 0, f"{kname} 在线编译栈溢出：{meta}"

    off = s4.compile_slot_mha_v4_offline()
    assert off["local_spill_bytes"] == 0, f"离线编译存在栈溢出：{off}"
    for kname, meta in off["l2_kernels"].items():
        assert meta["local_spill_bytes"] == 0, f"{kname} 离线编译栈溢出：{meta}"


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("with_slot_ends", [False, True])
def test_l2_fixed_mode_backward_compat_parity(dh: int, with_slot_ends: bool) -> None:
    """2. 验证 page_open_prob=None 固定模式 100% 向后兼容并与 eager 逐位/1e-5 一致。"""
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
    oh_e, ent_e, tpi_e = s4.l2_hot_read_v4_eager(ae[0], ce, pe, doc, ae[5], ae[6], top_k2=4)
    of_e, _ = s4.l2_twohop_expand_attn_v4_eager(ae[0], ce, pe, tpi_e, doc, ae[5], ae[6], top_k=4)

    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    cn = s4.slot_compress_kv_v4(an[1], an[2], an[3], an[4], fo, ro, doc, s_cap_ratio=4.0)
    pn = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        page_size=page_size,
        slot_ends=cn["slot_ends"] if with_slot_ends else None,
    )
    oh_n, ent_n, tpi_n = s4.l2_hot_read_v4(an[0], cn, pn, doc, an[5], an[6], top_k2=4)
    of_n, _ = s4.l2_twohop_expand_attn_v4(an[0], cn, pn, tpi_n, doc, an[5], an[6], top_k=4)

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
        assert "page_close_pos" in pn and "page_close_pos" in pe
        assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
        # Verify exact fixed-mode page_close_pos contract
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
    else:
        assert "page_close_pos" not in pn and "page_close_pos" not in pe

    assert (pn["page_k_mean"] - pe["page_k_mean"]).abs().max().item() < 1e-5
    assert (pn["page_v_mean"] - pe["page_v_mean"]).abs().max().item() < 1e-5
    assert (pn["page_m"] - pe["page_m"]).abs().max().item() < 1e-5
    assert (pn["page_log_m"] - pe["page_log_m"]).abs().max().item() < 1e-5
    assert (pn["page_k_min"] - pe["page_k_min"]).abs().max().item() < 1e-5
    assert (pn["page_k_max"] - pe["page_k_max"]).abs().max().item() < 1e-5

    gh = torch.randn_like(oh_e) * 0.2
    gf = torch.randn_like(of_e) * 0.2
    ((oh_e * gh).sum() + (of_e * gf).sum()).backward()
    ((oh_n * gh).sum() + (of_n * gf).sum()).backward()

    assert (oh_n - oh_e).abs().max().item() < 1e-5
    assert (ent_n - ent_e).abs().max().item() < 1e-5
    assert (of_n - of_e).abs().max().item() < 1e-5
    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert torch.isfinite(gn.grad).all()
        assert (gn.grad - ge.grad).abs().max().item() < 1e-4, f"fixed mode grad {idx_i}"


@pytest.mark.parametrize("dh", [64, 128])
def test_l2_pack_adaptive_standalone_fwd_and_full_bwd_parity(dh: int) -> None:
    """3a. 独立测试自适应 l2_pack_pages_v4：全量 6 输出反向至 d_slot_k/v/m 和 d_page_open_prob 严格对齐 eager。"""
    _require_cuda()
    torch.manual_seed(3100 + dh)
    dev = "cuda"
    # 3 heads (including 1 empty head + Arena trailing padding slots)
    BH = 3
    n0, n1, n2 = 25, 0, 22
    S_used = n0 + n1 + n2
    S_cap = S_used + 9  # trailing unused padding slots

    head_offs = torch.tensor([0, n0, n0 + n1, S_used], dtype=torch.int32, device=dev)
    slot_docs = torch.zeros((S_cap,), dtype=torch.int32, device=dev)
    slot_docs[13:n0] = 1
    slot_docs[n0 + 10:S_used] = 2
    slot_ends = torch.arange(S_cap, dtype=torch.int32, device=dev) * 3 + 2

    sk_base = torch.randn((S_cap, dh), dtype=torch.float32, device=dev)
    # Introduce deliberate exact ties for k_min/k_max tie-splitting test
    sk_base[1, :4] = sk_base[0, :4]
    sk_base[2, :4] = sk_base[0, :4]
    sv_base = torch.randn((S_cap, dh), dtype=torch.float32, device=dev)
    sm_base = torch.rand((S_cap,), dtype=torch.float32, device=dev) * 2.0 + 0.2

    prob_base = torch.rand((S_cap,), dtype=torch.float32, device=dev)
    # Ensure several slots are above/below 0.5 and also test forced_open & rand_open & cap hit (max_slots=6)
    prob_base[3:12] = 0.2  # triggers page_max_slots=6 forced cap split at slot 9!
    prob_base[15] = 0.8
    prob_base[20] = 0.75
    prob_base[n0 + 4] = 0.9
    prob_base[n0 + 14] = 0.85

    forced = torch.zeros((S_cap,), dtype=torch.bool, device=dev)
    forced[15] = True  # explicitly forced -> must receive 0 STE grad even though prob=0.8!
    rand_open = torch.zeros((S_cap,), dtype=torch.bool, device=dev)
    rand_open[n0 + 17] = True  # random exploration probe -> MUST receive non-zero STE grad!
    prob_base[n0 + 17] = 0.2

    def _run(fn):
        sk = sk_base.clone().detach().requires_grad_(True)
        sv = sv_base.clone().detach().requires_grad_(True)
        sm = sm_base.clone().detach().requires_grad_(True)
        pr = prob_base.clone().detach().requires_grad_(True)
        out = fn(
            sk, sv, sm, slot_docs, head_offs,
            page_size=16,
            slot_ends=slot_ends,
            page_open_prob=pr,
            page_forced_open=forced,
            page_rand_open=rand_open,
            page_max_slots=6,
        )
        return out, (sk, sv, sm, pr)

    pe, in_e = _run(s4.l2_pack_pages_v4_eager)
    pn, in_n = _run(s4.l2_pack_pages_v4)

    assert pn["adaptive_pages"] is True
    assert pn["page_max_slots"] == 6
    assert torch.equal(pn["page_head_offs"], pe["page_head_offs"])
    assert torch.equal(pn["page_slot_start"], pe["page_slot_start"])
    assert torch.equal(pn["page_slot_cnt"], pe["page_slot_cnt"])
    assert torch.equal(pn["page_docs"], pe["page_docs"])
    assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
    assert torch.equal(pn["page_hard_open"], pe["page_hard_open"])
    assert int(pn["page_hard_open"].sum().item()) == int(pn["page_m"].numel())
    assert not pn["page_hard_open"][S_used:].any().item()

    for key in ("page_k_mean", "page_v_mean", "page_m", "page_log_m", "page_k_min", "page_k_max"):
        assert (pn[key] - pe[key]).abs().max().item() < 1e-5, f"pack fwd mismatch: {key}"

    # Zero forward bias check: perturb probabilities without crossing 0.5
    prob_pert = torch.where(prob_base >= 0.5, torch.full_like(prob_base, 0.99), torch.full_like(prob_base, 0.01))
    pn_pert = s4.l2_pack_pages_v4(
        sk_base, sv_base, sm_base, slot_docs, head_offs,
        slot_ends=slot_ends, page_open_prob=prob_pert,
        page_forced_open=forced, page_rand_open=rand_open, page_max_slots=6,
    )
    assert torch.equal(pn_pert["page_slot_start"], pn["page_slot_start"])
    assert torch.equal(pn_pert["page_k_mean"], pn["page_k_mean"])
    assert torch.equal(pn_pert["page_k_min"], pn["page_k_min"])

    # Full 6-output backward parity
    g_km = torch.randn_like(pn["page_k_mean"])
    g_vm = torch.randn_like(pn["page_v_mean"])
    g_m = torch.randn_like(pn["page_m"])
    g_lm = torch.randn_like(pn["page_log_m"])
    g_lo = torch.randn_like(pn["page_k_min"])
    g_hi = torch.randn_like(pn["page_k_max"])

    loss_e = (
        (pe["page_k_mean"] * g_km).sum()
        + (pe["page_v_mean"] * g_vm).sum()
        + (pe["page_m"] * g_m).sum()
        + (pe["page_log_m"] * g_lm).sum()
        + (pe["page_k_min"] * g_lo).sum()
        + (pe["page_k_max"] * g_hi).sum()
    )
    loss_e.backward()

    loss_n = (
        (pn["page_k_mean"] * g_km).sum()
        + (pn["page_v_mean"] * g_vm).sum()
        + (pn["page_m"] * g_m).sum()
        + (pn["page_log_m"] * g_lm).sum()
        + (pn["page_k_min"] * g_lo).sum()
        + (pn["page_k_max"] * g_hi).sum()
    )
    loss_n.backward()

    for name, te, tn in zip(("slot_k", "slot_v", "slot_m", "page_open_prob"), in_e, in_n):
        assert tn.grad is not None and torch.isfinite(tn.grad).all(), f"{name} grad invalid"
        assert (tn.grad - te.grad).abs().max().item() < 1e-4, f"{name} grad mismatch"

    g_prob = in_n[3].grad
    # Explicitly forced slot (15), head starts (0, n0), doc changes (13, n0+10), cap-hit slot, and padding MUST be 0
    assert g_prob[0].item() == 0.0
    assert g_prob[13].item() == 0.0
    assert g_prob[15].item() == 0.0
    assert g_prob[n0].item() == 0.0
    assert g_prob[n0 + 10].item() == 0.0
    assert g_prob[S_used:].abs().max().item() == 0.0
    # Non-forced boundaries (slot 20, rand_open slot n0+17) MUST receive non-zero STE gradient!
    assert g_prob[20].abs().item() > 1e-4
    assert g_prob[n0 + 17].abs().item() > 1e-4

    # Bounding-box tightening sign check: minimizing sum(k_max - k_min) must give grad <= 0 on eligible splits
    pr_bb = prob_base.clone().detach().requires_grad_(True)
    pn_bb = s4.l2_pack_pages_v4(
        sk_base, sv_base, sm_base, slot_docs, head_offs,
        slot_ends=slot_ends, page_open_prob=pr_bb,
        page_forced_open=forced, page_rand_open=rand_open, page_max_slots=6,
    )
    (pn_bb["page_k_max"] - pn_bb["page_k_min"]).sum().backward()
    assert pr_bb.grad[20].item() < -1e-4
    assert pr_bb.grad[n0 + 17].item() < -1e-4
    assert (pr_bb.grad <= 1e-6).all().item()


@pytest.mark.parametrize("dh", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_active_mask", [False, True])
def test_l2_adaptive_end_to_end_hot_and_twohop_fwd_bwd_parity(
    dh: int, dtype: torch.dtype, use_active_mask: bool
) -> None:
    """3b. 端到端自适应动态切页：l2_pack + l2_hot_read + l2_twohop_expand（含 active_mask）全量前向反向严格对齐 eager。"""
    _require_cuda()
    torch.manual_seed(4200 + dh + (1 if dtype == torch.bfloat16 else 0) + (10 if use_active_mask else 0))
    dev = "cuda"
    B, T, H = 2, 128, 2
    page_max_slots = 10

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev, dtype=dtype) * 0.5
    u_b = torch.randn(B, T, H, device=dev, dtype=torch.float32) + 0.4
    w_raw = torch.randn(B, T, H, device=dev, dtype=torch.float32)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 64:] = 1
    sink = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    gam = torch.rand(H, device=dev, dtype=torch.float32) * 0.3
    eb0 = torch.randn(H, device=dev, dtype=torch.float32) * 0.3 + 1.0
    eb1 = torch.randn(H, device=dev, dtype=torch.float32) * 0.3 + 1.0
    amask = (torch.rand(B, T, H, device=dev) < 0.35) if use_active_mask else None

    # Pre-probe closed slot count so both eager & NVRTC use identical PageGate probs on valid slots
    with torch.no_grad():
        comp_ref = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=4.0)
        assert int(comp_ref["overflow_count"].item()) == 0
        S_cap = int(comp_ref["K_slot"].shape[0])
        S_used = int(comp_ref["head_offs"][-1].item())
        assert S_used >= 30
        prob_init_cap = torch.rand(S_cap, device=dev, dtype=torch.float32) * 0.65  # ~23% open
        pfo_cap = torch.zeros(S_cap, dtype=torch.bool, device=dev)
        pro_cap = torch.rand(S_cap, device=dev) < 0.08

    # Eager run (uses S_used slots)
    ae = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    prob_e = prob_init_cap[:S_used].clone().detach().requires_grad_(True)
    ce = s4.slot_compress_kv_v4_eager(ae[1], ae[2], ae[3], ae[4], fo, ro, doc, s_cap_ratio=4.0)
    pe = s4.l2_pack_pages_v4_eager(
        ce["K_slot"], ce["V_slot"], ce["M_slot"], ce["slot_docs"], ce["head_offs"],
        slot_ends=ce["slot_ends"],
        page_open_prob=prob_e,
        page_forced_open=pfo_cap[:S_used],
        page_rand_open=pro_cap[:S_used],
        page_max_slots=page_max_slots,
    )
    oh_e, ent_e, tpi_e = s4.l2_hot_read_v4_eager(ae[0], ce, pe, doc, ae[5], ae[6], top_k2=4)
    of_e, aux_e = s4.l2_twohop_expand_attn_v4_eager(
        ae[0], ce, pe, tpi_e, doc, ae[5], ae[6],
        expand_beta0=eb0, expand_beta1=eb1, top_k=4, active_mask=amask,
    )

    # NVRTC run (uses S_cap Arena slots)
    an = [t.clone().detach().requires_grad_(True) for t in (q, k, v, u_b, w_raw, sink, gam)]
    prob_n = prob_init_cap.clone().detach().requires_grad_(True)
    cn = s4.slot_compress_kv_v4(an[1], an[2], an[3], an[4], fo, ro, doc, s_cap_ratio=4.0)
    pn = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        slot_ends=cn["slot_ends"],
        page_open_prob=prob_n,
        page_forced_open=pfo_cap,
        page_rand_open=pro_cap,
        page_max_slots=page_max_slots,
    )
    oh_n, ent_n, tpi_n = s4.l2_hot_read_v4(an[0], cn, pn, doc, an[5], an[6], top_k2=4)
    of_n, aux_n = s4.l2_twohop_expand_attn_v4(
        an[0], cn, pn, tpi_n, doc, an[5], an[6],
        expand_beta0=eb0, expand_beta1=eb1, top_k=4, active_mask=amask,
    )

    assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
    assert torch.equal(pn["page_slot_start"], pe["page_slot_start"])
    assert torch.equal(pn["page_slot_cnt"], pe["page_slot_cnt"])

    gh = torch.randn_like(oh_e) * 0.25
    gf = torch.randn_like(of_e) * 0.25
    ga = torch.randn_like(aux_e["top_slot_alpha"]) * 0.1
    ((oh_e * gh).sum() + (of_e * gf).sum() + (aux_e["top_slot_alpha"] * ga).sum()).backward()
    ((oh_n * gh).sum() + (of_n * gf).sum() + (aux_n["top_slot_alpha"] * ga).sum()).backward()

    tol_fwd = 1e-4 if dtype == torch.float32 else 2.5e-2
    assert (oh_n.float() - oh_e.float()).abs().max().item() < tol_fwd
    assert (ent_n - ent_e).abs().max().item() < tol_fwd
    assert (of_n.float() - of_e.float()).abs().max().item() < tol_fwd
    assert (aux_n["top_slot_alpha"] - aux_e["top_slot_alpha"]).abs().max().item() < tol_fwd

    for idx_i, (ge, gn) in enumerate(zip(ae, an)):
        assert gn.grad is not None and torch.isfinite(gn.grad).all(), f"grad {idx_i} non-finite"
        if dtype == torch.float32:
            assert (gn.grad - ge.grad).abs().max().item() < 1e-3, f"FP32 grad {idx_i}"
        else:
            rel = (gn.grad.float() - ge.grad.float()).norm().item() / (ge.grad.float().norm().item() + 1e-4)
            assert rel < 0.05, f"BF16 grad {idx_i}: rel={rel:.4f}"

    assert prob_n.grad is not None and torch.isfinite(prob_n.grad).all()
    assert prob_n.grad[S_used:].abs().max().item() == 0.0
    assert prob_n.grad[:S_used].abs().max().item() > 1e-4, "d_page_open_prob 不应全零"
    if dtype == torch.float32:
        assert (prob_n.grad[:S_used] - prob_e.grad).abs().max().item() < 1e-3
    else:
        rel_p = (prob_n.grad[:S_used] - prob_e.grad).norm().item() / (prob_e.grad.norm().item() + 1e-4)
        assert rel_p < 0.05, f"BF16 d_page_open_prob rel={rel_p:.4f}"


def test_l2_adaptive_exact_equivalences_and_unbiased_uniform_kv() -> None:
    """3c. 验证自适应变长页下：全展开 == L1、零展开 == 热路、同质 KV 无偏零梯。"""
    _require_cuda()
    torch.manual_seed(4501)
    dev = "cuda"
    B, T, H, dh = 2, 144, 2, 64

    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    u_b = torch.randn(B, T, H, device=dev) + 0.5
    w_raw = torch.randn(B, T, H, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 72:] = 1
    sink = torch.randn(H, device=dev) * 0.2
    gam = torch.rand(H, device=dev) * 0.3

    with torch.no_grad():
        comp = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=4.0)
        prob = torch.rand(comp["K_slot"].shape[0], device=dev)
        pages = s4.l2_pack_pages_v4(
            comp["K_slot"], comp["V_slot"], comp["M_slot"], comp["slot_docs"], comp["head_offs"],
            slot_ends=comp["slot_ends"], page_open_prob=prob, page_max_slots=64,
        )
        o_l1, _ = s4.slot_attend_cached_v4(q, comp, doc, sink, gam)
        oh, _, tpi_all = s4.l2_hot_read_v4(q, comp, pages, doc, sink, gam, top_k2=64)
        o_2hop_all, _ = s4.l2_twohop_expand_attn_v4(q, comp, pages, tpi_all, doc, sink, gam)
        assert (o_2hop_all - o_l1).abs().max().item() < 1e-5

        tpi_none = torch.full_like(tpi_all[:, :, :, :4], -1)
        o_2hop_none, _ = s4.l2_twohop_expand_attn_v4(q, comp, pages, tpi_none, doc, sink, gam)
        assert (o_2hop_none - oh).abs().max().item() < 1e-5

    # Uniform K, V per doc: merging or splitting pages changes attention output by 0 -> unbiased Merge-STE MUST be 0!
    k_uni = F.normalize(torch.randn(1, 1, H, dh, device=dev), dim=-1).expand(B, T, H, dh).contiguous()
    v_uni = torch.randn(1, 1, H, dh, device=dev).expand(B, T, H, dh).contiguous()
    comp_u = s4.slot_compress_kv_v4(k_uni, v_uni, u_b, w_raw, fo, ro, doc, s_cap_ratio=4.0)
    prob_u = torch.rand(comp_u["K_slot"].shape[0], device=dev).requires_grad_(True)
    pages_u = s4.l2_pack_pages_v4(
        comp_u["K_slot"], comp_u["V_slot"], comp_u["M_slot"], comp_u["slot_docs"], comp_u["head_offs"],
        slot_ends=comp_u["slot_ends"], page_open_prob=prob_u, page_max_slots=64,
    )
    oh_u, _, tpi_u = s4.l2_hot_read_v4(q, comp_u, pages_u, doc, sink, gam, top_k2=4)
    of_u, _ = s4.l2_twohop_expand_attn_v4(q, comp_u, pages_u, tpi_u, doc, sink, gam)
    assert (oh_u - of_u).abs().max().item() < 1e-5
    ((oh_u * torch.randn_like(oh_u)).sum() + (of_u * torch.randn_like(of_u)).sum()).backward()
    assert prob_u.grad is not None
    assert prob_u.grad.abs().max().item() < 1e-5


def test_l2_adaptive_strict_causal_zero_future_leakage() -> None:
    """4. 严格因果无未来泄漏测试：篡改 t > q_tok 的所有 token 与未来槽的 page_open_prob，q_tok 处输出 0 漂移。"""
    _require_cuda()
    torch.manual_seed(5500)
    dev = "cuda"
    B, T, H, dh = 2, 160, 2, 64
    page_max_slots = 10

    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    u_b = torch.randn(B, T, H, device=dev) + 0.6
    w_raw = torch.randn(B, T, H, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 100:] = 1
    sink = torch.randn(H, device=dev) * 0.2
    gam = torch.rand(H, device=dev) * 0.3

    # Deterministic PageGate function of stopgrad(K_slot, M_slot) alone (mirrors streaming PageGate!)
    w_pk = torch.randn(H, dh, device=dev) * 0.5
    w_pm = torch.randn(H, device=dev) * 0.3
    b_p = torch.full((H,), -0.2, device=dev)

    def _run_pipeline(q_in, k_in, v_in, ub_in, wr_in, doc_in, flip_future_qtok: int | None = None):
        comp = s4.slot_compress_kv_v4(k_in, v_in, ub_in, wr_in, fo[:, :k_in.shape[1]], ro[:, :k_in.shape[1]], doc_in, s_cap_ratio=4.0)
        K_s = comp["K_slot"]
        M_s = comp["M_slot"]
        s_ends = comp["slot_ends"]
        ho = comp["head_offs"]
        S_tot = K_s.shape[0]
        prob = torch.zeros(S_tot, device=dev, dtype=torch.float32)
        for b_i in range(B):
            for h_i in range(H):
                bh = b_i * H + h_i
                s0, s1 = int(ho[bh].item()), int(ho[bh + 1].item())
                if s1 > s0:
                    ks = K_s[s0:s1]
                    ms = M_s[s0:s1]
                    logits = (ks * w_pk[h_i]).sum(dim=-1) + w_pm[h_i] * torch.log1p(ms.clamp_min(0.0)) + b_p[h_i]
                    prob[s0:s1] = torch.sigmoid(logits)
        if flip_future_qtok is not None:
            # Adversarially flip page_open_prob on EVERY slot whose slot_ends[s] >= q_tok!
            future_slots = (s_ends >= flip_future_qtok) | (s_ends < 0)
            prob = torch.where(future_slots, torch.where(prob >= 0.5, torch.full_like(prob, 0.01), torch.full_like(prob, 0.99)), prob)
        pages = s4.l2_pack_pages_v4(
            K_s, comp["V_slot"], M_s, comp["slot_docs"], ho,
            slot_ends=s_ends, page_open_prob=prob, page_max_slots=page_max_slots,
        )
        oh, ent, tpi = s4.l2_hot_read_v4(q_in, comp, pages, doc_in, sink, gam, top_k2=4)
        of, _ = s4.l2_twohop_expand_attn_v4(q_in, comp, pages, tpi, doc_in, sink, gam, top_k=4)
        return oh, ent, of, comp, pages

    with torch.no_grad():
        oh_ref, ent_ref, of_ref, comp_ref, pages_ref = _run_pipeline(q, k, v, u_b, w_raw, doc)

        # Pick diverse test query positions including exact page_close_pos boundaries & doc boundary!
        cpos_vals = [int(x) for x in pages_ref["page_close_pos"].cpu().tolist() if 5 < int(x) < T - 2]
        test_qtoks = sorted({15, 45, 79, 99, 100, 125} | {min(T - 2, x) for x in cpos_vals[:4]} | {min(T - 2, x + 1) for x in cpos_vals[:4]})

        for q_tok in test_qtoks:
            # (A) Tamper ALL tokens t > q_tok AND flip page_open_prob for slots with slot_ends >= q_tok
            q_m = q.clone()
            k_m = k.clone()
            v_m = v.clone()
            ub_m = u_b.clone()
            wr_m = w_raw.clone()
            doc_m = doc.clone()
            if q_tok + 1 < T:
                q_m[:, q_tok + 1:] = torch.randn_like(q_m[:, q_tok + 1:])
                k_m[:, q_tok + 1:] = torch.randn_like(k_m[:, q_tok + 1:])
                v_m[:, q_tok + 1:] = torch.randn_like(v_m[:, q_tok + 1:])
                ub_m[:, q_tok + 1:] = torch.randn_like(ub_m[:, q_tok + 1:]) * 3.0
                wr_m[:, q_tok + 1:] = torch.randn_like(wr_m[:, q_tok + 1:]) * 3.0
                doc_m[:, q_tok + 1:] = doc_m[:, q_tok:q_tok + 1] + 5

            oh_m, ent_m, of_m, _, _ = _run_pipeline(q_m, k_m, v_m, ub_m, wr_m, doc_m, flip_future_qtok=q_tok)
            assert (oh_m[:, :q_tok + 1] - oh_ref[:, :q_tok + 1]).abs().max().item() < 1e-6, f"hot future leak at q_tok={q_tok}"
            assert (ent_m[:, :q_tok + 1] - ent_ref[:, :q_tok + 1]).abs().max().item() < 1e-6, f"ent future leak at q_tok={q_tok}"
            assert (of_m[:, :q_tok + 1] - of_ref[:, :q_tok + 1]).abs().max().item() < 1e-6, f"twohop future leak at q_tok={q_tok}"

            # (B) Prefix-truncated sequence [:q_tok + 1] MUST also match parallel prefill at q_tok (streaming equivalence!)
            oh_p, ent_p, of_p, _, _ = _run_pipeline(
                q[:, :q_tok + 1], k[:, :q_tok + 1], v[:, :q_tok + 1],
                u_b[:, :q_tok + 1], w_raw[:, :q_tok + 1], doc[:, :q_tok + 1],
            )
            assert (oh_p[:, q_tok] - oh_ref[:, q_tok]).abs().max().item() < 1e-6, f"hot streaming mismatch at q_tok={q_tok}"
            assert (ent_p[:, q_tok] - ent_ref[:, q_tok]).abs().max().item() < 1e-6, f"ent streaming mismatch at q_tok={q_tok}"
            assert (of_p[:, q_tok] - of_ref[:, q_tok]).abs().max().item() < 1e-6, f"twohop streaming mismatch at q_tok={q_tok}"


def test_l2_adaptive_boundary_extremes() -> None:
    """5a. 边界极限测试：page_max_slots=64 强制截断、单槽页、多文档拼接（含单槽文档）。"""
    _require_cuda()
    torch.manual_seed(6600)
    dev = "cuda"
    B, T, H, dh = 1, 220, 2, 64

    q = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev), dim=-1)
    v = torch.randn(B, T, H, dh, device=dev) * 0.5
    # Force almost every token to open an L1 slot -> ~210 slots per head so page_max_slots=64 truncates multiple times!
    u_b = torch.full((B, T, H), 4.0, device=dev)
    w_raw = torch.randn(B, T, H, device=dev)
    fo = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    fo[:, 0] = True
    ro = torch.zeros(B, T, H, dtype=torch.bool, device=dev)
    doc_single = torch.zeros(B, T, dtype=torch.int32, device=dev)
    sink = torch.randn(H, device=dev) * 0.2
    gam = torch.rand(H, device=dev) * 0.3

    # Case A: page_max_slots=64 forced truncation with all page_open_prob=0.01
    ce = s4.slot_compress_kv_v4_eager(k, v, u_b, w_raw, fo, ro, doc_single, s_cap_ratio=5.0)
    cn = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc_single, s_cap_ratio=5.0)
    S_used = int(cn["head_offs"][-1].item())
    assert S_used == B * H * (T - 1)

    prob_low_e = torch.full((S_used,), 0.01, device=dev, requires_grad=True)
    prob_low_n = torch.full((cn["K_slot"].shape[0],), 0.01, device=dev, requires_grad=True)
    pe = s4.l2_pack_pages_v4_eager(
        ce["K_slot"], ce["V_slot"], ce["M_slot"], ce["slot_docs"], ce["head_offs"],
        slot_ends=ce["slot_ends"], page_open_prob=prob_low_e, page_max_slots=64,
    )
    pn = s4.l2_pack_pages_v4(
        cn["K_slot"], cn["V_slot"], cn["M_slot"], cn["slot_docs"], cn["head_offs"],
        slot_ends=cn["slot_ends"], page_open_prob=prob_low_n, page_max_slots=64,
    )
    # 219 slots per head -> [64, 64, 64, 27]
    assert pn["page_slot_cnt"].cpu().tolist() == [64, 64, 64, 27, 64, 64, 64, 27]
    assert torch.equal(pn["page_close_pos"], pe["page_close_pos"])
    # Cap-64 pages close immediately at slot_ends[s_end], unclosed tail is 2147483647
    sends_cpu = cn["slot_ends"].cpu().tolist()
    for p_i in range(8):
        st = int(pn["page_slot_start"][p_i].item())
        cnt = int(pn["page_slot_cnt"][p_i].item())
        cpos = int(pn["page_close_pos"][p_i].item())
        if cnt == 64:
            assert cpos == sends_cpu[st + cnt - 1]
        else:
            assert cpos == 2147483647

    oh_e, ent_e, tpi_e = s4.l2_hot_read_v4_eager(q, ce, pe, doc_single, sink, gam, top_k2=4)
    of_e, _ = s4.l2_twohop_expand_attn_v4_eager(q, ce, pe, tpi_e, doc_single, sink, gam, top_k=4)
    oh_n, ent_n, tpi_n = s4.l2_hot_read_v4(q, cn, pn, doc_single, sink, gam, top_k2=4)
    of_n, _ = s4.l2_twohop_expand_attn_v4(q, cn, pn, tpi_n, doc_single, sink, gam, top_k=4)
    assert (oh_n - oh_e).abs().max().item() < 1e-4
    assert (of_n - of_e).abs().max().item() < 1e-4
    gh = torch.randn_like(oh_n)
    gf = torch.randn_like(of_n)
    ((oh_n * gh).sum() + (of_n * gf).sum()).backward()
    # All page openings were head-start or cap-64 forced -> d_page_open_prob MUST be exactly 0!
    assert prob_low_n.grad is not None and prob_low_n.grad.abs().max().item() == 0.0

    # Case B: Single-slot pages (all prob=0.99) + multi-doc concatenation (including 1-slot doc!)
    doc_multi = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc_multi[:, 60:61] = 1  # single-token/single-slot doc!
    doc_multi[:, 61:130] = 2
    doc_multi[:, 130:] = 3
    ce_m = s4.slot_compress_kv_v4_eager(k, v, u_b, w_raw, fo, ro, doc_multi, s_cap_ratio=5.0)
    cn_m = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc_multi, s_cap_ratio=5.0)
    S_m = int(cn_m["head_offs"][-1].item())
    prob_hi_e = torch.full((S_m,), 0.99, device=dev, requires_grad=True)
    prob_hi_n = torch.full((cn_m["K_slot"].shape[0],), 0.99, device=dev, requires_grad=True)
    pe_m = s4.l2_pack_pages_v4_eager(
        ce_m["K_slot"], ce_m["V_slot"], ce_m["M_slot"], ce_m["slot_docs"], ce_m["head_offs"],
        slot_ends=ce_m["slot_ends"], page_open_prob=prob_hi_e, page_max_slots=64,
    )
    pn_m = s4.l2_pack_pages_v4(
        cn_m["K_slot"], cn_m["V_slot"], cn_m["M_slot"], cn_m["slot_docs"], cn_m["head_offs"],
        slot_ends=cn_m["slot_ends"], page_open_prob=prob_hi_n, page_max_slots=64,
    )
    assert (pn_m["page_slot_cnt"] == 1).all().item()
    assert torch.equal(pn_m["page_close_pos"], pe_m["page_close_pos"])

    oh_em, _, tpi_em = s4.l2_hot_read_v4_eager(q, ce_m, pe_m, doc_multi, sink, gam, top_k2=4)
    of_em, _ = s4.l2_twohop_expand_attn_v4_eager(q, ce_m, pe_m, tpi_em, doc_multi, sink, gam, top_k=4)
    oh_nm, _, tpi_nm = s4.l2_hot_read_v4(q, cn_m, pn_m, doc_multi, sink, gam, top_k2=4)
    of_nm, _ = s4.l2_twohop_expand_attn_v4(q, cn_m, pn_m, tpi_nm, doc_multi, sink, gam, top_k=4)
    assert (oh_nm - oh_em).abs().max().item() < 1e-4
    assert (of_nm - of_em).abs().max().item() < 1e-4
    ((oh_em * gh).sum() + (of_em * gf).sum()).backward()
    ((oh_nm * gh).sum() + (of_nm * gf).sum()).backward()
    assert torch.isfinite(prob_hi_n.grad).all()
    assert (prob_hi_n.grad[:S_m] - prob_hi_e.grad).abs().max().item() < 1e-3


def test_l2_and_slot_ultra_long_300k_grid_launch() -> None:
    """5b. 超长序列 T=300,000（n_q_blks=75,000 > 65,535）验证 grid.x/y 互换解除 256k 上限，前向反向零越界。"""
    _require_cuda()
    torch.manual_seed(7700)
    dev = "cuda"
    B, T, H, dh = 1, 300_000, 1, 64
    assert (T + 3) // 4 > 65535

    q = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    v = (torch.randn(B, T, H, dh, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    # Sparse forced boundaries every 4096 tokens (~74 closed L1 slots, ~8 adaptive L2 pages -> fast <1s smoke!)
    u_b = torch.full((B, T, H), -8.0, device=dev, dtype=torch.float32, requires_grad=True)
    w_raw = torch.zeros((B, T, H), device=dev, dtype=torch.float32, requires_grad=True)
    fo = torch.zeros((B, T, H), dtype=torch.bool, device=dev)
    fo[:, ::4096] = True
    ro = torch.zeros((B, T, H), dtype=torch.bool, device=dev)
    doc = torch.zeros((B, T), dtype=torch.int32, device=dev)
    doc[:, 150_000:] = 1
    sink = torch.zeros(H, device=dev, dtype=torch.float32, requires_grad=True)
    gam = torch.full((H,), 0.2, device=dev, dtype=torch.float32, requires_grad=True)

    comp = s4.slot_compress_kv_v4(k, v, u_b, w_raw, fo, ro, doc, s_cap_ratio=0.01)
    S_cap = int(comp["K_slot"].shape[0])
    S_used = int(comp["head_offs"][-1].item())
    assert S_used >= 70
    prob = torch.zeros(S_cap, device=dev, dtype=torch.float32)
    prob[::8] = 0.85
    prob.requires_grad_(True)

    pages = s4.l2_pack_pages_v4(
        comp["K_slot"], comp["V_slot"], comp["M_slot"], comp["slot_docs"], comp["head_offs"],
        slot_ends=comp["slot_ends"], page_open_prob=prob, page_max_slots=64,
    )
    assert int(pages["page_m"].numel()) >= 6

    # Launches l2_hot_fwd_kernel & l2_hot_bwd_q_kernel with grid.x = 75,000!
    o_hot, norm_ent, top_pidx = s4.l2_hot_read_v4(q, comp, pages, doc, sink, gam, top_k2=4)
    assert o_hot.shape == (B, T, H, dh)
    assert torch.isfinite(o_hot).all() and torch.isfinite(norm_ent).all()

    # Launches l2_twohop_fwd_kernel & l2_twohop_bwd_q_kernel with grid.x = 75,000!
    amask = torch.zeros((B, T, H), dtype=torch.bool, device=dev)
    amask[:, ::1000] = True
    amask[:, -1] = True
    o_full, aux = s4.l2_twohop_expand_attn_v4(q, comp, pages, top_pidx, doc, sink, gam, top_k=4, active_mask=amask)
    assert o_full.shape == (B, T, H, dh)
    assert torch.isfinite(o_full).all()

    # Also exercise L1 slot_attend_cached_v4 (slot_attn_bwd_q_bf16_tc_kernel) at T=300,000!
    o_l1, _ = s4.slot_attend_cached_v4(q, comp, doc, sink, gam)
    assert torch.isfinite(o_l1).all()

    loss = o_hot[:, -64:].float().mean() + o_full[:, -64:].float().mean() + o_l1[:, -64:].float().mean()
    loss.backward()

    for name, t in (("q", q), ("k", k), ("v", v), ("u_b", u_b), ("w_raw", w_raw), ("sink", sink), ("gam", gam), ("prob", prob)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"300k grad {name} invalid"
    assert prob.grad[:S_used].abs().max().item() > 0.0
    torch.cuda.synchronize()


def test_plan_a_f_linear_pagegate_parity_and_s_used_zero_boundary() -> None:
    """6. 验证 Plan A F.linear+gather PageGate 与原索引写法前反向严格等价、CUDA Graph 0-sync 分支一致及 S_used==0 DDP 安全。"""
    _require_cuda()
    from src.loop_omni_v4 import LoopOmniV4Config, SlotPyramidAttentionV4

    torch.manual_seed(8801)
    dev = torch.device("cuda")
    cfg = LoopOmniV4Config(
        sequence_len=64, vocab_size=512, n_embd=256, n_head=4, head_dim=64,
        l2_page_size=4, l2_top_pages=4,
    )
    assert cfg.l2_page_max_slots == 32
    assert cfg.page_rand_open_prob == pytest.approx(0.005)
    cfg.page_rand_open_prob = 0.0
    cfg.slot_rand_open_prob = 0.0

    sm = SlotPyramidAttentionV4(cfg).to(dev)
    sm.train()
    with torch.no_grad():
        sm.b_slot.fill_(0.8)
        torch.nn.init.normal_(sm.w_page_m, std=0.2)
        torch.nn.init.normal_(sm.w_page_cos, std=0.2)

    B, T, d, H, dh = 2, 48, cfg.n_embd, cfg.n_head, cfg.head_dim
    x_kv = torch.randn(B, T, d, device=dev, dtype=torch.float32)
    eta = torch.rand(B, T, H, device=dev, dtype=torch.float32)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    doc[:, 24:] = 1
    mod = torch.zeros(B, T, dtype=torch.uint8, device=dev)

    # 1. Non-capture [0:S_used] F.linear+gather vs legacy full-S_arena fancy-index reference
    pb_fast = torch.tensor(-0.25, device=dev, dtype=torch.float32, requires_grad=True)
    sm.zero_grad(set_to_none=True)
    cache_fast = sm.prepare_kv_cache(
        x_kv, eta_tilde=eta, doc_id=doc, modality_id=mod,
        enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
        record_stats=False, page_bias_tensor=pb_fast, precompress=True,
    )
    comp = cache_fast["compressed"]
    slot_k = comp["K_slot"].detach()
    slot_m = comp["M_slot"].detach()
    slot_docs = comp["slot_docs"].detach()
    head_offs = comp["head_offs"].detach()
    S_arena = int(slot_k.size(0))
    S_used = int(head_offs[-1].item())
    assert 0 < S_used < S_arena

    g_prob = torch.randn(S_arena, device=dev, dtype=torch.float32)
    (cache_fast["page_open_prob"] * g_prob).sum().backward()
    grads_fast = {
        "w_page_k": sm.w_page_k.grad.detach().clone(),
        "w_page_m": sm.w_page_m.grad.detach().clone(),
        "w_page_cos": sm.w_page_cos.grad.detach().clone(),
        "b_page": sm.b_page.grad.detach().clone(),
        "pb": pb_fast.grad.detach().clone(),
    }

    # Reference legacy fancy-index formula over full S_arena
    w_pk = sm.w_page_k.detach().clone().requires_grad_(True)
    w_pm = sm.w_page_m.detach().clone().requires_grad_(True)
    w_pc = sm.w_page_cos.detach().clone().requires_grad_(True)
    b_p = sm.b_page.detach().clone().requires_grad_(True)
    pb_ref = torch.tensor(-0.25, device=dev, dtype=torch.float32, requires_grad=True)
    s_idx = torch.arange(S_arena, device=dev, dtype=torch.int32)
    valid_slot = s_idx < head_offs[-1]
    bh_of_s = torch.searchsorted(head_offs[1:], s_idx, right=True).clamp(0, max(0, B * H - 1))
    h_of_s = (bh_of_s % H).to(torch.long)
    is_bh_start = valid_slot & (s_idx == head_offs[bh_of_s.to(torch.long)])
    prev_doc_eq = torch.cat([torch.zeros((1,), dtype=torch.bool, device=dev), slot_docs[1:] == slot_docs[:-1]], dim=0)
    same_prev = valid_slot & (~is_bh_start) & prev_doc_eq
    zero_f = slot_k.new_zeros((), dtype=torch.float32)
    k_unit_s = F.normalize(torch.where(valid_slot.unsqueeze(-1), slot_k.float(), zero_f), dim=-1, eps=1e-6)
    log_m_s = torch.log1p(torch.where(valid_slot, slot_m.float(), zero_f).clamp_min(0.0))
    k_unit_prev = torch.cat([k_unit_s.new_zeros((1, dh)), k_unit_s[:-1]], dim=0)
    cos_diff_s = torch.where(same_prev, 1.0 - (k_unit_s * k_unit_prev).sum(dim=-1), zero_f)
    w_pk_u = F.normalize(w_pk.float(), dim=-1, eps=1e-6)
    s_page_ref = (
        (k_unit_s * w_pk_u[h_of_s]).sum(dim=-1) * 3.0
        + w_pm[h_of_s] * log_m_s
        + w_pc[h_of_s] * cos_diff_s
        + b_p[h_of_s]
    )
    prob_ref = torch.where(valid_slot, torch.sigmoid(6.0 * torch.tanh(s_page_ref / 6.0) + pb_ref), zero_f)
    (prob_ref * g_prob).sum().backward()

    assert (cache_fast["page_open_prob"].detach() - prob_ref.detach()).abs().max().item() < 1e-5
    assert torch.equal(cache_fast["page_nonforced"], same_prev)
    assert torch.equal(cache_fast["page_forced_open"], ~same_prev)
    for kname, g_ref in (
        ("w_page_k", w_pk.grad),
        ("w_page_m", w_pm.grad),
        ("w_page_cos", w_pc.grad),
        ("b_page", b_p.grad),
        ("pb", pb_ref.grad),
    ):
        assert (grads_fast[kname] - g_ref).abs().max().item() < 1e-4, f"PageGate grad mismatch on {kname}"

    # 2. Simulated CUDA Graph capturing branch (0-sync full S_arena) exact parity
    orig_capturing = torch.cuda.is_current_stream_capturing
    try:
        torch.cuda.is_current_stream_capturing = lambda: True  # type: ignore[assignment]
        pb_cap = torch.tensor(-0.25, device=dev, dtype=torch.float32, requires_grad=True)
        sm.zero_grad(set_to_none=True)
        cache_cap = sm.prepare_kv_cache(
            x_kv, eta_tilde=eta, doc_id=doc, modality_id=mod,
            enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
            record_stats=False, page_bias_tensor=pb_cap, precompress=True,
        )
        (cache_cap["page_open_prob"] * g_prob).sum().backward()
    finally:
        torch.cuda.is_current_stream_capturing = orig_capturing  # type: ignore[assignment]

    assert (cache_cap["page_open_prob"].detach() - prob_ref.detach()).abs().max().item() < 1e-5
    assert torch.equal(cache_cap["page_nonforced"], same_prev)
    assert (sm.w_page_k.grad - grads_fast["w_page_k"]).abs().max().item() < 1e-5
    assert (pb_cap.grad - grads_fast["pb"]).abs().max().item() < 1e-5

    # 3. S_used == 0 with S_arena > 0 (T=1 has 0 closed slots): finite, shape=(S_arena,), and DDP-safe zero grads
    pb_z = torch.tensor(-0.1, device=dev, dtype=torch.float32, requires_grad=True)
    sm.zero_grad(set_to_none=True)
    cache_z = sm.prepare_kv_cache(
        x_kv[:, :1], eta_tilde=eta[:, :1], doc_id=doc[:, :1], modality_id=mod[:, :1],
        enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
        record_stats=True, page_bias_tensor=pb_z, precompress=True,
    )
    assert int(cache_z["compressed"]["head_offs"][-1].item()) == 0
    S_z = int(cache_z["compressed"]["K_slot"].size(0))
    assert S_z > 0
    assert cache_z["page_open_prob"].shape == (S_z,)
    assert cache_z["page_open_prob"].abs().max().item() == 0.0
    assert cache_z["page_forced_open"].all().item()
    assert not cache_z["page_nonforced"].any().item()
    cache_z["page_open_prob"].sum().backward()
    for p_chk in (sm.w_page_k, sm.w_page_m, sm.w_page_cos, sm.b_page, pb_z):
        assert p_chk.grad is not None and p_chk.grad.abs().max().item() == 0.0


def test_plan_a_pagegate_pure_policy_rate_excludes_rand_open_and_cap_splits() -> None:
    """7. P0-1 回归：验证 page_rand_open 与 G_2_max 硬切不污染 _step_page_nonforced_hard 与 _last_page_rate。"""
    _require_cuda()
    from src.loop_omni_v4 import LoopOmniV4Config, SlotPyramidAttentionV4

    torch.manual_seed(8802)
    dev = torch.device("cuda")
    cfg = LoopOmniV4Config(
        sequence_len=96, vocab_size=512, n_embd=256, n_head=4, head_dim=64,
        l2_page_size=4, l2_page_max_slots=4, l2_top_pages=4,
        page_rand_open_prob=0.5, slot_rand_open_prob=0.0,
    )
    sm = SlotPyramidAttentionV4(cfg).to(dev)
    sm.train()
    with torch.no_grad():
        sm.b_slot.fill_(6.0)       # dense L1 slots -> forces many G_2_max=4 cap splits
        sm.w_page_k.zero_()
        sm.w_page_m.zero_()
        sm.w_page_cos.zero_()
        sm.b_page.fill_(-10.0)     # pure policy u_page < 0 everywhere (0% policy open)

    B, T, d, H = 2, 96, cfg.n_embd, cfg.n_head
    x_kv = torch.randn(B, T, d, device=dev, dtype=torch.float32)
    eta = torch.rand(B, T, H, device=dev, dtype=torch.float32)
    doc = torch.zeros(B, T, dtype=torch.int32, device=dev)
    mod = torch.zeros(B, T, dtype=torch.uint8, device=dev)

    sm._step_page_nonforced_cnt.zero_()
    sm._step_page_nonforced_hard.zero_()
    sm._step_page_tok_cnt.zero_()
    cache = sm.prepare_kv_cache(
        x_kv, eta_tilde=eta, doc_id=doc, modality_id=mod,
        enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
        record_stats=True, precompress=True,
    )
    # Physical page_hard_open on nonforced slots is heavily > 0 due to page_rand_open=0.5 and G_2_max=4 cap hits
    phys_nf_opens = int((cache["l2_pages"]["page_hard_open"].bool() & cache["page_nonforced"]).sum().item())
    assert phys_nf_opens > 50, f"Expected heavy rand_open + cap splits, got {phys_nf_opens}"
    assert sm._step_page_nonforced_cnt.item() > 100.0
    assert sm._step_page_tok_cnt.item() == pytest.approx(float(B * T * H))
    # Pure policy PI counters & _last_page_rate & _last_hot_pages_per_tok MUST be strictly 0.0!
    assert sm._step_page_nonforced_hard.item() == 0.0
    assert sm._last_page_rate.item() == 0.0
    assert sm._last_hot_pages_per_tok.item() == 0.0

    # Flip pure policy to 100% open (b_page=+10.0) -> rate == 1.0 & hot_pages_per_tok == nf_cnt / (B*T*H)
    with torch.no_grad():
        sm.b_page.fill_(10.0)
    sm.page_rand_open_prob = 0.0
    sm._step_page_nonforced_cnt.zero_()
    sm._step_page_nonforced_hard.zero_()
    sm._step_page_tok_cnt.zero_()
    sm.prepare_kv_cache(
        x_kv, eta_tilde=eta, doc_id=doc, modality_id=mod,
        enable_slot_compression=True, enable_l2_pages=True, enable_adaptive_l2=True,
        record_stats=True, precompress=True,
    )
    assert sm._last_page_rate.item() == pytest.approx(1.0)
    assert sm._step_page_nonforced_hard.item() == pytest.approx(sm._step_page_nonforced_cnt.item())
    assert sm._step_page_tok_cnt.item() == pytest.approx(float(B * T * H))
    assert sm._last_hot_pages_per_tok.item() == pytest.approx(
        sm._step_page_nonforced_cnt.item() / float(B * T * H), rel=1e-5
    )


def test_bw_page_surrogate_conservative_continuity_and_hot_vs_cold_push() -> None:
    """8. 验证 _compute_bw_page_surrogate 的 g_int == g_bnd 连续恒等性及热肥页开页推力 vs 冷页合并推力。"""
    from src.loop_omni_v4 import _compute_bw_page_surrogate

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eff_lam_b = torch.tensor(0.25, device=dev, dtype=torch.float32)
    T_bw = torch.tensor(17.85, device=dev, dtype=torch.float32)
    denom_2bth = 1024.0

    # 1. Continuity identity: splitting page of size c = L + R at s=L with H_prev = H*L/c, H_cur = H*R/c
    # MUST yield exact g_int == g_bnd!
    L, R = 5, 11
    c = L + R
    H_tot = 12.0
    same_prev = torch.ones((c,), dtype=torch.bool, device=dev)
    same_prev[0] = False

    # Case A: unsplit single page [0, c) with hit weight H_tot -> slot s=L is interior (g_int)
    prob_a = torch.full((c,), 0.4, device=dev, dtype=torch.float32, requires_grad=True)
    sc_a = {
        "l2_pages": {
            "page_slot_start": torch.tensor([0], dtype=torch.int32, device=dev),
            "page_slot_cnt": torch.tensor([c], dtype=torch.int32, device=dev),
        },
        "page_S_eff": c,
        "page_same_prev_eff": same_prev,
        "page_prob_eff": prob_a,
    }
    surr_a = _compute_bw_page_surrogate(sc_a, torch.tensor([H_tot], device=dev), eff_lam_b, denom_2bth, T_bw)
    assert surr_a.item() == 0.0, "Surrogate must have exact 0 forward bias"
    surr_a.backward()
    g_int_at_L = float(prob_a.grad[L].item())

    # Case B: split into two pages [0, L) and [L, c) with proportional hits H*L/c and H*R/c -> slot s=L is boundary (g_bnd)
    prob_b = torch.full((c,), 0.6, device=dev, dtype=torch.float32, requires_grad=True)
    sc_b = {
        "l2_pages": {
            "page_slot_start": torch.tensor([0, L], dtype=torch.int32, device=dev),
            "page_slot_cnt": torch.tensor([L, R], dtype=torch.int32, device=dev),
        },
        "page_S_eff": c,
        "page_same_prev_eff": same_prev,
        "page_prob_eff": prob_b,
    }
    H_split = torch.tensor([H_tot * L / c, H_tot * R / c], device=dev, dtype=torch.float32)
    surr_b = _compute_bw_page_surrogate(sc_b, H_split, eff_lam_b, denom_2bth, T_bw)
    assert surr_b.item() == 0.0
    surr_b.backward()
    g_bnd_at_L = float(prob_b.grad[L].item())

    expected_grad = -float(eff_lam_b.item()) * (H_tot * (2.0 * L * R / float(c))) / (denom_2bth * float(T_bw.item()))
    assert g_int_at_L == pytest.approx(expected_grad, rel=1e-5)
    assert g_bnd_at_L == pytest.approx(expected_grad, rel=1e-5)
    assert abs(g_int_at_L - g_bnd_at_L) < 1e-8
    assert prob_a.grad[0].item() == 0.0  # forced head start gets exact 0

    # 2. Hot fat page vs cold page combined with C_hot penalty:
    # Hot page (H_p = 200.0 -> g_int = 200*32/8 = 800, 0.25*800/17.85 = 11.2 > 0.05/0.0078125 = 6.4)
    # receives negative total loss grad (pushes prob UP to split);
    # Cold page (H_p = 0.0) receives positive total loss grad (pushes prob DOWN to merge).
    eff_lam_p = torch.tensor(0.05, device=dev, dtype=torch.float32)
    T_hot = torch.tensor(0.0078125, device=dev, dtype=torch.float32)
    # Two pages of 8 slots each: page 0 hot (H=200), page 1 cold (H=0), different docs so boundary is forced
    same_prev2 = torch.ones((16,), dtype=torch.bool, device=dev)
    same_prev2[0] = False
    same_prev2[8] = False
    prob_hc = torch.full((16,), 0.3, device=dev, dtype=torch.float32, requires_grad=True)
    sc_hc = {
        "l2_pages": {
            "page_slot_start": torch.tensor([0, 8], dtype=torch.int32, device=dev),
            "page_slot_cnt": torch.tensor([8, 8], dtype=torch.int32, device=dev),
        },
        "page_S_eff": 16,
        "page_same_prev_eff": same_prev2,
        "page_prob_eff": prob_hc,
    }
    hot_pen = (eff_lam_p * prob_hc * same_prev2.float()).sum() / (denom_2bth * T_hot)
    bw_surr = _compute_bw_page_surrogate(
        sc_hc, torch.tensor([200.0, 0.0], device=dev), eff_lam_b, denom_2bth, T_bw
    )
    (hot_pen + bw_surr).backward()
    # Midpoint of hot page (s=4, L=R=4 -> g_int = 200 * 32 / 8 = 800): net grad < 0 -> pushes prob UP!
    assert prob_hc.grad[4].item() < -1e-4
    # Midpoint of cold page (s=12, H=0 -> g_int = 0): net grad > 0 -> pushes prob DOWN!
    assert prob_hc.grad[12].item() > 1e-4
