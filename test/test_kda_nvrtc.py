# -*- coding: utf-8 -*-
"""NVRTC CUDA C++ KDA 递归核测试：CPU 回退、数值等价、无溢出血槽与确定性。"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.legacy.kda_nvrtc import get_kda_kernel_info, kda_recurrence


def test_kda_cpu_eager_reset_and_init_state():
    """CPU 路径与非标准 head_dim 自动走纯 PyTorch 参考实现并支持梯度。"""
    torch.manual_seed(0)
    B, H, T, D, DV = 2, 2, 12, 32, 24
    q = F.normalize(torch.randn(B, H, T, D), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(B, H, T, D), dim=-1).requires_grad_(True)
    v = torch.randn(B, H, T, DV, requires_grad=True)
    alpha = torch.sigmoid(torch.randn(B, H, T, D) + 2.0).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, H, T)).requires_grad_(True)
    init_s = torch.randn(B, H, D, DV, requires_grad=True)
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[0, 6] = True

    out, fin = kda_recurrence(q, k, v, alpha, beta, reset_mask=reset, init_state=init_s, return_final_state=True)
    assert out.shape == (B, H, T, DV)
    assert fin.shape == (B, H, D, DV)
    (out.sum() + fin.sum()).backward()
    for t in (q.grad, k.grad, v.grad, alpha.grad, beta.grad, init_s.grad):
        assert t is not None and torch.isfinite(t).all()

    # 若 t=6 为 BOS reset，则前 6 步输出/状态改变不应影响后半段状态与输出
    q2 = q.detach().clone()
    k2 = k.detach().clone()
    v2 = v.detach().clone()
    q2[0, :, :6] = torch.randn_like(q2[0, :, :6])
    k2[0, :, :6] = torch.randn_like(k2[0, :, :6])
    v2[0, :, :6] = torch.randn_like(v2[0, :, :6])
    out2, fin2 = kda_recurrence(q2, k2, v2, alpha.detach(), beta.detach(), reset_mask=reset, init_state=init_s.detach(), return_final_state=True)
    assert torch.allclose(out2[0, :, 6:], out[0, :, 6:], atol=1e-6, rtol=1e-6)
    assert torch.allclose(fin2[0], fin[0], atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
@pytest.mark.parametrize("D,T", [(64, 37), (64, 130), (128, 37)])
def test_kda_nvrtc_matches_eager_fwd_bwd(D: int, T: int):
    """NVRTC CUDA 核与 Eager PyTorch 前反向全张量数值等价。"""
    device = torch.device("cuda")
    torch.manual_seed(123)
    B, H, DV = 3, 4, D
    q = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1).detach()
    k = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1).detach()
    v = torch.randn(B, H, T, DV, device=device)
    alpha = torch.sigmoid(torch.randn(B, H, T, D, device=device) + 2.0).detach()
    beta = torch.sigmoid(torch.randn(B, H, T, device=device)).detach()
    init_s = (torch.randn(B, H, D, DV, device=device) * 0.1).detach()
    reset = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset[0, min(17, T - 1)] = True
    reset[1, 0] = True
    reset[2, min(33, T - 1)] = True

    q1, k1, v1, a1, b1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, init_s)]
    out_n, fin_n = kda_recurrence(q1, k1, v1, a1, b1, reset_mask=reset, init_state=s1, return_final_state=True)
    g_out = torch.randn_like(out_n)
    g_fin = torch.randn_like(fin_n)
    ((out_n * g_out).sum() + (fin_n * g_fin).sum()).backward()

    q2, k2, v2, a2, b2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, init_s)]
    out_e, fin_e = kda_recurrence(q2, k2, v2, a2, b2, reset_mask=reset, init_state=s2, return_final_state=True, force_eager=True)
    ((out_e * g_out).sum() + (fin_e * g_fin).sum()).backward()

    for name, got, exp in [
        ("out", out_n, out_e),
        ("fin", fin_n, fin_e),
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("da", a1.grad, a2.grad),
        ("db", b1.grad, b2.grad),
        ("dinit", s1.grad, s2.grad),
    ]:
        assert torch.allclose(got, exp, atol=1e-4, rtol=1e-4), f"D={D} T={T} {name} 偏差 {(got - exp).abs().max().item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_kda_nvrtc_zero_spill_cache_and_deterministic():
    """校验 D=64 零局部内存溢出、原生加载且同输入双次前反向逐位一致。"""
    info1 = get_kda_kernel_info(64)
    info2 = get_kda_kernel_info(64)
    assert info1["available"] is True
    assert info1["fwd_local_spill_bytes"] == 0
    assert info1["bwd_local_spill_bytes"] == 0
    assert info2["bin_kind"] in ("cubin", "ptx")

    device = torch.device("cuda")
    torch.manual_seed(7)
    q = F.normalize(torch.randn(2, 4, 64, 64, device=device), dim=-1).detach()
    k = F.normalize(torch.randn(2, 4, 64, 64, device=device), dim=-1).detach()
    v = torch.randn(2, 4, 64, 64, device=device)
    a = torch.sigmoid(torch.randn(2, 4, 64, 64, device=device)).detach()
    b = torch.sigmoid(torch.randn(2, 4, 64, device=device)).detach()

    outs = []
    grads = []
    for _ in range(2):
        qt, kt, vt, at, bt = [t.clone().requires_grad_(True) for t in (q, k, v, a, b)]
        o, _ = kda_recurrence(qt, kt, vt, at, bt, deterministic=True)
        o.sum().backward()
        outs.append(o.detach())
        grads.append([t.grad.detach() for t in (qt, kt, vt, at, bt)])

    assert torch.equal(outs[0], outs[1])
    for g0, g1 in zip(grads[0], grads[1]):
        assert torch.equal(g0, g1)

    # 校验默认 L2 原子快速路径与确定性模式精度一致
    qf, kf, vf, af, bf = [t.clone().requires_grad_(True) for t in (q, k, v, a, b)]
    of, _ = kda_recurrence(qf, kf, vf, af, bf)
    of.sum().backward()
    assert torch.equal(of.detach(), outs[0])
    for gf, gd in zip((qf.grad, kf.grad, vf.grad, af.grad, bf.grad), grads[0]):
        assert torch.allclose(gf, gd, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
@pytest.mark.parametrize("D,ckpt_step,T,DV", [(64, 8, 65, 64), (64, 8, 41, 53), (64, 4, 37, 64), (128, 8, 37, 128), (128, 4, 37, 128)])
def test_kda_nvrtc_configurable_ckpt_step_accuracy_and_zero_spill(D: int, ckpt_step: int, T: int, DV: int):
    """校验可配置 ckpt_step（含 D=64 ckpt_step=8 与 D=128）全核零溢出、数值精确等价及 4 blks/SM 占用率。"""
    info = get_kda_kernel_info(D, ckpt_step=ckpt_step)
    assert info["available"] is True
    assert info["ckpt_step"] == ckpt_step
    assert info["fwd_local_spill_bytes"] == 0
    assert info["bwd_local_spill_bytes"] == 0
    assert info["reduce_local_spill_bytes"] == 0

    # D=64, ckpt_step=8 降 SMEM 至 ~22.8 KB，在 sm_80+ (100 KB SMEM/SM) 上应达 >=4 blocks/SM 单波跑满 B=4 (128 块)
    if D == 64 and ckpt_step == 8:
        assert info["bwd_shared_bytes"] <= 24576
        if torch.cuda.get_device_capability() >= (8, 0):
            assert info["bwd_blocks_per_sm"] >= 4, f"期望 >=4 blocks/SM，得到 {info['bwd_blocks_per_sm']}"

    device = torch.device("cuda")
    torch.manual_seed(2026)
    B, H = 4, 4
    q = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1).detach()
    k = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1).detach()
    v = torch.randn(B, H, T, DV, device=device)
    alpha = torch.sigmoid(torch.randn(B, H, T, D, device=device) + 2.0).detach()
    beta = torch.sigmoid(torch.randn(B, H, T, device=device)).detach()
    init_s = (torch.randn(B, H, D, DV, device=device) * 0.1).detach()
    reset = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset[0, 9] = True
    reset[2, 16] = True
    reset[3, 0] = True

    q1, k1, v1, a1, b1, s1 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, init_s)]
    out_n, fin_n = kda_recurrence(
        q1, k1, v1, a1, b1,
        reset_mask=reset, init_state=s1, return_final_state=True, ckpt_step=ckpt_step,
    )
    g_out = torch.randn_like(out_n)
    g_fin = torch.randn_like(fin_n)
    ((out_n * g_out).sum() + (fin_n * g_fin).sum()).backward()

    q2, k2, v2, a2, b2, s2 = [t.clone().requires_grad_(True) for t in (q, k, v, alpha, beta, init_s)]
    out_e, fin_e = kda_recurrence(
        q2, k2, v2, a2, b2,
        reset_mask=reset, init_state=s2, return_final_state=True, force_eager=True,
    )
    ((out_e * g_out).sum() + (fin_e * g_fin).sum()).backward()

    for name, got, exp in [
        ("out", out_n, out_e),
        ("fin", fin_n, fin_e),
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("da", a1.grad, a2.grad),
        ("db", b1.grad, b2.grad),
        ("dinit", s1.grad, s2.grad),
    ]:
        assert torch.allclose(got, exp, atol=1e-4, rtol=1e-4), (
            f"D={D} ckpt={ckpt_step} DV={DV} {name} max_diff={(got - exp).abs().max().item()}"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_kda_nvrtc_env_ckpt_step_and_validation(monkeypatch: pytest.MonkeyPatch):
    """验证默认 ckpt_step=16、环境变量 KDA_CKPT_STEP=8 切换及非法值拦截。"""
    monkeypatch.delenv("KDA_CKPT_STEP", raising=False)
    assert get_kda_kernel_info(64)["ckpt_step"] == 16
    assert get_kda_kernel_info(128)["ckpt_step"] == 8

    monkeypatch.setenv("KDA_CKPT_STEP", "8")
    assert get_kda_kernel_info(64)["ckpt_step"] == 8
    assert get_kda_kernel_info(128)["ckpt_step"] == 8
    # 显式传参优先于环境变量
    assert get_kda_kernel_info(64, ckpt_step=16)["ckpt_step"] == 16

    # D=128 在环境变量 KDA_CKPT_STEP=16 时安全夹紧至 8（不越过 48 KiB SMEM 上限）
    monkeypatch.setenv("KDA_CKPT_STEP", "16")
    assert get_kda_kernel_info(128)["ckpt_step"] == 8

    with pytest.raises(ValueError):
        get_kda_kernel_info(64, ckpt_step=0)
    with pytest.raises(ValueError):
        get_kda_kernel_info(64, ckpt_step=32)
    with pytest.raises(ValueError):
        get_kda_kernel_info(128, ckpt_step=16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_kda_nvrtc_cudagraph_capture_and_replay():
    """验证 KDA 前/反向 + 单核融合归约完整支持 CUDAGraph 捕获与动态输入复放。"""
    device = torch.device("cuda")
    torch.manual_seed(314)
    B, H, T, D = 4, 4, 96, 64

    sq = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1).detach().requires_grad_(True)
    sk = F.normalize(torch.randn(B, H, T, D, device=device), dim=-1).detach().requires_grad_(True)
    sv = torch.randn(B, H, T, D, device=device, requires_grad=True)
    sa = torch.sigmoid(torch.randn(B, H, T, D, device=device) + 2.0).detach().requires_grad_(True)
    sb = torch.sigmoid(torch.randn(B, H, T, device=device)).detach().requires_grad_(True)
    sr = torch.zeros(B, T, dtype=torch.bool, device=device)
    sr[0, 32] = True
    sgo = torch.randn(B, H, T, D, device=device)

    def _run():
        for p in (sq, sk, sv, sa, sb):
            if p.grad is not None:
                p.grad.zero_()
        o, _ = kda_recurrence(sq, sk, sv, sa, sb, reset_mask=sr, ckpt_step=8)
        o.backward(sgo)
        return o

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            ow = _run()
            del ow
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        o_cap = _run()

    # 复放全新输入与不同 reset_mask
    nq = F.normalize(torch.randn_like(sq), dim=-1).detach()
    nk = F.normalize(torch.randn_like(sk), dim=-1).detach()
    nv = torch.randn_like(sv)
    na = torch.sigmoid(torch.randn_like(sa) + 1.5).detach()
    nb = torch.sigmoid(torch.randn_like(sb)).detach()
    nr = torch.zeros_like(sr)
    nr[1, 17] = True
    nr[3, 64] = True

    sq.detach().copy_(nq)
    sk.detach().copy_(nk)
    sv.detach().copy_(nv)
    sa.detach().copy_(na)
    sb.detach().copy_(nb)
    sr.copy_(nr)

    graph.replay()
    torch.cuda.synchronize(device)

    qr, kr, vr, ar, br = [t.clone().requires_grad_(True) for t in (nq, nk, nv, na, nb)]
    o_ref, _ = kda_recurrence(qr, kr, vr, ar, br, reset_mask=nr, force_eager=True)
    o_ref.backward(sgo)

    for name, got, exp in [
        ("out", o_cap, o_ref),
        ("dq", sq.grad, qr.grad),
        ("dk", sk.grad, kr.grad),
        ("dv", sv.grad, vr.grad),
        ("da", sa.grad, ar.grad),
        ("db", sb.grad, br.grad),
    ]:
        assert torch.allclose(got, exp, atol=1e-4, rtol=1e-4), (
            f"CUDAGraph {name} max_diff={(got - exp).abs().max().item()}"
        )
