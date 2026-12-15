# -*- coding: utf-8 -*-
"""NVRTC CUDA C++ KDA 递归核测试：CPU 回退、数值等价、无溢出血槽与确定性。"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.kda_nvrtc import get_kda_kernel_info, kda_recurrence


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
        o, _ = kda_recurrence(qt, kt, vt, at, bt)
        o.sum().backward()
        outs.append(o.detach())
        grads.append([t.grad.detach() for t in (qt, kt, vt, at, bt)])

    assert torch.equal(outs[0], outs[1])
    for g0, g1 in zip(grads[0], grads[1]):
        assert torch.equal(g0, g1)
