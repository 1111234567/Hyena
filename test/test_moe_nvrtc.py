# -*- coding: utf-8 -*-
"""NVRTC MoE 内核测试：零同步计数/偏移、TensorCore Grouped BF16 GEMM、融合 SwiGLU、0B 溢出与 CUDAGraph。"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.moe_nvrtc import (
    expert_counts_and_offsets,
    fused_swiglu,
    get_moe_kernel_info,
    grouped_bf16_gemm,
    grouped_swiglu_nvrtc,
)


def _make_ids_from_counts(counts_list: list[int], device: torch.device) -> torch.Tensor:
    parts = [torch.full((c,), e, dtype=torch.int64, device=device) for e, c in enumerate(counts_list) if c > 0]
    if not parts:
        return torch.empty((0,), dtype=torch.int64, device=device)
    return torch.cat(parts, dim=0)


def _fp32_grouped_ref(
    A: torch.Tensor,
    B: torch.Tensor,
    dY: torch.Tensor,
    counts_list: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """在量化后的 BF16 操作数上执行高精度 FP32 逐专家参考计算。"""
    E, N, K = B.shape
    A_f = A.detach().to(torch.bfloat16).float() if A.dtype == torch.bfloat16 else A.detach().float()
    B_f = B.detach().to(torch.bfloat16).float() if A.dtype == torch.bfloat16 else B.detach().float()
    dY_f = dY.detach().to(torch.bfloat16).float() if A.dtype == torch.bfloat16 else dY.detach().float()

    y_parts: list[torch.Tensor] = []
    da_parts: list[torch.Tensor] = []
    dB_ref = torch.zeros((E, N, K), dtype=torch.float32, device=A.device)
    s = 0
    for e, c in enumerate(counts_list):
        if c > 0:
            y_parts.append((A_f[s:s + c] @ B_f[e].T).to(A.dtype))
            da_parts.append((dY_f[s:s + c] @ B_f[e]).to(A.dtype))
            dB_ref[e] = dY_f[s:s + c].T @ A_f[s:s + c]
        s += c
    Y_ref = torch.cat(y_parts, dim=0) if y_parts else torch.empty((0, N), dtype=A.dtype, device=A.device)
    dA_ref = torch.cat(da_parts, dim=0) if da_parts else torch.empty((0, K), dtype=A.dtype, device=A.device)
    return Y_ref, dA_ref, dB_ref.to(B.dtype)


# ---------------------------------------------------------------------------
# 1. expert_counts_and_offsets 测试
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_expert_counts_and_offsets_exact(dev_name: str):
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")
    device = torch.device(dev_name)

    for E, counts_list in [
        (6, [0, 1, 17, 513, 0, 64]),
        (24, [0] * 24),
        (24, [513] + [0] * 22 + [1]),
        (24, [0, 1, 17, 0, 513, 64, 63, 65, 128, 0, 31, 33, 2, 3, 4, 5, 0, 100, 200, 15, 16, 0, 77, 19]),
    ]:
        ids = _make_ids_from_counts(counts_list, device)
        # 乱序输入测试
        if ids.numel() > 1:
            perm = torch.randperm(ids.numel(), device=device)
            ids_shuf = ids[perm]
        else:
            ids_shuf = ids

        counts, offs = expert_counts_and_offsets(ids_shuf, E)
        expected_counts = torch.tensor(counts_list, dtype=torch.int64, device=device)
        expected_offs = torch.cumsum(expected_counts, dim=0, dtype=torch.int32)

        assert counts.shape == (E,)
        assert counts.dtype == torch.int64
        assert offs.shape == (E,)
        assert offs.dtype == torch.int32
        assert torch.equal(counts, expected_counts)
        assert torch.equal(offs, expected_offs)

        # 验证 int32 / 2D 输入兼容
        if ids_shuf.numel() % 2 == 0 and ids_shuf.numel() > 0:
            c2, o2 = expert_counts_and_offsets(ids_shuf.view(-1, 2).to(torch.int32), E)
            assert torch.equal(c2, expected_counts)
            assert torch.equal(o2, expected_offs)


# ---------------------------------------------------------------------------
# 2. Grouped BF16 GEMM CPU 回退测试
# ---------------------------------------------------------------------------

def test_grouped_bf16_gemm_cpu_fallback_and_empty_experts():
    torch.manual_seed(11)
    E, N, K = 6, 48, 32
    counts_list = [0, 1, 17, 0, 19, 0]
    ids = _make_ids_from_counts(counts_list, torch.device("cpu"))
    _, offs = expert_counts_and_offsets(ids, E)
    M = sum(counts_list)

    A = torch.randn(M, K, dtype=torch.float32, requires_grad=True)
    B = torch.randn(E, N, K, dtype=torch.float32, requires_grad=True)
    dY = torch.randn(M, N, dtype=torch.float32)

    Y = grouped_bf16_gemm(A, B, offs)
    Y.backward(dY)

    Y_ref, dA_ref, dB_ref = _fp32_grouped_ref(A, B, dY, counts_list)
    assert torch.allclose(Y, Y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(A.grad, dA_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(B.grad, dB_ref, atol=1e-5, rtol=1e-5)
    for e, c in enumerate(counts_list):
        if c == 0:
            assert torch.equal(B.grad[e], torch.zeros(N, K))

    # 全空输入 M=0 回退
    A0 = torch.empty(0, K, dtype=torch.float32, requires_grad=True)
    B0 = torch.randn(E, N, K, dtype=torch.float32, requires_grad=True)
    offs0 = torch.zeros(E, dtype=torch.int32)
    Y0 = grouped_bf16_gemm(A0, B0, offs0)
    assert Y0.shape == (0, N)
    Y0.sum().backward()
    assert B0.grad is not None and torch.equal(B0.grad, torch.zeros_like(B0))


# ---------------------------------------------------------------------------
# 3. Grouped BF16 GEMM CUDA TensorCore 数值等价与边界测试
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
@pytest.mark.parametrize(
    "case_name,E,N,K,counts_list,w_dtype",
    [
        # PC 真实形状 E=6，含空专家与非 16 对齐 M_e=1, 17, 513
        ("pc_f32w", 6, 256, 256, [0, 1, 17, 513, 0, 129], torch.float32),
        ("pc_bf16w", 6, 256, 256, [17, 0, 513, 1, 64, 0], torch.bfloat16),
        # Core 真实形状 E=24，含多空专家与多种奇数/跨 tile 边界
        (
            "core_f32w",
            24,
            256,
            256,
            [0, 1, 17, 0, 513, 64, 63, 65, 128, 0, 31, 33, 2, 3, 4, 5, 0, 100, 150, 15, 16, 0, 77, 19],
            torch.float32,
        ),
        (
            "core_bf16w",
            24,
            256,
            256,
            [0, 513, 0, 1, 17] + [0] * 14 + [31, 32, 33, 64, 0],
            torch.bfloat16,
        ),
        # 非方形矩阵与非 64 / 非 8 对齐 N, K 边界
        ("rect_192x128", 8, 192, 128, [0, 1, 17, 65, 0, 127, 3, 0], torch.float32),
        ("odd_nk_77x53", 5, 77, 53, [0, 1, 17, 65, 0], torch.float32),
        ("odd_nk_bf16", 5, 77, 53, [19, 0, 1, 33, 0], torch.bfloat16),
        # 全空批次 M_total = 0
        ("all_empty", 6, 256, 256, [0, 0, 0, 0, 0, 0], torch.float32),
    ],
)
def test_grouped_bf16_gemm_cuda_fwd_bwd(
    case_name: str,
    E: int,
    N: int,
    K: int,
    counts_list: list[int],
    w_dtype: torch.dtype,
):
    device = torch.device("cuda")
    torch.manual_seed(101)
    M = sum(counts_list)
    ids = _make_ids_from_counts(counts_list, device)
    _, offs = expert_counts_and_offsets(ids, E)

    A = (torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    B = (torch.randn(E, N, K, device=device, dtype=w_dtype) * 0.1).requires_grad_(True)
    dY = torch.randn(M, N, device=device, dtype=torch.bfloat16) * 0.25

    Y = grouped_bf16_gemm(A, B, offs)
    assert Y.shape == (M, N)
    assert Y.dtype == torch.bfloat16
    Y.backward(dY)

    dA = A.grad
    dB = B.grad
    assert dA is not None and dA.shape == (M, K) and dA.dtype == torch.bfloat16
    assert dB is not None and dB.shape == (E, N, K) and dB.dtype == w_dtype

    Y_ref, dA_ref, dB_ref = _fp32_grouped_ref(A, B, dY, counts_list)
    if M > 0:
        assert torch.allclose(Y.float(), Y_ref.float(), atol=2e-2, rtol=2e-2), (
            f"{case_name} Y max diff {(Y.float() - Y_ref.float()).abs().max().item()}"
        )
        assert torch.allclose(dA.float(), dA_ref.float(), atol=2e-2, rtol=2e-2), (
            f"{case_name} dA max diff {(dA.float() - dA_ref.float()).abs().max().item()}"
        )
    if w_dtype == torch.float32:
        assert torch.allclose(dB, dB_ref, atol=2e-3, rtol=2e-3), (
            f"{case_name} dB(f32) max diff {(dB - dB_ref).abs().max().item()}"
        )
    else:
        assert torch.allclose(dB.float(), dB_ref.float(), atol=5e-2, rtol=2e-2), (
            f"{case_name} dB(bf16) max diff {(dB.float() - dB_ref.float()).abs().max().item()}"
        )

    # 严密校验：空专家 M_e == 0 对应 dB[e] 必须逐元素严格为 0
    for e, c in enumerate(counts_list):
        if c == 0:
            assert torch.equal(dB[e], torch.zeros((N, K), dtype=w_dtype, device=device)), (
                f"{case_name} 空专家 e={e} dB 未清零"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_grouped_swiglu_nvrtc_matches_isoexp_moe_layout():
    """验证 grouped_swiglu_nvrtc 与 IsoExpMoE [E, out, in] 权重布局 1:1 数值等价。"""
    device = torch.device("cuda")
    torch.manual_seed(77)
    E, d_model, d_routed = 24, 256, 256
    counts_list = [0, 1, 17, 513] + [32] * 16 + [0, 15, 65, 0]
    ids = _make_ids_from_counts(counts_list, device)
    _, offs = expert_counts_and_offsets(ids, E)
    M = sum(counts_list)

    xe = (torch.randn(M, d_model, device=device, dtype=torch.bfloat16) * 0.25).detach()
    w_gate = (torch.randn(E, d_routed, d_model, device=device, dtype=torch.float32) * 0.05).detach()
    w_up = (torch.randn(E, d_routed, d_model, device=device, dtype=torch.float32) * 0.05).detach()
    w_down = (torch.randn(E, d_model, d_routed, device=device, dtype=torch.float32) * 0.05).detach()
    dy = torch.randn(M, d_model, device=device, dtype=torch.bfloat16) * 0.25

    x1, wg1, wu1, wd1 = [t.clone().requires_grad_(True) for t in (xe, w_gate, w_up, w_down)]
    y1 = grouped_swiglu_nvrtc(x1, offs, wg1, wu1, wd1)
    y1.backward(dy)

    x2, wg2, wu2, wd2 = [t.clone().requires_grad_(True) for t in (xe, w_gate, w_up, w_down)]
    y2 = grouped_swiglu_nvrtc(x2, offs, wg2, wu2, wd2, force_eager=True)
    y2.backward(dy)

    assert torch.allclose(y1.float(), y2.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=2e-2, rtol=2e-2)
    for name, g1, g2 in [("wg", wg1.grad, wg2.grad), ("wu", wu1.grad, wu2.grad), ("wd", wd1.grad, wd2.grad)]:
        assert torch.allclose(g1, g2, atol=5e-2, rtol=3e-2), f"{name} max={(g1 - g2).abs().max().item()}"
        for e, c in enumerate(counts_list):
            if c == 0:
                assert torch.equal(g1[e], torch.zeros_like(g1[e]))


# ---------------------------------------------------------------------------
# 4. fused_swiglu 测试（packed 与 pair 两种模式、CPU/CUDA、BF16/FP32）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("D", [256, 19])
def test_fused_swiglu_packed_and_pair(dev_name: str, dtype: torch.dtype, D: int):
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")
    device = torch.device(dev_name)
    torch.manual_seed(23)
    shape = (3, 37, D)

    # 1) packed [..., 2*D]
    gu = torch.randn((*shape[:-1], 2 * D), device=device, dtype=dtype)
    dy = torch.randn(shape, device=device, dtype=dtype)

    gu1 = gu.clone().requires_grad_(True)
    o1 = fused_swiglu(gu1)
    o1.backward(dy)

    gu2 = gu.clone().requires_grad_(True)
    o2 = fused_swiglu(gu2, force_eager=True)
    o2.backward(dy)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert o1.shape == shape and o1.dtype == dtype
    assert torch.allclose(o1.float(), o2.float(), atol=tol, rtol=tol)
    assert torch.allclose(gu1.grad.float(), gu2.grad.float(), atol=tol, rtol=tol)

    # 2) pair (gate, up)
    g = torch.randn(shape, device=device, dtype=dtype)
    u = torch.randn(shape, device=device, dtype=dtype)
    g1, u1 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
    p1 = fused_swiglu(g1, u1)
    p1.backward(dy)

    g2, u2 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
    p2 = fused_swiglu(g2, u2, force_eager=True)
    p2.backward(dy)

    assert torch.allclose(p1.float(), p2.float(), atol=tol, rtol=tol)
    assert torch.allclose(g1.grad.float(), g2.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(u1.grad.float(), u2.grad.float(), atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 5. 零本地内存溢出、缓存与 CUDAGraph 捕获复放测试
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_moe_nvrtc_zero_spill_and_cache():
    info = get_moe_kernel_info()
    assert info["available"] is True
    assert info["bin_kind"] in ("cubin", "ptx")
    for name, m in info["kernels"].items():
        assert m["local_spill_bytes"] == 0, f"{name} local_spill_bytes={m['local_spill_bytes']} != 0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_moe_nvrtc_cudagraph_capture_and_dynamic_replay():
    """验证 counts_and_offsets + grouped_swiglu_nvrtc + fused_swiglu(packed) 完整支持 CUDAGraph，
    且在复放间动态切换路由分布与空专家（M_e=0）时输出与梯度均精确一致。"""
    device = torch.device("cuda")
    torch.manual_seed(99)
    E, d_model, d_routed = 24, 256, 256
    M = 1024

    s_ids = torch.sort(torch.randint(0, E, (M,), device=device, dtype=torch.int64))[0]
    s_x = (torch.randn(M, d_model, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    s_wg = (torch.randn(E, d_routed, d_model, device=device, dtype=torch.float32) * 0.04).requires_grad_(True)
    s_wu = (torch.randn(E, d_routed, d_model, device=device, dtype=torch.float32) * 0.04).requires_grad_(True)
    s_wd = (torch.randn(E, d_model, d_routed, device=device, dtype=torch.float32) * 0.04).requires_grad_(True)
    s_gu = (torch.randn(M, 2 * d_model, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    s_dy = torch.randn(M, d_model, device=device, dtype=torch.bfloat16) * 0.2

    def _run():
        for p in (s_x, s_wg, s_wu, s_wd, s_gu):
            if p.grad is not None:
                p.grad.zero_()
        cnt, offs = expert_counts_and_offsets(s_ids, E)
        y_moe = grouped_swiglu_nvrtc(s_x, offs, s_wg, s_wu, s_wd)
        y_act = fused_swiglu(s_gu)
        y = y_moe + y_act
        y.backward(s_dy)
        return y, cnt, offs

    # 干净侧流预热（释放预热计算图以避免 AccumulateGrad 流告警）
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            out_w = _run()
            del out_w
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        y_cap, cnt_cap, offs_cap = _run()

    # 两次不同动态路由复放：包含全空专家区段与非 16 对齐计数 (1, 17, 513)
    replay_distributions = [
        [0, 1, 17, 513, 100, 100, 100, 100, 93] + [0] * 15,
        [0] * 12 + [513, 17, 1, 0, 100, 99, 101, 0, 50, 50, 50, 43],
    ]
    for counts_list in replay_distributions:
        assert sum(counts_list) == M
        new_ids = _make_ids_from_counts(counts_list, device)
        new_x = torch.randn_like(s_x) * 0.2
        new_gu = torch.randn_like(s_gu) * 0.2
        s_ids.copy_(new_ids)
        s_x.detach().copy_(new_x)
        s_gu.detach().copy_(new_gu)

        graph.replay()
        torch.cuda.synchronize(device)

        # Eager 对照
        x_r = new_x.detach().clone().requires_grad_(True)
        wg_r = s_wg.detach().clone().requires_grad_(True)
        wu_r = s_wu.detach().clone().requires_grad_(True)
        wd_r = s_wd.detach().clone().requires_grad_(True)
        gu_r = new_gu.detach().clone().requires_grad_(True)
        cnt_r, offs_r = expert_counts_and_offsets(new_ids, E)
        y_r = grouped_swiglu_nvrtc(x_r, offs_r, wg_r, wu_r, wd_r, force_eager=True) + fused_swiglu(gu_r, force_eager=True)
        y_r.backward(s_dy)

        assert torch.equal(cnt_cap, cnt_r)
        assert torch.equal(offs_cap, offs_r)
        assert torch.allclose(y_cap.float(), y_r.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(s_x.grad.float(), x_r.grad.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(s_gu.grad.float(), gu_r.grad.float(), atol=2e-2, rtol=2e-2)
        for e, c in enumerate(counts_list):
            if c == 0:
                assert torch.equal(s_wg.grad[e], torch.zeros_like(s_wg.grad[e]))
                assert torch.equal(s_wu.grad[e], torch.zeros_like(s_wu.grad[e]))
                assert torch.equal(s_wd.grad[e], torch.zeros_like(s_wd.grad[e]))
