# -*- coding: utf-8 -*-
"""Wave 1 NVRTC 核心融合算子综合验收测试。

覆盖：
- `fused_cross_entropy_linear`
- `fused_causal_dwconv_k4_silu`
- `fused_anchor_rmsnorm`
以及 CPU 回退、多形状、BF16/FP32、`reset_mask`（None/全0/全1/混排/跨分块边界）、
`ignore_index`（部分/全部/自定义）、`gradcheck`/反向数值等价、与 `loop_omni.py`/`model.py`
精确对账、`local_spill_bytes == 0`、确定性及小张量 `torch.cuda.CUDAGraph` 捕获复放。
全程严格控制单测显存 < 400 MiB。
"""
from __future__ import annotations

import math
import warnings

import pytest
import torch
import torch.nn.functional as F

from src.fused_ops_nvrtc import (
    fused_anchor_rmsnorm,
    fused_causal_dwconv_k4_silu,
    fused_cross_entropy_linear,
    get_fused_ops_kernel_info,
)
from src.layers_common import AnchorRMSNorm
from src.legacy.loop_omni import KDAAttention, LoopOmniConfig
from src.model import chunked_cross_entropy

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="需要 CUDA GPU")


# ---------------------------------------------------------------------------
# 0. NVRTC 内核编译、零本地溢出与缓存验证
# ---------------------------------------------------------------------------

@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kernel_info_zero_spill_and_cache(dtype: torch.dtype):
    info1 = get_fused_ops_kernel_info(dtype)
    info2 = get_fused_ops_kernel_info(dtype)
    assert info1["available"] is True
    assert info1["max_local_spill_bytes"] == 0
    assert len(info1["kernels"]) == 10
    for name, kmeta in info1["kernels"].items():
        assert kmeta["local_spill_bytes"] == 0, f"{name} ({dtype}) 存在本地溢出: {kmeta}"
        assert kmeta["bin_kind"] in ("cubin", "ptx")
        assert kmeta["regs"] > 0
    assert info2["max_local_spill_bytes"] == 0


# ---------------------------------------------------------------------------
# 1. fused_cross_entropy_linear 测试
# ---------------------------------------------------------------------------

def test_ce_cpu_fallback_and_gradcheck():
    torch.manual_seed(0)
    N, D, V = 12, 8, 17
    x = torch.randn(N, D, dtype=torch.float64, requires_grad=True)
    w = torch.randn(V, D, dtype=torch.float64, requires_grad=True)
    t = torch.randint(0, V, (N,), dtype=torch.long)
    t[2] = -100
    t[9] = -100

    assert torch.autograd.gradcheck(
        lambda xi, wi: fused_cross_entropy_linear(xi, wi, t, chunk_size=5, ignore_index=-100),
        (x, w),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 全 ignore_index 安全返回 0 loss 且梯度全零无 NaN
    t_all_ign = torch.full((N,), -100, dtype=torch.long)
    x2 = x.detach().float().requires_grad_(True)
    w2 = w.detach().float().requires_grad_(True)
    loss_zero = fused_cross_entropy_linear(x2, w2, t_all_ign, chunk_size=4, ignore_index=-100)
    assert loss_zero.dtype == torch.float32
    assert float(loss_zero.item()) == 0.0
    loss_zero.backward()
    assert torch.equal(x2.grad, torch.zeros_like(x2))
    assert torch.equal(w2.grad, torch.zeros_like(w2))

    # 空输入 N=0 安全返回 0
    x0 = torch.empty((0, D), dtype=torch.float32, requires_grad=True)
    w0 = torch.randn((V, D), dtype=torch.float32, requires_grad=True)
    t0 = torch.empty((0,), dtype=torch.long)
    l0 = fused_cross_entropy_linear(x0, w0, t0, chunk_size=4)
    assert float(l0.item()) == 0.0
    l0.backward()
    assert x0.grad.shape == (0, D)
    assert torch.equal(w0.grad, torch.zeros_like(w0))


@requires_cuda
@pytest.mark.parametrize(
    "N,D,V,cs,dtype,w_dtype",
    [
        (17, 32, 19, 8, torch.float32, torch.float32),
        (64, 64, 128, 32, torch.float32, torch.float32),
        (64, 64, 131, 20, torch.bfloat16, torch.float32),
        (256, 256, 1024, 128, torch.bfloat16, torch.float32),
        (128, 256, 1024, 256, torch.bfloat16, torch.float32),  # single chunk
        (256, 256, 2048, 64, torch.bfloat16, torch.bfloat16),
    ],
)
def test_ce_cuda_matches_chunked_cross_entropy(
    N: int, D: int, V: int, cs: int, dtype: torch.dtype, w_dtype: torch.dtype
):
    device = torch.device("cuda")
    torch.manual_seed(42)
    x_base = (torch.randn(N, D, device=device, dtype=dtype) * 0.5).detach()
    w_base = (torch.randn(V, D, device=device, dtype=w_dtype) * 0.1).detach()
    t = torch.randint(0, V, (N,), device=device, dtype=torch.long)

    # 1) NVRTC 融合路径（带非单位上游梯度验证 grad_out 缩放）
    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    loss_n = fused_cross_entropy_linear(x1, w1, t, chunk_size=cs)
    (loss_n * 0.25).backward()

    # 2) 原仓库 src.model.chunked_cross_entropy 对账
    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    loss_ref = chunked_cross_entropy(x2, w2, t, chunk_size=cs)
    (loss_ref * 0.25).backward()

    assert loss_n.dtype == torch.float32
    assert x1.grad.dtype == dtype
    assert w1.grad.dtype == w_dtype

    if dtype == torch.float32:
        assert torch.allclose(loss_n, loss_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)
    else:
        assert torch.allclose(loss_n, loss_ref, atol=1e-4, rtol=1e-4)
        assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=2e-3, rtol=2e-2)
        assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=2e-3, rtol=2e-2)


@requires_cuda
@pytest.mark.parametrize("ignore_index", [-100, -1, 0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ce_cuda_ignore_index_partial_and_all(ignore_index: int, dtype: torch.dtype):
    device = torch.device("cuda")
    torch.manual_seed(7)
    B, T, D, V = 4, 29, 64, 257  # 3D 输入 + 非对齐 V
    x_base = (torch.randn(B, T, D, device=device, dtype=dtype) * 0.4).detach()
    w_base = (torch.randn(V, D, device=device, dtype=torch.float32) * 0.1).detach()
    t = torch.randint(1, V, (B, T), device=device, dtype=torch.long)
    # 混排约 35% ignore_index
    ign_mask = torch.rand(B, T, device=device) < 0.35
    t[ign_mask] = ignore_index

    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    l1 = fused_cross_entropy_linear(x1, w1, t, chunk_size=32, ignore_index=ignore_index)
    l1.backward()

    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    l2 = fused_cross_entropy_linear(x2, w2, t, chunk_size=32, ignore_index=ignore_index, force_eager=True)
    l2.backward()

    atol = 1e-5 if dtype == torch.float32 else 2e-3
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(l1, l2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=atol, rtol=rtol)
    assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=atol, rtol=rtol)

    # 全部为 ignore_index：必须安全返回 0 且无 NaN、梯度全零
    t_all = torch.full((B, T), ignore_index, device=device, dtype=torch.long)
    x3 = x_base.clone().requires_grad_(True)
    w3 = w_base.clone().requires_grad_(True)
    l3 = fused_cross_entropy_linear(x3, w3, t_all, chunk_size=32, ignore_index=ignore_index)
    l3.backward()
    assert torch.isfinite(l3) and float(l3.item()) == 0.0
    assert torch.equal(x3.grad, torch.zeros_like(x3))
    assert torch.equal(w3.grad, torch.zeros_like(w3))


@requires_cuda
def test_ce_cuda_no_grad_partial_grad_and_extreme_logits():
    device = torch.device("cuda")
    torch.manual_seed(99)
    N, D, V = 96, 64, 512
    # 极端大尺度 logits 检验在线 softmax 无溢出
    x = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 8.0
    w = torch.randn(V, D, device=device, dtype=torch.float32) * 2.0
    t = torch.randint(0, V, (N,), device=device, dtype=torch.long)

    with torch.no_grad():
        l_n = fused_cross_entropy_linear(x, w, t, chunk_size=32)
        l_e = fused_cross_entropy_linear(x, w, t, chunk_size=32, force_eager=True)
    assert torch.isfinite(l_n)
    assert torch.allclose(l_n, l_e, atol=1e-3, rtol=1e-4)

    # 仅 x 需要梯度
    x_only = x.clone().requires_grad_(True)
    w_frozen = w.clone().requires_grad_(False)
    l_xo = fused_cross_entropy_linear(x_only, w_frozen, t, chunk_size=32)
    l_xo.backward()
    assert x_only.grad is not None and torch.isfinite(x_only.grad).all()
    assert w_frozen.grad is None

    # 仅 weight 需要梯度
    x_frozen = x.clone().requires_grad_(False)
    w_only = w.clone().requires_grad_(True)
    l_wo = fused_cross_entropy_linear(x_frozen, w_only, t, chunk_size=32)
    l_wo.backward()
    assert x_frozen.grad is None
    assert w_only.grad is not None and torch.isfinite(w_only.grad).all()


@requires_cuda
def test_ce_cuda_graph_capture_and_replay():
    """验证 fused_cross_entropy_linear 零 DtoH，可在 Windows WDDM 上 CUDAGraph 捕获复放。"""
    device = torch.device("cuda")
    torch.manual_seed(11)
    N, D, V, cs = 128, 64, 512, 64

    static_x = (torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.3).requires_grad_(True)
    static_w = (torch.randn(V, D, device=device, dtype=torch.float32) * 0.1).requires_grad_(True)
    static_t = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    static_t[::7] = -100

    # 侧流预热（完成 NVRTC 编译、cuBLAS handle 与缓存分配器初始化）
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            static_x.grad = None
            static_w.grad = None
            loss_w = fused_cross_entropy_linear(static_x, static_w, static_t, chunk_size=cs)
            loss_w.backward()
            del loss_w
    torch.cuda.current_stream().wait_stream(s)

    # 预分配固定梯度地址
    static_x.grad = torch.zeros_like(static_x)
    static_w.grad = torch.zeros_like(static_w)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_x.grad.zero_()
        static_w.grad.zero_()
        static_loss = fused_cross_entropy_linear(static_x, static_w, static_t, chunk_size=cs)
        static_loss.backward()

    # 喂入新数据复放（1: 常规含 ignore；2: 全 ignore_index）
    for mode in ("normal", "all_ignored"):
        new_x = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.3
        new_w = torch.randn(V, D, device=device, dtype=torch.float32) * 0.1
        if mode == "normal":
            new_t = torch.randint(0, V, (N,), device=device, dtype=torch.long)
            new_t[::5] = -100
        else:
            new_t = torch.full((N,), -100, device=device, dtype=torch.long)

        with torch.no_grad():
            static_x.copy_(new_x)
            static_w.copy_(new_w)
            static_t.copy_(new_t)
        g.replay()
        torch.cuda.synchronize()

        ref_x = new_x.clone().requires_grad_(True)
        ref_w = new_w.clone().requires_grad_(True)
        ref_loss = fused_cross_entropy_linear(ref_x, ref_w, new_t, chunk_size=cs)
        ref_loss.backward()

        assert torch.allclose(static_loss, ref_loss, atol=1e-5, rtol=1e-5)
        assert torch.allclose(static_x.grad, ref_x.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(static_w.grad, ref_w.grad, atol=1e-5, rtol=1e-5)


@requires_cuda
def test_ce_cuda_peak_memory_budget():
    """在真实 V=65536, D=256, N=1024, cs=512 规模下验证 CE 峰值增量 < 320 MiB（严守 <500 MiB 隔离红线）。"""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    N, D, V, cs = 1024, 256, 65536, 512
    x = (torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.1).requires_grad_(True)
    w = (torch.randn(V, D, device=device, dtype=torch.float32) * 0.02).requires_grad_(True)
    t = torch.randint(0, V, (N,), device=device, dtype=torch.long)

    # 预热一次使核缓存加载完毕
    l0 = fused_cross_entropy_linear(x, w, t, chunk_size=cs)
    l0.backward()
    x.grad = None
    w.grad = None
    del l0
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    base_alloc = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    loss = fused_cross_entropy_linear(x, w, t, chunk_size=cs)
    loss.backward()
    torch.cuda.synchronize()
    peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024 ** 2)
    assert torch.isfinite(loss)
    assert peak_delta_mib < 320.0, f"CE 峰值增量过大：{peak_delta_mib:.1f} MiB"


# ---------------------------------------------------------------------------
# 2. fused_causal_dwconv_k4_silu 测试
# ---------------------------------------------------------------------------

def test_dwconv_cpu_fallback_and_gradcheck():
    torch.manual_seed(1)
    B, T, D = 2, 9, 6
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    w = torch.randn(D, 1, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(D, dtype=torch.float64, requires_grad=True)
    r = torch.zeros(B, T, dtype=torch.bool)
    r[0, 3] = True
    r[1, 0] = True
    r[1, 6] = True

    assert torch.autograd.gradcheck(
        lambda xi, wi, bi: fused_causal_dwconv_k4_silu(xi, wi, bi, r),
        (x, w, b),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda xi, wi: fused_causal_dwconv_k4_silu(xi, wi, None, None),
        (x, w.squeeze(1)),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@requires_cuda
@pytest.mark.parametrize("B,T,D", [(1, 1, 16), (2, 2, 32), (2, 3, 64), (2, 4, 7), (2, 67, 256), (4, 130, 300)])
@pytest.mark.parametrize("mask_mode", ["none", "all_zero", "all_one", "mixed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_dwconv_cuda_matches_eager_and_loop_omni(
    B: int, T: int, D: int, mask_mode: str, dtype: torch.dtype, with_bias: bool
):
    device = torch.device("cuda")
    torch.manual_seed(101)
    x_base = (torch.randn(B, T, D, device=device, dtype=dtype) * 0.5).detach()
    w_shape = (D, 1, 4) if (D % 2 == 0) else (D, 4)
    w_base = (torch.randn(*w_shape, device=device, dtype=torch.float32) * 0.4).detach()
    b_base = (torch.randn(D, device=device, dtype=torch.float32) * 0.2).detach() if with_bias else None

    if mask_mode == "none":
        rmask = None
    elif mask_mode == "all_zero":
        rmask = torch.zeros(B, T, dtype=torch.bool, device=device)
    elif mask_mode == "all_one":
        rmask = torch.ones(B, T, dtype=torch.bool, device=device)
    else:
        rmask = torch.zeros(B, T, dtype=torch.bool, device=device)
        for bi in range(B):
            for pos in (0, 1, 2, 3, 30, 31, 32, 33, 34, 63, 64, T - 1):
                if pos < T and ((bi + pos) % 3 == 0):
                    rmask[bi, pos] = True

    g_out = torch.randn(B, T, D, device=device, dtype=dtype)

    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    b1 = b_base.clone().requires_grad_(True) if with_bias else None
    y1 = fused_causal_dwconv_k4_silu(x1, w1, b1, rmask)
    (y1 * g_out).sum().backward()

    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    b2 = b_base.clone().requires_grad_(True) if with_bias else None
    y2 = fused_causal_dwconv_k4_silu(x2, w2, b2, rmask, force_eager=True)
    (y2 * g_out).sum().backward()

    atol = 2e-5 if dtype == torch.float32 else 2e-2
    rtol = 2e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y1.float(), y2.float(), atol=atol, rtol=rtol)
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=atol, rtol=rtol)
    assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=atol * 4, rtol=rtol)
    assert w1.grad.shape == w_shape and w1.grad.dtype == torch.float32
    if with_bias:
        assert torch.allclose(b1.grad.float(), b2.grad.float(), atol=atol * 4, rtol=rtol)


@requires_cuda
def test_dwconv_cuda_exact_parity_with_loop_omni_kda():
    """直接对账纯 PyTorch C3 因果 k=4 dwconv + F.silu 与 KDAAttention.q_conv 及跨文档零泄漏。"""
    device = torch.device("cuda")
    torch.manual_seed(55)
    cfg = LoopOmniConfig(sequence_len=128, vocab_size=256, n_embd=64, n_head=2, head_dim=32)
    kda = KDAAttention(cfg).to(device)
    with torch.no_grad():
        kda.q_conv.normal_(0.0, 0.5)

    B, T, D = 2, 96, 64
    rmask = torch.zeros(B, T, dtype=torch.bool, device=device)
    rmask[0, 32] = True
    rmask[0, 65] = True
    rmask[1, 1] = True
    rmask[1, 33] = True

    def _ref_causal_dwconv_k4_c3(x_in: torch.Tensor, w_in: torch.Tensor, r_in: torch.Tensor) -> torch.Tensor:
        wt = w_in.squeeze(1).to(dtype=x_in.dtype)  # [D, 4]
        r = r_in.to(dtype=torch.bool)
        y = x_in * wt[:, 3].view(1, 1, D)
        k1 = ~r[:, 1:]
        y = y + F.pad(x_in[:, :-1] * k1.unsqueeze(-1).to(x_in.dtype) * wt[:, 2].view(1, 1, D), (0, 0, 1, 0))
        k2 = k1[:, 1:] & (~r[:, 1:-1])
        y = y + F.pad(x_in[:, :-2] * k2.unsqueeze(-1).to(x_in.dtype) * wt[:, 1].view(1, 1, D), (0, 0, 2, 0))
        k3 = k2[:, 1:] & (~r[:, 1:-2])
        y = y + F.pad(x_in[:, :-3] * k3.unsqueeze(-1).to(x_in.dtype) * wt[:, 0].view(1, 1, D), (0, 0, 3, 0))
        return y

    x = torch.randn(B, T, D, device=device, dtype=torch.float32)
    g = torch.randn_like(x)

    x1 = x.clone().requires_grad_(True)
    w1 = kda.q_conv.detach().clone().requires_grad_(True)
    y_fused = fused_causal_dwconv_k4_silu(x1, w1, reset_mask=rmask)
    (y_fused * g).sum().backward()

    x2 = x.clone().requires_grad_(True)
    y_ref = F.silu(_ref_causal_dwconv_k4_c3(x2, kda.q_conv, rmask))
    (y_ref * g).sum().backward()

    assert torch.allclose(y_fused, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, kda.q_conv.grad, atol=1e-4, rtol=1e-4)

    # C3 文档边界零泄漏：扰动 t < 32 不应影响 batch 0 的 t >= 32 输出
    x_pert = x.clone()
    x_pert[0, :32] = torch.randn_like(x_pert[0, :32]) * 10.0
    y_pert = fused_causal_dwconv_k4_silu(x_pert, w1.detach(), reset_mask=rmask)
    assert torch.equal(y_pert[0, 32:], y_fused.detach()[0, 32:])


@requires_cuda
def test_dwconv_cuda_deterministic_and_cudagraph():
    device = torch.device("cuda")
    torch.manual_seed(23)
    B, T, D = 2, 128, 256
    x = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(D, 1, 4, device=device, dtype=torch.float32)
    b = torch.randn(D, device=device, dtype=torch.float32)
    r = torch.zeros(B, T, dtype=torch.bool, device=device)
    r[0, 31] = True
    r[1, 64] = True

    # 确定性双次验证
    outs, grads = [], []
    for _ in range(2):
        xt = x.clone().requires_grad_(True)
        wt = w.clone().requires_grad_(True)
        bt = b.clone().requires_grad_(True)
        yt = fused_causal_dwconv_k4_silu(xt, wt, bt, r)
        yt.sum().backward()
        outs.append(yt.detach())
        grads.append((xt.grad.detach(), wt.grad.detach(), bt.grad.detach()))
    assert torch.equal(outs[0], outs[1])
    for g0, g1 in zip(grads[0], grads[1]):
        assert torch.equal(g0, g1)

    # CUDAGraph 捕获复放
    sx = x.clone().requires_grad_(True)
    sw = w.clone().requires_grad_(True)
    sb = b.clone().requires_grad_(True)
    sr = r.clone()
    sdy = torch.randn_like(x)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            sx.grad = sw.grad = sb.grad = None
            yo = fused_causal_dwconv_k4_silu(sx, sw, sb, sr)
            (yo * sdy).sum().backward()
            del yo
    torch.cuda.current_stream().wait_stream(stream)

    sx.grad = torch.zeros_like(sx)
    sw.grad = torch.zeros_like(sw)
    sb.grad = torch.zeros_like(sb)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sx.grad.zero_()
        sw.grad.zero_()
        sb.grad.zero_()
        sy = fused_causal_dwconv_k4_silu(sx, sw, sb, sr)
        (sy * sdy).sum().backward()

    nx = torch.randn_like(x)
    nw = torch.randn_like(w)
    nb = torch.randn_like(b)
    nr = (torch.rand(B, T, device=device) < 0.1)
    ndy = torch.randn_like(x)
    with torch.no_grad():
        sx.copy_(nx)
        sw.copy_(nw)
        sb.copy_(nb)
        sr.copy_(nr)
        sdy.copy_(ndy)
    graph.replay()
    torch.cuda.synchronize()

    rx = nx.clone().requires_grad_(True)
    rw = nw.clone().requires_grad_(True)
    rb = nb.clone().requires_grad_(True)
    ry = fused_causal_dwconv_k4_silu(rx, rw, rb, nr)
    (ry * ndy).sum().backward()

    assert torch.equal(sy, ry)
    assert torch.equal(sx.grad, rx.grad)
    assert torch.equal(sw.grad, rw.grad)
    assert torch.equal(sb.grad, rb.grad)


# ---------------------------------------------------------------------------
# 3. fused_anchor_rmsnorm 测试
# ---------------------------------------------------------------------------

def test_rmsnorm_cpu_fallback_and_gradcheck():
    torch.manual_seed(3)
    B, T, D = 2, 5, 8
    x = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True)
    w = torch.randn(D, dtype=torch.float64, requires_grad=True) * 0.2
    sc = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True) * 0.2
    sh = torch.randn(B, T, D, dtype=torch.float64, requires_grad=True) * 0.2

    assert torch.autograd.gradcheck(
        lambda xi, wi, sci, shi: fused_anchor_rmsnorm(xi, wi, eps=1e-6, scale=sci, shift=shi, init_scale=0.35),
        (x, w, sc, sh),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda xi, wi: fused_anchor_rmsnorm(xi, wi, eps=1e-6),
        (x, w),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


@requires_cuda
@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (16, 32), (2, 17, 64), (2, 32, 128), (2, 64, 256), (3, 19, 300), (2, 16, 512), (2, 8, 1024)])
@pytest.mark.parametrize("adaln_mode", ["none", "scale_only", "shift_only", "both", "broadcast"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_cuda_matches_eager(shape: tuple[int, ...], adaln_mode: str, dtype: torch.dtype):
    device = torch.device("cuda")
    torch.manual_seed(77)
    D = shape[-1]
    x_base = (torch.randn(*shape, device=device, dtype=dtype) * 0.8).detach()
    w_base = (torch.randn(D, device=device, dtype=torch.float32) * 0.15).detach()
    init_scale = 1.0 if (D % 2 == 0) else 0.25

    sc_base = None
    sh_base = None
    if adaln_mode in ("scale_only", "both"):
        sc_base = (torch.randn(*shape, device=device, dtype=dtype) * 0.25).detach()
    if adaln_mode in ("shift_only", "both"):
        sh_base = (torch.randn(*shape, device=device, dtype=dtype) * 0.25).detach()
    if adaln_mode == "broadcast":
        bshape = (shape[0],) + (1,) * (len(shape) - 2) + (D,) if len(shape) >= 2 else (D,)
        sc_base = (torch.randn(*bshape, device=device, dtype=dtype) * 0.25).detach()
        sh_base = (torch.randn(D, device=device, dtype=dtype) * 0.25).detach()

    g_out = torch.randn(*shape, device=device, dtype=dtype)

    x1 = x_base.clone().requires_grad_(True)
    w1 = w_base.clone().requires_grad_(True)
    sc1 = sc_base.clone().requires_grad_(True) if sc_base is not None else None
    sh1 = sh_base.clone().requires_grad_(True) if sh_base is not None else None
    y1 = fused_anchor_rmsnorm(x1, w1, eps=1e-6, scale=sc1, shift=sh1, init_scale=init_scale)
    (y1 * g_out).sum().backward()

    x2 = x_base.clone().requires_grad_(True)
    w2 = w_base.clone().requires_grad_(True)
    sc2 = sc_base.clone().requires_grad_(True) if sc_base is not None else None
    sh2 = sh_base.clone().requires_grad_(True) if sh_base is not None else None
    y2 = fused_anchor_rmsnorm(x2, w2, eps=1e-6, scale=sc2, shift=sh2, init_scale=init_scale, force_eager=True)
    (y2 * g_out).sum().backward()

    atol = 2e-5 if dtype == torch.float32 else 2e-2
    rtol = 2e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y1.float(), y2.float(), atol=atol, rtol=rtol)
    assert torch.allclose(x1.grad.float(), x2.grad.float(), atol=atol, rtol=rtol)
    assert torch.allclose(w1.grad.float(), w2.grad.float(), atol=atol * 4, rtol=rtol)
    if sc1 is not None:
        assert sc1.grad.shape == sc_base.shape and sc1.grad.dtype == dtype
        assert torch.allclose(sc1.grad.float(), sc2.grad.float(), atol=atol * 4, rtol=rtol)
    if sh1 is not None:
        assert sh1.grad.shape == sh_base.shape and sh1.grad.dtype == dtype
        assert torch.allclose(sh1.grad.float(), sh2.grad.float(), atol=atol * 4, rtol=rtol)


@requires_cuda
@pytest.mark.parametrize("init_scale", [1.0, 1.0 / math.sqrt(8.0 * 24.0)])
def test_rmsnorm_cuda_exact_parity_with_loop_omni_module(init_scale: float):
    """直接对账 src.loop_omni.AnchorRMSNorm + LoopOmniBlock AdaLN 顺序。"""
    device = torch.device("cuda")
    torch.manual_seed(88)
    B, T, D = 2, 64, 256
    mod = AnchorRMSNorm(D, init_scale=init_scale, eps=1e-6).to(device)
    with torch.no_grad():
        mod.weight.normal_(0.0, 0.1)

    x = torch.randn(B, T, D, device=device, dtype=torch.float32)
    sc = 0.5 * torch.tanh(torch.randn(B, T, D, device=device, dtype=torch.float32))
    sh = 0.5 * torch.tanh(torch.randn(B, T, D, device=device, dtype=torch.float32))
    g = torch.randn_like(x)

    x1 = x.clone().requires_grad_(True)
    w1 = mod.weight.detach().clone().requires_grad_(True)
    sc1 = sc.clone().requires_grad_(True)
    sh1 = sh.clone().requires_grad_(True)
    y1 = fused_anchor_rmsnorm(x1, w1, eps=1e-6, scale=sc1, shift=sh1, init_scale=init_scale)
    (y1 * g).sum().backward()

    x2 = x.clone().requires_grad_(True)
    sc2 = sc.clone().requires_grad_(True)
    sh2 = sh.clone().requires_grad_(True)
    y2 = mod(x2) * (1.0 + sc2) + sh2
    (y2 * g).sum().backward()

    assert torch.allclose(y1, y2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, mod.weight.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sc1.grad, sc2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(sh1.grad, sh2.grad, atol=1e-5, rtol=1e-5)

    # 非 16 字节对齐的 D=256 视图安全测试（自动绕开 uint4 快路径不崩溃）
    flat = torch.randn(4 * 256 + 1, device=device, dtype=torch.bfloat16)
    x_unaligned = flat[1:].view(4, 256)
    w_u = torch.randn(256, device=device, dtype=torch.float32)
    y_u = fused_anchor_rmsnorm(x_unaligned, w_u, eps=1e-6)
    y_u_ref = fused_anchor_rmsnorm(x_unaligned, w_u, eps=1e-6, force_eager=True)
    assert torch.allclose(y_u.float(), y_u_ref.float(), atol=2e-2, rtol=2e-2)


@requires_cuda
def test_rmsnorm_cuda_deterministic_and_cudagraph():
    device = torch.device("cuda")
    torch.manual_seed(31)
    B, T, D = 2, 128, 256
    x = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    w = torch.randn(D, device=device, dtype=torch.float32) * 0.1
    sc = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.2
    sh = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.2
    dy = torch.randn_like(x)

    # 确定性双次验证
    outs, grads = [], []
    for _ in range(2):
        xt = x.clone().requires_grad_(True)
        wt = w.clone().requires_grad_(True)
        sct = sc.clone().requires_grad_(True)
        sht = sh.clone().requires_grad_(True)
        yt = fused_anchor_rmsnorm(xt, wt, eps=1e-6, scale=sct, shift=sht)
        (yt * dy).sum().backward()
        outs.append(yt.detach())
        grads.append((xt.grad.detach(), wt.grad.detach(), sct.grad.detach(), sht.grad.detach()))
    assert torch.equal(outs[0], outs[1])
    for g0, g1 in zip(grads[0], grads[1]):
        assert torch.equal(g0, g1)

    # CUDAGraph 捕获复放
    sx = x.clone().requires_grad_(True)
    sw = w.clone().requires_grad_(True)
    ssc = sc.clone().requires_grad_(True)
    ssh = sh.clone().requires_grad_(True)
    sdy = dy.clone()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            sx.grad = sw.grad = ssc.grad = ssh.grad = None
            yo = fused_anchor_rmsnorm(sx, sw, eps=1e-6, scale=ssc, shift=ssh)
            (yo * sdy).sum().backward()
            del yo
    torch.cuda.current_stream().wait_stream(stream)

    sx.grad = torch.zeros_like(sx)
    sw.grad = torch.zeros_like(sw)
    ssc.grad = torch.zeros_like(ssc)
    ssh.grad = torch.zeros_like(ssh)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sx.grad.zero_()
        sw.grad.zero_()
        ssc.grad.zero_()
        ssh.grad.zero_()
        sy = fused_anchor_rmsnorm(sx, sw, eps=1e-6, scale=ssc, shift=ssh)
        (sy * sdy).sum().backward()

    nx = torch.randn_like(x)
    nw = torch.randn_like(w) * 0.1
    nsc = torch.randn_like(sc) * 0.2
    nsh = torch.randn_like(sh) * 0.2
    ndy = torch.randn_like(dy)
    with torch.no_grad():
        sx.copy_(nx)
        sw.copy_(nw)
        ssc.copy_(nsc)
        ssh.copy_(nsh)
        sdy.copy_(ndy)
    graph.replay()
    torch.cuda.synchronize()

    rx = nx.clone().requires_grad_(True)
    rw = nw.clone().requires_grad_(True)
    rsc = nsc.clone().requires_grad_(True)
    rsh = nsh.clone().requires_grad_(True)
    ry = fused_anchor_rmsnorm(rx, rw, eps=1e-6, scale=rsc, shift=rsh)
    (ry * ndy).sum().backward()

    assert torch.equal(sy, ry)
    assert torch.equal(sx.grad, rx.grad)
    assert torch.equal(sw.grad, rw.grad)
    assert torch.equal(ssc.grad, rsc.grad)
    assert torch.equal(ssh.grad, rsh.grad)


@requires_cuda
def test_cuda_gradcheck_all_three_ops():
    """在 CUDA FP32 NVRTC 路径上执行有限差分 Jacobian 核验。"""
    device = torch.device("cuda")
    torch.manual_seed(2026)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        # 1) fused_cross_entropy_linear
        x_ce = (torch.randn(6, 8, device=device, dtype=torch.float32) * 0.4).requires_grad_(True)
        w_ce = (torch.randn(11, 8, device=device, dtype=torch.float32) * 0.3).requires_grad_(True)
        t_ce = torch.tensor([0, 3, -100, 7, 10, 2], device=device, dtype=torch.long)
        assert torch.autograd.gradcheck(
            lambda xi, wi: fused_cross_entropy_linear(xi, wi, t_ce, chunk_size=4, ignore_index=-100),
            (x_ce, w_ce),
            eps=2e-3,
            atol=2e-2,
            rtol=2e-2,
        )

        # 2) fused_causal_dwconv_k4_silu
        x_dw = (torch.randn(2, 7, 6, device=device, dtype=torch.float32) * 0.4).requires_grad_(True)
        w_dw = (torch.randn(6, 1, 4, device=device, dtype=torch.float32) * 0.4).requires_grad_(True)
        b_dw = (torch.randn(6, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        r_dw = torch.zeros(2, 7, dtype=torch.bool, device=device)
        r_dw[0, 3] = True
        r_dw[1, 5] = True
        assert torch.autograd.gradcheck(
            lambda xi, wi, bi: fused_causal_dwconv_k4_silu(xi, wi, bi, r_dw),
            (x_dw, w_dw, b_dw),
            eps=2e-3,
            atol=2e-2,
            rtol=2e-2,
        )

        # 3) fused_anchor_rmsnorm (+ AdaLN)
        x_rn = (torch.randn(2, 4, 8, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
        w_rn = (torch.randn(8, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        sc_rn = (torch.randn(2, 4, 8, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        sh_rn = (torch.randn(2, 4, 8, device=device, dtype=torch.float32) * 0.2).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda xi, wi, sci, shi: fused_anchor_rmsnorm(xi, wi, eps=1e-5, scale=sci, shift=shi, init_scale=0.5),
            (x_rn, w_rn, sc_rn, sh_rn),
            eps=2e-3,
            atol=2e-2,
            rtol=2e-2,
        )


@requires_cuda
def test_autograd_worker_thread_context_cold_start():
    """验证冷启进程内直接触发 Autograd 后台线程 backward 不会报 CUDA_ERROR_INVALID_CONTEXT(201)。"""
    import subprocess
    import sys

    code = (
        "import torch; "
        "from src.fused_ops_nvrtc import fused_causal_dwconv_k4_silu, fused_anchor_rmsnorm; "
        "d = torch.device('cuda'); "
        "x = torch.randn(2, 32, 64, device=d, dtype=torch.bfloat16, requires_grad=True); "
        "w = torch.randn(64, 1, 4, device=d, dtype=torch.float32, requires_grad=True); "
        "r = torch.zeros(2, 32, device=d, dtype=torch.bool); "
        "fused_causal_dwconv_k4_silu(x, w, reset_mask=r).sum().backward(); "
        "x2 = torch.randn(2, 32, 256, device=d, dtype=torch.bfloat16, requires_grad=True); "
        "w2 = torch.randn(256, device=d, dtype=torch.float32, requires_grad=True); "
        "fused_anchor_rmsnorm(x2, w2).sum().backward(); "
        "torch.cuda.synchronize(); "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"冷启反向线程失败:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "OK" in proc.stdout
