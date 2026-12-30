# -*- coding: utf-8 -*-
"""MoE NVRTC v2 测试套件：
1. 纯 CPU 离线 NVRTC sm_89 编译与 ELF 0B 本地溢出门禁（严禁触发 cuInit / CUDA Context）；
2. 纯 CPU 数学等价、Autograd、边界条件、state_dict --resume 零差异与地址稳定性测试；
3. 纯 CPU 逐 lane 仿真校验 16B-XOR swizzle + ldmatrix[.trans] 与 __match_any_sync 稳定计数排序；
4. GPU 数值对账与 CUDAGraph 复放测试（默认跳过，仅当 RUN_GPU_TESTS=1 时执行，保护正式训练 GPU）。
"""
from __future__ import annotations

import ctypes
import os
import random
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.legacy.loop_omni import IsoExpMoE
from src.moe_nvrtc import (
    _CUDA_SOURCE,
    _KERNEL_NAMES,
    _choose_dw_split_k,
    _load_nvrtc_only,
    compile_moe_nvrtc_offline,
    ensure_moe_bf16_shadows,
    expert_counts_and_offsets,
    fused_moe_dispatch_swiglu_nvrtc,
    fused_moe_router_topk_nvrtc,
    fused_shared_swiglu_nvrtc,
    fused_swiglu,
    get_moe_kernel_info,
    grouped_bf16_gemm,
    grouped_swiglu_nvrtc,
    refresh_moe_bf16_shadows,
)

_SKIP_GPU = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1",
    reason="默认跳过 GPU 测试以保护正在运行的 1.5B 训练；设置 RUN_GPU_TESTS=1 后启用",
)


# ---------------------------------------------------------------------------
# 1. 纯 CPU 离线 NVRTC sm_89 编译门禁 + 静态规范审查（0 GPU / 0 cuInit）
# ---------------------------------------------------------------------------

def test_offline_nvrtc_sm89_cubin_compile_and_zero_spill():
    """纯 CPU 调 nvrtc64_*.dll 编译 sm_89 .cubin，验证 0 错误、0 告警、29/29 核齐备且全部 0B 本地溢出。"""
    res = compile_moe_nvrtc_offline(8, 9)
    assert res["sm"] == "sm_89"
    assert res["bin_kind"] == "cubin"
    assert res["bin_size"] > 0
    assert res["compile_log"] == "", f"NVRTC 存在编译告警/日志：\n{res['compile_log']}"

    kernels = res["kernels"]
    missing = [k for k in _KERNEL_NAMES if k not in kernels]
    assert not missing, f".cubin 缺失核函数：{missing}"

    for name in _KERNEL_NAMES:
        m = kernels[name]
        assert m["local_spill_bytes"] == 0, f"{name} 存在本地溢出：{m['local_spill_bytes']}B"
        assert 0 < m["regs"] <= 128, f"{name} 寄存器数异常：{m['regs']}"
        assert m["shared_bytes"] <= 49152, f"{name} 静态 SMEM 超出 48 KB：{m['shared_bytes']}B"


def test_offline_nvrtc_ptx_zero_local_and_key_instructions():
    """纯 CPU 编译 compute_89 PTX，确认零 .local 溢出声明并生成 ldmatrix[.trans]/cp.async/match.any.sync。"""
    nvrtc = _load_nvrtc_only()
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), _CUDA_SOURCE.encode("utf-8"), b"moe_v2.cu", 0, None, None)
    assert rc == 0
    try:
        opts = [b"--gpu-architecture=compute_89", b"--use_fast_math"]
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
        assert rc == 0
        sz = ctypes.c_size_t()
        assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
        buf = (ctypes.c_ubyte * sz.value)()
        assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
        ptx = bytes(buf).decode("utf-8", "replace")
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    local_decls = [ln.strip() for ln in ptx.splitlines() if ".local " in ln]
    assert not local_decls, f"PTX 存在 .local 溢出声明：{local_decls}"
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
    assert "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" in ptx
    assert "cp.async.ca.shared.global" in ptx
    assert "match.any.sync" in ptx


def test_nvrtc_source_engineering_hygiene():
    """静态检查：宏体内无 #pragma unroll，二进制接口均绑定 ctypes.c_void_p。"""
    # 1. 检查宏体内无 #pragma unroll
    lines = _CUDA_SOURCE.splitlines()
    in_macro = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#define"):
            in_macro = True
        if in_macro:
            assert "#pragma unroll" not in stripped, f"_CUDA_SOURCE 第 {idx} 行宏体内出现 #pragma unroll"
            if not stripped.endswith("\\"):
                in_macro = False

    # 2. 检查 src/moe_nvrtc.py 所有二进制缓冲绑定使用 ctypes.c_void_p 而非 c_char_p
    src_text = Path(__file__).resolve().parents[1].joinpath("src", "moe_nvrtc.py").read_text(encoding="utf-8")
    for fn_name in ("nvrtcGetCUBIN", "nvrtcGetPTX", "cuModuleLoadData"):
        m = re.search(rf"{fn_name}\.argtypes\s*=\s*\[([^\]]+)\]", src_text)
        assert m is not None, f"未找到 {fn_name}.argtypes 定义"
        assert "c_char_p" not in m.group(1), f"{fn_name}.argtypes 误用 c_char_p：{m.group(1)}"
        assert "c_void_p" in m.group(1), f"{fn_name}.argtypes 缺少 c_void_p：{m.group(1)}"


# ---------------------------------------------------------------------------
# 2. 纯 CPU 逐 lane 仿真校验（16B-XOR swizzle + ldmatrix[.trans] + 稳定计数排序）
# ---------------------------------------------------------------------------

def test_cpu_sim_swizzled_ldmatrix_nt_nn_dw_exact():
    """逐 lane 精确仿真 swz_row/swz_tr + ldmatrix[.trans] + mma.m16n8k16，验证 NT/NN/DW 奇数块位精确。"""
    def swz_row(r: int, c: int) -> int:
        return (r << 5) + ((((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7))

    def swz_tr(r: int, c: int) -> int:
        return (r << 6) + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7))

    def load_row(mat, M, K):
        sh = [0.0] * (64 * 32)
        for tid in range(128):
            r0, c0 = tid >> 2, (tid & 3) * 8
            for p in range(2):
                r = r0 + p * 32
                base = swz_row(r, c0)
                for j in range(8):
                    sh[base + j] = mat[r][c0 + j] if (r < M and c0 + j < K) else 0.0
        return sh

    def load_tr(mat, K, N):
        sh = [0.0] * (32 * 64)
        for tid in range(128):
            r0, c0 = tid >> 3, (tid & 7) * 8
            for p in range(2):
                r = r0 + p * 16
                base = swz_tr(r, c0)
                for j in range(8):
                    sh[base + j] = mat[r][c0 + j] if (r < K and c0 + j < N) else 0.0
        return sh

    def ldmatrix_x4(sh, ptrs, trans=False):
        tiles = [[[sh[ptrs[m * 8 + r] + c] for c in range(8)] for r in range(8)] for m in range(4)]
        out = []
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            regs = []
            for m in range(4):
                tm = tiles[m]
                regs.append((tm[2 * t][g], tm[2 * t + 1][g]) if trans else (tm[g][2 * t], tm[g][2 * t + 1]))
            out.append(tuple(regs))
        return out

    def mma_warp(acc, a_regs, b_regs):
        A = [[0.0] * 16 for _ in range(16)]
        B = [[0.0] * 16 for _ in range(8)]
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            a0, a1, a2, a3 = a_regs[lane]
            b0, b1 = b_regs[lane]
            A[g][2 * t], A[g][2 * t + 1] = a0
            A[g + 8][2 * t], A[g + 8][2 * t + 1] = a1
            A[g][2 * t + 8], A[g][2 * t + 9] = a2
            A[g + 8][2 * t + 8], A[g + 8][2 * t + 9] = a3
            B[g][2 * t], B[g][2 * t + 1] = b0
            B[g][2 * t + 8], B[g][2 * t + 9] = b1
        for lane in range(32):
            g, t = lane >> 2, lane & 3
            d0, d1, d2, d3 = acc[lane]
            for k in range(16):
                d0 += A[g][k] * B[2 * t][k]
                d1 += A[g][k] * B[2 * t + 1][k]
                d2 += A[g + 8][k] * B[2 * t][k]
                d3 += A[g + 8][k] * B[2 * t + 1][k]
            acc[lane] = [d0, d1, d2, d3]

    def run_mode(mode, matA, matB, M, N, K):
        shA = load_row(matA, M, K) if mode in ("NT", "NN") else load_tr(matA, K, M)
        shB = load_row(matB, N, K) if mode == "NT" else load_tr(matB, K, N)
        out = [[0.0] * 64 for _ in range(64)]
        for wid in range(4):
            wm, wn = wid >> 1, wid & 1
            acc = [[[[0.0] * 4 for _ in range(32)] for _ in range(4)] for _ in range(2)]
            for ks in range(2):
                k_off = ks * 16
                a_mi = []
                for mi in range(2):
                    mb = wm * 32 + mi * 16
                    if mode in ("NT", "NN"):
                        ptrs = [swz_row(mb + (l & 15), k_off + ((l >> 4) << 3)) for l in range(32)]
                        a_mi.append(ldmatrix_x4(shA, ptrs, trans=False))
                    else:
                        ptrs = [swz_tr(k_off + ((l >> 4) << 3) + (l & 7), mb + (((l >> 3) & 1) << 3)) for l in range(32)]
                        a_mi.append(ldmatrix_x4(shA, ptrs, trans=True))
                b_ni = [None] * 4
                for nb in range(2):
                    nb0 = wn * 32 + nb * 16
                    if mode == "NT":
                        ptrs = [swz_row(nb0 + ((l >> 4) << 3) + (l & 7), k_off + (((l >> 3) & 1) << 3)) for l in range(32)]
                        res = ldmatrix_x4(shB, ptrs, trans=False)
                    else:
                        ptrs = [swz_tr(k_off + (l & 15), nb0 + ((l >> 4) << 3)) for l in range(32)]
                        res = ldmatrix_x4(shB, ptrs, trans=True)
                    b_ni[nb * 2] = [(x[0], x[1]) for x in res]
                    b_ni[nb * 2 + 1] = [(x[2], x[3]) for x in res]
                for mi in range(2):
                    for ni in range(4):
                        mma_warp(acc[mi][ni], a_mi[mi], b_ni[ni])
            for mi in range(2):
                for ni in range(4):
                    for l in range(32):
                        g, t = l >> 2, l & 3
                        r0, c0 = wm * 32 + mi * 16 + g, wn * 32 + ni * 8 + 2 * t
                        out[r0][c0], out[r0][c0 + 1], out[r0 + 8][c0], out[r0 + 8][c0 + 1] = acc[mi][ni][l]
        return out

    rng = random.Random(7)
    M, N, K = 53, 47, 29
    A = [[rng.randint(-3, 3) * 0.5 for _ in range(K)] for _ in range(M)]
    B_nt = [[rng.randint(-3, 3) * 0.5 for _ in range(K)] for _ in range(N)]
    B_nn = [[rng.randint(-3, 3) * 0.5 for _ in range(N)] for _ in range(K)]
    dY_dw = [[rng.randint(-3, 3) * 0.5 for _ in range(M)] for _ in range(K)]
    A_dw = [[rng.randint(-3, 3) * 0.5 for _ in range(N)] for _ in range(K)]

    Y_nt = run_mode("NT", A, B_nt, M, N, K)
    Y_nn = run_mode("NN", A, B_nn, M, N, K)
    Y_dw = run_mode("DW", dY_dw, A_dw, M, N, K)
    for i in range(M):
        for j in range(N):
            assert abs(Y_nt[i][j] - sum(A[i][k] * B_nt[j][k] for k in range(K))) < 1e-9
            assert abs(Y_nn[i][j] - sum(A[i][k] * B_nn[k][j] for k in range(K))) < 1e-9
            assert abs(Y_dw[i][j] - sum(dY_dw[k][i] * A_dw[k][j] for k in range(K))) < 1e-9


def test_dw_split_k_heuristic_targets_v21_shapes():
    """验证 Split-K 启发式对 v0.2.1 Core (d_routed=128) 与 PC (d_routed=256) 精确生效。"""
    # Core v0.2.1: E=12, N=128, K=256 -> base=96 tiles on 34 SMs -> split_k=4 (384 tiles)
    assert _choose_dw_split_k(12, 128, 256, 8192, 34) == 4
    assert _choose_dw_split_k(12, 256, 128, 8192, 34) == 4
    # PC v0.2.1: E=8, N=256, K=256 -> base=128 tiles on 34 SMs -> split_k=2 (256 tiles)
    assert _choose_dw_split_k(8, 256, 256, 8192, 34) == 2
    # 小批量或高块数场景不强行 split-k
    assert _choose_dw_split_k(12, 128, 256, 64, 34) == 1
    assert _choose_dw_split_k(24, 256, 256, 8192, 34) == 1


# ---------------------------------------------------------------------------
# 3. 纯 CPU 数学等价与 Autograd 单元测试（P0-1 / P0-2 / P1-3 / P1-4 / --resume）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("is_core,unnorm_gate,has_delta", [
    (True, True, True),
    (True, True, False),
    (False, False, False),
])
def test_cpu_fused_moe_router_topk_matches_reference(is_core: bool, unnorm_gate: bool, has_delta: bool):
    torch.manual_seed(17)
    N, d = 37, 64
    E = 12 if is_core else 8
    d_in = 2 * d if is_core else d

    x = torch.randn(N, d, dtype=torch.float32) * 0.3
    delta = (torch.randn(N, d, dtype=torch.float32) * 0.3) if has_delta else None
    w = torch.randn(E, d_in, dtype=torch.float32) * 0.1
    bias = torch.randn(E, dtype=torch.float32) * 0.2
    dw_out = torch.randn(N, 2, dtype=torch.float32)

    # 被测接口
    x1 = x.clone().requires_grad_(True)
    d1 = delta.clone().requires_grad_(True) if delta is not None else None
    w1 = w.clone().requires_grad_(True)
    idx1, weights1, raw1 = fused_moe_router_topk_nvrtc(
        x1, d1, w1, bias, topk=2, unnorm_gate=unnorm_gate
    )
    assert idx1.dtype == torch.int32 and idx1.shape == (N, 2)
    assert weights1.dtype == torch.float32 and raw1.dtype == torch.float32
    (weights1 * dw_out).sum().backward()

    # IsoExpMoE 原逻辑参考
    x2 = x.clone().requires_grad_(True)
    d2 = delta.clone().requires_grad_(True) if delta is not None else None
    w2 = w.clone().requires_grad_(True)
    if is_core:
        df = torch.zeros_like(x2) if d2 is None else d2
        r_in = torch.cat([x2, df], dim=-1).float()
    else:
        r_in = x2.float()
    raw_scores = torch.sigmoid(F.linear(r_in, w2))
    sel_scores = raw_scores + bias.unsqueeze(0)
    _, idx2 = sel_scores.topk(2, dim=-1)
    raw2 = raw_scores.gather(-1, idx2)
    weights2 = raw2 if unnorm_gate else raw2 / (raw2.sum(dim=-1, keepdim=True) + 1e-6)
    (weights2 * dw_out).sum().backward()

    assert torch.equal(idx1.long(), idx2)
    assert torch.allclose(weights1, weights2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(raw1, raw2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)
    if d1 is not None and d2 is not None:
        assert torch.allclose(d1.grad, d2.grad, atol=1e-5, rtol=1e-5)


def test_cpu_router_tie_breaking_and_empty_batch():
    # 精确最小索引破平
    x = torch.zeros(4, 16, dtype=torch.float32)
    w = torch.zeros(6, 16, dtype=torch.float32)
    bias = torch.tensor([0.5, 0.5, 0.5, 0.1, 0.5, 0.0], dtype=torch.float32)
    idx, weights, _ = fused_moe_router_topk_nvrtc(x, None, w, bias, topk=2, unnorm_gate=True)
    assert torch.equal(idx, torch.tensor([[0, 1]] * 4, dtype=torch.int32))
    assert torch.allclose(weights, torch.full((4, 2), 0.5))

    # 空批次 N=0
    x0 = torch.empty(0, 16, dtype=torch.float32, requires_grad=True)
    w0 = torch.randn(6, 16, dtype=torch.float32, requires_grad=True)
    idx0, w0_out, r0_out = fused_moe_router_topk_nvrtc(x0, None, w0, bias, topk=2, unnorm_gate=False)
    assert idx0.shape == (0, 2) and w0_out.shape == (0, 2) and r0_out.shape == (0, 2)
    w0_out.sum().backward()
    assert w0.grad is not None and torch.equal(w0.grad, torch.zeros_like(w0))


@pytest.mark.parametrize("topk", [1, 2, 3])
@pytest.mark.parametrize("with_shared", [False, True])
def test_cpu_fused_moe_dispatch_swiglu_matches_reference(topk: int, with_shared: bool):
    torch.manual_seed(31)
    N, d, E, d_r = 29, 32, 12, 16
    x = torch.randn(N, d, dtype=torch.float32) * 0.25
    # 故意制造空专家（仅选入 {1, 3, 5, 7, 11}）
    choices = torch.tensor([1, 3, 5, 7, 11], dtype=torch.long)
    topk_idx = torch.stack([choices[torch.randperm(len(choices))[:topk]] for _ in range(N)], dim=0)
    weights = F.softmax(torch.randn(N, topk, dtype=torch.float32), dim=-1)
    wg = torch.randn(E, d_r, d, dtype=torch.float32) * 0.1
    wu = torch.randn(E, d_r, d, dtype=torch.float32) * 0.1
    wd = torch.randn(E, d, d_r, dtype=torch.float32) * 0.1
    y_sh = (torch.randn(N, d, dtype=torch.float32) * 0.25) if with_shared else None
    dy = torch.randn(N, d, dtype=torch.float32) * 0.25

    step_c = torch.zeros(E, dtype=torch.long)
    win_c = torch.zeros(E, dtype=torch.long)

    x1 = x.clone().requires_grad_(True)
    w1 = weights.clone().requires_grad_(True)
    wg1, wu1, wd1 = [t.clone().requires_grad_(True) for t in (wg, wu, wd)]
    ys1 = y_sh.clone().requires_grad_(True) if y_sh is not None else None
    y1 = fused_moe_dispatch_swiglu_nvrtc(
        x1, topk_idx.to(torch.int32), w1, wg1, wu1, wd1, E,
        y_shared=ys1, step_counts=step_c, window_counts=win_c, record_stats=True,
    )
    y1.backward(dy)

    # 验证计数累加
    exp_cnt, _ = expert_counts_and_offsets(topk_idx.reshape(-1), E)
    assert torch.equal(step_c, exp_cnt)
    assert torch.equal(win_c, exp_cnt)

    # no_grad 下 record_stats=True 不得累加
    with torch.no_grad():
        _ = fused_moe_dispatch_swiglu_nvrtc(
            x, topk_idx.to(torch.int32), weights, wg, wu, wd, E,
            step_counts=step_c, window_counts=win_c, record_stats=True,
        )
    assert torch.equal(step_c, exp_cnt)

    # 手工参考实现
    x2 = x.clone().requires_grad_(True)
    w2 = weights.clone().requires_grad_(True)
    wg2, wu2, wd2 = [t.clone().requires_grad_(True) for t in (wg, wu, wd)]
    ys2 = y_sh.clone().requires_grad_(True) if y_sh is not None else None
    y_ref = torch.zeros_like(x2)
    for n in range(N):
        acc = torch.zeros(d, dtype=torch.float32)
        for s in range(topk):
            e = int(topk_idx[n, s].item())
            g = F.linear(x2[n], wg2[e])
            u = F.linear(x2[n], wu2[e])
            o = F.linear(F.silu(g) * u, wd2[e])
            acc = acc + w2[n, s] * o
        y_ref[n] = acc
    if ys2 is not None:
        y_ref = y_ref + ys2
    y_ref.backward(dy)

    assert torch.allclose(y1, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(wg1.grad, wg2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(wu1.grad, wu2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(wd1.grad, wd2.grad, atol=1e-5, rtol=1e-5)
    if ys1 is not None and ys2 is not None:
        assert torch.allclose(ys1.grad, ys2.grad, atol=1e-6, rtol=1e-6)
    for e in range(E):
        if int(exp_cnt[e].item()) == 0:
            assert torch.equal(wg1.grad[e], torch.zeros_like(wg1.grad[e]))
            assert torch.equal(wu1.grad[e], torch.zeros_like(wu1.grad[e]))
            assert torch.equal(wd1.grad[e], torch.zeros_like(wd1.grad[e]))


def test_cpu_fused_moe_dispatch_empty_batch():
    E, d, d_r = 12, 32, 16
    x0 = torch.empty(0, d, dtype=torch.float32, requires_grad=True)
    idx0 = torch.empty(0, 2, dtype=torch.int32)
    w0 = torch.empty(0, 2, dtype=torch.float32, requires_grad=True)
    wg = torch.randn(E, d_r, d, dtype=torch.float32, requires_grad=True)
    wu = torch.randn(E, d_r, d, dtype=torch.float32, requires_grad=True)
    wd = torch.randn(E, d, d_r, dtype=torch.float32, requires_grad=True)
    y0 = fused_moe_dispatch_swiglu_nvrtc(x0, idx0, w0, wg, wu, wd, E)
    assert y0.shape == (0, d)
    y0.sum().backward()
    assert wg.grad is not None and torch.equal(wg.grad, torch.zeros_like(wg))
    assert wu.grad is not None and torch.equal(wu.grad, torch.zeros_like(wu))
    assert wd.grad is not None and torch.equal(wd.grad, torch.zeros_like(wd))


def test_cpu_fused_shared_swiglu_and_bf16_shadows_resume_compat():
    """验证 fused_shared_swiglu_nvrtc、refresh_moe_bf16_shadows 与 IsoExpMoE 全链路及 --resume state_dict 零变更。"""
    torch.manual_seed(55)
    for is_core, d_s, n_r, d_r, unnorm in [
        (True, 512, 12, 128, True),
        (False, 256, 8, 256, False),
    ]:
        moe = IsoExpMoE(
            d_model=256,
            n_shared=1,
            d_shared=d_s,
            n_routed=n_r,
            d_routed=d_r,
            topk=2,
            is_core=is_core,
            bias_lr=0.002,
            unnorm_gate=unnorm,
        )
        with torch.no_grad():
            for p in moe.parameters():
                p.normal_(0.0, 0.04)
            moe.expert_bias.uniform_(-0.2, 0.2)

        # 1. 记录刷新前 state_dict 键集合与快照
        sd_before = {k: v.clone() for k, v in moe.state_dict().items()}
        assert refresh_moe_bf16_shadows(moe) == 1

        # 2. 验证 persistent=False：state_dict 键/形/值 100% 零差异（--resume 严格兼容！）
        sd_after = moe.state_dict()
        assert list(sd_after.keys()) == list(sd_before.keys())
        for k in sd_before:
            assert torch.equal(sd_after[k], sd_before[k])

        # 3. 验证所有 5 个 BF16 影子缓冲就位且二次原地刷新地址不变（CUDAGraph 兼容！）
        for bname in ("_w_gate_bf16", "_w_up_bf16", "_w_down_bf16", "_w_s_gu_bf16", "_w_s_down_bf16"):
            buf = getattr(moe, bname)
            assert buf.dtype == torch.bfloat16
        ptrs_before = {
            bname: getattr(moe, bname).data_ptr()
            for bname in ("_w_gate_bf16", "_w_up_bf16", "_w_down_bf16", "_w_s_gu_bf16", "_w_s_down_bf16")
        }
        # 模拟 optimizer.step() 原地更新权重后刷新
        with torch.no_grad():
            moe.w_gate.add_(0.01)
            moe.w_s_gate.weight.add_(0.01)
        assert ensure_moe_bf16_shadows(moe) is True
        assert torch.equal(moe._w_gate_bf16, moe.w_gate.to(torch.bfloat16))
        assert torch.equal(moe._w_s_gu_bf16[:d_s], moe.w_s_gate.weight.to(torch.bfloat16))
        assert torch.equal(moe._w_s_gu_bf16[d_s:], moe.w_s_up.weight.to(torch.bfloat16))
        assert refresh_moe_bf16_shadows(moe) == 1
        for bname, p0 in ptrs_before.items():
            assert getattr(moe, bname).data_ptr() == p0, f"{bname} 刷新后地址变动，破坏 CUDAGraph！"

        # 4. 端到端全链路等价校验：新 v2 三件套 vs 原 IsoExpMoE.forward
        B, T, d = 2, 7, 256
        x = torch.randn(B, T, d, dtype=torch.float32) * 0.2
        dh = (torch.randn(B, T, d, dtype=torch.float32) * 0.2) if is_core else None
        dy = torch.randn(B, T, d, dtype=torch.float32) * 0.2

        moe.zero_grad(set_to_none=True)
        moe._step_counts.zero_()
        moe._window_counts.zero_()
        x_ref = x.clone().requires_grad_(True)
        dh_ref = dh.clone().requires_grad_(True) if dh is not None else None
        y_ref = moe(x_ref, delta_h_feat=dh_ref, record_stats=True)
        y_ref.backward(dy)
        grads_ref = {n: p.grad.clone() for n, p in moe.named_parameters() if p.grad is not None}
        step_ref = moe._step_counts.clone()

        moe.zero_grad(set_to_none=True)
        moe._step_counts.zero_()
        moe._window_counts.zero_()
        x_v2 = x.clone().requires_grad_(True)
        dh_v2 = dh.clone().requires_grad_(True) if dh is not None else None
        x_flat = x_v2.reshape(B * T, d)
        dh_flat = dh_v2.reshape(B * T, d) if dh_v2 is not None else None
        topk_idx, weights, _ = fused_moe_router_topk_nvrtc(
            x_flat, dh_flat, moe.router.weight, moe.expert_bias, topk=moe.topk, unnorm_gate=moe.unnorm_gate
        )
        y_sh = fused_shared_swiglu_nvrtc(
            x_flat, moe.w_s_gate.weight, moe.w_s_up.weight, moe.w_s_down.weight,
            w_gu_bf16=moe._w_s_gu_bf16, w_down_bf16=moe._w_s_down_bf16,
        )
        y_v2 = fused_moe_dispatch_swiglu_nvrtc(
            x_flat, topk_idx, weights, moe.w_gate, moe.w_up, moe.w_down, moe.n_routed,
            y_shared=y_sh,
            w_gate_bf16=moe._w_gate_bf16, w_up_bf16=moe._w_up_bf16, w_down_bf16=moe._w_down_bf16,
            step_counts=moe._step_counts, window_counts=moe._window_counts, record_stats=True,
        ).reshape(B, T, d)
        y_v2.backward(dy)

        assert torch.equal(moe._step_counts, step_ref)
        assert torch.allclose(y_v2, y_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_v2.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        if dh_v2 is not None and dh_ref is not None:
            assert torch.allclose(dh_v2.grad, dh_ref.grad, atol=1e-5, rtol=1e-5)
        for n, p in moe.named_parameters():
            assert p.grad is not None and torch.allclose(p.grad, grads_ref[n], atol=1e-5, rtol=1e-5), n


def test_cpu_bf16_shadows_cudagraph_capture_guard(monkeypatch):
    """纯 CPU 校验 CUDAGraph 捕获期门禁：未就绪或形状/dtype 不匹配绝不注册新缓冲；已就绪且命中 _version 走零开销快路径。"""
    import src.moe_nvrtc as moe_nvrtc_mod

    moe = IsoExpMoE(
        d_model=64, n_shared=1, d_shared=128, n_routed=6, d_routed=32,
        topk=2, is_core=True, bias_lr=0.002, unnorm_gate=True,
    )
    shadow_names = ("_w_gate_bf16", "_w_up_bf16", "_w_down_bf16", "_w_s_gu_bf16", "_w_s_down_bf16")

    # 1) 捕获期内首次触发（缓冲尚未就绪）：必须返回 False / 0 且绝不注册任何新 buffer
    monkeypatch.setattr(moe_nvrtc_mod, "_is_cuda_capturing", lambda _dev: True)
    assert ensure_moe_bf16_shadows(moe) is False
    assert refresh_moe_bf16_shadows(moe) == 0
    for bname in shadow_names:
        assert not hasattr(moe, bname), f"捕获期意外注册了 {bname}"

    # 2) 捕获期内遇到形状/dtype 不匹配的旧缓冲：必须返回 False 且不替换分配
    bad_buf = torch.zeros((1,), dtype=torch.float32)
    moe.register_buffer("_w_gate_bf16", bad_buf, persistent=False)
    bad_ptr = bad_buf.data_ptr()
    assert ensure_moe_bf16_shadows(moe) is False
    assert moe._w_gate_bf16.data_ptr() == bad_ptr
    assert not hasattr(moe, "_w_up_bf16")

    # 3) 图外正常预热就绪后，再进入捕获期：_version 命中必须走零开销快路径返回 True 且地址不变
    monkeypatch.setattr(moe_nvrtc_mod, "_is_cuda_capturing", lambda _dev: False)
    assert refresh_moe_bf16_shadows(moe) == 1
    ptrs = {bname: getattr(moe, bname).data_ptr() for bname in shadow_names}

    monkeypatch.setattr(moe_nvrtc_mod, "_is_cuda_capturing", lambda _dev: True)
    assert ensure_moe_bf16_shadows(moe) is True
    for bname, p0 in ptrs.items():
        assert getattr(moe, bname).data_ptr() == p0

    # 4) 捕获期内若已有就绪缓冲且权重 _version 变化：仅原地 copy_ 绝不重新分配
    with torch.no_grad():
        moe.w_gate.add_(0.25)
    assert ensure_moe_bf16_shadows(moe) is True
    for bname, p0 in ptrs.items():
        assert getattr(moe, bname).data_ptr() == p0
    assert torch.equal(moe._w_gate_bf16, moe.w_gate.to(torch.bfloat16))


# ---------------------------------------------------------------------------
# 4. GPU 数值对账与 CUDAGraph 测试（默认跳过，RUN_GPU_TESTS=1 启用）
# ---------------------------------------------------------------------------

@_SKIP_GPU
def test_gpu_zero_spill_all_v2_kernels():
    info = get_moe_kernel_info()
    assert info["available"] is True
    for name in _KERNEL_NAMES:
        assert info["kernels"][name]["local_spill_bytes"] == 0, f"{name} spill != 0"


@_SKIP_GPU
@pytest.mark.parametrize("is_core,E,d_r,d_s,unnorm", [
    (True, 12, 128, 512, True),
    (False, 8, 256, 256, False),
])
def test_gpu_v2_end_to_end_matches_isoexp_moe(is_core: bool, E: int, d_r: int, d_s: int, unnorm: bool):
    device = torch.device("cuda")
    torch.manual_seed(2026)
    B, T, d = 4, 1024, 256
    N = B * T
    moe = IsoExpMoE(
        d_model=d, n_shared=1, d_shared=d_s, n_routed=E, d_routed=d_r,
        topk=2, is_core=is_core, bias_lr=0.002, unnorm_gate=unnorm,
    ).to(device)
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(0.0, 0.03)
        moe.expert_bias.uniform_(-0.2, 0.2)
    refresh_moe_bf16_shadows(moe)

    x = (torch.randn(B, T, d, device=device, dtype=torch.bfloat16) * 0.25).detach()
    dh = (torch.randn(B, T, d, device=device, dtype=torch.bfloat16) * 0.25).detach() if is_core else None
    dy = torch.randn(B, T, d, device=device, dtype=torch.bfloat16) * 0.25

    moe.zero_grad(set_to_none=True)
    x_ref = x.clone().requires_grad_(True)
    dh_ref = dh.clone().requires_grad_(True) if dh is not None else None
    y_ref = moe(x_ref, delta_h_feat=dh_ref, record_stats=True)
    y_ref.backward(dy)
    grads_ref = {n: p.grad.clone() for n, p in moe.named_parameters() if p.grad is not None}

    moe.zero_grad(set_to_none=True)
    x_v2 = x.clone().requires_grad_(True)
    dh_v2 = dh.clone().requires_grad_(True) if dh is not None else None
    xf = x_v2.reshape(N, d)
    df = dh_v2.reshape(N, d) if dh_v2 is not None else None
    topk_idx, weights, _ = fused_moe_router_topk_nvrtc(
        xf, df, moe.router.weight, moe.expert_bias, topk=2, unnorm_gate=unnorm
    )
    y_sh = fused_shared_swiglu_nvrtc(
        xf, moe.w_s_gate.weight, moe.w_s_up.weight, moe.w_s_down.weight,
        w_gu_bf16=moe._w_s_gu_bf16, w_down_bf16=moe._w_s_down_bf16,
    )
    y_v2 = fused_moe_dispatch_swiglu_nvrtc(
        xf, topk_idx, weights, moe.w_gate, moe.w_up, moe.w_down, E,
        y_shared=y_sh,
        w_gate_bf16=moe._w_gate_bf16, w_up_bf16=moe._w_up_bf16, w_down_bf16=moe._w_down_bf16,
        step_counts=moe._step_counts, window_counts=moe._window_counts, record_stats=True,
    ).reshape(B, T, d)
    y_v2.backward(dy)

    assert torch.allclose(y_v2.float(), y_ref.float(), atol=3e-2, rtol=3e-2)
    assert torch.allclose(x_v2.grad.float(), x_ref.grad.float(), atol=3e-2, rtol=3e-2)
    if dh_v2 is not None and dh_ref is not None:
        assert torch.allclose(dh_v2.grad.float(), dh_ref.grad.float(), atol=2e-2, rtol=2e-2)
    for n, p in moe.named_parameters():
        assert torch.allclose(p.grad.float(), grads_ref[n].float(), atol=6e-2, rtol=4e-2), n


@_SKIP_GPU
def test_gpu_v2_cudagraph_capture_and_dynamic_replay():
    device = torch.device("cuda")
    torch.manual_seed(777)
    N, d, E, d_r, d_s = 1024, 256, 12, 128, 512
    moe = IsoExpMoE(
        d_model=d, n_shared=1, d_shared=d_s, n_routed=E, d_routed=d_r,
        topk=2, is_core=True, bias_lr=0.002, unnorm_gate=True,
    ).to(device)
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(0.0, 0.03)
    refresh_moe_bf16_shadows(moe)

    s_x = (torch.randn(N, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    s_dh = (torch.randn(N, d, device=device, dtype=torch.bfloat16) * 0.25).requires_grad_(True)
    s_dy = torch.randn(N, d, device=device, dtype=torch.bfloat16) * 0.25

    def _step():
        for p in [s_x, s_dh, *moe.parameters()]:
            if p.grad is not None:
                p.grad.zero_()
        idx, w, _ = fused_moe_router_topk_nvrtc(s_x, s_dh, moe.router.weight, moe.expert_bias, topk=2, unnorm_gate=True)
        ys = fused_shared_swiglu_nvrtc(
            s_x, moe.w_s_gate.weight, moe.w_s_up.weight, moe.w_s_down.weight,
            w_gu_bf16=moe._w_s_gu_bf16, w_down_bf16=moe._w_s_down_bf16,
        )
        y = fused_moe_dispatch_swiglu_nvrtc(
            s_x, idx, w, moe.w_gate, moe.w_up, moe.w_down, E,
            y_shared=ys, w_gate_bf16=moe._w_gate_bf16, w_up_bf16=moe._w_up_bf16, w_down_bf16=moe._w_down_bf16,
            step_counts=moe._step_counts, window_counts=moe._window_counts, record_stats=True,
        )
        y.backward(s_dy)
        return y

    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            out_w = _step()
            del out_w
    torch.cuda.current_stream(device).wait_stream(side)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=side):
        y_cap = _step()

    for _ in range(2):
        s_x.detach().normal_(0.0, 0.25)
        s_dh.detach().normal_(0.0, 0.25)
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(y_cap).all()
