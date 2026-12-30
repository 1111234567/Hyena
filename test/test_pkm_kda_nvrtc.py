# -*- coding: utf-8 -*-
"""DynPKM 与 KDA NVRTC 融合核测试：纯 CPU 数学参考等价、纯 CPU 离线 sm_89 NVRTC 编译门禁、以及受保护的 GPU 对账测试。

注意：默认运行不调用任何 `torch.cuda.*` 或 `cuInit`，安全兼容训练期只读验证；
GPU 测试严格受 `RUN_GPU_TESTS=1` 环境变量门禁保护。
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.legacy.kda_nvrtc import (
    compile_kda_cuda_offline,
    kda_out_gate_nvrtc,
    kda_prep_qkvab_nvrtc,
    kda_recurrence,
)
from src.layers_common import DynPKM
from src.legacy.loop_omni import KDAAttention, LoopOmniConfig
from src.pkm_nvrtc import (
    _PKM_FUNC_NAMES,
    compile_pkm_cuda_offline,
    pkm_center_l2norm_nvrtc,
    pkm_gather_swiglu_nvrtc,
    pkm_outnorm_gate_res_nvrtc,
    pkm_prep_input_nvrtc,
    pkm_route_2level_nvrtc,
)

_SKIP_GPU = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1",
    reason="默认跳过 GPU 测试（训练期保护）；仅在显式设置 RUN_GPU_TESTS=1 时运行",
)

_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. 纯 CPU 数学参考等价单测（覆盖 5 个 PKM 融合原语 + 完整 DynPKM + KDA 前/后融合）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("has_dh", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pkm_prep_input_cpu_matches_reference(has_dh: bool, dtype: torch.dtype):
    torch.manual_seed(11)
    N, D = 19, 64
    h0 = torch.randn(N, D, dtype=dtype)
    dh0 = torch.randn(N, D, dtype=dtype) if has_dh else None
    w0 = torch.randn(1, 2 * D, dtype=torch.float32) * 0.1
    b0 = torch.randn(1, dtype=torch.float32) * 0.1

    h1 = h0.clone().requires_grad_(True)
    dh1 = dh0.clone().requires_grad_(True) if has_dh else None
    w1 = w0.clone().requires_grad_(True)
    b1 = b0.clone().requires_grad_(True)
    r_out, g_out = pkm_prep_input_nvrtc(h1, dh1, w1, b1)

    h2 = h0.clone().requires_grad_(True)
    dh2 = dh0.clone().requires_grad_(True) if has_dh else None
    w2 = w0.clone().requires_grad_(True)
    b2 = b0.clone().requires_grad_(True)
    h_norm_f = F.rms_norm(h2.float(), (D,))
    delta_f = torch.zeros_like(h_norm_f) if not has_dh else dh2.float()
    r_in_f = torch.cat([h_norm_f, delta_f], dim=-1)
    r_ref = r_in_f.to(dtype=dtype)
    g_ref = torch.sigmoid(F.linear(r_in_f, w2, b2))

    assert torch.allclose(r_out.float(), r_ref.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(g_out, g_ref, atol=1e-6, rtol=1e-6)

    gr = torch.randn_like(r_out)
    gg = torch.randn_like(g_out)
    ((r_out * gr).sum() + (g_out * gg).sum()).backward()
    ((r_ref * gr).sum() + (g_ref * gg).sum()).backward()

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(h1.grad.float(), h2.grad.float(), atol=tol, rtol=tol)
    assert torch.allclose(w1.grad, w2.grad, atol=tol, rtol=tol)
    assert torch.allclose(b1.grad, b2.grad, atol=tol, rtol=tol)
    if has_dh:
        assert torch.allclose(dh1.grad.float(), dh2.grad.float(), atol=tol, rtol=tol)


def test_pkm_center_l2norm_cpu_matches_reference_and_zero_clamp():
    torch.manual_seed(22)
    N, H, Dk = 17, 2, 64
    q0 = torch.randn(N, H * 2 * Dk, dtype=torch.float32)
    q_mean = torch.randn(H, 2, Dk, dtype=torch.float32) * 0.2
    # 令第 0 个 token 严格等于 q_mean，测试 eps 钳位分支
    q0[0] = q_mean.reshape(-1)

    step_sum1 = torch.zeros_like(q_mean)
    step_cnt1 = torch.zeros(1, dtype=torch.float32)
    q1_in = q0.clone().requires_grad_(True)
    out1, out2 = pkm_center_l2norm_nvrtc(
        q1_in, q_mean, step_q_sum=step_sum1, step_q_cnt=step_cnt1, record_stats=True,
    )

    q2_in = q0.clone().requires_grad_(True)
    qf = q2_in.float().view(N, H, 2, Dk)
    qc = qf - q_mean.unsqueeze(0)
    ref1 = F.normalize(qc[:, :, 0, :], dim=-1, eps=1e-6).transpose(0, 1)
    ref2 = F.normalize(qc[:, :, 1, :], dim=-1, eps=1e-6).transpose(0, 1)

    assert torch.allclose(out1, ref1, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out2, ref2, atol=1e-6, rtol=1e-6)
    assert torch.allclose(step_sum1, qf.detach().mean(dim=0), atol=1e-6, rtol=1e-6)
    assert torch.equal(step_cnt1, torch.ones(1, dtype=torch.float32))

    g1, g2 = torch.randn_like(out1), torch.randn_like(out2)
    ((out1 * g1).sum() + (out2 * g2).sum()).backward()
    ((ref1 * g1).sum() + (ref2 * g2).sum()).backward()
    assert torch.allclose(q1_in.grad, q2_in.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ls_init", [math.log(4.0), -0.5, math.log(20.0)])
def test_pkm_route_2level_cpu_matches_reference(ls_init: float):
    torch.manual_seed(33)
    H, N, K = 2, 23, 32
    s1_0 = torch.randn(H, N, K, dtype=torch.float32)
    s2_0 = torch.randn(H, N, K, dtype=torch.float32)
    ls_0 = torch.tensor(ls_init, dtype=torch.float32)
    b1 = torch.randn(H, K) * 0.2
    b2 = torch.randn(H, K) * 0.2
    sb = torch.randn(K * K) * 0.1

    sk1 = torch.zeros(H * K, dtype=torch.float32)
    sk2 = torch.zeros(H * K, dtype=torch.float32)
    ss = torch.zeros(K * K, dtype=torch.float32)
    ws = torch.zeros(K * K, dtype=torch.long)

    s1_a = s1_0.clone().requires_grad_(True)
    s2_a = s2_0.clone().requires_grad_(True)
    ls_a = ls_0.clone().requires_grad_(True)
    idx_a, w_a = pkm_route_2level_nvrtc(
        s1_a, s2_a, ls_a, b1, b2, sb,
        step_k1=sk1, step_k2=sk2, step_slot=ss, win_slot=ws,
        record_stats=True, cand_m=4, topk=8,
    )

    # 对照 loop_omni.py:928-965 原始公式
    s1_b = s1_0.clone().requires_grad_(True)
    s2_b = s2_0.clone().requires_grad_(True)
    ls_b = ls_0.clone().requires_grad_(True)
    scale = ls_b.clamp(0.0, math.log(12.0)).exp()
    a1 = torch.sigmoid(s1_b.transpose(0, 1) * scale)
    a2 = torch.sigmoid(s2_b.transpose(0, 1) * scale)
    _, i1 = torch.topk(a1 + b1.unsqueeze(0), 4, dim=-1, sorted=False)
    _, i2 = torch.topk(a2 + b2.unsqueeze(0), 4, dim=-1, sorted=False)
    u1, u2 = a1.gather(-1, i1), a2.gather(-1, i2)
    u_cand = (u1.unsqueeze(-1) * u2.unsqueeze(-2)).reshape(N, H, 16)
    c_idx = (i1.unsqueeze(-1) * K + i2.unsqueeze(-2)).reshape(N, H, 16)
    _, sel_c = torch.topk(u_cand + sb[c_idx], 4, dim=-1, sorted=False)
    idx_b = c_idx.gather(-1, sel_c).reshape(N, 8)
    top_u = u_cand.gather(-1, sel_c).reshape(N, 8)
    w_b = top_u / (top_u.sum(dim=-1, keepdim=True) + 1e-6)

    assert torch.equal(idx_a, idx_b)
    assert torch.allclose(w_a, w_b, atol=1e-6, rtol=1e-6)
    assert int(ss.sum().item()) == N * 8
    assert int(ws.sum().item()) == N * 8
    assert int(sk1.sum().item()) == N * 8
    assert int(sk2.sum().item()) == N * 8

    gw = torch.randn_like(w_a)
    (w_a * gw).sum().backward()
    (w_b * gw).sum().backward()
    assert torch.allclose(s1_a.grad, s1_b.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(s2_a.grad, s2_b.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(ls_a.grad, ls_b.grad, atol=1e-5, rtol=1e-5)


def test_pkm_gather_swiglu_and_outnorm_cpu_matches_reference():
    torch.manual_seed(44)
    N, M, V, K_top, D = 15, 128, 48, 8, 64
    vw0 = torch.randn(M, V, dtype=torch.float32) * 0.1
    idx = torch.randint(0, M, (N, K_top), dtype=torch.long)
    aw0 = F.softmax(torch.randn(N, K_top), dim=-1)
    vg0 = torch.randn(N, V, dtype=torch.float32)

    vw1, aw1, vg1 = vw0.clone().requires_grad_(True), aw0.clone().requires_grad_(True), vg0.clone().requires_grad_(True)
    y1 = pkm_gather_swiglu_nvrtc(vw1, idx, aw1, vg1)

    vw2, aw2, vg2 = vw0.clone().requires_grad_(True), aw0.clone().requires_grad_(True), vg0.clone().requires_grad_(True)
    y2 = F.silu(vg2) * torch.einsum("nk,nkd->nd", aw2, F.embedding(idx, vw2))

    assert torch.allclose(y1, y2, atol=1e-6, rtol=1e-6)
    gy = torch.randn_like(y1)
    (y1 * gy).sum().backward()
    (y2 * gy).sum().backward()
    assert torch.allclose(vw1.grad, vw2.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(aw1.grad, aw2.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(vg1.grad, vg2.grad, atol=1e-6, rtol=1e-6)

    # pkm_outnorm_gate_res
    vo0 = torch.randn(N, D)
    wn0 = torch.randn(D) * 0.05
    h0 = torch.randn(N, D)
    g0 = torch.sigmoid(torch.randn(N, 1))
    init_s = 0.072

    vo1, wn1, h1, g1 = [t.clone().requires_grad_(True) for t in (vo0, wn0, h0, g0)]
    o1 = pkm_outnorm_gate_res_nvrtc(vo1, wn1, h1, g1, init_scale=init_s, eps=1e-6)

    vo2, wn2, h2, g2 = [t.clone().requires_grad_(True) for t in (vo0, wn0, h0, g0)]
    rstd = torch.rsqrt(vo2.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    o2 = h2 + g2 * (vo2 * rstd * (init_s + wn2))

    assert torch.allclose(o1, o2, atol=1e-6, rtol=1e-6)
    go = torch.randn_like(o1)
    (o1 * go).sum().backward()
    (o2 * go).sum().backward()
    for a, b in [(vo1.grad, vo2.grad), (wn1.grad, wn2.grad), (h1.grad, h2.grad), (g1.grad, g2.grad)]:
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("stage", ["prelude", "core"])
def test_pkm_full_chain_cpu_matches_dynpkm_module(stage: str):
    """用真实 DynPKM 模块在 CPU 上端到端对账 5 个融合原语串联的前向、全参数梯度与统计缓冲。"""
    torch.manual_seed(55)
    B, T, d = 2, 7, 64
    pkm_ref = DynPKM(d, k_grid=16, key_dim=32, val_dim=48, topk=8, n_heads=2, init_scale=0.1)
    with torch.no_grad():
        for p in pkm_ref.parameters():
            p.normal_(0.0, 0.05)
        pkm_ref.log_scale.fill_(math.log(4.0))
        pkm_ref.bias1.uniform_(-0.2, 0.2)
        pkm_ref.bias2.uniform_(-0.2, 0.2)
        pkm_ref.slot_bias.uniform_(-0.1, 0.1)
        pkm_ref.q_mean_pre.uniform_(-0.05, 0.05)
        pkm_ref.q_mean_core.uniform_(-0.05, 0.05)

    pkm_fused = DynPKM(d, k_grid=16, key_dim=32, val_dim=48, topk=8, n_heads=2, init_scale=0.1)
    pkm_fused.load_state_dict(pkm_ref.state_dict())

    h0 = torch.randn(B, T, d, dtype=torch.float32)
    dh0 = None if stage == "prelude" else torch.randn(B, T, d, dtype=torch.float32)

    h_ref = h0.clone().requires_grad_(True)
    dh_ref = None if dh0 is None else dh0.clone().requires_grad_(True)
    out_ref = pkm_ref(h_ref, delta_h_feat=dh_ref, stage=stage, record_stats=True)

    # 按 Wave 2 接线方式串联 5 个融合原语
    h_f = h0.clone().requires_grad_(True)
    dh_f = None if dh0 is None else dh0.clone().requires_grad_(True)
    N = B * T
    h_flat = h_f.reshape(N, d)
    dh_flat = None if dh_f is None else dh_f.reshape(N, d)
    r_in, g = pkm_prep_input_nvrtc(h_flat, dh_flat, pkm_fused.read_gate.weight, pkm_fused.read_gate.bias)
    q = pkm_fused.q_proj(r_in)
    q_mean = pkm_fused.q_mean_pre if stage == "prelude" else pkm_fused.q_mean_core
    q_sum = pkm_fused._step_q_pre_sum if stage == "prelude" else pkm_fused._step_q_core_sum
    q_cnt = pkm_fused._step_q_pre_cnt if stage == "prelude" else pkm_fused._step_q_core_cnt
    q1, q2 = pkm_center_l2norm_nvrtc(q, q_mean, step_q_sum=q_sum, step_q_cnt=q_cnt, record_stats=True)
    k1 = F.normalize(pkm_fused.k1.float(), dim=-1, eps=1e-6)
    k2 = F.normalize(pkm_fused.k2.float(), dim=-1, eps=1e-6)
    s1_raw = torch.bmm(q1, k1.transpose(1, 2))
    s2_raw = torch.bmm(q2, k2.transpose(1, 2))
    top_idx, attn_w = pkm_route_2level_nvrtc(
        s1_raw, s2_raw, pkm_fused.log_scale, pkm_fused.bias1, pkm_fused.bias2, pkm_fused.slot_bias,
        step_k1=pkm_fused._step_k1_counts, step_k2=pkm_fused._step_k2_counts,
        step_slot=pkm_fused._step_slot_counts, win_slot=pkm_fused._window_slot_counts,
        record_stats=True, cand_m=pkm_fused.cand_m, topk=pkm_fused.topk,
    )
    mem_act = pkm_gather_swiglu_nvrtc(pkm_fused.values.weight, top_idx, attn_w, pkm_fused.v_gate(r_in[:, :d]))
    out_f = pkm_outnorm_gate_res_nvrtc(
        pkm_fused.v_out(mem_act), pkm_fused.out_norm.weight, h_flat, g,
        init_scale=pkm_fused.out_norm.init_scale, eps=pkm_fused.out_norm.eps,
    ).reshape(B, T, d)

    assert torch.allclose(out_f, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(pkm_fused._step_k1_counts, pkm_ref._step_k1_counts)
    assert torch.allclose(pkm_fused._step_k2_counts, pkm_ref._step_k2_counts)
    assert torch.allclose(pkm_fused._step_slot_counts, pkm_ref._step_slot_counts)
    assert torch.equal(pkm_fused._window_slot_counts, pkm_ref._window_slot_counts)
    assert torch.allclose(q_sum, pkm_ref._step_q_pre_sum if stage == "prelude" else pkm_ref._step_q_core_sum, atol=1e-6)
    assert torch.equal(q_cnt, pkm_ref._step_q_pre_cnt if stage == "prelude" else pkm_ref._step_q_core_cnt)

    g_out = torch.randn_like(out_ref)
    (out_ref * g_out).sum().backward()
    (out_f * g_out).sum().backward()
    assert torch.allclose(h_f.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if dh0 is not None:
        assert torch.allclose(dh_f.grad, dh_ref.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(pkm_fused.named_parameters(), pkm_ref.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"{n1} 梯度不一致"


def test_kda_prep_and_out_gate_cpu_matches_reference():
    torch.manual_seed(66)
    B, T, H, dh = 2, 11, 4, 64
    D = H * dh
    q0 = torch.randn(B, T, D)
    k0 = torch.randn(B, T, D)
    v0 = torch.randn(B, T, D)
    a0 = torch.randn(B, T, D)
    ab0 = torch.linspace(1.0, 5.0, dh).repeat(H)
    bl0 = torch.randn(B, T, H)
    gl0 = torch.randn(B, T, D)
    reset = torch.zeros(B, T, dtype=torch.bool)
    reset[0, 5] = True

    # 融合原语路径
    q1, k1, v1, a1, ab1, bl1, gl1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, ab0, bl0, gl0)]
    qf1, kf1, vf1, al1, bt1 = kda_prep_qkvab_nvrtc(q1, k1, v1, a1, ab1, bl1, n_head=H, head_dim=dh)
    rec1, _ = kda_recurrence(qf1, kf1, vf1, al1, bt1, reset_mask=reset, deterministic=False)
    out1 = kda_out_gate_nvrtc(rec1, gl1)

    # 对照 loop_omni.py:360-382 原始公式
    q2, k2, v2, a2, ab2, bl2, gl2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, ab0, bl0, gl0)]
    qf2 = F.normalize(q2.view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
    kf2 = F.normalize(k2.view(B, T, H, dh).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6)
    vf2 = v2.view(B, T, H, dh).transpose(1, 2).float()
    al2 = torch.sigmoid(a2.view(B, T, H, dh).transpose(1, 2).float() + ab2.view(1, H, 1, dh))
    bt2 = torch.sigmoid(bl2.float()).transpose(1, 2)
    rec2, _ = kda_recurrence(qf2, kf2, vf2, al2, bt2, reset_mask=reset, deterministic=True)
    out2 = rec2.transpose(1, 2).reshape(B, T, D) * torch.sigmoid(gl2)

    assert torch.allclose(out1, out2, atol=1e-6, rtol=1e-6)
    go = torch.randn_like(out1)
    (out1 * go).sum().backward()
    (out2 * go).sum().backward()
    for name, g1, g2 in [
        ("q", q1.grad, q2.grad), ("k", k1.grad, k2.grad), ("v", v1.grad, v2.grad),
        ("a", a1.grad, a2.grad), ("ab", ab1.grad, ab2.grad), ("bl", bl1.grad, bl2.grad), ("gl", gl1.grad, gl2.grad),
    ]:
        assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-5), f"{name} 梯度偏差"


# ---------------------------------------------------------------------------
# 2. 纯 CPU 离线 NVRTC sm_89 编译门禁与 PTX 零溢出 / SMEM 预算验证（0 CUDA Context）
# ---------------------------------------------------------------------------

def _parse_ptx_kernel_sections(ptx_text: str) -> dict[str, str]:
    """将 PTX 文本按 `.visible .entry <name>` 切分为各核函数体。"""
    pattern = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(")
    matches = list(pattern.finditer(ptx_text))
    sections: dict[str, str] = {}
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(ptx_text)
        sections[m.group(1)] = ptx_text[start:end]
    return sections


def _sum_ptx_shared_bytes(entry_body: str) -> int:
    """统计 PTX 单个 `.entry` 中所有 `.shared` 静态声明的总字节数。"""
    total = 0
    for m in re.finditer(r"\.shared\s+(?:\.align\s+\d+\s+)?\.([a-z0-9]+)\s+[A-Za-z0-9_$]+\[(\d+)\]", entry_body):
        ty, count = m.group(1), int(m.group(2))
        elem_bytes = {
            "b8": 1, "u8": 1, "s8": 1,
            "b16": 2, "u16": 2, "s16": 2, "f16": 2,
            "b32": 4, "u32": 4, "s32": 4, "f32": 4,
            "b64": 8, "u64": 8, "s64": 8, "f64": 8,
        }.get(ty, 4)
        total += elem_bytes * count
    return total


@pytest.mark.parametrize("dtype_code", [1, 0])
def test_pkm_nvrtc_offline_compile_sm89_zero_warnings_zero_spill(dtype_code: int):
    """纯 CPU 离线编译 src/pkm_nvrtc.py 到 sm_89 .cubin 与 compute_89 .ptx，核验 0 告警与 0 local spill。"""
    res_cubin = compile_pkm_cuda_offline(8, 9, dtype_code=dtype_code, prefer_cubin=True)
    assert res_cubin["kind"] == "cubin"
    assert res_cubin["size_bytes"] > 1024
    assert res_cubin["log"] == "", f"PKM NVRTC 编译存在告警：\n{res_cubin['log']}"

    res_ptx = compile_pkm_cuda_offline(8, 9, dtype_code=dtype_code, prefer_cubin=False)
    assert res_ptx["kind"] == "ptx"
    assert res_ptx["log"] == "", f"PKM PTX 编译存在告警：\n{res_ptx['log']}"
    ptx_text = res_ptx["binary"].decode("utf-8", "replace")
    sections = _parse_ptx_kernel_sections(ptx_text)
    for fn in _PKM_FUNC_NAMES:
        assert fn in sections, f"PTX 缺失核函数 {fn}"
        assert ".local" not in sections[fn], f"PKM 核 {fn} 存在 .local 局部溢出！"


@pytest.mark.parametrize("head_dim,ckpt_step,dtype_code", [(64, 8, 1), (64, 8, 0), (64, 16, 1), (64, 4, 1), (128, 8, 1)])
def test_kda_nvrtc_offline_compile_sm89_smem_and_zero_spill(head_dim: int, ckpt_step: int, dtype_code: int):
    """纯 CPU 离线编译 src/kda_nvrtc.py 主核与辅助核到 sm_89，核验 0 告警、0 local spill 与 <=19.2 KiB SMEM。"""
    res_cubin = compile_kda_cuda_offline(head_dim, ckpt_step, 8, 9, dtype_code=dtype_code, prefer_cubin=True)
    assert res_cubin["main_kind"] == "cubin" and res_cubin["main_size_bytes"] > 1024
    assert res_cubin["aux_kind"] == "cubin" and res_cubin["aux_size_bytes"] > 1024
    assert res_cubin["main_log"] == "", f"KDA 主核编译告警：\n{res_cubin['main_log']}"
    assert res_cubin["aux_log"] == "", f"KDA 辅助核编译告警：\n{res_cubin['aux_log']}"

    res_ptx = compile_kda_cuda_offline(head_dim, ckpt_step, 8, 9, dtype_code=dtype_code, prefer_cubin=False)
    main_ptx = res_ptx["main_binary"].decode("utf-8", "replace")
    aux_ptx = res_ptx["aux_binary"].decode("utf-8", "replace")
    main_secs = _parse_ptx_kernel_sections(main_ptx)
    aux_secs = _parse_ptx_kernel_sections(aux_ptx)

    for fn in ("kda_fwd_kernel", "kda_bwd_kernel", "kda_bwd_reduce_kernel"):
        assert fn in main_secs, f"KDA 主核 PTX 缺失 {fn}"
        assert ".local" not in main_secs[fn], f"KDA 主核 {fn} (D={head_dim}, step={ckpt_step}) 存在 .local 溢出！"

    for fn in (
        "kda_aux_reduce_rows_kernel",
        "kda_prep_qkvab_fwd_d64_kernel",
        "kda_prep_qkvab_bwd_d64_kernel",
        "kda_out_gate_fwd_kernel",
        "kda_out_gate_bwd_kernel",
    ):
        assert fn in aux_secs, f"KDA 辅助核 PTX 缺失 {fn}"
        assert ".local" not in aux_secs[fn], f"KDA 辅助核 {fn} 存在 .local 溢出！"

    if head_dim == 64 and ckpt_step == 8:
        bwd_smem = _sum_ptx_shared_bytes(main_secs["kda_bwd_kernel"])
        assert 0 < bwd_smem <= 19660, f"kda_bwd_kernel (D=64, step=8) SMEM={bwd_smem}B 超出 19.2 KiB (19660B) 预算！"
        assert bwd_smem == 19200, f"预期精确 SMEM=19200B (18.75 KiB)，实际 {bwd_smem}B"


def test_nvrtc_source_static_hygiene():
    """静态检查 NVRTC 工程红线：c_void_p 二进制指针、零第三方依赖、宏体内零 #pragma unroll。"""
    rt_path = _ROOT / "src/_nvrtc_runtime.py"
    rt_text = rt_path.read_text(encoding="utf-8") if rt_path.is_file() else ""
    files_to_check = ["src/pkm_nvrtc.py", "src/legacy/kda_nvrtc.py"]
    if rt_text:
        files_to_check.append("src/_nvrtc_runtime.py")
    for rel in files_to_check:
        text = (_ROOT / rel).read_text(encoding="utf-8")
        # 1. 零第三方依赖
        assert not re.search(r"^\s*(?:import|from)\s+(?:cupy|triton|pycuda)\b", text, re.M), f"{rel} 出现禁用依赖"
        # 2. 二进制缓冲签名一律 c_void_p（若模块委托 src/_nvrtc_runtime.py 则检查共享运行时）
        api_text = rt_text if (rel == "src/pkm_nvrtc.py" and rt_text and "_nvrtc_runtime" in text) else text
        for api in ("nvrtcGetCUBIN.argtypes", "nvrtcGetPTX.argtypes", "cuModuleLoadData.argtypes"):
            idx = api_text.find(api)
            assert idx != -1, f"{rel} 缺少 {api}"
            snippet = api_text[idx:idx + 120]
            assert "c_char_p" not in snippet, f"{rel} {api} 误用 c_char_p：{snippet}"
            assert "c_void_p" in snippet, f"{rel} {api} 未声明 c_void_p：{snippet}"
        # 3. 宏体内禁止 #pragma unroll（按行首预处理器指令匹配，避免误伤中文注释）
        for m in re.finditer(r"^\s*#define\s+[^\n]*(?:\\\n[^\n]*)*", text, re.M):
            assert "#pragma unroll" not in m.group(0), f"{rel} 宏体内发现 #pragma unroll：{m.group(0)}"


def test_pkm_outnorm_gate_res_g_shape_dispatch_and_broadcast_cpu():
    """纯 CPU 验证 pkm_outnorm_gate_res_nvrtc 对广播/逐通道 g_f32 的分发守卫与前反向等价性。"""
    from src.pkm_nvrtc import _outnorm_gate_res_g_shape_ok

    # 1. 分发守卫判定：仅严格逐行标量门控放行 CUDA 核，其余广播/逐通道/错维均回退 eager
    h2d = torch.empty((16, 256))
    assert _outnorm_gate_res_g_shape_ok(h2d, torch.empty((16, 1))) is True
    assert _outnorm_gate_res_g_shape_ok(h2d, torch.empty((1, 1))) is False
    assert _outnorm_gate_res_g_shape_ok(h2d, torch.empty((16, 256))) is False
    assert _outnorm_gate_res_g_shape_ok(h2d, torch.empty((1, 256))) is False
    assert _outnorm_gate_res_g_shape_ok(h2d, torch.empty(())) is False

    # 特别拦截 N == D == 256 且 g 为 1D (256,)：PyTorch 广播语义为逐通道而非逐行，必须回退 eager
    h_sq = torch.empty((256, 256))
    assert _outnorm_gate_res_g_shape_ok(h_sq, torch.empty((256, 1))) is True
    assert _outnorm_gate_res_g_shape_ok(h_sq, torch.empty((256,))) is False

    # 3D 输入 [B, T, D] 与单行 [1, D] 边界
    h3d = torch.empty((4, 8, 256))
    assert _outnorm_gate_res_g_shape_ok(h3d, torch.empty((4, 8, 1))) is True
    assert _outnorm_gate_res_g_shape_ok(h3d, torch.empty((4, 1, 1))) is False
    assert _outnorm_gate_res_g_shape_ok(h3d, torch.empty((8, 4, 1))) is False
    assert _outnorm_gate_res_g_shape_ok(torch.empty((1, 256)), torch.empty((1,))) is True
    assert _outnorm_gate_res_g_shape_ok(torch.empty((1, 256)), torch.empty(())) is True

    # 2. 广播形状 g_f32 前反向数值等价校验（(1, 1), (N, D), (1, D), ()）
    torch.manual_seed(77)
    N, D = 8, 256
    for g_shape in ((N, 1), (1, 1), (N, D), (1, D), ()):
        vy = torch.randn(N, D, requires_grad=True)
        wn = torch.randn(D, requires_grad=True)
        hf = torch.randn(N, D, requires_grad=True)
        gf = torch.rand(g_shape, requires_grad=True)

        vy_r = vy.detach().clone().requires_grad_(True)
        wn_r = wn.detach().clone().requires_grad_(True)
        hf_r = hf.detach().clone().requires_grad_(True)
        gf_r = gf.detach().clone().requires_grad_(True)

        out = pkm_outnorm_gate_res_nvrtc(vy, wn, hf, gf, init_scale=0.1, eps=1e-6)
        rstd = torch.rsqrt(vy_r.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref = hf_r + gf_r * (vy_r * rstd * (0.1 + wn_r))

        assert torch.allclose(out, ref, atol=1e-6, rtol=1e-5), g_shape
        dy = torch.randn_like(out)
        out.backward(dy)
        ref.backward(dy)
        assert torch.allclose(vy.grad, vy_r.grad, atol=1e-5, rtol=1e-5), g_shape
        assert torch.allclose(wn.grad, wn_r.grad, atol=1e-5, rtol=1e-5), g_shape
        assert torch.allclose(hf.grad, hf_r.grad, atol=1e-5, rtol=1e-5), g_shape
        assert torch.allclose(gf.grad, gf_r.grad, atol=1e-5, rtol=1e-5), g_shape


# ---------------------------------------------------------------------------
# 3. GPU 数值对账与零溢出/占用率验证（仅 RUN_GPU_TESTS=1 时执行）
# ---------------------------------------------------------------------------

@_SKIP_GPU
def test_pkm_nvrtc_gpu_parity_and_zero_spill():
    from src.pkm_nvrtc import get_pkm_kernel_info

    info = get_pkm_kernel_info(torch.bfloat16)
    assert info["available"] is True
    assert info["max_local_spill_bytes"] == 0

    device = torch.device("cuda")
    torch.manual_seed(101)
    N, d, H, K, V = 64, 256, 2, 128, 384

    # 1) prep_input
    h = torch.randn(N, d, device=device, dtype=torch.bfloat16)
    dh = torch.randn(N, d, device=device, dtype=torch.bfloat16)
    w_rg = torch.randn(1, 2 * d, device=device, dtype=torch.float32) * 0.05
    b_rg = torch.randn(1, device=device, dtype=torch.float32) * 0.05
    h1, dh1, w1, b1 = [t.clone().requires_grad_(True) for t in (h, dh, w_rg, b_rg)]
    h2, dh2, w2, b2 = [t.clone().requires_grad_(True) for t in (h, dh, w_rg, b_rg)]
    r1, g1 = pkm_prep_input_nvrtc(h1, dh1, w1, b1)
    r2, g2 = pkm_prep_input_nvrtc(h2, dh2, w2, b2, force_eager=True)
    assert torch.allclose(r1.float(), r2.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g1, g2, atol=1e-4, rtol=1e-4)
    gr, gg = torch.randn_like(r1), torch.randn_like(g1)
    ((r1 * gr).sum() + (g1 * gg).sum()).backward()
    ((r2 * gr).sum() + (g2 * gg).sum()).backward()
    assert torch.allclose(h1.grad.float(), h2.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(dh1.grad.float(), dh2.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(w1.grad, w2.grad, atol=5e-2, rtol=5e-2)

    # 2) center_l2norm + route_2level + gather_swiglu + outnorm_gate_res
    q_in = torch.randn(N, H * 2 * 64, device=device, dtype=torch.bfloat16)
    q_mean = torch.randn(H, 2, 64, device=device, dtype=torch.float32) * 0.1
    qa, qb = q_in.clone().requires_grad_(True), q_in.clone().requires_grad_(True)
    q1a, q2a = pkm_center_l2norm_nvrtc(qa, q_mean)
    q1b, q2b = pkm_center_l2norm_nvrtc(qb, q_mean, force_eager=True)
    assert torch.allclose(q1a, q1b, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q2a, q2b, atol=1e-4, rtol=1e-4)

    s1 = torch.randn(H, N, K, device=device, dtype=torch.float32)
    s2 = torch.randn(H, N, K, device=device, dtype=torch.float32)
    ls = torch.tensor(math.log(4.0), device=device, dtype=torch.float32)
    bias1 = torch.randn(H, K, device=device) * 0.1
    bias2 = torch.randn(H, K, device=device) * 0.1
    slot_bias = torch.randn(K * K, device=device) * 0.05
    s1a, s2a, lsa = [t.clone().requires_grad_(True) for t in (s1, s2, ls)]
    s1b, s2b, lsb = [t.clone().requires_grad_(True) for t in (s1, s2, ls)]
    idx_a, aw_a = pkm_route_2level_nvrtc(s1a, s2a, lsa, bias1, bias2, slot_bias)
    idx_b, aw_b = pkm_route_2level_nvrtc(s1b, s2b, lsb, bias1, bias2, slot_bias, force_eager=True)
    ia_s, pa = idx_a.view(N, H, -1).sort(dim=-1)
    ib_s, pb = idx_b.view(N, H, -1).sort(dim=-1)
    assert torch.equal(ia_s, ib_s)
    awa_s = aw_a.view(N, H, -1).gather(-1, pa)
    awb_s = aw_b.view(N, H, -1).gather(-1, pb)
    assert torch.allclose(awa_s, awb_s, atol=1e-5, rtol=1e-5)
    # 顺带验证 route_2level CUDA 反向核与 eager 梯度等价（用槽位索引置换不变权重）
    slot_proj = torch.randn(K * K, device=device, dtype=torch.float32)
    (aw_a * slot_proj[idx_a]).sum().backward()
    (aw_b * slot_proj[idx_b]).sum().backward()
    assert torch.allclose(s1a.grad, s1b.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s2a.grad, s2b.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lsa.grad, lsb.grad, atol=1e-3, rtol=1e-3)

    vw = torch.randn(K * K, V, device=device, dtype=torch.float32) * 0.05
    vg = torch.randn(N, V, device=device, dtype=torch.bfloat16)
    vw1, aw1, vg1 = vw.clone().requires_grad_(True), aw_a.detach().clone().requires_grad_(True), vg.clone().requires_grad_(True)
    vw2, aw2, vg2 = vw.clone().requires_grad_(True), aw_a.detach().clone().requires_grad_(True), vg.clone().requires_grad_(True)
    ma1 = pkm_gather_swiglu_nvrtc(vw1, idx_a, aw1, vg1)
    ma2 = pkm_gather_swiglu_nvrtc(vw2, idx_a, aw2, vg2, force_eager=True)
    assert torch.allclose(ma1.float(), ma2.float(), atol=2e-2, rtol=2e-2)
    gm = torch.randn_like(ma1)
    (ma1 * gm).sum().backward()
    (ma2 * gm).sum().backward()
    assert torch.allclose(vw1.grad, vw2.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(aw1.grad, aw2.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(vg1.grad.float(), vg2.grad.float(), atol=2e-2, rtol=2e-2)

    vo = torch.randn(N, d, device=device, dtype=torch.bfloat16)
    wn = torch.randn(d, device=device, dtype=torch.float32) * 0.05
    vo1, wn1, h3, g3 = [t.clone().requires_grad_(True) for t in (vo, wn, h, g1.detach())]
    vo2, wn2, h4, g4 = [t.clone().requires_grad_(True) for t in (vo, wn, h, g1.detach())]
    o1 = pkm_outnorm_gate_res_nvrtc(vo1, wn1, h3, g3, init_scale=0.1)
    o2 = pkm_outnorm_gate_res_nvrtc(vo2, wn2, h4, g4, init_scale=0.1, force_eager=True)
    assert torch.allclose(o1.float(), o2.float(), atol=2e-2, rtol=2e-2)


@_SKIP_GPU
def test_kda_nvrtc_v2_gpu_atomic_and_aux_parity():
    from src.legacy.kda_nvrtc import get_kda_kernel_info

    info = get_kda_kernel_info(64, ckpt_step=8)
    assert info["fwd_local_spill_bytes"] == 0
    assert info["bwd_local_spill_bytes"] == 0
    assert info["bwd_shared_bytes"] <= 19660
    assert info["bwd_blocks_per_sm"] >= 5

    device = torch.device("cuda")
    torch.manual_seed(202)
    B, T, H, dh = 2, 65, 4, 64
    D = H * dh
    q0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    k0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    v0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    a0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    ab0 = torch.linspace(1.0, 5.0, dh, device=device).repeat(H)
    bl0 = torch.randn(B, T, H, device=device, dtype=torch.float32)
    gl0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16)
    reset = torch.zeros(B, T, dtype=torch.bool, device=device)
    reset[0, 19] = True
    reset[1, 41] = True

    q1, k1, v1, a1, ab1, bl1, gl1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, ab0, bl0, gl0)]
    qf1, kf1, vf1, al1, bt1 = kda_prep_qkvab_nvrtc(q1, k1, v1, a1, ab1, bl1, n_head=H, head_dim=dh)
    rec1, _ = kda_recurrence(qf1, kf1, vf1, al1, bt1, reset_mask=reset, ckpt_step=8, deterministic=False)
    out1 = kda_out_gate_nvrtc(rec1, gl1)

    q2, k2, v2, a2, ab2, bl2, gl2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, a0, ab0, bl0, gl0)]
    qf2, kf2, vf2, al2, bt2 = kda_prep_qkvab_nvrtc(q2, k2, v2, a2, ab2, bl2, n_head=H, head_dim=dh, force_eager=True)
    rec2, _ = kda_recurrence(qf2, kf2, vf2, al2, bt2, reset_mask=reset, ckpt_step=8, deterministic=True)
    out2 = kda_out_gate_nvrtc(rec2, gl2, force_eager=True)

    assert torch.allclose(out1.float(), out2.float(), atol=2e-2, rtol=2e-2)
    go = torch.randn_like(out1)
    (out1 * go).sum().backward()
    (out2 * go).sum().backward()
    for name, g1, g2 in [
        ("q", q1.grad, q2.grad), ("k", k1.grad, k2.grad), ("v", v1.grad, v2.grad),
        ("a", a1.grad, a2.grad), ("ab", ab1.grad, ab2.grad), ("bl", bl1.grad, bl2.grad), ("gl", gl1.grad, gl2.grad),
    ]:
        assert torch.allclose(g1.float(), g2.float(), atol=5e-2, rtol=5e-2), f"GPU KDA v2 {name} 梯度偏差"
