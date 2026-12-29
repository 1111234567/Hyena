# -*- coding: utf-8 -*-
"""Wave 1 训练/优化器/核心融合算子提速验证套件。

包含三层门禁：
1. 纯 CPU 数学等价与 float64 gradcheck（覆盖全部新增 NVRTC 算子、NorMuon 融合/转置合桶/
   grad_scale 折入/foreach zero_grad、6 组 state_dict 续训零漂移、--ckpt-mode 与 checkpoint
   白名单、evaluate_bpb fused CE 整批快路径、TokenStream 前缀哈希缓存与 4 缓冲预取）；
2. 纯 CPU 离线 NVRTC sm_89 编译与 ELF64 `.nv.local.*` 零本地内存溢出门禁（零 GPU 接触）；
3. GPU 数值对拍测试（默认跳过，仅在 RUN_GPU_TESTS=1 时启用，严禁干扰正在运行的正式训练）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.optim as optim_mod
import src.train as train_mod
from src.checkpoint import assert_matches, load_checkpoint
from src.config import Config, config_to_dict, derive
from src.dataloader import AsyncCudaPrefetcher, TokenStream
from src.evaluate import evaluate_bpb, sample_and_save
from src.experiment import RunLogger
from src.fused_ops_nvrtc import (
    compile_all_kernels_offline,
    fused_anchor_orth_decay_nvrtc,
    fused_anchor_rmsnorm,
    fused_cross_entropy_linear,
    fused_infiloop_post_core_nvrtc,
    fused_soft_floor_norm_nvrtc,
    get_fused_ops_kernel_info,
    get_fused_ops_v2_kernel_info,
)
from src.model import build_model
from src.optim import NorMuon, _polar_express_5, _polar_express_5_batched, build_optimizer
from src.train import (
    VALID_CKPT_MODES,
    _CudaGraphMicroStep,
    _compute_grad_norm,
    _resolve_ckpt_mode,
    run_training,
)

_SKIP_GPU = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU 正在训练，默认跳过 GPU 数值测试（设置 RUN_GPU_TESTS=1 启用）",
)


# ---------------------------------------------------------------------------
# 工具函数：ELF64 .nv.local.* 离线溢出检查 & 纯 PyTorch 参考实现
# ---------------------------------------------------------------------------

def _inspect_cubin_local_spills(cubin: bytes) -> list[tuple[str, int]]:
    """解析 ELF64 `.cubin` 节表，返回所有非零 `.nv.local.*` 节的 (节名, 字节数)。"""
    assert len(cubin) >= 64 and cubin[:4] == b"\x7fELF", "非法 ELF 头"
    assert cubin[4] == 2, f"期望 ELF64 (class=2)，得到 {cubin[4]}"
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    assert e_shoff > 0 and e_shnum > 0 and e_shstrndx < e_shnum

    strtab_off, strtab_sz = struct.unpack_from(
        "<QQ", cubin, e_shoff + e_shstrndx * e_shentsize + 24
    )
    strtab = cubin[strtab_off:strtab_off + strtab_sz]

    spills: list[tuple[str, int]] = []
    for i in range(e_shnum):
        sh_base = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", cubin, sh_base)[0]
        sh_size = struct.unpack_from("<Q", cubin, sh_base + 32)[0]
        end = strtab.find(b"\x00", sh_name)
        name = strtab[sh_name:end].decode("utf-8", errors="replace") if end >= 0 else ""
        if name.startswith(".nv.local.") and sh_size > 0:
            spills.append((name, int(sh_size)))
    return spills


def _ref_anchor_orth_decay(e: torch.Tensor, h: torch.Tensor, decay: float, eps: float = 1e-6) -> torch.Tensor:
    ef = e.float() if e.dtype != torch.float64 else e
    hf = h.float() if h.dtype != torch.float64 else h
    e_norm2 = (ef * ef).sum(dim=-1, keepdim=True) + eps
    h_orth = hf - ((hf * ef).sum(dim=-1, keepdim=True) / e_norm2) * ef
    return (ef + float(decay) * h_orth).to(dtype=e.dtype)


def _ref_soft_floor_norm(a: torch.Tensor, b: torch.Tensor | None, floor: float) -> torch.Tensor:
    diff = a if b is None else (a - b)
    df = diff.float() if diff.dtype != torch.float64 else diff
    r = torch.rsqrt((df * df).mean(dim=-1, keepdim=True) + float(floor))
    return (df * r).to(dtype=a.dtype)


def _ref_infiloop_post_core(
    z: torch.Tensor,
    h: torch.Tensor,
    D_state: torch.Tensor,
    infi_norm_w: torch.Tensor,
    infi_scorer_w: torch.Tensor,
    infi_scorer_b: torch.Tensor | None,
    *,
    infi_beta: float,
    infi_unit_d1: bool,
    is_first: bool,
    eps: float = 1e-6,
    init_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dt = torch.float64 if h.dtype == torch.float64 else torch.float32
    zf = z.to(work_dt)
    hf = h.to(work_dt)
    nw = infi_norm_w.to(work_dt)
    sw = infi_scorer_w.to(work_dt).reshape(1, -1)
    sb = infi_scorer_b.to(work_dt).reshape(-1) if infi_scorer_b is not None else None

    r = torch.rsqrt((zf * zf).mean(dim=-1, keepdim=True) + eps)
    z_norm = zf * r * (init_scale + nw)
    raw_s = F.linear(z_norm, sw, sb)
    if infi_unit_d1:
        s_r = torch.tanh(raw_s)
    else:
        s_r = 2.0 * torch.tanh(0.5 * raw_s)
    e_r = torch.exp(s_r)
    if is_first:
        D_new = torch.ones_like(e_r) if infi_unit_d1 else e_r
        h_new = z.to(dtype=h.dtype)
    else:
        D_new = float(infi_beta) * D_state.to(work_dt) + e_r
        gam = e_r / D_new
        h_new = (hf + gam * (zf - hf)).to(dtype=h.dtype)
    delta_h = h_new - h
    return h_new, delta_h, D_new.to(dtype=D_state.dtype)


# ---------------------------------------------------------------------------
# 1. 纯 CPU 数学等价与 gradcheck：fused_ops_nvrtc 新增/升级算子
# ---------------------------------------------------------------------------

def test_fused_ce_grad_scale_and_ignore_index_cpu():
    """fused_cross_entropy_linear 支持 grad_scale（返回未缩放 loss、梯度精确缩放）与全 ignore 安全返回。"""
    torch.manual_seed(11)
    N, D, V = 48, 32, 128
    x1 = torch.randn(N, D, requires_grad=True)
    w1 = torch.randn(V, D, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (N,))
    targets[::7] = -100

    scale = 1.0 / 8.0
    loss_ref = fused_cross_entropy_linear(x1, w1, targets, chunk_size=16, force_eager=True)
    (loss_ref * scale).backward()

    loss_scaled = fused_cross_entropy_linear(
        x2, w2, targets, chunk_size=16, force_eager=True,
        grad_scale=scale, weight_bf16=w2.detach(), vocab_tile=32,
    )
    loss_scaled.backward()

    assert torch.allclose(loss_scaled, loss_ref, atol=1e-7, rtol=1e-6)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(w2.grad, w1.grad, atol=1e-6, rtol=1e-5)

    # 全 ignore_index 时 loss=0 且梯度为 0
    x3 = torch.randn(16, D, requires_grad=True)
    w3 = torch.randn(V, D, requires_grad=True)
    all_ign = torch.full((16,), -100, dtype=torch.long)
    loss_ign = fused_cross_entropy_linear(x3, w3, all_ign, grad_scale=scale, force_eager=True)
    loss_ign.backward()
    assert loss_ign.item() == 0.0
    assert torch.equal(x3.grad, torch.zeros_like(x3))
    assert torch.equal(w3.grad, torch.zeros_like(w3))


@pytest.mark.parametrize("D", [32, 128, 256])
@pytest.mark.parametrize("with_adaln", [False, True])
def test_fused_anchor_rmsnorm_v2_dims_cpu(D: int, with_adaln: bool):
    """AnchorRMSNorm v2 尺寸 D=32/128/256 在 CPU 回退路径的前反向精确等价。"""
    torch.manual_seed(100 + D)
    x1 = torch.randn(2, 12, D, requires_grad=True)
    w1 = torch.randn(D, requires_grad=True)
    s1 = torch.randn(2, 12, D, requires_grad=True) if with_adaln else None
    b1 = torch.randn(2, 12, D, requires_grad=True) if with_adaln else None

    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    s2 = s1.detach().clone().requires_grad_(True) if with_adaln else None
    b2 = b1.detach().clone().requires_grad_(True) if with_adaln else None

    y_ref = x1 * torch.rsqrt((x1 * x1).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + w1)
    if with_adaln:
        y_ref = y_ref * (1.0 + s1) + b1
    y_got = fused_anchor_rmsnorm(x2, w2, eps=1e-6, scale=s2, shift=b2, init_scale=1.0)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_got.backward(dy)

    assert torch.allclose(y_got, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w2.grad, w1.grad, atol=1e-5, rtol=1e-5)
    if with_adaln:
        assert torch.allclose(s2.grad, s1.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(b2.grad, b1.grad, atol=1e-5, rtol=1e-5)


def test_fused_anchor_orth_decay_parity_and_gradcheck():
    """fused_anchor_orth_decay_nvrtc 数学等价与 float64 gradcheck。"""
    torch.manual_seed(21)
    for D in (16, 256):
        e1 = torch.randn(2, 5, D, requires_grad=True)
        h1 = torch.randn(2, 5, D, requires_grad=True)
        e2 = e1.detach().clone().requires_grad_(True)
        h2 = h1.detach().clone().requires_grad_(True)

        y_ref = _ref_anchor_orth_decay(e1, h1, decay=0.55, eps=1e-6)
        y_got = fused_anchor_orth_decay_nvrtc(e2, h2, 0.55, eps=1e-6, force_eager=True)
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)
        y_got.backward(dy)

        assert torch.allclose(y_got, y_ref, atol=1e-6, rtol=1e-5)
        assert torch.allclose(e2.grad, e1.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(h2.grad, h1.grad, atol=1e-5, rtol=1e-5)

    e64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    h64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda e, h: fused_anchor_orth_decay_nvrtc(e, h, 0.55, eps=1e-6, force_eager=True),
        (e64, h64),
        eps=1e-6,
        atol=1e-5,
    )


@pytest.mark.parametrize("with_b", [False, True])
def test_fused_soft_floor_norm_parity_and_gradcheck(with_b: bool):
    """fused_soft_floor_norm_nvrtc（单输入 / 差分双输入）数学等价与 float64 gradcheck。"""
    torch.manual_seed(31)
    floor_sq = 0.05 ** 2
    a1 = torch.randn(2, 6, 256, requires_grad=True)
    b1 = torch.randn(2, 6, 256, requires_grad=True) if with_b else None
    a2 = a1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True) if with_b else None

    y_ref = _ref_soft_floor_norm(a1, b1, floor=floor_sq)
    y_got = fused_soft_floor_norm_nvrtc(a2, b2, floor=floor_sq, force_eager=True)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_got.backward(dy)

    assert torch.allclose(y_got, y_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(a2.grad, a1.grad, atol=1e-5, rtol=1e-5)
    if with_b:
        assert torch.allclose(b2.grad, b1.grad, atol=1e-5, rtol=1e-5)

    a64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    if with_b:
        b64 = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b: fused_soft_floor_norm_nvrtc(a, b, floor=floor_sq, force_eager=True),
            (a64, b64),
            eps=1e-6,
            atol=1e-5,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda a: fused_soft_floor_norm_nvrtc(a, None, floor=floor_sq, force_eager=True),
            (a64,),
            eps=1e-6,
            atol=1e-5,
        )


@pytest.mark.parametrize("is_first", [True, False])
@pytest.mark.parametrize("infi_unit_d1", [True, False])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_infiloop_post_core_parity_and_gradcheck(
    is_first: bool, infi_unit_d1: bool, with_bias: bool
):
    """fused_infiloop_post_core_nvrtc 全 8 种分支组合与 loop_omni._post_core 精确等价及 gradcheck。"""
    torch.manual_seed(41)
    B, T, D = 2, 4, 256
    z1 = torch.randn(B, T, D, requires_grad=True)
    h1 = torch.randn(B, T, D, requires_grad=True)
    D1 = torch.rand(B, T, 1).add(0.5).requires_grad_(True)
    nw1 = torch.randn(D, requires_grad=True)
    sw1 = torch.randn(1, D, requires_grad=True)
    sb1 = torch.randn(1, requires_grad=True) if with_bias else None

    z2 = z1.detach().clone().requires_grad_(True)
    h2 = h1.detach().clone().requires_grad_(True)
    D2 = D1.detach().clone().requires_grad_(True)
    nw2 = nw1.detach().clone().requires_grad_(True)
    sw2 = sw1.detach().clone().requires_grad_(True)
    sb2 = sb1.detach().clone().requires_grad_(True) if with_bias else None

    hn_r, dh_r, dn_r = _ref_infiloop_post_core(
        z1, h1, D1, nw1, sw1, sb1,
        infi_beta=0.88, infi_unit_d1=infi_unit_d1, is_first=is_first,
    )
    hn_g, dh_g, dn_g = fused_infiloop_post_core_nvrtc(
        z2, h2, D2, nw2, sw2, sb2,
        infi_beta=0.88, infi_unit_d1=infi_unit_d1, step_idx=(0 if is_first else 2),
        force_eager=True,
    )

    assert torch.allclose(hn_g, hn_r, atol=1e-6, rtol=1e-5)
    assert torch.allclose(dh_g, dh_r, atol=1e-6, rtol=1e-5)
    assert torch.allclose(dh_g, hn_g - h2, atol=1e-7)
    assert torch.allclose(dn_g, dn_r, atol=1e-6, rtol=1e-5)

    ghn = torch.randn_like(hn_r)
    gdh = torch.randn_like(dh_r)
    gdn = torch.randn_like(dn_r)
    (hn_r * ghn).sum().add((dh_r * gdh).sum()).add((dn_r * gdn).sum()).backward()
    (hn_g * ghn).sum().add((dh_g * gdh).sum()).add((dn_g * gdn).sum()).backward()

    for name, t_g, t_r in [("z", z2, z1), ("h", h2, h1), ("D", D2, D1), ("nw", nw2, nw1), ("sw", sw2, sw1)]:
        if t_r.grad is None:
            assert t_g.grad is None or torch.equal(t_g.grad, torch.zeros_like(t_g)), name
        else:
            assert t_g.grad is not None, name
            assert torch.allclose(t_g.grad, t_r.grad, atol=1e-5, rtol=1e-5), name
    if with_bias:
        if sb1.grad is None:
            assert sb2.grad is None or torch.equal(sb2.grad, torch.zeros_like(sb2))
        else:
            assert sb2.grad is not None
            assert torch.allclose(sb2.grad, sb1.grad, atol=1e-5, rtol=1e-5)

    # float64 gradcheck（小尺寸加速）
    z64 = torch.randn(2, 2, 8, dtype=torch.float64, requires_grad=True)
    h64 = torch.randn(2, 2, 8, dtype=torch.float64, requires_grad=True)
    D64 = torch.rand(2, 2, 1, dtype=torch.float64).add(0.5).requires_grad_(True)
    nw64 = torch.randn(8, dtype=torch.float64, requires_grad=True)
    sw64 = torch.randn(1, 8, dtype=torch.float64, requires_grad=True)
    if with_bias:
        sb64 = torch.randn(1, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda z, h, d, nw, sw, sb: fused_infiloop_post_core_nvrtc(
                z, h, d, nw, sw, sb, infi_beta=0.88, infi_unit_d1=infi_unit_d1,
                is_first=is_first, force_eager=True,
            ),
            (z64, h64, D64, nw64, sw64, sb64),
            eps=1e-6,
            atol=1e-5,
        )
    else:
        assert torch.autograd.gradcheck(
            lambda z, h, d, nw, sw: fused_infiloop_post_core_nvrtc(
                z, h, d, nw, sw, None, infi_beta=0.88, infi_unit_d1=infi_unit_d1,
                is_first=is_first, force_eager=True,
            ),
            (z64, h64, D64, nw64, sw64),
            eps=1e-6,
            atol=1e-5,
        )


# ---------------------------------------------------------------------------
# 2. NorMuon 优化器：baddbmm / 转置合桶 / foreach zero_grad / grad_scale / 6 组 resume
# ---------------------------------------------------------------------------

def test_polar_express_baddbmm_matches_single_and_naive_cpu():
    """_polar_express_5_batched (baddbmm) 与 _polar_express_5 (addmm) 及朴素实现完全一致。"""
    torch.manual_seed(77)
    for m, n in [(32, 32), (24, 48), (48, 24), (16, 40)]:
        xs = [torch.randn(m, n) for _ in range(4)]
        stacked = torch.stack(xs, dim=0)
        batched = _polar_express_5_batched(stacked, inplace=False)
        singles = torch.stack([_polar_express_5(x) for x in xs], dim=0)
        assert (batched - singles).abs().max().item() < 5e-6

        # 与朴素标量公式比对
        x0 = xs[0].clone()
        tr = x0.size(-2) > x0.size(-1)
        w = x0.mT if tr else x0
        w = w / (w.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-7)
        for a_c, b_c, c_c in optim_mod._POLAR_EXPRESS_COEFFS:
            a_mat = w @ w.mT
            b_mat = b_c * a_mat + c_c * (a_mat @ a_mat)
            w = a_c * w + b_mat @ w
        naive = w.mT if tr else w
        assert (batched[0] - naive).abs().max().item() < 5e-6


def test_normuon_zero_grad_uses_foreach_without_mutating_defaults(monkeypatch):
    """NorMuon.zero_grad(set_to_none=False) 走 torch._foreach_zero_，且不改动 defaults/param_groups/state_dict。"""
    p1 = nn.Parameter(torch.randn(16, 32))
    p2 = nn.Parameter(torch.randn(32, 16))
    p3 = nn.Parameter(torch.randn(16))
    opt = NorMuon(
        [
            {"name": "muon_pc", "params": [p1, p2], "lr": 0.01, "base_lr": 0.01, "weight_decay": 0.1, "kind": "muon"},
            {"name": "adamw_nodcy", "params": [p3], "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.0, "kind": "adamw"},
        ],
        lr=0.01,
        weight_decay=0.1,
    )
    assert "foreach" not in opt.defaults
    assert all("foreach" not in g for g in opt.param_groups)

    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2) * 2.0
    p3.grad = torch.ones_like(p3) * 3.0
    ptrs_before = (p1.grad.data_ptr(), p2.grad.data_ptr(), p3.grad.data_ptr())

    calls: list[int] = []
    real_foreach_zero = torch._foreach_zero_

    def _spy_foreach_zero(tensors):
        calls.append(len(tensors))
        return real_foreach_zero(tensors)

    monkeypatch.setattr(torch, "_foreach_zero_", _spy_foreach_zero)
    opt.zero_grad(set_to_none=False)

    assert calls == [3]
    assert (p1.grad.data_ptr(), p2.grad.data_ptr(), p3.grad.data_ptr()) == ptrs_before
    assert p1.grad.abs().sum().item() == 0.0
    assert p2.grad.abs().sum().item() == 0.0
    assert p3.grad.abs().sum().item() == 0.0

    opt.zero_grad(set_to_none=True)
    assert p1.grad is None and p2.grad is None and p3.grad is None


def test_normuon_six_group_grad_scale_folded_clip_and_resume_parity():
    """6 组 NorMuon（含转置等价桶 24×48+48×24、3D 专家、adamw_mem_table）校验：
    1) _compute_grad_norm + NorMuon.step(grad_scale=clip_coef) 与 clip_grad_norm_ + step() 严格等价；
    2) state_dict 键/dtype/Python int step 与 --resume 往返零漂移。
    """
    def _make_six_groups():
        torch.manual_seed(202612)
        return [
            {
                "name": "muon_pc",
                "params": [
                    nn.Parameter(torch.randn(24, 48)),
                    nn.Parameter(torch.randn(48, 24)),       # 与 24×48 转置合桶
                    nn.Parameter(torch.randn(4, 24, 48)),    # 3D 专家
                    nn.Parameter(torch.randn(4, 48, 24)),    # 3D 转置专家
                    nn.Parameter(torch.randn(32, 32)),       # 方阵
                ],
                "lr": 0.008, "base_lr": 0.008, "weight_decay": 0.1, "kind": "muon",
            },
            {
                "name": "muon_core",
                "params": [
                    nn.Parameter(torch.randn(6, 24, 48)),
                    nn.Parameter(torch.randn(6, 48, 24)),
                    nn.Parameter(torch.randn(48, 24, dtype=torch.bfloat16)),
                ],
                "lr": 0.004, "base_lr": 0.004, "weight_decay": 0.1, "kind": "muon",
            },
            {
                "name": "adamw_embed",
                "params": [nn.Parameter(torch.randn(64, 32))],
                "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.0, "kind": "adamw",
            },
            {
                "name": "adamw_ctrl",
                "params": [nn.Parameter(torch.randn(8, 32))],
                "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.01, "kind": "adamw",
            },
            {
                "name": "adamw_nodcy",
                "params": [nn.Parameter(torch.randn(32)), nn.Parameter(torch.tensor(0.5))],
                "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.0, "kind": "adamw",
            },
            {
                "name": "adamw_mem_table",
                "params": [nn.Parameter(torch.randn(128, 32))],
                "lr": 0.005, "base_lr": 0.005, "weight_decay": 0.0, "kind": "adamw",
            },
        ]

    g_fold = _make_six_groups()
    g_ref = _make_six_groups()
    opt_fold = NorMuon(g_fold, lr=0.008, weight_decay=0.1)
    opt_ref = NorMuon(g_ref, lr=0.008, weight_decay=0.1)

    ps_fold = [p for g in g_fold for p in g["params"]]
    ps_ref = [p for g in g_ref for p in g["params"]]

    # 跑 3 步：第 0 步大梯度触发 clip (<1.0)，第 1 步小梯度不裁剪 (=1.0)，第 2 步再次触发 clip
    grad_scales = [3.0, 0.001, 2.5]
    for step_i, gmult in enumerate(grad_scales):
        torch.manual_seed(900 + step_i)
        for pf, pr in zip(ps_fold, ps_ref):
            g = torch.randn_like(pf) * gmult
            pf.grad = g.clone()
            pr.grad = g.clone()

        raw_grads_before = [pf.grad.clone() for pf in ps_fold]
        gn_fold = _compute_grad_norm(ps_fold)
        # _compute_grad_norm 不得原地修改任何 p.grad
        for pf, g_orig in zip(ps_fold, raw_grads_before):
            assert torch.equal(pf.grad, g_orig)

        gn_ref = torch.nn.utils.clip_grad_norm_(ps_ref, 1.0)
        assert torch.allclose(gn_fold, gn_ref, atol=1e-7, rtol=1e-7)

        clip_coef = torch.clamp(1.0 / (gn_fold + 1e-6), max=1.0)
        opt_fold.step(grad_scale=clip_coef)
        opt_ref.step()

    for pf, pr in zip(ps_fold, ps_ref):
        tol = 2e-3 if pf.dtype == torch.bfloat16 else 1e-6
        assert (pf.float() - pr.float()).abs().max().item() < tol

    # 验证 state_dict 契约：6 组键完全一致、无内部缓存泄露、step 为 Python int
    sd_fold = opt_fold.state_dict()
    sd_ref = opt_ref.state_dict()
    assert len(sd_fold["param_groups"]) == 6
    assert list(sd_fold["state"].keys()) == list(sd_ref["state"].keys())
    for pg_f, pg_r in zip(sd_fold["param_groups"], sd_ref["param_groups"]):
        assert set(pg_f.keys()) == set(pg_r.keys())
        assert "foreach" not in pg_f
    for k, st_f in sd_fold["state"].items():
        st_r = sd_ref["state"][k]
        assert list(st_f.keys()) == list(st_r.keys())
        for sk, sv in st_f.items():
            if torch.is_tensor(sv):
                assert sv.dtype == torch.float32
            else:
                assert type(sv) is int and sv == st_r[sk]

    # --resume 往返：加载 state_dict 后再跑一步带 grad_scale 必须逐位一致
    g_res = _make_six_groups()
    for pr, pf in zip([p for g in g_res for p in g["params"]], ps_fold):
        pr.data.copy_(pf.data)
    opt_res = NorMuon(g_res, lr=0.008, weight_decay=0.1)
    opt_res.load_state_dict(copy.deepcopy(sd_fold))

    torch.manual_seed(1234)
    for pf, pr in zip(ps_fold, [p for g in g_res for p in g["params"]]):
        g = torch.randn_like(pf) * 2.0
        pf.grad = g.clone()
        pr.grad = g.clone()
    opt_fold.step(grad_scale=0.37)
    opt_res.step(grad_scale=0.37)
    for pf, pr in zip(ps_fold, [p for g in g_res for p in g["params"]]):
        assert torch.equal(pf.data, pr.data)


# ---------------------------------------------------------------------------
# 3. evaluate_bpb fused CE 整批快路径 & sample_and_save last_token_only
# ---------------------------------------------------------------------------

def test_evaluate_bpb_fused_ce_matches_rowwise_and_sample_last_token_only(tmp_path):
    """支持 ce_chunk_size 的模型走整批 fused CE 路径与逐行 logits 路径 bpb 严格一致；
    sample_and_save 自动探测并透传 last_token_only=True。
    """
    torch.manual_seed(55)
    intent = {
        "name": "eval-fused-ce",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 16,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": {
                "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
                "loop_steps": 2, "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2,
            },
        },
        "data": {"kind": "byte", "corpus": "dummy.txt", "val_fraction": 0.2},
        "train": {
            "total_tokens": 256, "batch_tokens": 64, "micro_batch_size": 2,
            "lr": 0.005, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 100, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    cfg = derive(intent)
    cfg.model.vocab_size = 257
    model = build_model(cfg.model, compute_dtype=torch.float32)

    x = torch.randint(0, 257, (4, 16), dtype=torch.long)
    y = torch.randint(0, 257, (4, 16), dtype=torch.long)
    token_bytes = torch.randint(1, 4, (257,)).float()

    # 1. 带 ce_chunk_size 的整批 fused CE 路径
    bpb_fused_def = evaluate_bpb(model, [(x, y)], token_bytes)
    bpb_fused_r1 = evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=1)

    # 2. 关闭 ce_chunk_size 强制走原逐行 logits 路径对拍
    orig_chunk = model.ce_chunk_size
    model.ce_chunk_size = None
    try:
        bpb_row_def = evaluate_bpb(model, [(x, y)], token_bytes)
        bpb_row_r1 = evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=1)
    finally:
        model.ce_chunk_size = orig_chunk

    assert abs(bpb_fused_def - bpb_row_def) < 1e-5, (bpb_fused_def, bpb_row_def)
    assert abs(bpb_fused_r1 - bpb_row_r1) < 1e-5, (bpb_fused_r1, bpb_row_r1)

    # 3. sample_and_save 自动透传 last_token_only=True（若模型 generate 声明该参数）
    class _DummyTok:
        bos_id = 0

        def encode(self, s: str):
            return [1, 2]

        def decode(self, ids: list[int]):
            return ",".join(str(i) for i in ids)

    seen_kwargs: list[dict] = []

    class _GenWithLastToken(nn.Module):
        def generate(
            self, idx, max_new_tokens=4, temperature=1.0, top_k=None,
            repetition_penalty=1.0, no_repeat_ngram_size=0, last_token_only=False,
        ):
            seen_kwargs.append({"last_token_only": last_token_only})
            return torch.cat([idx, torch.tensor([[3]], dtype=idx.dtype)], dim=1)

    out_path = sample_and_save(
        _GenWithLastToken(), _DummyTok(), ["hi"], torch.device("cpu"), tmp_path, step=7, max_new_tokens=1,
    )
    assert out_path.is_file()
    assert seen_kwargs == [{"last_token_only": True}]


# ---------------------------------------------------------------------------
# 4. dataloader 前缀哈希缓存 & 默认 4 缓冲
# ---------------------------------------------------------------------------

def test_dataloader_prefix_hash_cache_and_default_num_buffers(tmp_path, monkeypatch):
    """TokenStream._prefix_hash 按 k 缓存（避免每批重算 SHA-256），AsyncCudaPrefetcher 默认 num_buffers=4。"""
    s0 = tmp_path / "a.npy"
    s1 = tmp_path / "b.npy"
    np.save(s0, np.arange(128, dtype=np.uint16))
    np.save(s1, np.arange(128, 256, dtype=np.uint16))

    stream = TokenStream([s0, s1], sequence_len=8, device=torch.device("cpu"))

    sha_calls = 0
    real_sha256 = hashlib.sha256

    def _counting_sha256(*args, **kwargs):
        nonlocal sha_calls
        sha_calls += 1
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", _counting_sha256)
    stream.next_batch(2)
    h1 = stream.state()["prefix_hash"]
    h2 = stream.state()["prefix_hash"]
    assert h1 == h2 and sha_calls == 1

    # 克隆游标继承缓存（后台预取线程对同一 k 不再重复 SHA-256）
    clone = stream._clone_cursor()
    h3 = clone.state()["prefix_hash"]
    assert h3 == h1 and sha_calls == 1

    with AsyncCudaPrefetcher(stream, n_rows=2, device="cpu") as pref:
        assert pref._num_buffers == 4
        x, y = pref.next_batch()
        assert x.shape == (2, 8) and y.shape == (2, 8)


# ---------------------------------------------------------------------------
# 5. train.py --ckpt-mode / checkpoint 白名单 / _CudaGraphMicroStep grad_scale 钩子
# ---------------------------------------------------------------------------

def test_ckpt_mode_cli_hook_and_checkpoint_exec_equiv(tmp_path, monkeypatch):
    """验证 --ckpt-mode 校验/冲突检测、set_ckpt_mode 钩子注入、以及 checkpoint _EXEC_EQUIV_FIELDS 放行。"""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello loop omni ckpt mode " * 300, encoding="utf-8", newline="\n")
    omni_intent = {
        "name": "ckpt-mode-test",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 16,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": {
                "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
                "loop_steps": 2, "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2, "grad_checkpoint": True,
            },
        },
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 512, "batch_tokens": 128, "micro_batch_size": 4,
            "lr": 0.005, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 100, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    cfg = derive(omni_intent)

    for mode in VALID_CKPT_MODES:
        c2, m2 = _resolve_ckpt_mode(cfg, None, mode)
        assert m2 == mode
        assert c2.model.loop_omni["grad_checkpoint"] is (mode != "none")
        assert "ckpt_mode" not in c2.model.loop_omni

    # 冲突拦截
    with pytest.raises(ValueError, match="冲突"):
        _resolve_ckpt_mode(cfg, True, "none")
    with pytest.raises(ValueError, match="冲突"):
        _resolve_ckpt_mode(cfg, False, "kda")
    with pytest.raises(ValueError, match="非法"):
        _resolve_ckpt_mode(cfg, None, "invalid_mode")

    # checkpoint assert_matches 放行 model.loop_omni.ckpt_mode（锁定 batch_tokens/rows/seq）
    cfg_check = derive(omni_intent)
    cfg_check.model.vocab_size = 257

    class _FakeTok:
        vocab_size = 257
        fingerprint = "fp-ckpt-mode"

    saved_dict = config_to_dict(cfg_check)
    saved_dict["model"]["loop_omni"]["ckpt_mode"] = "all"
    payload = {
        "config": saved_dict,
        "tokenizer": {"kind": "byte", "vocab_size": 257, "fingerprint": "fp-ckpt-mode"},
    }
    assert assert_matches(payload, cfg=cfg_check, tokenizer=_FakeTok()) == []

    # 端到端验证 run_training 调用 model.set_ckpt_mode("kda+deep3")（若模型提供该钩子）
    seen_modes: list[str] = []
    real_build = train_mod.build_model

    def _wrapped_build(model_cfg, compute_dtype=None):
        m = real_build(model_cfg, compute_dtype=compute_dtype)
        m.set_ckpt_mode = lambda mode: seen_modes.append(mode)
        return m

    monkeypatch.setattr(train_mod, "build_model", _wrapped_build)
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    intent_path = tmp_path / "omni.json"
    intent_path.write_text(json.dumps(omni_intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "cm"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_dir),
        "--device", "cpu", "--ckpt-mode", "kda+deep3", "--max-steps", "2",
    ])
    assert seen_modes == ["kda+deep3"]
    # 验证 --resume --ckpt-mode none 无缝续训
    train_mod.main([
        "--run-dir", str(run_dir), "--device", "cpu", "--ckpt-mode", "none", "--resume",
    ])
    assert seen_modes == ["kda+deep3", "none"]
    ck = load_checkpoint(run_dir / "checkpoints" / "step_000004.pt")
    assert ck["step"] == 4
    assert ck["config"]["model"]["loop_omni"]["grad_checkpoint"] is False


def test_cuda_graph_runner_grad_scale_hook_cpu():
    """_CudaGraphMicroStep 自动探测 model.forward 的 grad_scale 参数并等价缩放梯度且保持 loss_acc 未缩放。"""
    torch.manual_seed(88)
    w_init = torch.randn(16, 8)
    x = torch.randn(2, 4, 8)
    y = torch.randint(0, 16, (2, 4))

    class _PlainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(w_init.clone())

        def forward(self, inp, targets=None, loop_steps=None):
            loss = fused_cross_entropy_linear(
                inp.reshape(-1, 8), self.w, targets.reshape(-1), force_eager=True,
            )
            return None, loss

    class _ScaledModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(w_init.clone())
            self.seen_scales: list[float | None] = []

        def forward(self, inp, targets=None, loop_steps=None, grad_scale: float | None = None):
            self.seen_scales.append(grad_scale)
            loss = fused_cross_entropy_linear(
                inp.reshape(-1, 8), self.w, targets.reshape(-1),
                grad_scale=grad_scale, force_eager=True,
            )
            return None, loss

    m_plain = _PlainModel()
    m_scaled = _ScaledModel()
    cg_plain = _CudaGraphMicroStep(m_plain, device=torch.device("cpu"), target_shape=(2, 4), accum=4, enabled=False)
    cg_scaled = _CudaGraphMicroStep(m_scaled, device=torch.device("cpu"), target_shape=(2, 4), accum=4, enabled=False)
    assert cg_plain._supports_grad_scale is False
    assert cg_scaled._supports_grad_scale is True

    acc_p = torch.zeros(())
    acc_s = torch.zeros(())
    for mb in range(4):
        cg_plain.run_micro_step(x, y, acc_p, step_index=0, mb_index=mb)
        cg_scaled.run_micro_step(x, y, acc_s, step_index=0, mb_index=mb)

    assert m_scaled.seen_scales == [0.25, 0.25, 0.25, 0.25]
    assert torch.allclose(acc_s, acc_p, atol=1e-6)
    assert torch.allclose(m_scaled.w.grad, m_plain.w.grad, atol=1e-6)


def test_normuon_step_increments_param_version_and_refreshes_moe_shadows():
    """验证 NorMuon.step() 严格递增所有已更新 Muon/AdamW 参数的 _version（休眠参数不变），
    且在不显式调用 model.post_step() 时 ensure_moe_bf16_shadows 可自动感知并刷新 BF16 影子。
    """
    from src.moe_nvrtc import ensure_moe_bf16_shadows

    # 1. 单元级：覆盖 Muon FP32/BF16/3D、AdamW FP32/BF16/0D 标量与休眠参数
    torch.manual_seed(2027)
    p_m_f32 = nn.Parameter(torch.randn(16, 32))
    p_m_tr = nn.Parameter(torch.randn(32, 16))
    p_m_3d = nn.Parameter(torch.randn(3, 16, 32))
    p_m_bf16 = nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16))
    p_m_dormant = nn.Parameter(torch.randn(16, 16))
    p_a_f32 = nn.Parameter(torch.randn(32, 16))
    p_a_bf16 = nn.Parameter(torch.randn(16, dtype=torch.bfloat16))
    p_a_0d = nn.Parameter(torch.tensor(0.5))
    p_a_dormant = nn.Parameter(torch.randn(8))

    active = [p_m_f32, p_m_tr, p_m_3d, p_m_bf16, p_a_f32, p_a_bf16, p_a_0d]
    dormant = [p_m_dormant, p_a_dormant]
    opt = NorMuon(
        [
            {"name": "muon_pc", "params": [p_m_f32, p_m_tr, p_m_3d, p_m_bf16, p_m_dormant],
             "lr": 0.01, "base_lr": 0.01, "weight_decay": 0.1, "kind": "muon"},
            {"name": "adamw_ctrl", "params": [p_a_f32, p_a_bf16, p_a_0d, p_a_dormant],
             "lr": 0.005, "base_lr": 0.005, "weight_decay": 0.01, "kind": "adamw"},
        ],
        lr=0.01,
        weight_decay=0.1,
    )
    for p in active:
        p.grad = torch.randn_like(p)
    for p in dormant:
        p.grad = None

    ver_active_before = [p._version for p in active]
    ver_dormant_before = [p._version for p in dormant]
    opt.step(grad_scale=0.5)

    for p, v0 in zip(active, ver_active_before):
        assert p._version == v0 + 1, f"活跃参数 {tuple(p.shape)}({p.dtype}) _version 未精确 +1: {v0}->{p._version}"
    for p, v0 in zip(dormant, ver_dormant_before):
        assert p._version == v0, f"休眠参数不应递增 _version: {v0}->{p._version}"

    # 2. 端到端 LoopOmniModel：不调 model.post_step()，ensure_moe_bf16_shadows 自动感知刷新
    intent = {
        "name": "ver-shadow-test",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 16,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": {
                "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
                "loop_steps": 2, "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2, "grad_checkpoint": False,
            },
        },
        "data": {"kind": "byte", "corpus": "dummy.txt", "val_fraction": 0.2},
        "train": {
            "total_tokens": 256, "batch_tokens": 64, "micro_batch_size": 2,
            "lr": 0.05, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 100, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    cfg = derive(intent)
    cfg.model.vocab_size = 257
    model = build_model(cfg.model, compute_dtype=torch.float32)
    opt_m = build_optimizer(model, cfg.train)

    moe = model._moe_modules[0]
    assert ensure_moe_bf16_shadows(moe) is True
    old_shadow_gate = moe._w_gate_bf16.clone()
    old_shadow_s_gu = moe._w_s_gu_bf16.clone()
    v_wg0 = moe.w_gate._version
    v_ws0 = moe.w_s_gate.weight._version
    v_wte0 = model.wte.weight._version

    x = torch.randint(0, 257, (2, 16), dtype=torch.long)
    y = torch.randint(0, 257, (2, 16), dtype=torch.long)
    opt_m.zero_grad(set_to_none=False)
    _, loss = model(x, y)
    loss.backward()
    # 故意不调用 model.post_step()，仅调 NorMuon.step()
    opt_m.step()

    assert moe.w_gate._version == v_wg0 + 1
    assert moe.w_s_gate.weight._version == v_ws0 + 1
    assert model.wte.weight._version == v_wte0 + 1

    # 影子在 ensure_moe_bf16_shadows 调用前仍为旧值，调用后应自动检测 _version 变化并原地刷新
    assert torch.equal(moe._w_gate_bf16, old_shadow_gate)
    assert ensure_moe_bf16_shadows(moe) is True
    assert torch.equal(moe._w_gate_bf16, moe.w_gate.to(torch.bfloat16))
    assert torch.equal(moe._w_s_gu_bf16[:moe.w_s_gate.weight.size(0)], moe.w_s_gate.weight.to(torch.bfloat16))
    assert not torch.equal(moe._w_gate_bf16, old_shadow_gate)
    assert not torch.equal(moe._w_s_gu_bf16, old_shadow_s_gu)


def test_cuda_graph_runner_records_stream_on_cuda_grad_scale_cpu(monkeypatch):
    """纯 CPU 桩校验 run_optimizer_and_post_step 在切换 capture_stream 前对 CUDA grad_scale 调 record_stream。"""
    import contextlib

    events: list[tuple[str, object]] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append((f"{self.name}.wait_stream", other.name))

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

        def record_stream(self, stream) -> None:
            events.append(("grad_scale.record_stream", stream.name))

    cur_s = _FakeStream("cur")
    cap_s = _FakeStream("cap")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: cur_s)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda pool: contextlib.nullcontext())

    m = nn.Linear(4, 4)
    cg = _CudaGraphMicroStep(m, device=torch.device("cpu"), target_shape=(2, 4), accum=1, enabled=False)
    cg.graphs[None] = object()  # type: ignore[assignment]
    cg.pool = object()
    cg.capture_stream = cap_s  # type: ignore[assignment]

    class _DummyOpt:
        def step(self, *, grad_scale=None):
            events.append(("opt.step", grad_scale is not None))

    gs = _FakeCudaTensor(torch.tensor(0.5))
    cg.run_optimizer_and_post_step(_DummyOpt(), lambda: events.append(("post_step", True)), grad_scale=gs)

    assert events == [
        ("cap.wait_stream", "cur"),
        ("grad_scale.record_stream", "cap"),
        ("opt.step", True),
        ("post_step", True),
        ("cur.wait_stream", "cap"),
    ]


# ---------------------------------------------------------------------------
# 6. 纯 CPU 离线 NVRTC sm_89 编译 + ELF64 0B 溢出 + 源码规范门禁（零 GPU 接触）
# ---------------------------------------------------------------------------

def test_nvrtc_offline_sm89_compile_zero_spill_and_source_contract():
    """纯 CPU 离线编译 fused_ops_nvrtc 全部 14 个模块（7 源 × BF16/FP32）至 sm_89 .cubin，
    并解析 ELF64 节表断言全部核函数 local_spill == 0B；同时校验源码工程红线。
    """
    src_path = Path(__file__).resolve().parents[1] / "src" / "fused_ops_nvrtc.py"
    src_text = src_path.read_text(encoding="utf-8")

    # 工程红线：禁止在 #define 宏体内使用 #pragma unroll
    for m in re.finditer(r"^\s*#define\b[^\n]*(?:\\\n[^\n]*)*", src_text, flags=re.MULTILINE):
        assert "#pragma unroll" not in m.group(0), f"#define 宏内禁用 #pragma unroll: {m.group(0)[:80]}"

    # 工程红线：二进制缓冲接口严格声明为 ctypes.c_void_p
    assert "nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]" in src_text
    assert "nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]" in src_text
    assert "cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]" in src_text

    # 纯 CPU 离线编译 sm_89 全部 20 个模块（10 源 × BF16/FP32）并解析 ELF64 `.nv.local.*` 断言 0B 溢出
    report = compile_all_kernels_offline(sm_major=8, sm_minor=9, dtypes=(1, 0), include_binaries=True)
    assert report["sm"] == "sm_89"
    modules = report["modules"]
    assert len(modules) == 23, f"期望 23 个模块，得到 {len(modules)}"
    for mod_name, item in modules.items():
        assert item["bin_kind"] == "cubin", (mod_name, item)
        assert item["bytes"] > 0, (mod_name, item)
        spills = _inspect_cubin_local_spills(item["binary"])
        assert spills == [], f"核模块 {mod_name} 存在本地内存溢出: {spills}"


# ---------------------------------------------------------------------------
# 7. GPU 数值对拍套件（默认跳过，严禁干扰正在运行的正式训练；RUN_GPU_TESTS=1 启用）
# ---------------------------------------------------------------------------

@_SKIP_GPU
def test_gpu_fused_ce_vocab_tile_and_grad_scale_parity():
    """GPU 数值对拍：方案 B Vocab-Tile CE vs Eager（含 grad_scale、no_grad、ignore_index）。"""
    dev = torch.device("cuda")
    torch.manual_seed(2026)
    N, D, V = 1024, 256, 8192
    x_ref = torch.randn(N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(V, D, device=dev, dtype=torch.float32, requires_grad=True)
    x_vt = x_ref.detach().clone().requires_grad_(True)
    w_vt = w_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (N,), device=dev)
    targets[::19] = -100

    scale = 1.0 / 4.0
    loss_ref = fused_cross_entropy_linear(x_ref, w_ref, targets, chunk_size=256, force_eager=True)
    (loss_ref * scale).backward()

    loss_vt = fused_cross_entropy_linear(x_vt, w_vt, targets, grad_scale=scale, vocab_tile=2048)
    loss_vt.backward()

    assert abs(loss_vt.item() - loss_ref.item()) < 5e-3
    assert (x_vt.grad.float() - x_ref.grad.float()).abs().max().item() < 5e-3
    assert (w_vt.grad.float() - w_ref.grad.float()).abs().max().item() < 5e-3

    with torch.no_grad():
        loss_ng = fused_cross_entropy_linear(x_vt.detach(), w_vt.detach(), targets, vocab_tile=2048)
        assert abs(loss_ng.item() - loss_ref.item()) < 5e-3


@_SKIP_GPU
def test_gpu_core_glue_and_rmsnorm_v2_parity():
    """GPU 数值对拍：AnchorRMSNorm v2 (D=32/128/256) 与 3 个 Core 胶水 NVRTC 核。"""
    dev = torch.device("cuda")
    torch.manual_seed(303)
    for D in (32, 128, 256):
        x1 = torch.randn(4, 16, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        y1 = fused_anchor_rmsnorm(x1, w1, force_eager=True)
        y2 = fused_anchor_rmsnorm(x2, w2)
        dy = torch.randn_like(y1)
        y1.backward(dy)
        y2.backward(dy)
        assert (y2.float() - y1.float()).abs().max().item() < 2e-2
        assert (x2.grad.float() - x1.grad.float()).abs().max().item() < 2e-2
        assert (w2.grad.float() - w1.grad.float()).abs().max().item() < 5e-2

    e1 = torch.randn(4, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    h1 = torch.randn(4, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
    e2 = e1.detach().clone().requires_grad_(True)
    h2 = h1.detach().clone().requires_grad_(True)
    yo1 = fused_anchor_orth_decay_nvrtc(e1, h1, 0.55, force_eager=True)
    yo2 = fused_anchor_orth_decay_nvrtc(e2, h2, 0.55)
    dy = torch.randn_like(yo1)
    yo1.backward(dy)
    yo2.backward(dy)
    assert (yo2.float() - yo1.float()).abs().max().item() < 2e-2
    assert (e2.grad.float() - e1.grad.float()).abs().max().item() < 3e-2
    assert (h2.grad.float() - h1.grad.float()).abs().max().item() < 3e-2

    ys1 = fused_soft_floor_norm_nvrtc(e1.detach().requires_grad_(True), h1.detach().requires_grad_(True), force_eager=True)
    ys2 = fused_soft_floor_norm_nvrtc(e1.detach().requires_grad_(True), h1.detach().requires_grad_(True))
    assert (ys2.float() - ys1.float()).abs().max().item() < 2e-2

    for is_first in (True, False):
        z1 = torch.randn(4, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        h_in1 = torch.randn(4, 16, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
        D_in1 = torch.rand(4, 16, 1, device=dev, dtype=torch.float32).add(0.5).requires_grad_(True)
        nw1 = torch.randn(256, device=dev, dtype=torch.float32, requires_grad=True)
        sw1 = torch.randn(1, 256, device=dev, dtype=torch.float32, requires_grad=True)
        z2 = z1.detach().clone().requires_grad_(True)
        h_in2 = h_in1.detach().clone().requires_grad_(True)
        D_in2 = D_in1.detach().clone().requires_grad_(True)
        nw2 = nw1.detach().clone().requires_grad_(True)
        sw2 = sw1.detach().clone().requires_grad_(True)
        hn1, dh1, dn1 = fused_infiloop_post_core_nvrtc(
            z1, h_in1, D_in1, nw1, sw1, is_first=is_first, force_eager=True,
        )
        hn2, dh2, dn2 = fused_infiloop_post_core_nvrtc(
            z2, h_in2, D_in2, nw2, sw2, is_first=is_first,
        )
        assert (hn2.float() - hn1.float()).abs().max().item() < 2e-2
        assert (dh2.float() - dh1.float()).abs().max().item() < 2e-2
        assert (dn2 - dn1).abs().max().item() < 2e-2

    # 保持旧 10 核接口与新 v2 核信息接口均可用且零溢出
    info_v1 = get_fused_ops_kernel_info(torch.bfloat16)
    assert len(info_v1["kernels"]) == 10
    info_v2 = get_fused_ops_v2_kernel_info(torch.bfloat16)
    assert all(k["local_spill_bytes"] == 0 for k in info_v2["kernels"].values())


@_SKIP_GPU
def test_gpu_normuon_fused_kernels_and_grad_scale_parity():
    """GPU 数值对拍：NorMuon NVRTC 融合核 + 折入 grad_scale 与 clip_grad_norm_ 等价。"""
    dev = torch.device("cuda")
    torch.manual_seed(404)

    def _build():
        torch.manual_seed(404)
        return [
            {
                "name": "muon_pc",
                "params": [
                    nn.Parameter(torch.randn(64, 128, device=dev)),
                    nn.Parameter(torch.randn(128, 64, device=dev)),
                    nn.Parameter(torch.randn(4, 64, 128, device=dev)),
                    nn.Parameter(torch.randn(4, 128, 64, device=dev)),
                ],
                "lr": 0.008, "base_lr": 0.008, "weight_decay": 0.1, "kind": "muon",
            },
            {
                "name": "adamw_mem_table",
                "params": [nn.Parameter(torch.randn(128, 64, device=dev))],
                "lr": 0.005, "base_lr": 0.005, "weight_decay": 0.0, "kind": "adamw",
            },
        ]

    g1, g2 = _build(), _build()
    opt1 = NorMuon(g1, lr=0.008, weight_decay=0.1)
    opt2 = NorMuon(g2, lr=0.008, weight_decay=0.1)
    ps1 = [p for g in g1 for p in g["params"]]
    ps2 = [p for g in g2 for p in g["params"]]

    for step_i in range(3):
        torch.manual_seed(700 + step_i)
        for p1, p2 in zip(ps1, ps2):
            grad = torch.randn_like(p1) * 3.0
            p1.grad = grad.clone()
            p2.grad = grad.clone()
        gn1 = _compute_grad_norm(ps1)
        gn2 = torch.nn.utils.clip_grad_norm_(ps2, 1.0)
        assert abs(gn1.item() - gn2.item()) < 1e-4
        clip_coef = torch.clamp(1.0 / (gn1 + 1e-6), max=1.0)
        opt1.step(grad_scale=clip_coef)
        opt2.step()

    for idx, (p1, p2) in enumerate(zip(ps1, ps2)):
        diff = (p1 - p2).abs()
        if idx < 4:
            # Muon BF16 5 阶 Polar Express 对 grad_scale 1e-7 舍入差偶发 1 ULP 半点翻转
            assert diff.max().item() < 5e-3, (idx, diff.max().item())
            assert diff.mean().item() < 5e-5, (idx, diff.mean().item())
        else:
            assert diff.max().item() < 1e-6, (idx, diff.max().item())
