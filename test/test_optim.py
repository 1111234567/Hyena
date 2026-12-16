# -*- coding: utf-8 -*-
"""优化器参数分组测试：确保 wte / nn.Embedding / lm_head 全部归入无衰减嵌入组。"""
from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from src.config import ModelConfig, TrainConfig
from src.model import build_model
from src.optim import NorMuon, _polar_express_5, _polar_express_5_batched, build_optimizer


def _train_cfg() -> TrainConfig:
    return TrainConfig(
        total_tokens=1024, batch_tokens=256, micro_batch_size=2,
        lr=1e-3, warmup_steps=1, warmdown_ratio=0.5, final_lr_frac=0.1,
        grad_clip=1.0, weight_decay=0.1, log_every=1, seed=0, compute="bf16",
        num_steps=4, rows_per_batch=8, grad_accum_steps=4,
    )


def test_gpt_wte_and_lm_head_in_embed_group():
    mc = ModelConfig(
        depth=2, sequence_len=32, aspect_ratio=64, head_dim=64,
        n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2, n_head_kv=2,
    )
    model = build_model(mc, compute_dtype=torch.float32)
    opt = build_optimizer(model, _train_cfg())

    matrix_ids = {id(p) for p in opt.param_groups[0]["params"]}
    embed_ids = {id(p) for p in opt.param_groups[1]["params"]}
    scalar_ids = {id(p) for p in opt.param_groups[2]["params"]}

    assert id(model.wte.weight) in embed_ids
    assert id(model.lm_head.weight) in embed_ids
    assert id(model.wte.weight) not in matrix_ids
    assert id(model.lm_head.weight) not in matrix_ids
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0
    assert opt.param_groups[2]["weight_decay"] == 0.0
    assert len(matrix_ids) > 0
    assert len(matrix_ids | embed_ids | scalar_ids) == sum(1 for _ in model.parameters())


def test_custom_embedding_module_routed_to_embed_group():
    class CustomNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_codebook = nn.Embedding(64, 16)
            self.proj = nn.Linear(16, 16, bias=True)

    net = CustomNet()
    opt = build_optimizer(net, _train_cfg())
    matrix_ids = {id(p) for p in opt.param_groups[0]["params"]}
    embed_ids = {id(p) for p in opt.param_groups[1]["params"]}
    scalar_ids = {id(p) for p in opt.param_groups[2]["params"]}

    assert id(net.audio_codebook.weight) in embed_ids
    assert id(net.proj.weight) in matrix_ids
    assert id(net.proj.bias) in scalar_ids


# ---------------------------------------------------------------------------
# NorMuon 批量化 Polar Express / 融合 AdamW / CWD 严格等价与状态契约测试
# ---------------------------------------------------------------------------

def _reference_normuon_step(opt: NorMuon) -> None:
    """原逐参数循环参考实现（用于校验批量化 / fused / _foreach 严格数学等价）。"""
    with torch.no_grad():
        for group in opt.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            kind = group.get("kind", "muon")
            if kind == "muon":
                mom = float(group.get("momentum", 0.95))
                beta2 = float(group.get("beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None or p.ndim < 2:
                        continue
                    g = p.grad.detach().float()
                    st = opt.state[p]
                    if len(st) == 0:
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        st["row_var"] = torch.ones((*p.shape[:-1], 1), dtype=torch.float32, device=p.device)
                    buf = st["momentum_buffer"]
                    buf.lerp_(g, 1.0 - mom)
                    m = g.lerp(buf, mom)

                    transposed = m.size(-2) > m.size(-1)
                    x = m.mT if transposed else m
                    x = x.to(dtype=torch.bfloat16 if x.is_cuda else torch.float32)
                    norm = x.norm(dim=(-2, -1), keepdim=True)
                    x = x / (norm * 1.02 + 1e-7)
                    for _ in range(5):
                        a_mat = x @ x.mT
                        b_mat = -4.7750 * a_mat + 2.0315 * (a_mat @ a_mat)
                        x = 3.4445 * x + b_mat @ x
                    o_f = (x.mT if transposed else x).float()

                    v_row = st["row_var"]
                    row_sq = (o_f * o_f).mean(dim=-1, keepdim=True)
                    v_row.lerp_(row_sq, 1.0 - beta2)

                    o_norm = o_f * torch.rsqrt(v_row + 1e-10)
                    raw_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                    cur_norm = o_norm.norm(dim=(-2, -1), keepdim=True)
                    aspect = math.sqrt(max(1.0, p.size(-2) / max(1, p.size(-1))))
                    upd = o_norm * (raw_norm / cur_norm.clamp_min(1e-8)) * aspect

                    p_f = p.data.float()
                    if wd > 0.0:
                        mask = (upd * p_f) > 0.0
                        p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
                    p_f.add_(upd, alpha=-lr)
                    p.data.copy_(p_f.to(dtype=p.dtype))
            else:
                b1, b2 = group.get("adamw_betas", (0.9, 0.95))
                eps = float(group.get("adamw_eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = opt.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    exp_avg.lerp_(g, 1.0 - b1)
                    exp_avg_sq.lerp_(g * g, 1.0 - b2)
                    bc1 = 1.0 - (b1 ** t)
                    bc2 = 1.0 - (b2 ** t)
                    upd = (exp_avg / bc1) / ((exp_avg_sq / bc2).sqrt() + eps)

                    p_f = p.data.float()
                    if wd > 0.0:
                        mask = (upd * p_f) > 0.0
                        p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
                    p_f.add_(upd, alpha=-lr)
                    p.data.copy_(p_f.to(dtype=p.dtype))


def _available_devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("dev_name", _available_devices())
def test_polar_express_5_batched_matches_single(dev_name: str):
    """批量 bmm Polar Express 与逐矩阵迭代在方阵 / 宽阵 / 高阵 / 3D 堆栈上严格等价。"""
    dev = torch.device(dev_name)
    torch.manual_seed(7)
    for m, n in [(64, 64), (32, 64), (64, 32), (48, 64)]:
        xs = [torch.randn(m, n, device=dev, dtype=torch.float32) for _ in range(5)]
        ref = torch.stack([_polar_express_5(x).float() for x in xs], dim=0)
        stacked = torch.stack(xs, dim=0)
        orig_copy = stacked.clone()
        out = _polar_express_5_batched(stacked, inplace=False).float()
        assert torch.equal(stacked, orig_copy)
        assert (ref - out).abs().max().item() < 1e-6


@pytest.mark.parametrize("dev_name", _available_devices())
def test_normuon_five_group_equivalence_and_state_contract(dev_name: str):
    """5 组 NorMuon（含 3D 专家展开、休眠/零梯度/非连续梯度、CWD 与 fused AdamW）逐位等价且状态键/int step 完全兼容。"""
    dev = torch.device(dev_name)

    def _build_five_groups():
        torch.manual_seed(2026)
        muon_pc = [
            nn.Parameter(torch.randn(64, 64, device=dev)),
            nn.Parameter(torch.randn(6, 64, 64, device=dev)),
            nn.Parameter(torch.randn(32, 64, device=dev)),
            nn.Parameter(torch.randn(64, 32, device=dev)),
            nn.Parameter(torch.randn(32, 64, device=dev)),   # 休眠 (grad is None)
            nn.Parameter(torch.randn(64, 64, device=dev)),   # 零梯度
        ]
        muon_core = [
            nn.Parameter(torch.randn(64, 64, device=dev)),
            nn.Parameter(torch.randn(8, 64, 64, device=dev)),
            nn.Parameter(torch.randn(64, 32, device=dev, dtype=torch.bfloat16)),
        ]
        adamw_embed = [nn.Parameter(torch.randn(128, 64, device=dev))]
        adamw_ctrl = [
            nn.Parameter(torch.randn(8, 64, device=dev)),
            nn.Parameter(torch.randn(4, 64, device=dev)),    # 第 1 步休眠，第 2 步苏醒（混合 step）
            nn.Parameter(torch.randn(16, 32, device=dev)),
        ]
        adamw_nodcy = [
            nn.Parameter(torch.randn(64, device=dev)),
            nn.Parameter(torch.randn(64, 1, 4, device=dev)),
            nn.Parameter(torch.tensor(0.5, device=dev)),     # 0D 标量
            nn.Parameter(torch.randn(32, device=dev)),       # 零梯度
            nn.Parameter(torch.randn(16, 16, device=dev)),   # 非连续梯度测试
        ]
        return [
            {"name": "muon_pc", "params": muon_pc, "lr": 0.008, "base_lr": 0.008, "weight_decay": 0.1, "kind": "muon"},
            {"name": "muon_core", "params": muon_core, "lr": 0.004, "base_lr": 0.004, "weight_decay": 0.1, "kind": "muon"},
            {"name": "adamw_embed", "params": adamw_embed, "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.0, "kind": "adamw"},
            {"name": "adamw_ctrl", "params": adamw_ctrl, "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.01, "kind": "adamw"},
            {"name": "adamw_nodcy", "params": adamw_nodcy, "lr": 0.001, "base_lr": 0.001, "weight_decay": 0.0, "kind": "adamw"},
        ]

    g_fast = _build_five_groups()
    g_ref = _build_five_groups()
    opt_fast = NorMuon(g_fast, lr=0.008, weight_decay=0.1)
    opt_ref = NorMuon(g_ref, lr=0.008, weight_decay=0.1)

    for step_i in range(3):
        torch.manual_seed(500 + step_i)
        for gf, gr in zip(g_fast, g_ref):
            for idx, (pf, pr) in enumerate(zip(gf["params"], gr["params"])):
                if gf["name"] == "muon_pc" and idx == 4:
                    pf.grad = None
                    pr.grad = None
                elif gf["name"] == "muon_pc" and idx == 5:
                    pf.grad = torch.zeros_like(pf)
                    pr.grad = torch.zeros_like(pr)
                elif gf["name"] == "adamw_ctrl" and idx == 1 and step_i == 0:
                    pf.grad = None
                    pr.grad = None
                elif gf["name"] == "adamw_nodcy" and idx == 3:
                    pf.grad = torch.zeros_like(pf)
                    pr.grad = torch.zeros_like(pr)
                elif gf["name"] == "adamw_nodcy" and idx == 4:
                    g = torch.randn_like(pf).t()
                    assert not g.is_contiguous()
                    pf.grad = g.clone().t().t()
                    pr.grad = g.clone().t().t()
                else:
                    g = torch.randn_like(pf)
                    pf.grad = g.clone()
                    pr.grad = g.clone()
        opt_fast.step()
        _reference_normuon_step(opt_ref)

    for gf, gr in zip(g_fast, g_ref):
        for pf, pr in zip(gf["params"], gr["params"]):
            assert (pf.float() - pr.float()).abs().max().item() < 1e-6, gf["name"]
            sf = opt_fast.state.get(pf, {})
            sr = opt_ref.state.get(pr, {})
            assert list(sf.keys()) == list(sr.keys())
            for k in sf:
                if torch.is_tensor(sf[k]):
                    assert sf[k].dtype == sr[k].dtype == torch.float32
                    assert (sf[k] - sr[k]).abs().max().item() < 1e-6, (gf["name"], k)
                else:
                    assert type(sf[k]) is int
                    assert sf[k] == sr[k]

    sd_fast = opt_fast.state_dict()
    sd_ref = opt_ref.state_dict()
    assert list(sd_fast["state"].keys()) == list(sd_ref["state"].keys())
    # 验证 state_dict 续训往返（深拷贝模拟磁盘 save/load 隔离引用）：加载后再走一步仍逐位对齐
    g_res = _build_five_groups()
    for gr, gf in zip(g_res, g_fast):
        for pr, pf in zip(gr["params"], gf["params"]):
            pr.data.copy_(pf.data)
    opt_res = NorMuon(g_res, lr=0.008, weight_decay=0.1)
    opt_res.load_state_dict(copy.deepcopy(sd_fast))
    torch.manual_seed(999)
    for gf, gr in zip(g_fast, g_res):
        for pf, pr in zip(gf["params"], gr["params"]):
            g = torch.randn_like(pf)
            pf.grad = g.clone()
            pr.grad = g.clone()
    opt_fast.step()
    opt_res.step()
    for gf, gr in zip(g_fast, g_res):
        for pf, pr in zip(gf["params"], gr["params"]):
            assert (pf.float() - pr.float()).abs().max().item() < 1e-6


@pytest.mark.parametrize("dev_name", _available_devices())
def test_adamw_ctrl_preserves_cautious_weight_decay(dev_name: str):
    """严防偷换 Cautious Weight Decay：当 upd * p <= 0 时权重衰减必须被掩码关闭。"""
    dev = torch.device(dev_name)
    # p > 0 且 g < 0 => upd < 0 => upd * p < 0 => CWD 掩码为 0（不施加 wd）
    # p > 0 且 g > 0 => upd > 0 => upd * p > 0 => CWD 掩码为 1（施加 -lr * wd * p）
    p_neg = nn.Parameter(torch.tensor([[2.0, 2.0]], device=dev, dtype=torch.float32))
    p_pos = nn.Parameter(torch.tensor([[2.0, 2.0]], device=dev, dtype=torch.float32))
    lr = 0.1
    wd = 0.5
    opt = NorMuon(
        [{"name": "adamw_ctrl", "params": [p_neg, p_pos], "lr": lr, "base_lr": lr,
          "weight_decay": wd, "kind": "adamw"}],
        lr=lr, weight_decay=wd,
    )
    p_neg.grad = torch.tensor([[-1.0, -1.0]], device=dev, dtype=torch.float32)
    p_pos.grad = torch.tensor([[1.0, 1.0]], device=dev, dtype=torch.float32)
    opt.step()

    # 第 1 步 g=±1 时 m_hat/sqrt(v_hat)≈±1.0：
    # p_neg: upd ≈ -1.0, mask=0 => p ≈ 2.0 - lr * (-1.0) = 2.1（若错用标准 AdamW 会衰减到 2.0）
    assert abs(p_neg[0, 0].item() - 2.1) < 1e-5
    # p_pos: upd ≈ +1.0, mask=1 => p ≈ 2.0 - lr * wd * 2.0 - lr * 1.0 = 1.8
    assert abs(p_pos[0, 0].item() - 1.8) < 1e-5
