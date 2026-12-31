# -*- coding: utf-8 -*-
"""优化器参数分组与 NorMuon / Fused AdamW 数值等价回归测试。"""
from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

import src.optim as optim_mod
from src.config import ModelConfig, TrainConfig
from src.model import build_model
from src.optim import NorMuon, _polar_express_5, _polar_express_5_batched, build_optimizer


def _train_cfg(optimizer: str = "adamw", lr: float = 1e-3) -> TrainConfig:
    return TrainConfig(
        total_tokens=1024, batch_tokens=256, micro_batch_size=2,
        lr=lr, warmup_steps=1, warmdown_ratio=0.5, final_lr_frac=0.1,
        grad_clip=1.0, weight_decay=0.1, log_every=1, seed=0, compute="bf16",
        num_steps=4, rows_per_batch=8, grad_accum_steps=4, optimizer=optimizer,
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


def test_dead_ctrl_prefixes_removed_and_unified_adamw_lr_scale():
    """验证死前缀 _CTRL_PREFIXES 已移除，且 adamw 三组统一使用 adamw_lr_scale。"""
    assert not hasattr(optim_mod, "_CTRL_PREFIXES")

    class RogueZoomNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(16, 16)
            self.zoom_proj = nn.Linear(16, 16, bias=False)

    # 旧死前缀 zoom_* 不再静默落入 adamw_ctrl，必须触发 MUON_ALLOWED_LEAVES 硬断言
    with pytest.raises(ValueError, match="白名单硬断言"):
        build_optimizer(RogueZoomNet(), _train_cfg(optimizer="normuon", lr=0.01))

    mc = ModelConfig(
        depth=6, sequence_len=32, aspect_ratio=32, head_dim=32,
        n_kv_heads=None, vocab_size=64, n_embd=64, n_head=2, n_head_kv=2,
        arch="loop_omni",
        loop_omni={
            "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
            "loop_steps": 2, "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
            "moe_shared": 1, "moe_shared_dim": 64, "moe_routed_pc": 4,
            "moe_routed_core": 8, "moe_routed_dim": 64, "moe_topk": 2,
            "tie_embeddings": False, "core_lr_scale": 0.5,
        },
    )
    m = build_model(mc, compute_dtype=torch.float32)
    m.cfg.adamw_lr_scale = 0.1
    opt = build_optimizer(m, _train_cfg(optimizer="normuon", lr=0.01))
    by_name = {g["name"]: g for g in opt.param_groups}
    assert by_name["adamw_embed"]["base_lr"] == pytest.approx(0.001)
    assert by_name["adamw_ctrl"]["base_lr"] == pytest.approx(0.001)
    assert by_name["adamw_nodcy"]["base_lr"] == pytest.approx(0.001)


# ---------------------------------------------------------------------------
# NorMuon 批量化 Polar Express / 融合 AdamW (wd>=0) / CWD 严格等价与状态契约测试
# ---------------------------------------------------------------------------

def _reference_normuon_step(opt: NorMuon) -> None:
    """逐参数循环参考实现（Muon 组 CWD；AdamW 组标准解耦权重衰减，对齐 _fused_adamw_）。"""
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
                    mm_fn, badd_fn = (torch.bmm, torch.baddbmm) if x.ndim == 3 else (torch.mm, torch.addmm)
                    for a_c, b_c, c_c in optim_mod._POLAR_EXPRESS_COEFFS:
                        a_mat = mm_fn(x, x.mT)
                        b_mat = badd_fn(a_mat, a_mat, a_mat, beta=b_c, alpha=c_c)
                        x = badd_fn(x, b_mat, x, beta=a_c, alpha=1.0)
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
                        p_f.mul_(1.0 - lr * wd)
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
        assert (ref - out).abs().max().item() < 5e-6


@pytest.mark.parametrize("dev_name", _available_devices())
def test_normuon_five_group_equivalence_and_state_contract(dev_name: str):
    """5 组 NorMuon（含 3D 专家展开、休眠/零梯度/非连续梯度、Muon CWD 与 fused AdamW wd>0）逐位等价且状态键/int step 完全兼容。"""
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
        is_cuda_muon = (dev_name == "cuda" and gf.get("kind") == "muon")
        for pf, pr in zip(gf["params"], gr["params"]):
            diff = (pf.float() - pr.float()).abs()
            if is_cuda_muon:
                # 5 阶 Polar Express (BF16) 对 1e-8 级 lerp FMA 差异偶发 1 ULP 半点翻转：单元素 <= 5e-3 且均值 < 5e-5
                assert diff.max().item() < 5e-3, (gf["name"], diff.max().item())
                assert diff.mean().item() < 5e-5, (gf["name"], diff.mean().item())
            else:
                assert diff.max().item() < 1e-6, gf["name"]
            sf = opt_fast.state.get(pf, {})
            sr = opt_ref.state.get(pr, {})
            assert list(sf.keys()) == list(sr.keys())
            for k in sf:
                if torch.is_tensor(sf[k]):
                    assert sf[k].dtype == sr[k].dtype == torch.float32
                    st_tol = 1e-4 if (is_cuda_muon and k == "row_var") else 1e-6
                    assert (sf[k] - sr[k]).abs().max().item() < st_tol, (gf["name"], k)
                else:
                    assert type(sf[k]) is int
                    assert sf[k] == sr[k]

    sd_fast = opt_fast.state_dict()
    sd_ref = opt_ref.state_dict()
    assert list(sd_fast["state"].keys()) == list(sd_ref["state"].keys())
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
def test_adamw_ctrl_fused_wd_parity(dev_name: str, monkeypatch):
    """验证 adamw_ctrl (wd>0) 与标准解耦 torch.optim.AdamW 逐位对拍，且 CUDA 上直走 torch._fused_adamw_。"""
    dev = torch.device(dev_name)
    torch.manual_seed(123)
    w0 = torch.randn(16, 32, device=dev, dtype=torch.float32)
    p_nm = nn.Parameter(w0.clone())
    p_ref = nn.Parameter(w0.clone())

    lr, wd = 0.05, 0.2
    opt_nm = NorMuon(
        [{"name": "adamw_ctrl", "params": [p_nm], "lr": lr, "base_lr": lr,
          "weight_decay": wd, "kind": "adamw"}],
        lr=lr, weight_decay=wd,
    )
    opt_ref = torch.optim.AdamW([p_ref], lr=lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=wd)

    fused_wds: list[float] = []
    if dev.type == "cuda" and hasattr(torch, "_fused_adamw_"):
        orig_fused = torch._fused_adamw_

        def _spy_fused(*args, **kwargs):
            fused_wds.append(float(kwargs.get("weight_decay", 0.0)))
            return orig_fused(*args, **kwargs)

        monkeypatch.setattr(torch, "_fused_adamw_", _spy_fused)

    for step_i in range(4):
        torch.manual_seed(700 + step_i)
        g = torch.randn_like(w0)
        p_nm.grad = g.clone()
        p_ref.grad = g.clone()
        opt_nm.step()
        opt_ref.step()

    assert (p_nm - p_ref).abs().max().item() < 1e-6
    if dev.type == "cuda" and hasattr(torch, "_fused_adamw_"):
        assert fused_wds == [wd] * 4, f"CUDA adamw_ctrl (wd>0) 未命中 torch._fused_adamw_: {fused_wds}"


@pytest.mark.parametrize("dev_name", _available_devices())
def test_muon_preserves_cautious_weight_decay(dev_name: str):
    """验证 Muon 骨干组仍严格保持 Cautious Weight Decay（upd * p <= 0 时不施加衰减）。"""
    dev = torch.device(dev_name)
    eye = torch.eye(4, device=dev, dtype=torch.float32)
    p_neg = nn.Parameter(2.0 * eye.clone())
    p_pos = nn.Parameter(2.0 * eye.clone())
    lr, wd = 0.1, 0.5
    opt = NorMuon(
        [{"name": "muon_pc", "params": [p_neg, p_pos], "lr": lr, "base_lr": lr,
          "weight_decay": wd, "kind": "muon"}],
        lr=lr, weight_decay=wd,
    )
    # 梯度为 ∓I 时，正交化与行方差归一后的更新 upd 也严格沿 ∓I 方向：
    # p_neg 对角元 upd<0 且 p>0 -> CWD 掩码=0（不衰减）；p_pos 对角元 upd>0 且 p>0 -> CWD 掩码=1（施加衰减）。
    p_neg.grad = -eye.clone()
    p_pos.grad = eye.clone()
    opt.step()

    diag_neg = torch.diagonal(p_neg).mean().item()
    diag_pos = torch.diagonal(p_pos).mean().item()
    # 若无 CWD（标准解耦衰减），diag_neg - 2.0 应比 2.0 - diag_pos 小 2 * lr * wd * 2.0 = 0.2
    # 有 CWD 时：diag_neg = 2.0 + lr * u，diag_pos = 2.0 - lr * wd * 2.0 - lr * u，二者之和 = 4.0 - lr * wd * 2.0
    assert diag_neg > 2.0
    assert abs((diag_neg + diag_pos) - (4.0 - lr * wd * 2.0)) < 1e-4


def test_lr_multiplier_single_source_and_ddp_dead_function_removed():
    """验证 optim.lr_multiplier 与 ddp_utils.compute_lr_multiplier 共享单一真源，且死函数 get_local_rank 已删除。"""
    import src.ddp_utils as ddp_utils

    assert not hasattr(ddp_utils, "get_local_rank")
    assert optim_mod.lr_multiplier is ddp_utils.compute_lr_multiplier
    assert optim_mod.compute_lr_multiplier is optim_mod.lr_multiplier
    assert optim_mod.wsd_lr_multiplier is ddp_utils.wsd_lr_multiplier
    assert optim_mod.cosine_lr_multiplier is ddp_utils.cosine_lr_multiplier
    assert optim_mod.wsd_decay_start_step is ddp_utils.wsd_decay_start_step
    assert optim_mod.lr_phase is ddp_utils.lr_phase

    for sched, extra in (
        ("linear", {"warmdown_ratio": 0.5}),
        ("cosine", {"warmdown_ratio": 0.0}),
        ("wsd", {"warmdown_ratio": 0.25}),
        ("wsd", {"wsd_decay_steps": 4}),
        ("wsd", {"wsd_decay_ratio": 0.3}),
        ("wsd", {"wsd_stable_ratio": 0.5}),
    ):
        cfg = TrainConfig(
            total_tokens=20 * 256, batch_tokens=256, micro_batch_size=2,
            lr=1e-3, warmup_steps=4, warmdown_ratio=extra.get("warmdown_ratio", 0.25),
            final_lr_frac=0.1, grad_clip=1.0, weight_decay=0.1, log_every=1,
            seed=0, compute="bf16", num_steps=20, rows_per_batch=8,
            grad_accum_steps=4, optimizer="adamw", lr_schedule=sched,
            wsd_decay_steps=extra.get("wsd_decay_steps"),
            wsd_decay_ratio=extra.get("wsd_decay_ratio"),
            wsd_stable_ratio=extra.get("wsd_stable_ratio"),
        )
        for s in range(20):
            assert optim_mod.lr_multiplier(s, cfg, start_frac=0.2) == pytest.approx(
                ddp_utils.compute_lr_multiplier(s, cfg, start_frac=0.2)
            )
        assert optim_mod.lr_multiplier(19, cfg) == pytest.approx(0.1)


def test_v4_geometric_param_grouping_and_whitelist():
    """验证 Loop-Omni v0.4.0 全几何金字塔剩余参数（w_loop/w_loop_meta/raw_w_beta_loop/w_w/sink_sigma/ssmax_gamma/theta_raw/beta0/beta1 等）精确落入对应 NorMuon/AdamW 参数组。"""

    class _MockSlotAttn(nn.Module):
        def __init__(self, d: int = 32, h: int = 4, dh: int = 8) -> None:
            super().__init__()
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.w_gate = nn.Linear(d, d, bias=False)
            self.w_w = nn.Linear(d, h, bias=True)
            self.sink_sigma = nn.Parameter(torch.full((h,), -2.0))
            self.ssmax_gamma = nn.Parameter(torch.zeros(h))
            self.q_raw_proj = nn.Parameter(torch.randn(h, dh, dh))
            self.g_raw = nn.Linear(d, d, bias=True)
            self.theta_raw = nn.Parameter(torch.full((h,), -2.0))
            self.beta0 = nn.Parameter(torch.ones(h))
            self.beta1 = nn.Parameter(torch.ones(h))

    class _MockKdaAttn(nn.Module):
        def __init__(self, d: int = 32, h: int = 4) -> None:
            super().__init__()
            self.wq = nn.Linear(d, d, bias=False)
            self.w_beta = nn.Linear(d, h, bias=True)
            self.q_conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)
            self.a_log = nn.Parameter(torch.zeros(h))

    class _MockBlock(nn.Module):
        def __init__(self, attn: nn.Module) -> None:
            super().__init__()
            self.attn = attn
            self.norm = nn.LayerNorm(32)

    class _MockDynPKM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.values = nn.Linear(16, 32, bias=False)
            self.k_proj = nn.Linear(32, 16, bias=False)

    class _MockV4Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._is_loop_omni_v4 = True
            self.wte = nn.Embedding(64, 32)
            self.prelude = nn.ModuleList([_MockBlock(_MockKdaAttn()), _MockBlock(_MockKdaAttn()), _MockBlock(_MockKdaAttn())])
            self.core = nn.ModuleList([_MockBlock(_MockSlotAttn()), _MockBlock(_MockKdaAttn())])
            self.coda = nn.ModuleList([_MockBlock(_MockKdaAttn())])
            self.w_raw_mqa = nn.Linear(32, 16, bias=False)
            self.dyn_pkm = _MockDynPKM()
            self.w_loop = nn.Linear(64, 1, bias=False)
            self.w_loop_meta = nn.Parameter(torch.zeros(3))
            self.raw_alpha_loop = nn.Parameter(torch.tensor(math.log(math.exp(0.35) - 1.0)))
            self.raw_w_beta_loop = nn.Parameter(torch.tensor(0.5413))
            self.sleep_w_teach = nn.Linear(32, 32, bias=False)
            self.coord_mlp = nn.Linear(4, 32, bias=True)
            # 一阶控制阈值均为 buffer，绝不进入优化器
            self.register_buffer("b_ctrl_loop", torch.tensor(1.6))
            self.register_buffer("tau_cold", torch.tensor(1.0))
            self.register_buffer("tau_hot", torch.tensor(1.0))
            self.register_buffer("tau_bw", torch.tensor(-1.5))

    m = _MockV4Model()
    opt = build_optimizer(m, _train_cfg(optimizer="normuon", lr=0.008))
    id_to_group = {
        id(p): g["name"]
        for g in opt.param_groups
        for p in g["params"]
    }
    by_name = {n: id_to_group[id(p)] for n, p in m.named_parameters() if p.requires_grad}

    assert by_name["wte.weight"] == "adamw_embed"
    assert by_name["dyn_pkm.values.weight"] == "adamw_mem_table"
    assert by_name["dyn_pkm.k_proj.weight"] == "adamw_ctrl"

    assert "raw_alpha_loop" in optim_mod._V4_FORBIDDEN_MUON_SEGMENTS
    # 骨干矩阵入 muon_pc / muon_core
    assert by_name["prelude.0.attn.wq.weight"] == "muon_pc"
    assert by_name["core.0.attn.wq.weight"] == "muon_core"
    assert by_name["core.0.attn.w_gate.weight"] == "muon_core"
    assert by_name["core.0.attn.q_raw_proj"] == "muon_core"
    assert by_name["core.0.attn.g_raw.weight"] == "muon_core"
    assert by_name["coda.0.attn.wq.weight"] == "muon_pc"
    assert by_name["w_raw_mqa.weight"] == "muon_pc"

    # 2D 控制头入 adamw_ctrl (wd=0.01)
    for ctrl_2d in (
        "w_loop.weight",
        "core.0.attn.w_w.weight",
        "prelude.0.attn.w_beta.weight",
        "core.1.attn.w_beta.weight",
        "coda.0.attn.w_beta.weight",
        "sleep_w_teach.weight",
        "coord_mlp.weight",
    ):
        assert by_name[ctrl_2d] == "adamw_ctrl", f"{ctrl_2d} -> {by_name[ctrl_2d]}"

    # 0D/1D 标量、偏置、Norm、Conv 入 adamw_nodcy (wd=0.0)
    for nodcy_p in (
        "w_loop_meta",
        "raw_alpha_loop",
        "raw_w_beta_loop",
        "core.0.attn.w_w.bias",
        "core.0.attn.g_raw.bias",
        "core.0.attn.sink_sigma",
        "core.0.attn.ssmax_gamma",
        "core.0.attn.theta_raw",
        "core.0.attn.beta0",
        "core.0.attn.beta1",
        "prelude.0.attn.w_beta.bias",
        "prelude.0.attn.q_conv.weight",
        "prelude.0.attn.a_log",
        "coda.0.attn.a_log",
        "coord_mlp.bias",
    ):
        assert by_name[nodcy_p] == "adamw_nodcy", f"{nodcy_p} -> {by_name[nodcy_p]}"

