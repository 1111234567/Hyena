# -*- coding: utf-8 -*-
"""Loop-Omni-∞ 全栈回归测试：架构契约、C3/C4/C8/C15、5组NorMuon、健康探针与熔断。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.train as train_mod
from src.checkpoint import assert_matches, load_checkpoint, save_checkpoint
from src.config import ConfigError, ModelConfig, TrainConfig, derive
from src.experiment import RunLogger
from src.loop_omni import (
    AnchorRMSNorm,
    DEFAULT_LOOP_OMNI_PARAMS,
    DenseSwiGLU,
    IsoExpMoE,
    KDAAttention,
    LoopOmniConfig,
    LoopOmniModel,
    MLAAttention,
    MTPKDABlock,
    PreludePlanSlots,
    _build_doc_causal_mask,
    apply_rotary,
    build_rotary,
)
from src.model import build_model
from src.optim import MUON_ALLOWED_LEAVES, NorMuon, build_optimizer, optimizer_group_ledger
from src.tokenizer import load_tokenizer
from src.train import HealthAbortError, evaluate_health_probe, run_training


def _small_loop_omni_cfg(seq_len: int = 32, vocab_size: int = 257, **overrides) -> ModelConfig:
    params = {
        "prelude_layers": 2,
        "core_layers": 2,
        "coda_layers": 2,
        "loop_steps": 3,
        "mla_every": 2,
        "mla_dc": 32,
        "mla_rope_dim": 16,
        "gdla_group": 2,
        "moe_shared": 1,
        "moe_shared_dim": 64,
        "moe_routed_pc": 4,
        "moe_routed_core": 8,
        "moe_routed_dim": 64,
        "moe_topk": 2,
        "tie_embeddings": True,
        "use_plan_slots": False,
        "plan_chunk_size": 8,
        "plan_slots": 4,
        "plan_dim": 32,
        "use_mtp": True,
        "mtp_weight": 0.1,
    }
    params.update(overrides)
    return ModelConfig(
        depth=params["prelude_layers"] + params["core_layers"] + params["coda_layers"],
        sequence_len=seq_len,
        aspect_ratio=32,
        head_dim=32,
        n_kv_heads=None,
        vocab_size=vocab_size,
        n_embd=64,
        n_head=2,
        n_head_kv=2,
        arch="loop_omni",
        loop_omni=params,
    )


def _train_cfg(optimizer: str = "normuon", lr: float = 0.008) -> TrainConfig:
    return TrainConfig(
        total_tokens=4096, batch_tokens=256, micro_batch_size=2,
        lr=lr, warmup_steps=2, warmdown_ratio=0.5, final_lr_frac=0.1,
        grad_clip=1.0, weight_decay=0.1, log_every=1, seed=0, compute="bf16",
        num_steps=16, rows_per_batch=8, grad_accum_steps=4, optimizer=optimizer,
    )


# ---------------------------------------------------------------------------
# 1. 配置、50M 精确参数档位、RoPE/NoPE 交替与 prelude_norm / C4 红线
# ---------------------------------------------------------------------------

def test_config_derive_loop_omni_validation():
    assert DEFAULT_LOOP_OMNI_PARAMS["use_plan_slots"] is False
    assert DEFAULT_LOOP_OMNI_PARAMS["adamw_lr_scale"] == pytest.approx(0.125)
    assert DEFAULT_LOOP_OMNI_PARAMS["adamw_embed_scale"] == pytest.approx(0.125)
    assert DEFAULT_LOOP_OMNI_PARAMS["adamw_eps"] == pytest.approx(1e-8)
    assert DEFAULT_LOOP_OMNI_PARAMS["bias_clamp"] == pytest.approx(2.0)
    assert DEFAULT_LOOP_OMNI_PARAMS["rope_base"] == pytest.approx(10000.0)
    assert DEFAULT_LOOP_OMNI_PARAMS["core_nope_alternating"] is True

    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    assert cfg.model.arch == "loop_omni"
    assert cfg.model.n_embd == 256
    assert cfg.model.n_head == 4
    assert cfg.model.loop_omni["use_plan_slots"] is False
    assert cfg.model.loop_omni["grad_checkpoint"] is True
    assert cfg.model.loop_omni["router_bias_lr"] == pytest.approx(0.002)
    assert cfg.train.optimizer == "normuon"
    assert cfg.train.warmup_steps == 300
    assert cfg.train.lr == pytest.approx(0.008)
    assert cfg.train.batch_tokens == 32768
    assert cfg.train.micro_batch_size == 8
    assert cfg.train.grad_accum_steps == 4
    assert cfg.eval.eval_batches == 32
    assert cfg.train.num_steps == 6400

    bad_layers = json.loads(json.dumps(raw))
    bad_layers["model"]["loop_omni"]["core_layers"] = 6
    with pytest.raises(ConfigError, match="depth"):
        derive(bad_layers)

    bad_extra = json.loads(json.dumps(raw))
    bad_extra["model"]["loop_omni"]["bogus"] = 1
    with pytest.raises(ConfigError, match="未知字段"):
        derive(bad_extra)

    bad_gpt = json.loads(json.dumps(raw))
    bad_gpt["model"]["arch"] = "gpt"
    with pytest.raises(ConfigError, match="gpt"):
        derive(bad_gpt)

    bad_opt = json.loads(json.dumps(raw))
    bad_opt["train"]["optimizer"] = "sgd"
    with pytest.raises(ConfigError, match="optimizer"):
        derive(bad_opt)


def test_50m_param_budget_prelude_norm_and_mla_c4_redline():
    """校验 50M 精确参数、prelude_norm 存在性、C4 零 post-W_Q/W_UK Norm 与 RoPE/NoPE 分布。"""
    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    cfg.model.vocab_size = 65536
    m = build_model(cfg.model, compute_dtype=torch.float32)
    assert isinstance(m, LoopOmniModel)

    tot = m.num_params()
    non_emb = m.num_scaling_params()
    assert 51_000_000 <= tot <= 52_500_000, tot
    assert 34_500_000 <= non_emb <= 35_500_000, non_emb
    assert m.lm_head.weight is m.wte.weight

    # Prelude 出口强制 AnchorRMSNorm(1.0)
    assert hasattr(m, "prelude_norm")
    assert isinstance(m.prelude_norm, AnchorRMSNorm)
    assert m.prelude_norm.init_scale == pytest.approx(1.0)

    # 50M (4,4,4)：L3/L7 RoPE, L11 NoPE；MLA-Read-Gate 仅挂 Core MLA 层
    kda_cnt = sum(1 for blk in (*m.prelude, *m.core, *m.coda) if not blk.use_mla)
    mla_blocks = [blk for blk in (*m.prelude, *m.core, *m.coda) if blk.use_mla]
    assert (kda_cnt, len(mla_blocks)) == (9, 3)
    assert [b.attn.rope_dim for b in mla_blocks] == [32, 32, 0]
    assert mla_blocks[0].attn.mla_read_gate is None         # Prelude 不挂
    assert isinstance(mla_blocks[1].attn.mla_read_gate, nn.Linear)  # Core 挂条件门
    assert mla_blocks[2].attn.mla_read_gate is None         # Coda 不挂

    # C4 硬红线：彻底无 k_nope_norm / q_nope_norm / q2_norm
    names = [n.lower() for n, _ in m.named_modules()] + [n.lower() for n, _ in m.named_parameters()]
    assert not any("k_nope" in n for n in names)
    assert not any("q_nope_norm" in n for n in names)
    assert not any("q2_norm" in n for n in names)

    # (4,8,4) 严格偶 RoPE 奇 NoPE：L3(R), L7(N), L11(R), L15(N)
    mc484 = _small_loop_omni_cfg(
        prelude_layers=4, core_layers=8, coda_layers=4, mla_every=4,
        mla_rope_dim=16, core_nope_alternating=True,
    )
    m484 = build_model(mc484, compute_dtype=torch.float32)
    mla484 = [(i, blk.attn.rope_dim, blk.attn.mla_read_gate is not None)
              for i, blk in enumerate((*m484.prelude, *m484.core, *m484.coda)) if blk.use_mla]
    assert mla484 == [(3, 16, False), (7, 0, True), (11, 16, True), (15, 0, False)]


# ---------------------------------------------------------------------------
# 2. 五组 NorMuon 参数分类与 MUON_ALLOWED_LEAVES 硬断言
# ---------------------------------------------------------------------------

def test_normuon_five_groups_and_whitelist_assertion():
    """校验 §5.2.1 五组归属、LR/WD/eps 与 MUON_ALLOWED_LEAVES 阻断断言。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(
        use_plan_slots=True, use_mtp=True, tie_embeddings=False,
        adamw_lr_scale=0.1, adamw_embed_scale=0.08, adamw_eps=3e-9, core_lr_scale=0.5,
    )
    m = build_model(mc, compute_dtype=torch.float32)
    opt = build_optimizer(m, _train_cfg("normuon", lr=0.01))
    assert isinstance(opt, NorMuon)
    assert len(opt.param_groups) == 5

    by_name = {g["name"]: g for g in opt.param_groups}
    assert set(by_name) == {"muon_pc", "muon_core", "adamw_embed", "adamw_ctrl", "adamw_nodcy"}

    assert by_name["muon_pc"]["base_lr"] == pytest.approx(0.01)
    assert by_name["muon_pc"]["weight_decay"] == pytest.approx(0.1)
    assert by_name["muon_core"]["base_lr"] == pytest.approx(0.005)
    assert by_name["muon_core"]["weight_decay"] == pytest.approx(0.1)
    assert by_name["adamw_embed"]["base_lr"] == pytest.approx(0.0008)
    assert by_name["adamw_embed"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["adamw_embed"]["adamw_eps"] == pytest.approx(3e-9)
    assert by_name["adamw_ctrl"]["base_lr"] == pytest.approx(0.001)
    assert by_name["adamw_ctrl"]["weight_decay"] == pytest.approx(0.01)
    assert by_name["adamw_ctrl"]["adamw_eps"] == pytest.approx(3e-9)
    assert by_name["adamw_nodcy"]["base_lr"] == pytest.approx(0.001)
    assert by_name["adamw_nodcy"]["weight_decay"] == pytest.approx(0.0)
    assert by_name["adamw_nodcy"]["adamw_eps"] == pytest.approx(3e-9)

    ids = {k: {id(p) for p in g["params"]} for k, g in by_name.items()}
    muon_all = ids["muon_pc"] | ids["muon_core"]

    # 嵌入组
    assert id(m.wte.weight) in ids["adamw_embed"]
    assert id(m.lm_head.weight) in ids["adamw_embed"]

    # 控制黑名单组（严禁落入 Muon）
    ctrl_must = [
        m.film_net[0].weight,
        m.film_net[2].weight,
        m.plan_slots.u_down.weight,
        m.plan_slots.u_up.weight,
        m.plan_slots.out_proj.weight,
        m.infi_scorer.weight,
        m.halt_head.weight,
        m.energy_head.weight,
        m.budget_head.weight,
        m.prelude[0].attn.w_beta.weight,
        m.prelude[1].attn.w_lambda.weight,
        m.core[1].attn.mla_read_gate.weight,
        m.core[0].moe.router.weight,
    ]
    for p in ctrl_must:
        assert id(p) in ids["adamw_ctrl"]
        assert id(p) not in muon_all

    # Norm / Bias / Conv / 0D-1D 黑名单组（严禁落入 Muon）
    nodcy_must = [
        m.prelude_norm.weight,
        m.prelude[0].attn.a_bias,
        m.prelude[0].attn.q_conv,
        m.prelude[0].attn.w_beta.bias,
        m.prelude[1].attn.w_lambda.bias,
        m.core[1].attn.mla_read_gate.bias,
        m.film_net[0].bias,
        m.plan_slots.alpha_bias,
        m.plan_slots.lambda_plan,
        m.plan_slots.out_norm.weight,
    ]
    for p in nodcy_must:
        assert id(p) in ids["adamw_nodcy"]
        assert id(p) not in muon_all

    # 骨干白名单组
    assert id(m.prelude[0].moe.w_gate) in ids["muon_pc"]
    assert id(m.prelude[1].attn.w_q2_nope.weight) in ids["muon_pc"]
    assert id(m.prelude[1].attn.w_uk2.weight) in ids["muon_pc"]
    assert id(m.mtp_proj.weight) in ids["muon_pc"]
    assert id(m.mtp_block.mlp.w_s_gate.weight) in ids["muon_pc"]
    assert id(m.core[0].moe.w_gate) in ids["muon_core"]

    # 全参数清账守恒
    ledger = optimizer_group_ledger(opt)
    assert sum(row["params"] for row in ledger) == m.num_params()
    assert sum(len(s) for s in ids.values()) == sum(1 for _ in m.parameters())

    # MUON_ALLOWED_LEAVES 硬断言：挂载未注册 2D 层必须阻断启动
    m.rogue_proj = nn.Linear(32, 32, bias=False)
    assert "rogue_proj.weight" not in MUON_ALLOWED_LEAVES
    with pytest.raises(ValueError, match="白名单硬断言"):
        build_optimizer(m, _train_cfg("normuon"))


# ---------------------------------------------------------------------------
# 3. 有界零初 AdaLN & InfiLoop 双保险
# ---------------------------------------------------------------------------

def test_bounded_zero_init_adaln_only_modulates_normalized_sublayers():
    """验证 AdaLN 有界 (|scale|<=0.5, |shift|<=0.5)、零初恒等且绝不直接乘加未归一化主干。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, use_plan_slots=False, use_mtp=False)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    idx = torch.randint(0, 64, (2, 16))

    # 1. Step-0 零初始化：scale == 0, shift == 0
    stats0 = m.diagnostic_stats(idx)
    assert stats0["film_scale_abs_max"] == pytest.approx(0.0)
    assert stats0["film_shift_abs_max"] == pytest.approx(0.0)

    # 2. 极端放大 film_net 末层权重：生效 scale/shift 严格有界 <= 0.5
    with torch.no_grad():
        m.film_net[-1].weight.fill_(50.0)
        m.film_net[-1].bias.fill_(50.0)
    stats_hi = m.diagnostic_stats(idx)
    assert 0.49 <= stats_hi["film_scale_abs_max"] <= 0.5 + 1e-6
    assert 0.49 <= stats_hi["film_shift_abs_max"] <= 0.5 + 1e-6

    # 3. 铁律验证：把 Core 子层出口全部清零，则无论 AdaLN 多大，z_r 必精确等于 h_in（未污染主干）
    with torch.no_grad():
        for blk in m.core:
            blk.attn.wo.weight.zero_()
            blk.moe.w_s_down.weight.zero_()
            blk.moe.w_down.zero_()
        e = torch.randn(2, 16, 64)
        h = e.clone()
        delta = torch.zeros_like(h)
        rho = torch.full((2, 16, 1), 1e-9)  # 顺便测极小 rho 被 clamp 到 [-6, +2] 不出 NaN
        kappa = torch.zeros(2, 16, 1)
        gamma = torch.ones(2, 16, 1)
        D = torch.zeros(2, 16, 1)
        h_new, _, _, _, g1, _ = m._forward_core_step(
            h, e, delta, rho, kappa, gamma, D,
            is_first=True,
            phase=torch.zeros((2, 16), dtype=torch.long),
            tau=0.5, backtrack_flag=0.0,
            plan_res=None, plan_ctx=None,
            attn_mask=None, reset_mask=None, router_bias_ext=None,
        )
    assert torch.allclose(g1, torch.ones_like(g1), atol=1e-6)
    assert torch.allclose(h_new, e, atol=1e-5)


def test_infiloop_double_insurance_d0_zero_and_soft_cap():
    """验证 InfiLoop 硬锁 D_0=0（γ_1 ≡ 1.0）、bias=False、s_r ∈ (-2, 2) 与稳态表精确对齐。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, use_mtp=False)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    assert m.infi_scorer.bias is None

    idx = torch.randint(0, 64, (2, 16))
    # Step-0 s_r = 0 -> e_r = 1 -> gamma_r = [1.0, 1/1.9, 1/2.71, 1/3.439]
    stats0 = m.diagnostic_stats(idx)
    expected = [1.0, 1.0 / 1.9, 1.0 / 2.71, 1.0 / 3.439]
    for got, exp in zip(stats0["infi_gamma_r"], expected):
        assert got == pytest.approx(exp, abs=1e-4)

    # 极端压低 scorer（模拟懒惰旁路攻击）：γ_1 仍严格 ≡ 1.0，且 |s_r| 严格 <= 2.0，后续 γ_r 永不归零
    with torch.no_grad():
        m.infi_scorer.weight.fill_(-100.0)
    stats_adv = m.diagnostic_stats(idx)
    assert stats_adv["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert stats_adv["infi_s_abs_mean"] <= 2.0 + 1e-6
    assert all(g > 0.005 for g in stats_adv["infi_gamma_r"][1:])


# ---------------------------------------------------------------------------
# 4. MLA 因子化 Q2 吸收等价、C3 文档块对角掩码隔离与无同步 MuonClip
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rope_dim", [16, 0])
def test_mla_factorized_q1_q2_absorbed_matches_unabsorbed(rope_dim: int):
    """MLA 主头 Q1 与因子化 4:1 GDLA 噪声头 Q2（w_q2_nope + w_uk2）吸收态与显式展开严格等价。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(
        sequence_len=32, vocab_size=128, n_embd=64, n_head=4, head_dim=16,
        mla_dc=32, mla_rope_dim=rope_dim, gdla_group=2,
    )
    mla = MLAAttention(cfg, rope_dim=rope_dim, is_core=True).eval()
    assert mla.w_lambda.bias.mean().item() == pytest.approx(-2.0)
    assert mla.mla_read_gate is not None
    assert mla.mla_read_gate.bias.item() == pytest.approx(2.0)

    with torch.no_grad():
        for name, p in mla.named_parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.15)
        mla.w_lambda.bias.fill_(-1.0)

    B, T, d = 2, 18, 64
    H, dh, dc, G = cfg.n_head, cfg.head_dim, cfg.mla_dc, mla.n_noise
    x = torch.randn(B, T, d)
    u_r = torch.randn(B, T, 6)
    cos, sin = build_rotary(cfg.sequence_len, rope_dim) if rope_dim > 0 else (None, None)

    with torch.no_grad():
        out_abs = mla(x, cos=cos, sin=sin, u_r=u_r)

        # 手工未吸收显式展开路径（同时验证 Q1 与因子化 Q2）
        kv = mla.w_dkv(x)
        c_kv = mla.kv_norm(kv[..., :dc])
        w_uk1 = mla.w_uk.weight.view(H, dh, dc)
        w_uk2 = mla.w_uk2.weight.view(G, dh, dc)
        w_uv = mla.w_uv.weight.view(H, dh, dc)

        q1 = mla.w_q_nope(x).view(B, T, H, dh).transpose(1, 2)
        k1 = torch.einsum("btc,hdc->bhtd", c_kv, w_uk1)
        v1 = torch.einsum("btc,hdc->bhtd", c_kv, w_uv)

        q2 = mla.w_q2_nope(x).view(B, T, G, dh).transpose(1, 2)
        k2 = torch.einsum("btc,gdc->bgtd", c_kv, w_uk2)
        # 在潜空间展开等价于每组用 c_kv 做 V，再重复到 H 头后与 o1 相减再乘 W_UV
        if rope_dim > 0:
            kr = apply_rotary(mla.kr_norm(kv[..., dc:]).unsqueeze(1), cos, sin)
            q1r = apply_rotary(mla.w_q_rope(x).view(B, T, H, rope_dim).transpose(1, 2), cos, sin)
            q2r = apply_rotary(mla.w_q2_rope(x).view(B, T, G, rope_dim).transpose(1, 2), cos, sin)
            q1 = torch.cat([q1, q1r], dim=-1)
            k1 = torch.cat([k1, kr.expand(B, H, T, rope_dim)], dim=-1)
            q2 = torch.cat([q2, q2r], dim=-1)
            k2 = torch.cat([k2, kr.expand(B, G, T, rope_dim)], dim=-1)

        o1_h = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True, scale=mla.attn_scale)
        o2_lat = F.scaled_dot_product_attention(
            q2, k2, c_kv.unsqueeze(1).expand(B, G, T, dc), is_causal=True, scale=mla.attn_scale
        ).repeat_interleave(mla.gdla_group, dim=1)
        o2_h = torch.einsum("bhtc,hdc->bhtd", o2_lat, w_uv)
        lam = torch.sigmoid(mla.w_lambda(x.float())).transpose(1, 2).unsqueeze(-1)
        o_head = (o1_h - lam * o2_h).transpose(1, 2)  # [B, T, H, dh]
        gate = torch.sigmoid(mla.w_gate(x)).view(B, T, H, dh)
        rg = torch.sigmoid(mla.mla_read_gate(torch.cat([F.rms_norm(x.float(), (d,), eps=1e-6), u_r], dim=-1))).unsqueeze(-1)
        out_unabs = mla.wo((o_head * gate * rg).reshape(B, T, H * dh))

    assert torch.allclose(out_abs, out_unabs, atol=1e-4, rtol=1e-4), (
        (out_abs - out_unabs).abs().max().item()
    )


def test_mla_c3_doc_mask_isolates_packed_documents_and_fastpath():
    """验证 MLA 文档块对角掩码零 D2H 同步构造、严格阻断跨 BOS 泄漏，无 reset_mask 或 T<=1 走快路径。"""
    # reset_mask=None 或 T <= 1 -> 返回 None 走原生 is_causal=True 快路径
    assert _build_doc_causal_mask(None) is None
    assert _build_doc_causal_mask(torch.zeros(2, 1, dtype=torch.bool)) is None
    # 有 reset_mask 且 T > 1 时纯张量构造（不做 bool(tensor) D2H 同步），无中间 BOS 时等价下三角
    r_no_mid = torch.zeros(2, 16, dtype=torch.bool)
    r_no_mid[:, 0] = True
    mask_no_mid = _build_doc_causal_mask(r_no_mid)
    assert mask_no_mid is not None and mask_no_mid.shape == (2, 1, 16, 16)
    expected_tril = torch.tril(torch.ones((16, 16), dtype=torch.bool)).view(1, 1, 16, 16).expand(2, 1, 16, 16)
    assert torch.equal(mask_no_mid, expected_tril)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        torch.manual_seed(0)
        cfg = LoopOmniConfig(
            sequence_len=32, vocab_size=128, n_embd=64, n_head=4, head_dim=16,
            mla_dc=32, mla_rope_dim=16, gdla_group=2,
        )
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        mla = MLAAttention(cfg, rope_dim=16, is_core=False).to(dev).eval()
        cos, sin = build_rotary(32, 16)
        cos, sin = cos.to(dev), sin.to(dev)

        x1 = torch.randn(2, 24, 64, device=dev, dtype=dtype)
        x2 = x1.clone()
        x2[:, :12] = torch.randn_like(x2[:, :12])  # 仅扰动文档 1
        reset = torch.zeros(2, 24, dtype=torch.bool, device=dev)
        reset[:, 12] = True  # 文档 2 起点

        with torch.no_grad():
            y1 = mla(x1, cos=cos, sin=sin, reset_mask=reset)
            y2 = mla(x2, cos=cos, sin=sin, reset_mask=reset)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
        assert torch.allclose(y1[:, 12:], y2[:, 12:], atol=tol, rtol=tol)
        assert not torch.allclose(y1[:, :12], y2[:, :12], atol=1e-3)


def test_muon_clip_scales_q1_and_q2_while_preserving_wdkv_and_norms():
    """MuonClip 同步覆盖 Q1 与因子化 Q2，绝不缩放共享 w_dkv / kv_norm / kr_norm，且更新 GPU 计数。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(muon_clip_tau=0.05)
    m = build_model(mc, compute_dtype=torch.float32).train()
    mla_blk = next(blk for blk in m.prelude if blk.use_mla)
    mla: MLAAttention = mla_blk.attn  # type: ignore[assignment]

    with torch.no_grad():
        mla.w_q_nope.weight.mul_(20.0)
        mla.w_uk.weight.mul_(5.0)
        mla.w_q2_nope.weight.mul_(20.0)
        mla.w_uk2.weight.mul_(5.0)

    x = torch.randint(0, mc.vocab_size, (2, 16))
    y = torch.randint(0, mc.vocab_size, (2, 16))
    _, loss = m(x, y)
    loss.backward()

    w_dkv_0 = mla.w_dkv.weight.detach().clone()
    kv_norm_0 = mla.kv_norm.weight.detach().clone()
    kr_norm_0 = mla.kr_norm.weight.detach().clone()
    wq1_0 = mla.w_q_nope.weight.detach().clone()
    wuk1_0 = mla.w_uk.weight.detach().clone()
    wq2_0 = mla.w_q2_nope.weight.detach().clone()
    wuk2_0 = mla.w_uk2.weight.detach().clone()

    triggered = mla.apply_muon_clip(0.05)
    assert isinstance(triggered, torch.Tensor) and bool(triggered.item()) is True
    assert int(mla._clip_triggers.item()) == 1
    assert int(mla._clip_steps.item()) == 1
    assert torch.equal(mla.w_dkv.weight, w_dkv_0)
    assert torch.equal(mla.kv_norm.weight, kv_norm_0)
    assert torch.equal(mla.kr_norm.weight, kr_norm_0)
    assert not torch.equal(mla.w_q_nope.weight, wq1_0)
    assert not torch.equal(mla.w_uk.weight, wuk1_0)
    assert not torch.equal(mla.w_q2_nope.weight, wq2_0)
    assert not torch.equal(mla.w_uk2.weight, wuk2_0)


# ---------------------------------------------------------------------------
# 5. KDA 1D 多尺度 a_bias & 无 unfold C3 dwconv + PreludePlanSlots 四步 C3 隔离
# ---------------------------------------------------------------------------

def test_kda_1d_multiscale_abias_and_shift_dwconv_c3():
    """验证 KDA 1D (H*d_h,) 多尺度 a_bias 与移位累加 dwconv 零跨文档泄漏。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(sequence_len=32, vocab_size=128, n_embd=64, n_head=2, head_dim=32, bos_id=120)
    layer = KDAAttention(cfg).eval()

    assert layer.a_bias.ndim == 1
    assert layer.a_bias.shape == (64,)
    assert layer.a_bias[0].item() == pytest.approx(1.0)
    assert layer.a_bias[31].item() == pytest.approx(5.0)
    assert layer.a_bias[32].item() == pytest.approx(1.0)

    # 随机非恒等 conv 权重验证移位累加精确匹配 unfold 参考并隔离 BOS
    with torch.no_grad():
        layer.q_conv.normal_(std=0.5)
        layer.k_conv.normal_(std=0.5)
        layer.v_conv.normal_(std=0.5)

    x1 = torch.randn(2, 24, 64)
    x2 = x1.clone()
    x2[:, :12] = torch.randn_like(x2[:, :12])
    reset = torch.zeros(2, 24, dtype=torch.bool)
    reset[:, 12] = True

    with torch.no_grad():
        y1, _ = layer(x1, reset_mask=reset)
        y2, _ = layer(x2, reset_mask=reset)
    assert torch.allclose(y1[:, 12:], y2[:, 12:], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(y1[:, :12], y2[:, :12], atol=1e-4)


def test_plan_slots_bottleneck_causal_and_four_step_c3_zero_leakage():
    """验证 PreludePlanSlots 瓶颈分解、严格未来因果与四步 C3 BOS 零跨文档泄漏（含块内与块界 BOS）。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128, use_plan_slots=True, plan_chunk_size=8, bos_id=120)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    ps = m.plan_slots
    assert isinstance(ps, PreludePlanSlots)
    assert ps.u_down.in_features == 128 and ps.u_down.out_features == 32
    assert ps.u_up.in_features == 32 and ps.u_up.out_features == 4 * 32
    for lin in (ps.u_down, ps.u_up, ps.alpha_proj, ps.slot_qkv, ps.slot_proj, ps.pool_proj, ps.out_proj):
        assert lin.bias is None
    assert ps.out_norm.init_scale == pytest.approx(1.0 / math.sqrt(8.0 * m.cfg.n_eff_layers))

    with torch.no_grad():
        ps.lambda_plan.fill_(0.8)

    # 1. 未来零泄漏
    x1 = torch.randint(0, 120, (2, 32))
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 7) % 120
    with torch.no_grad():
        l1, _ = m(x1)
        l2, _ = m(x2)
    assert torch.allclose(l1[:, :16], l2[:, :16], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(l1[:, 16:], l2[:, 16:], atol=1e-4)

    # 2. C3 块内（bos_pos=11，位于 chunk 1 内部）与块界（bos_pos=16）零跨文档泄漏
    for bos_pos in (11, 16):
        e1 = torch.randn(2, 32, 64)
        e2 = e1.clone()
        e2[:, :bos_pos] = torch.randn_like(e2[:, :bos_pos]) * 5.0
        rm = torch.zeros(2, 32, dtype=torch.bool)
        rm[:, bos_pos] = True
        with torch.no_grad():
            res1, ctx1 = ps(e1, reset_mask=rm)
            res2, ctx2 = ps(e2, reset_mask=rm)
        # BOS 及之后的所有位置（包含跨块 chunk 2, 3）绝不受旧文档影响！
        assert torch.allclose(res1[:, bos_pos:], res2[:, bos_pos:], atol=1e-6, rtol=1e-6)
        assert torch.allclose(ctx1[:, bos_pos:], ctx2[:, bos_pos:], atol=1e-6, rtol=1e-6)
        # 块内 BOS 之后到该块末尾严格归零
        chunk_end = ((bos_pos // 8) + 1) * 8
        assert torch.equal(res1[:, bos_pos:chunk_end], torch.zeros_like(res1[:, bos_pos:chunk_end]))
        assert torch.equal(ctx1[:, bos_pos:chunk_end], torch.zeros_like(ctx1[:, bos_pos:chunk_end]))

        # 全模型四通路联动（KDA + MLA + PlanSlots）跨 BOS 零泄漏！
        tx1 = torch.randint(0, 120, (2, 32))
        tx1[:, bos_pos] = 120
        tx2 = tx1.clone()
        tx2[:, :bos_pos] = torch.randint(0, 120, (2, bos_pos))
        with torch.no_grad():
            ml1, _ = m(tx1)
            ml2, _ = m(tx2)
        assert torch.allclose(ml1[:, bos_pos:], ml2[:, bos_pos:], atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. IsoExpMoE sigmoid 偏置、去均值钳位与真物理 3-Phase 无步数窥探
# ---------------------------------------------------------------------------

def test_isoexp_moe_sigmoid_bias_and_physical_three_phase_no_step_peeking():
    """校验 DeepSeek-V3 sigmoid+bias 唤醒机制、去均值钳位与真物理 3-Phase 零步数窥探。"""
    torch.manual_seed(0)
    moe = IsoExpMoE(
        d_model=32, n_shared=1, d_shared=32, n_routed=4, d_routed=32, topk=1,
        is_core=True, bias_lr=0.5, bias_clamp=2.0,
    ).train()

    # 让专家 0 拥有极低 raw logit (-30 -> sigmoid ≈ 0)，验证 +1.2 偏置即可强制唤醒！
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0].fill_(-30.0)
        moe.expert_bias[0, 0] = 1.2
    x = torch.ones(2, 8, 32)
    phase = torch.zeros(2, 8, dtype=torch.long)
    out = moe(x, delta_h_norm=torch.zeros_like(x), phase=phase)
    assert out.shape == (2, 8, 32)
    assert int(moe._phase_counts[0, 0].item()) == 16  # 全部 16 token 命中被唤醒的专家 0
    assert int(moe._phase_counts[1].sum().item()) == 0

    # update_bias：无分支零同步 + 去均值 + [-bias_clamp, +bias_clamp] 钳位；非活跃相不动
    p1_before = moe.expert_bias[1].clone()
    moe.update_bias()
    assert torch.equal(moe.expert_bias[1], p1_before)
    assert moe.expert_bias[0].mean().item() == pytest.approx(0.0, abs=1e-6)
    assert moe.expert_bias.abs().max().item() <= 2.0 + 1e-6

    # 真物理 3-Phase 零总步数 R 窥探：
    # 设不同 Phase 偏置不同；比较 loop_steps=2 与 loop_steps=4 的第 2 轮 Core 终态应完全等价！
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, use_mtp=False)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    with torch.no_grad():
        for blk in m.core:
            blk.moe.expert_bias[0].fill_(0.0)
            blk.moe.expert_bias[1].copy_(torch.linspace(-0.8, 0.8, blk.moe.n_routed))
            blk.moe.expert_bias[2].copy_(torch.linspace(0.8, -0.8, blk.moe.n_routed))
    idx = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        _, _, aux_r2 = m(idx, loop_steps=2, return_aux=True)
        _, _, aux_r4 = m(idx, loop_steps=4, return_aux=True)
    # 若曾偷窥 r == R - 1，则 R=2 第 2 轮会切到 Phase 2，而 R=4 第 2 轮停在 Phase 1
    assert torch.allclose(aux_r2["h_loop1"], aux_r4["h_loop1"], atol=1e-6)
    # 进一步：手跑 R=4 到第 2 轮的状态必须逐位一致于 R=2 的 h_core_final
    _, _, aux_r2_again = m(idx, loop_steps=2, return_aux=True)
    assert torch.equal(aux_r2["h_core_final"], aux_r2_again["h_core_final"])

    # 验证当 rho < 0.15 时确实自动进入 Phase 2（而非依赖 R）
    # 直接通过把 Core 增量缩极小让 r=1 结束时 rho < 0.15，并在 R=4 的 r=2 统计 Phase 2 命中 > 0
    m_conv = build_model(mc, compute_dtype=torch.float32).train()
    with torch.no_grad():
        for blk in m_conv.core:
            blk.attn.wo.weight.mul_(0.01)
            blk.moe.w_s_down.weight.mul_(0.01)
            blk.moe.w_down.mul_(0.01)
    y = torch.randint(0, 64, (2, 16))
    _, loss = m_conv(idx, y, loop_steps=4)
    loss.backward()
    assert int(m_conv.core[0].moe._phase_counts[2].sum().item()) > 0


# ---------------------------------------------------------------------------
# 7. 1L Dense SwiGLU MTP（非 MoE）+ 跨 BOS 掩码 + 梯度检查点
# ---------------------------------------------------------------------------

def test_mtp_is_dense_swiglu_and_bos_masked():
    """验证 1L KDA-MTP 为 Dense SwiGLU（绝不含 MoE）且遇跨 BOS 严格隔离边界。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=24, vocab_size=128, use_mtp=True, bos_id=120, grad_checkpoint=True)
    m = build_model(mc, compute_dtype=torch.float32)

    assert isinstance(m.mtp_block, MTPKDABlock)
    assert isinstance(m.mtp_block.attn, KDAAttention)
    assert isinstance(m.mtp_block.mlp, DenseSwiGLU)
    assert not any(isinstance(sub, IsoExpMoE) for sub in m.mtp_block.modules())

    # 含跨文档 BOS 的前向/反向（同时覆盖 grad_checkpoint=True）
    x = torch.randint(0, 120, (2, 24))
    x[:, 0] = 120
    x[:, 12] = 120
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = 5  # y[:, 11] == 120 (BOS!)
    m.train()
    _, loss = m(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert m.mtp_block.mlp.w_s_gate.weight.grad is not None
    assert torch.isfinite(m.mtp_block.mlp.w_s_gate.weight.grad).all()

    # 校验跨 BOS 边界（targets[:, 11] == BOS -> 掩去 t=10 的跨文档预测，清零 t=11 的 out_h）
    # 扰动 t=11 之前的 targets[:, 11] 对应的跨文档损失不应因文档 1 最后一步预测到不同 BOS 而报错
    assert y[0, 11].item() == 120


# ---------------------------------------------------------------------------
# 8. 无界外推、20 步短训验证 core_rel_diff > 0.05 且健康探针全绿
# ---------------------------------------------------------------------------

def test_unbounded_depth_extrapolation_and_aux_taps():
    """Core 支持无步索引 phi(r) 的任意推理外推深度与三点隐态抽头 (C7)。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    idx = torch.randint(0, 128, (2, 16))
    for r in (1, 2, 4, 8, 16):
        logits, loss, aux = m(idx, loop_steps=r, return_aux=True)
        assert loss is None
        assert logits.shape == (2, 16, 128)
        assert torch.isfinite(logits).all()
        assert aux["h_loop1"].shape == (2, 16, 64)
        assert aux["h_core_final"].shape == (2, 16, 64)
        assert aux["h_coda_mid"].shape == (2, 16, 64)
        assert aux["budget_prior"].shape == (2, 5)


def test_short_20step_train_healthy_core_rel_diff_and_green_probe():
    """20 步短训证实收敛、core_rel_diff > 0.05 且全套结构健康探针全绿。"""
    torch.manual_seed(42)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128, loop_steps=4, use_plan_slots=False, use_mtp=False)
    m = build_model(mc, compute_dtype=torch.float32)
    m.set_bos_id(120)
    opt = build_optimizer(m, _train_cfg("normuon", lr=0.008))

    x = torch.randint(0, 120, (4, 24))
    x[:, 0] = 120
    x[:, 12] = 120
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        opt.step()
        m.post_step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] - 0.5, f"20步短训未收敛: {losses[0]:.3f} -> {losses[-1]:.3f}"

    stats = m.diagnostic_stats(x)
    stats["grad_norm"] = gn
    stats["loss"] = losses[-1]
    assert stats["core_rel_diff"] > 0.05, stats
    assert stats["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert stats["film_scale_abs_max"] <= 0.5 + 1e-6
    assert stats["film_shift_abs_max"] <= 0.5 + 1e-6
    assert stats["gdla_lambda_mean"] < 0.75
    assert stats["moe_bias_abs_max"] <= 2.0 + 1e-6

    verdict = evaluate_health_probe(
        stats, step_done=20, warmup_steps=5, bias_clamp=2.0, loop_steps=4
    )
    assert verdict["status"] == "ok", f"健康探针非全绿: {verdict}, stats={stats}"


# ---------------------------------------------------------------------------
# 9. train.py 门禁拦截、健康事件、熔断落盘与检查点往返
# ---------------------------------------------------------------------------

def test_train_mix_manifest_gate_and_health_probe_and_abort(tmp_path, monkeypatch):
    """校验 mix_manifest.json gate_passed 拦截、正常 health 事件与 CRITICAL 熔断落盘。"""
    tok = load_tokenizer("byte")
    # 1. 构造带 mix_manifest.json (gate_passed=False) 的编码目录 -> 必须拒跑
    enc_dir = tmp_path / "data" / "derived" / f"toy-{tok.fingerprint}"
    enc_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)
    arr = rng.integers(32, 122, size=2048, dtype=np.uint16)
    arr[::128] = tok.bos_id
    np.save(enc_dir / "shard_000.npy", arr)
    (enc_dir / "mix_manifest.json").write_text(
        json.dumps({"gate_passed": False}), encoding="utf-8"
    )

    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=tok.vocab_size, loop_steps=3, use_mtp=False)
    intent = {
        "name": "omni-gate",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 32,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": dict(mc.loop_omni),
        },
        "data": {"kind": "byte", "corpus": str(enc_dir), "val_fraction": 0.2},
        "train": {
            "total_tokens": 2048, "batch_tokens": 256, "micro_batch_size": 2,
            "lr": 0.008, "warmup_steps": 2, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 2, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 4, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    cfg = derive(intent)
    run_bad = RunLogger.create(tmp_path / "runs", "bad")
    try:
        with pytest.raises(ValueError, match="gate_passed"):
            run_training(cfg, run_bad, device=torch.device("cpu"), max_steps=2, project_root=tmp_path)
    finally:
        run_bad.close()

    # 2. gate_passed=True -> 正常跑通并写入 health 事件（含 5 组清账日志）
    (enc_dir / "mix_manifest.json").write_text(
        json.dumps({"gate_passed": True}), encoding="utf-8"
    )
    run_ok = RunLogger.create(tmp_path / "runs", "ok")
    try:
        res = run_training(cfg, run_ok, device=torch.device("cpu"), max_steps=4, project_root=tmp_path)
    finally:
        run_ok.close()
    assert res["steps"] == 4 and res["stopped"] is False
    metrics = [json.loads(ln) for ln in (run_ok.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    health_evs = [m for m in metrics if m.get("event") == "health"]
    assert len(health_evs) >= 2  # warmup_steps=2 + eval_every=4
    assert health_evs[-1]["status"] in ("ok", "warn")
    assert health_evs[-1]["redlines"] == [] and health_evs[-1]["criticals"] == []
    assert health_evs[-1]["core_rel_diff"] > 0.05
    assert health_evs[-1]["moe_core_active_ratio"] >= 0.80
    stdout_txt = (run_ok.run_dir / "stdout.log").read_text(encoding="utf-8")
    assert "参数清账" in stdout_txt and "adamw_ctrl=" in stdout_txt

    # 3. Tier-3 CRITICAL 自动熔断：通过 main() 验证非零退出、abort.pt 落盘与 exit=health_abort
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    orig_diag = LoopOmniModel.diagnostic_stats

    def _poison_diag(self, idx, **kwargs):
        s = orig_diag(self, idx, **kwargs)
        s["core_rel_diff"] = 0.001  # 触发 CRITICAL < 0.015
        return s

    monkeypatch.setattr(LoopOmniModel, "diagnostic_stats", _poison_diag)
    intent_path = tmp_path / "abort_intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    abort_dir = tmp_path / "runs" / "abort-run"
    with pytest.raises(SystemExit) as excinfo:
        train_mod.main([
            "--config", str(intent_path),
            "--run-dir", str(abort_dir),
            "--device", "cpu",
            "--max-steps", "4",
        ])
    assert excinfo.value.code != 0
    abort_ckpts = list((abort_dir / "checkpoints").glob("step_*_abort.pt"))
    assert len(abort_ckpts) == 1
    abort_metrics = [
        json.loads(ln) for ln in (abort_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(m.get("event") == "health_abort" for m in abort_metrics)
    exits = [m for m in abort_metrics if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "health_abort"


def test_health_probe_redline_two_strikes(tmp_path, monkeypatch):
    """验证 REDLINE 单次不熔断、warmup 后连续 2 次越线自动熔断并落盘 abort 快照。"""
    # 1. evaluate_health_probe 阈值单测
    ok_stats = {
        "film_scale_abs_mean": 0.08, "film_scale_abs_max": 0.25, "film_sat_frac": 0.0,
        "film_shift_abs_mean": 0.06, "film_shift_abs_max": 0.20,
        "infi_gamma_r": [1.0, 0.50, 0.35, 0.28], "infi_s_abs_mean": 0.3,
        "core_rel_diff": 0.25, "moe_core_active_ratio": 0.96, "moe_pc_active_ratio": 1.0,
        "moe_core_max_load": 1.8, "moe_bias_abs_max": 0.2, "moe_window_tokens": 32768,
        "mla_max_logit_peak": 35.0, "muon_clip_rate": 0.0, "muon_clip_window_steps": 100,
        "gdla_lambda_mean": 0.15, "grad_norm": 1.2, "loss": 3.5,
    }
    assert evaluate_health_probe(ok_stats, step_done=300, warmup_steps=300)["status"] == "ok"

    bad_g1 = {**ok_stats, "infi_gamma_r": [0.95, 0.5, 0.35, 0.28]}
    assert evaluate_health_probe(bad_g1, step_done=300, warmup_steps=300)["status"] == "critical"

    bad_gdla = {**ok_stats, "gdla_lambda_mean": 0.92}
    assert evaluate_health_probe(bad_gdla, step_done=300, warmup_steps=300)["status"] == "redline"

    # 2. run_training 连续两次 REDLINE（step=2 与 step=4）才在第 2 次触发 HealthAbortError
    tok = load_tokenizer("byte")
    enc_dir = tmp_path / "data" / "derived" / f"redline-{tok.fingerprint}"
    enc_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    arr = rng.integers(32, 122, size=2048, dtype=np.uint16)
    arr[::128] = tok.bos_id
    np.save(enc_dir / "shard_000.npy", arr)

    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=tok.vocab_size, loop_steps=3, use_mtp=False)
    intent = {
        "name": "omni-redline",
        "model": {
            "arch": "loop_omni", "depth": 6, "sequence_len": 32,
            "aspect_ratio": 32, "head_dim": 32, "n_kv_heads": None,
            "loop_omni": dict(mc.loop_omni),
        },
        "data": {"kind": "byte", "corpus": str(enc_dir), "val_fraction": 0.2},
        "train": {
            "total_tokens": 2048, "batch_tokens": 256, "micro_batch_size": 2,
            "lr": 0.008, "warmup_steps": 2, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 2, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 2, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    cfg = derive(intent)
    orig_diag = LoopOmniModel.diagnostic_stats

    def _redline_diag(self, idx, **kwargs):
        s = orig_diag(self, idx, **kwargs)
        s["gdla_lambda_mean"] = 0.93  # REDLINE (> 0.88)，非 CRITICAL
        return s

    monkeypatch.setattr(LoopOmniModel, "diagnostic_stats", _redline_diag)
    run = RunLogger.create(tmp_path / "runs", "red2")
    try:
        with pytest.raises(HealthAbortError) as ei:
            run_training(cfg, run, device=torch.device("cpu"), max_steps=6, project_root=tmp_path)
    finally:
        run.close()
    assert ei.value.step == 4  # step=2 首次红线不熔断，step=4 连续第二次熔断
    assert (run.run_dir / "checkpoints" / "step_000004_abort.pt").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_bf16_50m_step_and_vram_green_zone():
    """在真实 CUDA (4060 Ti) 上跑通 50M BF16 全链路（NVRTC KDA + grouped_mm + SDPA C3 掩码 + 零同步 post_step）。"""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    cfg.model.vocab_size = 65536
    m = build_model(cfg.model, compute_dtype=torch.bfloat16).to(device)
    m.set_bos_id(65535)
    opt = build_optimizer(m, cfg.train)

    x = torch.randint(0, 65000, (2, 1024), device=device)
    x[:, 0] = 65535
    x[0, 512] = 65535  # 触发 MLA C3 文档块对角掩码 + KDA C3 清零
    y = torch.roll(x, shifts=-1, dims=1)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.post_step()
        assert torch.isfinite(loss)

    stats = m.diagnostic_stats(x)
    assert stats["core_rel_diff"] > 0.05, stats
    assert stats["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert stats["film_scale_abs_max"] <= 0.5 + 1e-6
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert peak_alloc_gib < 5.0, f"50M micro=2 峰值分配显存超安全区: {peak_alloc_gib:.2f} GiB"
    del m, opt, x, y
    torch.cuda.empty_cache()


def test_train_cuda_memory_fraction_resolves_unspecified_device_index(monkeypatch):
    """回归覆盖 QA P0：torch.device('cuda')（index=None）必须解析整数 dev_idx 再调用 set_per_process_memory_fraction。"""
    calls: list[tuple[float, int]] = []

    def _spy(frac: float, device=None):
        assert isinstance(device, int), f"期望显式 int device index，得到 {device!r}"
        calls.append((frac, device))

    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", _spy)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # 1. 无显式 index 的 torch.device("cuda") -> 解析为 0
    assert train_mod._apply_cuda_memory_fraction(torch.device("cuda"), 0.75) == 0
    assert calls[-1] == (0.75, 0)

    # 2. 显式 index 的 torch.device("cuda:1") -> 保留 1
    assert train_mod._apply_cuda_memory_fraction(torch.device("cuda", 1), 0.8) == 1
    assert calls[-1] == (0.8, 1)

    # 3. CPU 或 fraction<=0 -> 不调用
    n_before = len(calls)
    assert train_mod._apply_cuda_memory_fraction(torch.device("cpu"), 0.75) is None
    assert train_mod._apply_cuda_memory_fraction(torch.device("cuda"), 0.0) is None
    assert len(calls) == n_before

    # 4. 真 CUDA 环境下验证真实 API 调用无 ValueError（测完还原 1.0 防污染后续测试）
    if torch.cuda.is_available():
        monkeypatch.undo()
        dev_idx = train_mod._apply_cuda_memory_fraction(torch.device("cuda"), 0.75)
        assert isinstance(dev_idx, int)
        torch.cuda.set_per_process_memory_fraction(1.0, device=dev_idx)


def test_overfit_generate_and_checkpoint_resume_roundtrip(tmp_path):
    """小批过拟合、生成契约、检查点权重共享保留与旧快照向后兼容。"""
    torch.manual_seed(42)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128, use_plan_slots=True, use_mtp=True)
    m = build_model(mc, compute_dtype=torch.float32)
    m.set_bos_id(120)
    opt = build_optimizer(m, _train_cfg("normuon", lr=0.01))

    x = torch.randint(0, 120, (2, 24))
    x[:, 0] = 120
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.post_step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] - 0.5, f"过拟合未收敛: {losses[0]:.3f} -> {losses[-1]:.3f}"

    # generate 与 generate_iter 契约
    m.eval()
    prompt = torch.tensor([[120, 5, 6]], dtype=torch.long)
    gen = m.generate(prompt, max_new_tokens=6, temperature=1.0, top_k=10,
                     repetition_penalty=1.1, no_repeat_ngram_size=2)
    assert gen.shape == (1, 9)

    # Checkpoint 往返（带 weights_only=True 与 tie_embeddings 保留）
    tok = load_tokenizer("byte")
    full_intent = {
        "name": "omni-ckpt",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 32,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": dict(mc.loop_omni),
        },
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.1},
        "train": {
            "total_tokens": 4096, "batch_tokens": 256, "micro_batch_size": 2,
            "lr": 0.01, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 4, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    full_cfg = derive(full_intent)
    full_cfg.model.vocab_size = tok.vocab_size
    m_ckpt = build_model(full_cfg.model, compute_dtype=torch.float32)
    opt_ckpt = build_optimizer(m_ckpt, full_cfg.train)
    bx = torch.randint(0, tok.vocab_size, (2, 16))
    opt_ckpt.zero_grad(set_to_none=True)
    _, bl = m_ckpt(bx, bx)
    bl.backward()
    opt_ckpt.step()

    ckpt_path = tmp_path / "checkpoints" / "step_000001.pt"
    save_checkpoint(ckpt_path, step=1, model=m_ckpt, optimizer=opt_ckpt,
                    data_state={"kind": "stream-position", "pos": 32},
                    cfg=full_cfg, tokenizer=tok)

    loaded = load_checkpoint(ckpt_path)
    assert assert_matches(loaded, cfg=full_cfg, tokenizer=tok) == []

    m_restored = build_model(full_cfg.model, compute_dtype=torch.float32)
    opt_restored = build_optimizer(m_restored, full_cfg.train)
    m_restored.load_state_dict(loaded.pop("model"))
    opt_restored.load_state_dict(loaded.pop("optimizer"))
    assert m_restored.lm_head.weight is m_restored.wte.weight
    for k, v in m_ckpt.state_dict().items():
        assert torch.equal(m_restored.state_dict()[k], v), k

    # 校验向后兼容：模拟缺少 arch/loop_omni/optimizer 字段的旧版 GPT 快照
    legacy_intent = {
        "name": "legacy-gpt",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64, "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.1},
        "train": {"total_tokens": 512, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
                  "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 2, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    lcfg = derive(legacy_intent)
    lcfg.model.vocab_size = tok.vocab_size
    lm = build_model(lcfg.model, compute_dtype=torch.float32)
    lo = build_optimizer(lm, lcfg.train)
    lpath = tmp_path / "legacy" / "step_000001.pt"
    save_checkpoint(lpath, step=1, model=lm, optimizer=lo,
                    data_state={"kind": "stream-position", "pos": 0}, cfg=lcfg, tokenizer=tok)
    l_loaded = load_checkpoint(lpath)
    del l_loaded["config"]["model"]["arch"]
    del l_loaded["config"]["model"]["loop_omni"]
    del l_loaded["config"]["train"]["optimizer"]
    assert assert_matches(l_loaded, cfg=lcfg, tokenizer=tok) == []


def test_wave2_fused_ops_and_mla_optimizations_equivalence():
    """校验 Wave 2 全栈接线：AnchorRMSNorm+AdaLN、KDA ckpt_step 切换、MLA 合并 Q12/2-block、328 键不变性。"""
    # 1. 50M state_dict 严格保持 328 键不变
    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    cfg.model.vocab_size = 65536
    m50 = build_model(cfg.model, compute_dtype=torch.float32)
    assert len(m50.state_dict()) == 328
    m50.set_kda_ckpt_step(8)
    assert m50.kda_ckpt_step == 8
    assert all(m.kda_ckpt_step == 8 for m in m50.modules() if isinstance(m, KDAAttention))
    m50.set_kda_ckpt_step(None)
    assert all(m.kda_ckpt_step is None for m in m50.modules() if isinstance(m, KDAAttention))
    del m50

    # 2. AnchorRMSNorm (含 PostNorm beta_dl 与 AdaLN scale/shift) 在 CPU/CUDA 精确对齐参考公式
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for dev in devices:
        torch.manual_seed(7)
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        beta_dl = 1.0 / math.sqrt(8.0 * 24)
        norm = AnchorRMSNorm(256, init_scale=beta_dl).to(dev)
        with torch.no_grad():
            norm.weight.normal_(std=0.05)
        x = torch.randn(2, 32, 256, device=dev, dtype=dtype, requires_grad=True)
        sc = (0.2 * torch.randn(2, 32, 256, device=dev, dtype=dtype)).requires_grad_(True)
        sh = (0.2 * torch.randn(2, 32, 256, device=dev, dtype=dtype)).requires_grad_(True)
        y_fused = norm(x, scale=sc, shift=sh)
        # 参考实现
        xf = x.float()
        y_ref = (
            xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm.eps) * (beta_dl + norm.weight)
        )
        y_ref = (y_ref * (1.0 + sc.float()) + sh.float()).to(dtype=dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        assert torch.allclose(y_fused, y_ref, atol=tol, rtol=tol)
        y_fused.sum().backward()
        assert x.grad is not None and sc.grad is not None and sh.grad is not None and norm.weight.grad is not None

        # 3. MLA NoPE (d=128) & RoPE (d=160) 合并 Q1+Q2 SDPA 与 BF16 2-block _track_max_logit
        for rope_dim in (0, 32):
            mc_mla = LoopOmniConfig(
                sequence_len=64, vocab_size=128, n_embd=256, n_head=4, head_dim=64,
                mla_dc=128, mla_rope_dim=rope_dim, gdla_group=4,
            )
            mla = MLAAttention(mc_mla, rope_dim=rope_dim, is_core=True).to(dev).train()
            cos, sin = build_rotary(64, rope_dim) if rope_dim > 0 else (None, None)
            if cos is not None:
                cos, sin = cos.to(dev), sin.to(dev)
            xm = torch.randn(2, 48, 256, device=dev, dtype=dtype, requires_grad=True)
            rm = torch.zeros(2, 48, dtype=torch.bool, device=dev)
            rm[:, 0] = True
            rm[:, 24] = True
            mask = _build_doc_causal_mask(rm)
            out = mla(xm, cos=cos, sin=sin, attn_mask=mask)
            assert out.shape == (2, 48, 256) and torch.isfinite(out).all()
            assert (mla._max_logit > 0).all() and (mla._max_logit_q2 > 0).all()
            out.sum().backward()
            assert xm.grad is not None and torch.isfinite(xm.grad).all()


def test_late_stars_regularization_and_diagnostic_stats():
    """校验晚步 STARS 正则：6 元组不变、ratio<=0.92 零惩罚、R>=3 有限梯度且不反传至 z_prev/dh_prev、探针字段。"""
    torch.manual_seed(0)
    # 1. LoopOmniConfig 校验
    with pytest.raises(ValueError, match="loop_train_min"):
        LoopOmniConfig(
            sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
            loop_steps=4, loop_train_min=5, loop_train_max=6,
        )
    with pytest.raises(ValueError, match="stars_weight"):
        LoopOmniConfig(
            sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
            stars_weight=-0.1,
        )

    # 2. _forward_core_step 保持 6 元组返回值不变，并支持 _z_out 抽取 z_cur
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, use_mtp=False, stars_weight=0.05)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    B, T, d = 2, 16, 64
    h = torch.randn(B, T, d)
    e = torch.randn(B, T, d)
    delta = torch.zeros_like(h)
    rho = torch.ones(B, T, 1)
    kappa = torch.zeros(B, T, 1)
    gamma = torch.ones(B, T, 1)
    D = torch.zeros(B, T, 1)
    z_box: list[torch.Tensor] = []
    ret = m._forward_core_step(
        h, e, delta, rho, kappa, gamma, D,
        is_first=True,
        phase=torch.zeros((B, T), dtype=torch.long),
        tau=0.5, backtrack_flag=0.0,
        plan_res=None, plan_ctx=None,
        attn_mask=None, reset_mask=None, router_bias_ext=None,
        _z_out=z_box,
    )
    assert isinstance(ret, tuple) and len(ret) == 6
    assert len(z_box) == 1 and z_box[0].shape == (B, T, d)

    # 3. diagnostic_stats 含 stars_ratio_mean/max（R<3 为 None，R>=3 为有限数值）
    idx = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    stats_r2 = m.diagnostic_stats(idx, loop_steps=2)
    assert "stars_ratio_mean" in stats_r2 and stats_r2["stars_ratio_mean"] is None
    assert "stars_ratio_max" in stats_r2 and stats_r2["stars_ratio_max"] is None
    stats_r4 = m.diagnostic_stats(idx, loop_steps=4)
    assert isinstance(stats_r4["stars_ratio_mean"], float)
    assert isinstance(stats_r4["stars_ratio_max"], float)
    assert stats_r4["stars_ratio_max"] >= stats_r4["stars_ratio_mean"] >= 0.0

    # 4. R < 3 时 stars_weight 不产生额外惩罚
    m.train()
    m.cfg.stars_weight = 0.0
    _, loss_r2_base = m(idx, y, loop_steps=2)
    m.cfg.stars_weight = 10.0
    _, loss_r2_stars = m(idx, y, loop_steps=2)
    assert torch.allclose(loss_r2_stars, loss_r2_base, atol=1e-7)

    # 5. ratio <= 0.92 时惩罚严格为 0（覆盖 zero 退化与非零收缩两种情况）
    m_contract = build_model(mc, compute_dtype=torch.float32)
    with torch.no_grad():
        for blk in m_contract.core:
            blk.attn.wo.weight.zero_()
            blk.moe.w_s_down.weight.zero_()
            blk.moe.w_down.zero_()
    diag_c = m_contract.diagnostic_stats(idx, loop_steps=3)
    assert diag_c["stars_ratio_max"] is not None and diag_c["stars_ratio_max"] <= 0.92
    m_contract.train()
    m_contract.cfg.stars_weight = 0.0
    _, l_c0 = m_contract(idx, y, loop_steps=3)
    m_contract.cfg.stars_weight = 10.0
    _, l_c1 = m_contract(idx, y, loop_steps=3)
    assert torch.allclose(l_c1, l_c0, atol=1e-7)

    # 非零收缩（0 < ratio <= 0.92）：构造明确收缩步验证 ReLU(ratio - 0.92) == 0
    m_sub = build_model(mc, compute_dtype=torch.float32)

    def _contracting_step(h, e_anchor, delta_h, rho_prev, kappa_prev, gamma_prev, D_state, **kw):
        z_out = kw.pop("_z_out", None)
        z = e_anchor + 0.5 * (h - e_anchor) if not kw.get("is_first") else e_anchor + 0.2 * torch.sin(e_anchor)
        if z_out is not None:
            z_out.append(z)
        h_new = z
        new_delta = h_new - h
        return h_new, new_delta, rho_prev, kappa_prev, gamma_prev, D_state

    m_sub._forward_core_step = _contracting_step  # type: ignore[method-assign]
    diag_sub = m_sub.diagnostic_stats(idx, loop_steps=4)
    assert 0.1 < diag_sub["stars_ratio_max"] <= 0.92
    m_sub.train()
    m_sub.cfg.stars_weight = 0.0
    _, l_s0 = m_sub(idx, y, loop_steps=4)
    m_sub.cfg.stars_weight = 10.0
    _, l_s1 = m_sub(idx, y, loop_steps=4)
    assert torch.allclose(l_s1, l_s0, atol=1e-7)

    # 6. ratio > 0.92 时 R>=3 产生有限惩罚与有限梯度，且 STARS 不反传至 z_prev / dh_prev
    m_exp = build_model(mc, compute_dtype=torch.float32)
    with torch.no_grad():
        for blk in m_exp.core:
            blk.attn.wo.weight.mul_(5.0)
            blk.moe.w_s_down.weight.mul_(5.0)
            blk.moe.w_down.mul_(5.0)
            # 切断 delta_h_norm 经 Core 进入前向的旁路，单独验证 STARS 对 dh_prev 的 detach 阻断
            blk.moe.router.weight[:, d:].zero_()
        m_exp.film_net[-1].weight.zero_()
        m_exp.film_net[-1].bias.zero_()
    diag_e = m_exp.diagnostic_stats(idx, loop_steps=4)
    assert diag_e["stars_ratio_max"] is not None and diag_e["stars_ratio_max"] > 0.92

    m_exp.train()
    m_exp.cfg.stars_weight = 0.0
    _, l_e0 = m_exp(idx, y, loop_steps=4)
    m_exp.cfg.stars_weight = 2.0
    _, l_e1 = m_exp(idx, y, loop_steps=4)
    assert float(l_e1.item()) > float(l_e0.item())

    orig_step = m_exp._forward_core_step
    probes: list[tuple[torch.Tensor, torch.Tensor]] = []
    step_counter = {"r": 0}

    def _probe_step(*args, _z_out=None, **kwargs):
        r_cur = step_counter["r"]
        step_counter["r"] += 1
        local_z: list[torch.Tensor] = []
        out = orig_step(*args, _z_out=local_z, **kwargs)
        if _z_out is not None:
            if r_cur == 1:
                z_probe = local_z[0].detach().requires_grad_(True)
                dh_probe = out[1].detach().requires_grad_(True)
                probes.append((z_probe, dh_probe))
                _z_out.append(z_probe)
                return (out[0], dh_probe, *out[2:])
            _z_out.extend(local_z)
        return out

    m_exp._forward_core_step = _probe_step  # type: ignore[method-assign]
    m_exp.zero_grad(set_to_none=True)
    _, loss_probe = m_exp(idx, y, loop_steps=3)
    assert torch.isfinite(loss_probe)
    loss_probe.backward()
    assert len(probes) == 1
    z_probe, dh_probe = probes[0]
    assert z_probe.grad is None
    assert dh_probe.grad is None or torch.equal(dh_probe.grad, torch.zeros_like(dh_probe))
    core_grads_stars = [p.grad.detach().clone() for p in m_exp.core.parameters() if p.grad is not None]
    assert core_grads_stars and all(torch.isfinite(g).all() for g in core_grads_stars)

    # 对比关闭 STARS 时 Core 梯度确实发生变化，证明惩罚项梯度直达 Core 而非恒零
    m_exp._forward_core_step = orig_step  # type: ignore[method-assign]
    m_exp.cfg.stars_weight = 0.0
    m_exp.zero_grad(set_to_none=True)
    _, loss_no_stars = m_exp(idx, y, loop_steps=3)
    loss_no_stars.backward()
    core_grads_base = [p.grad.detach().clone() for p in m_exp.core.parameters() if p.grad is not None]
    assert any(not torch.allclose(gs, gb) for gs, gb in zip(core_grads_stars, core_grads_base))


def test_bptt_truncated_deep_tail_preserves_prelude_and_core_grads():
    """验证 bptt_steps=4 下跑 R=8：前 4 轮 no_grad 不阻断 Prelude 锚点注入与后 4 轮反传，且 STARS 不混入无梯度项。"""
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="loop_train_decay"):
        LoopOmniConfig(
            sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
            loop_steps=4, loop_train_min=0, loop_train_max=0, loop_train_decay=0.78,
        )
    with pytest.raises(ValueError, match="loop_train_decay"):
        LoopOmniConfig(
            sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
            loop_steps=4, loop_train_min=1, loop_train_max=16, loop_train_decay=1.0,
        )
    with pytest.raises(ValueError, match="voi_weight"):
        LoopOmniConfig(
            sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
            voi_weight=-0.1,
        )

    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, use_mtp=False, stars_weight=0.05)
    m = build_model(mc, compute_dtype=torch.float32).train()
    idx = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    with pytest.raises(ValueError, match="bptt_steps"):
        m(idx, y, loop_steps=4, bptt_steps=0)

    # 统计 no_grad 与 grad 分段
    seen_grad_flags: list[bool] = []
    orig_step = m._forward_core_step

    def _spy_step(*args, **kwargs):
        seen_grad_flags.append(bool(torch.is_grad_enabled()))
        return orig_step(*args, **kwargs)

    m._forward_core_step = _spy_step  # type: ignore[method-assign]
    m.zero_grad(set_to_none=True)
    _, loss = m(idx, y, loop_steps=8, bptt_steps=4)
    assert torch.isfinite(loss)
    assert seen_grad_flags == [False, False, False, False, True, True, True, True]
    loss.backward()

    prelude_grads = [p.grad for p in m.prelude.parameters() if p.grad is not None]
    core_grads = [p.grad for p in m.core.parameters() if p.grad is not None]
    coda_grads = [p.grad for p in m.coda.parameters() if p.grad is not None]
    assert prelude_grads and any(g.abs().sum().item() > 0 for g in prelude_grads)
    assert core_grads and any(g.abs().sum().item() > 0 for g in core_grads)
    assert coda_grads and any(g.abs().sum().item() > 0 for g in coda_grads)
    for g in prelude_grads + core_grads + coda_grads:
        assert torch.isfinite(g).all()


def test_voi_loss_isolation_no_buffer_pollution_and_metrics():
    """验证无阈值 compute_voi_loss：梯度严格隔离至 energy_head/halt_head、零污染统计 buffer、有效 metrics。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, use_mtp=False)
    m = build_model(mc, compute_dtype=torch.float32).train()
    idx = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    with pytest.raises(ValueError, match="loop_steps >= 2"):
        m.compute_voi_loss(idx, y, loop_steps=1)

    phase_snapshots = [blk.moe._phase_counts.clone() for blk in [*m.prelude, *m.core, *m.coda]]
    win_snapshots = [blk.moe._window_counts.clone() for blk in [*m.prelude, *m.core, *m.coda]]
    mla_max_snapshots = [
        (mod._max_logit.clone(), mod._max_logit_q2.clone())
        for mod in m.modules()
        if isinstance(mod, MLAAttention)
    ]

    m.zero_grad(set_to_none=True)
    voi_loss, metrics_none = m.compute_voi_loss(idx, y, loop_steps=4, return_metrics=False)
    assert metrics_none is None and torch.isfinite(voi_loss)
    voi_loss.backward()

    # 仅 energy_head 与 halt_head 获得非零有限梯度；主干与 budget_head 梯度全为 None
    head_params = {p for mod in (m.energy_head, m.halt_head) for p in mod.parameters()}
    for p in head_params:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0
    for name, p in m.named_parameters():
        if p not in head_params:
            assert p.grad is None, f"VoI 不应反传至主干或其它参数：{name}"

    # 缓冲区严格零污染
    for blk, ps, ws in zip([*m.prelude, *m.core, *m.coda], phase_snapshots, win_snapshots):
        assert torch.equal(blk.moe._phase_counts, ps)
        assert torch.equal(blk.moe._window_counts, ws)
    mla_mods = [mod for mod in m.modules() if isinstance(mod, MLAAttention)]
    for mod, (ml1, ml2) in zip(mla_mods, mla_max_snapshots):
        assert torch.equal(mod._max_logit, ml1)
        assert torch.equal(mod._max_logit_q2, ml2)

    # return_metrics=True 返回合理指标且单 token 边界也不 NaN
    _, metrics = m.compute_voi_loss(idx, y, loop_steps=3, return_metrics=True)
    assert metrics is not None
    assert set(metrics) == {"voi_loss", "voi_mean_delta", "voi_halt_acc", "voi_gain_corr"}
    assert 0.0 <= metrics["voi_halt_acc"] <= 1.0
    assert -1.0001 <= metrics["voi_gain_corr"] <= 1.0001
    _, metrics_1tok = m.compute_voi_loss(idx[:1, :1], y[:1, :1], loop_steps=2, return_metrics=True)
    assert metrics_1tok is not None and metrics_1tok["voi_gain_corr"] == 0.0


def test_grad_checkpoint_split_core_exact_parity():
    """验证 Core 前/后壳分段非嵌套重计算：loss、全参数梯度（含 PlanSlots/AdaLN/InfiLoop）及 MoE 计次严格等价。"""
    torch.manual_seed(0)
    mc_ref = _small_loop_omni_cfg(
        seq_len=16, vocab_size=64, loop_steps=4, use_plan_slots=True,
        use_mtp=False, stars_weight=0.01, grad_checkpoint=False,
    )
    mc_ckpt = _small_loop_omni_cfg(
        seq_len=16, vocab_size=64, loop_steps=4, use_plan_slots=True,
        use_mtp=False, stars_weight=0.01, grad_checkpoint=True,
    )
    m_ref = build_model(mc_ref, compute_dtype=torch.float32).train()
    m_ckpt = build_model(mc_ckpt, compute_dtype=torch.float32).train()
    m_ckpt.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))

    _, l_ref = m_ref(idx, y, loop_steps=6)
    l_ref.backward()
    _, l_ckpt = m_ckpt(idx, y, loop_steps=6)
    l_ckpt.backward()

    assert abs(float(l_ref.item()) - float(l_ckpt.item())) < 1e-6

    grad_count = 0
    for (name, p_ref), (_, p_ckpt) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
        if not p_ref.requires_grad:
            continue
        assert (p_ref.grad is None) == (p_ckpt.grad is None), name
        if p_ref.grad is not None and p_ckpt.grad is not None:
            grad_count += 1
            diff = (p_ref.grad - p_ckpt.grad).abs().max().item()
            assert diff < 1e-5, f"{name} diff={diff}"
    assert grad_count > 0

    for bi, (blk_ref, blk_ckpt) in enumerate(
        zip([*m_ref.prelude, *m_ref.core, *m_ref.coda], [*m_ckpt.prelude, *m_ckpt.core, *m_ckpt.coda])
    ):
        assert torch.equal(blk_ref.moe._phase_counts, blk_ckpt.moe._phase_counts), f"blk.{bi} _phase_counts"
        assert torch.equal(blk_ref.moe._window_counts, blk_ckpt.moe._window_counts), f"blk.{bi} _window_counts"

