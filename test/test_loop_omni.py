# -*- coding: utf-8 -*-
"""Loop-Omni v2 极简纯核（Arm 7b）全栈回归测试：架构契约、收缩锚点、单相 MoE、MuonClip 短路、VoI 离线校准。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import scripts.calibrate_voi as voi_mod
import src.train as train_mod
from src.checkpoint import assert_matches, load_checkpoint, save_checkpoint
from src.config import ConfigError, ModelConfig, TrainConfig, derive
from src.experiment import RunLogger
from src.loop_omni import (
    AnchorRMSNorm,
    DEFAULT_LOOP_OMNI_PARAMS,
    IsoExpMoE,
    KDAAttention,
    LoopOmniConfig,
    LoopOmniModel,
    MLAAttention,
    _build_doc_causal_mask,
    _soft_floor_delta_h,
    apply_rotary,
    build_rotary,
)
from src.model import build_model
from src.optim import MUON_ALLOWED_LEAVES, NorMuon, build_optimizer, optimizer_group_ledger
from src.tokenizer import load_tokenizer
from src.train import HealthAbortError, evaluate_health_probe, run_training

EXPECTED_22_KEYS = frozenset({
    "prelude_layers", "core_layers", "coda_layers",
    "loop_steps", "loop_train_min", "loop_train_max", "loop_train_decay",
    "mla_every", "mla_dc", "mla_rope_dim",
    "moe_shared", "moe_shared_dim", "moe_routed_pc", "moe_routed_core",
    "moe_routed_dim", "moe_topk",
    "tie_embeddings", "grad_checkpoint",
    "muon_clip_tau", "router_bias_lr", "core_lr_scale", "infi_beta",
})

EXPECTED_DIAG_14_KEYS = frozenset({
    "infi_gamma_r", "infi_s_abs_mean", "core_rel_diff",
    "prelude_to_loop1_rel_diff", "h_orth_ratio",
    "moe_core_active_ratio", "moe_pc_active_ratio",
    "moe_core_max_load", "moe_core_entropy_norm",
    "moe_window_tokens", "moe_bias_abs_max", "moe_core_loop_jaccard",
    "mla_max_logit_peak", "muon_clip_rate",
})


def _small_loop_omni_cfg(seq_len: int = 32, vocab_size: int = 257, **overrides) -> ModelConfig:
    params = {
        "prelude_layers": 2,
        "core_layers": 2,
        "coda_layers": 2,
        "loop_steps": 3,
        "loop_train_min": 0,
        "loop_train_max": 0,
        "loop_train_decay": 0.0,
        "mla_every": 2,
        "mla_dc": 32,
        "mla_rope_dim": 16,
        "moe_shared": 1,
        "moe_shared_dim": 64,
        "moe_routed_pc": 4,
        "moe_routed_core": 8,
        "moe_routed_dim": 64,
        "moe_topk": 2,
        "tie_embeddings": True,
        "grad_checkpoint": False,
        "muon_clip_tau": 0.0,
        "router_bias_lr": 0.002,
        "core_lr_scale": 0.5,
        "infi_beta": 0.9,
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
# 1. 22 项精简配置、50M v2 参数与键数、固定交替 RoPE/NoPE 与 C4/纯核红线
# ---------------------------------------------------------------------------

def test_config_derive_loop_omni_v2_22_params():
    assert set(DEFAULT_LOOP_OMNI_PARAMS) == EXPECTED_22_KEYS
    assert len(DEFAULT_LOOP_OMNI_PARAMS) == 22
    assert DEFAULT_LOOP_OMNI_PARAMS["muon_clip_tau"] == pytest.approx(0.0)
    assert DEFAULT_LOOP_OMNI_PARAMS["infi_beta"] == pytest.approx(0.9)

    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    assert cfg.model.arch == "loop_omni"
    assert cfg.model.n_embd == 256 and cfg.model.n_head == 4
    assert set(cfg.model.loop_omni) == EXPECTED_22_KEYS
    assert cfg.model.loop_omni["grad_checkpoint"] is True
    assert cfg.model.loop_omni["muon_clip_tau"] == pytest.approx(0.0)
    assert cfg.model.loop_omni["router_bias_lr"] == pytest.approx(0.002)

    raw_ext = json.loads(Path("configs/loop-omni-50m-extrap.json").read_text(encoding="utf-8"))
    cfg_ext = derive(raw_ext)
    assert set(cfg_ext.model.loop_omni) == EXPECTED_22_KEYS
    assert cfg_ext.model.loop_omni["loop_train_min"] == 1
    assert cfg_ext.model.loop_omni["loop_train_max"] == 8
    assert cfg_ext.model.loop_omni["loop_train_decay"] == pytest.approx(0.75)

    # LoopOmniConfig 边界校验（含内部固定常量默认值）
    c_def = LoopOmniConfig(sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32)
    assert c_def.adamw_lr_scale == pytest.approx(0.125)
    assert c_def.adamw_eps == pytest.approx(1e-8)
    assert c_def.bias_clamp == pytest.approx(2.0)
    assert c_def.rope_base == pytest.approx(10000.0)
    with pytest.raises(ValueError, match="loop_train_min"):
        LoopOmniConfig(sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
                       loop_steps=4, loop_train_min=5, loop_train_max=6)
    with pytest.raises(ValueError, match="loop_train_decay"):
        LoopOmniConfig(sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32,
                       loop_steps=4, loop_train_min=1, loop_train_max=8, loop_train_decay=1.0)
    with pytest.raises(ValueError, match="infi_beta"):
        LoopOmniConfig(sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32, infi_beta=0.0)
    with pytest.raises(ValueError, match="muon_clip_tau"):
        LoopOmniConfig(sequence_len=32, vocab_size=64, n_embd=64, n_head=2, head_dim=32, muon_clip_tau=-1.0)

    bad_extra = json.loads(json.dumps(raw))
    bad_extra["model"]["loop_omni"]["gdla_group"] = 4
    with pytest.raises(ConfigError, match="未知字段"):
        derive(bad_extra)


def test_50m_v2_param_budget_prelude_norm_and_pure_core_redline():
    """校验 50M v2 精确参数 (51,478,244)、301 键、固定交替 RoPE/NoPE 与彻底移除冗余机制。"""
    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    cfg.model.vocab_size = 65536
    m = build_model(cfg.model, compute_dtype=torch.float32)
    assert isinstance(m, LoopOmniModel)

    assert m.num_params() == 51_478_244
    assert m.num_scaling_params() == 34_701_028
    assert len(m.state_dict()) == 301
    assert m.lm_head.weight is m.wte.weight
    assert isinstance(m.prelude_norm, AnchorRMSNorm) and m.prelude_norm.init_scale == pytest.approx(1.0)

    # 50M (4,4,4)：9 KDA + 3 MLA，L3/L7 RoPE, L11 NoPE
    kda_cnt = sum(1 for blk in (*m.prelude, *m.core, *m.coda) if not blk.use_mla)
    mla_blocks = [blk for blk in (*m.prelude, *m.core, *m.coda) if blk.use_mla]
    assert (kda_cnt, len(mla_blocks)) == (9, 3)
    assert [b.attn.rope_dim for b in mla_blocks] == [32, 32, 0]

    # 纯核红线：彻底无 GDLA / ReadGate / AdaLN / delta_norm / PlanSlots / MTP / 在线 VoI 头 / post-WQ Norm
    names = [n.lower() for n, _ in m.named_modules()] + [n.lower() for n, _ in m.named_parameters()]
    for forbidden in (
        "k_nope", "q_nope_norm", "w_q2_", "w_uk2", "w_lambda",
        "mla_read_gate", "film_net", "delta_norm", "plan_slots",
        "mtp_block", "halt_head", "energy_head", "budget_head",
    ):
        assert not any(forbidden in n for n in names), f"不应残留已删除组件: {forbidden}"
    assert not hasattr(m, "compute_voi_loss")

    # (4,8,4) 固定全局交替：L3(RoPE), L7(NoPE), L11(RoPE), L15(NoPE)
    mc484 = _small_loop_omni_cfg(prelude_layers=4, core_layers=8, coda_layers=4, mla_every=4, mla_rope_dim=16)
    m484 = build_model(mc484, compute_dtype=torch.float32)
    mla484 = [(i, blk.attn.rope_dim) for i, blk in enumerate((*m484.prelude, *m484.core, *m484.coda)) if blk.use_mla]
    assert mla484 == [(3, 16), (7, 0), (11, 16), (15, 0)]

    # set_kda_ckpt_step 联动全模型 KDA
    m.set_kda_ckpt_step(8)
    assert all(sub.kda_ckpt_step == 8 for sub in m.modules() if isinstance(sub, KDAAttention))
    m.set_kda_ckpt_step(None)
    assert all(sub.kda_ckpt_step is None for sub in m.modules() if isinstance(sub, KDAAttention))


# ---------------------------------------------------------------------------
# 2. 五组 NorMuon 参数分类与 MUON_ALLOWED_LEAVES 硬断言
# ---------------------------------------------------------------------------

def test_normuon_five_groups_v2_and_whitelist_assertion():
    """校验 v2 五组归属、统一 adamw_lr_scale 与 MUON_ALLOWED_LEAVES 阻断断言。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(tie_embeddings=False, core_lr_scale=0.5)
    m = build_model(mc, compute_dtype=torch.float32)
    m.cfg.adamw_lr_scale = 0.1
    m.cfg.adamw_eps = 3e-9
    opt = build_optimizer(m, _train_cfg("normuon", lr=0.01))
    assert isinstance(opt, NorMuon) and len(opt.param_groups) == 5

    by_name = {g["name"]: g for g in opt.param_groups}
    assert set(by_name) == {"muon_pc", "muon_core", "adamw_embed", "adamw_ctrl", "adamw_nodcy"}
    assert by_name["muon_pc"]["base_lr"] == pytest.approx(0.01)
    assert by_name["muon_core"]["base_lr"] == pytest.approx(0.005)
    for gname, exp_wd in (("adamw_embed", 0.0), ("adamw_ctrl", 0.01), ("adamw_nodcy", 0.0)):
        assert by_name[gname]["base_lr"] == pytest.approx(0.001)
        assert by_name[gname]["weight_decay"] == pytest.approx(exp_wd)
        assert by_name[gname]["adamw_eps"] == pytest.approx(3e-9)

    ids = {k: {id(p) for p in g["params"]} for k, g in by_name.items()}
    muon_all = ids["muon_pc"] | ids["muon_core"]
    assert id(m.wte.weight) in ids["adamw_embed"] and id(m.lm_head.weight) in ids["adamw_embed"]

    for p in (m.infi_scorer.weight, m.prelude[0].attn.w_beta.weight, m.core[0].moe.router.weight):
        assert id(p) in ids["adamw_ctrl"] and id(p) not in muon_all
    for p in (m.prelude_norm.weight, m.prelude[0].attn.a_bias, m.prelude[0].attn.q_conv, m.prelude[0].attn.w_beta.bias):
        assert id(p) in ids["adamw_nodcy"] and id(p) not in muon_all
    assert id(m.prelude[0].moe.w_gate) in ids["muon_pc"]
    assert id(m.core[0].moe.w_gate) in ids["muon_core"]

    ledger = optimizer_group_ledger(opt)
    assert sum(row["params"] for row in ledger) == m.num_params()
    assert sum(len(s) for s in ids.values()) == sum(1 for _ in m.parameters())

    m.rogue_proj = nn.Linear(32, 32, bias=False)
    assert "rogue_proj.weight" not in MUON_ALLOWED_LEAVES
    with pytest.raises(ValueError, match="白名单硬断言"):
        build_optimizer(m, _train_cfg("normuon"))


# ---------------------------------------------------------------------------
# 3. 收缩锚点 0.5*(h+e) 有界不动点 & InfiLoop 双保险
# ---------------------------------------------------------------------------

def test_contractive_anchor_bounded_h_orth_and_infiloop():
    """验证收缩锚点 0.5*(h+e) 将正交分量锁定有界不动点、零残差时精确恒等，且 InfiLoop D_0=0 生效。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    assert m.infi_scorer.bias is None

    idx = torch.randint(0, 64, (2, 16))
    # 1. Step-0 InfiLoop 稳态表精确对齐: [1.0, 1/1.9, 1/2.71, 1/3.439]
    stats0 = m.diagnostic_stats(idx)
    expected = [1.0, 1.0 / 1.9, 1.0 / 2.71, 1.0 / 3.439]
    for got, exp in zip(stats0["infi_gamma_r"], expected):
        assert got == pytest.approx(exp, abs=1e-4)

    # 2. 收缩锚点有界性：跨 R=4 -> 16 -> 24 正交比 h_orth_ratio 保持有界不发散
    ratios = [m.diagnostic_stats(idx, loop_steps=r)["h_orth_ratio"] for r in (1, 4, 16, 24)]
    assert all(math.isfinite(v) and 0.0 <= v < 2.0 for v in ratios), ratios
    assert ratios[-1] < 1.5 * max(ratios[1], 0.25), f"深外推 h_orth_ratio 异常膨胀: {ratios}"

    # 3. 极端压低 infi_scorer：gamma_1 严格 == 1.0，|s_r| <= 2.0，后续 gamma_r 永不归零
    with torch.no_grad():
        m.infi_scorer.weight.fill_(-100.0)
    stats_adv = m.diagnostic_stats(idx)
    assert stats_adv["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert stats_adv["infi_s_abs_mean"] <= 2.0 + 1e-6
    assert all(g > 0.005 for g in stats_adv["infi_gamma_r"][1:])

    # 4. 收缩锚点不动点精确校验：Core 残差清零时 0.5*(h+e) 将任意偏离 h 严格拉向 e（r=0 恒等）
    with torch.no_grad():
        for blk in m.core:
            blk.attn.wo.weight.zero_()
            blk.moe.w_s_down.weight.zero_()
            blk.moe.w_down.zero_()
        e = torch.randn(2, 16, 64)
        h_off = e + 2.0 * torch.randn_like(e)
        D = torch.zeros(2, 16, 1)
        h1, _, D1 = m._forward_core_step(
            h_off, e, torch.zeros_like(e), D, is_first=True, attn_mask=None, reset_mask=None
        )
        assert torch.allclose(h1, 0.5 * (h_off + e), atol=1e-5)
    stats_zero = m.diagnostic_stats(idx, loop_steps=4)
    assert stats_zero["h_orth_ratio"] == pytest.approx(0.0, abs=1e-5)
    assert stats_zero["core_rel_diff"] == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. 纯净 MLA 吸收等价、C3 文档掩码、muon_clip_tau=0 短路与激活裁剪
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rope_dim", [16, 0])
def test_mla_pure_absorbed_matches_unabsorbed(rope_dim: int):
    """纯净 H 头 MLA 吸收态与显式展开路径严格等价（RoPE & NoPE）。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(
        sequence_len=32, vocab_size=128, n_embd=64, n_head=4, head_dim=16,
        mla_dc=32, mla_rope_dim=rope_dim,
    )
    mla = MLAAttention(cfg, rope_dim=rope_dim).eval()
    with torch.no_grad():
        for p in mla.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, std=0.15)

    B, T, d = 2, 18, 64
    H, dh, dc = cfg.n_head, cfg.head_dim, cfg.mla_dc
    x = torch.randn(B, T, d)
    cos, sin = build_rotary(cfg.sequence_len, rope_dim) if rope_dim > 0 else (None, None)

    with torch.no_grad():
        out_abs = mla(x, cos=cos, sin=sin)
        kv = mla.w_dkv(x)
        c_kv = mla.kv_norm(kv[..., :dc])
        w_uk = mla.w_uk.weight.view(H, dh, dc)
        w_uv = mla.w_uv.weight.view(H, dh, dc)
        q = mla.w_q_nope(x).view(B, T, H, dh).transpose(1, 2)
        k = torch.einsum("btc,hdc->bhtd", c_kv, w_uk)
        v = torch.einsum("btc,hdc->bhtd", c_kv, w_uv)
        if rope_dim > 0:
            kr = apply_rotary(mla.kr_norm(kv[..., dc:]).unsqueeze(1), cos, sin)
            qr = apply_rotary(mla.w_q_rope(x).view(B, T, H, rope_dim).transpose(1, 2), cos, sin)
            q = torch.cat([q, qr], dim=-1)
            k = torch.cat([k, kr.expand(B, H, T, rope_dim)], dim=-1)
        o_head = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=mla.attn_scale).transpose(1, 2)
        gate = torch.sigmoid(mla.w_gate(x)).view(B, T, H, dh)
        out_unabs = mla.wo((o_head * gate).reshape(B, T, H * dh))

    assert torch.allclose(out_abs, out_unabs, atol=1e-4, rtol=1e-4), (out_abs - out_unabs).abs().max().item()


def test_mla_c3_doc_mask_isolates_packed_documents():
    """验证 C3 文档块对角掩码隔离跨 BOS 泄漏，且 reset_mask=None 或 T<=1 走原生快路径。"""
    assert _build_doc_causal_mask(None) is None
    assert _build_doc_causal_mask(torch.zeros(2, 1, dtype=torch.bool)) is None
    r_no_mid = torch.zeros(2, 16, dtype=torch.bool)
    r_no_mid[:, 0] = True
    expected_tril = torch.tril(torch.ones((16, 16), dtype=torch.bool)).view(1, 1, 16, 16).expand(2, 1, 16, 16)
    assert torch.equal(_build_doc_causal_mask(r_no_mid), expected_tril)

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        torch.manual_seed(0)
        cfg = LoopOmniConfig(sequence_len=32, vocab_size=128, n_embd=64, n_head=4, head_dim=16, mla_dc=32, mla_rope_dim=16)
        dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        mla = MLAAttention(cfg, rope_dim=16).to(dev).eval()
        cos, sin = [t.to(dev) for t in build_rotary(32, 16)]
        x1 = torch.randn(2, 24, 64, device=dev, dtype=dtype)
        x2 = x1.clone()
        x2[:, :12] = torch.randn_like(x2[:, :12])
        reset = torch.zeros(2, 24, dtype=torch.bool, device=dev)
        reset[:, 12] = True
        with torch.no_grad():
            y1 = mla(x1, cos=cos, sin=sin, reset_mask=reset)
            y2 = mla(x2, cos=cos, sin=sin, reset_mask=reset)
        tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
        assert torch.allclose(y1[:, 12:], y2[:, 12:], atol=tol, rtol=tol)
        assert not torch.allclose(y1[:, :12], y2[:, :12], atol=1e-3)


def test_muon_clip_zero_tau_short_circuit_and_active_clip(monkeypatch):
    """验证 muon_clip_tau=0 训练期零 O(T²) 追踪短路；tau>0 仅裁剪 Q/UK/Q_rope 且不碰 w_dkv/norms。"""
    torch.manual_seed(0)
    # 1. muon_clip_tau == 0.0 -> 训练热路径绝不调用 _track_max_logit / _block_max_logit
    m0 = build_model(_small_loop_omni_cfg(muon_clip_tau=0.0), compute_dtype=torch.float32).train()
    calls = {"track": 0, "block": 0}
    orig_track = MLAAttention._track_max_logit
    orig_block = MLAAttention._block_max_logit

    def _spy_track(self, *a, **kw):
        calls["track"] += 1
        return orig_track(self, *a, **kw)

    def _spy_block(self, *a, **kw):
        calls["block"] += 1
        return orig_block(self, *a, **kw)

    monkeypatch.setattr(MLAAttention, "_track_max_logit", _spy_track)
    monkeypatch.setattr(MLAAttention, "_block_max_logit", _spy_block)

    x = torch.randint(0, 257, (2, 16))
    y = torch.randint(0, 257, (2, 16))
    _, loss = m0(x, y)
    loss.backward()
    m0.post_step()
    assert calls["track"] == 0 and calls["block"] == 0
    assert m0.step_window_stats(reset=True) == {
        "mla_max_logit_peak": 0.0, "muon_clip_triggers": 0, "muon_clip_steps": 0,
    }
    # Tier-2 diagnostic_stats 即使 tau=0 仍通过 _diag 采集真实 MLA 峰值
    diag0 = m0.diagnostic_stats(x)
    assert calls["block"] > 0 and diag0["mla_max_logit_peak"] > 0.0
    monkeypatch.undo()

    # 2. muon_clip_tau > 0.0 -> 触发无同步裁剪，保护 w_dkv / kv_norm / kr_norm，step_window_stats 正确读写与清零
    mc = _small_loop_omni_cfg(muon_clip_tau=0.05)
    m = build_model(mc, compute_dtype=torch.float32).train()
    mla: MLAAttention = next(blk.attn for blk in m.prelude if blk.use_mla)  # type: ignore[assignment]
    with torch.no_grad():
        mla.w_q_nope.weight.mul_(20.0)
        mla.w_uk.weight.mul_(5.0)
        mla.w_q_rope.weight.mul_(10.0)

    _, loss = m(x, y)
    loss.backward()
    w_dkv_0 = mla.w_dkv.weight.detach().clone()
    kv_norm_0 = mla.kv_norm.weight.detach().clone()
    kr_norm_0 = mla.kr_norm.weight.detach().clone()
    wq_0 = mla.w_q_nope.weight.detach().clone()
    wuk_0 = mla.w_uk.weight.detach().clone()
    wqr_0 = mla.w_q_rope.weight.detach().clone()

    m.post_step()
    assert torch.equal(mla.w_dkv.weight, w_dkv_0)
    assert torch.equal(mla.kv_norm.weight, kv_norm_0)
    assert torch.equal(mla.kr_norm.weight, kr_norm_0)
    assert not torch.equal(mla.w_q_nope.weight, wq_0)
    assert not torch.equal(mla.w_uk.weight, wuk_0)
    assert not torch.equal(mla.w_q_rope.weight, wqr_0)

    peek = m.step_window_stats(reset=False)
    assert set(peek) == {"mla_max_logit_peak", "muon_clip_triggers", "muon_clip_steps"}
    assert peek["mla_max_logit_peak"] > 0.05 and peek["muon_clip_triggers"] >= 1 and peek["muon_clip_steps"] == 3
    popped = m.step_window_stats(reset=True)
    assert popped == peek
    assert m.step_window_stats(reset=False) == {
        "mla_max_logit_peak": 0.0, "muon_clip_triggers": 0, "muon_clip_steps": 0,
    }


# ---------------------------------------------------------------------------
# 5. KDA 1D a_bias & C3 隔离 + 单相 IsoExpMoE + 软地板 delta_h + tot>=4*N_r 护栏
# ---------------------------------------------------------------------------

def test_kda_1d_multiscale_abias_and_c3_isolation():
    """验证 KDA 1D (H*d_h,) 多尺度 a_bias、移除死方法 _causal_dwconv 及 C3 跨文档零泄漏。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(sequence_len=32, vocab_size=128, n_embd=64, n_head=2, head_dim=32, bos_id=120)
    layer = KDAAttention(cfg).eval()
    assert not hasattr(layer, "_causal_dwconv")
    assert layer.a_bias.shape == (64,)
    assert layer.a_bias[0].item() == pytest.approx(1.0)
    assert layer.a_bias[31].item() == pytest.approx(5.0)
    assert layer.a_bias[32].item() == pytest.approx(1.0)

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


def test_single_phase_isoexp_moe_soft_floor_delta_h_and_tot_guard():
    """验证单相 1D expert_bias、tot >= 4*N_r 小批噪声护栏与零参软地板 delta_h 归一化。"""
    torch.manual_seed(0)
    moe = IsoExpMoE(
        d_model=32, n_shared=1, d_shared=32, n_routed=8, d_routed=32, topk=1,
        is_core=True, bias_lr=0.5, bias_clamp=2.0,
    ).train()
    assert moe.expert_bias.shape == (8,)
    assert moe._step_counts.shape == (8,)
    assert moe._window_counts.shape == (8,)

    # 1. 小批 tot < 4 * N_r (16 < 32)：严禁游走，expert_bias 逐位不变，_step_counts 清零
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0].fill_(-30.0)
        moe.expert_bias.copy_(torch.linspace(-0.3, 0.3, 8))
        moe.expert_bias[0] = 1.2
    bias_before = moe.expert_bias.clone()
    x_small = torch.ones(2, 8, 32)  # 16 hits < 4*8 = 32
    out_small = moe(x_small, delta_h_feat=torch.zeros_like(x_small))
    assert out_small.shape == (2, 8, 32)
    assert int(moe._step_counts[0].item()) == 16  # 1.2 偏置唤醒极低 logit 专家 0
    moe.update_bias()
    assert torch.equal(moe.expert_bias, bias_before), "tot < 4*N_r 时不应更新 expert_bias"
    assert int(moe._step_counts.sum().item()) == 0

    # 2. 充足批 tot >= 4 * N_r (32 >= 32)：触发去均值与 [-bias_clamp, +bias_clamp] 钳位更新
    x_big = torch.ones(4, 8, 32)  # 32 hits >= 32
    moe(x_big, delta_h_feat=torch.zeros_like(x_big))
    moe.update_bias()
    assert not torch.equal(moe.expert_bias, bias_before)
    assert moe.expert_bias.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert moe.expert_bias.abs().max().item() <= 2.0 + 1e-6
    assert int(moe._step_counts.sum().item()) == 0

    # 3. 零参软地板 _soft_floor_delta_h：零输入归零、微小噪声平滑衰减、大信号趋近单位 RMS
    zero_dh = torch.zeros(2, 4, 32)
    assert torch.equal(_soft_floor_delta_h(zero_dh, torch.float32), zero_dh)
    tiny_dh = torch.full((2, 4, 32), 1e-4)
    tiny_out = _soft_floor_delta_h(tiny_dh, torch.float32)
    assert tiny_out.abs().max().item() < 0.003  # 1e-4 / 0.05 ≈ 0.002，绝不放大成 1.0！
    big_dh = torch.randn(2, 4, 32) * 5.0
    big_out = _soft_floor_delta_h(big_dh, torch.float32)
    big_rms = big_out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(big_rms, torch.ones_like(big_rms), atol=1e-2)


# ---------------------------------------------------------------------------
# 6. 非嵌套单层 grad_checkpoint + record_stats 1:1 精确等价
# ---------------------------------------------------------------------------

def test_grad_checkpoint_exact_parity_and_single_stat_count():
    """验证 grad_checkpoint=True/False 在 loss、全参数梯度、MoE 1D 计次及 MLA 峰值上 1:1 等价。"""
    torch.manual_seed(0)
    mc_ref = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, grad_checkpoint=False, muon_clip_tau=100.0)
    mc_ckpt = _small_loop_omni_cfg(seq_len=16, vocab_size=64, loop_steps=4, grad_checkpoint=True, muon_clip_tau=100.0)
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
        assert (p_ref.grad is None) == (p_ckpt.grad is None), name
        if p_ref.grad is not None and p_ckpt.grad is not None:
            grad_count += 1
            diff = (p_ref.grad - p_ckpt.grad).abs().max().item()
            assert diff < 1e-5, f"{name} diff={diff}"
    assert grad_count > 0

    for bi, (b_ref, b_ckpt) in enumerate(
        zip([*m_ref.prelude, *m_ref.core, *m_ref.coda], [*m_ckpt.prelude, *m_ckpt.core, *m_ckpt.coda])
    ):
        assert torch.equal(b_ref.moe._step_counts, b_ckpt.moe._step_counts), f"blk.{bi} _step_counts"
        assert torch.equal(b_ref.moe._window_counts, b_ckpt.moe._window_counts), f"blk.{bi} _window_counts"
        if b_ref.use_mla:
            assert torch.allclose(b_ref.attn._max_logit, b_ckpt.attn._max_logit, atol=1e-6)


# ---------------------------------------------------------------------------
# 7. 14 项探针契约、无界外推、20 步短训、门禁/熔断、检查点与 CUDA 50M
# ---------------------------------------------------------------------------

def test_diagnostic_stats_14_keys_h_orth_and_unbounded_extrapolation():
    """验证 diagnostic_stats 精确 14 键集、reset_mask 透传与无界外推 R=1..24。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
    m = build_model(mc, compute_dtype=torch.float32).eval()
    idx = torch.randint(0, 128, (2, 16))
    rm = torch.zeros(2, 16, dtype=torch.bool)
    rm[:, 8] = True

    stats = m.diagnostic_stats(idx, loop_steps=4, reset_mask=rm)
    assert set(stats) == EXPECTED_DIAG_14_KEYS
    assert len(stats["infi_gamma_r"]) == 4
    assert stats["h_orth_ratio"] >= 0.0 and math.isfinite(stats["h_orth_ratio"])

    for r in (1, 2, 4, 8, 16, 24):
        logits, loss = m(idx, loop_steps=r, reset_mask=rm)
        assert loss is None and logits is not None
        assert logits.shape == (2, 16, 128) and torch.isfinite(logits).all()


def test_short_20step_train_v2_green_probe():
    """20 步短训证实收敛、core_rel_diff > 0.05、h_orth_ratio 稳态且 v2 健康探针全绿。"""
    torch.manual_seed(42)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128, loop_steps=4)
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
    assert set(stats) == EXPECTED_DIAG_14_KEYS
    stats["grad_norm"] = gn
    stats["loss"] = losses[-1]
    assert stats["core_rel_diff"] > 0.05, stats
    assert stats["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= stats["h_orth_ratio"] <= 2.5
    verdict = evaluate_health_probe(stats, step_done=20, warmup_steps=5, bias_clamp=2.0, loop_steps=4)
    assert verdict["status"] == "ok", f"健康探针非全绿: {verdict}, stats={stats}"


def test_train_mix_manifest_gate_health_abort_and_redline_two_strikes(tmp_path, monkeypatch):
    """校验 mix_manifest 门禁、v2 探针事件、CRITICAL 熔断与 REDLINE 连续 2 次熔断。"""
    ok_stats = {
        "infi_gamma_r": [1.0, 0.50, 0.35, 0.28], "infi_s_abs_mean": 0.3,
        "core_rel_diff": 0.25, "prelude_to_loop1_rel_diff": 0.30, "h_orth_ratio": 0.53,
        "moe_core_active_ratio": 0.96, "moe_pc_active_ratio": 1.0,
        "moe_core_max_load": 1.8, "moe_core_entropy_norm": 0.92,
        "moe_window_tokens": 32768, "moe_bias_abs_max": 0.2, "moe_core_loop_jaccard": 0.48,
        "mla_max_logit_peak": 12.0, "muon_clip_rate": 0.0, "muon_clip_window_steps": 100,
        "grad_norm": 1.2, "loss": 3.5,
    }
    assert evaluate_health_probe(ok_stats, step_done=300, warmup_steps=300)["status"] == "ok"
    assert evaluate_health_probe({**ok_stats, "infi_gamma_r": [0.95, 0.5, 0.35, 0.28]}, step_done=300, warmup_steps=300)["status"] == "critical"
    assert evaluate_health_probe({**ok_stats, "h_orth_ratio": 3.0}, step_done=300, warmup_steps=300)["status"] == "warn"
    assert evaluate_health_probe({**ok_stats, "core_rel_diff": 0.02}, step_done=300, warmup_steps=300)["status"] == "redline"

    tok = load_tokenizer("byte")
    enc_dir = tmp_path / "data" / "derived" / f"toy-{tok.fingerprint}"
    enc_dir.mkdir(parents=True)
    arr = np.random.default_rng(123).integers(32, 122, size=2048, dtype=np.uint16)
    arr[::128] = tok.bos_id
    np.save(enc_dir / "shard_000.npy", arr)
    (enc_dir / "mix_manifest.json").write_text(json.dumps({"gate_passed": False}), encoding="utf-8")

    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=tok.vocab_size, loop_steps=3)
    intent = {
        "name": "omni-v2-gate",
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
    run_bad = RunLogger.create(tmp_path / "runs", "bad")
    try:
        with pytest.raises(ValueError, match="gate_passed"):
            run_training(cfg, run_bad, device=torch.device("cpu"), max_steps=2, project_root=tmp_path)
    finally:
        run_bad.close()

    (enc_dir / "mix_manifest.json").write_text(json.dumps({"gate_passed": True}), encoding="utf-8")
    run_ok = RunLogger.create(tmp_path / "runs", "ok")
    try:
        res = run_training(cfg, run_ok, device=torch.device("cpu"), max_steps=4, project_root=tmp_path)
    finally:
        run_ok.close()
    assert res["steps"] == 4 and res["stopped"] is False
    metrics = [json.loads(ln) for ln in (run_ok.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    health_evs = [ev for ev in metrics if ev.get("event") == "health"]
    assert len(health_evs) >= 2 and "h_orth_ratio" in health_evs[-1]

    # 连续两次 REDLINE 在 step=4 熔断
    orig_diag = LoopOmniModel.diagnostic_stats

    def _redline_diag(self, idx, **kwargs):
        s = orig_diag(self, idx, **kwargs)
        s["core_rel_diff"] = 0.02  # REDLINE (< 0.03), 非 CRITICAL (>= 0.015)
        return s

    monkeypatch.setattr(LoopOmniModel, "diagnostic_stats", _redline_diag)
    run_red = RunLogger.create(tmp_path / "runs", "red2")
    try:
        with pytest.raises(HealthAbortError) as ei:
            run_training(cfg, run_red, device=torch.device("cpu"), max_steps=6, project_root=tmp_path)
    finally:
        run_red.close()
    assert ei.value.step == 4
    assert (run_red.run_dir / "checkpoints" / "step_000004_abort.pt").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_bf16_50m_v2_step_and_vram_green_zone():
    """在真实 CUDA 上跑通 50M v2 BF16 全链路（NVRTC KDA + MoE + 纯净 MLA + 零同步 post_step）。"""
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
    x[0, 512] = 65535
    y = torch.roll(x, shifts=-1, dims=1)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        m.post_step()
        assert torch.isfinite(loss)

    assert m.step_window_stats(reset=True)["muon_clip_steps"] == 0
    stats = m.diagnostic_stats(x)
    assert set(stats) == EXPECTED_DIAG_14_KEYS
    assert stats["core_rel_diff"] > 0.05 and stats["infi_gamma_r"][0] == pytest.approx(1.0, abs=1e-6)
    assert 0.0 <= stats["h_orth_ratio"] < 2.0
    peak_alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    assert peak_alloc_gib < 5.0, f"50M v2 micro=2 峰值显存超安全区: {peak_alloc_gib:.2f} GiB"
    del m, opt, x, y
    torch.cuda.empty_cache()


def test_overfit_generate_and_checkpoint_resume_roundtrip(tmp_path):
    """小批过拟合、生成协议与检查点往返（保留权重共享）。"""
    torch.manual_seed(42)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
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
    assert losses[-1] < losses[0] - 0.5

    m.eval()
    gen = m.generate(torch.tensor([[120, 5, 6]], dtype=torch.long), max_new_tokens=6,
                     temperature=1.0, top_k=10, repetition_penalty=1.1, no_repeat_ngram_size=2)
    assert gen.shape == (1, 9)

    tok = load_tokenizer("byte")
    full_cfg = derive({
        "name": "omni-v2-ckpt",
        "model": {
            "arch": "loop_omni", "depth": 6, "sequence_len": 32,
            "aspect_ratio": 32, "head_dim": 32, "n_kv_heads": None,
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
    })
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
                    data_state={"kind": "stream-position", "pos": 32}, cfg=full_cfg, tokenizer=tok)
    loaded = load_checkpoint(ckpt_path)
    assert assert_matches(loaded, cfg=full_cfg, tokenizer=tok) == []
    m_res = build_model(full_cfg.model, compute_dtype=torch.float32)
    opt_res = build_optimizer(m_res, full_cfg.train)
    m_res.load_state_dict(loaded.pop("model"))
    opt_res.load_state_dict(loaded.pop("optimizer"))
    assert m_res.lm_head.weight is m_res.wte.weight
    for k, v in m_ckpt.state_dict().items():
        assert torch.equal(m_res.state_dict()[k], v), k


# ---------------------------------------------------------------------------
# 8. 独立后训工具 scripts/calibrate_voi.py 端到端单测（API + CLI + 零污染）
# ---------------------------------------------------------------------------

def test_calibrate_voi_end_to_end_api_and_cli(tmp_path):
    """验证 scripts/calibrate_voi.py：VoIHead(256)==514 参、冻结主干零污染、CLI 落盘 <ckpt>.voi.pt。"""
    assert sum(p.numel() for p in voi_mod.VoIHead(256).parameters()) == 514

    torch.manual_seed(0)
    tok = load_tokenizer("byte")
    mc = _small_loop_omni_cfg(seq_len=16, vocab_size=tok.vocab_size, loop_steps=3)
    full_cfg = derive({
        "name": "omni-v2-voi",
        "model": {
            "arch": "loop_omni", "depth": 6, "sequence_len": 16,
            "aspect_ratio": 32, "head_dim": 32, "n_kv_heads": None,
            "loop_omni": dict(mc.loop_omni),
        },
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.1},
        "train": {
            "total_tokens": 512, "batch_tokens": 128, "micro_batch_size": 2,
            "lr": 0.01, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 4, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    })
    full_cfg.model.vocab_size = tok.vocab_size
    m = build_model(full_cfg.model, compute_dtype=torch.float32).train()
    m.set_bos_id(tok.bos_id)

    # 1. API 单测：冻结主干权重 & 零污染 MoE/MLA 缓冲区
    param_snap = {k: v.detach().clone() for k, v in m.state_dict().items()}
    step_snap = [b.moe._step_counts.clone() for b in (*m.prelude, *m.core, *m.coda)]
    win_snap = [b.moe._window_counts.clone() for b in (*m.prelude, *m.core, *m.coda)]
    batches = [(torch.randint(0, tok.vocab_size, (2, 16)), torch.randint(0, tok.vocab_size, (2, 16))) for _ in range(4)]

    voi_head, metrics = voi_mod.calibrate_voi_from_model(
        m, batches, steps=6, max_r=4, lr=1e-2, seed=0, eval_batches=3, log_every=0
    )
    assert m.training is True  # 恢复原模式
    assert isinstance(voi_head, voi_mod.VoIHead)
    d_m = full_cfg.model.n_embd
    assert sum(p.numel() for p in voi_head.parameters()) == 2 * (d_m + 1)
    assert set(metrics) == {"voi_loss", "voi_mean_delta", "voi_halt_acc", "voi_gain_corr"}
    assert 0.0 <= metrics["voi_halt_acc"] <= 1.0
    assert -1.0001 <= metrics["voi_gain_corr"] <= 1.0001
    for k, v in param_snap.items():
        assert torch.equal(m.state_dict()[k], v), f"主干权重被篡改: {k}"
    for blk, ss, ws in zip((*m.prelude, *m.core, *m.coda), step_snap, win_snap):
        assert torch.equal(blk.moe._step_counts, ss)
        assert torch.equal(blk.moe._window_counts, ws)

    # 2. CLI 端到端测试：加载 checkpoint + 数据分片 -> 原子输出 <ckpt>.voi.pt
    opt = build_optimizer(m, full_cfg.train)
    ckpt_path = tmp_path / "step_000010.pt"
    save_checkpoint(ckpt_path, step=10, model=m, optimizer=opt,
                    data_state={"kind": "stream-position", "pos": 0}, cfg=full_cfg, tokenizer=tok)
    shard_path = tmp_path / "val_shard.npy"
    arr = np.random.default_rng(7).integers(32, 122, size=512, dtype=np.uint16)
    arr[::64] = tok.bos_id
    np.save(shard_path, arr)

    res = voi_mod.main([
        "--checkpoint", str(ckpt_path),
        "--data-shard", str(shard_path),
        "--steps", "4",
        "--eval-batches", "2",
        "--batch-size", "2",
        "--max-r", "4",
        "--device", "cpu",
        "--log-every", "0",
    ])
    out_path = Path(f"{ckpt_path}.voi.pt")
    assert Path(res["out_path"]) == out_path and out_path.is_file()
    art = torch.load(out_path, map_location="cpu", weights_only=True)
    assert art["kind"] == voi_mod.VOI_ARTIFACT_KIND and art["d_model"] == d_m
    assert art["checkpoint_step"] == 10 and art["max_r"] == 4
    assert "voi_halt_acc" in art["metrics"] and "voi_gain_corr" in art["metrics"]
    reloaded = voi_mod.VoIHead(art["d_model"])
    reloaded.load_state_dict(art["state_dict"])
    pg, hl = reloaded(torch.randn(2, 16, d_m))
    assert pg.shape == (2, 16) and hl.shape == (2, 16)
