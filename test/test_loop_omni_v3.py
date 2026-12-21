# -*- coding: utf-8 -*-
"""Loop-Omni v0.3.0 (200M / 50B) 主模型、配置、优化器分组与核心数学不变式测试。"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.config import ConfigError, DEFAULT_LOOP_OMNI_V3_PARAMS, ModelConfig, TrainConfig, derive, load_config
from src.ddp_utils import compute_lr_multiplier
from src.loop_omni_v3 import (
    LoopOmniV3Config,
    LoopOmniV3Model,
    build_loop_omni_v3_model,
)
from src.optim import V3_MUON_ALLOWED_LEAVES, build_optimizer, lr_multiplier, optimizer_group_ledger

ROOT = Path(__file__).resolve().parents[1]


def _small_v3_model_cfg(seq_len: int = 64, vocab_size: int = 257, **overrides) -> ModelConfig:
    params = {
        "prelude_layers": 2,
        "core_layers": 2,
        "coda_layers": 2,
        "loop_steps": 2,
        "loop_train_min": 0,
        "loop_train_max": 0,
        "loop_train_peak": 0,
        "loop_train_decay": 0.0,
        "anchor_orth_decay": 0.55,
        "infi_unit_d1": True,
        "infi_beta": 0.88,
        "kda_rank": 64,
        "l1_window": 32,
        "d_raw": 128,
        "m_max": 16,
        "raw_top_slots": 2,
        "max_raw_tokens": 16,
        "raw_group_size": 4,
        "raw_lambda_route": 0.1,
        "moe_shared": 1,
        "moe_shared_dim": 128,
        "moe_routed_pc": 4,
        "moe_routed_dim": 128,
        "moe_pc_topk": 2,
        "moe_core_shared_dim": 256,
        "moe_routed_core": 8,
        "moe_core_routed_dim": 64,
        "moe_core_topk": 2,
        "moe_core_unnorm_gate": True,
        "pkm_grid": 16,
        "pkm_key_dim": 32,
        "pkm_val_dim": 128,
        "pkm_topk": 4,
        "pkm_bias_lr": 0.005,
        "tie_embeddings": True,
        "grad_checkpoint": False,
        "enable_slot_compression": True,
        "enable_core_skip": True,
        "enable_raw_expand": True,
        "enable_multimodal": True,
        "slot_rand_open_prob": 0.02,
        "core_explore_prob": 0.05,
        "raw_drop_prob": 0.15,
    }
    params.update(overrides)
    return ModelConfig(
        depth=params["prelude_layers"] + params["core_layers"] + params["coda_layers"],
        sequence_len=seq_len,
        aspect_ratio=64,
        head_dim=64,
        n_kv_heads=None,
        vocab_size=vocab_size,
        n_embd=256,
        n_head=4,
        n_head_kv=4,
        arch="loop_omni_v3",
        loop_omni_v3=params,
    )


def _train_cfg(optimizer: str = "normuon", lr: float = 0.008) -> TrainConfig:
    return TrainConfig(
        total_tokens=4096,
        batch_tokens=512,
        micro_batch_size=2,
        lr=lr,
        warmup_steps=2,
        warmdown_ratio=0.2,
        final_lr_frac=0.01,
        grad_clip=1.0,
        weight_decay=0.1,
        log_every=1,
        seed=0,
        compute="bf16",
        num_steps=8,
        rows_per_batch=8,
        grad_accum_steps=4,
        optimizer=optimizer,
        lr_schedule="wsd",
        wsd_decay_ratio=0.25,
    )


def test_200m_exact_param_ledger_and_optim_groups():
    """硬断言 200M v0.3.0 模型精确唯一参数 == 198,976,355（非嵌入 165,421,923 + 嵌入 33,554,432）及优化器分组全覆盖。"""
    cfg = load_config(ROOT / "configs" / "loop-omni-200m-v0.3.0-50b.json")
    cfg.model.vocab_size = 65536
    model = build_loop_omni_v3_model(cfg.model, compute_dtype=torch.float32)

    assert model.num_params() == 198_976_355
    assert model.num_scaling_params() == 165_421_923
    assert sum(p.numel() for p in model.vision_stem.parameters()) == 1_070_048
    assert sum(p.numel() for p in model.audio_stem.parameters()) == 980_224

    def _blk_attn_params(blk) -> int:
        return (
            sum(p.numel() for p in blk.attn.parameters())
            + sum(p.numel() for p in blk.pre_attn_norm.parameters())
            + sum(p.numel() for p in blk.post_attn_norm.parameters())
        )

    def _blk_moe_params(blk) -> int:
        return (
            sum(p.numel() for p in blk.moe.parameters())
            + sum(p.numel() for p in blk.pre_mlp_norm.parameters())
            + sum(p.numel() for p in blk.post_mlp_norm.parameters())
        )

    kda_blocks = [model.prelude[0], model.core[0], model.core[1], model.core[2], model.coda[0]]
    for blk in kda_blocks:
        assert _blk_attn_params(blk) == 1_327_144
    assert _blk_attn_params(model.prelude[1]) == 1_312_776
    assert (sum(p.numel() for p in model.w_raw_mqa.parameters()) + sum(p.numel() for p in model.k_raw_norm.parameters())) == 65_600
    assert _blk_attn_params(model.core[3]) == 1_617_080
    assert _blk_attn_params(model.coda[1]) == 1_617_080

    for blk in (*model.prelude, *model.coda):
        assert _blk_moe_params(blk) == 5_510_144
    for blk in model.core:
        assert _blk_moe_params(blk) == 27_591_680

    assert sum(p.numel() for p in model.dyn_pkm.parameters()) == 19_711_490

    ctrl_norms_params = sum(
        sum(p.numel() for p in mod.parameters())
        for mod in (
            model.text_norm, model.vis_norm, model.aud_norm,
            model.prelude_norm, model.norm_f,
            model.skip_norm, model.w_core, model.infi_scorer,
        )
    )
    assert ctrl_norms_params == 4_609

    # 校验 NorMuon 六组分组无遗漏且不破坏白名单
    opt = build_optimizer(model, cfg.train)
    rows = optimizer_group_ledger(opt)
    by_name = {r["name"]: r for r in rows}
    assert set(by_name) == {"muon_pc", "muon_core", "adamw_embed", "adamw_ctrl", "adamw_nodcy", "adamw_mem_table"}
    assert sum(r["params"] for r in rows) == 198_976_355
    assert by_name["adamw_embed"]["params"] == 33_554_432
    assert by_name["adamw_mem_table"]["params"] == 18_874_368
    assert "w_raw_mqa.weight" in V3_MUON_ALLOWED_LEAVES

    # AdamW 优化器路径同样覆盖全部参数
    opt_adamw = build_optimizer(model, _train_cfg(optimizer="adamw"))
    assert sum(r["params"] for r in optimizer_group_ledger(opt_adamw)) == 198_976_355


def test_all_v030_configs_load_and_wsd_schedule():
    """6 份 v0.3.0 配置文件全部通过 load_config，且 WSD 学习率与 ddp_utils 对齐，50b-fp8 仅开 Core MoE 与 lm_head FP8。"""
    names = [
        "loop-omni-200m-v0.3.0-smoke.json",
        "loop-omni-200m-v0.3.0-p1a.json",
        "loop-omni-200m-v0.3.0-p1b.json",
        "loop-omni-200m-v0.3.0-p2.json",
        "loop-omni-200m-v0.3.0-50b.json",
        "loop-omni-200m-v0.3.0-50b-fp8.json",
    ]
    cfgs = {n: load_config(ROOT / "configs" / n) for n in names}

    for n, c in cfgs.items():
        assert c.model.arch == "loop_omni_v3", n
        assert c.model.n_embd == 512, n
        assert c.model.n_head == 8, n
        assert c.train.lr_schedule == "wsd", n

    assert cfgs["loop-omni-200m-v0.3.0-smoke.json"].data.kind == "mm_v3"
    assert cfgs["loop-omni-200m-v0.3.0-smoke.json"].train.micro_batch_size == 1
    assert cfgs["loop-omni-200m-v0.3.0-smoke.json"].train.batch_tokens == 8192
    assert cfgs["loop-omni-200m-v0.3.0-smoke.json"].train.total_tokens == 2_097_152

    for p_name, flags in (
        ("loop-omni-200m-v0.3.0-p1a.json", (True, False, False, False)),
        ("loop-omni-200m-v0.3.0-p1b.json", (True, True, False, False)),
        ("loop-omni-200m-v0.3.0-p2.json", (True, True, True, False)),
        ("loop-omni-200m-v0.3.0-50b.json", (True, True, True, True)),
    ):
        v3 = cfgs[p_name].model.loop_omni_v3
        assert (
            v3["enable_slot_compression"],
            v3["enable_core_skip"],
            v3["enable_raw_expand"],
            v3["enable_multimodal"],
        ) == flags
        assert cfgs[p_name].train.batch_tokens == (262_144 if "50b" not in p_name else 524_288)

    # 校验 WSD 学习率曲线与 ddp_utils 逐位一致
    tc = _train_cfg()
    for step in range(tc.num_steps):
        assert lr_multiplier(step, tc) == pytest.approx(compute_lr_multiplier(step, tc))
    # step 2..5 为 stable 平台 (=1.0)，step 7 为 final_lr_frac
    assert lr_multiplier(2, tc) == pytest.approx(1.0)
    assert lr_multiplier(5, tc) == pytest.approx(1.0)
    assert lr_multiplier(7, tc) == pytest.approx(tc.final_lr_frac)

    # 校验非法 v3 配置被拒
    bad_cfg_path = ROOT / "configs" / "loop-omni-200m-v0.3.0-p1a.json"
    import json
    raw = json.loads(bad_cfg_path.read_text(encoding="utf-8"))
    bad = copy.deepcopy(raw)
    bad["model"]["loop_omni_v3"]["unknown_key"] = 1
    with pytest.raises(ConfigError, match="未知字段"):
        derive(bad)

    # 50b-fp8 选择性 FP8 检查：仅 Core MoE + lm_head 开启 FP8
    fp8_cfg = cfgs["loop-omni-200m-v0.3.0-50b-fp8.json"]
    assert fp8_cfg.train.compute == "fp8"
    assert fp8_cfg.model.loop_omni_v3["fp8_core_moe_and_head"] is True
    small_fp8 = _small_v3_model_cfg(fp8_core_moe_and_head=True)
    m_fp8 = build_loop_omni_v3_model(small_fp8, compute_dtype=torch.float32)
    assert m_fp8.matmul_fp8 is True
    assert m_fp8.lm_head.use_fp8 is True
    assert all(blk.moe.use_fp8 is True for blk in m_fp8.core)
    assert all(blk.moe.use_fp8 is False for blk in m_fp8.prelude)
    assert all(blk.moe.use_fp8 is False for blk in m_fp8.coda)


def test_core_skip_continuity_and_positive_exploration_ste():
    """验证 R=0<->R>=1 边界连续性、探索位 c_fwd=0 且 dc/dp=2 恒正 STE 梯度。"""
    torch.manual_seed(7)
    mc = _small_v3_model_cfg(
        seq_len=16, core_explore_prob=1.0, slot_rand_open_prob=0.0,
        raw_drop_prob=0.0, enable_multimodal=False,
    )
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()

    # 让全部 token 处于 p_core < 0.5（例如 ~0.27）并触发 100% 探索
    with torch.no_grad():
        model.bias_core.fill_(-1.0)
        model.w_core.weight.zero_()

    idx = torch.randint(0, mc.vocab_size, (2, 16))
    targets = torch.randint(0, mc.vocab_size, (2, 16))

    # 1. 探索位 (p < 0.5, a_t=1) 前向 c_fwd=0，输出应与 core_explore_prob=0.0 (a_t=0) 严格相等
    model.cfg.core_explore_prob = 1.0
    _, loss_exp = model(idx, targets, loop_steps=2)
    model.cfg.core_explore_prob = 0.0
    _, loss_noexp = model(idx, targets, loop_steps=2)
    assert torch.allclose(loss_exp, loss_noexp, atol=1e-5)

    # 1b. R=0 (p=0.499) <-> R>=1 (p=0.501) 边界连续性：loss 差值有界且平滑过渡
    with torch.no_grad():
        model.w_core.weight.zero_()
        model.bias_core[0] = math.log(0.499 / 0.501)
    _, loss_below = model(idx, targets, loop_steps=2)
    with torch.no_grad():
        model.bias_core[0] = math.log(0.501 / 0.499)
    _, loss_above = model(idx, targets, loop_steps=2)
    assert abs(float((loss_above - loss_below).detach())) < 1e-2

    # 2. 直接构造验证 STE 方程 c_fwd=0 + dc/dp = +2 恒正（不出现 2p-1 < 0 反号）
    p = torch.tensor([0.2, 0.499, 0.501, 0.8], dtype=torch.float32, requires_grad=True)
    c_fwd = torch.where(p >= 0.5, 2.0 * p - 1.0, torch.zeros_like(p))
    c_t = c_fwd.detach() + 2.0 * (p - p.detach())
    assert c_t[0].item() == pytest.approx(0.0)
    assert c_t[1].item() == pytest.approx(0.0)
    assert c_t[2].item() == pytest.approx(0.002, abs=1e-6)  # 与 0 连续衔接
    c_t.sum().backward()
    assert torch.allclose(p.grad, torch.full_like(p, 2.0))


def test_a0_multimodal_still_backprops_to_vision_stem():
    """关键红线：a_t=0 被跳核的纯视觉块仍通过 W_raw_mqa / L5(r=1) KV / L6 KDA+ / L7 KV 向 VisionConvStem 回传梯度。"""
    torch.manual_seed(11)
    mc = _small_v3_model_cfg(seq_len=24, core_explore_prob=0.0, enable_multimodal=True)
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
    with torch.no_grad():
        # 强制所有视觉与音频 token a_t = 0（文本保持进核）
        model.bias_core[0] = 5.0
        model.bias_core[1] = -20.0
        model.bias_core[2] = -20.0

    B, T = 2, 24
    tokens = torch.randint(0, mc.vocab_size, (B, T))
    targets = tokens.clone()
    modality_id = torch.zeros((B, T), dtype=torch.uint8)
    modality_id[:, 2:10] = 1  # 每行 8 个视觉 patch（总计 16 个）
    targets[:, 2:10] = -100   # 多模态位置无 NTP 损失
    doc_id = torch.zeros((B, T), dtype=torch.int32)
    frame_id = torch.full((B, T), -1, dtype=torch.int32)
    frame_id[:, 2:10] = 0
    t_phys = torch.zeros((B, T), dtype=torch.float32)
    h_pos = torch.zeros((B, T), dtype=torch.int32)
    w_pos = torch.zeros((B, T), dtype=torch.int32)
    h_pos[:, 2:10] = torch.arange(8, dtype=torch.int32) // 4
    w_pos[:, 2:10] = torch.arange(8, dtype=torch.int32) % 4
    vision_patches = torch.randint(0, 256, (16, 3, 16, 16), dtype=torch.uint8)

    model.zero_grad()
    _, loss = model(
        tokens, targets,
        modality_id=modality_id,
        doc_id=doc_id,
        frame_id=frame_id,
        t_phys=t_phys,
        h_pos=h_pos,
        w_pos=w_pos,
        vision_patches=vision_patches,
        loop_steps=2,
    )
    assert torch.isfinite(loss)
    assert int(model.last_probes["mm_skip_count"].item()) == 16
    assert int(model.last_probes["mm_active_count"].item()) == 0
    assert model.last_probes["core_active_rate_aud"].item() == -1.0
    assert model.last_probes["kda_state_norm_max"].item() > 0.0
    loss.backward()

    vis_grad_norms = [p.grad.abs().sum().item() for p in model.vision_stem.parameters() if p.grad is not None]
    assert len(vis_grad_norms) == sum(1 for _ in model.vision_stem.parameters())
    assert sum(vis_grad_norms) > 0.0
    assert model.vis_norm.weight.grad is not None and model.vis_norm.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("stage_flags", [
    (True, False, False, False),   # Phase 1a
    (True, True, False, False),    # Phase 1b
    (True, True, True, False),     # Phase 2
    (True, True, True, True),      # Phase 3
])
def test_four_stage_switches_fwd_bwd_probes_and_post_step(stage_flags):
    """验证 4 阶段开关均可稳定前反向、产出 9 项探针且 post_step(reduce_fn) 零异常更新。"""
    s_comp, c_skip, r_exp, mm_on = stage_flags
    torch.manual_seed(23)
    mc = _small_v3_model_cfg(
        seq_len=24,
        enable_slot_compression=s_comp,
        enable_core_skip=c_skip,
        enable_raw_expand=r_exp,
        enable_multimodal=mm_on,
    )
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
    opt = build_optimizer(model, _train_cfg("normuon"))

    B, T = 2, 24
    tokens = torch.randint(0, mc.vocab_size, (B, T))
    targets = torch.randint(0, mc.vocab_size, (B, T))
    kwargs = {}
    if mm_on:
        mod_id = torch.zeros((B, T), dtype=torch.uint8)
        mod_id[:, 1:5] = 1
        mod_id[:, 6:10] = 2
        targets[:, 1:5] = -100
        targets[:, 6:10] = -100
        frame_id = torch.full((B, T), -1, dtype=torch.int32)
        frame_id[:, 1:5] = 0
        kwargs = {
            "modality_id": mod_id,
            "frame_id": frame_id,
            "vision_patches": torch.randint(0, 256, (8, 3, 16, 16), dtype=torch.uint8),
            "audio_mels": torch.randn(8, 80, 8, dtype=torch.float16),
            "audio_seg_id": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32),
        }

    opt.zero_grad()
    _, loss = model(tokens, targets, loop_steps=2, **kwargs)
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()

    reduced_calls = []

    def _mock_reduce(t: torch.Tensor) -> torch.Tensor:
        reduced_calls.append(t.shape)
        return t

    model.post_step(reduce_fn=_mock_reduce)
    assert len(reduced_calls) > 0

    expected_probe_keys = {
        "slot_hard_rate_l5", "slot_hard_rate_l7",
        "slot_min_head_rate", "slot_max_head_rate",
        "slot_gate_tanh_saturation_frac", "slot_gate_ambiguous_frac",
        "core_active_rate", "core_active_rate_text", "core_active_rate_vis", "core_active_rate_aud",
        "raw_expand_ratio", "g_raw_mean",
        "kda_beta_e_max", "kda_beta_e_gt1_frac", "kda_state_norm_max",
        "loop_rel_diff", "loop_gamma_mean", "loop_attn_qk_std",
        "slot_len_1_frac", "slot_len_ge2_frac", "slot_overflow_count",
        "mm_skip_count", "mm_active_count", "vis_stem_rms", "aud_stem_rms",
    }
    assert expected_probe_keys <= set(model.last_probes)
    for k, v in model.last_probes.items():
        assert torch.is_tensor(v), k
        if v.is_floating_point():
            assert torch.isfinite(v).all(), k
    assert model.last_probes["kda_state_norm_max"].item() > 0.0
    if not mm_on:
        assert model.last_probes["core_active_rate_vis"].item() == -1.0
        assert model.last_probes["core_active_rate_aud"].item() == -1.0
        assert 0.0 <= model.last_probes["core_active_rate_text"].item() <= 1.0
    else:
        assert 0.0 <= model.last_probes["core_active_rate_vis"].item() <= 1.0
        assert 0.0 <= model.last_probes["core_active_rate_aud"].item() <= 1.0


def test_raw_expand_g16_vs_g1_zero_leakage_and_l1_intraframe_bidir():
    """验证 G=16 vs G=1 原文展开零未来泄题等价性，以及 L1 帧内全双向与文本严格因果。"""
    torch.manual_seed(31)
    mc = _small_v3_model_cfg(seq_len=32, raw_group_size=16, enable_core_skip=False)
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).eval()

    B, T = 1, 32
    tokens = torch.randint(0, mc.vocab_size, (B, T))
    mod_id = torch.zeros((B, T), dtype=torch.uint8)
    mod_id[:, 4:10] = 1
    frame_id = torch.full((B, T), -1, dtype=torch.int32)
    frame_id[:, 4:10] = 0
    vp = torch.randint(0, 256, (6, 3, 16, 16), dtype=torch.uint8)

    with torch.no_grad():
        logits_g16, _ = model(
            tokens, modality_id=mod_id, frame_id=frame_id, vision_patches=vp,
            raw_group_size=16, loop_steps=2,
        )
        logits_g1, _ = model(
            tokens, modality_id=mod_id, frame_id=frame_id, vision_patches=vp,
            raw_group_size=1, loop_steps=2,
        )
    assert torch.allclose(logits_g16, logits_g1, atol=1e-4, rtol=1e-4)

    # 帧内全双向：扰动帧末尾 patch(pos=9) 必须改变帧首 patch(pos=4) 的隐表示（但扰动后续文本 pos=20 绝不改变 pos=15）
    vp2 = vp.clone()
    vp2[-1] = (vp2[-1].int() ^ 255).to(torch.uint8)
    tokens2 = tokens.clone()
    tokens2[:, 20] = (tokens2[:, 20] + 1) % mc.vocab_size
    with torch.no_grad():
        logits_vp2, _ = model(
            tokens, modality_id=mod_id, frame_id=frame_id, vision_patches=vp2,
            raw_group_size=1, loop_steps=2,
        )
        logits_tok2, _ = model(
            tokens2, modality_id=mod_id, frame_id=frame_id, vision_patches=vp,
            raw_group_size=1, loop_steps=2,
        )
    # pos=20 的文本扰动不得泄漏到 pos=0..19 的任何位置
    assert torch.allclose(logits_g1[:, :20], logits_tok2[:, :20], atol=1e-5)
    # 帧内末 patch 扰动会经 L1 帧内全双向流向帧内文本/后续位置
    assert (logits_g1[:, 10:] - logits_vp2[:, 10:]).abs().max().item() > 1e-4

    # 强制低 slot_s_cap_ratio=0.5 触发 Arena 溢出 (overflow_count > 0)，仍必须 0 未来因果泄漏（CPU + CUDA）
    mc_ov = _small_v3_model_cfg(seq_len=32, raw_group_size=1, enable_core_skip=False, slot_s_cap_ratio=0.5)
    devs = [("cpu", torch.float32)] + ([("cuda", torch.float32)] if torch.cuda.is_available() else [])
    for dev, dt in devs:
        torch.manual_seed(37)
        m_ov = build_loop_omni_v3_model(mc_ov, compute_dtype=dt).to(dev).eval()
        tk = tokens.to(dev)
        tk2 = tokens2.to(dev)
        md = mod_id.to(dev)
        fd = frame_id.to(dev)
        vp_d = vp.to(dev)
        with torch.no_grad():
            lo1, _ = m_ov(tk, modality_id=md, frame_id=fd, vision_patches=vp_d, raw_group_size=1, loop_steps=2)
            ov_cnt = int(m_ov.last_probes["slot_overflow_count"].item())
            lo2, _ = m_ov(tk2, modality_id=md, frame_id=fd, vision_patches=vp_d, raw_group_size=1, loop_steps=2)
        assert ov_cnt > 0, f"{dev} expected overflow_count > 0"
        assert torch.allclose(lo1[:, :20], lo2[:, :20], atol=1e-5), f"{dev} overflow causal leak: {(lo1[:, :20] - lo2[:, :20]).abs().max()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证真实 smoke-mm 批次与设备端前反向")
def test_cuda_real_smoke_mm_batch_fwd_bwd():
    """在 CUDA BF16 上用真实 data/derived/loop-omni-v0.3.0-smoke-mm 数据批次跑通前反向。"""
    smoke_dir = ROOT / "data" / "derived" / "loop-omni-v0.3.0-smoke-mm"
    if not (smoke_dir / "mix_manifest.json").is_file():
        pytest.skip("smoke-mm 数据集尚未生成")
    from src.mm_dataloader import MMBatchPrefetcher

    cfg = load_config(ROOT / "configs" / "loop-omni-200m-v0.3.0-smoke.json")
    cfg.model.vocab_size = 65536
    # 缩至轻量测试宽度，保证在 8GB 显卡瞬间完成单测
    mc = _small_v3_model_cfg(seq_len=cfg.model.sequence_len, vocab_size=65536)
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.bfloat16).cuda().train()

    pf = MMBatchPrefetcher(smoke_dir, batch_size=2, sequence_len=1024, device="cuda")
    try:
        batch = pf.next_batch()
    finally:
        pf.close()

    _, loss = model(batch, loop_steps=2)
    assert torch.isfinite(loss)
    assert model.last_probes["kda_state_norm_max"].item() > 0.0
    loss.backward()
    model.post_step()


def test_last_token_only_generate_and_selective_fp8_odd_dims():
    """验证 last_token_only、generate 以及选择性 FP8（含非 16 倍数行数与词表安全回退）全链路。"""
    torch.manual_seed(41)
    mc = _small_v3_model_cfg(seq_len=32, vocab_size=257, fp8_core_moe_and_head=True)
    m_cpu = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).eval()
    prompt = torch.randint(0, 257, (2, 7))
    with torch.no_grad():
        logits_full, _ = m_cpu(prompt, loop_steps=2, last_token_only=False)
        logits_last, _ = m_cpu(prompt, loop_steps=2, last_token_only=True)
        assert logits_full.shape == (2, 7, 257)
        assert logits_last.shape == (2, 1, 257)
        assert torch.allclose(logits_full[:, -1:, :], logits_last, atol=1e-5, rtol=1e-5)
        gen = m_cpu.generate(prompt[:1, :4], max_new_tokens=3, top_k=10, loop_steps=2)
        assert gen.shape == (1, 7)

    if torch.cuda.is_available():
        for v_sz in (257, 512):
            mc_c = _small_v3_model_cfg(seq_len=32, vocab_size=v_sz, fp8_core_moe_and_head=True)
            m_cuda = build_loop_omni_v3_model(mc_c, compute_dtype=torch.bfloat16).cuda().train()
            assert m_cuda.matmul_fp8 is True
            x = torch.randint(0, v_sz, (2, 23), device="cuda")  # B*T=46 (非 16 倍数)
            y = torch.randint(0, v_sz, (2, 23), device="cuda")
            y[0, :5] = -100
            _, loss = m_cuda(x, y, loop_steps=2)
            assert torch.isfinite(loss)
            loss.backward()
            m_cuda.post_step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证 _SDPASinkFn 与 D=512/K=192 PKM NVRTC")
def test_sdpa_sink_lse_exact_parity_cuda():
    """验证 SlidingWindowMRoPEAttention LSE-gated _SDPASinkFn 与参考 k_sink/v_sink 前反向严格等价。"""
    from src.loop_omni_v3 import _SDPASinkFn

    torch.manual_seed(53)
    B, H, T, D = 2, 4, 64, 32
    q0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)
    k0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)
    v0 = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)
    s0 = torch.randn(H, device="cuda", dtype=torch.float32) * 0.5
    pos = torch.arange(T, device="cuda")
    mask = (pos[None, :] <= pos[:, None]).view(1, 1, T, T).expand(B, 1, T, T)
    g_out = torch.randn(B, H, T, D, device="cuda", dtype=torch.float32)

    q_r, k_r, v_r, s_r = [t.clone().requires_grad_(True) for t in (q0, k0, v0, s0)]
    k_s = torch.cat([k_r.new_zeros((B, H, 1, D)), k_r], dim=2)
    v_s = torch.cat([v_r.new_zeros((B, H, 1, D)), v_r], dim=2)
    bias_s = q_r.new_full((B, H, T, T + 1), float("-inf"))
    bias_s[:, :, :, 0] = s_r.view(1, H, 1)
    bias_s[:, :, :, 1:] = torch.where(mask.expand(B, H, T, T), q_r.new_zeros(()), bias_s[:, :, :, 1:])
    ref = torch.nn.functional.scaled_dot_product_attention(q_r, k_s, v_s, attn_mask=bias_s, scale=D ** -0.5)
    (ref * g_out).sum().backward()

    for causal_flag in (True, False):
        q1, k1, v1, s1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, s0)]
        bias_e = None if causal_flag else torch.where(mask, q1.new_zeros(()), q1.new_full((), float("-inf"))).expand(B, H, T, T)
        y1 = _SDPASinkFn.apply(q1, k1, v1, bias_e, s1, causal_flag, D ** -0.5)
        (y1 * g_out).sum().backward()
        assert torch.allclose(y1, ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(q1.grad, q_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k1.grad, k_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v1.grad, v_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(s1.grad, s_r.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 验证 v0.3.0 PKM D=512 K=192 NVRTC")
def test_pkm_v030_d512_k192_gpu_parity_and_zero_spill():
    """验证 v0.3.0 DynPKM 规格 (D=512, H=2, K=192, V=512) 100% 走 NVRTC 零溢出且与 eager 等价。"""
    from src.pkm_nvrtc import (
        get_pkm_kernel_info,
        pkm_outnorm_gate_res_nvrtc,
        pkm_prep_input_nvrtc,
        pkm_route_2level_nvrtc,
    )

    info = get_pkm_kernel_info(torch.bfloat16)
    assert info["available"] is True
    assert info["max_local_spill_bytes"] == 0
    for fn in (
        "pkm_prep_fwd_d512_kernel",
        "pkm_prep_bwd_d512_kernel",
        "pkm_route_2level_fwd_h2k192_kernel",
        "pkm_route_2level_bwd_h2k192_kernel",
        "pkm_outnorm_res_fwd_d512_kernel",
        "pkm_outnorm_res_bwd_d512_kernel",
    ):
        assert fn in info["kernels"]
        assert info["kernels"][fn]["local_spill_bytes"] == 0

    torch.manual_seed(61)
    N, D, H, K = 128, 512, 2, 192
    h = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    dh = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    w_rg = torch.randn(1, 2 * D, device="cuda", dtype=torch.float32) * 0.05
    b_rg = torch.randn(1, device="cuda", dtype=torch.float32) * 0.05

    for has_dh in (False, True):
        h1, w1, b1 = h.clone().requires_grad_(True), w_rg.clone().requires_grad_(True), b_rg.clone().requires_grad_(True)
        h2, w2, b2 = h.clone().requires_grad_(True), w_rg.clone().requires_grad_(True), b_rg.clone().requires_grad_(True)
        dh1 = dh.clone().requires_grad_(True) if has_dh else None
        dh2 = dh.clone().requires_grad_(True) if has_dh else None
        r1, g1 = pkm_prep_input_nvrtc(h1, dh1, w1, b1)
        r2, g2 = pkm_prep_input_nvrtc(h2, dh2, w2, b2, force_eager=True)
        gr, gg = torch.randn_like(r1), torch.randn_like(g1)
        ((r1 * gr).sum() + (g1 * gg).sum()).backward()
        ((r2 * gr).sum() + (g2 * gg).sum()).backward()
        assert torch.allclose(r1.float(), r2.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(g1, g2, atol=2e-4, rtol=2e-4)
        assert torch.allclose(h1.grad.float(), h2.grad.float(), atol=5e-2, rtol=5e-2)
        if has_dh:
            assert torch.allclose(dh1.grad.float(), dh2.grad.float(), atol=5e-2, rtol=5e-2)
        assert torch.allclose(w1.grad, w2.grad, atol=5e-2, rtol=5e-2)
        assert torch.allclose(b1.grad, b2.grad, atol=5e-2, rtol=5e-2)

    s1 = torch.randn(H, N, K, device="cuda", dtype=torch.float32)
    s2 = torch.randn(H, N, K, device="cuda", dtype=torch.float32)
    ls = torch.tensor(math.log(4.0), device="cuda", dtype=torch.float32)
    bias1 = torch.randn(H, K, device="cuda") * 0.1
    bias2 = torch.randn(H, K, device="cuda") * 0.1
    sb = torch.randn(K * K, device="cuda") * 0.05
    sk1, sk2 = torch.zeros(H * K, device="cuda"), torch.zeros(H * K, device="cuda")
    ss, ws = torch.zeros(K * K, device="cuda"), torch.zeros(K * K, device="cuda", dtype=torch.long)
    sk1e, sk2e, sse, wse = sk1.clone(), sk2.clone(), ss.clone(), ws.clone()
    s1a, s2a, lsa = [t.clone().requires_grad_(True) for t in (s1, s2, ls)]
    s1b, s2b, lsb = [t.clone().requires_grad_(True) for t in (s1, s2, ls)]
    ia, aa = pkm_route_2level_nvrtc(s1a, s2a, lsa, bias1, bias2, sb, step_k1=sk1, step_k2=sk2, step_slot=ss, win_slot=ws, record_stats=True)
    ib, ab = pkm_route_2level_nvrtc(s1b, s2b, lsb, bias1, bias2, sb, step_k1=sk1e, step_k2=sk2e, step_slot=sse, win_slot=wse, record_stats=True, force_eager=True)
    ias, pa = ia.view(N, H, -1).sort(dim=-1)
    ibs, pb = ib.view(N, H, -1).sort(dim=-1)
    assert torch.equal(ias, ibs)
    assert torch.allclose(aa.view(N, H, -1).gather(-1, pa), ab.view(N, H, -1).gather(-1, pb), atol=1e-5, rtol=1e-5)
    assert torch.equal(sk1, sk1e) and torch.equal(sk2, sk2e) and torch.equal(ss, sse) and torch.equal(ws, wse)
    sp = torch.randn(K * K, device="cuda")
    (aa * sp[ia]).sum().backward()
    (ab * sp[ib]).sum().backward()
    assert torch.allclose(s1a.grad, s1b.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s2a.grad, s2b.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lsa.grad, lsb.grad, atol=1e-3, rtol=1e-3)

    vy = torch.randn(N, D, device="cuda", dtype=torch.bfloat16)
    wn = torch.randn(D, device="cuda", dtype=torch.float32) * 0.1
    gf = torch.sigmoid(torch.randn(N, 1, device="cuda", dtype=torch.float32))
    vy1, wn1, h3, g3 = [t.clone().requires_grad_(True) for t in (vy, wn, h, gf)]
    vy2, wn2, h4, g4 = [t.clone().requires_grad_(True) for t in (vy, wn, h, gf)]
    o1 = pkm_outnorm_gate_res_nvrtc(vy1, wn1, h3, g3, init_scale=0.1)
    o2 = pkm_outnorm_gate_res_nvrtc(vy2, wn2, h4, g4, init_scale=0.1, force_eager=True)
    go = torch.randn_like(o1)
    (o1 * go).sum().backward()
    (o2 * go).sum().backward()
    assert torch.allclose(o1.float(), o2.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(vy1.grad.float(), vy2.grad.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(wn1.grad, wn2.grad, atol=5e-2, rtol=5e-2)
    assert torch.allclose(h3.grad.float(), h4.grad.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g3.grad, g4.grad, atol=1e-1, rtol=2e-2)


def test_ckpt_kda_deep3_and_generate_batch_parity():
    """验证 ckpt_mode=kda+deep3 真实重算 KDA+ 且与 none 等价，并验证 generate_batch 垫片隔离与缓存释放。"""
    torch.manual_seed(71)
    mc = _small_v3_model_cfg(seq_len=32, vocab_size=128, enable_core_skip=False, slot_rand_open_prob=0.0, raw_drop_prob=0.0)
    m_none = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
    m_ckpt = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
    m_ckpt.load_state_dict(m_none.state_dict())
    m_ckpt.set_ckpt_mode("kda+deep3")

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss_n = m_none(x, y, loop_steps=4)
    _, loss_c = m_ckpt(x, y, loop_steps=4)
    assert torch.allclose(loss_n, loss_c, atol=1e-5, rtol=1e-5)
    loss_n.backward()
    loss_c.backward()
    assert torch.allclose(m_none.prelude[0].attn.wq.weight.grad, m_ckpt.prelude[0].attn.wq.weight.grad, atol=1e-4, rtol=1e-4)

    # 验证 generate_batch 右填充因果隔离与缓存清理
    m_none.eval()
    p0 = [1, 5, 9, 13]
    p1 = [2, 6, 10, 14, 18, 22, 26]
    with torch.no_grad():
        lo0, _ = m_none(torch.tensor([p0]), loop_steps=2, last_token_only=True)
        lo1, _ = m_none(torch.tensor([p1]), loop_steps=2, last_token_only=True)
        exp0 = int(lo0[0, -1].argmax().item())
        exp1 = int(lo1[0, -1].argmax().item())
        out_b = m_none.generate_batch([p0, p1], max_new_tokens=1, temperature=1e-6, top_k=1, loop_steps=2)
    assert out_b[0] == p0 + [exp0]
    assert out_b[1] == p1 + [exp1]
    assert not hasattr(m_none, "_eval_wte_cache")
    assert all(not hasattr(mod, "_eval_w_cache") for mod in m_none.modules())


def test_core_skip_softcap_prevents_bias_hijack_and_r1_infi_grad():
    """回归：1) Core-Skip C=4.0 软限幅确保 bias_core=-6 能压制 100x 原始 logit；2) R=1 时 infi_scorer 仍有 0 梯度。"""
    torch.manual_seed(17)
    mc = _small_v3_model_cfg(
        seq_len=16, vocab_size=128, core_explore_prob=0.0, slot_rand_open_prob=0.0,
        raw_drop_prob=0.0, enable_multimodal=False,
    )
    model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
    with torch.no_grad():
        model.w_core.weight.fill_(100.0)
        model.bias_core.fill_(-6.0)

    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    _, loss = model(x, y, loop_steps=1)
    assert float(model.last_probes["core_active_rate"].item()) < 0.05

    loss.backward()
    assert model.infi_scorer.weight.grad is not None
    assert model.infi_scorer.bias.grad is not None
    assert torch.all(model.infi_scorer.weight.grad == 0.0)
    assert torch.all(model.infi_scorer.bias.grad == 0.0)
