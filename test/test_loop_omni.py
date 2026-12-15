# -*- coding: utf-8 -*-
"""Loop-Omni-∞ 模型、NorMuon+MuonClip、计划槽与断点续训端到端测试。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.checkpoint import assert_matches, load_checkpoint, save_checkpoint
from src.config import ConfigError, ModelConfig, TrainConfig, derive, load_config
from src.loop_omni import IsoExpMoE, KDAAttention, LoopOmniConfig, LoopOmniModel, MLAAttention, apply_rotary, build_rotary
from src.model import build_model
from src.optim import NorMuon, build_optimizer
from src.tokenizer import load_tokenizer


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
        "use_plan_slots": True,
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


def _train_cfg(optimizer: str = "normuon") -> TrainConfig:
    return TrainConfig(
        total_tokens=4096, batch_tokens=256, micro_batch_size=2,
        lr=0.01, warmup_steps=1, warmdown_ratio=0.5, final_lr_frac=0.1,
        grad_clip=1.0, weight_decay=0.1, log_every=1, seed=0, compute="bf16",
        num_steps=16, rows_per_batch=8, grad_accum_steps=4, optimizer=optimizer,
    )


def test_config_derive_loop_omni_validation():
    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    assert cfg.model.arch == "loop_omni"
    assert cfg.model.n_embd == 256
    assert cfg.model.n_head == 4
    assert cfg.train.optimizer == "normuon"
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


def test_50m_param_budget_and_mla_c4_redline():
    """校验 50M 规格精确参数档位、3:1 KDA:MLA、以及 C4 零 k_nope_norm 红线。"""
    raw = json.loads(Path("configs/loop-omni-50m.json").read_text(encoding="utf-8"))
    cfg = derive(raw)
    cfg.model.vocab_size = 65536
    m = build_model(cfg.model, compute_dtype=torch.float32)
    assert isinstance(m, LoopOmniModel)

    tot = m.num_params()
    non_emb = m.num_scaling_params()
    assert 48_000_000 <= tot <= 55_000_000, tot
    assert 32_000_000 <= non_emb <= 38_000_000, non_emb
    assert m.lm_head.weight is m.wte.weight

    # 3:1 KDA:MLA 分布与 Coda 末层 NoPE
    kda_cnt = sum(1 for blk in (*m.prelude, *m.core, *m.coda) if not blk.use_mla)
    mla_blocks = [blk for blk in (*m.prelude, *m.core, *m.coda) if blk.use_mla]
    assert (kda_cnt, len(mla_blocks)) == (9, 3)
    assert mla_blocks[0].attn.rope_dim == 32
    assert mla_blocks[1].attn.rope_dim == 32
    assert mla_blocks[2].attn.rope_dim == 0

    # C4 硬红线：严禁任何 k_nope_norm / post-W_UK 归一化
    param_and_mod_names = [n.lower() for n, _ in m.named_modules()] + [n.lower() for n, _ in m.named_parameters()]
    assert not any("k_nope" in n for n in param_and_mod_names)


def test_plan_slots_strict_causal_zero_future_leakage():
    """PreludePlanSlots 严格右移 1 块：扰动未来块绝不影响前面块输出。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
    m = build_model(mc, compute_dtype=torch.float32)
    m.eval()
    # 先把 lambda_plan 设为非零，验证注入生效且严格因果
    with torch.no_grad():
        m.plan_slots.lambda_plan.fill_(0.5)

    x1 = torch.randint(0, 128, (2, 32))
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 7) % 128  # 只扰动第 2 块起（t >= 16）

    with torch.no_grad():
        l1, _ = m(x1)
        l2, _ = m(x2)
    assert torch.allclose(l1[:, :16], l2[:, :16], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(l1[:, 16:], l2[:, 16:], atol=1e-4)


def test_kda_attention_bos_isolates_packed_documents():
    """KDAAttention 在遇到 BOS reset_mask 时切断历史状态与卷积跨文档泄漏（C3）。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(sequence_len=32, vocab_size=128, n_embd=64, n_head=2, head_dim=32, bos_id=120)
    layer = KDAAttention(cfg).eval()

    x1 = torch.randn(2, 24, 64)
    x2 = x1.clone()
    x2[:, :12] = torch.randn_like(x2[:, :12])  # 仅修改文档 1 部分
    reset = torch.zeros(2, 24, dtype=torch.bool)
    reset[:, 12] = True

    with torch.no_grad():
        y1, _ = layer(x1, reset_mask=reset)
        y2, _ = layer(x2, reset_mask=reset)
    assert torch.allclose(y1[:, 12:], y2[:, 12:], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(y1[:, :12], y2[:, :12], atol=1e-4)


def test_unbounded_depth_extrapolation_and_aux_taps():
    """Core 支持无步索引 phi(r) 的任意推理外推深度与三点隐态抽头 (C7)。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
    m = build_model(mc, compute_dtype=torch.float32)
    m.eval()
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


def test_normuon_grouping_and_muon_clip_preserves_wdkv():
    """NorMuon 分组隔离 router/conv/wte，且 MLA MuonClip 绝不缩放共享 w_dkv。"""
    torch.manual_seed(0)
    mc = _small_loop_omni_cfg(muon_clip_tau=0.05)  # 故意设低阈值触发 QK-Clip
    m = build_model(mc, compute_dtype=torch.float32)
    m.train()
    opt = build_optimizer(m, _train_cfg("normuon"))
    assert isinstance(opt, NorMuon)

    muon_pc_ids = {id(p) for p in opt.param_groups[0]["params"]}
    muon_core_ids = {id(p) for p in opt.param_groups[1]["params"]}
    embed_ids = {id(p) for p in opt.param_groups[2]["params"]}
    scalar_ids = {id(p) for p in opt.param_groups[3]["params"]}

    assert id(m.wte.weight) in embed_ids
    assert id(m.core[0].moe.router.weight) in scalar_ids
    assert id(m.prelude[0].attn.q_conv) in scalar_ids
    assert id(m.core[0].moe.w_gate) in muon_core_ids
    assert id(m.prelude[0].moe.w_gate) in muon_pc_ids
    assert len(muon_pc_ids | muon_core_ids | embed_ids | scalar_ids) == sum(1 for _ in m.parameters())

    # 校验 MuonClip 仅缩放非共享权重、绝不改变 w_dkv
    mla_blk = next(blk for blk in m.prelude if blk.use_mla)
    mla: MLAAttention = mla_blk.attn  # type: ignore[assignment]
    with torch.no_grad():
        mla.w_q_nope.weight.mul_(20.0)
        mla.w_uk.weight.mul_(5.0)
    x = torch.randint(0, mc.vocab_size, (2, 16))
    y = torch.randint(0, mc.vocab_size, (2, 16))
    _, loss = m(x, y)
    loss.backward()
    opt.step()

    w_dkv_before = mla.w_dkv.weight.detach().clone()
    w_q_before = mla.w_q_nope.weight.detach().clone()
    clipped = mla.apply_muon_clip(0.05)
    assert clipped is True
    assert torch.equal(mla.w_dkv.weight, w_dkv_before)  # w_dkv 严禁被缩放！
    assert not torch.equal(mla.w_q_nope.weight, w_q_before)


def test_overfit_generate_and_checkpoint_resume_roundtrip(tmp_path):
    """小批过拟合、生成契约、检查点权重共享保留与旧快照向后兼容。"""
    torch.manual_seed(42)
    mc = _small_loop_omni_cfg(seq_len=32, vocab_size=128)
    m = build_model(mc, compute_dtype=torch.float32)
    m.set_bos_id(120)
    opt = build_optimizer(m, _train_cfg("normuon"))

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


@pytest.mark.parametrize("rope_dim", [16, 0])
def test_mla_absorbed_matches_unabsorbed(rope_dim: int):
    """MLA 吸收态 (q_nope @ W_UK, c_kv) @ W_UV 与未吸收显式展开 (q_nope, c_kv @ W_UK^T, c_kv @ W_UV^T) 数值一致。"""
    torch.manual_seed(0)
    cfg = LoopOmniConfig(
        sequence_len=32, vocab_size=128, n_embd=64, n_head=2, head_dim=32,
        mla_dc=32, mla_rope_dim=rope_dim, gdla_group=2,
    )
    mla = MLAAttention(cfg, rope_dim=rope_dim).eval()
    # 初始化各投影权重；固定 w_lambda 偏置为极大负值并关门控乘法以便纯测主分支恒等吸收
    with torch.no_grad():
        for p in mla.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.1)
        mla.w_lambda.weight.zero_()
        mla.w_lambda.bias.fill_(-50.0)   # sigmoid(-50) ≈ 0 → 仅主支路
        mla.w_gate.weight.zero_()        # sigmoid(0) = 0.5
        mla.mla_read_gate.fill_(50.0)    # sigmoid(50) ≈ 1.0

    B, T, d = 2, 18, 64
    H, dh, dc = cfg.n_head, cfg.head_dim, cfg.mla_dc
    x = torch.randn(B, T, d)
    cos, sin = build_rotary(cfg.sequence_len, rope_dim) if rope_dim > 0 else (None, None)

    with torch.no_grad():
        out_abs = mla(x, cos=cos, sin=sin)

        # 手工未吸收路径：k_nope = c_kv @ W_UK^T, v = c_kv @ W_UV^T
        kv = mla.w_dkv(x)
        c_kv = mla.kv_norm(kv[..., :dc])
        q_nope = mla.q_nope_norm(mla.w_q_nope(x)).view(B, T, H, dh)
        w_uk_v = mla.w_uk.weight.view(H, dh, dc)
        w_uv_v = mla.w_uv.weight.view(H, dh, dc)
        k_unabs = torch.einsum("btc,hdc->bhtd", c_kv, w_uk_v)
        v_unabs = torch.einsum("btc,hdc->bhtd", c_kv, w_uv_v)
        q_unabs = q_nope.transpose(1, 2)
        if rope_dim > 0:
            k_rope = apply_rotary(mla.kr_norm(kv[..., dc:]).unsqueeze(1), cos, sin).expand(B, H, T, rope_dim)
            q_rope = apply_rotary(mla.w_q_rope(x).view(B, T, H, rope_dim).transpose(1, 2), cos, sin)
            q_unabs = torch.cat([q_unabs, q_rope], dim=-1)
            k_unabs = torch.cat([k_unabs, k_rope], dim=-1)
        attn_unabs = F.scaled_dot_product_attention(
            q_unabs, k_unabs, v_unabs, is_causal=True, scale=mla.attn_scale
        ).transpose(1, 2)  # [B, T, H, dh]
        out_unabs = mla.wo((attn_unabs * 0.5).reshape(B, T, H * dh))

    assert torch.allclose(out_abs, out_unabs, atol=1e-4, rtol=1e-4), (
        (out_abs - out_unabs).abs().max().item()
    )
