# -*- coding: utf-8 -*-
"""优化器参数分组测试：确保 wte / nn.Embedding / lm_head 全部归入无衰减嵌入组。"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.config import ModelConfig, TrainConfig
from src.model import build_model
from src.optim import build_optimizer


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
