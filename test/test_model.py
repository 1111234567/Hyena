"""model 模块测试：前向形状、loss、GQA、采样、种子可复现。"""
from __future__ import annotations

import pytest
import torch

from src.common import seed_all
from src.config import ModelConfig
from src.model import GPTConfig, build_model


def _model_cfg() -> ModelConfig:
    return ModelConfig(depth=2, sequence_len=64, aspect_ratio=64, head_dim=64,
                       n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2,
                       n_head_kv=2)


def _build():
    return build_model(_model_cfg(), compute_dtype=torch.float32)


def test_forward_shapes():
    m = _build()
    x = torch.randint(0, 257, (2, 32))
    logits, loss = m(x, x)
    assert logits.shape == (2, 32, 257)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_no_target_returns_none_loss():
    m = _build()
    logits, loss = m(torch.randint(0, 257, (1, 8)))
    assert logits.shape == (1, 8, 257)
    assert loss is None


def test_num_params_positive():
    m = _build()
    assert m.num_params() > 0
    assert m.num_scaling_params() > 0


def test_generate_shape():
    m = _build()
    idx = torch.randint(0, 257, (1, 4))
    out = m.generate(idx, max_new_tokens=5, top_k=10)
    assert out.shape == (1, 9)


def test_gqa_forward():
    cfg = _model_cfg()
    cfg.n_kv_heads = 1
    cfg.n_head_kv = 1                      # n_head=2 → 两组查询共享一组 KV
    m = build_model(cfg, compute_dtype=torch.float32)
    x = torch.randint(0, 257, (2, 16))
    logits, loss = m(x, x)
    assert logits.shape == (2, 16, 257)
    assert torch.isfinite(loss)


def test_seed_reproducible():
    seed_all(0)
    m1 = _build()
    seed_all(0)
    m2 = _build()
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_gptconfig_validation():
    with pytest.raises(ValueError):
        GPTConfig(sequence_len=8, vocab_size=10, n_layer=1, n_head=3, n_head_kv=2,
                  n_embd=6, head_dim=2)
    with pytest.raises(ValueError):
        GPTConfig(sequence_len=8, vocab_size=10, n_layer=1, n_head=2, n_head_kv=2,
                  n_embd=128, head_dim=32)      # n_embd/n_head != head_dim
