"""model 模块测试：前向形状、loss、GQA、采样、种子可复现。"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.common import seed_all
from src.config import ModelConfig
from src.model import GPT, GPTConfig, build_model, chunked_cross_entropy


def _model_cfg() -> ModelConfig:
    return ModelConfig(depth=2, sequence_len=64, aspect_ratio=64, head_dim=64,
                       n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2,
                       n_head_kv=2)


def _build():
    return build_model(_model_cfg(), compute_dtype=torch.float32)


def test_forward_shapes():
    m = _build()
    x = torch.randint(0, 257, (2, 32))
    # 训练路径（传 targets）：输出分数不物化，返回 (None, loss)
    logits, loss = m(x, x)
    assert logits is None
    assert loss.ndim == 0 and torch.isfinite(loss)
    # 推理 / 评估路径（不传 targets）：返回全量输出分数
    logits, loss = m(x)
    assert logits.shape == (2, 32, 257)
    assert loss is None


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
    _, loss = m(x, x)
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


def test_chunked_loss_matches_full():
    """分块损失与全量实现的对拍：损失值 + 全部参数梯度。"""
    torch.manual_seed(0)
    m = _build()
    x = torch.randint(0, 257, (2, 24))
    targets = torch.randint(0, 257, (2, 24))

    def _zero():
        for p in m.parameters():
            p.grad = None

    def _full_loss():
        hn = m.wte(x)
        for blk in m.blocks:
            hn = blk(hn, m.cos, m.sin)
        hn = m.norm_f(hn)
        logits = m.lm_head(hn)
        return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                               targets.reshape(-1))

    _zero()
    _, loss_new = m(x, targets)
    loss_new.backward()
    grads_new = {n: p.grad.detach().clone() for n, p in m.named_parameters()}

    _zero()
    loss_full = _full_loss()
    loss_full.backward()
    grads_full = {n: p.grad.detach().clone() for n, p in m.named_parameters()}

    assert torch.allclose(loss_new, loss_full, atol=1e-6, rtol=1e-6)
    for name, g in grads_new.items():
        assert torch.allclose(g, grads_full[name], atol=1e-5, rtol=1e-5), name


def test_chunked_loss_chunk_boundary():
    """分块大小不整除位置数：与全量一致（覆盖尾块）。"""
    torch.manual_seed(1)
    m = _build()
    x = torch.randint(0, 257, (3, 21))          # 共 63 个位置
    hn = m.wte(x)
    for blk in m.blocks:
        hn = blk(hn, m.cos, m.sin)
    hn = m.norm_f(hn)
    w = m.lm_head.weight
    flat, t = hn.reshape(-1, hn.size(-1)), x.reshape(-1)
    full = F.cross_entropy(F.linear(flat, w).float(), t)
    for cs in (7, 13, 64, 200):
        got = chunked_cross_entropy(flat, w, t, chunk_size=cs)
        assert torch.allclose(got, full, atol=1e-5, rtol=1e-5), f"chunk={cs}"


# ---------------------------------------------------------------------------
# 解码约束（重复惩罚 / 禁重复 n-gram）
# ---------------------------------------------------------------------------

def test_apply_repetition_penalty_sign_handling():
    """惩罚符合 HF 语义：正 logit 除以 penalty，负 logit 乘以 penalty。"""
    logits = torch.tensor([2.0, -2.0, 0.5, -0.5])
    seq = torch.tensor([0, 1])               # 已出现 token 0 / 1
    GPT._apply_repetition_penalty(logits, seq, 2.0)
    assert logits[0].item() == pytest.approx(1.0)      # 2.0 / 2
    assert logits[1].item() == pytest.approx(-4.0)     # -2.0 * 2
    assert logits[2].item() == pytest.approx(0.5)      # 未出现：不动
    assert logits[3].item() == pytest.approx(-0.5)


def test_ban_repeat_ngrams_trigram():
    """禁 3-gram：只禁「当前末尾 2-gram 曾出现」对应的下一个 token。"""
    logits = torch.zeros(10)
    seq = torch.tensor([1, 2, 3, 9, 1, 2])    # (1,2) -> 3 出现过；当前末尾也是 (1,2)
    GPT._ban_repeat_ngrams(seq, logits, 3)
    assert logits[3].item() == float("-inf")
    assert torch.isfinite(logits[4:]).all()
    assert torch.isfinite(logits[:3]).all()


def test_ban_repeat_ngrams_unigram_bans_all_seen():
    """禁 1-gram = 禁止任何已出现 token（只用于诊断）。"""
    logits = torch.zeros(6)
    seq = torch.tensor([0, 2, 2, 5])
    GPT._ban_repeat_ngrams(seq, logits, 1)
    for t in (0, 2, 5):
        assert logits[t].item() == float("-inf")
    assert torch.isfinite(logits[1]).all()


def test_generate_no_repeat_unigram_yields_unique_tokens():
    """端到端：no_repeat_ngram_size=1 时生成序列无重复 token。"""
    torch.manual_seed(0)
    m = _build()
    idx = torch.randint(0, 257, (1, 3))
    out = list(m.generate_iter(idx, 20, temperature=1.0, top_k=None,
                               no_repeat_ngram_size=1))
    assert len(out) == 20
    assert len(set(out)) == 20


def test_generate_rejects_bad_penalty():
    """参数校验：penalty < 1 或 ngram < 0 报错（不静默兜底）。"""
    m = _build()
    idx = torch.randint(0, 257, (1, 2))
    with pytest.raises(ValueError, match="repetition_penalty"):
        list(m.generate_iter(idx, 1, repetition_penalty=0.9))
    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        list(m.generate_iter(idx, 1, no_repeat_ngram_size=-1))
