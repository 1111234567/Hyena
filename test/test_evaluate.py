"""bpb 评估测试：与手算对照（均匀分布 / 偏置分布 / 多字节加权）。

bpb = 总损失(nats) / (ln2 * 总字节数)，按目标 token 的 UTF-8 字节数精确加权。
"""
from __future__ import annotations

import math

import pytest
import torch

from src.evaluate import evaluate_bpb


class _FixedModel(torch.nn.Module):
    """固定 logits 的假模型：前向直接返回构造值，忽略输入。"""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self._logits = logits

    def forward(self, idx):
        return self._logits, None


def test_uniform_distribution_two_bits():
    """V=4 均匀分布：每 token 损失 ln4 → bpb = ln4 / ln2 = 2 bit/byte。"""
    vocab = 4
    x = torch.zeros(1, 2, dtype=torch.long)
    y = torch.tensor([[0, 1]])
    logits = torch.zeros(1, 2, vocab)
    model = _FixedModel(logits)
    token_bytes = torch.ones(vocab)

    bpb = evaluate_bpb(model, [(x, y)], token_bytes)
    assert abs(bpb - 2.0) < 1e-5, bpb


def test_biased_distribution():
    """softmax([0, ln2, 0]) = [0.25, 0.5, 0.25]：损失 ln2 + ln4 → bpb = 1.5。"""
    vocab = 3
    x = torch.zeros(1, 2, dtype=torch.long)
    y = torch.tensor([[1, 0]])
    row = torch.tensor([0.0, math.log(2.0), 0.0])
    logits = row.view(1, 1, vocab).expand(1, 2, vocab).contiguous()
    model = _FixedModel(logits)
    token_bytes = torch.ones(vocab)

    bpb = evaluate_bpb(model, [(x, y)], token_bytes)
    # 手算：(ln2 + ln4) / (ln2 × 2 字节) = (3·ln2) / (2·ln2) = 1.5
    assert abs(bpb - 1.5) < 1e-5, bpb


def test_byte_weighting():
    """多字节 token 参与分母：2 个均匀 token（ln4+ln4）÷ 4 字节 → bpb = 1.0。

    若错误地按 token 数平均（不按字节加权）会得 2.0；本用例检验加权链路。
    """
    vocab = 4
    x = torch.zeros(1, 2, dtype=torch.long)
    y = torch.tensor([[0, 1]])
    logits = torch.zeros(1, 2, vocab)
    model = _FixedModel(logits)
    token_bytes = torch.tensor([1.0, 3.0, 1.0, 1.0])   # token 1 为 3 字节（如中文）

    bpb = evaluate_bpb(model, [(x, y)], token_bytes)
    # 手算：(ln4 + ln4) / (ln2 × (1 + 3)) = (4·ln2) / (4·ln2) = 1.0
    assert abs(bpb - 1.0) < 1e-5, bpb


class _LoopAwareModel(torch.nn.Module):
    """按 loop_steps 返回不同 logits 的桩模型，用于校验 evaluate_bpb 的透传契约。"""

    def __init__(self, logits_by_r: dict[int | None, torch.Tensor]):
        super().__init__()
        self._logits_by_r = logits_by_r
        self.seen_loop_steps: list[int | None] = []

    def forward(self, idx, *, loop_steps: int | None = None):
        self.seen_loop_steps.append(loop_steps)
        return self._logits_by_r[loop_steps], None


def test_evaluate_bpb_loop_steps_passthrough():
    """loop_steps=None 时不传参数（兼容 GPT）；非 None 时逐行透传 loop_steps；<=0 报错。"""
    vocab = 4
    x = torch.zeros(2, 2, dtype=torch.long)
    y = torch.tensor([[0, 1], [1, 0]])
    token_bytes = torch.ones(vocab)

    uniform = torch.zeros(1, 2, vocab)
    # 偏置 logits：对目标 0/1 给更大 logit，使 R=8 与 R=None 明确区分
    biased_row = torch.tensor([0.0, math.log(2.0), 0.0, 0.0])
    biased = biased_row.view(1, 1, vocab).expand(1, 2, vocab).contiguous()

    model = _LoopAwareModel({None: uniform, 8: biased})

    bpb_default = evaluate_bpb(model, [(x, y)], token_bytes)
    assert abs(bpb_default - 2.0) < 1e-5
    assert model.seen_loop_steps == [None, None]

    model.seen_loop_steps.clear()
    bpb_r8 = evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=8)
    # softmax([0, ln2, 0, 0]) = [0.2, 0.4, 0.2, 0.2] -> 每行 target {0,1} 损失 -ln(0.2)-ln(0.4) = ln(5)+ln(2.5)
    expected_r8 = (math.log(5.0) + math.log(2.5)) / (2.0 * math.log(2.0))
    assert abs(bpb_r8 - expected_r8) < 1e-5, (bpb_r8, expected_r8)
    assert model.seen_loop_steps == [8, 8]

    with pytest.raises(ValueError, match="loop_steps"):
        evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=0)
