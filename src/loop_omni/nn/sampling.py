# -*- coding: utf-8 -*-
"""Autoregressive decoding & streaming sampling primitives shared across model generations.

Provides:
- `_apply_repetition_penalty` / `apply_repetition_penalty` (HF sign-preserving semantics);
- `_ban_repeat_ngrams` / `ban_repeat_ngrams` (exact n-gram repetition blocking);
- `validate_sampling_args` and `sample_next_token` reusable helpers for single-row and
  batched autoregressive generation loops.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _apply_repetition_penalty(
    logits_row: torch.Tensor,
    seq_row: torch.Tensor,
    penalty: float,
) -> None:
    """对已出现的 token 施加重复惩罚（HF 语义：正 logit 除以 penalty，负 logit 乘以 penalty）。

    原地修改 logits_row。penalty=1.0 时不调用（无变化）。
    """
    seen = torch.unique(seq_row)
    vals = logits_row[seen]
    logits_row[seen] = torch.where(vals > 0, vals / penalty, vals * penalty)


def _ban_repeat_ngrams(
    seq_row: torch.Tensor,
    logits_row: torch.Tensor,
    n: int,
) -> None:
    """禁止生成会造成长度 n 的 n-gram 重复的 token（原地改 logits）。

    n=1 即禁止任何重复 token（很激进，只用于诊断）；n>=2 时只禁「当前末尾
    (n-1)-gram 曾经出现过」对应的下一个 token。
    """
    seq = seq_row.tolist()
    if n <= 1:
        for t in set(seq):
            logits_row[t] = float("-inf")
        return
    if len(seq) < n:
        return
    prefix = tuple(seq[-(n - 1):])
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            logits_row[seq[i + n - 1]] = float("-inf")


apply_repetition_penalty = _apply_repetition_penalty
ban_repeat_ngrams = _ban_repeat_ngrams


def validate_sampling_args(
    *,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> None:
    """校验通用自回归采样约束参数。"""
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty 必须 >= 1.0")
    if no_repeat_ngram_size < 0:
        raise ValueError("no_repeat_ngram_size 必须 >= 0")


def sample_next_token(
    logits: torch.Tensor,
    context_seq: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> torch.Tensor:
    """单条序列 `[1, V]` 采样下一个 token `[1, 1]`（支持重复惩罚、禁 n-gram、温度与 top-k）。

    与 `GPT.generate_iter` / `LoopOmniV4Model.generate_iter` 保持逐运算完全一致。
    """
    logits_f = logits.float()
    if repetition_penalty != 1.0:
        _apply_repetition_penalty(logits_f[0], context_seq[0], repetition_penalty)
    if no_repeat_ngram_size > 0:
        _ban_repeat_ngrams(context_seq[0], logits_f[0], no_repeat_ngram_size)
    logits_f = logits_f / max(temperature, 1e-6)
    if top_k is not None:
        v, _ = torch.topk(logits_f, min(top_k, logits_f.size(-1)))
        logits_f[logits_f < v[:, [-1]]] = float("-inf")
    probs = F.softmax(logits_f, dim=-1)
    return torch.multinomial(probs, num_samples=1)


__all__ = [
    "_apply_repetition_penalty",
    "_ban_repeat_ngrams",
    "apply_repetition_penalty",
    "ban_repeat_ngrams",
    "sample_next_token",
    "validate_sampling_args",
]
