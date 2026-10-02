"""dataloader 模块测试：批次形状、移位关系、回绕、状态往返。"""
from __future__ import annotations

import numpy as np
import torch

from src.dataloader import TokenStream, take_eval_batches


def _make_shard(tmp_path, n: int):
    arr = (np.arange(n) % 200).astype(np.uint16)
    p = tmp_path / "s.npy"
    np.save(p, arr)
    return p


def test_batch_shapes(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, y = s.next_batch(4)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert x.dtype == torch.int64 and y.dtype == torch.int64


def test_shift_relation(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, y = s.next_batch(1)
    assert x[0, 0].item() == 0
    assert torch.equal(y[0, :-1], x[0, 1:])
    assert y[0, -1].item() == 16


def test_wraparound(tmp_path):
    p = _make_shard(tmp_path, 70)          # 行长 17 → 4 行满 + 余 2
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.next_batch(4)                        # 4 行 → pos=68
    s.next_batch(1)                        # 第 5 行放不下 → 回绕
    assert s.epoch == 1
    assert s.pos == 17


def test_state_roundtrip(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.next_batch(3)
    st = s.state()
    x1, _ = s.next_batch(2)
    s.load_state(st)
    x2, _ = s.next_batch(2)
    assert torch.equal(x1, x2)


def test_eval_batches(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    bs = take_eval_batches(s, 2, 3)
    assert len(bs) == 2
    assert bs[0][0].shape == (3, 16)
