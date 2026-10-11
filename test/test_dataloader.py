"""dataloader 模块测试：多文件顺序窗口流（切窗 / 跨文件 / 区间 / 位置恢复 / 前缀指纹）。"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.dataloader import TokenStream, take_eval_batches


def _make_shard(tmp_path, n: int, name: str = "s.npy", offset: int = 0):
    """构造长度 n 的分片，值为 offset + i（便于断言全局拼接次序）。"""
    arr = ((np.arange(n) + offset) % 60000).astype(np.uint16)
    p = tmp_path / name
    np.save(p, arr)
    return p


# ---------------------------------------------------------------------------
# 基本切窗
# ---------------------------------------------------------------------------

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


def test_windows_sequential(tmp_path):
    """窗口按流顺序推进（零丢弃恒等式：消费 N 行 → 位置 = 起点 + N × 行长）。"""
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    x, _ = s.next_batch(3)
    assert s.pos == 3 * 17
    assert x[2, 0].item() == 2 * 17


def test_wraparound(tmp_path):
    p = _make_shard(tmp_path, 70)          # 行长 17 → 4 行满 + 余 2
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.next_batch(4)                        # 4 行 → pos=68
    x, _ = s.next_batch(1)                 # 第 5 行放不下 → 回绕
    assert s.epoch == 1
    assert s.pos == 17
    assert x[0, 0].item() == 0             # 回绕后从流头重读


def test_multi_file_concatenation(tmp_path):
    """多分片视为一条流：跨文件窗口内容按全局次序无缝拼接。"""
    a = _make_shard(tmp_path, 100, "a.npy", offset=0)       # 全局 0..99
    b = _make_shard(tmp_path, 100, "b.npy", offset=100)     # 全局 100..199
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    x, _y = s.next_batch(11)
    # 行 5 起点 = 5×17 = 85，跨文件：x[5][15] 为全局位置 100（b 的首 token）
    assert x[5, 15].item() == 100
    assert x[10, 0].item() == 170


# ---------------------------------------------------------------------------
# 区间（训练流止于 val 切点 / 验证流起于 val 切点）
# ---------------------------------------------------------------------------

def test_range_stop_wraps(tmp_path):
    """区间 [start, stop)：到 stop 不足一行 → 回绕到区间起点。"""
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"), stop=(0, 50))
    s.next_batch(2)                        # 2 行 → pos=34（第三行 34+17 > 50）
    assert s.pos == 34
    x2, _ = s.next_batch(1)                # 回绕
    assert s.epoch == 1 and s.pos == 17
    assert x2[0, 0].item() == 0


def test_val_range_stream(tmp_path):
    """验证流：起始于区间端点，读到尾部回绕回端点。"""
    a = _make_shard(tmp_path, 100, "a.npy", offset=0)
    b = _make_shard(tmp_path, 200, "b.npy", offset=100)     # 全局 100..299
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"),
                    start=(1, 50))         # 起点 = 全局 150
    x, _ = s.next_batch(1)
    assert x[0, 0].item() == 150
    s.next_batch(7)                        # 共 8 行 → pos = 150 + 136 = 286
    assert s.pos == 286
    x2, _ = s.next_batch(1)                # 286 + 17 > 300 → 回绕到 150
    assert s.epoch == 1 and s.pos == 167
    assert x2[0, 0].item() == 150


def test_short_range_rejected(tmp_path):
    p = _make_shard(tmp_path, 100)
    with pytest.raises(ValueError, match="过短"):
        TokenStream(p, sequence_len=16, device=torch.device("cpu"), stop=(0, 10))


# ---------------------------------------------------------------------------
# 位置状态：精确恢复 / 前缀指纹
# ---------------------------------------------------------------------------

def test_state_roundtrip_precise(tmp_path):
    """状态往返：恢复后续读与连续读逐位一致。"""
    a = _make_shard(tmp_path, 300, "a.npy", offset=0)
    b = _make_shard(tmp_path, 300, "b.npy", offset=5000)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(5)
    st = s.state()
    cont, _ = s.next_batch(4)
    s.load_state(st)
    re_, _ = s.next_batch(4)
    assert torch.equal(cont, re_)


def test_state_prefix_hash_guard(tmp_path):
    """语料前缀变化（分片被改写）→ 恢复显式报错。"""
    a = _make_shard(tmp_path, 300, "a.npy")
    b = _make_shard(tmp_path, 300, "b.npy", offset=10)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(10)
    st = s.state()
    del s                                   # 释放 mmap 句柄（Windows 上改写才有窗口）
    _make_shard(tmp_path, 350, "a.npy")   # 改写 a（尺寸变化）
    s2 = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="已发生变化"):
        s2.load_state(st)


def test_state_prefix_hash_allows_append(tmp_path):
    """语料追加（新分片排在后面）不影响已有位置的恢复。"""
    a = _make_shard(tmp_path, 300, "a.npy")
    b = _make_shard(tmp_path, 300, "b.npy", offset=10)
    s = TokenStream([a, b], sequence_len=16, device=torch.device("cpu"))
    s.next_batch(10)
    st = s.state()
    c = _make_shard(tmp_path, 300, "c.npy", offset=20)     # 追加
    s2 = TokenStream([a, b, c], sequence_len=16, device=torch.device("cpu"))
    s2.load_state(st)
    assert s2.pos == st["pos"]


def test_old_state_format_rejected(tmp_path):
    """旧代（水位线）位置记录恢复 → 显式报错。"""
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="旧代"):
        s.load_state({"cursor": 3, "epoch": 0})


def test_seek_bounds(tmp_path):
    p = _make_shard(tmp_path, 100)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    s.seek(50)
    assert s.pos == 50
    x, _ = s.next_batch(1)
    assert x[0, 0].item() == 50
    with pytest.raises(ValueError, match="越界"):
        s.seek(101)


# ---------------------------------------------------------------------------
# 评估批次
# ---------------------------------------------------------------------------

def test_eval_batches(tmp_path):
    p = _make_shard(tmp_path, 1000)
    s = TokenStream(p, sequence_len=16, device=torch.device("cpu"))
    bs = take_eval_batches(s, 2, 3)
    assert len(bs) == 2
    assert bs[0][0].shape == (3, 16)
    bs2 = take_eval_batches(s, 2, 3)       # reset 语义：再取一次完全一致（固定评估集）
    assert torch.equal(bs[0][0], bs2[0][0])
