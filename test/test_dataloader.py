"""dataloader 模块测试：窗口流（形状/移位/回绕/状态）+ best-fit 打包（BOS 对齐/无填充/裁剪/恢复）。"""
from __future__ import annotations

import numpy as np
import torch

from src.dataloader import BestFitPacker, TokenStream, take_eval_batches

BOS = 256  # ByteTokenizer 的 BOS（测试用）


# ---------------------------------------------------------------------------
# TokenStream（顺序窗口流）
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# BestFitPacker（BOS 对齐 best-fit）
# ---------------------------------------------------------------------------

class _FakeCorpus:
    """测试用文档集：模拟 EncodedCorpus 的定位/长度/读取接口，并记录消费序列。"""

    def __init__(self, docs: list[list[int]], bos: int = BOS):
        # docs = 各文档的 token 列表（不含 BOS）；read_doc 返回含 BOS 的完整文档
        self.docs = [[bos] + list(d) for d in docs]
        self.total_docs = len(self.docs)
        self.consume_log: list[int] = []

    def locate(self, g: int) -> tuple[int, int]:
        return 0, g

    def doc_len(self, f: int, d: int) -> int:
        return len(self.docs[d])

    def read_doc(self, f: int, d: int) -> np.ndarray:
        self.consume_log.append(d)
        return np.array(self.docs[d], dtype=np.int64)


def _make_packer(docs, seq_len: int, **kw):
    corpus = _FakeCorpus(docs)
    packer = BestFitPacker(corpus, 0, corpus.total_docs, seq_len,
                           torch.device("cpu"), **kw)
    return packer, corpus


def test_bestfit_rows_start_with_bos():
    """每行以文档开头（BOS）起。"""
    packer, _ = _make_packer([[1, 2], [3], [4, 5, 6], [7, 8]], seq_len=6)
    x, _y = packer.next_batch(6)
    assert (x[:, 0] == BOS).all()


def test_bestfit_no_padding():
    """行被精确填满（测试数据无 0，行内出现 0 即填充泄漏）。"""
    packer, _ = _make_packer([[1, 2], [3], [4, 5, 6], [7, 8]], seq_len=6)
    x, y = packer.next_batch(8)
    assert (x != 0).all() and (y != 0).all()


def test_bestfit_prefers_largest_fitting_doc():
    """行内优先放入能完整放下的最大文档；放不下时裁剪最短文档填满。"""
    # 行长 8：文档 A（含 BOS 共 4）与 B（共 7）
    # 行 1：remaining=8 → 放 B（7）→ remaining=1 → 无完整可放 → 裁最短 A 取前 1 = [BOS]
    packer, _ = _make_packer([[1, 2, 3], [4, 5, 6, 7, 8, 9]], seq_len=7)
    x, _y = packer.next_batch(1)
    assert x[0].tolist() == [BOS, 4, 5, 6, 7, 8, 9]


def test_bestfit_crops_shortest_to_fill():
    """无完整可放时裁剪最短文档、精确填满剩余空间。"""
    # 行长 4：文档 A（共 7）、B（共 3）
    # 行：remaining=4 → 放 B（3）→ remaining=1 → 裁 A 取前 1 = [BOS]
    packer, _ = _make_packer([[10, 11, 12, 13, 14, 15], [20, 21]], seq_len=3)
    x, y = packer.next_batch(1)
    assert x[0].tolist() == [BOS, 20, 21]
    assert y[0].tolist() == [20, 21, BOS]      # 行尾是裁到 1 个 token 的段（BOS）


def _check_row_segments(row: list[int]) -> None:
    """行自洽：每段从文档头（BOS）起、段内 token 连续（无中间拼接）。

    自描述文档：文档 d 的 token = d*1000 + j（j 从 0 起）。
    """
    i, n = 0, len(row)
    while i < n:
        assert row[i] == BOS, f"段首不是 BOS: {row}"
        i += 1
        if i >= n:
            break  # 行尾的孤立 BOS（被裁到 1 个 token 的段）——合法
        assert row[i] % 1000 == 0, f"段首 token 不是文档头: {row}"
        base, j = row[i], 1
        i += 1
        while i < n and row[i] == base + j:
            j += 1
            i += 1


def test_bestfit_segments_self_consistent():
    """每段都从文档开头取、段内连续——行内不存在拼接错位。"""
    docs = [[d * 1000 + j for j in range(len_)]
            for d, len_ in enumerate([3, 5, 2, 4, 6, 3, 5, 2], start=1)]
    packer, _ = _make_packer(docs, seq_len=8)
    x, y = packer.next_batch(6)
    for i in range(6):
        full_row = x[i].tolist() + [int(y[i][-1])]   # x/y 是行的左右切片，拼回完整行
        _check_row_segments(full_row)


def test_bestfit_shift_relation():
    packer, _ = _make_packer([[1, 2, 3], [4, 5]], seq_len=6)
    x, y = packer.next_batch(2)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_bestfit_state_monotonic():
    docs = [[1, 2, 3, 4, 5] for _ in range(30)]
    packer, _ = _make_packer(docs, seq_len=7, buffer_size=8)
    last = -1
    for _ in range(6):          # 控制在不回绕范围内（回绕时水位线重置属预期）
        packer.next_batch(2)
        w = packer.state()["cursor"]
        assert w >= last
        last = w


def test_bestfit_deterministic_replay():
    """同一状态重复恢复 → 生成完全相同的批次序列（缓冲重建确定性）。"""
    docs = [[i * 1000 + j for j in range(4)] for i in range(1, 12)]
    packer, _ = _make_packer(docs, seq_len=7, buffer_size=4)
    packer.next_batch(3)
    st = packer.state()
    packer.load_state(st)
    a1, _ = packer.next_batch(3)
    packer.load_state(st)
    a2, _ = packer.next_batch(3)
    assert torch.equal(a1, a2)


def test_bestfit_single_epoch_no_repeat_no_miss():
    """单 epoch 内：每篇文档恰好被消费一次（不重不漏）。

    构造：20 篇均匀文档（含 BOS 共 5 token），行长 8 → 每行消费 2 篇（1 完整 + 1 裁剪），
    10 行恰好消费完全部；分两批各 5 行（回绕发生在第二批之后的下一次调用）。
    """
    docs = [[d * 1000 + j for j in range(4)] for d in range(1, 21)]
    packer, corpus = _make_packer(docs, seq_len=7, buffer_size=1000)
    packer.next_batch(5)
    packer.next_batch(5)
    assert packer.epoch == 0, "测试装置预期两批内不发生回绕"
    assert sorted(corpus.consume_log) == list(range(20))


def test_bestfit_resume_skips_consumed():
    """恢复（load_state）后：不再消费水位线之前的文档。"""
    docs = [[d * 1000 + j for j in range(4)] for d in range(1, 41)]
    packer, corpus = _make_packer(docs, seq_len=7, buffer_size=8)
    packer.next_batch(4)
    st = packer.state()
    w = st["cursor"]
    assert w > 0  # 保持测试前提：已有消费，水位线推进
    packer.load_state(st)
    corpus.consume_log.clear()
    for _ in range(3):
        packer.next_batch(4)
    assert all(d >= w for d in corpus.consume_log), \
        f"恢复后消费了水位线之前的文档: {corpus.consume_log}"


def test_bestfit_reset_repeats():
    """reset 后重新生成相同批次（固定评估集）。"""
    docs = [[i * 1000 + j for j in range(3)] for i in range(1, 9)]
    packer, _ = _make_packer(docs, seq_len=5)
    a1, _ = packer.next_batch(3)
    packer.reset()
    a2, _ = packer.next_batch(3)
    assert torch.equal(a1, a2)


def test_bestfit_range_validation():
    docs = [[1, 2], [3, 4]]
    corpus = _FakeCorpus(docs)
    try:
        BestFitPacker(corpus, 1, 1, 4, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("非法区间应报 ValueError")
