"""批次流：打包与恢复。

两个实现，同一协议（next_batch / state / load_state / reset / epoch）：

- TokenStream：顺序窗口流（raw 单文档语料）。训练流视为一条长序列，
  依次切成 (sequence_len + 1) 长的行，每批取 n 行；到尾部回绕并累计 epoch。

- BestFitPacker：BOS 对齐 best-fit 打包（encoded 多文档语料）。
  每行从文档开头（BOS）起装：优先选「能完整放入剩余空间的最大文档」，
  放不下时裁剪最短文档精确填满（行利用率 100%，无填充）。
  约 35% 的 token 因裁剪被丢弃，换取的是每行都能从 BOS 起看到完整文档上下文。

BestFitPacker 恢复语义（水位线）：
  状态 {"cursor": w, "epoch": e}，w 为「最小未消费文档序」——
  [0, w) 全部已消费（恢复时不重复）；w 以上的重复允许发生（重放，范围上界
  约等于缓冲容量），保证全部文档最终被消费（不漏）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 顺序窗口流（raw 单文档）
# ---------------------------------------------------------------------------

class TokenStream:
    """从单个 .npy 分片产出 (x, y) 批次；y 为 x 右移一位（下一 token 预测）。"""

    def __init__(self, path: Path, sequence_len: int, device: torch.device):
        self.data = np.load(path, mmap_mode="r")
        self.row_len = sequence_len + 1
        self.device = device
        if len(self.data) < self.row_len:
            raise ValueError(f"分片过短（{len(self.data)} token < 行长 {self.row_len}）: {path}")
        self.pos = 0
        self.epoch = 0

    def reset(self) -> None:
        self.pos = 0
        self.epoch = 0

    def next_batch(self, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取一批 [n_rows, sequence_len] 的 (x, y)。"""
        rows = np.empty((n_rows, self.row_len), dtype=np.int64)
        for i in range(n_rows):
            if self.pos + self.row_len > len(self.data):
                self.pos = 0
                self.epoch += 1
            rows[i] = self.data[self.pos: self.pos + self.row_len]
            self.pos += self.row_len
        block = torch.from_numpy(rows)
        x = block[:, :-1].contiguous().to(self.device)
        y = block[:, 1:].contiguous().to(self.device)
        return x, y

    def state(self) -> dict:
        return {"pos": self.pos, "epoch": self.epoch}

    def load_state(self, s: dict) -> None:
        self.pos = int(s["pos"])
        self.epoch = int(s["epoch"])


# ---------------------------------------------------------------------------
# BOS 对齐 best-fit 打包（encoded 多文档）
# ---------------------------------------------------------------------------

class BestFitPacker:
    """BOS 对齐 best-fit 打包器（文档区间 [doc_begin, doc_end)，全局文档序）。"""

    def __init__(self, corpus, doc_begin: int, doc_end: int,
                 sequence_len: int, device: torch.device, buffer_size: int = 1000) -> None:
        self.corpus = corpus
        self.doc_begin = int(doc_begin)
        self.doc_end = int(doc_end)
        if not (0 <= self.doc_begin < self.doc_end <= corpus.total_docs):
            raise ValueError(
                f"文档区间非法: [{doc_begin}, {doc_end})（共 {corpus.total_docs}）"
            )
        self.row_len = sequence_len + 1
        self.device = device
        self.buffer_size = int(buffer_size)
        self.epoch = 0
        self._read_cursor = self.doc_begin           # 下一个待读入缓冲的全局文档序
        self._buffer: list[tuple[int, int, int, int]] = []  # (全局序, 文件, 文档, 长度)

    # ---- 内部：缓冲维护与选择 ----

    def _choose(self, remaining: int) -> tuple[np.ndarray, bool]:
        """为剩余空间选择文档并读取 token；返回 (tokens（已按需截断）, 是否裁剪)。"""
        # 补充缓冲（至容量上限或源耗尽）
        while len(self._buffer) < self.buffer_size and self._read_cursor < self.doc_end:
            g = self._read_cursor
            f, d = self.corpus.locate(g)
            self._buffer.append((g, f, d, self.corpus.doc_len(f, d)))
            self._read_cursor += 1
        lens = np.fromiter((t[3] for t in self._buffer), dtype=np.int64,
                           count=len(self._buffer))
        mask = lens <= remaining
        if mask.any():
            # 优先：能完整放入的最大文档
            j = int(np.argmax(np.where(mask, lens, -1)))
            item = self._buffer.pop(j)
            return self.corpus.read_doc(item[1], item[2]), False
        # 没有能放下的：裁剪最短文档精确填满（剩余部分丢弃——该文档已消费）
        j = int(np.argmin(lens))
        item = self._buffer.pop(j)
        return self.corpus.read_doc(item[1], item[2])[:remaining], True

    def _refill_if_exhausted(self) -> None:
        """源与缓冲均耗尽时回绕到区间开头（epoch += 1）。"""
        if self._buffer or self._read_cursor < self.doc_end:
            return
        self._read_cursor = self.doc_begin
        self.epoch += 1

    # ---- 对外协议 ----

    def next_batch(self, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取一批 [n_rows, sequence_len] 的 (x, y)。"""
        rows = np.zeros((n_rows, self.row_len), dtype=np.int64)
        for i in range(n_rows):
            pos = 0
            while pos < self.row_len:
                remaining = self.row_len - pos
                self._refill_if_exhausted()
                tokens, _cropped = self._choose(remaining)
                take = min(len(tokens), remaining)
                rows[i, pos: pos + take] = tokens[:take]
                pos += take
        block = torch.from_numpy(rows)
        x = block[:, :-1].contiguous().to(self.device)
        y = block[:, 1:].contiguous().to(self.device)
        return x, y

    def state(self) -> dict:
        """水位线：最小未消费文档序（缓冲为空时即读取游标）。"""
        w = min((t[0] for t in self._buffer), default=self._read_cursor)
        return {"cursor": int(w), "epoch": int(self.epoch)}

    def load_state(self, s: dict) -> None:
        """恢复：从水位线重新读取（缓冲重建；w 以上已消费部分允许重放）。"""
        self._read_cursor = int(s["cursor"])
        self.epoch = int(s["epoch"])
        self._buffer = []

    def reset(self) -> None:
        """回到文档区间开头（供验证流生成固定评估批次）。"""
        self._read_cursor = self.doc_begin
        self._buffer = []
        self.epoch = 0


# ---------------------------------------------------------------------------
# 评估批次
# ---------------------------------------------------------------------------

def take_eval_batches(stream, n_batches: int, rows_per_batch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从流开头顺序取 n 个批次（固定评估集）。

    会改变该流的内部位置；请由验证专用的流实例调用。
    """
    stream.reset()
    batches = []
    for _ in range(n_batches):
        batches.append(stream.next_batch(rows_per_batch))
    return batches
