"""批次流：npy 分片 → 定长行 → 批次（携带恢复状态）。

一期为顺序切行简版：训练流视为一条长序列，依次切成 (sequence_len + 1) 长的行，
每批取 rows_per_batch 行；到流尾回到开头并累计 epoch 计数。
（正式版将替换为 BOS 对齐 best-fit 打包。）

状态：pos（当前行起点 token 索引）与 epoch，随检查点保存 / 恢复。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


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


def take_eval_batches(stream: TokenStream, n_batches: int, rows_per_batch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从流开头顺序取 n 个批次（固定评估集）。

    会改变该流的内部位置；请由验证专用的流实例调用。
    """
    stream.reset()
    batches = []
    for _ in range(n_batches):
        batches.append(stream.next_batch(rows_per_batch))
    return batches
