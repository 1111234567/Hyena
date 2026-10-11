"""数据流：多文件顺序窗口流（文档流模型）。

语料的物理形态是「带 BOS 的文档流」（编码产物：每个 .npy 为 [BOS]+文档 顺序拼接）。
装载与消费不再做「文档打包」，而是把一组分片视为一条长流（跨文件自然拼接），
从流上按序切窗：

- 每个 token 恰好被消费一次（零丢弃——仅区间末端不足一行的残段例外）；
- 行 = row_len（sequence_len + 1）个连续 token；x = 行[:-1]，y = 行[1:]；
- 区间 [start, stop)：训练流止于 val 切点、验证流起于 val 切点；
- 位置状态 = 流位置（线性索引）+ epoch + 语料前缀指纹：
  状态 → 恢复逐位一致（无重放、无遗漏）；语料前缀（已消费区涉及的分片）
  发生变化时恢复显式报错（防位置错配）；语料追加（在前缀之外新增分片）
  不影响已有位置的恢复。
- 读到区间末端不足一行时回绕到区间起点（epoch += 1；每轮至多丢弃
  row_len - 1 个末端 token）。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


class TokenStream:
    """多文件顺序窗口流。

    files：分片路径序列（单个路径也接受）；start/stop 为 (文件序, 文件内偏移)
    的区间端点（缺省 = 整条流）。
    """

    def __init__(self, files, sequence_len: int, device, *, start=None, stop=None):
        if isinstance(files, (str, Path)):
            files = [files]
        self.files = [Path(f) for f in files]
        if not self.files:
            raise ValueError("TokenStream 至少需要一个分片文件")
        self.row_len = sequence_len + 1
        self.device = device
        self._lengths = [int(np.load(f, mmap_mode="r").shape[0]) for f in self.files]
        self._sizes = [int(f.stat().st_size) for f in self.files]
        self._prefix = np.concatenate(
            [[0], np.cumsum(np.array(self._lengths, dtype=np.int64))]
        )
        self._total = int(self._prefix[-1])
        self._start = self._linear(start) if start is not None else 0
        self._stop = self._linear(stop) if stop is not None else self._total
        if not (0 <= self._start <= self._stop <= self._total):
            raise ValueError(
                f"区间非法：[{self._start}, {self._stop})（流长 {self._total}）"
            )
        if self._stop - self._start < self.row_len:
            raise ValueError(
                f"区间过短：{self._stop - self._start} < 行长 {self.row_len}"
            )
        self._pos = self._start
        self.epoch = 0
        self._fi: int | None = None
        self._mm_cache: dict[int, np.ndarray] = {}

    # ---- 位置换算 ----

    def _linear(self, file_pos) -> int:
        """(文件序, 文件内偏移) → 线性位置。"""
        fi, off = file_pos
        if not 0 <= fi < len(self.files):
            raise ValueError(f"文件序越界：{fi}")
        if not 0 <= off <= self._lengths[fi]:
            raise ValueError(
                f"文件内偏移越界：{off}（文件 {fi} 长 {self._lengths[fi]}）"
            )
        return int(self._prefix[fi]) + int(off)

    def _file_of(self, g: int) -> int:
        """线性位置 g 所在的分片序。"""
        if self._fi is not None and self._prefix[self._fi] <= g < self._prefix[self._fi + 1]:
            return self._fi
        fi = int(np.searchsorted(self._prefix, g, side="right")) - 1
        self._fi = fi
        return fi

    def _mm(self, fi: int) -> np.ndarray:
        arr = self._mm_cache.get(fi)
        if arr is None:
            arr = np.load(self.files[fi], mmap_mode="r")
            self._mm_cache[fi] = arr
        return arr

    # ---- 读取 ----

    def _read_row(self) -> np.ndarray:
        """读一行（row_len 个连续 token，跨文件拼接）；末端不足一行时回绕。"""
        if self._pos + self.row_len > self._stop:
            self._pos = self._start
            self._fi = None
            self.epoch += 1
        row = np.empty(self.row_len, dtype=np.int64)
        filled = 0
        while filled < self.row_len:
            fi = self._file_of(self._pos)
            off = self._pos - int(self._prefix[fi])
            arr = self._mm(fi)
            take = min(len(arr) - off, self.row_len - filled)
            row[filled:filled + take] = arr[off:off + take]
            filled += take
            self._pos += take
        return row

    # ---- 对外协议 ----

    @property
    def pos(self) -> int:
        """当前线性流位置（下一个待读 token）。"""
        return self._pos

    def seek(self, pos: int) -> None:
        """设定流位置（线性索引；供按已训 token 数续点等场景使用）。"""
        if not 0 <= pos <= self._stop:
            raise ValueError(f"位置越界：{pos}（可用区间 [0, {self._stop}]）")
        self._pos = int(pos)
        self._fi = None

    def next_batch(self, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取一批 [n_rows, sequence_len] 的 (x, y)。"""
        rows = np.empty((n_rows, self.row_len), dtype=np.int64)
        for i in range(n_rows):
            rows[i] = self._read_row()
        block = torch.from_numpy(rows)
        x = block[:, :-1].contiguous().to(self.device)
        y = block[:, 1:].contiguous().to(self.device)
        return x, y

    def state(self) -> dict:
        """位置状态（精确）：pos + epoch + 语料前缀指纹（已消费区涉及的分片）。"""
        k = 0 if self._pos == 0 else self._file_of(self._pos - 1) + 1
        return {
            "kind": "stream-position",
            "pos": int(self._pos),
            "epoch": int(self.epoch),
            "prefix_files": int(k),
            "prefix_hash": self._prefix_hash(k),
        }

    def _prefix_hash(self, k: int) -> str:
        """前 k 个分片的 (name, size) 指纹。"""
        h = hashlib.sha256()
        for i in range(k):
            h.update(f"{self.files[i].name}:{self._sizes[i]}\n".encode("utf-8"))
        return h.hexdigest()

    def load_state(self, s: dict) -> None:
        """恢复位置状态；语料前缀变化或格式不符时显式报错。"""
        if not isinstance(s, dict) or s.get("kind") != "stream-position":
            raise ValueError("无法恢复：位置记录不是流位置格式（旧代记录已废弃）")
        k = int(s.get("prefix_files", 0))
        if not 0 <= k <= len(self.files):
            raise ValueError(f"位置记录的前缀分片数越界：{k}")
        if self._prefix_hash(k) != s.get("prefix_hash"):
            raise ValueError(
                f"无法恢复：语料前缀（前 {k} 个分片）已发生变化——位置语义失效"
            )
        pos = int(s["pos"])
        if not 0 <= pos <= self._stop:
            raise ValueError(f"位置越界：{pos}（可用区间 [0, {self._stop}]）")
        self._pos = pos
        self.epoch = int(s.get("epoch", 0))
        self._fi = None

    def reset(self) -> None:
        """回到区间起点（供验证流生成固定评估批次）。"""
        self._pos = self._start
        self.epoch = 0
        self._fi = None


# ---------------------------------------------------------------------------
# 评估批次
# ---------------------------------------------------------------------------

def take_eval_batches(stream, n_batches: int,
                      rows_per_batch: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从流区间开头顺序取 n 个批次（固定评估集）。

    会改变该流的内部位置；请由验证专用的流实例调用。
    """
    stream.reset()
    batches = []
    for _ in range(n_batches):
        batches.append(stream.next_batch(rows_per_batch))
    return batches
