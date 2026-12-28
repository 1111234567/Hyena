# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 Phase 3A 整本长书跨章睡眠只读 mmap 采样器。

面向 `scripts/prepare_v040_sleep_books.py` 产出的无截断整本长书二进制包：
  - `tokens.bin` (`uint16` 连续流，每本书独立 `[BOS] + ids + [EOS]`)
  - `books_index.bin` (`SLEEP_BOOK_INDEX_DTYPE` 结构化索引，含书级 `split` 防泄漏)
  - `manifest.json`（词表指纹、源桶配比、分位数与门禁）

训练期零在线分词、零拷贝 mmap，直接按需切出 Phase 3A `phase3_meta_sleep_step` 所需的：
  - `(x1, y1)`：同一本书的前段章节（白天清醒体验 + 睡眠巩固输入）
  - `(x2, y2)`：同一本书的后续章节（相邻或跨 gap，用于清态后验证跨章权重记忆净增益）
  - `x_anchor`：来自其他书的随机锚定词元（KL 零遗忘锚定）
  - `(x_old, y_old)`：来自其他书的旧知识考卷（防灾难性遗忘外层监督）
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

SLEEP_BOOKS_FORMAT = "loop-omni-v0.4.0-sleep-books-v1"

SLEEP_BOOK_SOURCE_NAMES: tuple[str, ...] = (
    "books_harvard_en",
    "books_modern_doab",
    "books_modern_libretexts",
    "books_modern_pressbooks",
)
SLEEP_BOOK_SOURCE_TO_ID: dict[str, int] = {
    name: idx for idx, name in enumerate(SLEEP_BOOK_SOURCE_NAMES)
}

SLEEP_BOOK_INDEX_DTYPE = np.dtype([
    ("tok_start", "<i8"),
    ("tok_len", "<i4"),
    ("source_id", "u1"),
    ("split", "u1"),       # 0=train, 1=val (严格按整本书切分，零跨段泄漏)
    ("year", "<i2"),       # 出版年（未知为 -1）
    ("book_hash", "<u8"),  # 书本前缀 64-bit 确定性哈希
])


class SleepBookPairSampler:
    """只读 mmap 整本长书跨章睡眠配对采样器（支持 DDP rank/world_size 严格无重叠）。"""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        split: str = "train",
        seg_len: int = 1024,
        min_gap: int = 0,
        max_gap: int = 4096,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        require_gate: bool = True,
    ) -> None:
        self.root = Path(data_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少睡眠长书清单: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != SLEEP_BOOKS_FORMAT:
            raise ValueError(f"未知睡眠长书格式: {self.manifest.get('format')!r}")
        if require_gate and self.manifest.get("gate_passed") is not True:
            raise ValueError(f"睡眠长书包门禁未通过: {manifest_path}")

        if split not in ("train", "val"):
            raise ValueError(f"split 必须是 'train' 或 'val'，收到 {split!r}")
        if seg_len < 16:
            raise ValueError(f"seg_len 必须 >= 16，收到 {seg_len}")
        if min_gap < 0 or max_gap < min_gap:
            raise ValueError(f"非法 gap 区间 [{min_gap}, {max_gap}]")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"非法 DDP 参数 rank={rank}, world_size={world_size}")

        self.split = split
        self.seg_len = int(seg_len)
        self.min_gap = int(min_gap)
        self.max_gap = int(max_gap)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self._rng = np.random.Generator(np.random.PCG64(self.seed + 1009 * self.rank))

        total_tokens = int(self.manifest["total_tokens"])
        total_books = int(self.manifest["total_books"])
        self._tokens = np.memmap(self.root / "tokens.bin", dtype=np.uint16, mode="r", shape=(total_tokens,))
        self._index = np.memmap(
            self.root / "books_index.bin", dtype=SLEEP_BOOK_INDEX_DTYPE, mode="r", shape=(total_books,)
        )

        split_code = 0 if split == "train" else 1
        # 每本书至少需要能切出 seg1 (seg_len+1) + min_gap + seg2 (seg_len+1)
        min_req = 2 * (self.seg_len + 1) + self.min_gap
        mask = (self._index["split"] == split_code) & (self._index["tok_len"] >= min_req)
        all_ids = np.flatnonzero(mask)
        # 仅在 train 模式下按 DDP rank 严格分书（val 保持全卡可见以便一致评测）
        if split == "train" and self.world_size > 1:
            self.book_ids = all_ids[self.rank :: self.world_size]
        else:
            self.book_ids = all_ids
        if len(self.book_ids) < 2:
            raise ValueError(
                f"可用长书不足（split={split}, rank={rank}/{world_size}, 满足 >= {min_req} tok 仅 {len(self.book_ids)} 本）"
            )
        # 按书长加权抽样（截顶防单本超长百科垄断）
        lens = np.minimum(self._index["tok_len"][self.book_ids].astype(np.float64), 262_144.0)
        self._probs = lens / lens.sum()

    def close(self) -> None:
        for arr in (self._tokens, self._index):
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                try:
                    arr._mmap.close()
                except Exception:
                    pass

    def __enter__(self) -> "SleepBookPairSampler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _slice_xy(self, abs_start: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        chunk = np.asarray(self._tokens[abs_start : abs_start + length + 1], dtype=np.int64)
        return chunk[:-1], chunk[1:]

    def sample_batch(
        self,
        batch_size: int = 2,
        *,
        anchor_len: int | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """采样一个 Phase 3A 跨章睡眠批次：返回 x1, y1, x2, y2, x_anchor, x_old, y_old, book_ids。"""
        B = int(batch_size)
        T = self.seg_len
        T_anc = int(anchor_len) if anchor_len is not None else T

        x1 = np.empty((B, T), dtype=np.int64)
        y1 = np.empty((B, T), dtype=np.int64)
        x2 = np.empty((B, T), dtype=np.int64)
        y2 = np.empty((B, T), dtype=np.int64)
        x_anc = np.empty((B, T_anc), dtype=np.int64)
        x_old = np.empty((B, T), dtype=np.int64)
        y_old = np.empty((B, T), dtype=np.int64)
        chosen_books = np.empty((B,), dtype=np.int64)

        n_pool = len(self.book_ids)
        for b in range(B):
            bi_pos = int(self._rng.choice(n_pool, p=self._probs))
            book_idx = int(self.book_ids[bi_pos])
            chosen_books[b] = book_idx
            rec = self._index[book_idx]
            start = int(rec["tok_start"])
            blen = int(rec["tok_len"])

            avail_gap = min(self.max_gap, blen - 2 * (T + 1))
            gap = int(self._rng.integers(self.min_gap, max(self.min_gap, avail_gap) + 1))
            max_off1 = blen - (2 * (T + 1) + gap)
            off1 = int(self._rng.integers(0, max_off1 + 1)) if max_off1 > 0 else 0
            off2 = off1 + (T + 1) + gap
            x1[b], y1[b] = self._slice_xy(start + off1, T)
            x2[b], y2[b] = self._slice_xy(start + off2, T)

            # 严格从不同书抽取 x_anchor 与 (x_old, y_old)
            for target_kind in ("anc", "old"):
                other_pos = int(self._rng.integers(0, n_pool - 1))
                if other_pos >= bi_pos:
                    other_pos += 1
                orec = self._index[int(self.book_ids[other_pos])]
                os_ = int(orec["tok_start"])
                ol_ = int(orec["tok_len"])
                if target_kind == "anc":
                    need = min(T_anc, ol_)
                    max_o = max(0, ol_ - need)
                    off = int(self._rng.integers(0, max_o + 1)) if max_o > 0 else 0
                    seg = np.asarray(self._tokens[os_ + off : os_ + off + need], dtype=np.int64)
                    if need < T_anc:
                        x_anc[b, :need] = seg
                        x_anc[b, need:] = seg[-1]
                    else:
                        x_anc[b] = seg
                else:
                    max_o = max(0, ol_ - (T + 1))
                    off = int(self._rng.integers(0, max_o + 1)) if max_o > 0 else 0
                    x_old[b], y_old[b] = self._slice_xy(os_ + off, T)

        dev = torch.device(device)
        return {
            "x1": torch.from_numpy(x1).to(dev),
            "y1": torch.from_numpy(y1).to(dev),
            "x2": torch.from_numpy(x2).to(dev),
            "y2": torch.from_numpy(y2).to(dev),
            "x_anchor": torch.from_numpy(x_anc).to(dev),
            "x_old": torch.from_numpy(x_old).to(dev),
            "y_old": torch.from_numpy(y_old).to(dev),
            "book_ids": torch.from_numpy(chosen_books),
        }
