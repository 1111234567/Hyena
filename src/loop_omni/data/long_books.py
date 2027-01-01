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

import hashlib
import json
import math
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


class LongBookLaneStream:
    """Tier-1 整本长书连续精确 BPTT 多路泳道流（零截断、跨书自动递增 doc_id、支持 DDP 与断点续训）。

    兼容两种落盘索引形态：
    1) 标准 `loop-omni-v0.4.0-sleep-books` 格式：`manifest.json` + `books_index.bin` + `tokens.bin` (`uint16`)；
    2) 轻量 `index.json` + `.bin` 格式（若目录不含 `manifest.json` 但含 `index.json`）。

    每次 `next_batch(batch_size=1)` 返回四元组 `(x, y, doc_id, lane_continued)`：
    - `x`, `y`: `[B, seq_len]` int64（书内严格 `y[t] == x[t+1]`，末尾精确预测 `EOS`，零跨书泄漏）；
    - `doc_id`: `[B, seq_len]` int32（短于 `seq_len` 或书末尾余量自动接下一本并严格递增 `doc_id`）；
    - `lane_continued`: `[B]` bool（标记各泳道列 0 是否无缝延续上一微批同一本书，可直接喂给 `kda_carry_mask`）。
    """

    def __init__(
        self,
        data_dir: str | Path,
        seq_len: int = 32768,
        *,
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        device: torch.device | str = "cpu",
        require_gate: bool = True,
        shuffle: bool | None = None,
    ) -> None:
        self.root = Path(data_dir)
        if not self.root.is_dir():
            raise FileNotFoundError(f"长书目录不存在: {self.root}")
        if split not in ("train", "val"):
            raise ValueError(f"split 必须是 'train' 或 'val'，收到 {split!r}")
        if int(seq_len) < 2:
            raise ValueError(f"seq_len 必须 >= 2，收到 {seq_len}")
        if int(world_size) < 1 or not (0 <= int(rank) < int(world_size)):
            raise ValueError(f"非法 DDP 参数 rank={rank}, world_size={world_size}")

        self.seq_len = int(seq_len)
        self.split = split
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.shuffle = (split == "train") if shuffle is None else bool(shuffle)
        self._closed = False

        self._tokens: np.ndarray | None = None
        self._index: np.ndarray | None = None
        self._book_starts: np.ndarray
        self._book_lens: np.ndarray
        self.manifest: dict[str, Any] = {}

        manifest_path = self.root / "manifest.json"
        index_json_path = self.root / "index.json"
        split_code = 0 if split == "train" else 1

        if manifest_path.is_file():
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if self.manifest.get("format") != SLEEP_BOOKS_FORMAT:
                raise ValueError(f"未知长书格式: {self.manifest.get('format')!r}")
            if require_gate and self.manifest.get("gate_passed") is not True:
                raise ValueError(f"长书包门禁未通过: {manifest_path}")
            total_tokens = int(self.manifest["total_tokens"])
            total_books = int(self.manifest["total_books"])
            self._tokens = np.memmap(
                self.root / "tokens.bin", dtype=np.uint16, mode="r", shape=(total_tokens,)
            )
            self._index = np.memmap(
                self.root / "books_index.bin",
                dtype=SLEEP_BOOK_INDEX_DTYPE,
                mode="r",
                shape=(total_books,),
            )
            mask = (self._index["split"] == split_code) & (self._index["tok_len"] >= 2)
            all_ids = np.flatnonzero(mask)
            if len(all_ids) == 0:
                raise ValueError(f"split={split!r} 下没有可用长书（tok_len >= 2）: {self.root}")
            if self.world_size > 1:
                if len(all_ids) >= self.world_size:
                    picked_ids = all_ids[self.rank :: self.world_size]
                else:
                    picked_ids = all_ids[self.rank % len(all_ids) : self.rank % len(all_ids) + 1]
            else:
                picked_ids = all_ids
            self.book_ids = np.asarray(picked_ids, dtype=np.int64)
            self._book_starts = np.asarray(self._index["tok_start"][self.book_ids], dtype=np.int64)
            self._book_lens = np.asarray(self._index["tok_len"][self.book_ids], dtype=np.int64)
        elif index_json_path.is_file():
            idx_obj = json.loads(index_json_path.read_text(encoding="utf-8"))
            self.manifest = idx_obj if isinstance(idx_obj, dict) else {"books": idx_obj}
            tok_fname = str(self.manifest.get("tokens_file", "tokens.bin"))
            tok_path = self.root / tok_fname
            if not tok_path.is_file():
                bins = sorted(self.root.glob("*.bin"))
                if not bins:
                    raise FileNotFoundError(f"目录下未找到 .bin token 文件: {self.root}")
                tok_path = bins[0]
            dtype_str = str(self.manifest.get("dtype", "uint16"))
            tok_dtype = np.dtype(dtype_str)
            n_tok = int(self.manifest.get("total_tokens", tok_path.stat().st_size // tok_dtype.itemsize))
            self._tokens = np.memmap(tok_path, dtype=tok_dtype, mode="r", shape=(n_tok,))
            raw_books = self.manifest.get("books") or []
            matched: list[tuple[int, int, int]] = []
            for bi, entry in enumerate(raw_books):
                if not isinstance(entry, dict):
                    continue
                sp = entry.get("split", "train")
                sp_match = (sp == split) or (isinstance(sp, int) and sp == split_code)
                if not sp_match:
                    continue
                st = int(entry.get("tok_start", entry.get("start", 0)))
                ln = int(entry.get("tok_len", entry.get("length", 0)))
                if ln >= 2:
                    matched.append((bi, st, ln))
            if not matched:
                raise ValueError(f"index.json 中 split={split!r} 下无可用长书: {index_json_path}")
            if self.world_size > 1:
                if len(matched) >= self.world_size:
                    picked = matched[self.rank :: self.world_size]
                else:
                    picked = [matched[self.rank % len(matched)]]
            else:
                picked = matched
            self.book_ids = np.array([m[0] for m in picked], dtype=np.int64)
            self._book_starts = np.array([m[1] for m in picked], dtype=np.int64)
            self._book_lens = np.array([m[2] for m in picked], dtype=np.int64)
        else:
            raise FileNotFoundError(f"缺少长书索引 manifest.json 或 index.json: {self.root}")

        h = hashlib.sha256()
        h.update(f"{self.split}:{len(self.book_ids)}:".encode("utf-8"))
        h.update(self._book_starts[:64].tobytes())
        h.update(self._book_lens[:64].tobytes())
        self._books_hash = h.hexdigest()[:16]

        self._order_cache: dict[int, np.ndarray] = {}
        self._batch_size: int | None = None
        self._lane_pos: list[int] | None = None
        self._lane_off: list[int] | None = None
        self._lane_epoch: list[int] | None = None
        self._lane_cont_next: list[bool] | None = None
        self._batches_served: int = 0

    def _order_for_epoch(self, ep: int) -> np.ndarray | None:
        n = len(self.book_ids)
        if not self.shuffle or n <= 1:
            return None
        cached = self._order_cache.get(ep)
        if cached is not None:
            return cached
        rng = np.random.Generator(np.random.PCG64([self.seed, self.rank, ep, 0xB00C]))
        perm = rng.permutation(n)
        if len(self._order_cache) >= 8:
            self._order_cache.clear()
        self._order_cache[ep] = perm
        return perm

    def _book_slot(self, ep: int, pos: int) -> tuple[int, int]:
        order = self._order_for_epoch(ep)
        idx = int(order[pos]) if order is not None else int(pos)
        return int(self._book_starts[idx]), int(self._book_lens[idx])

    def _ensure_lanes(self, batch_size: int) -> None:
        B = int(batch_size)
        if B < 1:
            raise ValueError(f"batch_size 必须 >= 1，收到 {batch_size}")
        if self._lane_pos is not None and len(self._lane_pos) == B:
            return
        n = len(self.book_ids)
        self._batch_size = B
        self._lane_pos = [(b * n) // B % n for b in range(B)]
        self._lane_off = [0] * B
        self._lane_epoch = [0] * B
        self._lane_cont_next = [False] * B

    @property
    def epoch(self) -> int:
        if self._lane_epoch:
            return int(max(self._lane_epoch))
        return 0

    def next_batch(
        self, batch_size: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """读取下一批连续长书片段，返回 (x, y, doc_id, lane_continued)。"""
        if self._closed or self._tokens is None:
            raise RuntimeError("LongBookLaneStream 已关闭，无法继续读取")
        B = int(batch_size)
        T = self.seq_len
        self._ensure_lanes(B)
        assert (
            self._lane_pos is not None
            and self._lane_off is not None
            and self._lane_epoch is not None
            and self._lane_cont_next is not None
        )

        x_np = np.empty((B, T), dtype=np.int64)
        y_np = np.empty((B, T), dtype=np.int64)
        doc_np = np.empty((B, T), dtype=np.int32)
        cont_np = np.empty((B,), dtype=np.bool_)
        n_books = len(self.book_ids)

        for b in range(B):
            cont_np[b] = self._lane_cont_next[b]
            pos = self._lane_pos[b]
            off = self._lane_off[b]
            ep = self._lane_epoch[b]
            col = 0
            cur_doc = 0
            while col < T:
                tok_start, tok_len = self._book_slot(ep, pos)
                n_pairs = tok_len - 1
                if off >= n_pairs:
                    pos += 1
                    if pos >= n_books:
                        pos = 0
                        ep += 1
                    off = 0
                    if col > 0:
                        cur_doc += 1
                    continue
                rem_book = n_pairs - off
                take = min(rem_book, T - col)
                a = tok_start + off
                # 读取 take + 1 个连续词元构成严格的 (x, y) 移位对（零跨书 target）
                seg = np.asarray(self._tokens[a : a + take + 1], dtype=np.int64)
                x_np[b, col : col + take] = seg[:-1]
                y_np[b, col : col + take] = seg[1:]
                doc_np[b, col : col + take] = cur_doc
                col += take
                off += take
                if off >= n_pairs:
                    pos += 1
                    if pos >= n_books:
                        pos = 0
                        ep += 1
                    off = 0
                    if col < T:
                        cur_doc += 1

            self._lane_pos[b] = pos
            self._lane_off[b] = off
            self._lane_epoch[b] = ep
            # 若本批结束时正好落在新书起点 (off == 0)，则下批列 0 必须切新书 (False)；
            # 若仍在一本书中段 (off > 0)，则下批列 0 无缝续接该书 (True)。
            self._lane_cont_next[b] = (off > 0)

        self._batches_served += 1
        x_t = torch.from_numpy(x_np).to(self.device)
        y_t = torch.from_numpy(y_np).to(self.device)
        doc_t = torch.from_numpy(doc_np).to(self.device)
        cont_t = torch.from_numpy(cont_np).to(self.device)
        return x_t, y_t, doc_t, cont_t

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "long-book-lane-stream",
            "version": 1,
            "split": self.split,
            "seq_len": int(self.seq_len),
            "rank": int(self.rank),
            "world_size": int(self.world_size),
            "seed": int(self.seed),
            "num_books": int(len(self.book_ids)),
            "books_hash": self._books_hash,
            "batch_size": (int(self._batch_size) if self._batch_size is not None else None),
            "lane_pos": ([int(p) for p in self._lane_pos] if self._lane_pos is not None else None),
            "lane_off": ([int(o) for o in self._lane_off] if self._lane_off is not None else None),
            "lane_epoch": ([int(e) for e in self._lane_epoch] if self._lane_epoch is not None else None),
            "lane_cont_next": (
                [bool(c) for c in self._lane_cont_next]
                if self._lane_cont_next is not None
                else None
            ),
            "batches_served": int(self._batches_served),
        }

    def state(self) -> dict[str, Any]:
        return self.state_dict()

    def load_state_dict(self, s: dict[str, Any]) -> None:
        if not isinstance(s, dict) or s.get("kind") != "long-book-lane-stream":
            raise ValueError("无法恢复：状态格式不是 long-book-lane-stream")
        if str(s.get("split")) != self.split:
            raise ValueError(f"无法恢复：split 不匹配 ({s.get('split')} != {self.split})")
        if int(s.get("num_books", -1)) != len(self.book_ids):
            raise ValueError(
                f"无法恢复：书本分片数不匹配 ({s.get('num_books')} != {len(self.book_ids)})"
            )
        if s.get("books_hash") and s.get("books_hash") != self._books_hash:
            raise ValueError("无法恢复：长书索引指纹已发生变化")
        lp = s.get("lane_pos")
        lo = s.get("lane_off")
        le = s.get("lane_epoch")
        lc = s.get("lane_cont_next")
        if isinstance(lp, list) and len(lp) > 0:
            n = len(self.book_ids)
            if not (isinstance(lo, list) and isinstance(le, list) and len(lo) == len(lp) and len(le) == len(lp)):
                raise ValueError("无法恢复：泳道状态长度不一致")
            parsed_pos: list[int] = []
            parsed_off: list[int] = []
            parsed_ep: list[int] = []
            for p, o, e in zip(lp, lo, le):
                pi, oi, ei = int(p), int(o), int(e)
                if not (0 <= pi < n) or oi < 0 or ei < 0:
                    raise ValueError(f"无法恢复：泳道游标非法 (pos={pi}, off={oi}, epoch={ei})")
                parsed_pos.append(pi)
                parsed_off.append(oi)
                parsed_ep.append(ei)
            self._batch_size = len(parsed_pos)
            self._lane_pos = parsed_pos
            self._lane_off = parsed_off
            self._lane_epoch = parsed_ep
            if isinstance(lc, list) and len(lc) == len(parsed_pos):
                self._lane_cont_next = [bool(c) for c in lc]
            else:
                self._lane_cont_next = [(o > 0) for o in parsed_off]
        else:
            self._batch_size = None
            self._lane_pos = None
            self._lane_off = None
            self._lane_epoch = None
            self._lane_cont_next = None
        self._batches_served = int(s.get("batches_served", 0))

    def load_state(self, s: dict[str, Any]) -> None:
        self.load_state_dict(s)

    def load_state_from_ranks(self, rank_states: list[dict[str, Any]]) -> dict[str, Any]:
        """支持 1–8 卡拓扑切换的长书流恢复（同拓扑精确恢复，跨拓扑按平均进度重分片）。"""
        if not rank_states:
            raise ValueError("无法恢复：rank_states 为空")
        if (
            len(rank_states) == self.world_size
            and 0 <= self.rank < len(rank_states)
            and int(rank_states[self.rank].get("world_size", -1)) == self.world_size
            and int(rank_states[self.rank].get("rank", -1)) == self.rank
        ):
            self.load_state_dict(rank_states[self.rank])
            return {"mode": "exact", "old_world_size": self.world_size, "new_world_size": self.world_size}

        progs: list[float] = []
        for st in rank_states:
            if not isinstance(st, dict) or st.get("kind") != "long-book-lane-stream":
                continue
            nb = int(st.get("num_books", 0))
            lp = st.get("lane_pos") or []
            le = st.get("lane_epoch") or []
            if nb > 0 and lp and len(lp) == len(le):
                for p, e in zip(lp, le):
                    progs.append(float(max(0, int(e))) + float(max(0, min(nb, int(p)))) / float(nb))
        avg_prog = (sum(progs) / float(len(progs))) if progs else 0.0
        n = len(self.book_ids)
        new_ep = max(0, int(math.floor(avg_prog)))
        frac = max(0.0, avg_prog - float(new_ep))
        base_pos = min(n - 1, int(round(frac * float(n)))) if n > 0 else 0
        self._batch_size = 1
        self._lane_pos = [base_pos]
        self._lane_off = [0]
        self._lane_epoch = [new_ep]
        self._lane_cont_next = [False]
        self._batches_served = sum(int(st.get("batches_served", 0)) for st in rank_states) // max(1, self.world_size)
        return {
            "mode": "repartitioned",
            "old_world_size": int(rank_states[0].get("world_size", len(rank_states))),
            "new_world_size": self.world_size,
            "progress": round(avg_prog, 6),
        }

    def reset(self) -> None:
        self._batch_size = None
        self._lane_pos = None
        self._lane_off = None
        self._lane_epoch = None
        self._lane_cont_next = None
        self._batches_served = 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for arr in (self._tokens, self._index):
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                try:
                    arr._mmap.close()
                except Exception:
                    pass
        self._tokens = None
        self._index = None

    def __enter__(self) -> "LongBookLaneStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class LongShortTokenScheduler:
    """每步严格守恒 local_step_tokens 的短微批 + 整本长书微批调度器（支持断点续训）。"""

    def __init__(
        self,
        *,
        local_step_tokens: int,
        short_mb_tokens: int,
        long_mb_tokens: int,
        long_book_ratio: float,
    ) -> None:
        self.local_step_tokens = int(local_step_tokens)
        self.short_mb_tokens = int(short_mb_tokens)
        self.long_mb_tokens = int(long_mb_tokens)
        self.long_book_ratio = float(long_book_ratio)
        if self.local_step_tokens <= 0 or self.short_mb_tokens <= 0 or self.long_mb_tokens <= 0:
            raise ValueError(
                f"token 数必须为正整数: local_step={local_step_tokens}, "
                f"short_mb={short_mb_tokens}, long_mb={long_mb_tokens}"
            )
        if self.local_step_tokens % self.short_mb_tokens != 0:
            raise ValueError(
                f"local_step_tokens ({self.local_step_tokens}) 必须整除 short_mb_tokens ({self.short_mb_tokens})"
            )
        if not (0.0 <= self.long_book_ratio <= 1.0):
            raise ValueError(f"long_book_ratio 必须在 [0, 1] 内，收到 {long_book_ratio}")
        self.base_short_slots = self.local_step_tokens // self.short_mb_tokens
        g = math.gcd(self.short_mb_tokens, self.long_mb_tokens)
        self.unit_tokens = (self.short_mb_tokens // g) * self.long_mb_tokens
        self.slots_per_unit = self.unit_tokens // self.short_mb_tokens
        self.longs_per_unit = self.unit_tokens // self.long_mb_tokens
        self.max_units_per_step = self.base_short_slots // self.slots_per_unit
        if self.max_units_per_step < 1:
            raise ValueError(
                f"无法守恒每步总 token：long_seq_len={self.long_mb_tokens} 与 "
                f"short_mb={self.short_mb_tokens} 的最小公倍置换单元 {self.unit_tokens} > "
                f"单卡每步额度 local_step_tokens={self.local_step_tokens}"
            )
        self.credit: float = 0.0
        self.total_long_tokens: int = 0
        self.total_short_tokens: int = 0

    def next_step_plan(self) -> list[tuple[str, int]]:
        """返回本步微批计划 [(kind, mb_tokens), ...]，严格保证 sum(mb_tokens) == local_step_tokens。"""
        self.credit += float(self.local_step_tokens) * self.long_book_ratio
        want_units = int(math.floor((self.credit + 1e-6) / float(self.unit_tokens)))
        n_units = max(0, min(self.max_units_per_step, want_units))
        n_long = n_units * self.longs_per_unit
        n_short = self.base_short_slots - n_units * self.slots_per_unit
        self.credit -= float(n_long * self.long_mb_tokens)
        self.total_long_tokens += n_long * self.long_mb_tokens
        self.total_short_tokens += n_short * self.short_mb_tokens
        plan: list[tuple[str, int]] = [("long", self.long_mb_tokens)] * n_long
        plan.extend([("short", self.short_mb_tokens)] * n_short)
        return plan

    def state_dict(self) -> dict[str, Any]:
        return {
            "credit": float(self.credit),
            "total_long_tokens": int(self.total_long_tokens),
            "total_short_tokens": int(self.total_short_tokens),
        }

    def state(self) -> dict[str, Any]:
        return self.state_dict()

    def load_state_dict(self, s: dict[str, Any]) -> None:
        if isinstance(s, dict):
            self.credit = float(s.get("credit", 0.0))
            self.total_long_tokens = int(s.get("total_long_tokens", 0))
            self.total_short_tokens = int(s.get("total_short_tokens", 0))

    def load_state(self, s: dict[str, Any]) -> None:
        self.load_state_dict(s)


# 兼容别名（原 src/train.py 内部命名）
_LongShortTokenScheduler = LongShortTokenScheduler


def load_unseen_val_books(
    long_books_dir: str | Path,
    *,
    min_len: int,
    n_books: int,
    seed: int = 20260410,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从长书目录加载未见 ``split='val'`` 整本长书切片 ``[(x, y), ...]``，每本 ``[1, min_len]`` CPU int64。

    兼容 ``manifest.json + books_index.bin + tokens.bin`` 与轻量 ``index.json + *.bin`` 两种格式。
    """
    lb_dir = Path(long_books_dir)
    if not lb_dir.is_dir() or int(min_len) < 1 or int(n_books) < 1:
        return []
    min_l = int(min_len)
    n_b = int(n_books)
    manifest_path = lb_dir / "manifest.json"
    index_json_path = lb_dir / "index.json"

    toks = None
    idx_arr = None
    try:
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format") != SLEEP_BOOKS_FORMAT:
                return []
            toks = np.memmap(
                lb_dir / "tokens.bin",
                dtype=np.uint16,
                mode="r",
                shape=(int(manifest["total_tokens"]),),
            )
            idx_arr = np.memmap(
                lb_dir / "books_index.bin",
                dtype=SLEEP_BOOK_INDEX_DTYPE,
                mode="r",
                shape=(int(manifest["total_books"]),),
            )
            val_ids = np.flatnonzero((idx_arr["split"] == 1) & (idx_arr["tok_len"] >= min_l + 1))
            if len(val_ids) == 0:
                return []
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            pick = rng.choice(val_ids, size=min(n_b, len(val_ids)), replace=False)
            books: list[tuple[torch.Tensor, torch.Tensor]] = []
            for bi in sorted(int(x) for x in pick):
                rec = idx_arr[bi]
                st = int(rec["tok_start"])
                chunk = np.asarray(toks[st : st + min_l + 1], dtype=np.int64)
                tc = torch.from_numpy(chunk)
                books.append((tc[:-1].unsqueeze(0), tc[1:].unsqueeze(0)))
            return books

        if index_json_path.is_file():
            idx_obj = json.loads(index_json_path.read_text(encoding="utf-8"))
            tok_fname = str(idx_obj.get("tokens_file", "tokens.bin"))
            tok_path = lb_dir / tok_fname
            if not tok_path.is_file():
                bins = sorted(lb_dir.glob("*.bin"))
                if not bins:
                    return []
                tok_path = bins[0]
            tok_dtype = np.dtype(str(idx_obj.get("dtype", "uint16")))
            n_tok = int(idx_obj.get("total_tokens", tok_path.stat().st_size // tok_dtype.itemsize))
            toks = np.memmap(tok_path, dtype=tok_dtype, mode="r", shape=(n_tok,))
            cands = [
                (
                    int(e.get("tok_start", e.get("start", 0))),
                    int(e.get("tok_len", e.get("length", 0))),
                )
                for e in (idx_obj.get("books") or [])
                if isinstance(e, dict)
                and (e.get("split") in ("val", 1))
                and int(e.get("tok_len", e.get("length", 0))) >= min_l + 1
            ]
            if not cands:
                return []
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            pick_idx = rng.choice(len(cands), size=min(n_b, len(cands)), replace=False)
            books = []
            for ci in sorted(int(x) for x in pick_idx):
                st, _ = cands[ci]
                chunk = np.asarray(toks[st : st + min_l + 1], dtype=np.int64)
                tc = torch.from_numpy(chunk)
                books.append((tc[:-1].unsqueeze(0), tc[1:].unsqueeze(0)))
            return books
        return []
    finally:
        for arr in (toks, idx_arr):
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                try:
                    arr._mmap.close()
                except Exception:
                    pass

