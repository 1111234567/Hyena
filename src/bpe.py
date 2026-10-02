# -*- coding: utf-8 -*-
"""自实现 byte-level BPE 分词器（训练 + 推理）。

与 ByteTokenizer 的关系：对外接口一致（encode / decode / token_bytes /
fingerprint / vocab_size / bos_id），可直接替换；词表由本模块的 train() 从语料学习。

设计：
- 符号空间：0..255 = 原始字节；256..256+M-1 = 合并产生的 token（按学习顺序）；
  特殊 token（BOS）放在词表末尾。
- 预分块：正则切块，合并只在块内进行（跨块不合并）。
- 训练：按「块-频次」统计的 BPE，增量维护 pair 统计与倒排索引，频次桶选取最高频 pair。
- 存储：tokenizer.json（含分块正则与合并表；加载时重建字节表与编码缓存）。
"""
from __future__ import annotations

import hashlib
import heapq
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

# 分块正则：近似 GPT-4 的切分（适配 Python re 的字符类；
# 字母 ≈ [^\W\d_]，数字 = \d，末尾 '.' 为兜底以保证任意文本无损切分）。
SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"       # 英语缩写
    r"| ?[^\W\d_]+"               # （可选前导空格）字母 / 汉字串
    r"| ?\d{1,2}"                 # （可选前导空格）数字（1-2 位，对齐 nanochat）
    r"| ?[^\w\s]+"                # （可选前导空格）符号串
    r"|\s*[\r\n]+"                # 换行段
    r"|\s+(?!\S)"                 # 行尾空白
    r"|\s+"                       # 其它空白
    r"|."                          # 兜底
)
_CHUNK_RE = re.compile(SPLIT_PATTERN)

_MERGE_OFFSET = 256      # 合并 token 的起始 id
_NUM_BYTES = 256


def split_chunks(text: str) -> list[str]:
    """按分块正则切分文本（保证无损：拼接结果等于原文本）。"""
    return _CHUNK_RE.findall(text)


class BPETokenizer:
    """byte-level BPE 分词器。"""

    def __init__(self, merges: list[tuple[int, int]], *, bos_id: int,
                 pattern: str = SPLIT_PATTERN, source: str | None = None,
                 max_cache_entries: int = 2_000_000) -> None:
        self.merges = list(merges)
        self.num_merges = len(self.merges)
        self.vocab_size = _MERGE_OFFSET + self.num_merges + 1
        self.bos_id = bos_id
        if self.bos_id != _MERGE_OFFSET + self.num_merges:
            raise ValueError("BOS 必须位于词表末尾（256 + merges 数）")
        self.pattern = pattern
        self._chunk_re = re.compile(pattern)
        self.source = source
        # 重建字节表（id -> bytes）与合并优先级表
        id_bytes = [bytes([i]) for i in range(_NUM_BYTES)]
        ranks: dict[tuple[int, int], int] = {}
        for r, (a, b) in enumerate(self.merges):
            id_bytes.append(id_bytes[a] + id_bytes[b])
            ranks[(a, b)] = r
        id_bytes.append(b"")            # BOS（占位，无字节）
        self._id_bytes = id_bytes
        self._ranks = ranks
        self._special_ids = {self.bos_id}
        self._cache: dict[str, list[int]] = {}
        self.max_cache_entries = int(max_cache_entries)
        self.fingerprint = self._compute_fingerprint()

    # ------------------------------------------------------------------
    # 推理

    def encode(self, text: str) -> list[int]:
        """文本 -> token id 序列（不含 BOS）。"""
        ids: list[int] = []
        cache = self._cache
        ranks = self._ranks
        for chunk in self._chunk_re.findall(text):
            cached = cache.get(chunk)
            if cached is None:
                syms = self._merge_symbols(list(chunk.encode("utf-8")), ranks)
                cached = syms
                cache[chunk] = cached
                if len(cache) >= self.max_cache_entries:
                    cache.clear()  # 上限保险丝：只影响速度，不影响结果
            ids.extend(cached)
        return ids

    def clear_cache(self) -> None:
        '''清空块级编码缓存（批量编码时按文件调用；缓存只影响速度，不影响结果）。'''
        self._cache.clear()

    @staticmethod
    def _merge_symbols(syms: list[int], ranks: dict[tuple[int, int], int]) -> list[int]:
        """块内合并：按 rank 升序反复合并相邻 pair（堆 + 邻接链表，O(L log L)）。

        输出与逐轮全局扫描的朴素实现逐位一致；同 rank 时一律取最左位置。
        """
        n = len(syms)
        if n < 2:
            return syms
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        nxt[n - 1] = -1
        alive = [True] * n
        heap: list[tuple[int, int]] = []
        rget = ranks.get
        for i in range(n - 1):
            r = rget((syms[i], syms[i + 1]))
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)
        heappop = heapq.heappop
        heappush = heapq.heappush
        while heap:
            r, i = heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1:
                continue
            if rget((syms[i], syms[j])) != r:
                continue
            syms[i] = _MERGE_OFFSET + r
            alive[j] = False
            k = nxt[j]
            nxt[i] = k
            if k != -1:
                prev[k] = i
            p = prev[i]
            if p != -1:
                r2 = rget((syms[p], syms[i]))
                if r2 is not None:
                    heappush(heap, (r2, p))
            if k != -1:
                r3 = rget((syms[i], syms[k]))
                if r3 is not None:
                    heappush(heap, (r3, i))
        out = []
        i = 0
        while i != -1:
            out.append(syms[i])
            i = nxt[i]
        return out

    def decode(self, ids) -> str:
        """token id 序列 -> 文本（跳过特殊 token；非法字节以替换符展现）。"""
        parts = []
        special = self._special_ids
        id_bytes = self._id_bytes
        for i in ids:
            i = int(i)
            if i in special:
                continue
            parts.append(id_bytes[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_bytes(self) -> np.ndarray:
        """每个 token id 的 UTF-8 字节数（评估 bpb 使用；BOS 计 0）。"""
        return np.array([len(b) for b in self._id_bytes], dtype=np.float64)

    # ------------------------------------------------------------------
    # 存储

    def _compute_fingerprint(self) -> str:
        blob = json.dumps(self.merges, separators=(",", ":")).encode("utf-8")
        digest = hashlib.md5(blob).hexdigest()[:8]
        return f"bpe-{self.vocab_size}-{digest}"

    def save(self, dir_path) -> Path:
        """把词表写入目录（tokenizer.json）。"""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "pattern": self.pattern,
            "merges": [[a, b] for a, b in self.merges],
        }
        path = dir_path / "tokenizer.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, dir_path, *, source: str | None = None) -> "BPETokenizer":
        """从目录加载词表（tokenizer.json）。"""
        dir_path = Path(dir_path)
        path = dir_path / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"BPE 词表文件不存在: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"不支持的词表版本: {payload.get('version')}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        tok = cls(merges, bos_id=int(payload["bos_id"]), pattern=payload["pattern"],
                  source=source)
        if tok.vocab_size != int(payload["vocab_size"]):
            raise ValueError("词表大小与合并表不一致")
        return tok

    # ------------------------------------------------------------------
    # 训练

    @classmethod
    def train(cls, text_iter: Iterable[str], vocab_size: int, *,
              log: Callable[[str], None] | None = None,
              log_every: int = 1000, min_count: int = 1) -> "BPETokenizer":
        """从文本迭代器训练 BPE 词表。vocab_size 为含特殊 token 的总词表目标。"""
        if vocab_size > 65535:
            raise ValueError("vocab_size 超过 uint16 数据分片上限（65535）")
        num_merges = vocab_size - _MERGE_OFFSET - 1
        if num_merges < 1:
            raise ValueError(f"vocab_size 至少为 {_MERGE_OFFSET + 2}")

        def emit(msg: str) -> None:
            if log is not None:
                log(msg)

        # 1) 统计块频次
        counts: Counter[str] = Counter()
        for text in text_iter:
            counts.update(_CHUNK_RE.findall(text))
        emit(f"分块统计完成：{sum(counts.values()):,} 块 / {len(counts):,} 种")

        # 2) 初始符号序列与 pair 统计
        words: list[list] = []                          # [symbols(list[int]), freq]
        for chunk, freq in counts.items():
            words.append([list(chunk.encode("utf-8")), freq])
        stats: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, (syms, freq) in enumerate(words):
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                stats[pair] += freq
                pair_to_words[pair].add(wi)
        emit(f"初始 pair 统计完成：{len(stats):,} 种")

        # 3) 学习合并（频次桶：更新 O(1)，只存活跃 pair）
        buckets: dict[int, dict[tuple[int, int], None]] = {}
        for pair, c in stats.items():
            buckets.setdefault(c, {})[pair] = None
        max_count = max(stats.values(), default=0)
        merges: list[tuple[int, int]] = []
        t_start = time.time()
        last_log_t = t_start
        for _ in range(num_merges):
            while max_count > 0 and not buckets.get(max_count):
                max_count -= 1
            if max_count < min_count:
                emit(f"最大 pair 频次 {max_count} 低于下限 {min_count}，提前停止（已学 {len(merges):,} 个合并）")
                break
            best = next(iter(buckets[max_count]))
            new_id = _MERGE_OFFSET + len(merges)
            merges.append(best)
            a, b = best

            for wi in list(pair_to_words.pop(best, ())):
                syms, freq = words[wi]
                # 构造合并后的序列（贪心扫描，不回头）
                new_syms = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        new_syms.append(new_id)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                # pair 计数差分：只对变化键更新统计与桶（跳过先减后加的冗余路径）
                old_counter = Counter(zip(syms, syms[1:]))
                new_counter = Counter(zip(new_syms, new_syms[1:]))
                for pair, cnt in (old_counter - new_counter).items():
                    old = stats[pair]
                    new = old - cnt * freq
                    if new:
                        stats[pair] = new
                    else:
                        del stats[pair]
                    bucket = buckets.get(old)
                    if bucket is not None:
                        bucket.pop(pair, None)
                    if new:
                        buckets.setdefault(new, {})[pair] = None
                    if pair not in new_counter:
                        s = pair_to_words.get(pair)
                        if s is not None:
                            s.discard(wi)
                            if not s:
                                del pair_to_words[pair]
                for pair, cnt in (new_counter - old_counter).items():
                    old = stats.get(pair, 0)
                    new = old + cnt * freq
                    stats[pair] = new
                    if old:
                        bucket = buckets.get(old)
                        if bucket is not None:
                            bucket.pop(pair, None)
                    buckets.setdefault(new, {})[pair] = None
                    if new > max_count:
                        max_count = new
                    if pair not in old_counter:
                        s = pair_to_words.get(pair)
                        if s is None:
                            pair_to_words[pair] = {wi}
                        else:
                            s.add(wi)
                words[wi][0] = new_syms

            if log is not None and (len(merges) % log_every == 0 or len(merges) == 1):
                now = time.time()
                emit(f"合并 {len(merges):,}/{num_merges:,}（累计 {now - t_start:.0f}s，本段 {now - last_log_t:.0f}s）")
                last_log_t = now

        bos_id = _MERGE_OFFSET + len(merges)
        tok = cls(merges, bos_id=bos_id)
        return tok
