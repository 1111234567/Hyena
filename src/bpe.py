# -*- coding: utf-8 -*-
"""自实现 byte-level BPE / SuperBPE 分词器（训练 + 推理）。

与 ByteTokenizer 的关系：对外接口一致（encode / decode / token_bytes /
fingerprint / vocab_size / bos_id），可直接替换；词表由本模块的 train() 从语料学习。

设计：
- 符号空间：
  - 0..255：原始字节；
  - 256..256+M-1：合并产生的 token（按学习顺序）；
    - Classic BPE（version 1，superbpe_transition=0）：单阶段词内合并；
    - SuperBPE（version 2，superbpe_transition=t>0）：
      - 256..t-1：Stage-1 词内 BPE（SPLIT_PATTERN，严格单数字隔离）；
      - t..256+M-1：Stage-2 跨空白 SuperBPE（STAGE2_PATTERN，保换行与单数字隔离、允许跨空格合并高频短语）；
  - 256+M..vocab_size-1：特殊控制词槽，special_tokens[0] 恒为 "<|bos|>"（故 bos_id = 256 + M）。
- 推理：忠实两阶段编码 + 可选 BPE-Dropout（任意 dropout 下 100% 无损往返）。
- 训练：优先调用原生 C++17 加速内核（src/_bpe_native.cpp），自动保留 100% 逐位等价纯 Python 兜底路径。
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import random
import re
import time
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

# Stage-1 预分块正则：近似 GPT-4 切分 + 单数字独立隔离（不吞前导空格、不合并多位数，保算术进位）。
SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"       # 英语缩写
    r"| ?[^\W\d_]+"               # （可选前导空格）字母 / 汉字串
    r"|\d"                         # 独立单数字（不吞前导空格、不合并多位，保竖式算术进位）
    r"| ?[^\w\s]+"                # （可选前导空格）符号串
    r"|\s*[\r\n]+"                # 换行段
    r"|\s+(?!\S)"                 # 行尾空白
    r"|\s+"                       # 其它空白
    r"|."                          # 兜底
)
_CHUNK_RE = re.compile(SPLIT_PATTERN)

# Stage-2 SuperBPE 跨空白切段正则：保持换行与单数字绝对隔离，允许普通空格与标点跨界合并高频短语/搭配。
STAGE2_PATTERN = r"[\r\n]+|\d|[^\r\n\d]+"
_STAGE2_RE = re.compile(STAGE2_PATTERN)

_MERGE_OFFSET = 256      # 合并 token 的起始 id
_NUM_BYTES = 256

# Loop-Omni-∞ 统一规格书锁定的 23 个具名原生控制词槽（索引 0..22；其余补齐 <|ctrl_023|>..）。
NAMED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<think>",
    "</think>",
    "<vzoom>",
    "</vzoom>",
    "<azoom>",
    "</azoom>",
    "<zoom_obs>",
    "</zoom_obs>",
    "<frame_s>",
    "<frame_e>",
    "<audio_s>",
    "<audio_e>",
    "<im_start>",
    "<im_end>",
    "<plan>",
    "</plan>",
    "<tool_call>",
    "</tool_call>",
    "<tool_res>",
    "</tool_res>",
)


def default_special_tokens(num_special: int = 1) -> list[str]:
    """生成 num_special 个默认特殊控制词列表（槽 0 固定为 <|bos|>）。"""
    if num_special < 1:
        raise ValueError(f"num_special 至少为 1，收到 {num_special}")
    if num_special <= len(NAMED_SPECIAL_TOKENS):
        return list(NAMED_SPECIAL_TOKENS[:num_special])
    rest = [f"<|ctrl_{i:03d}|>" for i in range(len(NAMED_SPECIAL_TOKENS), num_special)]
    return list(NAMED_SPECIAL_TOKENS) + rest


def split_chunks(text: str) -> list[str]:
    """按 Stage-1 分块正则切分文本（保证无损：拼接结果等于原文本）。"""
    return _CHUNK_RE.findall(text)


def split_stage2_segments(text: str) -> list[str]:
    """按 Stage-2 切段正则切分文本（保证无损：换行与单数字独立隔离）。"""
    return _STAGE2_RE.findall(text)


def _train_stage_py(
    words: list[list],
    *,
    target_merges: int,
    start_id: int,
    min_count: int = 1,
    forbidden_pairs: set[tuple[int, int]] | None = None,
    progress_interval: int = 200,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> list[tuple[int, int]]:
    """纯 Python 单阶段 BPE 合并训练（与 C++ 内核逐位等价：最大频次优先，同频取字典序最小 (a, b)）。

    words: 就地更新的 [[symbols(list[int]), freq(int)], ...] 列表。
    """
    if not words or target_merges <= 0:
        return []
    min_count = max(1, int(min_count))
    forbidden = forbidden_pairs or set()

    stats: Counter[tuple[int, int]] = Counter()
    pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, (syms, freq) in enumerate(words):
        for i in range(len(syms) - 1):
            pair = (syms[i], syms[i + 1])
            if pair in forbidden:
                continue
            stats[pair] += freq
            pair_to_words[pair].add(wi)

    # 懒删除最大堆：(-count, a, b)，同频一律取字典序最小 (a, b)，与 C++ 完全一致
    heap: list[tuple[int, int, int]] = [
        (-c, pair[0], pair[1]) for pair, c in stats.items() if c >= min_count
    ]
    heapq.heapify(heap)
    heappop = heapq.heappop
    heappush = heapq.heappush

    merges: list[tuple[int, int]] = []
    last_reported = -1
    last_best_count = 0

    for _ in range(target_merges):
        best: tuple[int, int] | None = None
        best_count = 0
        while heap:
            neg_c, a, b = heappop(heap)
            c = -neg_c
            if c < min_count:
                break
            pair = (a, b)
            if stats.get(pair, 0) != c:
                continue
            best = pair
            best_count = c
            break
        if best is None:
            break

        new_id = start_id + len(merges)
        merges.append(best)
        a, b = best

        touched: set[tuple[int, int]] = set()
        for wi in list(pair_to_words.pop(best, ())):
            syms, freq = words[wi]
            new_syms: list[int] = []
            i = 0
            n = len(syms)
            while i < n:
                if i < n - 1 and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(new_id)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            if len(new_syms) == n:
                continue

            old_counter = Counter(zip(syms, syms[1:]))
            new_counter = Counter(zip(new_syms, new_syms[1:]))
            for pair, cnt in (old_counter - new_counter).items():
                if pair in forbidden:
                    continue
                old = stats.get(pair, 0)
                new = old - cnt * freq
                if new > 0:
                    stats[pair] = new
                    touched.add(pair)
                else:
                    stats.pop(pair, None)
                if pair not in new_counter:
                    s = pair_to_words.get(pair)
                    if s is not None:
                        s.discard(wi)
                        if not s:
                            del pair_to_words[pair]
            for pair, cnt in (new_counter - old_counter).items():
                if pair in forbidden:
                    continue
                new = stats.get(pair, 0) + cnt * freq
                stats[pair] = new
                touched.add(pair)
                if pair not in old_counter:
                    s = pair_to_words.get(pair)
                    if s is None:
                        pair_to_words[pair] = {wi}
                    else:
                        s.add(wi)
            words[wi][0] = new_syms

        for pair in touched:
            c = stats.get(pair, 0)
            if c >= min_count:
                heappush(heap, (-c, pair[0], pair[1]))

        done = len(merges)
        last_best_count = best_count
        if progress_cb is not None and progress_interval > 0 and (
            done % progress_interval == 0 or done == 1
        ):
            progress_cb(done, target_merges, best_count)
            last_reported = done

    if progress_cb is not None and progress_interval > 0 and len(merges) != last_reported:
        progress_cb(len(merges), target_merges, last_best_count)
    return merges


class BPETokenizer:
    """byte-level BPE / SuperBPE 分词器（兼容 v1 经典 BPE 与 v2 两阶段 SuperBPE）。"""

    def __init__(
        self,
        merges: list[tuple[int, int]],
        *,
        bos_id: int,
        pattern: str = SPLIT_PATTERN,
        source: str | None = None,
        superbpe_transition: int = 0,
        stage2_pattern: str | None = None,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.num_merges = len(self.merges)
        self.special_tokens = (
            list(special_tokens) if special_tokens is not None else ["<|bos|>"]
        )
        if not self.special_tokens:
            raise ValueError("special_tokens 至少需要 1 个（<|bos|>）")
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens 存在重复名称")
        self.num_special = len(self.special_tokens)
        self.vocab_size = _MERGE_OFFSET + self.num_merges + self.num_special
        self.bos_id = int(bos_id)
        if self.bos_id != _MERGE_OFFSET + self.num_merges:
            raise ValueError("BOS 必须位于合并表末尾（256 + merges 数）")

        self.superbpe_transition = int(superbpe_transition)
        if self.superbpe_transition < 0:
            raise ValueError(f"superbpe_transition 不能为负：{self.superbpe_transition}")
        if self.superbpe_transition > 0:
            if not (_MERGE_OFFSET <= self.superbpe_transition <= _MERGE_OFFSET + self.num_merges):
                raise ValueError(
                    f"superbpe_transition={self.superbpe_transition} 超出合并表范围 "
                    f"[{_MERGE_OFFSET}, {_MERGE_OFFSET + self.num_merges}]"
                )
            self.stage1_merges = self.superbpe_transition - _MERGE_OFFSET
            self.stage2_merges = self.num_merges - self.stage1_merges
            self.stage2_pattern: str | None = (
                stage2_pattern if stage2_pattern is not None else STAGE2_PATTERN
            )
            self._stage2_re: re.Pattern[str] | None = re.compile(self.stage2_pattern)
        else:
            self.stage1_merges = self.num_merges
            self.stage2_merges = 0
            self.stage2_pattern = stage2_pattern
            self._stage2_re = re.compile(stage2_pattern) if stage2_pattern else None

        self.is_superbpe = self.superbpe_transition > 0
        self.version = 2 if (self.is_superbpe or self.num_special > 1) else 1
        self.pattern = pattern
        self._chunk_re = re.compile(pattern)
        self.source = source

        # 重建字节表（id -> bytes）与两阶段合并优先级表
        id_bytes = [bytes([i]) for i in range(_NUM_BYTES)]
        ranks: dict[tuple[int, int], int] = {}
        ranks1: dict[tuple[int, int], int] = {}
        ranks2: dict[tuple[int, int], int] = {}
        s1 = self.stage1_merges
        for r, (a, b) in enumerate(self.merges):
            id_bytes.append(id_bytes[a] + id_bytes[b])
            pair = (a, b)
            ranks[pair] = r
            if r < s1:
                ranks1[pair] = r
            else:
                ranks2[pair] = r

        special_to_id: dict[str, int] = {}
        id_to_special: dict[int, str] = {}
        for idx, tok_name in enumerate(self.special_tokens):
            tid = self.bos_id + idx
            id_bytes.append(b"")            # 特殊控制词无字节（token_bytes 计 0.0）
            special_to_id[tok_name] = tid
            id_to_special[tid] = tok_name

        self._id_bytes = id_bytes
        self._ranks = ranks
        self._ranks1 = ranks1
        self._ranks2 = ranks2
        self.special_to_id = special_to_id
        self.id_to_special = id_to_special
        self._special_ids = set(id_to_special.keys())
        self.eos_id: int | None = special_to_id.get("<|eos|>")
        self.pad_id: int | None = special_to_id.get("<|pad|>")
        self._cache: dict[str, list[int]] = {}
        self.fingerprint = self._compute_fingerprint()

    # ------------------------------------------------------------------
    # 推理

    def encode(self, text: str, *, dropout: float = 0.0, rng=None) -> list[int]:
        """文本 -> token id 序列（不含特殊控制词；支持两阶段 SuperBPE 与 BPE-Dropout）。"""
        if dropout < 0.0 or dropout > 1.0:
            raise ValueError(f"dropout 必须在 [0.0, 1.0] 范围内，收到 {dropout}")

        rand_fn = None
        if dropout > 0.0:
            if rng is None:
                rand_fn = random.random
            elif isinstance(rng, int):
                rand_fn = random.Random(rng).random
            else:
                rand_fn = rng.random

        ids: list[int] = []
        chunk_findall = self._chunk_re.findall
        merge_fn = self._merge_symbols

        if not self.is_superbpe:
            ranks = self._ranks
            if dropout == 0.0:
                cache = self._cache
                for chunk in chunk_findall(text):
                    cached = cache.get(chunk)
                    if cached is None:
                        cached = merge_fn(list(chunk.encode("utf-8")), ranks)
                        cache[chunk] = cached
                    ids.extend(cached)
            else:
                for chunk in chunk_findall(text):
                    ids.extend(
                        merge_fn(
                            list(chunk.encode("utf-8")),
                            ranks,
                            dropout=dropout,
                            rand_fn=rand_fn,
                        )
                    )
            return ids

        # 忠实两阶段 SuperBPE 编码：
        # 1) 按 STAGE2_PATTERN 切段（保换行与单数字隔离）；
        # 2) 段内按 SPLIT_PATTERN 切块，仅执行 Stage-1 合并（rank < stage1_merges）；
        # 3) 拼回段内 id 序列后再执行 Stage-2 合并（rank >= stage1_merges）。
        assert self._stage2_re is not None
        ranks1 = self._ranks1
        ranks2 = self._ranks2
        if dropout == 0.0:
            cache = self._cache
            for seg in self._stage2_re.findall(text):
                seg_ids: list[int] = []
                for chunk in chunk_findall(seg):
                    cached = cache.get(chunk)
                    if cached is None:
                        cached = merge_fn(list(chunk.encode("utf-8")), ranks1)
                        cache[chunk] = cached
                    seg_ids.extend(cached)
                if len(seg_ids) >= 2 and ranks2:
                    seg_ids = merge_fn(seg_ids, ranks2)
                ids.extend(seg_ids)
        else:
            for seg in self._stage2_re.findall(text):
                seg_ids = []
                for chunk in chunk_findall(seg):
                    seg_ids.extend(
                        merge_fn(
                            list(chunk.encode("utf-8")),
                            ranks1,
                            dropout=dropout,
                            rand_fn=rand_fn,
                        )
                    )
                if len(seg_ids) >= 2 and ranks2:
                    seg_ids = merge_fn(seg_ids, ranks2, dropout=dropout, rand_fn=rand_fn)
                ids.extend(seg_ids)
        return ids

    def clear_cache(self) -> None:
        """清空块级编码缓存（批量编码时按段或文件调用；缓存只影响速度，不影响结果）。"""
        self._cache.clear()

    @staticmethod
    def _merge_symbols(
        syms: list[int],
        ranks: dict[tuple[int, int], int],
        *,
        dropout: float = 0.0,
        rand_fn: Callable[[], float] | None = None,
    ) -> list[int]:
        """序列内合并：按 rank 升序反复合并相邻 pair（堆 + 邻接链表，O(L log L)）。

        - dropout == 0.0：确定性，输出与逐轮全局扫描的朴素实现逐位一致，同 rank 取最左位置；
        - dropout > 0.0：按 BPE-Dropout 随机丢弃候选合并（仍保持 100% 字节无损）。
        """
        n = len(syms)
        if n < 2 or not ranks:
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
        if not heap:
            return syms
        heapq.heapify(heap)
        heappop = heapq.heappop
        heappush = heapq.heappush
        do_drop = dropout > 0.0 and rand_fn is not None
        while heap:
            r, i = heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1:
                continue
            if rget((syms[i], syms[j])) != r:
                continue
            if do_drop and rand_fn() < dropout:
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

    def decode(self, ids, *, skip_special_tokens: bool = True) -> str:
        """token id 序列 -> 文本（默认跳过特殊 token；非法字节以替换符展现）。"""
        special = self._special_ids
        id_bytes = self._id_bytes
        if skip_special_tokens:
            parts = []
            for i in ids:
                i = int(i)
                if i in special:
                    continue
                parts.append(id_bytes[i])
            return b"".join(parts).decode("utf-8", errors="replace")

        out_chunks: list[str] = []
        buf: list[bytes] = []
        id_to_special = self.id_to_special
        for i in ids:
            i = int(i)
            if i in special:
                if buf:
                    out_chunks.append(b"".join(buf).decode("utf-8", errors="replace"))
                    buf.clear()
                out_chunks.append(id_to_special[i])
            else:
                buf.append(id_bytes[i])
        if buf:
            out_chunks.append(b"".join(buf).decode("utf-8", errors="replace"))
        return "".join(out_chunks)

    def token_bytes(self) -> np.ndarray:
        """每个 token id 的 UTF-8 字节数（评估 bpb 使用；所有特殊控制词计 0.0）。"""
        return np.array([len(b) for b in self._id_bytes], dtype=np.float64)

    # ------------------------------------------------------------------
    # 存储

    def _compute_fingerprint(self) -> str:
        blob = json.dumps(self.merges, separators=(",", ":")).encode("utf-8")
        digest = hashlib.md5(blob).hexdigest()[:8]
        return f"bpe-{self.vocab_size}-{digest}"

    def save(self, dir_path) -> Path:
        """把词表原子写入目录（tokenizer.json）。"""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        if self.version == 1:
            payload: dict = {
                "version": 1,
                "vocab_size": self.vocab_size,
                "bos_id": self.bos_id,
                "pattern": self.pattern,
                "merges": [[a, b] for a, b in self.merges],
            }
        else:
            payload = {
                "version": 2,
                "vocab_size": self.vocab_size,
                "bos_id": self.bos_id,
                "pattern": self.pattern,
                "superbpe_transition": self.superbpe_transition,
                "stage2_pattern": self.stage2_pattern or STAGE2_PATTERN,
                "special_tokens": list(self.special_tokens),
                "merges": [[a, b] for a, b in self.merges],
            }
        path = dir_path / "tokenizer.json"
        tmp = dir_path / f"tokenizer.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, dir_path, *, source: str | None = None) -> "BPETokenizer":
        """从目录加载词表（兼容 version 1 经典 BPE 与 version 2 SuperBPE）。"""
        dir_path = Path(dir_path)
        path = dir_path / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"BPE 词表文件不存在: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        version = payload.get("version")
        if version not in (1, 2):
            raise ValueError(f"不支持的词表版本: {version}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        if version == 1:
            tok = cls(
                merges,
                bos_id=int(payload["bos_id"]),
                pattern=payload["pattern"],
                source=source,
            )
        else:
            tok = cls(
                merges,
                bos_id=int(payload["bos_id"]),
                pattern=payload["pattern"],
                source=source,
                superbpe_transition=int(payload.get("superbpe_transition", 0)),
                stage2_pattern=payload.get("stage2_pattern"),
                special_tokens=payload.get("special_tokens"),
            )
        if tok.vocab_size != int(payload["vocab_size"]):
            raise ValueError("词表大小与合并表不一致")
        return tok

    # ------------------------------------------------------------------
    # 训练

    @classmethod
    def train(
        cls,
        text_iter: Iterable[str],
        vocab_size: int,
        *,
        log: Callable[[str], None] | None = None,
        log_every: int = 1000,
        min_count: int = 1,
        superbpe_transition: int = 0,
        num_special: int = 1,
        special_tokens: list[str] | None = None,
        pattern: str = SPLIT_PATTERN,
        stage2_pattern: str = STAGE2_PATTERN,
        progress_cb: Callable[[dict], None] | None = None,
        use_native: bool = True,
    ) -> "BPETokenizer":
        """从文本迭代器训练 BPE / SuperBPE 词表。

        参数：
        - vocab_size：含特殊控制词在内的目标词表总大小（<= 65536）；
        - superbpe_transition：0 为经典单阶段 BPE；>0 时在 token id == superbpe_transition 处
          切入 Stage-2 跨空白 SuperBPE（如 V=65536, t=57344, num_special=256）；
        - num_special / special_tokens：词表末尾预留的原生控制词槽；
        - progress_cb：可选进度回调，接收结构化字典事件；
        - use_native：是否优先使用 C++17 原生加速 DLL（不可用或设为 False 时走逐位等价纯 Python）。
        """
        if vocab_size > 65536:
            raise ValueError("vocab_size 超过 uint16 数据分片上限（65536）")
        spec_list = (
            list(special_tokens)
            if special_tokens is not None
            else default_special_tokens(num_special)
        )
        n_special = len(spec_list)
        if n_special < 1:
            raise ValueError("special_tokens 至少需要 1 个（<|bos|>）")
        total_merges = vocab_size - _MERGE_OFFSET - n_special
        if total_merges < 1:
            raise ValueError(f"vocab_size 至少为 {_MERGE_OFFSET + n_special + 1}")

        superbpe_transition = int(superbpe_transition)
        if superbpe_transition < 0:
            raise ValueError(f"superbpe_transition 不能为负：{superbpe_transition}")
        if superbpe_transition > 0:
            if not (_MERGE_OFFSET < superbpe_transition < vocab_size - n_special):
                raise ValueError(
                    f"superbpe_transition={superbpe_transition} 必须位于 "
                    f"({_MERGE_OFFSET}, {vocab_size - n_special}) 之间"
                )
            stage1_target = superbpe_transition - _MERGE_OFFSET
            stage2_target = total_merges - stage1_target
        else:
            stage1_target = total_merges
            stage2_target = 0

        def emit(msg: str) -> None:
            if log is not None:
                log(msg)

        def emit_progress(event: dict) -> None:
            if progress_cb is not None:
                progress_cb(event)

        chunk_re = re.compile(pattern)
        s2_re = re.compile(stage2_pattern) if superbpe_transition > 0 else None

        # 探测原生 C++ 加速库
        native_mod = None
        if use_native:
            try:
                from . import _bpe_native
                if _bpe_native.is_available():
                    native_mod = _bpe_native
            except Exception:  # noqa: BLE001
                native_mod = None

        t_all = time.time()
        last_read_emit = t_all
        chars_read = 0

        # 1) 单遍读取语料并完成预分块统计（SuperBPE 同步记录紧凑 Stage-2 段索引，避免二遍读盘）
        emit_progress({
            "status": "reading",
            "stage": 0,
            "stage_label": "读取语料与预分块",
            "merges_done": 0,
            "total_merges": total_merges,
            "stage1_merges": stage1_target,
            "stage2_merges": stage2_target,
            "vocab_size": vocab_size,
            "chars_read": 0,
        })

        chunk_bytes: list[bytes] = []
        chunk_freqs: list[int] = []
        seg_chunk_ids = array("i")
        seg_chunk_offsets = array("i", [0])

        if superbpe_transition == 0:
            counts: Counter[str] = Counter()
            for text in text_iter:
                chars_read += len(text)
                counts.update(chunk_re.findall(text))
                now = time.time()
                if now - last_read_emit >= 1.0:
                    last_read_emit = now
                    emit_progress({
                        "status": "reading",
                        "stage": 0,
                        "stage_label": "读取语料与预分块",
                        "merges_done": 0,
                        "total_merges": total_merges,
                        "stage1_merges": stage1_target,
                        "stage2_merges": stage2_target,
                        "vocab_size": vocab_size,
                        "chars_read": chars_read,
                    })
            total_chunks = sum(counts.values())
            for ch, freq in counts.items():
                chunk_bytes.append(ch.encode("utf-8"))
                chunk_freqs.append(freq)
            del counts
            emit(f"分块统计完成：{total_chunks:,} 块 / {len(chunk_bytes):,} 种（实读 {chars_read:,} 字符）")
        else:
            assert s2_re is not None
            chunk_to_id: dict[str, int] = {}
            total_chunks = 0
            total_segs = 0
            chunk_findall = chunk_re.findall
            s2_findall = s2_re.findall
            for text in text_iter:
                chars_read += len(text)
                for seg in s2_findall(text):
                    chunks = chunk_findall(seg)
                    if not chunks:
                        continue
                    total_segs += 1
                    seg_cids: list[int] = []
                    for ch in chunks:
                        cid = chunk_to_id.get(ch)
                        if cid is None:
                            cid = len(chunk_bytes)
                            chunk_to_id[ch] = cid
                            chunk_bytes.append(ch.encode("utf-8"))
                            chunk_freqs.append(1)
                        else:
                            chunk_freqs[cid] += 1
                        seg_cids.append(cid)
                    total_chunks += len(seg_cids)
                    # 单字节单块段（如独立数字或单字符换行）在 Stage-2 必无 pair，跳过以省内存
                    if len(seg_cids) >= 2 or len(chunk_bytes[seg_cids[0]]) >= 2:
                        seg_chunk_ids.extend(seg_cids)
                        seg_chunk_offsets.append(len(seg_chunk_ids))
                now = time.time()
                if now - last_read_emit >= 1.0:
                    last_read_emit = now
                    emit_progress({
                        "status": "reading",
                        "stage": 0,
                        "stage_label": "读取语料与预分块",
                        "merges_done": 0,
                        "total_merges": total_merges,
                        "stage1_merges": stage1_target,
                        "stage2_merges": stage2_target,
                        "vocab_size": vocab_size,
                        "chars_read": chars_read,
                    })
            del chunk_to_id
            emit(
                f"分块统计完成：{total_chunks:,} 块 / {len(chunk_bytes):,} 种，"
                f"Stage-2 有效段 {len(seg_chunk_offsets) - 1:,}/{total_segs:,}（实读 {chars_read:,} 字符）"
            )

        engine_label = "C++17 原生加速" if native_mod is not None else "纯 Python 兜底"
        emit(f"合并引擎：{engine_label} | 目标 merges={total_merges:,}"
             + (f"（Stage-1={stage1_target:,} + Stage-2={stage2_target:,}）"
                if superbpe_transition > 0 else ""))

        # 2) Stage-1 词内 BPE 合并
        s1_label = "阶段 1 · 词内合并" if superbpe_transition > 0 else "词内 BPE 合并"
        t_s1 = time.time()
        last_s1_log = t_s1
        last_s1_prog = 0.0
        s1_interval = max(1, min(200, log_every))

        def on_s1_progress(done: int, target: int, best_c: int) -> None:
            nonlocal last_s1_log, last_s1_prog
            now = time.time()
            if log is not None and (done == 1 or done % log_every == 0 or done == target):
                emit(
                    f"[Stage-1] 合并 {done:,}/{target:,}（best={best_c:,}，"
                    f"累计 {now - t_s1:.1f}s，本段 {now - last_s1_log:.1f}s）"
                )
                last_s1_log = now
            if progress_cb is not None and (
                now - last_s1_prog >= 1.0 or done == 1 or done == target
            ):
                last_s1_prog = now
                dt = max(now - t_s1, 1e-6)
                rate = done / dt
                rem = (total_merges - done) / rate if rate > 0 else None
                emit_progress({
                    "status": "stage1",
                    "stage": 1,
                    "stage_label": s1_label,
                    "merges_done": done,
                    "total_merges": total_merges,
                    "stage1_merges": stage1_target,
                    "stage2_merges": stage2_target,
                    "vocab_size": vocab_size,
                    "chars_read": chars_read,
                    "merges_per_sec": round(rate, 2),
                    "eta_s": round(rem, 1) if rem is not None else None,
                })

        emit_progress({
            "status": "stage1",
            "stage": 1,
            "stage_label": s1_label,
            "merges_done": 0,
            "total_merges": total_merges,
            "stage1_merges": stage1_target,
            "stage2_merges": stage2_target,
            "vocab_size": vocab_size,
            "chars_read": chars_read,
            "merges_per_sec": 0.0,
            "eta_s": None,
        })

        final_s1_tokens_np = None
        final_s1_offsets_np = None
        words_py: list[list] | None = None

        if native_mod is not None and chunk_bytes:
            raw_blob = b"".join(chunk_bytes)
            in_tokens = np.frombuffer(raw_blob, dtype=np.uint8).astype(np.int32)
            lens = np.fromiter(
                (len(b) for b in chunk_bytes), dtype=np.int32, count=len(chunk_bytes)
            )
            in_offsets = np.empty(len(chunk_bytes) + 1, dtype=np.int32)
            in_offsets[0] = 0
            np.cumsum(lens, out=in_offsets[1:])
            in_freqs = np.asarray(chunk_freqs, dtype=np.uint32)
            del raw_blob, lens, chunk_bytes, chunk_freqs

            stage1_merges, final_s1_tokens_np, final_s1_offsets_np = native_mod.train_stage(
                in_tokens,
                in_offsets,
                in_freqs,
                target_merges=stage1_target,
                start_id=_MERGE_OFFSET,
                min_count=min_count,
                return_final=(superbpe_transition > 0),
                progress_interval=s1_interval,
                progress_cb=on_s1_progress,
            )
            del in_tokens, in_offsets, in_freqs
        else:
            words_py = [[list(b), f] for b, f in zip(chunk_bytes, chunk_freqs)]
            del chunk_bytes, chunk_freqs
            stage1_merges = _train_stage_py(
                words_py,
                target_merges=stage1_target,
                start_id=_MERGE_OFFSET,
                min_count=min_count,
                progress_interval=s1_interval,
                progress_cb=on_s1_progress,
            )

        actual_s1 = len(stage1_merges)
        if actual_s1 < stage1_target:
            emit(f"[Stage-1] 频次触及下限 {min_count}，提前结束（实学 {actual_s1:,}/{stage1_target:,} 个合并）")
        else:
            emit(f"[Stage-1] 完成：{actual_s1:,} 个合并，耗时 {time.time() - t_s1:.1f}s")

        # 3) Stage-2 跨空白 SuperBPE 合并（仅 superbpe_transition > 0）
        stage2_merges: list[tuple[int, int]] = []
        actual_transition = 0
        if superbpe_transition > 0:
            actual_transition = _MERGE_OFFSET + actual_s1
            eff_s2_target = total_merges - actual_s1
            t_s2 = time.time()
            last_s2_log = t_s2
            last_s2_prog = 0.0
            s2_interval = max(1, min(100, log_every))
            s2_log_every = min(500, log_every)

            def on_s2_progress(done: int, target: int, best_c: int) -> None:
                nonlocal last_s2_log, last_s2_prog
                now = time.time()
                cum_done = actual_s1 + done
                if log is not None and (done == 1 or done % s2_log_every == 0 or done == target):
                    emit(
                        f"[Stage-2] 合并 {done:,}/{target:,}（总 {cum_done:,}/{total_merges:,}，"
                        f"best={best_c:,}，累计 {now - t_s2:.1f}s，本段 {now - last_s2_log:.1f}s）"
                    )
                    last_s2_log = now
                if progress_cb is not None and (
                    now - last_s2_prog >= 1.0 or done == 1 or done == target
                ):
                    last_s2_prog = now
                    dt = max(now - t_s2, 1e-6)
                    rate = done / dt
                    rem = (target - done) / rate if rate > 0 else None
                    emit_progress({
                        "status": "stage2",
                        "stage": 2,
                        "stage_label": "阶段 2 · 跨词 SuperBPE",
                        "merges_done": cum_done,
                        "total_merges": total_merges,
                        "stage1_merges": actual_s1,
                        "stage2_merges": eff_s2_target,
                        "vocab_size": vocab_size,
                        "chars_read": chars_read,
                        "merges_per_sec": round(rate, 2),
                        "eta_s": round(rem, 1) if rem is not None else None,
                    })

            emit_progress({
                "status": "stage2",
                "stage": 2,
                "stage_label": "阶段 2 · 跨词 SuperBPE",
                "merges_done": actual_s1,
                "total_merges": total_merges,
                "stage1_merges": actual_s1,
                "stage2_merges": eff_s2_target,
                "vocab_size": vocab_size,
                "chars_read": chars_read,
                "merges_per_sec": 0.0,
                "eta_s": None,
            })

            if eff_s2_target > 0 and len(seg_chunk_offsets) > 1:
                if native_mod is not None and final_s1_tokens_np is not None and final_s1_offsets_np is not None:
                    seg_ids_np = (
                        np.frombuffer(seg_chunk_ids, dtype=np.int32)
                        if seg_chunk_ids.itemsize == 4
                        else np.asarray(seg_chunk_ids, dtype=np.int32)
                    )
                    seg_offs_np = (
                        np.frombuffer(seg_chunk_offsets, dtype=np.int32)
                        if seg_chunk_offsets.itemsize == 4
                        else np.asarray(seg_chunk_offsets, dtype=np.int32)
                    )
                    stage2_merges = native_mod.train_stage2_from_chunks(
                        seg_ids_np,
                        seg_offs_np,
                        final_s1_tokens_np,
                        final_s1_offsets_np,
                        target_merges=eff_s2_target,
                        start_id=actual_transition,
                        min_count=min_count,
                        forbidden_pairs=stage1_merges,
                        progress_interval=s2_interval,
                        progress_cb=on_s2_progress,
                    )
                else:
                    assert words_py is not None
                    chunk_final = [w[0] for w in words_py]
                    del words_py
                    seg_counts: Counter[tuple[int, ...]] = Counter()
                    n_segs = len(seg_chunk_offsets) - 1
                    for si in range(n_segs):
                        s = seg_chunk_offsets[si]
                        e = seg_chunk_offsets[si + 1]
                        seq: list[int] = []
                        for idx in range(s, e):
                            seq.extend(chunk_final[seg_chunk_ids[idx]])
                        if len(seq) >= 2:
                            seg_counts[tuple(seq)] += 1
                    s2_words = [[list(seq), freq] for seq, freq in seg_counts.items()]
                    del seg_counts, chunk_final
                    stage2_merges = _train_stage_py(
                        s2_words,
                        target_merges=eff_s2_target,
                        start_id=actual_transition,
                        min_count=min_count,
                        forbidden_pairs=set(stage1_merges),
                        progress_interval=s2_interval,
                        progress_cb=on_s2_progress,
                    )

            actual_s2 = len(stage2_merges)
            if actual_s2 < eff_s2_target:
                emit(f"[Stage-2] 频次触及下限 {min_count}，提前结束（实学 {actual_s2:,}/{eff_s2_target:,} 个合并）")
            else:
                emit(f"[Stage-2] 完成：{actual_s2:,} 个跨词合并，耗时 {time.time() - t_s2:.1f}s")

        merges = stage1_merges + stage2_merges
        bos_id = _MERGE_OFFSET + len(merges)
        return cls(
            merges,
            bos_id=bos_id,
            pattern=pattern,
            superbpe_transition=actual_transition,
            stage2_pattern=(stage2_pattern if actual_transition > 0 else None),
            special_tokens=spec_list,
        )
