# -*- coding: utf-8 -*-
"""为 Loop-Omni-∞ 50M 本地代理构建四域均衡 SuperBPE-64k 编码语料包。

严格遵循 docs/loop_omni_infinity_master_spec.md §5.1.1 规约：
1. 文件级 Schema 预检：启动前仅读 .parquet Arrow Schema，剔除无正文列的纯元数据分片，
   记录 skipped_metadata_files，避免空文件占位耗尽子桶；
2. 纯机械退化文本过滤：最小长度（散文 64 字符 / 代码与数学 32 字符）、\ufffd/控制符 >5%、
   连续相同非空行 >=20 次、64 字符滑动块去重率 <0.25、或 minified 单行超长代码（>4000 字符无换行），
   统计进 filtered_low_entropy_docs；
3. 阶段化超长文档自然边界切块 split_long_doc_natural：50M 默认 max_doc_chars=12000、
   max_chunk_tokens=4096、max_chunks_per_doc=8；在 [0.65*max_doc_chars, max_doc_chars] 内
   逆向优先 "\n\n" → 代码顶层声明/换行 → 句末标点 → 硬切，尾段 <128 字符并回前段（宽容 +256）；
4. 256 槽蓄水池 + 文档级实时缺口加权随机交错写入：废除桶级大块写，采用 PCG64(seed + shard_id)
   与平滑常数 L_bar=1024 实时按域/子桶正缺口加权随机抽样，严格写入 [BOS] + ids (uint16)，
   单子桶耗尽仅同域重归一、整域耗尽立即报错停工；
5. mix_manifest.json 五道强制校验门禁（与 src.dataset.compute_val_cut 同源切点）：
   全局域占比、尾部 val_split、精确 eval_window（默认 262,144 tok，并验 131,072 窗）、
   全域 32k 训练窗均匀度与单篇上限、去污清账与文档长度分位数；任一门禁不通过直接非零退出。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_io import DEFAULT_TEXT_FIELDS, iter_corpus_files, iter_texts_from_file  # noqa: E402
from src.evaluate import EVAL_BATCH_ROWS  # noqa: E402
from src.tok_encode import CHUNK_TOKENS, HDR_ROOM, _patch_npy_header  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_RAW_ROOT = Path(r"F:\数据集\loop_omni_corpus\raw")
DEFAULT_TOKENIZER = PROJECT_ROOT / "assets" / "tokenizer" / "superbpe-64k"

# 四域配比与内部子桶权重
DOMAIN_SPEC: dict[str, dict[str, object]] = {
    "zh": {
        "ratio": 0.40,
        "buckets": {
            "zh_ultrafineweb": 0.24,
            "zh_finepdfs": 0.20,
            "zh_fineweb_edu_v21_45": 0.14,
            "zh_fineweb_edu_v21_34": 0.12,
            "zh_industry2": 0.12,
            "zh_fineweb2": 0.08,
            "zh_mnbvc": 0.06,
            "zh_wikipedia": 0.04,
        },
    },
    "en": {
        "ratio": 0.30,
        "buckets": {
            "en_common_pile": 0.45,
            "en_finepdfs": 0.30,
            "en_ultrafineweb": 0.25,
        },
    },
    "code": {
        "ratio": 0.18,
        "buckets": {
            "code_starcoder_core": 0.72,
            "code_starcoder_js": 0.14,
            "code_starcoder_md": 0.14,
        },
    },
    "math": {
        "ratio": 0.12,
        "buckets": {
            "math_finemath4": 0.38,
            "math_megamath": 0.62,
        },
    },
}

# 过滤与切块常量
MIN_DOC_CHARS_PROSE = 64
MIN_DOC_CHARS_CODE_MATH = 32
MAX_SINGLE_LINE_CHARS = 4000
MAX_CTRL_RATIO = 0.05
MAX_CONSECUTIVE_IDENTICAL_LINES = 20
SLIDING_DEDUP_WINDOW = 64
MIN_SLIDING_DEDUP_RATIO = 0.25

DEFAULT_MAX_DOC_CHARS = 12_000
DEFAULT_MAX_CHUNK_TOKENS = 4_096
DEFAULT_MAX_CHUNKS_PER_DOC = 8
DEFAULT_RESERVOIR_SIZE = 256
DEFAULT_L_BAR = 1024.0
DEFAULT_SEED = 42
DEFAULT_MIN_TAIL_CHARS = 128
DEFAULT_TAIL_SLACK_CHARS = 256

# 五道门禁阈值
GATE1_GLOBAL_MAX_DIFF = 0.015
GATE2_VAL_SPLIT_MAX_DIFF = 0.025
GATE3_EVAL_WIN_MAX_DIFF = 0.04
GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET = 0.50
GATE4_32K_MIN_ALL_DOMAINS_FRAC = 0.95
GATE4_32K_MAX_SPIKE_OVER_TARGET = 0.25

# \ufffd 与非打印控制字符（保留 \n \r \t）
_BAD_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd]")
_CODE_SPLIT_MARKERS: tuple[str, ...] = (
    "\ndef ",
    "\nclass ",
    "\nfunction ",
    "\nfn ",
    "\nstruct ",
)
_SENTENCE_END_ZH = frozenset("。！？")
_SENTENCE_END_EN = frozenset(".!?")
_SENTENCE_TRAIL_CLOSERS = frozenset("\"'”’」】)]}")

_WORKER_TOK = None
_WORKER_TOK_KEY = None


def _get_worker_tokenizer(tok_kind: str, tok_dir: str | None):
    global _WORKER_TOK, _WORKER_TOK_KEY
    key = (tok_kind, tok_dir)
    if _WORKER_TOK is None or _WORKER_TOK_KEY != key:
        _WORKER_TOK = load_tokenizer(tok_kind, tok_dir)
        _WORKER_TOK_KEY = key
    return _WORKER_TOK


# ---------------------------------------------------------------------------
# 1. 文件级 Schema 预检
# ---------------------------------------------------------------------------

def _parquet_has_text_column(
    path: Path,
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS,
) -> bool:
    """只读 Parquet Arrow Schema 头部，判断是否存在正文列。"""
    import pyarrow.parquet as pq

    try:
        schema = pq.read_schema(path)
    except Exception:
        return False
    names = set(schema.names)
    return any(col in names for col in text_fields)


def prefilter_bucket_files(
    raw_root: Path,
    domain_spec: dict[str, dict[str, object]] | None = None,
    text_fields: tuple[str, ...] = DEFAULT_TEXT_FIELDS,
    max_workers: int = 8,
) -> tuple[dict[str, list[str]], list[str]]:
    """扫描各子桶语料文件，对 .parquet 仅读 Arrow Schema 剔除纯元数据分片。

    返回 (bucket_files, skipped_metadata_files)。
    """
    if domain_spec is None:
        domain_spec = DOMAIN_SPEC
    raw_root = Path(raw_root)
    raw_bucket_paths: dict[str, list[Path]] = {}
    parquet_paths: list[Path] = []

    for spec in domain_spec.values():
        buckets = spec["buckets"]  # type: ignore[index]
        for b in buckets:  # type: ignore[union-attr]
            b_dir = raw_root / b
            files = iter_corpus_files(b_dir, recursive=True) if b_dir.is_dir() else []
            raw_bucket_paths[b] = files
            for p in files:
                if p.name.lower().endswith(".parquet"):
                    parquet_paths.append(p)

    parquet_valid: dict[Path, bool] = {}
    if parquet_paths:
        if len(parquet_paths) >= 16 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(parquet_paths))) as ex:
                fut_map = {
                    ex.submit(_parquet_has_text_column, p, text_fields): p
                    for p in parquet_paths
                }
                for fut in as_completed(fut_map):
                    parquet_valid[fut_map[fut]] = bool(fut.result())
        else:
            for p in parquet_paths:
                parquet_valid[p] = _parquet_has_text_column(p, text_fields)

    bucket_files: dict[str, list[str]] = {}
    skipped_metadata_files: list[str] = []
    for b, paths in raw_bucket_paths.items():
        kept: list[str] = []
        for p in paths:
            if p.name.lower().endswith(".parquet") and not parquet_valid.get(p, False):
                try:
                    rel = p.relative_to(raw_root).as_posix()
                except ValueError:
                    rel = p.as_posix()
                skipped_metadata_files.append(rel)
            else:
                kept.append(str(p))
        bucket_files[b] = kept

    skipped_metadata_files.sort()
    return bucket_files, skipped_metadata_files


# ---------------------------------------------------------------------------
# 2. 纯机械退化文本过滤
# ---------------------------------------------------------------------------

def _min_doc_chars_for_domain(domain: str) -> int:
    return MIN_DOC_CHARS_CODE_MATH if domain in ("code", "math") else MIN_DOC_CHARS_PROSE


def _sliding_dedup_below(
    text: str,
    win: int = SLIDING_DEDUP_WINDOW,
    min_ratio: float = MIN_SLIDING_DEDUP_RATIO,
) -> bool:
    """精确 64 字符滑动块去重率检查（单调早停，零近似误差）。"""
    n = len(text)
    if n < win + 4:
        return False
    total = n - win + 1
    needed = min_ratio * total
    seen: set[str] = set()
    batch = 512
    for start in range(0, total, batch):
        end = min(total, start + batch)
        seen.update(text[i : i + win] for i in range(start, end))
        if len(seen) >= needed:
            return False
    return (len(seen) / total) < min_ratio


def is_degenerate_text(text: str, domain: str = "en") -> str | None:
    """纯机械退化文本过滤。通过返回 None，命中返回原因标识。

    规则（严格遵循 §5.1.1 第 2 条）：
    - 最小长度：散文 64 字符、代码/数学 32 字符；
    - minified 单行超长文本：无换行且 > 4000 字符（代码域亦拦截平均行长 > 4000）；
    - \\ufffd 与非打印控制符占比 > 5%；
    - 连续相同非空行 >= 20 次；
    - 64 字符滑动块去重率 < 0.25。
    """
    if not text:
        return "too_short"
    min_chars = _min_doc_chars_for_domain(domain)
    if len(text.strip()) < min_chars:
        return "too_short"

    n = len(text)
    nl_count = text.count("\n")
    if nl_count == 0 and n > MAX_SINGLE_LINE_CHARS:
        return "minified_single_line"
    if domain == "code" and n > MAX_SINGLE_LINE_CHARS and (n / (nl_count + 1)) > MAX_SINGLE_LINE_CHARS:
        return "minified_single_line"

    bad_count = len(_BAD_CTRL_RE.findall(text))
    if (bad_count / n) > MAX_CTRL_RATIO:
        return "control_corrupt"

    prev_line: str | None = None
    run_len = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == prev_line:
            run_len += 1
            if run_len >= MAX_CONSECUTIVE_IDENTICAL_LINES:
                return "repeated_lines"
        else:
            prev_line = line
            run_len = 1

    if _sliding_dedup_below(text, win=SLIDING_DEDUP_WINDOW, min_ratio=MIN_SLIDING_DEDUP_RATIO):
        return "low_entropy_64"

    return None


# ---------------------------------------------------------------------------
# 3. 阶段化超长文档自然边界切块
# ---------------------------------------------------------------------------

def _find_sentence_break(text: str, search_lo: int, search_hi: int) -> int:
    """在 [search_lo, search_hi) 逆向查找句末标点位置，返回切分结束下标（含标点），未找到返回 -1。"""
    n = len(text)
    fallback = -1
    for i in range(search_hi - 1, search_lo - 1, -1):
        ch = text[i]
        if ch in _SENTENCE_END_ZH:
            return i + 1
        if ch in _SENTENCE_END_EN:
            if (
                i + 1 >= n
                or text[i + 1].isspace()
                or text[i + 1] in _SENTENCE_TRAIL_CLOSERS
            ):
                return i + 1
            if fallback == -1:
                fallback = i + 1
    return fallback


def split_long_doc_natural(
    text: str,
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
    max_chunks: int | None = None,
    min_tail_chars: int = DEFAULT_MIN_TAIL_CHARS,
    tail_slack_chars: int = DEFAULT_TAIL_SLACK_CHARS,
) -> list[str]:
    """按自然边界切分超长文档。

    在 [0.65 * max_doc_chars, max_doc_chars] 搜索窗内逆向按优先级查找断口：
      1) "\\n\\n"（段落/章节）
      2) 代码顶层声明 ("\\ndef ", "\\nclass ", "\\nfunction ", "\\nfn ", "\\nstruct ")，其次 "\\n"
      3) 句末标点 ("。！？.!?")
      4) 硬切
    尾段 < min_tail_chars (128) 且并回后不超过 max_doc_chars + tail_slack_chars (256) 时并回前段。
    """
    if not text or not text.strip():
        return []
    if max_doc_chars <= 0:
        raise ValueError(f"max_doc_chars 必须 > 0，收到 {max_doc_chars}")
    n = len(text)
    if n <= max_doc_chars:
        return [text]

    lo_delta = max(1, int(0.65 * max_doc_chars))
    hi_delta = int(max_doc_chars)
    chunk_limit = max_chunks if (max_chunks is not None and max_chunks > 0) else None

    spans: list[tuple[int, int]] = []
    pos = 0

    while pos < n:
        rem = n - pos
        if rem <= hi_delta:
            tail = text[pos:n]
            if not tail.strip():
                break
            if (
                spans
                and len(tail) < min_tail_chars
                and (n - spans[-1][0]) <= (hi_delta + tail_slack_chars)
            ):
                spans[-1] = (spans[-1][0], n)
            else:
                spans.append((pos, n))
            break

        search_lo = pos + lo_delta
        search_hi = pos + hi_delta

        chunk_end = -1
        next_pos = -1

        # ① 段落 / 章节 "\n\n"
        idx = text.rfind("\n\n", search_lo, min(n, search_hi + 2))
        if idx != -1:
            chunk_end = idx
            next_pos = idx + 2
            while next_pos < n and text[next_pos] == "\n":
                next_pos += 1
        else:
            # ②a 代码顶层声明
            best_code = -1
            for marker in _CODE_SPLIT_MARKERS:
                m_idx = text.rfind(marker, search_lo, min(n, search_hi + len(marker)))
                if m_idx > best_code:
                    best_code = m_idx
            if best_code != -1:
                chunk_end = best_code
                next_pos = best_code + 1  # 下一段从 def/class/function/fn/struct 开头
            else:
                # ②b 普通换行 "\n"
                nl_idx = text.rfind("\n", search_lo, min(n, search_hi + 1))
                if nl_idx != -1:
                    chunk_end = nl_idx
                    next_pos = nl_idx + 1
                else:
                    # ③ 句末标点
                    sent_end = _find_sentence_break(text, search_lo, search_hi)
                    if sent_end != -1:
                        chunk_end = sent_end
                        next_pos = sent_end
                        while next_pos < n and text[next_pos] in (" ", "\t"):
                            next_pos += 1
                    else:
                        # ④ 硬切
                        chunk_end = search_hi
                        next_pos = search_hi

        spans.append((pos, chunk_end))
        pos = next_pos

        if chunk_limit is not None and len(spans) >= chunk_limit:
            # 若刚好只剩一个极短尾段且在宽容度内，并回最后一段，避免截断句尾
            if (
                0 < (n - pos) < min_tail_chars
                and text[pos:n].strip()
                and (n - spans[-1][0]) <= (hi_delta + tail_slack_chars)
            ):
                spans[-1] = (spans[-1][0], n)
            break

    return [text[s:e] for s, e in spans if text[s:e].strip()]


# ---------------------------------------------------------------------------
# 4. 分片文档流、256 槽蓄水池与文档级实时缺口交错写入
# ---------------------------------------------------------------------------

def _iter_bucket_chunks_for_shard(
    files: list[str],
    shard_id: int,
    num_shards: int,
    domain: str,
    max_doc_chars: int,
    max_chunks_per_doc: int,
    filter_counts: dict[str, int],
):
    """为指定分片产出不重叠、已去污且自然切块的文档流。"""
    if not files:
        return
    if len(files) >= num_shards:
        assigned = [files[i] for i in range(shard_id, len(files), num_shards)]
        step = max(1, len(assigned) // 7)
        ordered = []
        used = set()
        for start in range(step):
            for idx in range(start, len(assigned), step):
                if idx not in used:
                    used.add(idx)
                    ordered.append(assigned[idx])
        mod = 1
        rem = 0
    else:
        ordered = [files[shard_id % len(files)]]
        peers = [s for s in range(num_shards) if (s % len(files)) == (shard_id % len(files))]
        mod = max(1, len(peers))
        rem = peers.index(shard_id) if shard_id in peers else 0

    min_chars = _min_doc_chars_for_domain(domain)
    chunk_limit = max_chunks_per_doc if max_chunks_per_doc > 0 else None
    # 长文预截断上限（保证足够切满 max_chunks_per_doc 段含自然边界余量，避免对数 MB 巨文做无效全量拷贝）
    raw_scan_cap = (
        (max_chunks_per_doc + 2) * max_doc_chars
        if max_chunks_per_doc > 0
        else None
    )

    for fp in ordered:
        try:
            for d_idx, text in enumerate(iter_texts_from_file(Path(fp))):
                if mod > 1 and (d_idx % mod) != rem:
                    continue
                if not text:
                    continue
                # 快速初筛：长度下限与 minified 单行（全长统计换行数，C 级速度）
                if len(text.strip()) < min_chars:
                    filter_counts["too_short"] = filter_counts.get("too_short", 0) + 1
                    continue
                n_raw = len(text)
                nl_raw = text.count("\n")
                if nl_raw == 0 and n_raw > MAX_SINGLE_LINE_CHARS:
                    filter_counts["minified_single_line"] = (
                        filter_counts.get("minified_single_line", 0) + 1
                    )
                    continue
                if (
                    domain == "code"
                    and n_raw > MAX_SINGLE_LINE_CHARS
                    and (n_raw / (nl_raw + 1)) > MAX_SINGLE_LINE_CHARS
                ):
                    filter_counts["minified_single_line"] = (
                        filter_counts.get("minified_single_line", 0) + 1
                    )
                    continue

                if n_raw <= max_doc_chars:
                    reason = is_degenerate_text(text, domain)
                    if reason is not None:
                        filter_counts[reason] = filter_counts.get(reason, 0) + 1
                        continue
                    yield text
                else:
                    work = text[:raw_scan_cap] if (raw_scan_cap and n_raw > raw_scan_cap) else text
                    # 切块前先对前段（至少 2 倍块长 / 16k 字符）做整篇退化预检，避免切块打散跨边界重复垃圾
                    pre_check_cap = max(max_doc_chars * 2, 16_384)
                    pre_reason = is_degenerate_text(work[:pre_check_cap], domain)
                    if pre_reason is not None:
                        filter_counts[pre_reason] = filter_counts.get(pre_reason, 0) + 1
                        continue
                    chunks = split_long_doc_natural(
                        work,
                        max_doc_chars=max_doc_chars,
                        max_chunks=chunk_limit,
                    )
                    for chunk in chunks:
                        reason = is_degenerate_text(chunk, domain)
                        if reason is not None:
                            filter_counts[reason] = filter_counts.get(reason, 0) + 1
                            continue
                        yield chunk
        except ValueError:
            # 兜底跳过无法识别文本列的文件
            continue


class BucketReservoir:
    """容量可配（默认 256 槽）的子桶本地蓄水池，将同一长文档切出的多段充分打散。"""

    def __init__(self, iterator, capacity: int = DEFAULT_RESERVOIR_SIZE) -> None:
        self._it = iterator
        self._capacity = max(1, int(capacity))
        self._buf: list[str] = []
        self._src_exhausted = False

    def _fill(self) -> None:
        while not self._src_exhausted and len(self._buf) < self._capacity:
            try:
                self._buf.append(next(self._it))
            except StopIteration:
                self._src_exhausted = True
                break

    def pop_random(self, rng: np.random.Generator) -> str | None:
        """从蓄水池随机弹出 1 篇切块并原地补槽；彻底耗尽返回 None。"""
        if not self._src_exhausted and len(self._buf) < self._capacity:
            self._fill()
        if not self._buf:
            return None
        idx = int(rng.integers(0, len(self._buf)))
        item = self._buf[idx]
        if not self._src_exhausted:
            try:
                self._buf[idx] = next(self._it)
            except StopIteration:
                self._src_exhausted = True
                self._buf[idx] = self._buf[-1]
                self._buf.pop()
        else:
            self._buf[idx] = self._buf[-1]
            self._buf.pop()
        return item


def _weighted_choice(
    rng: np.random.Generator,
    items: list[str],
    weights: list[float],
) -> str:
    if len(items) == 1:
        return items[0]
    total = float(sum(weights))
    if total <= 0.0 or not np.isfinite(total):
        return items[int(rng.integers(0, len(items)))]
    threshold = float(rng.random()) * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += float(w)
        if threshold < acc:
            return item
    return items[-1]


def _build_one_shard(
    shard_id: int,
    num_shards: int,
    shard_tokens: int,
    bucket_files: dict[str, list[str]],
    out_path_str: str,
    tok_kind: str,
    tok_dir: str | None,
    overwrite: bool,
    domain_spec: dict[str, dict[str, object]],
    seed: int,
    max_doc_chars: int,
    max_chunk_tokens: int,
    max_chunks_per_doc: int,
    reservoir_size: int,
    l_bar: float,
) -> dict:
    t0 = time.perf_counter()
    out_path = Path(out_path_str)
    if out_path.exists() and not overwrite:
        arr = np.load(out_path, mmap_mode="r")
        return {
            "shard": shard_id,
            "file": out_path.name,
            "skipped": True,
            "tokens": int(len(arr)),
            "docs": 0,
            "by_domain": {},
            "by_bucket": {},
            "filtered_by_reason": {},
            "doc_lens": np.zeros(0, dtype=np.int32),
            "doc_doms": np.zeros(0, dtype=np.uint8),
            "dt_s": time.perf_counter() - t0,
        }

    tok = _get_worker_tokenizer(tok_kind, tok_dir)
    bos_id = int(tok.bos_id)
    if max_chunk_tokens < 2:
        raise ValueError(f"max_chunk_tokens 必须 >= 2（含 BOS），收到 {max_chunk_tokens}")
    max_body_tokens = max_chunk_tokens - 1

    rng = np.random.Generator(np.random.PCG64(int(seed) + int(shard_id)))
    filter_counts: dict[str, int] = {}

    dom_names = list(domain_spec.keys())
    dom_to_id = {d: i for i, d in enumerate(dom_names)}
    raw_ratio_sum = sum(float(domain_spec[d]["ratio"]) for d in dom_names)
    if raw_ratio_sum <= 0.0:
        raise ValueError("DOMAIN_SPEC 总配比必须 > 0")
    dom_ratios = {d: float(domain_spec[d]["ratio"]) / raw_ratio_sum for d in dom_names}

    active_buckets: dict[str, dict[str, float]] = {}
    reservoirs: dict[str, BucketReservoir] = {}
    bucket_done: dict[str, int] = {}
    domain_done: dict[str, int] = {d: 0 for d in dom_names}

    for dom in dom_names:
        spec_buckets = dict(domain_spec[dom]["buckets"])  # type: ignore[arg-type]
        avail = {b: float(w) for b, w in spec_buckets.items() if bucket_files.get(b)}
        if not avail or sum(avail.values()) <= 0.0:
            raise RuntimeError(f"shard {shard_id}: 域 {dom!r} 下没有任何可用语料文件")
        active_buckets[dom] = avail
        for b in avail:
            bucket_done[b] = 0
            it = _iter_bucket_chunks_for_shard(
                bucket_files[b],
                shard_id=shard_id,
                num_shards=num_shards,
                domain=dom,
                max_doc_chars=max_doc_chars,
                max_chunks_per_doc=max_chunks_per_doc,
                filter_counts=filter_counts,
            )
            reservoirs[b] = BucketReservoir(it, capacity=reservoir_size)

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    write_buf: list[int] = []
    flushed_tokens = 0
    total_tokens = 0
    total_docs = 0
    doc_lens: list[int] = []
    doc_doms: list[int] = []

    def flush_buf(fh) -> None:
        nonlocal write_buf, flushed_tokens
        if write_buf:
            fh.write(np.array(write_buf, dtype=np.uint16).tobytes())
            flushed_tokens += len(write_buf)
            write_buf = []

    try:
        with open(tmp_path, "wb") as fh:
            fh.write(b" " * HDR_ROOM)

            while total_tokens < shard_tokens:
                # 1. 计算活跃域实时缺口 Δ_d = p_d * (T_cur + L_bar) - T_dom[d]
                pos_doms: list[str] = []
                pos_weights: list[float] = []
                for d in dom_names:
                    deficit = dom_ratios[d] * (total_tokens + l_bar) - domain_done[d]
                    if deficit > 0.0:
                        pos_doms.append(d)
                        pos_weights.append(deficit)
                if not pos_doms:
                    pos_doms = dom_names
                    pos_weights = [dom_ratios[d] for d in dom_names]

                dom = _weighted_choice(rng, pos_doms, pos_weights)
                dom_id = dom_to_id[dom]

                # 2. 在选定域内按同构子桶缺口抽子桶并从 256 槽蓄水池弹出切块
                wrote_doc = False
                while active_buckets[dom]:
                    b_map = active_buckets[dom]
                    w_sum = sum(b_map.values())
                    b_names = list(b_map.keys())
                    # 同域活跃子桶实时 token 和（子桶耗尽重归一后保持 L_bar 紧度）
                    dom_active_tok = sum(bucket_done[b] for b in b_names)
                    b_pos: list[str] = []
                    b_weights: list[float] = []
                    for b in b_names:
                        p_bd = b_map[b] / w_sum
                        b_def = p_bd * (dom_active_tok + l_bar) - bucket_done[b]
                        if b_def > 0.0:
                            b_pos.append(b)
                            b_weights.append(b_def)
                    if not b_pos:
                        b_pos = b_names
                        b_weights = [b_map[b] / w_sum for b in b_names]

                    bkt = _weighted_choice(rng, b_pos, b_weights)
                    chunk = reservoirs[bkt].pop_random(rng)
                    if chunk is None:
                        # 子桶耗尽：仅从同域活跃集合中剔除，余量在同域自动重归一
                        del active_buckets[dom][bkt]
                        continue

                    ids = tok.encode(chunk)
                    if not ids:
                        continue
                    # 防止异常词表或脏输入把 bos_id 编进正文破坏 doc_index 边界
                    if bos_id in ids:
                        ids = [t for t in ids if t != bos_id]
                        if not ids:
                            continue
                    if len(ids) > max_body_tokens:
                        ids = ids[:max_body_tokens]

                    write_buf.append(bos_id)
                    write_buf.extend(ids)
                    n_add = 1 + len(ids)

                    total_tokens += n_add
                    domain_done[dom] += n_add
                    bucket_done[bkt] += n_add
                    total_docs += 1
                    doc_lens.append(n_add)
                    doc_doms.append(dom_id)
                    wrote_doc = True

                    if len(write_buf) >= CHUNK_TOKENS:
                        flush_buf(fh)
                    if (total_docs & 2047) == 0 and hasattr(tok, "clear_cache"):
                        tok.clear_cache()
                    break

                if not wrote_doc:
                    raise RuntimeError(
                        f"shard {shard_id}: 域 {dom!r} 下全部子桶已耗尽"
                        f"（已写 {total_tokens:,}/{shard_tokens:,} tokens），"
                        "禁止静默借用他域改变配比"
                    )

            flush_buf(fh)

        if flushed_tokens != total_tokens:
            raise RuntimeError(
                f"shard {shard_id}: 落盘 token 数不一致 ({flushed_tokens} != {total_tokens})"
            )

        _patch_npy_header(tmp_path, total_tokens)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        if hasattr(tok, "clear_cache"):
            tok.clear_cache()

    return {
        "shard": shard_id,
        "file": out_path.name,
        "skipped": False,
        "tokens": int(total_tokens),
        "docs": int(total_docs),
        "by_domain": domain_done,
        "by_bucket": bucket_done,
        "filtered_by_reason": filter_counts,
        "doc_lens": np.array(doc_lens, dtype=np.int32),
        "doc_doms": np.array(doc_doms, dtype=np.uint8),
        "dt_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 5. 五道强制校验门禁（与 src.dataset.compute_val_cut 同源切点）
# ---------------------------------------------------------------------------

def _interval_domain_counts(
    doc_starts: np.ndarray,
    doc_ends: np.ndarray,
    doc_doms: np.ndarray,
    n_doms: int,
    left: int,
    right: int,
) -> np.ndarray:
    """精确统计连续区间 [left, right) 内各域的 token 数（支持边界文档精确切分）。"""
    counts = np.zeros(n_doms, dtype=np.int64)
    if right <= left or len(doc_starts) == 0:
        return counts
    lo = int(np.searchsorted(doc_ends, left, side="right"))
    hi = int(np.searchsorted(doc_starts, right, side="left"))
    if hi <= lo:
        return counts
    ov_starts = np.maximum(doc_starts[lo:hi], left)
    ov_ends = np.minimum(doc_ends[lo:hi], right)
    overlaps = ov_ends - ov_starts
    doms_slice = doc_doms[lo:hi]
    np.add.at(counts, doms_slice, overlaps)
    return counts


def _eval_window_audit(
    doc_starts: np.ndarray,
    doc_ends: np.ndarray,
    doc_doms: np.ndarray,
    dom_names: list[str],
    target_ratios: dict[str, float],
    val_start_global: int,
    total_tokens: int,
    window_tokens: int,
) -> dict:
    end_pos = min(total_tokens, val_start_global + window_tokens)
    actual_tokens = max(0, end_pos - val_start_global)
    counts = _interval_domain_counts(
        doc_starts, doc_ends, doc_doms, len(dom_names), val_start_global, end_pos
    )
    tokens_map = {dom_names[i]: int(counts[i]) for i in range(len(dom_names))}
    ratios = {
        d: (tokens_map[d] / actual_tokens if actual_tokens > 0 else 0.0)
        for d in dom_names
    }
    abs_diffs = {d: abs(ratios[d] - target_ratios[d]) for d in dom_names}
    ratios_of_target = {
        d: (ratios[d] / target_ratios[d] if target_ratios[d] > 0 else 1.0)
        for d in dom_names
    }
    max_abs_diff = max(abs_diffs.values()) if abs_diffs else 0.0
    min_ratio_of_target = min(ratios_of_target.values()) if ratios_of_target else 0.0
    passed = (
        actual_tokens > 0
        and max_abs_diff <= GATE3_EVAL_WIN_MAX_DIFF
        and min_ratio_of_target >= GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET
    )
    return {
        "passed": bool(passed),
        "window_tokens": int(window_tokens),
        "actual_tokens": int(actual_tokens),
        "max_abs_diff": round(float(max_abs_diff), 6),
        "threshold": GATE3_EVAL_WIN_MAX_DIFF,
        "min_ratio_of_target": round(float(min_ratio_of_target), 6),
        "min_ratio_floor": GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET,
        "ratios": {d: round(float(ratios[d]), 6) for d in dom_names},
        "pct": {d: round(100.0 * float(ratios[d]), 2) for d in dom_names},
        "abs_diffs": {d: round(float(abs_diffs[d]), 6) for d in dom_names},
        "tokens": tokens_map,
    }


def _compute_val_cut_from_metas(
    shard_metas: list[dict],
    val_fraction: float,
) -> dict:
    """与 src.dataset.compute_val_cut 完全同源的尾部文档边界验证切点算法。"""
    file_tokens = [int(m["tokens"]) for m in shard_metas]
    total_tokens = int(sum(file_tokens))
    val_target = int(round(total_tokens * val_fraction))
    if val_target < 1 or val_target >= total_tokens:
        raise ValueError(
            f"val_fraction={val_fraction} 非法（total_tokens={total_tokens}, val_target={val_target}）"
        )

    doc_prefix = np.concatenate(
        [[0], np.cumsum(np.array([len(m["doc_lens"]) for m in shard_metas], dtype=np.int64))]
    )
    shard_tok_prefix = np.concatenate(
        [[0], np.cumsum(np.array(file_tokens, dtype=np.int64))]
    )

    remaining = val_target
    for f in range(len(shard_metas) - 1, -1, -1):
        lens = np.asarray(shard_metas[f]["doc_lens"], dtype=np.int64)
        if len(lens) == 0:
            continue
        cs = np.cumsum(lens[::-1])
        k = int(np.searchsorted(cs, remaining))
        if k < len(lens):
            d = len(lens) - 1 - k
            shard_offset = int(lens[:d].sum())
            val_start_global = int(shard_tok_prefix[f]) + shard_offset
            val_start_doc = int(doc_prefix[f]) + d
            val_tokens = total_tokens - val_start_global
            return {
                "shard_idx": int(f),
                "shard_offset": int(shard_offset),
                "global_token": int(val_start_global),
                "val_start_doc": int(val_start_doc),
                "val_tokens": int(val_tokens),
                "train_tokens": int(val_start_global),
                "val_fraction": float(val_fraction),
            }
        remaining -= int(cs[-1])
    raise ValueError("val 切点在语料中找不到（数据异常）")


def audit_corpus_mix(
    shard_metas: list[dict],
    domain_spec: dict[str, dict[str, object]] | None = None,
    *,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    val_fraction: float = 0.02,
    seq_len: int = 1024,
    eval_batches: int = 32,
    eval_batch_rows: int = EVAL_BATCH_ROWS,
    train_window: int = 32_768,
    skipped_metadata_files: list[str] | None = None,
    filtered_low_entropy_docs: int = 0,
    filtered_by_reason: dict[str, int] | None = None,
) -> tuple[bool, dict]:
    """执行 §5.1.1 五道强制校验门禁，返回 (gate_passed, audit_dict)。"""
    if domain_spec is None:
        domain_spec = DOMAIN_SPEC
    dom_names = list(domain_spec.keys())
    n_doms = len(dom_names)
    ratio_sum = sum(float(domain_spec[d]["ratio"]) for d in dom_names)
    target_ratios = {d: float(domain_spec[d]["ratio"]) / ratio_sum for d in dom_names}

    sorted_metas = sorted(shard_metas, key=lambda m: int(m["shard"]))
    all_lens_parts = [np.asarray(m["doc_lens"], dtype=np.int64) for m in sorted_metas]
    all_doms_parts = [np.asarray(m["doc_doms"], dtype=np.int64) for m in sorted_metas]
    all_lens = np.concatenate(all_lens_parts) if all_lens_parts else np.zeros(0, dtype=np.int64)
    all_doms = np.concatenate(all_doms_parts) if all_doms_parts else np.zeros(0, dtype=np.int64)

    total_docs = int(len(all_lens))
    total_tokens = int(all_lens.sum()) if total_docs > 0 else 0
    if total_docs == 0 or total_tokens == 0:
        raise ValueError("待审计语料为空，无法通过门禁")

    doc_ends = np.cumsum(all_lens, dtype=np.int64)
    doc_starts = doc_ends - all_lens

    # ---- Gate 1: 全局域占比门禁 (<= ±1.5%) ----
    global_counts = np.zeros(n_doms, dtype=np.int64)
    np.add.at(global_counts, all_doms, all_lens)
    global_tokens = {dom_names[i]: int(global_counts[i]) for i in range(n_doms)}
    global_ratios = {d: global_tokens[d] / total_tokens for d in dom_names}
    global_diffs = {d: abs(global_ratios[d] - target_ratios[d]) for d in dom_names}
    global_max_diff = max(global_diffs.values())
    gate1_passed = global_max_diff <= GATE1_GLOBAL_MAX_DIFF
    global_audit = {
        "passed": bool(gate1_passed),
        "max_abs_diff": round(float(global_max_diff), 6),
        "threshold": GATE1_GLOBAL_MAX_DIFF,
        "ratios": {d: round(float(global_ratios[d]), 6) for d in dom_names},
        "pct": {d: round(100.0 * float(global_ratios[d]), 2) for d in dom_names},
        "abs_diffs": {d: round(float(global_diffs[d]), 6) for d in dom_names},
        "tokens": global_tokens,
    }

    # ---- 同源计算 val_cut ----
    val_cut = _compute_val_cut_from_metas(sorted_metas, val_fraction)
    val_start_global = int(val_cut["global_token"])
    val_tokens = int(val_cut["val_tokens"])

    # ---- Gate 2: 验证切分区间门禁 (val_split, <= ±2.5%) ----
    val_counts = _interval_domain_counts(
        doc_starts, doc_ends, all_doms, n_doms, val_start_global, total_tokens
    )
    val_tokens_map = {dom_names[i]: int(val_counts[i]) for i in range(n_doms)}
    val_ratios = {d: val_tokens_map[d] / max(1, val_tokens) for d in dom_names}
    val_diffs = {d: abs(val_ratios[d] - target_ratios[d]) for d in dom_names}
    val_max_diff = max(val_diffs.values())
    gate2_passed = val_max_diff <= GATE2_VAL_SPLIT_MAX_DIFF
    val_split_audit = {
        "passed": bool(gate2_passed),
        "total_tokens": int(val_tokens),
        "max_abs_diff": round(float(val_max_diff), 6),
        "threshold": GATE2_VAL_SPLIT_MAX_DIFF,
        "ratios": {d: round(float(val_ratios[d]), 6) for d in dom_names},
        "pct": {d: round(100.0 * float(val_ratios[d]), 2) for d in dom_names},
        "abs_diffs": {d: round(float(val_diffs[d]), 6) for d in dom_names},
        "tokens": val_tokens_map,
    }

    # ---- Gate 3: 精确评估窗门禁 (<= ±4.0% 且无任何域 < 0.5 * target_ratio) ----
    eval_win_tokens = int(eval_batches) * int(eval_batch_rows) * int(seq_len)
    eval_win_audit = _eval_window_audit(
        doc_starts, doc_ends, all_doms, dom_names, target_ratios,
        val_start_global, total_tokens, eval_win_tokens,
    )
    eval_win_131k_audit = None
    if eval_win_tokens != 131_072 and val_tokens >= 131_072:
        eval_win_131k_audit = _eval_window_audit(
            doc_starts, doc_ends, all_doms, dom_names, target_ratios,
            val_start_global, total_tokens, 131_072,
        )
    gate3_passed = bool(eval_win_audit["passed"]) and (
        eval_win_131k_audit is None or bool(eval_win_131k_audit["passed"])
    )

    # ---- Gate 4: 全域 32k 训练窗均匀度与单篇上限门禁 ----
    w_size = max(1, int(train_window))
    n_win = total_tokens // w_size
    if n_win == 0:
        # 极小玩具语料不足 1 个完整窗口时退化为全长单窗
        n_win = 1
        eff_w = total_tokens
    else:
        eff_w = w_size

    win_counts = np.zeros((n_win, n_doms), dtype=np.int64)
    w0 = doc_starts // eff_w
    w1 = (doc_ends - 1) // eff_w
    same_mask = (w0 == w1) & (w0 < n_win)
    if np.any(same_mask):
        np.add.at(win_counts, (w0[same_mask], all_doms[same_mask]), all_lens[same_mask])
    cross_idx = np.flatnonzero((w0 != w1) & (w0 < n_win))
    for idx in cross_idx:
        s = int(doc_starts[idx])
        e = int(doc_ends[idx])
        d_id = int(all_doms[idx])
        start_w = int(w0[idx])
        end_w = min(int(w1[idx]), n_win - 1)
        for w in range(start_w, end_w + 1):
            ov = min(e, (w + 1) * eff_w) - max(s, w * eff_w)
            if ov > 0:
                win_counts[w, d_id] += ov

    all_present_mask = np.all(win_counts > 0, axis=1)
    all_present_count = int(all_present_mask.sum())
    all_present_frac = all_present_count / n_win

    win_ratios = win_counts.astype(np.float64) / float(eff_w)
    max_win_ratio_by_dom = {
        dom_names[i]: float(win_ratios[:, i].max()) for i in range(n_doms)
    }
    max_allowed_by_dom = {
        d: float(target_ratios[d] + GATE4_32K_MAX_SPIKE_OVER_TARGET) for d in dom_names
    }
    spike_ok = all(
        max_win_ratio_by_dom[d] <= max_allowed_by_dom[d] for d in dom_names
    )
    max_single_doc_tokens = int(all_lens.max())
    doc_cap_ok = max_single_doc_tokens <= int(max_chunk_tokens)
    gate4_passed = (
        all_present_frac >= GATE4_32K_MIN_ALL_DOMAINS_FRAC
        and spike_ok
        and doc_cap_ok
    )
    window_32k_audit = {
        "passed": bool(gate4_passed),
        "window_tokens": int(eff_w),
        "num_windows": int(n_win),
        "all_domains_present_windows": int(all_present_count),
        "all_domains_present_frac": round(float(all_present_frac), 6),
        "min_present_frac_threshold": GATE4_32K_MIN_ALL_DOMAINS_FRAC,
        "max_window_ratio_by_domain": {
            d: round(float(max_win_ratio_by_dom[d]), 6) for d in dom_names
        },
        "max_allowed_ratio_by_domain": {
            d: round(float(max_allowed_by_dom[d]), 6) for d in dom_names
        },
        "spike_ok": bool(spike_ok),
        "max_single_doc_tokens": int(max_single_doc_tokens),
        "max_chunk_tokens": int(max_chunk_tokens),
        "doc_cap_ok": bool(doc_cap_ok),
    }

    # ---- Gate 5: 去污清账与文档长度分位数 ----
    doc_len_percentiles = {
        "min": int(all_lens.min()),
        "p50": int(round(float(np.percentile(all_lens, 50)))),
        "p95": int(round(float(np.percentile(all_lens, 95)))),
        "p99": int(round(float(np.percentile(all_lens, 99)))),
        "max": int(max_single_doc_tokens),
        "mean": round(float(all_lens.mean()), 2),
    }
    skipped_list = list(skipped_metadata_files or [])
    reason_map = dict(filtered_by_reason or {})
    gate5_passed = (
        total_docs > 0
        and doc_len_percentiles["max"] <= int(max_chunk_tokens)
        and isinstance(skipped_list, list)
        and int(filtered_low_entropy_docs) >= 0
    )
    decontamination_audit = {
        "passed": bool(gate5_passed),
        "skipped_metadata_files_count": len(skipped_list),
        "filtered_low_entropy_docs": int(filtered_low_entropy_docs),
        "filtered_by_reason": reason_map,
        "doc_len_percentiles": doc_len_percentiles,
    }

    failed_gates: list[str] = []
    if not gate1_passed:
        failed_gates.append("gate1_global_domain")
    if not gate2_passed:
        failed_gates.append("gate2_val_split")
    if not gate3_passed:
        failed_gates.append("gate3_eval_window")
    if not gate4_passed:
        failed_gates.append("gate4_window_32k_and_doc_cap")
    if not gate5_passed:
        failed_gates.append("gate5_decontamination")

    gate_passed = len(failed_gates) == 0
    audit: dict[str, object] = {
        "target_ratios": {d: round(float(target_ratios[d]), 6) for d in dom_names},
        "val_cut": val_cut,
        "global_domain": global_audit,
        "val_split": val_split_audit,
        "eval_window": eval_win_audit,
        "window_32k_audit": window_32k_audit,
        "decontamination_audit": decontamination_audit,
        "failed_gates": failed_gates,
    }
    if eval_win_131k_audit is not None:
        audit["eval_window_131k"] = eval_win_131k_audit

    return gate_passed, audit


# ---------------------------------------------------------------------------
# 6. 编排入口与 CLI
# ---------------------------------------------------------------------------

def build_mix(
    *,
    raw_root: Path,
    out_dir: Path,
    tok_kind: str = "bpe",
    tok_dir: Path | None = DEFAULT_TOKENIZER,
    total_tokens: int = 268_435_456,
    num_shards: int = 16,
    workers: int = 8,
    overwrite: bool = False,
    domain_spec: dict[str, dict[str, object]] | None = None,
    seed: int = DEFAULT_SEED,
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    max_chunks_per_doc: int = DEFAULT_MAX_CHUNKS_PER_DOC,
    reservoir_size: int = DEFAULT_RESERVOIR_SIZE,
    l_bar: float = DEFAULT_L_BAR,
    val_fraction: float = 0.02,
    seq_len: int = 1024,
    eval_batches: int = 32,
    train_window: int = 32_768,
) -> dict:
    """执行全流程编排：Schema 预检 → 多分片交错编码 → 五道门禁审计 → 原子落盘 manifest。"""
    if domain_spec is None:
        domain_spec = DOMAIN_SPEC
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"原始语料根目录不存在：{raw_root}")

    tok_dir_str = str(tok_dir) if tok_dir is not None else None
    tok = load_tokenizer(tok_kind, tok_dir)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    bucket_files, skipped_metadata_files = prefilter_bucket_files(
        raw_root, domain_spec=domain_spec, max_workers=max(1, workers)
    )
    print(
        f"Schema 预检完成：跳过纯元数据 parquet {len(skipped_metadata_files)} 个",
        flush=True,
    )

    num_shards = max(1, int(num_shards))
    shard_tokens = max(1, int(total_tokens) // num_shards)
    workers = max(1, min(int(workers), num_shards))

    print(
        f"准备编码 {num_shards} 个文档级交错分片 | 每片约 {shard_tokens:,} tokens | "
        f"切块 <= {max_doc_chars:,} chars / {max_chunk_tokens:,} tok (max_chunks={max_chunks_per_doc}) | "
        f"蓄水池 {reservoir_size} 槽 | 并发 {workers} | 输出 {out_dir}",
        flush=True,
    )

    results: list[dict] = []
    if workers == 1:
        for s in range(num_shards):
            res = _build_one_shard(
                s,
                num_shards,
                shard_tokens,
                bucket_files,
                str(out_dir / f"shard_{s:03d}.npy"),
                tok_kind,
                tok_dir_str,
                bool(overwrite),
                domain_spec,
                int(seed),
                int(max_doc_chars),
                int(max_chunk_tokens),
                int(max_chunks_per_doc),
                int(reservoir_size),
                float(l_bar),
            )
            results.append(res)
            tag = "跳过" if res["skipped"] else f"{res['dt_s']:.1f}s"
            print(
                f"  [{len(results)}/{num_shards}] {res['file']} | "
                f"{res['tokens']:,} tok | {res['docs']:,} doc | {tag}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _build_one_shard,
                    s,
                    num_shards,
                    shard_tokens,
                    bucket_files,
                    str(out_dir / f"shard_{s:03d}.npy"),
                    tok_kind,
                    tok_dir_str,
                    bool(overwrite),
                    domain_spec,
                    int(seed),
                    int(max_doc_chars),
                    int(max_chunk_tokens),
                    int(max_chunks_per_doc),
                    int(reservoir_size),
                    float(l_bar),
                ): s
                for s in range(num_shards)
            }
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                tag = "跳过" if res["skipped"] else f"{res['dt_s']:.1f}s"
                print(
                    f"  [{len(results)}/{num_shards}] {res['file']} | "
                    f"{res['tokens']:,} tok | {res['docs']:,} doc | {tag}",
                    flush=True,
                )

    results.sort(key=lambda r: r["shard"])
    if any(r["skipped"] for r in results):
        raise RuntimeError(
            "检测到部分分片未重新编码（skipped=True），无法产出完整文档级五道门禁审计；"
            "请携带 --overwrite 全量重编以通过门禁校验。"
        )

    total_tok = sum(int(r["tokens"]) for r in results)
    total_docs = sum(int(r["docs"]) for r in results)
    dom_sum: dict[str, int] = {dom: 0 for dom in domain_spec}
    bkt_sum: dict[str, int] = {}
    filtered_by_reason: dict[str, int] = {}

    for r in results:
        for dom, v in (r.get("by_domain") or {}).items():
            dom_sum[dom] = dom_sum.get(dom, 0) + int(v)
        for b, v in (r.get("by_bucket") or {}).items():
            bkt_sum[b] = bkt_sum.get(b, 0) + int(v)
        for reason, cnt in (r.get("filtered_by_reason") or {}).items():
            filtered_by_reason[reason] = filtered_by_reason.get(reason, 0) + int(cnt)

    filtered_low_entropy_docs = int(sum(filtered_by_reason.values()))

    gate_passed, audit = audit_corpus_mix(
        results,
        domain_spec=domain_spec,
        max_chunk_tokens=int(max_chunk_tokens),
        val_fraction=float(val_fraction),
        seq_len=int(seq_len),
        eval_batches=int(eval_batches),
        eval_batch_rows=EVAL_BATCH_ROWS,
        train_window=int(train_window),
        skipped_metadata_files=skipped_metadata_files,
        filtered_low_entropy_docs=filtered_low_entropy_docs,
        filtered_by_reason=filtered_by_reason,
    )

    decontam = audit["decontamination_audit"]  # type: ignore[index]
    doc_len_percentiles = decontam["doc_len_percentiles"]  # type: ignore[index]

    manifest = {
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "bos_id": int(tok.bos_id),
        "total_tokens": int(total_tok),
        "total_docs": int(total_docs),
        "shards": len(results),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "gate_passed": bool(gate_passed),
        "by_domain": dom_sum,
        "domain_pct": {
            dom: round(100.0 * v / max(1, total_tok), 2)
            for dom, v in dom_sum.items()
        },
        "by_bucket": bkt_sum,
        "skipped_metadata_files": skipped_metadata_files,
        "filtered_low_entropy_docs": int(filtered_low_entropy_docs),
        "filtered_by_reason": filtered_by_reason,
        "doc_len_percentiles": doc_len_percentiles,
        "config": {
            "seed": int(seed),
            "max_doc_chars": int(max_doc_chars),
            "max_chunk_tokens": int(max_chunk_tokens),
            "max_chunks_per_doc": int(max_chunks_per_doc),
            "reservoir_size": int(reservoir_size),
            "l_bar": float(l_bar),
            "val_fraction": float(val_fraction),
            "seq_len": int(seq_len),
            "eval_batches": int(eval_batches),
            "eval_batch_rows": int(EVAL_BATCH_ROWS),
            "eval_window_tokens": int(eval_batches) * int(EVAL_BATCH_ROWS) * int(seq_len),
            "train_window_tokens": int(train_window),
        },
        "audit": audit,
    }

    manifest_path = out_dir / "mix_manifest.json"
    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)

    eval_pct = audit["eval_window"]["pct"]  # type: ignore[index]
    w32 = audit["window_32k_audit"]  # type: ignore[index]
    print(
        f"编码完成：{total_tok:,} tokens（{total_docs:,} 篇切块）| 耗时 {manifest['elapsed_s']}s | "
        f"全局 {manifest['domain_pct']} | eval_window {eval_pct} | "
        f"32k全4域 {100.0 * w32['all_domains_present_frac']:.2f}% | "
        f"max_doc {w32['max_single_doc_tokens']} | gate_passed={gate_passed}",
        flush=True,
    )
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="生成 Loop-Omni-∞ 四域均衡、自然切块、文档级交错编码分片并执行五道门禁审计"
    )
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--tokenizer-kind", default="bpe", choices=["bpe", "byte"])
    parser.add_argument(
        "--out",
        default=None,
        help="输出目录（默认 data/derived/loop-omni-50m-mix-<fingerprint>）",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=268_435_456,
        help="目标总 token 数（默认 256Mi = 268,435,456）",
    )
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-doc-chars", type=int, default=DEFAULT_MAX_DOC_CHARS)
    parser.add_argument("--max-chunk-tokens", type=int, default=DEFAULT_MAX_CHUNK_TOKENS)
    parser.add_argument("--max-chunks-per-doc", type=int, default=DEFAULT_MAX_CHUNKS_PER_DOC)
    parser.add_argument("--reservoir-size", type=int, default=DEFAULT_RESERVOIR_SIZE)
    parser.add_argument("--l-bar", type=float, default=DEFAULT_L_BAR)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--train-window", type=int, default=32_768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    tok_dir: Path | None = None
    if args.tokenizer_kind == "bpe":
        tok_dir = Path(args.tokenizer)
        if not tok_dir.is_absolute():
            tok_dir = PROJECT_ROOT / tok_dir
    tok = load_tokenizer(args.tokenizer_kind, tok_dir)

    if args.out is None:
        out_dir = PROJECT_ROOT / "data" / "derived" / f"loop-omni-50m-mix-{tok.fingerprint}"
    else:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir

    manifest = build_mix(
        raw_root=Path(args.raw_root),
        out_dir=out_dir,
        tok_kind=args.tokenizer_kind,
        tok_dir=tok_dir,
        total_tokens=args.total_tokens,
        num_shards=args.shards,
        workers=args.workers,
        overwrite=args.overwrite,
        seed=args.seed,
        max_doc_chars=args.max_doc_chars,
        max_chunk_tokens=args.max_chunk_tokens,
        max_chunks_per_doc=args.max_chunks_per_doc,
        reservoir_size=args.reservoir_size,
        l_bar=args.l_bar,
        val_fraction=args.val_fraction,
        seq_len=args.seq_len,
        eval_batches=args.eval_batches,
        train_window=args.train_window,
    )

    if not manifest["gate_passed"]:
        failed = manifest["audit"]["failed_gates"]
        raise SystemExit(
            f"五道强制门禁校验失败（gate_passed=False），未通过项：{failed}；"
            f"详见 {out_dir / 'mix_manifest.json'}"
        )


if __name__ == "__main__":
    main()
