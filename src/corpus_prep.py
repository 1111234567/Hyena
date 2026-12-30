# -*- coding: utf-8 -*-
"""公共语料预检、纯机械去污、自然边界切块、256 槽蓄水池与五道门禁审计库。

作为以下语料管线脚本的单一公共底层（消除 `scripts/` 间脚本互引）：
- `scripts/prepare_50m_mix.py`（四域文本均衡分片）
- `scripts/prepare_v030_50b_corpus.py`（20 桶 / v0.4.0 27 桶长书多模态分片）
- `scripts/prepare_v040_sleep_books.py`（Phase 3A 整本无截断跨章睡眠长书包）
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re

import numpy as np

from src.corpus_io import DEFAULT_TEXT_FIELDS, iter_corpus_files, iter_texts_from_file
from src.evaluate import EVAL_BATCH_ROWS
from src.tokenizer import load_tokenizer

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
# 4. 分片文档流、256 槽蓄水池与文档级实时缺口抽样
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
    *,
    max_diff_threshold: float = GATE3_EVAL_WIN_MAX_DIFF,
    min_ratio_floor: float = GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET,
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
        and max_abs_diff <= max_diff_threshold
        and min_ratio_of_target >= min_ratio_floor
    )
    return {
        "passed": bool(passed),
        "window_tokens": int(window_tokens),
        "actual_tokens": int(actual_tokens),
        "max_abs_diff": round(float(max_abs_diff), 6),
        "threshold": max_diff_threshold,
        "min_ratio_of_target": round(float(min_ratio_of_target), 6),
        "min_ratio_floor": min_ratio_floor,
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
    gate1_max_diff: float | None = None,
    gate2_max_diff: float | None = None,
    gate3_max_diff: float | None = None,
    gate3_min_ratio: float | None = None,
    gate4_min_present_frac: float | None = None,
    gate4_max_spike: float | None = None,
) -> tuple[bool, dict]:
    """执行 §5.1.1 五道强制校验门禁，返回 (gate_passed, audit_dict)。"""
    if domain_spec is None:
        domain_spec = DOMAIN_SPEC
    g1_max = GATE1_GLOBAL_MAX_DIFF if gate1_max_diff is None else float(gate1_max_diff)
    g2_max = GATE2_VAL_SPLIT_MAX_DIFF if gate2_max_diff is None else float(gate2_max_diff)
    g3_max = GATE3_EVAL_WIN_MAX_DIFF if gate3_max_diff is None else float(gate3_max_diff)
    g3_min = GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET if gate3_min_ratio is None else float(gate3_min_ratio)
    g4_min = GATE4_32K_MIN_ALL_DOMAINS_FRAC if gate4_min_present_frac is None else float(gate4_min_present_frac)
    g4_spike = GATE4_32K_MAX_SPIKE_OVER_TARGET if gate4_max_spike is None else float(gate4_max_spike)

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
    gate1_passed = global_max_diff <= g1_max
    global_audit = {
        "passed": bool(gate1_passed),
        "max_abs_diff": round(float(global_max_diff), 6),
        "threshold": g1_max,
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
    gate2_passed = val_max_diff <= g2_max
    val_split_audit = {
        "passed": bool(gate2_passed),
        "total_tokens": int(val_tokens),
        "max_abs_diff": round(float(val_max_diff), 6),
        "threshold": g2_max,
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
        max_diff_threshold=g3_max, min_ratio_floor=g3_min,
    )
    eval_win_131k_audit = None
    if eval_win_tokens != 131_072 and val_tokens >= 131_072:
        eval_win_131k_audit = _eval_window_audit(
            doc_starts, doc_ends, all_doms, dom_names, target_ratios,
            val_start_global, total_tokens, 131_072,
            max_diff_threshold=g3_max, min_ratio_floor=g3_min,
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
        d: float(target_ratios[d] + g4_spike) for d in dom_names
    }
    spike_ok = all(
        max_win_ratio_by_dom[d] <= max_allowed_by_dom[d] for d in dom_names
    )
    max_single_doc_tokens = int(all_lens.max())
    doc_cap_ok = max_single_doc_tokens <= int(max_chunk_tokens)
    gate4_passed = (
        all_present_frac >= g4_min
        and spike_ok
        and doc_cap_ok
    )
    window_32k_audit = {
        "passed": bool(gate4_passed),
        "window_tokens": int(eff_w),
        "num_windows": int(n_win),
        "all_domains_present_windows": int(all_present_count),
        "all_domains_present_frac": round(float(all_present_frac), 6),
        "min_present_frac_threshold": g4_min,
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


__all__ = [
    "DOMAIN_SPEC",
    "MIN_DOC_CHARS_PROSE",
    "MIN_DOC_CHARS_CODE_MATH",
    "MAX_SINGLE_LINE_CHARS",
    "MAX_CTRL_RATIO",
    "MAX_CONSECUTIVE_IDENTICAL_LINES",
    "SLIDING_DEDUP_WINDOW",
    "MIN_SLIDING_DEDUP_RATIO",
    "DEFAULT_MAX_DOC_CHARS",
    "DEFAULT_MAX_CHUNK_TOKENS",
    "DEFAULT_MAX_CHUNKS_PER_DOC",
    "DEFAULT_RESERVOIR_SIZE",
    "DEFAULT_L_BAR",
    "DEFAULT_SEED",
    "DEFAULT_MIN_TAIL_CHARS",
    "DEFAULT_TAIL_SLACK_CHARS",
    "GATE1_GLOBAL_MAX_DIFF",
    "GATE2_VAL_SPLIT_MAX_DIFF",
    "GATE3_EVAL_WIN_MAX_DIFF",
    "GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET",
    "GATE4_32K_MIN_ALL_DOMAINS_FRAC",
    "GATE4_32K_MAX_SPIKE_OVER_TARGET",
    "BucketReservoir",
    "prefilter_bucket_files",
    "is_degenerate_text",
    "split_long_doc_natural",
    "audit_corpus_mix",
    "_get_worker_tokenizer",
    "_parquet_has_text_column",
    "_min_doc_chars_for_domain",
    "_sliding_dedup_below",
    "_find_sentence_break",
    "_iter_bucket_chunks_for_shard",
    "_weighted_choice",
    "_interval_domain_counts",
    "_eval_window_audit",
    "_compute_val_cut_from_metas",
]
