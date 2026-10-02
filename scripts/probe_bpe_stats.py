# -*- coding: utf-8 -*-
"""BPE 块结构探针：为编码器缓存策略（段级清理参数）提供测量数据。

统计输出（只读输入，不写任何数据）：
- 文档数 / 字符数 / 块总数 / 唯一块数；
- 块长分布（UTF-8 字节分桶：出现次数 / 唯一块数）；
- 频次头部覆盖（top-k 块的累计出现占比）；
- 复用距离直方图（top-N 高频块：相邻两次出现的块序号间隔）；
- 文档大小分布（字符分桶）。

用法：
    .venv/Scripts/python.exe scripts/probe_bpe_stats.py <jsonl> [--max-chars 100000000]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bpe import split_chunks  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LEN_KEYS = ["01-02", "03-04", "05-08", "09-16", "17-32", "33-64", "65-128", "129+"]
DIST_KEYS = ["01-10", "11-100", "101-1k", "1k-10k", "10k-100k", "100k-1M", "1M+"]
DOC_KEYS = ["<1k", "1k-10k", "10k-100k", "100k-1M", "1M+"]


def len_bucket(nb: int) -> str:
    if nb <= 2:
        return "01-02"
    if nb <= 4:
        return "03-04"
    if nb <= 8:
        return "05-08"
    if nb <= 16:
        return "09-16"
    if nb <= 32:
        return "17-32"
    if nb <= 64:
        return "33-64"
    if nb <= 128:
        return "65-128"
    return "129+"


def dist_bucket(d: int) -> str:
    if d <= 10:
        return "01-10"
    if d <= 100:
        return "11-100"
    if d <= 1000:
        return "101-1k"
    if d <= 10000:
        return "1k-10k"
    if d <= 100000:
        return "10k-100k"
    if d <= 1000000:
        return "100k-1M"
    return "1M+"


def doc_bucket(n: int) -> str:
    if n < 1000:
        return "<1k"
    if n < 10000:
        return "1k-10k"
    if n < 100000:
        return "10k-100k"
    if n < 1000000:
        return "100k-1M"
    return "1M+"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="BPE 块结构探针")
    ap.add_argument("input", help="jsonl 文件")
    ap.add_argument("--max-chars", type=int, default=100_000_000,
                    help="读取的文本字符上限（默认 1 亿）")
    ap.add_argument("--top-trace", type=int, default=1_000_000,
                    help="参与复用距离统计的高频块上限（默认 100 万）")
    args = ap.parse_args(argv)

    # ---- 读取文档 ----
    docs: list[str] = []
    total_chars = 0
    bad = 0
    with open(args.input, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            text = obj.get("text") if isinstance(obj, dict) else None
            if not isinstance(text, str) or not text:
                continue
            docs.append(text)
            total_chars += len(text)
            if total_chars >= args.max_chars:
                break
    print(f"输入: {args.input}")
    print(f"文档数: {len(docs):,} | 字符数: {total_chars:,} | 坏行: {bad}")
    if not docs:
        raise SystemExit("没有读到任何文档")

    # ---- Pass 1: 块频次 / 块长 ----
    freq: Counter[str] = Counter()
    n_chunks = 0
    for i, text in enumerate(docs, 1):
        chunks = split_chunks(text)
        freq.update(chunks)
        n_chunks += len(chunks)
        if i % 2000 == 0:
            print(f"  pass1 文档 {i:,}/{len(docs):,} 块 {n_chunks:,}", flush=True)
    unique = len(freq)
    print(f"块总数: {n_chunks:,} | 唯一块: {unique:,} | "
          f"平均块长: {total_chars / max(1, n_chunks):.1f} 字符")

    len_occ: Counter[str] = Counter()
    len_uniq: Counter[str] = Counter()
    for chunk, c in freq.items():
        key = len_bucket(len(chunk.encode("utf-8")))
        len_occ[key] += c
        len_uniq[key] += 1
    print("\n[块长分布]（UTF-8 字节）")
    print(f"{'桶':>8} {'出现次数':>14} {'次数占比':>9} {'唯一块数':>14} {'唯块/次数':>9}")
    for k in LEN_KEYS:
        occ = len_occ.get(k, 0)
        uq = len_uniq.get(k, 0)
        ratio = (uq / occ) if occ else 0.0
        print(f"{k:>8} {occ:>14,} {occ / max(1, n_chunks):>8.1%} {uq:>14,} {ratio:>9.2f}")

    # ---- 频次头部覆盖 ----
    k_trace = min(args.top_trace, unique)
    ranked = freq.most_common(k_trace)
    print("\n[频次头部覆盖]")
    for k in (100, 1000, 10000, 100000, 1000000):
        if k > len(ranked):
            continue
        cov = sum(c for _, c in ranked[:k])
        print(f"top {k:>9,} 块: 覆盖出现次数 {cov / max(1, n_chunks):>7.1%}")

    # ---- Pass 2: 复用距离 ----
    trace = {ch for ch, _ in ranked}
    last: dict[str, int] = {}
    dist: Counter[str] = Counter()
    idx = 0
    total_re = 0
    for i, text in enumerate(docs, 1):
        for chunk in split_chunks(text):
            idx += 1
            if chunk in trace:
                prev = last.get(chunk)
                if prev is not None:
                    dist[dist_bucket(idx - prev)] += 1
                    total_re += 1
                last[chunk] = idx
        if i % 2000 == 0:
            print(f"  pass2 文档 {i:,}/{len(docs):,}", flush=True)
    print(f"\n[复用距离直方图]（top {k_trace:,} 高频块；重现事件 {total_re:,} 次）")
    print(f"{'距离(块)':>10} {'次数':>14} {'占比':>9}")
    for k in DIST_KEYS:
        c = dist.get(k, 0)
        print(f"{k:>10} {c:>14,} {c / max(1, total_re):>8.1%}")

    # ---- 文档大小分布 ----
    doc_hist: Counter[str] = Counter()
    for t in docs:
        doc_hist[doc_bucket(len(t))] += 1
    print("\n[文档大小分布]（字符）")
    for k in DOC_KEYS:
        print(f"{k:>10}: {doc_hist.get(k, 0):,}")


if __name__ == "__main__":
    main()
