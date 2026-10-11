"""探针：语料重复形态 + 特定 token 后继统计。

用法：.venv\\Scripts\\python.exe scripts\probe_corpus_repeat.py

1. 对若干 token 统计后继分布（重点：后继 = 自身 的占比）。
2. 统计连续相同 token 的段长分布。
3. 打印若干采样上下文（看画面感）。
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.tokenizer import load_tokenizer

CORPUS = PROJECT_ROOT / "data/derived/skypile-zh-subset44-bpe-32768-3f9f0162"
TOK_DIR = PROJECT_ROOT / "assets/tokenizer/bpe-32k"
SCAN = 5_000_000


def main():
    tokenizer = load_tokenizer("bpe", TOK_DIR)
    files = sorted(CORPUS.glob("*.npy"))
    seg = np.asarray(np.load(files[0], mmap_mode="r")[:SCAN], dtype=np.int64)
    print(f"scan {len(seg):,} tokens from {files[0].name}")

    # ---- 1. 特定 token 后继分布 ----
    for text in ["该", "届时", "又", "人工智能"]:
        pat = tokenizer.encode(text)
        tid = pat[0]
        pos = np.where(seg == tid)[0]
        nxt = [int(seg[p + 1]) for p in pos if p + 1 < len(seg)]
        cnt = Counter(nxt)
        total = len(nxt)
        print()
        print(f"=== token {text!r} id={tid} occurrences={total:,} ===")
        for t, c in cnt.most_common(10):
            mark = " <-- 自身" if t == tid else ""
            print(f"  {c:7d} ({c/total*100:5.1f}%)  id={t}  {tokenizer.decode([t])!r}{mark}")

    # ---- 2. 连续相同 token 段长分布 ----
    same = np.diff(seg) == 0
    runs = []
    cur = 1
    for i in range(1, len(seg)):
        if seg[i] == seg[i - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    rc = Counter(runs)
    print()
    print("=== 连续相同 token 段长分布 ===")
    for k in sorted(rc)[:12]:
        print(f"  run len {k:5d}: {rc[k]:8d} 段")
    print(f"  runs>1: {sum(v for k,v in rc.items() if k>1):,} / {len(runs):,} total runs")

    # ---- 3. 采样上下文（“该” 与 “届时”）----
    for text in ["该", "届时"]:
        tid = tokenizer.encode(text)[0]
        pos = np.where(seg == tid)[0]
        picks = pos[:: max(1, len(pos) // 4)][:4]
        print()
        print(f"=== 上下文采样 {text!r} ===")
        for p in picks:
            lo, hi = max(0, p - 10), min(len(seg), p + 11)
            s = tokenizer.decode([int(x) for x in seg[lo:hi]])
            print(f"  ...{s}...")


if __name__ == "__main__":
    main()
