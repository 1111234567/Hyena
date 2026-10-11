"""探针：语料模式后继统计（数据里该模式后面实际接什么）。

用法：.venv\\Scripts\\python.exe scripts\probe_corpus_pattern.py

在训练分片采样前若干文件的前 500 万 token，统计每个模式的后继 token 分布。
用于对照模型预测：若模型预测 ≈ 语料统计，则模型正常、是数据分布问题；
若差异大，查模型/训练侧。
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
SCAN_TOKENS = 5_000_000
MAX_FILES = 3


def find_followers(tokenizer, files, pat: list[int]):
    counts: Counter = Counter()
    total = 0
    scanned = 0
    for f in files[:MAX_FILES]:
        arr = np.load(f, mmap_mode="r")
        take = min(arr.size - len(pat) - 1, SCAN_TOKENS)
        seg = np.asarray(arr[: take + len(pat) + 1], dtype=np.int64)
        scanned += take
        pos = np.where(seg == pat[0])[0]
        for p in pos:
            if p + len(pat) >= len(seg):
                continue
            if len(pat) == 1 or np.array_equal(seg[p : p + len(pat)], pat):
                counts[int(seg[p + len(pat)])] += 1
                total += 1
                if total >= 500000:
                    break
        if total >= 500000:
            break
    return counts, total, scanned


def main():
    tokenizer = load_tokenizer("bpe", TOK_DIR)
    files = sorted(CORPUS.glob("*.npy"))
    print(f"corpus files: {len(files)} | scan {SCAN_TOKENS}/file x {MAX_FILES}")

    patterns = ["首都是", "中国的首都", "窗边", "人工智能"]
    for text in patterns:
        pat = tokenizer.encode(text)
        pieces = [tokenizer.decode([i]) for i in pat]
        counts, total, scanned = find_followers(tokenizer, files, pat)
        print()
        print(f"=== pattern {text!r} ids={pat} pieces={pieces} ===")
        print(f"occurrences: {total} (scanned {scanned:,} tokens)")
        for tid, c in counts.most_common(15):
            pct = c / total * 100 if total else 0
            print(f"  {c:6d} ({pct:5.1f}%)  id={tid}  {tokenizer.decode([tid])!r}")


if __name__ == "__main__":
    main()
