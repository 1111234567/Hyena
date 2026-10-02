# -*- coding: utf-8 -*-
"""BPE 编码探针：缓存策略真实对照（encode 循环 + 内存/命中率采样）。

四个分支（同一输入、同一词表）：
  1-full    : 全缓存、不清理（现状基线）；
  2-clear5M : 全缓存 + 每 500 万字符清一次（放大至代价可见）；
  3-admit16 : 准入门槛 16 字节（只缓存 <=16B 的块）、不清理；
  4-admit8  : 准入门槛 8 字节、不清理。

输出：各分支 耗时 / 命中率 / 峰值内存 / 缓存条目。只读输入，不落盘。

用法：
    .venv/Scripts/python.exe scripts/probe_encode_mem.py <jsonl> [--max-chars 100000000]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bpe import BPETokenizer  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_TOKENIZER = PROJECT_ROOT / "assets" / "tokenizer" / "bpe-32k"
CLEAR_EVERY_CHARS = 5_000_000     # 分支 2 的清理间隔（放大以让代价可见）
SAMPLE_EVERY_CHARS = 10_000_000   # 内存/进度采样间隔


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_k32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
_psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
_k32.GetCurrentProcess.restype = wt.HANDLE
_psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
_psapi.GetProcessMemoryInfo.restype = wt.BOOL


def rss_mb() -> float:
    c = _PMC()
    c.cb = ctypes.sizeof(c)
    ok = _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 1048576.0 if ok else float("nan")


def read_docs(path: str, max_chars: int) -> list[str]:
    docs: list[str] = []
    total = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text") if isinstance(obj, dict) else None
            if not isinstance(text, str) or not text:
                continue
            docs.append(text)
            total += len(text)
            if total >= max_chars:
                break
    return docs


def run_branch(name: str, docs: list[str], tok: BPETokenizer, *,
               admit_bytes: int | None = None,
               clear_every_chars: int | None = None) -> dict:
    tok._cache.clear()
    gc.collect()
    cache = tok._cache
    ranks = tok._ranks
    findall = tok._chunk_re.findall
    merge = tok._merge_symbols

    t0 = time.perf_counter()
    n_chars = 0
    n_chunks = 0
    n_hit = 0
    n_miss = 0
    n_stored = 0
    last_clear = 0
    last_sample = 0
    peak = rss_mb()

    for text in docs:
        n_chars += len(text)
        for chunk in findall(text):
            n_chunks += 1
            syms = cache.get(chunk)
            if syms is not None:
                n_hit += 1
                continue
            n_miss += 1
            enc = chunk.encode("utf-8")
            syms = merge(list(enc), ranks)
            if admit_bytes is None or len(enc) <= admit_bytes:
                cache[chunk] = syms
                n_stored += 1
        if clear_every_chars and n_chars - last_clear >= clear_every_chars:
            cache.clear()
            last_clear = n_chars
        if n_chars - last_sample >= SAMPLE_EVERY_CHARS:
            last_sample = n_chars
            mb = rss_mb()
            peak = max(peak, mb)
            print(f"    [{name}] {n_chars / 1e6:.0f}M chars | cache {len(cache):,} | "
                  f"RSS {mb:.0f}MB | hit {n_hit / (n_hit + n_miss):.1%}", flush=True)

    dt = time.perf_counter() - t0
    final = rss_mb()
    peak = max(peak, final)
    return {
        "name": name, "dt": dt, "chars": n_chars, "chunks": n_chunks,
        "hit": n_hit, "miss": n_miss, "stored": n_stored,
        "cache_len": len(cache), "peak_mb": peak,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="BPE 编码缓存策略探针")
    ap.add_argument("input")
    ap.add_argument("--max-chars", type=int, default=100_000_000)
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--clear-every", type=int, action="append", default=None,
                    help="清理间隔扫描（可多次；给出时只跑清理分支）")
    args = ap.parse_args(argv)

    print(f"读取文档（上限 {args.max_chars:,} 字符）…", flush=True)
    docs = read_docs(args.input, args.max_chars)
    total_chars = sum(len(t) for t in docs)
    print(f"文档 {len(docs):,} | 字符 {total_chars:,} | 基线 RSS {rss_mb():.0f}MB", flush=True)

    print(f"加载词表 {args.tokenizer} …", flush=True)
    tok = BPETokenizer.load(args.tokenizer)

    if args.clear_every:
        branches = [(f"clear@{x // 1_000_000}M", dict(clear_every_chars=x))
                    for x in args.clear_every]
    else:
        branches = [
            ("1-full", dict()),
            ("2-clear5M", dict(clear_every_chars=CLEAR_EVERY_CHARS)),
            ("3-admit16", dict(admit_bytes=16)),
            ("4-admit8", dict(admit_bytes=8)),
        ]
    results = []
    for name, kw in branches:
        print(f"\n>> 分支 {name} …", flush=True)
        r = run_branch(name, docs, tok, **kw)
        results.append(r)
        print(f"   {name} 完成: {r['dt']:.1f}s | 命中率 {r['hit'] / (r['hit'] + r['miss']):.2%} | "
              f"缓存 {r['cache_len']:,} | 峰值 RSS {r['peak_mb']:.0f}MB", flush=True)

    base = results[0]["dt"]
    print("\n===== 汇总 =====")
    print(f"{'分支':<12} {'耗时s':>8} {'相对':>7} {'命中率':>8} {'miss数':>12} {'缓存条目':>12} {'峰值RSS MB':>10}")
    for r in results:
        print(f"{r['name']:<12} {r['dt']:>8.1f} {r['dt'] / base:>6.2f}x "
              f"{r['hit'] / (r['hit'] + r['miss']):>7.2%} {r['miss']:>12,} "
              f"{r['cache_len']:>12,} {r['peak_mb']:>10.0f}")


if __name__ == "__main__":
    main()
