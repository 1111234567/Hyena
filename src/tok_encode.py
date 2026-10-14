# -*- coding: utf-8 -*-
"""BPE 批量编码入口：jsonl（多文档）→ uint16 token ids（npy），多进程并行。

用法：
    python -m src.tok_encode --input <语料路径或目录> --out <输出目录> [--workers 8] \
        [--tokenizer assets/tokenizer/bpe-32k] [--limit-files N] [--overwrite] \
        [--segment-chars 25000000] [--pin]

语义：
- 输入 .jsonl：逐行解析 {"text": ...}（一行 = 一篇文档）；
- 每篇文档编码为 [BOS] + tokens，按顺序拼接；
- 每个输入文件产出 <stem>.npy（uint16 数组）；已存在时默认跳过（重跑续算），--overwrite 强制重算；
- 并行：文件级分发到进程池；每个 worker 独立加载分词器；文件内部按「段」清空编码
  缓存（--segment-chars），文件之间也清空。
- --pin：worker 进程逐个绑定专属逻辑核（Windows）——避免系统把 worker 集中调度到
  E 核；建议 --workers = 逻辑核数，均匀铺满 P 核超线程与 E 核。
- 输出：占位 header + 段级追加写 + 文件完成时回填（npy uint16）——写入内存与
  文件大小解耦。

内存：峰值 = 段内编码缓存（由 --segment-chars 控制）+ 输出分块缓冲（CHUNK_TOKENS），
与文件大小解耦；并行时按 worker 数叠加。
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .experiment import write_job_record
from .tokenizer import load_tokenizer

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = "assets/tokenizer/bpe-32k"
CHUNK_TOKENS = 2_000_000      # 编码输出分块大小（控制单进程内存）
SEGMENT_CHARS = 25_000_000    # 块缓存段长（字符）：每段清一次缓存（0 = 不清）
HDR_ROOM = 512                # npy 头部占位区（10 字节固定 + header 区）

# worker 进程内缓存的 tokenizer（每进程一份）
_TOK = None
_TOK_DIR = None


def _get_tokenizer(tok_dir: str):
    global _TOK, _TOK_DIR
    if _TOK is None or _TOK_DIR != tok_dir:
        _TOK = load_tokenizer("bpe", tok_dir)
        _TOK_DIR = tok_dir
    return _TOK


def _pin_to_core(core: int) -> bool:
    """把当前进程绑定到指定逻辑核。"""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    mask = 1 << core
    return bool(kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask))


def _init_worker() -> None:
    """worker 初始化：按进程序号把 worker 绑定到专属逻辑核（超出核数时循环复用）。"""
    from multiprocessing import current_process

    ident = current_process()._identity
    wid = (ident[0] - 1) if ident else 0
    _pin_to_core(wid % (os.cpu_count() or 1))


def _patch_npy_header(path: Path, n_tokens: int) -> None:
    """回填 uint16 一维数组的 npy header（占位区 HDR_ROOM 字节内）。"""
    header_len = HDR_ROOM - 10
    s = "{'descr': '<u2', 'fortran_order': False, 'shape': (%d,), }" % n_tokens
    raw = s.encode("latin1")
    pad = header_len - len(raw) - 1
    if pad < 0:
        raise ValueError("npy 头部占位区不足")
    with open(path, "r+b") as f:
        f.seek(0)
        f.write(b"\x93NUMPY")
        f.write(bytes([1, 0]))
        f.write(struct.pack("<H", header_len))
        f.write(raw + b" " * pad + b"\n")


def encode_file(src: str, out_path: str, tok_dir: str, overwrite: bool,
                segment_chars: int = SEGMENT_CHARS) -> dict:
    """编码单个 jsonl 文件并保存为 npy；返回统计。"""
    t0 = time.perf_counter()
    src_p = Path(src)
    out_p = Path(out_path)
    if out_p.exists() and not overwrite:
        arr_old = np.load(out_p, mmap_mode="r")
        return {"src": src, "out": out_path, "skipped": True,
                "tokens": int(len(arr_old)), "docs": 0, "chars": 0,
                "dt": time.perf_counter() - t0, "bytes": 0}

    tok = _get_tokenizer(tok_dir)
    buf: list[int] = []
    n_docs = 0
    n_chars = 0
    n_tokens = 0
    last_seg = 0
    tmp_p = out_p.parent / (out_p.name + ".tmp")
    with open(tmp_p, "wb") as f, open(src_p, encoding="utf-8") as fh:
        f.write(b" " * HDR_ROOM)  # 占位 header（文件完成时回填）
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
            n_docs += 1
            n_chars += len(text)
            buf.append(tok.bos_id)
            buf.extend(tok.encode(text))
            if len(buf) >= CHUNK_TOKENS:
                f.write(np.array(buf, dtype=np.uint16).tobytes())
                n_tokens += len(buf)
                buf = []
            if segment_chars and n_chars - last_seg >= segment_chars:
                tok.clear_cache()
                last_seg = n_chars
        if buf:
            f.write(np.array(buf, dtype=np.uint16).tobytes())
            n_tokens += len(buf)
    _patch_npy_header(tmp_p, n_tokens)
    os.replace(tmp_p, out_p)  # 原子替换：崩溃时不留半截文件
    tok.clear_cache()

    dt = time.perf_counter() - t0
    return {"src": src, "out": out_path, "skipped": False,
            "tokens": int(n_tokens), "docs": n_docs, "chars": n_chars,
            "dt": dt, "bytes": int(src_p.stat().st_size)}


def collect_inputs(raw_inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in raw_inputs:
        p = Path(item)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_dir():
            files.extend(sorted(p.glob("*.jsonl")))
        elif p.is_file() and p.suffix == ".jsonl":
            files.append(p)
        else:
            raise SystemExit(f"输入必须是 .jsonl 文件或含 .jsonl 的目录：{p}")
    seen = set()
    uniq = []
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    if not uniq:
        raise SystemExit("没有找到任何 .jsonl 输入文件")
    return uniq


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="BPE 批量编码（多进程）")
    parser.add_argument("--input", action="append", required=True,
                        help="语料路径（.jsonl 文件或目录），可多次提供")
    parser.add_argument("--out", default=None,
                        help="输出目录（默认 data/derived/<输入名>-<指纹>）")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                        help="词表目录（相对项目根或绝对路径）")
    parser.add_argument("--workers", type=int,
                        default=max(1, min(8, (os.cpu_count() or 8) - 2)),
                        help="并行进程数")
    parser.add_argument("--limit-files", type=int, default=None,
                        help="只处理前 N 个输入文件（调试用）")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出已存在时强制重算")
    parser.add_argument("--segment-chars", type=int, default=SEGMENT_CHARS,
                        help="块缓存段长（字符）：每段清一次缓存，0 表示不清")
    parser.add_argument("--pin", action="store_true",
                        help="将 worker 逐个绑定专属逻辑核（避免被集中调度到 E 核；"
                             "建议 --workers = 逻辑核数）")
    args = parser.parse_args(argv)

    tok_dir = Path(args.tokenizer)
    if not tok_dir.is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    if not tok_dir.is_dir():
        raise SystemExit(f"词表目录不存在：{tok_dir}")

    inputs = collect_inputs(args.input)
    if args.limit_files is not None:
        inputs = inputs[: max(0, args.limit_files)]
    if not inputs:
        raise SystemExit("输入文件列表为空")

    if args.out is None:
        tok = load_tokenizer("bpe", tok_dir)
        base_name = Path(args.input[0]).name if len(args.input) == 1 else "corpus"
        out_dir = PROJECT_ROOT / "data" / "derived" / f"{base_name}-{tok.fingerprint}"
    else:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 作业自述记录（进程自写——控制台据此发现作业；单一写者）
    write_job_record(out_dir, type="encode", params={
        "source": str(inputs[0].parent),
        "out": str(out_dir),
        "tokenizer": str(tok_dir),
        "limit": args.limit_files,
        "workers": args.workers,
        "pin": bool(args.pin),
        "segment_chars": args.segment_chars,
        "overwrite": bool(args.overwrite),
        "total": len(inputs),
    })

    workers = max(1, min(args.workers, len(inputs)))
    print(f"输入 {len(inputs)} 个文件 | 输出 {out_dir}", flush=True)
    print(f"并行 {workers} 进程 | 词表 {tok_dir.name} | "
          f"段长 {args.segment_chars:,} 字符" + (" | 逐核绑定" if args.pin else ""),
          flush=True)

    jobs = [(str(src), str(out_dir / (src.stem + ".npy"))) for src in inputs]

    t_start = time.perf_counter()
    done = 0
    failed: list[str] = []
    total_tokens = 0
    total_chars = 0
    total_bytes = 0

    ex_kwargs = {"initializer": _init_worker} if args.pin else {}
    with ProcessPoolExecutor(max_workers=workers, **ex_kwargs) as ex:
        futs = {ex.submit(encode_file, src, out, str(tok_dir), args.overwrite,
                          segment_chars=args.segment_chars): src
                for src, out in jobs}
        for fut in as_completed(futs):
            src = futs[fut]
            done += 1
            try:
                s = fut.result()
            except Exception as e:  # 单文件失败不打断整体
                failed.append(src)
                print(f"[{done}/{len(jobs)}] {Path(src).name} 失败：{e!r}", flush=True)
                continue
            total_tokens += s["tokens"]
            total_chars += s["chars"]
            total_bytes += s["bytes"]
            if s["skipped"]:
                print(f"[{done}/{len(jobs)}] {Path(src).name} 跳过（已存在，{s['tokens']:,} token）",
                      flush=True)
            else:
                speed = (s["bytes"] / 1e6 / s["dt"]) if s["dt"] > 0 else 0.0
                print(f"[{done}/{len(jobs)}] {Path(src).name} "
                      f"{s['tokens']:,} token / {s['docs']:,} 文档 / "
                      f"{s['bytes'] / 1e6:.1f} MB / {s['dt']:.1f}s / {speed:.2f} MB/s",
                      flush=True)

    dt = time.perf_counter() - t_start
    print(f"完成：{len(jobs) - len(failed)}/{len(jobs)} 个文件 | "
          f"token {total_tokens:,} | 字符 {total_chars:,} | "
          f"{dt:.1f}s | {(total_bytes / 1e6 / dt) if dt > 0 else 0:.2f} MB/s")
    if failed:
        print(f"失败 {len(failed)} 个：{failed}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
