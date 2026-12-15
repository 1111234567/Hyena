# -*- coding: utf-8 -*-
"""为 Loop-Omni-∞ 50M 本地代理构建四域均衡 SuperBPE-64k 编码语料包。

从 F:\\数据集\\loop_omni_corpus\\raw 的 16 个原生文本/代码/数学桶中按域配比无重复抽样并交错编码：
    zh (40%) / en (30%) / code (18%) / math (12%)

特性：
- 零双倍落盘：直接流式读取 .parquet / .jsonl / .jsonl.gz，自动跳过纯元数据分片（如 megamath-code）；
- 每篇文档严格拼接 [BOS] + tokens (uint16)，与 src.dataset.prepare_corpus 100% 兼容；
- 每个输出分片内部四域交错均衡、分片之间文档互不重叠，因此尾部 val_fraction=0.02 验证集
  同样保持四域均衡；
- 支持 --workers 多进程并行 + 原子 .tmp 落盘 + 生成 mix_manifest.json 统计清账。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_io import iter_corpus_files, iter_texts_from_file  # noqa: E402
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

_WORKER_TOK = None
_WORKER_TOK_DIR = None


def _get_worker_tokenizer(tok_dir: str):
    global _WORKER_TOK, _WORKER_TOK_DIR
    if _WORKER_TOK is None or _WORKER_TOK_DIR != tok_dir:
        _WORKER_TOK = load_tokenizer("bpe", tok_dir)
        _WORKER_TOK_DIR = tok_dir
    return _WORKER_TOK


def _iter_bucket_docs_for_shard(files: list[str], shard_id: int, num_shards: int):
    """为指定分片产出不重叠的文档流，自动跳过无文本列的元数据 parquet。"""
    if not files:
        return
    if len(files) >= num_shards:
        assigned = [files[i] for i in range(shard_id, len(files), num_shards)]
        # 按偏移轮转起点进一步打散内部子类型（如 megamath-web vs pro）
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
        # 多个分片共享同一个少分片桶时，按文档下标取模隔离
        peers = [s for s in range(num_shards) if (s % len(files)) == (shard_id % len(files))]
        mod = max(1, len(peers))
        rem = peers.index(shard_id) if shard_id in peers else 0

    for fp in ordered:
        try:
            for d_idx, text in enumerate(iter_texts_from_file(Path(fp))):
                if mod > 1 and (d_idx % mod) != rem:
                    continue
                if text and len(text) >= 16:
                    yield text
        except ValueError:
            # 纯元数据分片（如 Software Heritage 元数据索引）安全跳过
            continue


def _build_one_shard(
    shard_id: int,
    num_shards: int,
    shard_tokens: int,
    bucket_files: dict[str, list[str]],
    out_path_str: str,
    tok_dir: str,
    overwrite: bool,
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
            "dt_s": time.perf_counter() - t0,
        }

    tok = _get_worker_tokenizer(tok_dir)
    bos_id = tok.bos_id

    # 为该分片构造每个子桶的生成器与 token 配额
    bucket_iters: dict[str, object] = {}
    bucket_targets: dict[str, int] = {}
    bucket_done: dict[str, int] = {}
    domain_done: dict[str, int] = {dom: 0 for dom in DOMAIN_SPEC}
    domain_of_bucket: dict[str, str] = {}
    schedule: list[str] = []

    for dom, spec in DOMAIN_SPEC.items():
        dom_ratio = float(spec["ratio"])
        buckets = dict(spec["buckets"])  # type: ignore[arg-type]
        # 只统计实际有文件的桶并重归一桶内权重
        avail = {b: float(w) for b, w in buckets.items() if bucket_files.get(b)}
        w_sum = sum(avail.values())
        if w_sum <= 0:
            raise RuntimeError(f"域 {dom} 下没有任何可用语料文件")
        for b, w in avail.items():
            target = max(1, int(round(shard_tokens * dom_ratio * (w / w_sum))))
            bucket_targets[b] = target
            bucket_done[b] = 0
            domain_of_bucket[b] = dom
            bucket_iters[b] = _iter_bucket_docs_for_shard(bucket_files[b], shard_id, num_shards)
            schedule.append(b)

    # 每轮每个活跃子桶写一个小量子块，使得各域/桶在分片头尾全程均匀交错
    n_rounds = 16
    exhausted: set[str] = set()
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    write_buf: list[int] = []
    total_tokens = 0
    total_docs = 0

    def flush_buf(fh) -> None:
        nonlocal write_buf, total_tokens
        if write_buf:
            fh.write(np.array(write_buf, dtype=np.uint16).tobytes())
            total_tokens += len(write_buf)
            write_buf = []

    with open(tmp_path, "wb") as fh:
        fh.write(b" " * HDR_ROOM)
        for round_idx in range(n_rounds):
            target_frac = float(round_idx + 1) / float(n_rounds)
            for b in schedule:
                if b in exhausted:
                    continue
                round_cap = int(round(bucket_targets[b] * target_frac))
                it = bucket_iters[b]
                while bucket_done[b] < round_cap and total_tokens + len(write_buf) < shard_tokens:
                    try:
                        text = next(it)  # type: ignore[arg-type]
                    except StopIteration:
                        exhausted.add(b)
                        break
                    ids = tok.encode(text)
                    if not ids:
                        continue
                    write_buf.append(bos_id)
                    write_buf.extend(ids)
                    n_add = 1 + len(ids)
                    bucket_done[b] += n_add
                    domain_done[domain_of_bucket[b]] += n_add
                    total_docs += 1
                    if len(write_buf) >= CHUNK_TOKENS:
                        flush_buf(fh)
            tok.clear_cache()

        # 若某些桶中途耗尽，用同域仍活跃的桶补足该域余量，再全局补足
        while total_tokens + len(write_buf) < shard_tokens and len(exhausted) < len(schedule):
            progressed = False
            for b in schedule:
                if b in exhausted or total_tokens + len(write_buf) >= shard_tokens:
                    continue
                it = bucket_iters[b]
                try:
                    text = next(it)  # type: ignore[arg-type]
                except StopIteration:
                    exhausted.add(b)
                    continue
                ids = tok.encode(text)
                if not ids:
                    continue
                progressed = True
                write_buf.append(bos_id)
                write_buf.extend(ids)
                n_add = 1 + len(ids)
                bucket_done[b] += n_add
                domain_done[domain_of_bucket[b]] += n_add
                total_docs += 1
                if len(write_buf) >= CHUNK_TOKENS:
                    flush_buf(fh)
            if not progressed:
                break
        flush_buf(fh)

    _patch_npy_header(tmp_path, total_tokens)
    os.replace(tmp_path, out_path)
    tok.clear_cache()

    return {
        "shard": shard_id,
        "file": out_path.name,
        "skipped": False,
        "tokens": int(total_tokens),
        "docs": int(total_docs),
        "by_domain": domain_done,
        "by_bucket": bucket_done,
        "dt_s": time.perf_counter() - t0,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="生成 50M 本地代理四域均衡编码分片")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--out", default=None,
                        help="输出目录（默认 data/derived/loop-omni-50m-mix-<fingerprint>）")
    parser.add_argument("--total-tokens", type=int, default=268_435_456,
                        help="目标总 token 数（默认 256Mi = 268,435,456）")
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    raw_root = Path(args.raw_root)
    if not raw_root.is_dir():
        raise SystemExit(f"原始语料根目录不存在：{raw_root}")

    tok_dir = Path(args.tokenizer)
    if not tok_dir.is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    tok = load_tokenizer("bpe", tok_dir)

    if args.out is None:
        out_dir = PROJECT_ROOT / "data" / "derived" / f"loop-omni-50m-mix-{tok.fingerprint}"
    else:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    bucket_files: dict[str, list[str]] = {}
    for dom, spec in DOMAIN_SPEC.items():
        for b in spec["buckets"]:  # type: ignore[union-attr]
            b_dir = raw_root / b
            files = [str(p) for p in iter_corpus_files(b_dir, recursive=True)] if b_dir.is_dir() else []
            bucket_files[b] = files

    num_shards = max(1, int(args.shards))
    shard_tokens = max(1, int(args.total_tokens) // num_shards)
    workers = max(1, min(int(args.workers), num_shards))

    print(
        f"准备编码 {num_shards} 个均衡分片 | 每片约 {shard_tokens:,} tokens | "
        f"并发 {workers} 进程 | 输出 {out_dir}",
        flush=True,
    )

    t_all = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _build_one_shard,
                s,
                num_shards,
                shard_tokens,
                bucket_files,
                str(out_dir / f"shard_{s:03d}.npy"),
                str(tok_dir),
                bool(args.overwrite),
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
    total_tok = sum(r["tokens"] for r in results)
    total_docs = sum(r["docs"] for r in results)
    dom_sum: dict[str, int] = {dom: 0 for dom in DOMAIN_SPEC}
    bkt_sum: dict[str, int] = {}
    for r in results:
        for dom, v in (r.get("by_domain") or {}).items():
            dom_sum[dom] = dom_sum.get(dom, 0) + int(v)
        for b, v in (r.get("by_bucket") or {}).items():
            bkt_sum[b] = bkt_sum.get(b, 0) + int(v)

    manifest = {
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "bos_id": int(tok.bos_id),
        "total_tokens": total_tok,
        "total_docs": total_docs,
        "shards": len(results),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "by_domain": dom_sum,
        "domain_pct": {
            dom: round(100.0 * v / max(1, total_tok), 2)
            for dom, v in dom_sum.items()
        },
        "by_bucket": bkt_sum,
    }
    manifest_path = out_dir / "mix_manifest.json"
    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)

    print(
        f"编码完成：{total_tok:,} tokens（{total_docs:,} 篇文档）| "
        f"耗时 {manifest['elapsed_s']}s | 域占比 {manifest['domain_pct']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
