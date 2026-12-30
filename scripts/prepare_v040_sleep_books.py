# -*- coding: utf-8 -*-
"""为 Loop-Omni v0.4.0 Phase 3A 全网睡眠与长程 TBTT 构建整本无截断长书二进制包。

设计要点：
1. 整本保留章节连续性（绝不按 4k 切碎打散）：每本书以 `[BOS] + ids + [EOS]` 顺序写入
   `tokens.bin` (`uint16`)，并记录精确 `books_index.bin` (`SLEEP_BOOK_INDEX_DTYPE`)；
2. 多源配比（默认 80% 哈佛精洗整本长书 + 15% DOAB 现代同行评审专著 + 5% LibreTexts/Pressbooks
   现代开放教材），仅保留 `>= min_book_tokens`（默认 8,192 tok）的真正长书，单本上限 `max_book_tokens`
   （默认 524,288 tok，防超长百科垄断）；
3. 严格整本书级去重与 `train / val` 切分（默认 95% / 5%），同一本书绝不同时出现在训练集与验证集；
4. 多进程并行分词 + 零拷贝 `tokens.bin` 顺序落盘 + 完整性/零泄漏/配比门禁校验。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_prep import _get_worker_tokenizer, is_degenerate_text  # noqa: E402
from src.mm_dataloader import BOS_ID, EOS_ID  # noqa: E402
from src.sleep_books import (  # noqa: E402
    SLEEP_BOOK_INDEX_DTYPE,
    SLEEP_BOOK_SOURCE_TO_ID,
    SLEEP_BOOKS_FORMAT,
)
from src.tokenizer import load_tokenizer  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_RAW_ROOT = Path(r"F:\数据集\loop_omni_corpus\raw")
DEFAULT_TOKENIZER = PROJECT_ROOT / "assets" / "tokenizer" / "superbpe-64k"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.4.0-sleep-books"

DEFAULT_SOURCE_WEIGHTS: dict[str, float] = {
    "books_harvard_en": 0.80,
    "books_modern_doab": 0.15,
    "books_modern_libretexts": 0.025,
    "books_modern_pressbooks": 0.025,
}


def _book_hash64(text: str) -> int:
    head = text[:2048].encode("utf-8", errors="ignore")
    return int.from_bytes(hashlib.blake2b(head, digest_size=8).digest(), "little", signed=False)


def _encode_one_source_file(
    file_path_str: str,
    source_name: str,
    tmp_bin_str: str,
    tok_kind: str,
    tok_dir: str | None,
    min_book_tokens: int,
    max_book_tokens: int,
    token_budget: int,
) -> dict[str, Any]:
    """Worker：流式读取单个长书分片，完整分词并写入临时 uint16 二进制块（零大对象 IPC）。"""
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    fp = Path(file_path_str)
    tmp_bin = Path(tmp_bin_str)
    tok = _get_worker_tokenizer(tok_kind, tok_dir)
    bos_id = int(tok.bos_id)
    eos_id = int(EOS_ID) if tok_kind == "bpe" else int(tok.bos_id)
    src_id = SLEEP_BOOK_SOURCE_TO_ID[source_name]

    # 粗略字符下限/上限（避免对过短文本或超 3M 字符百科做无效全量分词）
    min_chars = max(512, int(min_book_tokens * 2.2))
    max_chars_cap = int(max_book_tokens * 6)

    records: list[tuple[int, int, int, int, int]] = []  # (local_off, tok_len, src_id, year, bhash)
    cur_off = 0
    seen_hashes: set[int] = set()
    skipped_short = 0
    skipped_degen = 0

    def _iter_entries():
        low = fp.name.lower()
        if low.endswith(".parquet"):
            pf = pq.ParquetFile(fp)
            cols = list(pf.schema_arrow.names)
            want = ["text"] + (["year"] if "year" in cols else [])
            for batch in pf.iter_batches(batch_size=32, columns=want):
                d = batch.to_pydict()
                yrs = d.get("year") or [-1] * len(d["text"])
                for txt, yr in zip(d["text"], yrs):
                    if isinstance(txt, str) and len(txt) >= min_chars:
                        yield txt, (int(yr) if yr is not None else -1)
        elif low.endswith(".jsonl.gz") or low.endswith(".jsonl"):
            opener = gzip.open if low.endswith(".jsonl.gz") else open
            with opener(fp, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text")
                    if isinstance(txt, str) and len(txt) >= min_chars:
                        yield txt, -1

    with open(tmp_bin, "wb") as fh:
        for txt, yr in _iter_entries():
            if cur_off >= token_budget:
                break
            work = txt[:max_chars_cap] if len(txt) > max_chars_cap else txt
            # 首段快速退化过滤（避免把整本扫描乱码混进睡眠训练集）
            if is_degenerate_text(work[:16384], "en") is not None:
                skipped_degen += 1
                continue
            bh = _book_hash64(work)
            if bh in seen_hashes:
                continue
            seen_hashes.add(bh)

            # 按 32k 字符分片分词再拼回整本，避免超长单字符串 BPE 峰值内存暴涨
            ids: list[int] = [bos_id]
            body_cap = max_book_tokens - 2
            for pos in range(0, len(work), 32768):
                piece_ids = tok.encode(work[pos : pos + 32768])
                if bos_id in piece_ids:
                    piece_ids = [x for x in piece_ids if x != bos_id]
                ids.extend(piece_ids)
                if len(ids) - 1 >= body_cap:
                    ids = ids[: body_cap + 1]
                    break
            ids.append(eos_id)
            n_tok = len(ids)
            if n_tok < min_book_tokens:
                skipped_short += 1
                continue

            arr = np.asarray(ids, dtype=np.uint16)
            fh.write(arr.tobytes())
            records.append((cur_off, n_tok, src_id, max(-1, min(32000, yr)), bh))
            cur_off += n_tok
            if (len(records) & 31) == 0 and hasattr(tok, "clear_cache"):
                tok.clear_cache()

    if hasattr(tok, "clear_cache"):
        tok.clear_cache()

    return {
        "file": fp.name,
        "source": source_name,
        "tmp_bin": str(tmp_bin),
        "tokens": cur_off,
        "books": len(records),
        "records": records,
        "skipped_short": skipped_short,
        "skipped_degen": skipped_degen,
        "dt_s": round(time.perf_counter() - t0, 2),
    }


def build_sleep_books_corpus(
    *,
    raw_root: Path = DEFAULT_RAW_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    tok_kind: str = "bpe",
    tok_dir: Path | None = DEFAULT_TOKENIZER,
    total_tokens: int = 2_000_000_000,
    min_book_tokens: int = 8_192,
    max_book_tokens: int = 524_288,
    val_fraction: float = 0.05,
    seed: int = 42,
    workers: int = 12,
    source_weights: dict[str, float] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    raw_root = Path(raw_root)
    out_dir = Path(out_dir)
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_workers"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    weights = dict(source_weights or DEFAULT_SOURCE_WEIGHTS)
    tok = load_tokenizer(tok_kind, tok_dir)
    tok_dir_str = str(tok_dir) if tok_dir is not None else None

    # 发现各源桶文件并按比例分配预算（缺桶自动重归一，保留真实可用源）
    src_files: dict[str, list[Path]] = {}
    for sname in list(weights.keys()):
        sdir = raw_root / sname
        if not sdir.is_dir():
            del weights[sname]
            continue
        fs = sorted(
            p for p in sdir.iterdir()
            if p.is_file() and (p.name.endswith(".parquet") or p.name.endswith(".jsonl.gz") or p.name.endswith(".jsonl"))
        )
        if not fs:
            del weights[sname]
            continue
        src_files[sname] = fs
    if not src_files:
        raise FileNotFoundError(f"未在 {raw_root} 找到任何长书源桶")

    w_sum = sum(weights.values())
    norm_w = {k: v / w_sum for k, v in weights.items()}

    # 构造并发任务列表：每个文件配额带 1.25x 安全余量，最后精准截满目标并打乱书序
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    jobs: list[tuple[str, str, str, int]] = []
    job_id = 0
    for sname, fs in src_files.items():
        s_target = int(round(total_tokens * norm_w[sname]))
        # 均匀抽选文件覆盖早/中/晚分片
        order = list(range(len(fs)))
        rng.shuffle(order)
        # 按经验每文件约产出量估算需要处理的文件数，多给 1.5x 文件兜底
        est_per_file = 120_000_000 if sname == "books_harvard_en" else (
            35_000_000 if sname == "books_modern_doab" else 2_000_000
        )
        n_pick = min(len(fs), max(2, int(np.ceil((s_target * 1.45) / est_per_file))))
        picked = [fs[i] for i in order[:n_pick]]
        per_file_budget = max(min_book_tokens * 2, int(np.ceil((s_target * 1.25) / len(picked))))
        for fp in picked:
            tmp_bin = tmp_dir / f"w_{job_id:04d}.bin"
            jobs.append((str(fp), sname, str(tmp_bin), per_file_budget))
            job_id += 1

    eff_workers = max(1, min(int(workers), len(jobs)))
    print(
        f"[sleep-books] 目标 {total_tokens:,} tok | 源配比 { {k: round(v, 3) for k, v in norm_w.items()} } | "
        f"任务 {len(jobs)} 文件 | workers={eff_workers} | min={min_book_tokens} max={max_book_tokens}",
        flush=True,
    )

    worker_res: list[dict[str, Any]] = []
    if eff_workers == 1:
        for fp_s, sname, tbin, bud in jobs:
            r = _encode_one_source_file(
                fp_s, sname, tbin, tok_kind, tok_dir_str, min_book_tokens, max_book_tokens, bud
            )
            worker_res.append(r)
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            futs = [
                ex.submit(
                    _encode_one_source_file,
                    fp_s, sname, tbin, tok_kind, tok_dir_str, min_book_tokens, max_book_tokens, bud,
                )
                for fp_s, sname, tbin, bud in jobs
            ]
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                worker_res.append(r)
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    cum_tok = sum(x["tokens"] for x in worker_res)
                    cum_bk = sum(x["books"] for x in worker_res)
                    print(
                        f"  [{done:3d}/{len(jobs)}] cum={cum_tok/1e9:.3f}B tok ({cum_bk:,} books) | "
                        f"last={r['source']}/{r['file']} ({r['books']}b, {r['dt_s']}s)",
                        flush=True,
                    )

    # 按源桶聚合候选书，做全局书级去重 + 按源预算截取 + 确定性打乱 + 严格整书 95/5 切分
    by_source: dict[str, list[tuple[Path, int, int, int, int, int]]] = {k: [] for k in norm_w}
    global_seen: set[int] = set()
    dup_books = 0
    for r in worker_res:
        tpath = Path(r["tmp_bin"])
        sname = r["source"]
        for loc_off, n_tok, src_id, yr, bh in r["records"]:
            if bh in global_seen:
                dup_books += 1
                continue
            global_seen.add(bh)
            by_source[sname].append((tpath, loc_off, n_tok, src_id, yr, bh))

    selected: list[tuple[Path, int, int, int, int, int]] = []
    source_tok_actual: dict[str, int] = {}
    source_bk_actual: dict[str, int] = {}
    # 若某小源不足目标，将余量补给 books_harvard_en（确保总量精确达标）
    shortfall = 0
    ordered_sources = [k for k in norm_w if k != "books_harvard_en"] + (
        ["books_harvard_en"] if "books_harvard_en" in norm_w else []
    )
    for sname in ordered_sources:
        items = by_source[sname]
        rng.shuffle(items)
        cap = int(round(total_tokens * norm_w[sname])) + (shortfall if sname == ordered_sources[-1] else 0)
        acc = 0
        cnt = 0
        for item in items:
            selected.append(item)
            acc += item[2]
            cnt += 1
            if acc >= cap:
                break
        source_tok_actual[sname] = acc
        source_bk_actual[sname] = cnt
        if acc < cap:
            shortfall += (cap - acc)

    rng.shuffle(selected)
    if len(selected) < 4:
        raise RuntimeError(f"有效整本长书过少（仅 {len(selected)} 本），无法构建 train/val 切分")

    # 严格按整本书切分 train (0) / val (1)，保证零书本泄漏
    tot_sel_tok = sum(it[2] for it in selected)
    val_tok_target = max(min_book_tokens * 2, int(round(tot_sel_tok * float(val_fraction))))
    val_acc = 0
    splits: list[int] = [0] * len(selected)
    # 末尾整本划入 val，至少保留 2 本在 train、2 本在 val
    for idx in range(len(selected) - 1, 1, -1):
        splits[idx] = 1
        val_acc += selected[idx][2]
        if val_acc >= val_tok_target and (len(selected) - idx) >= 2:
            break

    # 顺序流式合并进最终 tokens.bin 与 books_index.bin
    tok_tmp = out_dir / "tokens.bin.tmp"
    idx_tmp = out_dir / "books_index.bin.tmp"
    index_rows: list[tuple[int, int, int, int, int, int]] = []
    cur_global = 0
    open_fhs: dict[Path, Any] = {}
    try:
        with open(tok_tmp, "wb") as out_fh:
            for (tpath, loc_off, n_tok, src_id, yr, bh), sp in zip(selected, splits):
                rfh = open_fhs.get(tpath)
                if rfh is None:
                    rfh = open(tpath, "rb")
                    open_fhs[tpath] = rfh
                rfh.seek(loc_off * 2)
                raw_bytes = rfh.read(n_tok * 2)
                if len(raw_bytes) != n_tok * 2:
                    raise RuntimeError(f"临时块读取截断: {tpath}")
                out_fh.write(raw_bytes)
                index_rows.append((cur_global, n_tok, src_id, sp, yr, bh))
                cur_global += n_tok
    finally:
        for rfh in open_fhs.values():
            rfh.close()

    idx_arr = np.array(index_rows, dtype=SLEEP_BOOK_INDEX_DTYPE)
    idx_arr.tofile(idx_tmp)
    os.replace(tok_tmp, out_dir / "tokens.bin")
    os.replace(idx_tmp, out_dir / "books_index.bin")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 终验门禁：字节精确对齐 + train/val 书本哈希零交集
    tok_file_sz = (out_dir / "tokens.bin").stat().st_size
    idx_file_sz = (out_dir / "books_index.bin").stat().st_size
    train_mask = idx_arr["split"] == 0
    val_mask = idx_arr["split"] == 1
    train_hashes = set(idx_arr["book_hash"][train_mask].tolist())
    val_hashes = set(idx_arr["book_hash"][val_mask].tolist())
    zero_leak = train_hashes.isdisjoint(val_hashes)
    size_ok = (tok_file_sz == cur_global * 2) and (idx_file_sz == len(idx_arr) * SLEEP_BOOK_INDEX_DTYPE.itemsize)
    vol_ok = cur_global >= int(0.90 * total_tokens)
    gate_passed = bool(zero_leak and size_ok and vol_ok and int(train_mask.sum()) >= 2 and int(val_mask.sum()) >= 2)

    lens = idx_arr["tok_len"].astype(np.int64)
    idx_sha = hashlib.sha256((out_dir / "books_index.bin").read_bytes()).hexdigest()
    manifest = {
        "format": SLEEP_BOOKS_FORMAT,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "bos_id": int(tok.bos_id),
        "eos_id": int(EOS_ID) if tok_kind == "bpe" else int(tok.bos_id),
        "total_tokens": int(cur_global),
        "train_tokens": int(lens[train_mask].sum()),
        "val_tokens": int(lens[val_mask].sum()),
        "total_books": int(len(idx_arr)),
        "train_books": int(train_mask.sum()),
        "val_books": int(val_mask.sum()),
        "dedup_dropped_books": int(dup_books),
        "disk_bytes": int(tok_file_sz + idx_file_sz),
        "disk_gib": round((tok_file_sz + idx_file_sz) / (1024.0 ** 3), 4),
        "by_source_tokens": source_tok_actual,
        "by_source_books": source_bk_actual,
        "book_len_percentiles": {
            "min": int(lens.min()),
            "p10": int(round(float(np.percentile(lens, 10)))),
            "p50": int(round(float(np.percentile(lens, 50)))),
            "p90": int(round(float(np.percentile(lens, 90)))),
            "max": int(lens.max()),
            "mean": round(float(lens.mean()), 1),
        },
        "config": {
            "target_tokens": int(total_tokens),
            "min_book_tokens": int(min_book_tokens),
            "max_book_tokens": int(max_book_tokens),
            "val_fraction": float(val_fraction),
            "seed": int(seed),
            "source_weights": norm_w,
        },
        "books_index_sha256": idx_sha,
        "checks": {
            "zero_train_val_book_leak": bool(zero_leak),
            "binary_size_exact": bool(size_ok),
            "volume_ge_90pct": bool(vol_ok),
        },
        "gate_passed": gate_passed,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }

    mpath = out_dir / "manifest.json"
    mtmp = mpath.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(mtmp, mpath)

    print(
        f"[sleep-books] DONE: {cur_global:,} tok ({len(idx_arr):,} books: train={manifest['train_books']:,} / "
        f"val={manifest['val_books']:,}) | p50={manifest['book_len_percentiles']['p50']:,} tok | "
        f"{manifest['disk_gib']:.3f} GiB | gate_passed={gate_passed} | {manifest['elapsed_s']}s",
        flush=True,
    )
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="构建 Loop-Omni v0.4.0 Phase 3A 整本无截断跨章睡眠长书语料包")
    ap.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    ap.add_argument("--tokenizer-kind", default="bpe", choices=["bpe", "byte"])
    ap.add_argument("--total-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--min-book-tokens", type=int, default=8_192)
    ap.add_argument("--max-book-tokens", type=int, default=524_288)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    tok_dir = Path(args.tokenizer) if args.tokenizer_kind == "bpe" else None
    manifest = build_sleep_books_corpus(
        raw_root=Path(args.raw_root),
        out_dir=Path(args.out),
        tok_kind=args.tokenizer_kind,
        tok_dir=tok_dir,
        total_tokens=args.total_tokens,
        min_book_tokens=args.min_book_tokens,
        max_book_tokens=args.max_book_tokens,
        val_fraction=args.val_fraction,
        seed=args.seed,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    if not manifest["gate_passed"]:
        raise SystemExit(f"睡眠长书语料门禁未通过: {manifest['checks']}")


if __name__ == "__main__":
    main()
