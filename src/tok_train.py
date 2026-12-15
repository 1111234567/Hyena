# -*- coding: utf-8 -*-
"""BPE / SuperBPE 词表训练入口。

用法：
    python -m src.tok_train --corpus <路径> [--corpus <路径> ...] \
        [--vocab-size 65536] [--superbpe-transition 57344] [--num-special 256] \
        [--max-chars 80000000] [--doc-cap 10000] \
        [--text-field text] [--out assets/tokenizer/superbpe-64k]

--corpus 可给文件（.jsonl / .jsonl.gz / .parquet；其它文件整文件作文档）
或目录（递归取其下 *.jsonl / *.jsonl.gz / *.parquet；多子目录时自动在子桶间均衡配额）。
相对路径按项目根解析。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Iterator

from .bpe import BPETokenizer
from .corpus_io import is_corpus_file, iter_corpus_files, iter_texts_from_file
from .experiment import write_job_record

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_progress_atomic(path: Path, payload: dict) -> None:
    """原子写入 progress.json（容忍 Windows 下看板并发读取造成的瞬时 PermissionError）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 4:
                tmp.unlink(missing_ok=True)
                return
            time.sleep(0.02)
        except OSError:
            tmp.unlink(missing_ok=True)
            return


def iter_documents(paths: list[Path], doc_cap: int,
                   text_field: str | None = None) -> Iterator[str]:
    """从一组路径（文件或目录）迭代文档文本。

    目录递归取其下 .jsonl / .jsonl.gz / .parquet；单文件按格式流式读取并截断到 doc_cap。
    """
    for p in paths:
        files = iter_corpus_files(p, recursive=True) if p.is_dir() else [p]
        for f in files:
            try:
                yield from iter_texts_from_file(
                    f, text_field=text_field, doc_cap=doc_cap
                )
            except ValueError:
                # 目录下混入无文本列的元数据 parquet 时跳过，不中断整体词表训练
                if p.is_dir() and is_corpus_file(f):
                    continue
                raise


def _file_has_readable_text(path: Path, text_field: str | None = None,
                            max_probe_lines: int = 64) -> bool:
    """快速探测 .jsonl/.jsonl.gz 头部若干行是否含可提取文本，避免空扫几十 GB 非标准分片（如 parallel）。"""
    low = path.name.lower()
    if not (low.endswith(".jsonl") or low.endswith(".jsonl.gz")):
        return True
    import gzip
    from .corpus_io import _extract_json_text

    opener = (gzip.open(path, "rt", encoding="utf-8", errors="replace")
              if low.endswith(".jsonl.gz")
              else open(path, encoding="utf-8", errors="replace"))
    try:
        with opener as fh:
            seen = 0
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                seen += 1
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    if seen >= max_probe_lines:
                        return False
                    continue
                if _extract_json_text(obj, text_field):
                    return True
                if seen >= max_probe_lines:
                    return False
    except OSError:
        return False
    return False


def _iter_files_safe(files: list[Path], doc_cap: int,
                     text_field: str | None = None) -> Iterator[str]:
    """流式读取指定文件列表，跳过无文本列的元数据 parquet 或无标准文本字段的 jsonl 子桶。"""
    yielded_any = False
    for idx, f in enumerate(files):
        if idx == 0 and not _file_has_readable_text(f, text_field=text_field):
            # 同子桶首片前 64 行均无标准文本字段，直接跳过该子桶避免无效解压
            return
        try:
            for doc in iter_texts_from_file(
                f, text_field=text_field, doc_cap=doc_cap
            ):
                yielded_any = True
                yield doc
        except ValueError:
            if is_corpus_file(f):
                if idx == 0 and not yielded_any:
                    return
                continue
            raise


def _split_sub_buckets(p: Path, text_field: str | None = None) -> list[list[Path]]:
    """若目录包含多个含语料文件的顶层子目录（如 code_starcoder_core/{c,cpp,python,...}），
    按子目录分组以便均衡配额；自动剔除首片无可读文本列的子桶，防止浪费预算。"""
    if not p.is_dir():
        return [[p]]
    sub_groups: list[list[Path]] = []
    top_files: list[Path] = []
    for child in sorted(p.iterdir()):
        if child.is_dir():
            sub_files = iter_corpus_files(child, recursive=True)
            if sub_files and _file_has_readable_text(sub_files[0], text_field=text_field):
                sub_groups.append(sub_files)
        elif child.is_file() and is_corpus_file(child):
            top_files.append(child)
    if top_files:
        sub_groups.append(top_files)
    if len(sub_groups) >= 2:
        return sub_groups
    if len(sub_groups) == 1:
        return sub_groups
    return [iter_corpus_files(p, recursive=True)]


def resolve_paths(raw: list[str]) -> list[Path]:
    """把命令行参数解析为路径列表（相对路径按项目根解析）。"""
    paths = []
    for item in raw:
        p = Path(item)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"语料路径不存在: {p}")
        paths.append(p)
    return paths


def capped_documents(paths: list[Path], doc_cap: int, max_chars: int,
                     log, text_field: str | None = None) -> Iterator[str]:
    """按路径均分预算迭代文档；若单路径含多子桶目录，自动在子桶间均衡抽样并回收未用配额。"""
    total = 0
    n_paths = len(paths)
    for idx, p in enumerate(paths):
        remaining_paths = n_paths - idx
        remaining_total = max_chars - total
        if remaining_total <= 0:
            break
        path_budget = max(1, remaining_total // remaining_paths)
        sub_groups = _split_sub_buckets(p, text_field=text_field)
        path_read = 0
        if len(sub_groups) == 1:
            files = sub_groups[0]
            if not files:
                continue
            source_iter = (
                _iter_files_safe(files, doc_cap, text_field=text_field)
                if p.is_dir()
                else iter_documents([p], doc_cap, text_field=text_field)
            )
            for doc in source_iter:
                path_read += len(doc)
                total += len(doc)
                yield doc
                if path_read >= path_budget or total >= max_chars:
                    break
        else:
            # 多子桶目录：将 path_budget 均分给各子桶，小桶或无文本桶的余量自动顺延给后续子桶
            n_subs = len(sub_groups)
            for s_idx, sub_files in enumerate(sub_groups):
                rem_subs = n_subs - s_idx
                rem_path = path_budget - path_read
                if rem_path <= 0 or total >= max_chars:
                    break
                sub_budget = max(1, rem_path // rem_subs)
                sub_read = 0
                for doc in _iter_files_safe(sub_files, doc_cap, text_field=text_field):
                    sub_read += len(doc)
                    path_read += len(doc)
                    total += len(doc)
                    yield doc
                    if sub_read >= sub_budget or path_read >= path_budget or total >= max_chars:
                        break
        if total >= max_chars:
            break
    log(f"读取完成：实读 {total:,} 字符（max_chars={max_chars:,}，路径 {len(paths)} 条）")


def _sample_compression_text(paths: list[Path], doc_cap: int,
                             text_field: str | None = None,
                             max_sample_chars: int = 1_000_000) -> str:
    """跨全部路径均衡抽取少量文档用于压缩率测算。"""
    per_path_docs = max(4, 80 // max(1, len(paths)))
    per_path_chars = max(10_000, max_sample_chars // max(1, len(paths)))
    chunks: list[str] = []
    total = 0
    for p in paths:
        sub = 0
        sub_groups = _split_sub_buckets(p, text_field=text_field)
        docs_collected = 0
        for grp in sub_groups:
            if not grp:
                continue
            src_iter = (
                _iter_files_safe(grp, doc_cap, text_field=text_field)
                if p.is_dir()
                else iter_documents([p], doc_cap, text_field=text_field)
            )
            for doc in islice(src_iter, per_path_docs - docs_collected):
                chunks.append(doc)
                sub += len(doc)
                total += len(doc)
                docs_collected += 1
                if docs_collected >= per_path_docs or sub >= per_path_chars or total >= max_sample_chars:
                    break
            if docs_collected >= per_path_docs or sub >= per_path_chars or total >= max_sample_chars:
                break
        if total >= max_sample_chars:
            break
    return "".join(chunks)[:max_sample_chars]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练 BPE / SuperBPE 词表")
    parser.add_argument("--corpus", action="append", required=True,
                        help="语料路径（文件或目录），可多次提供")
    parser.add_argument("--vocab-size", type=int, default=32768,
                        help="词表总大小（含特殊控制词，最大 65536）")
    parser.add_argument("--superbpe-transition", type=int, default=0,
                        help="SuperBPE Stage-2 切入 token id（0 为经典 BPE；64k 推荐 57344）")
    parser.add_argument("--num-special", type=int, default=1,
                        help="词表末尾预留的原生控制词槽数（经典为 1；64k SuperBPE 推荐 256）")
    parser.add_argument("--max-chars", type=int, default=50_000_000,
                        help="训练读取的最大字符数")
    parser.add_argument("--doc-cap", type=int, default=10000,
                        help="单文档截断字符数")
    parser.add_argument("--text-field", default=None,
                        help="显式指定文本列名/字段名（默认自动探测 text/content/段落）")
    parser.add_argument("--min-count", type=int, default=1,
                        help="pair 频次下限（低于则停止学习）")
    parser.add_argument("--log-every", type=int, default=1000,
                        help="每 N 个合并打印一行进度")
    parser.add_argument("--no-native", action="store_true",
                        help="禁用 C++ 原生加速，强制走纯 Python 兜底路径")
    parser.add_argument("--out", default="assets/tokenizer/bpe-32k",
                        help="词表输出目录（相对项目根）")
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    paths = resolve_paths(args.corpus)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    # 作业自述记录（进程自写——控制台据此发现作业；单一写者）
    out_dir.mkdir(parents=True, exist_ok=True)
    write_job_record(out_dir, type="tok_train", params={
        "corpus": str(paths[0]) if len(paths) == 1 else [str(p) for p in paths],
        "vocab_size": args.vocab_size,
        "max_chars": args.max_chars,
        "superbpe_transition": args.superbpe_transition,
        "num_special": args.num_special,
        "out": str(out_dir),
    })

    progress_path = out_dir / "progress.json"
    t0 = time.time()
    is_superbpe = args.superbpe_transition > 0
    total_merges_est = max(0, args.vocab_size - 256 - args.num_special)
    stage1_est = (
        max(0, args.superbpe_transition - 256) if is_superbpe else total_merges_est
    )
    stage2_est = max(0, total_merges_est - stage1_est) if is_superbpe else 0

    progress_state: dict = {
        "status": "reading",
        "stage": 0,
        "stage_label": "读取语料与预分块",
        "merges_done": 0,
        "total_merges": total_merges_est,
        "stage1_merges": stage1_est,
        "stage2_merges": stage2_est,
        "vocab_size": args.vocab_size,
        "chars_read": 0,
        "target_chars": args.max_chars,
        "merges_per_sec": 0.0,
        "elapsed_s": 0.0,
        "eta_s": None,
        "compression_bpt": None,
        "updated_at": t0,
    }
    _write_progress_atomic(progress_path, progress_state)

    def on_progress(ev: dict) -> None:
        now = time.time()
        progress_state.update(ev)
        progress_state["target_chars"] = args.max_chars
        progress_state["elapsed_s"] = round(now - t0, 2)
        progress_state["updated_at"] = now
        _write_progress_atomic(progress_path, progress_state)

    log(f"语料路径（共 {len(paths)} 条）：{[str(p) for p in paths]}")
    try:
        tokenizer = BPETokenizer.train(
            capped_documents(paths, args.doc_cap, args.max_chars, log,
                             text_field=args.text_field),
            vocab_size=args.vocab_size,
            log=log,
            min_count=args.min_count,
            log_every=args.log_every,
            superbpe_transition=args.superbpe_transition,
            num_special=args.num_special,
            progress_cb=on_progress,
            use_native=not args.no_native,
        )
        train_time = time.time() - t0
        log(
            f"训练完成：{train_time:.1f}s | version v{tokenizer.version} | "
            f"vocab {tokenizer.vocab_size} | merges {tokenizer.num_merges} "
            f"(s1={tokenizer.stage1_merges}, s2={tokenizer.stage2_merges}) | "
            f"special {tokenizer.num_special} (bos={tokenizer.bos_id})"
        )

        on_progress({
            "status": "saving",
            "stage": 2 if tokenizer.is_superbpe else 1,
            "stage_label": "保存词表与测算压缩率",
            "merges_done": tokenizer.num_merges,
            "total_merges": tokenizer.num_merges,
            "stage1_merges": tokenizer.stage1_merges,
            "stage2_merges": tokenizer.stage2_merges,
            "vocab_size": tokenizer.vocab_size,
            "merges_per_sec": round(tokenizer.num_merges / max(train_time, 1e-6), 2),
            "eta_s": 0.0,
        })

        # 多域均衡压缩率抽样
        compression_bpt: float | None = None
        sample = _sample_compression_text(
            paths, args.doc_cap, text_field=args.text_field
        )
        if sample:
            n_bytes = len(sample.encode("utf-8"))
            n_tokens = len(tokenizer.encode(sample))
            if n_tokens:
                compression_bpt = round(n_bytes / n_tokens, 4)
                log(
                    f"样本压缩率：{compression_bpt:.2f} 字节/token"
                    f"（{n_bytes:,} 字节 -> {n_tokens:,} token）"
                )

        path = tokenizer.save(out_dir)
        total_elapsed = time.time() - t0
        on_progress({
            "status": "done",
            "stage": 2 if tokenizer.is_superbpe else 1,
            "stage_label": "训练完成",
            "merges_done": tokenizer.num_merges,
            "total_merges": tokenizer.num_merges,
            "stage1_merges": tokenizer.stage1_merges,
            "stage2_merges": tokenizer.stage2_merges,
            "vocab_size": tokenizer.vocab_size,
            "merges_per_sec": round(tokenizer.num_merges / max(total_elapsed, 1e-6), 2),
            "eta_s": 0.0,
            "compression_bpt": compression_bpt,
        })
        log(f"词表已保存：{path}")
        log(f"指纹：{tokenizer.fingerprint}")
    except Exception as exc:
        on_progress({
            "status": "error",
            "stage_label": "训练出错",
            "error": str(exc),
        })
        raise


if __name__ == "__main__":
    main()
