# -*- coding: utf-8 -*-
"""BPE 词表训练入口。

用法：
    python -m src.tok_train --corpus <路径> [--corpus <路径> ...] \
        [--vocab-size 32768] [--max-chars 50000000] [--doc-cap 10000] \
        [--text-field text] [--out assets/tokenizer/bpe-32k]

--corpus 可给文件（.jsonl / .jsonl.gz / .parquet；其它文件整文件作文档）
或目录（递归取其下 *.jsonl / *.jsonl.gz / *.parquet）。相对路径按项目根解析。
"""
from __future__ import annotations

import argparse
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
    """按路径均分预算迭代文档：每条路径读至多 max_chars/len(paths) 字符。"""
    per_path = max(1, max_chars // len(paths))
    total = 0
    for p in paths:
        sub = 0
        for doc in iter_documents([p], doc_cap, text_field=text_field):
            sub += len(doc)
            total += len(doc)
            yield doc
            if sub >= per_path:
                break
        if total >= max_chars:
            break
    log(f"读取完成：实读 {total:,} 字符（max_chars={max_chars:,}，路径 {len(paths)} 条）")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练 BPE 词表")
    parser.add_argument("--corpus", action="append", required=True,
                        help="语料路径（文件或目录），可多次提供")
    parser.add_argument("--vocab-size", type=int, default=32768,
                        help="词表总大小（含特殊 token）")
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
        "out": str(out_dir),
    })

    log(f"语料路径：{[str(p) for p in paths]}")
    t0 = time.time()
    tokenizer = BPETokenizer.train(
        capped_documents(paths, args.doc_cap, args.max_chars, log,
                         text_field=args.text_field),
        vocab_size=args.vocab_size, log=log, min_count=args.min_count,
        log_every=args.log_every,
    )
    train_time = time.time() - t0
    log(f"训练完成：{train_time:.0f}s | vocab {tokenizer.vocab_size} | "
        f"merges {tokenizer.num_merges}")

    # 压缩率抽样（用读取到的前若干文档）
    sample = "".join(islice(
        iter_documents(paths, args.doc_cap, text_field=args.text_field), 50
    ))[:1_000_000]
    if sample:
        n_bytes = len(sample.encode("utf-8"))
        n_tokens = len(tokenizer.encode(sample))
        if n_tokens:
            log(f"样本压缩率：{n_bytes / n_tokens:.2f} 字节/token"
                f"（{n_bytes:,} 字节 -> {n_tokens:,} token）")

    path = tokenizer.save(out_dir)
    log(f"词表已保存：{path}")
    log(f"指纹：{tokenizer.fingerprint}")


if __name__ == "__main__":
    main()
