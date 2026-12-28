# -*- coding: utf-8 -*-
"""统一语料文件发现与流式读取（.jsonl / .jsonl.gz / .parquet）。

设计要点：
- 零双倍落盘：支持直接流式读取 .parquet 与 .jsonl.gz，无需先转存 .jsonl；
- 自动字段识别：按 text → content → markdown → body 顺序探测，并兼容 MNBVC 的
  {"段落": [{"内容": ..., "是否重复": false}]} 结构；也可由 text_field 显式指定；
- 兼容既有目录：扁平目录保持原有输出名（a.jsonl → a.npy），嵌套子目录自动拼相对
  前缀避免同名分片覆盖。
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

DEFAULT_TEXT_FIELDS: tuple[str, ...] = ("text", "content", "markdown", "body")


def is_corpus_file(path: Path) -> bool:
    """是否为支持的语料分片（.jsonl / .jsonl.gz / .parquet；忽略临时/半成品）。"""
    name = path.name.lower()
    if name.endswith((".part", ".tmp")):
        return False
    return (name.endswith(".jsonl")
            or name.endswith(".jsonl.gz")
            or name.endswith(".parquet"))


def iter_corpus_files(path: Path, *, recursive: bool = True) -> list[Path]:
    """收集单个文件或目录下的全部语料分片（排序去重）。"""
    if path.is_file():
        return [path] if is_corpus_file(path) else []
    if not path.is_dir():
        return []
    it = path.rglob("*") if recursive else path.iterdir()
    files = [p for p in it if p.is_file() and is_corpus_file(p)]
    files.sort()
    return files


def strip_corpus_suffix(name: str) -> str:
    """去掉语料扩展名（含双后缀 .jsonl.gz）。"""
    low = name.lower()
    if low.endswith(".jsonl.gz"):
        return name[:-len(".jsonl.gz")]
    if low.endswith(".jsonl"):
        return name[:-len(".jsonl")]
    if low.endswith(".parquet"):
        return name[:-len(".parquet")]
    return Path(name).stem


def output_stem(src: Path, root: Path | None = None) -> str:
    """计算编码输出的 .npy 基名。

    扁平目录（src 就在 root 顶层）沿用原文件基名（如 a.jsonl -> a），
    嵌套目录拼相对目录前缀（如 python/train-00000.parquet -> python__train-00000），
    防止跨子目录同名分片相互覆盖。
    """
    base = strip_corpus_suffix(src.name)
    if root is not None and root.is_dir():
        try:
            rel_parent = src.resolve().parent.relative_to(root.resolve())
        except ValueError:
            rel_parent = Path()
        if rel_parent.parts:
            prefix = "__".join(rel_parent.parts)
            return f"{prefix}__{base}"
    return base


def _extract_json_text(obj: object, text_field: str | None) -> str | None:
    if not isinstance(obj, dict):
        return None
    if text_field is not None:
        val = obj.get(text_field)
        return val if isinstance(val, str) and val else None
    for key in DEFAULT_TEXT_FIELDS:
        val = obj.get(key)
        if isinstance(val, str) and val:
            return val
    # 兼容 MNBVC 嵌套段落格式（跳过重复段落）
    paras = obj.get("段落")
    if isinstance(paras, list) and paras:
        parts = []
        for item in paras:
            if not isinstance(item, dict):
                continue
            if item.get("是否重复") or item.get("是否跨文件重复"):
                continue
            content = item.get("内容")
            if isinstance(content, str) and content:
                parts.append(content)
        if parts:
            return "\n".join(parts)
    return None


def _pick_parquet_column(col_names: list[str], text_field: str | None,
                         path: Path) -> str:
    if text_field is not None:
        if text_field in col_names:
            return text_field
        raise ValueError(f"parquet 缺少指定文本列 {text_field!r}（现有列 {col_names}）：{path}")
    for key in DEFAULT_TEXT_FIELDS:
        if key in col_names:
            return key
    raise ValueError(
        f"parquet 缺少可识别文本列 {DEFAULT_TEXT_FIELDS}（现有列 {col_names}）：{path}"
    )


def iter_texts_from_file(path: Path, *, text_field: str | None = None,
                         doc_cap: int | None = None,
                         parquet_batch_size: int = 4096) -> Iterator[str]:
    """流式读取单个语料文件，逐文档产出非空字符串。"""
    low = path.name.lower()
    if low.endswith(".parquet"):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "读取 .parquet 语料需要安装 pyarrow（pip install pyarrow）"
            ) from exc
        pf = pq.ParquetFile(path)
        col = _pick_parquet_column(list(pf.schema_arrow.names), text_field, path)
        eff_batch = max(1, int(parquet_batch_size))
        try:
            if pf.num_row_groups > 0:
                rg0 = pf.metadata.row_group(0)
                if rg0.num_rows > 0 and rg0.total_byte_size > 0:
                    avg_row_bytes = rg0.total_byte_size / float(rg0.num_rows)
                    eff_batch = max(8, min(eff_batch, int((8 * 1024 * 1024) // max(1.0, avg_row_bytes))))
        except Exception:
            pass
        for batch in pf.iter_batches(batch_size=eff_batch, columns=[col], use_threads=False):
            vals = batch.column(0).to_pylist()
            del batch
            pa.default_memory_pool().release_unused()
            for val in vals:
                if isinstance(val, str) and val:
                    yield val[:doc_cap] if doc_cap else val
        return

    if low.endswith(".jsonl.gz") or low.endswith(".jsonl"):
        opener = (gzip.open(path, "rt", encoding="utf-8", errors="replace")
                  if low.endswith(".jsonl.gz")
                  else open(path, encoding="utf-8", errors="replace"))
        with opener as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = _extract_json_text(obj, text_field)
                if text:
                    yield text[:doc_cap] if doc_cap else text
        return

    # 其它纯文本文件：整文件作一篇文档（供 tok_train 玩具/单文件语料使用）
    text = path.read_text(encoding="utf-8")
    if text:
        yield text[:doc_cap] if doc_cap else text
