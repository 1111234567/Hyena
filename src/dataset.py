"""语料准备：原始文本 → 分词 → uint16 分片（离线管线）。

产物目录：data/derived/<语料名>-<分词器指纹>/
    train.npy / val.npy
目录名包含分词器指纹，换分词器会自动改用新目录，避免不同分词器的数据混用。
已存在时直接复用（缓存）。

一期语料为单文档（一个文本文件），验证集直接按 token 比例从尾部切出；
多文档语料的按文档边界划分随正式数据管线接入。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DataConfig


def prepare_corpus(data_cfg: DataConfig, tokenizer, project_root: Path) -> dict:
    """准备训练/验证分片，返回路径与长度信息。

    返回：{"train_path", "val_path", "train_tokens", "val_tokens", "derived_dir"}
    """
    corpus_path = Path(data_cfg.corpus)
    if not corpus_path.is_absolute():
        corpus_path = project_root / corpus_path
    if not corpus_path.exists():
        raise FileNotFoundError(f"语料文件不存在: {corpus_path}")

    out_dir = project_root / "data" / "derived" / f"{corpus_path.stem}-{tokenizer.fingerprint}"
    train_path = out_dir / "train.npy"
    val_path = out_dir / "val.npy"

    if train_path.exists() and val_path.exists():
        train_ids = np.load(train_path, mmap_mode="r")
        val_ids = np.load(val_path, mmap_mode="r")
        return {
            "train_path": train_path,
            "val_path": val_path,
            "train_tokens": int(len(train_ids)),
            "val_tokens": int(len(val_ids)),
            "derived_dir": out_dir,
        }

    text = corpus_path.read_text(encoding="utf-8")
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)
    if len(ids) < 1000:
        raise ValueError(f"语料过短（{len(ids)} token），至少需要 1000: {corpus_path}")

    n_val = int(round(len(ids) * data_cfg.val_fraction))
    if n_val < 1:
        raise ValueError("val_fraction 太小，验证集不足 1 个 token")
    train_ids = ids[: len(ids) - n_val]
    val_ids = ids[len(ids) - n_val:]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(train_path, train_ids)
    np.save(val_path, val_ids)

    return {
        "train_path": train_path,
        "val_path": val_path,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "derived_dir": out_dir,
    }
