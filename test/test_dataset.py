"""dataset 模块测试：encoded 产物目录装载（指纹校验 / 索引缓存 / val 切点）。"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from src.config import DataConfig
from src.dataset import EncodedCorpus, prepare_corpus
from src.tokenizer import ByteTokenizer

BOS = 256  # ByteTokenizer 的 BOS


def _write_encoded_dir(tmp_path, name: str, files_docs: list[list[int]], prefix: int = 1):
    """构造合成产物目录：files_docs = 各文件的文档 token 数列表（不含 BOS）。"""
    d = tmp_path / name
    d.mkdir()
    doc_id = prefix * 1000
    for i, docs in enumerate(files_docs):
        seq: list[int] = []
        for n in docs:
            seq.append(BOS)
            seq.extend(doc_id + j for j in range(n))
            doc_id += 1000
        np.save(d / f"f{i}.npy", np.array(seq, dtype=np.uint16))
    return d


def _cfg(path, frac: float = 0.3) -> DataConfig:
    return DataConfig(kind="byte", corpus=str(path), val_fraction=frac, tokenizer_dir=None)


def test_encoded_prepare_and_val_cut(tmp_path):
    """均匀文档：val 切点落在文档边界，token 数精确。"""
    # 3 文件 × 10 篇 × （BOS+5） = 180 token；val_fraction=0.3 → target 54 = 尾部 9 篇
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[5] * 10, [5] * 10, [5] * 10])
    tok = ByteTokenizer()
    data = prepare_corpus(_cfg(root), tok, tmp_path)
    assert data["kind"] == "encoded"
    assert data["total_docs"] == 30
    assert data["total_tokens"] == 180
    assert data["val_start_doc"] == 21          # 尾部 9 篇（30-9）
    assert data["val_tokens"] == 54
    assert data["train_tokens"] == 126
    # 索引缓存与 BOS 数组就位
    idx = root / "doc_index"
    assert (idx / "meta.json").is_file()
    assert (idx / "f0.bos.npy").is_file()
    meta = json.loads((idx / "meta.json").read_text(encoding="utf-8"))
    assert [r["docs"] for r in meta["files"]] == [10, 10, 10]


def test_encoded_val_cut_uneven(tmp_path):
    """非均匀文档：切点仍在文档边界。"""
    # 单文件 4 篇：长度（含 BOS）3, 6, 2, 4 → 总 15；val_fraction=0.4 → target 6
    # 尾部回数：4 → 6（doc2+doc3）→ 切点落在 doc2（全局序 2）
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[2, 5, 1, 3]])
    tok = ByteTokenizer()
    data = prepare_corpus(_cfg(root, 0.4), tok, tmp_path)
    assert data["val_start_doc"] == 2
    assert data["val_tokens"] == 6
    assert data["train_tokens"] == 9


def test_encoded_locate_and_read(tmp_path):
    """EncodedCorpus 的跨文件定位与文档读取。"""
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[5] * 10, [5] * 10, [5] * 10])
    tok = ByteTokenizer()
    data = prepare_corpus(_cfg(root), tok, tmp_path)
    corpus: EncodedCorpus = data["corpus"]
    assert corpus.locate(0) == (0, 0)
    assert corpus.locate(9) == (0, 9)
    assert corpus.locate(10) == (1, 0)
    assert corpus.locate(29) == (2, 9)
    doc = corpus.read_doc(1, 0)
    assert doc[0] == BOS and len(doc) == 6
    assert corpus.doc_len(2, 9) == 6


def test_encoded_fingerprint_mismatch(tmp_path):
    """目录名指纹与词表不一致 → 报错（防混用）。"""
    root = _write_encoded_dir(tmp_path, "toy-other", [[5]])
    tok = ByteTokenizer()
    with pytest.raises(ValueError, match="指纹不一致"):
        prepare_corpus(_cfg(root), tok, tmp_path)


def test_encoded_tmp_leftover(tmp_path):
    """残留 .tmp 分片 → 报错（编码未收尾）。"""
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[5]])
    (root / "f9.npy.tmp").write_bytes(b"x")
    tok = ByteTokenizer()
    with pytest.raises(ValueError, match="未完成"):
        prepare_corpus(_cfg(root), tok, tmp_path)


def test_encoded_index_rebuild_on_change(tmp_path):
    """分片被改动（mtime 变化）→ 索引重建。"""
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[5] * 10])
    tok = ByteTokenizer()
    prepare_corpus(_cfg(root), tok, tmp_path)
    meta_path = root / "doc_index" / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8"))["files"][0]["mtime"]
    f0 = root / "f0.npy"
    st = f0.stat()
    os.utime(f0, (st.st_atime, st.st_mtime + 100.0))
    prepare_corpus(_cfg(root), tok, tmp_path)
    new = json.loads(meta_path.read_text(encoding="utf-8"))["files"][0]["mtime"]
    assert new != old


def test_encoded_index_reused(tmp_path):
    """未变化时复用索引：两次装载结果一致。"""
    root = _write_encoded_dir(tmp_path, "toy-byte-v1", [[5] * 10, [3] * 10])
    tok = ByteTokenizer()
    a = prepare_corpus(_cfg(root), tok, tmp_path)
    b = prepare_corpus(_cfg(root), tok, tmp_path)
    assert a["val_start_doc"] == b["val_start_doc"]
    assert a["total_tokens"] == b["total_tokens"]
