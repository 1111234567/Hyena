# -*- coding: utf-8 -*-
"""tok_encode 模块测试：单文件编码（BOS 拼接语义）/ 跳过逻辑 / 输入收集 / 端到端小语料。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.tokenizer import load_tokenizer
from src.tok_encode import collect_inputs, encode_file, main

TOK_DIR = str(Path(__file__).resolve().parents[1] / "assets" / "tokenizer" / "bpe-32k")


def _write_jsonl(path: Path, texts: list[str]) -> None:
    lines = [json.dumps({"text": t}, ensure_ascii=False) for t in texts]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _expected(texts: list[str]) -> list[int]:
    tok = load_tokenizer("bpe", TOK_DIR)
    ids: list[int] = []
    for t in texts:
        ids.append(tok.bos_id)
        ids.extend(tok.encode(t))
    return ids


def test_encode_file_bos_semantics(tmp_path):
    src = tmp_path / "a.jsonl"
    out = tmp_path / "a.npy"
    texts = ["机器学习与深度学习。", "小猫在窗边看雨。", "The quick brown fox."]
    _write_jsonl(src, texts)

    stats = encode_file(str(src), str(out), TOK_DIR, False)
    assert stats["skipped"] is False
    assert stats["docs"] == 3
    arr = np.load(out)
    assert arr.dtype == np.uint16
    assert arr.tolist() == _expected(texts)


def test_encode_file_skip_and_overwrite(tmp_path):
    src = tmp_path / "a.jsonl"
    out = tmp_path / "a.npy"
    _write_jsonl(src, ["测试文档。"])

    encode_file(str(src), str(out), TOK_DIR, False)
    stats = encode_file(str(src), str(out), TOK_DIR, False)
    assert stats["skipped"] is True
    assert stats["tokens"] > 0

    stats2 = encode_file(str(src), str(out), TOK_DIR, True)
    assert stats2["skipped"] is False


def test_collect_inputs(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.jsonl").write_text("{}\n", encoding="utf-8")
    (d / "b.jsonl").write_text("{}\n", encoding="utf-8")
    (d / "note.txt").write_text("x", encoding="utf-8")

    files = collect_inputs([str(d)])
    assert [f.name for f in files] == ["a.jsonl", "b.jsonl"]

    single = collect_inputs([str(d / "a.jsonl")])
    assert len(single) == 1

    both = collect_inputs([str(d), str(d / "a.jsonl")])
    assert len(both) == 2

    with pytest.raises(SystemExit):
        collect_inputs([str(d / "note.txt")])
    with pytest.raises(SystemExit):
        collect_inputs([str(tmp_path / "nope")])


def test_main_end_to_end(tmp_path, capsys):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_jsonl(corpus / "a.jsonl", ["机器学习。", "深度学习。"])
    _write_jsonl(corpus / "b.jsonl", ["模型训练。"])
    out = tmp_path / "out"

    main(["--input", str(corpus), "--out", str(out), "--workers", "2"])
    a = np.load(out / "a.npy")
    b = np.load(out / "b.npy")
    assert a.tolist() == _expected(["机器学习。", "深度学习。"])
    assert b.tolist() == _expected(["模型训练。"])

    main(["--input", str(corpus), "--out", str(out), "--workers", "2"])
    captured = capsys.readouterr()
    assert "跳过" in captured.out


def test_encode_file_segment_clearing_same_output(tmp_path):
    """段级清理不影响输出：小段长（多次清理）与不清理逐位一致。"""
    src = tmp_path / "a.jsonl"
    out_a = tmp_path / "a.npy"
    out_b = tmp_path / "b.npy"
    texts = [f"第{i}条：机器学习与深度学习模型训练。" for i in range(500)]
    _write_jsonl(src, texts)

    encode_file(str(src), str(out_a), TOK_DIR, False, segment_chars=0)
    encode_file(str(src), str(out_b), TOK_DIR, False, segment_chars=1000)
    a = np.load(out_a)
    b = np.load(out_b, mmap_mode="r")
    assert a.tolist() == _expected(texts)
    assert a.tolist() == b.tolist()
