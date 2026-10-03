# -*- coding: utf-8 -*-
"""console_data 模块测试：数据源登记 / 产物扫描 / 词表扫描 / 磁盘 / 阶段推导。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import console_data as cd
from src.bpe import BPETokenizer

PROJECT = Path(__file__).resolve().parents[1]
TOK_DIR = PROJECT / "assets" / "tokenizer" / "bpe-32k"


def _write_npy(path: Path, n: int) -> None:
    np.save(path, np.zeros(n, dtype=np.uint16))


# ---------------------------------------------------------------------------
# 数据源登记
# ---------------------------------------------------------------------------

def test_sources_roundtrip(tmp_path):
    console = tmp_path / "console"
    assert cd.load_sources(console) == []

    src_dir = tmp_path / "corpus"
    src_dir.mkdir()
    (src_dir / "a.jsonl").write_text("{}\n", encoding="utf-8")
    (src_dir / "b.jsonl").write_text("{}\n", encoding="utf-8")
    (src_dir / "note.txt").write_text("x", encoding="utf-8")

    s = cd.add_source(console, "demo", str(src_dir))
    assert s["name"] == "demo"
    sources = cd.load_sources(console)
    assert len(sources) == 1 and sources[0]["path"] == str(src_dir)

    with pytest.raises(ValueError):
        cd.add_source(console, "demo", str(tmp_path))          # 重名
    with pytest.raises(ValueError):
        cd.add_source(console, "demo2", str(src_dir))          # 重复路径
    with pytest.raises(ValueError):
        cd.add_source(console, "rel", "relative/path")         # 非绝对路径
    with pytest.raises(ValueError):
        cd.add_source(console, "bad:name", str(tmp_path))      # 非法名称

    info = cd.describe_source(sources[0])
    assert info["exists"] is True
    assert info["n_files"] == 2                                 # 只数 .jsonl
    assert info["total_bytes"] > 0

    assert cd.remove_source(console, "demo") is True
    assert cd.remove_source(console, "demo") is False
    assert cd.load_sources(console) == []


def test_describe_source_missing(tmp_path):
    info = cd.describe_source({"name": "gone", "path": str(tmp_path / "nope")})
    assert info["exists"] is False
    assert info["n_files"] == 0


# ---------------------------------------------------------------------------
# 编码产物
# ---------------------------------------------------------------------------

def test_scan_derived_statuses(tmp_path):
    data = tmp_path / "derived"
    d1 = data / "prod-a"
    d1.mkdir(parents=True)
    _write_npy(d1 / "p1.npy", 100)
    _write_npy(d1 / "p2.npy", 200)
    (d1 / "job.json").write_text(json.dumps(
        {"type": "encode", "params": {"total": 2}}), encoding="utf-8")

    d2 = data / "prod-b"
    d2.mkdir()
    _write_npy(d2 / "x.npy", 50)

    d3 = data / "void"
    d3.mkdir()

    out = {r["name"]: r for r in cd.scan_derived(data)}
    assert out["prod-a"]["count"] == 2 and out["prod-a"]["tokens"] == 300
    assert out["prod-a"]["status"] == "complete"
    assert out["prod-b"]["status"] == "ready"        # 无目标数记录：完整性未知，标「就绪」
    assert out["void"]["status"] == "empty"

    out2 = {r["name"]: r for r in cd.scan_derived(data, jobs_list=[{
        "type": "encode", "name": "prod-a", "alive": True,
        "params": {"total": 2}}])}
    assert out2["prod-a"]["status"] == "running"


def test_scan_derived_partial(tmp_path):
    data = tmp_path / "derived"
    d1 = data / "part"
    d1.mkdir(parents=True)
    _write_npy(d1 / "a.npy", 10)
    (d1 / "job.json").write_text(json.dumps(
        {"type": "encode", "params": {"total": 3}}), encoding="utf-8")
    out = {r["name"]: r for r in cd.scan_derived(data)}
    assert out["part"]["status"] == "partial"


def test_read_derived_detail_and_refs(tmp_path):
    data = tmp_path / "derived"
    d = data / "toy-corpus-byte-v1"
    d.mkdir(parents=True)
    _write_npy(d / "train.npy", 10)
    _write_npy(d / "val.npy", 5)

    runs = tmp_path / "runs"
    r1 = runs / "run-a"
    r1.mkdir(parents=True)
    (r1 / "config.json").write_text(json.dumps(
        {"data": {"corpus": "assets/toy-corpus.txt"}}), encoding="utf-8")
    r2 = runs / "run-b"
    r2.mkdir()
    (r2 / "config.json").write_text(json.dumps(
        {"data": {"corpus": "other.txt"}}), encoding="utf-8")

    detail = cd.read_derived_detail(data, "toy-corpus-byte-v1", runs_dir=runs)
    assert detail is not None
    assert [f["name"] for f in detail["files"]] == ["train.npy", "val.npy"]
    assert detail["files"][0]["tokens"] == 10
    assert detail["references"] == ["run-a"]

    assert cd.read_derived_detail(data, "..") is None
    assert cd.read_derived_detail(data, "a/b") is None
    assert cd.read_derived_detail(data, "nonexist") is None


# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------

def test_scan_tokenizers_matches_bpe(tmp_path):
    out = cd.scan_tokenizers(TOK_DIR.parent)
    bpe32k = next(t for t in out if t["name"] == "bpe-32k")
    real = BPETokenizer.load(TOK_DIR)
    assert bpe32k["fingerprint"] == real.fingerprint
    assert bpe32k["vocab_size"] == real.vocab_size
    assert bpe32k["n_merges"] == real.num_merges
    assert bpe32k["bos_id"] == real.bos_id

    # 损坏的 tokenizer.json 不炸
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "tokenizer.json").write_text("not json", encoding="utf-8")
    out2 = cd.scan_tokenizers(tmp_path)
    assert out2[0].get("error")


# ---------------------------------------------------------------------------
# 磁盘 / 路径 / 阶段
# ---------------------------------------------------------------------------

def test_disk_usage(tmp_path):
    assert cd.disk_usage([]) == []
    out = cd.disk_usage([PROJECT])
    assert len(out) == 1
    assert out[0]["total"] > 0 and out[0]["free"] >= 0
    # 同盘去重
    out2 = cd.disk_usage([PROJECT, PROJECT / "src"])
    assert len(out2) == 1


def test_resolve_new_child(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    assert cd.resolve_new_child(base, "new-one") == base / "new-one"
    assert cd.resolve_new_child(base, "..") is None
    assert cd.resolve_new_child(base, "a/b") is None
    assert cd.resolve_new_child(base, "bad:name") is None
    assert cd.resolve_new_child(base, "") is None
    assert cd.resolve_child(base, "missing") is None


def test_stages_overview():
    stages = cd.stages_overview(
        tokenizers=[{"name": "x"}], derived=[{"tokens": 100}], n_runs=2,
        jobs_list=[{"type": "encode", "alive": True}])
    by = {s["key"]: s for s in stages}
    assert by["bpe"]["status"] == "ready"
    assert by["pretrain"]["status"] == "running"
    assert by["post"]["status"] == "planned"

    stages2 = cd.stages_overview(tokenizers=[], derived=[], n_runs=0, jobs_list=[])
    by2 = {s["key"]: s for s in stages2}
    assert by2["bpe"]["status"] == "empty"
    assert by2["pretrain"]["status"] == "empty"


def test_resolve_derived_tokenizer(tmp_path):
    """产物词表解析：job.json 优先；回退目录名尾部与词表指纹匹配。"""
    tok_dir = tmp_path / "tokenizers"
    sub = tok_dir / "bpe-32k"
    sub.mkdir(parents=True)
    (sub / "tokenizer.json").write_text(
        json.dumps({"vocab_size": 257, "merges": [[0, 1], [2, 3]]}), encoding="utf-8")
    fp = cd._fingerprint_from_tokenizer_json(sub / "tokenizer.json")
    assert fp and fp.startswith("bpe-257-")

    d = tmp_path / "derived" / f"corpus-{fp}"
    d.mkdir(parents=True)
    assert cd.resolve_derived_tokenizer(d, tok_dir) == sub

    d2 = tmp_path / "derived" / "corpus-other"
    d2.mkdir(parents=True)
    assert cd.resolve_derived_tokenizer(d2, tok_dir) is None
    assert cd.resolve_derived_tokenizer(d2, None) is None

    (d2 / "job.json").write_text(
        json.dumps({"params": {"tokenizer": str(sub)}}), encoding="utf-8")
    assert cd.resolve_derived_tokenizer(d2, tok_dir) == sub
