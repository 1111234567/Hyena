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


def test_describe_source_formats_buckets_and_cache(tmp_path):
    import gzip

    root = tmp_path / "omni"
    b1 = root / "zh_fine"
    b2 = root / "en_web"
    b1.mkdir(parents=True)
    b2.mkdir(parents=True)
    (b1 / "a.jsonl").write_text(json.dumps({"text": "你好" * 200}) + "\n", encoding="utf-8")
    with gzip.open(b2 / "b.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "hello world"}) + "\n")
    (b2 / "ignore.tmp").write_text("junk", encoding="utf-8")

    src = {"name": "omni", "path": str(root)}
    info = cd.describe_source(src)
    assert info["exists"] is True
    assert info["n_files"] == 2
    assert info["formats"] == {"parquet": 0, "jsonl.gz": 1, "jsonl": 1}
    assert [b["name"] for b in info["buckets"]] == ["zh_fine", "en_web"]
    assert info["buckets"][0]["bytes"] >= info["buckets"][1]["bytes"]

    # 新增文件触发目录 mtime 变化 → 自动刷新缓存
    (b2 / "c.jsonl").write_text(json.dumps({"text": "x" * 5000}) + "\n", encoding="utf-8")
    info2 = cd.describe_source(src)
    assert info2["n_files"] == 3
    assert info2["formats"]["jsonl"] == 2
    assert info2["buckets"][0]["name"] == "en_web"


def test_preview_source_buckets_and_truncation(tmp_path):
    import gzip

    root = tmp_path / "omni"
    b1 = root / "bucket_a"
    b2 = root / "bucket_b"
    b1.mkdir(parents=True)
    b2.mkdir(parents=True)
    long_text = "甲" * 500
    (b1 / "a.jsonl").write_text(
        json.dumps({"text": long_text}, ensure_ascii=False) + "\n"
        + json.dumps({"text": "第二条样本"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with gzip.open(b2 / "b.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"content": "English sample doc"}) + "\n")

    src = {"name": "omni", "path": str(root)}
    pv = cd.preview_source(src, limit=2)
    assert pv["name"] == "omni"
    assert len(pv["buckets"]) == 2
    assert len(pv["samples"]) == 2
    assert {s["bucket"] for s in pv["samples"]} == {"bucket_a", "bucket_b"}
    assert all(len(s["text"]) <= 360 for s in pv["samples"])

    pv_b1 = cd.preview_source(src, limit=5, bucket="bucket_a")
    assert len(pv_b1["samples"]) == 2
    assert all(s["bucket"] == "bucket_a" for s in pv_b1["samples"])
    assert len(pv_b1["samples"][0]["text"]) == 360

    with pytest.raises(ValueError):
        cd.preview_source(src, bucket="../evil")
    with pytest.raises(FileNotFoundError):
        cd.preview_source(src, bucket="no-such-bucket")


def test_scan_tokenizers_superbpe_and_running(tmp_path):
    tok_root = tmp_path / "toks"
    tok_root.mkdir()

    # 1) v2 SuperBPE 就绪词表
    sbpe = tok_root / "superbpe-64k"
    sbpe.mkdir()
    specials = ["<|bos|>", "<|eos|>", "<think>", "</think>"] + [f"<|ctrl_{i:03d}|>" for i in range(4, 30)]
    merges = [[65, 66]] * 10
    (sbpe / "tokenizer.json").write_text(json.dumps({
        "version": 2,
        "vocab_size": 256 + len(merges) + len(specials),
        "bos_id": 256 + len(merges),
        "superbpe_transition": 262,
        "pattern": r"'(?i:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?[^\w\s]+|\s*[\r\n]+|\s+(?!\S)|\s+|.",
        "special_tokens": specials,
        "merges": merges,
    }), encoding="utf-8")

    # 2) 正在训练中（尚无 tokenizer.json，有 progress.json）
    running = tok_root / "train-live"
    running.mkdir()
    (running / "progress.json").write_text(json.dumps({
        "status": "stage1",
        "stage": "stage1",
        "stage_label": "阶段 1 · 词内合并",
        "merges_done": 1000,
        "total_merges": 65024,
        "stage1_merges": 57088,
        "stage2_merges": 7936,
        "vocab_size": 65536,
    }, ensure_ascii=False), encoding="utf-8")

    # 3) 已死进程残留（dead job.json + progress.json，无 tokenizer.json）→ 不误报 running
    dead = tok_root / "aborted-tok"
    dead.mkdir()
    (dead / "job.json").write_text(json.dumps({"type": "tok_train", "pid": 99999999}), encoding="utf-8")
    (dead / "progress.json").write_text(json.dumps({"status": "stage1", "merges_done": 10}), encoding="utf-8")

    out = {t["name"]: t for t in cd.scan_tokenizers(tok_root)}
    assert "aborted-tok" not in out

    s = out["superbpe-64k"]
    assert s["version"] == 2
    assert s["is_superbpe"] is True
    assert s["superbpe_transition"] == 262
    assert s["n_stage1_merges"] == 6
    assert s["n_stage2_merges"] == 4
    assert s["n_special"] == 30
    assert len(s["special_preview"]) == 24
    assert s["special_preview"][0] == "<|bos|>"
    assert s["single_digit_isolated"] is True
    assert s["status"] == "ready"
    assert s["progress"] is None

    r = out["train-live"]
    assert r["status"] == "running"
    assert r["is_superbpe"] is True
    assert r["progress"]["merges_done"] == 1000
    assert r["vocab_size"] == 65536


def test_inspect_tokenizer_real_and_superbpe_kinds(tmp_path, monkeypatch):
    # 1) 真实 bpe-32k（v1，无 dropout 兼容 + 无损往返）
    res = cd.inspect_tokenizer(TOK_DIR, "bpe-32k", "你好世界 12345")
    assert res["name"] == "bpe-32k"
    assert res["vocab_size"] == 32768
    assert res["is_superbpe"] is False
    assert res["n_special"] == 1
    assert res["roundtrip_ok"] is True
    assert res["bytes"] == len("你好世界 12345".encode("utf-8"))
    assert res["n_tokens"] == len(res["tokens"])
    assert res["bytes_per_token"] > 0
    assert all(t["kind"] in ("byte", "stage1") for t in res["tokens"])

    # 2) 模拟 v2 SuperBPE（支持 dropout + 四类 token kind 归类）
    fake_dir = tmp_path / "fake-sbpe"
    fake_dir.mkdir()
    (fake_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    seen_dropout = []

    class FakeSuperBPE:
        vocab_size = 266
        num_merges = 6
        bos_id = 262
        superbpe_transition = 260
        special_tokens = ["<|bos|>", "<|eos|>", "<think>", "</think>"]
        _id_bytes = (
            [bytes([i]) for i in range(256)]
            + [b"ab", b"cd", b"ef", b"gh", b"ab cd", b"ef gh"]
            + [b"", b"", b"", b""]
        )

        def encode(self, text: str, *, dropout: float = 0.0):
            seen_dropout.append(dropout)
            return [65, 256, 260, 264]   # byte, stage1, stage2, special(<think>)

        def decode(self, ids):
            return "Aabab cd"

    monkeypatch.setattr(cd, "_load_cached_bpe",
                        lambda d: (FakeSuperBPE(), cd.threading.Lock()))
    res2 = cd.inspect_tokenizer(fake_dir, "fake-sbpe", "Aabab cd", dropout=0.05)
    assert seen_dropout == [0.05]
    assert res2["is_superbpe"] is True
    assert res2["superbpe_transition"] == 260
    assert res2["n_special"] == 4
    assert res2["roundtrip_ok"] is True
    assert [t["kind"] for t in res2["tokens"]] == ["byte", "stage1", "stage2", "special"]
    assert res2["tokens"][2]["text"] == "ab cd"
    assert res2["tokens"][2]["n_bytes"] == 5
    assert res2["tokens"][3]["text"] == "<think>"
    assert res2["tokens"][3]["n_bytes"] == 0
