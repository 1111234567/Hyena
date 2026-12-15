"""activity 模块测试：argv 解析、metrics 尾部读、快照（三域 job.json + 存活探测）。"""
from __future__ import annotations

import json

import numpy as np
import pytest

import src.activity as activity


# ---------------------------------------------------------------------------
# argv 解析
# ---------------------------------------------------------------------------

def test_argv_value_forms():
    argv = ["py", "-m", "src.train", "--run-dir", r"runs\x", "--device", "cuda",
            "--max-steps=100"]
    assert activity._argv_value(argv, "--run-dir") == r"runs\x"
    assert activity._argv_value(argv, "--device") == "cuda"
    assert activity._argv_value(argv, "--max-steps") == "100"
    assert activity._argv_value(argv, "--output") is None     # 不误配前缀
    assert activity._argv_value(argv, "--missing") is None
    assert activity._argv_value(None, "--x") is None
    assert activity._argv_value(["x", "--out"], "--out") is None


# ---------------------------------------------------------------------------
# 进度取证
# ---------------------------------------------------------------------------

def test_read_metrics_tail(tmp_path):
    p = tmp_path / "metrics.jsonl"
    lines = [json.dumps({"event": "step", "step": i}) for i in range(1, 6)]
    lines.append("坏行{")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = activity._read_metrics_tail(p)
    assert [m["step"] for m in out] == [1, 2, 3, 4, 5]
    assert activity._read_metrics_tail(tmp_path / "missing.jsonl") == []


# ---------------------------------------------------------------------------
# 快照
# ---------------------------------------------------------------------------

def _dirs(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    derived = tmp_path / "derived"
    derived.mkdir()
    toks = tmp_path / "toks"
    toks.mkdir()
    return runs, derived, toks


def _write_job(d, **over):
    rec = {"pid": 4321, "started_at": 1000.0, "argv": [], "source": "console"}
    rec.update(over)
    (d / "job.json").write_text(json.dumps(rec), encoding="utf-8")


def _alive(monkeypatch, value=True):
    monkeypatch.setattr(activity.jobs, "is_process_alive",
                        lambda pid, started=None: value)


def test_snapshot_encode(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    out = derived / "prod-a"
    out.mkdir()
    np.save(out / "a.npy", np.zeros(3, dtype=np.uint16))
    np.save(out / "b.npy", np.zeros(3, dtype=np.uint16))
    _write_job(out, type="encode",
               params={"source": "X", "limit": 5, "workers": 2, "total": 5})

    _alive(monkeypatch)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    assert len(snap["jobs"]) == 1
    job = snap["jobs"][0]
    assert job["type"] == "encode"
    assert job["pid"] == 4321 and job["root_pid"] == 4321
    assert job["pids"] == [4321]
    assert job["workers"] == 2
    assert job["external"] is False
    assert job["progress"]["done"] == 2
    assert job["progress"]["total"] == 5
    assert job["name"] == out.name
    assert snap["by_encode"][out.name] is job


def test_snapshot_train_progress(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    run = runs / "r1"
    run.mkdir()
    lines = [json.dumps({"event": "step", "step": s, "loss": 3.0, "dt_s": 2.0})
             for s in (98, 99, 100)]
    (run / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "config.json").write_text(json.dumps({"train": {"num_steps": 500}}),
                                     encoding="utf-8")
    _write_job(run, argv=["py", "-m", "src.train", "--run-dir", str(run),
                          "--device", "cpu", "--max-steps", "200"])

    _alive(monkeypatch)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    job = snap["jobs"][0]
    assert job["progress"]["done"] == 100
    assert job["progress"]["total"] == 200        # --max-steps 优先
    assert job["metrics"]["step"] == 100
    assert job["metrics"]["loss"] == pytest.approx(3.0)
    assert job["rate"] == pytest.approx(0.5)      # 1 / 2.0 步每秒
    assert job["eta_seconds"] == pytest.approx(200.0)
    assert job["external"] is False
    assert snap["by_run"]["r1"] is job

    # 缺 --max-steps → 取配置快照
    _write_job(run, argv=["py", "-m", "src.train", "--run-dir", str(run)])
    snap2 = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    assert snap2["jobs"][0]["progress"]["total"] == 500


def test_snapshot_external_default(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    out = derived / "x"
    out.mkdir()
    _write_job(out, type="encode")
    (out / "job.json").write_text(
        json.dumps({"pid": 4321, "started_at": 1000.0}), encoding="utf-8")
    # 无 source 字段（旧记录）→ external
    _alive(monkeypatch)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    assert snap["jobs"][0]["external"] is True


def test_snapshot_dead_process_excluded(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    out = derived / "x"
    out.mkdir()
    _write_job(out, type="encode")
    _alive(monkeypatch, value=False)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    assert snap["jobs"] == []
    assert snap["by_run"] == {} and snap["by_encode"] == {}


def test_snapshot_missing_dirs(tmp_path):
    """三域目录缺失：空快照（不报错）。"""
    snap = activity.snapshot(runs_dir=tmp_path / "no-runs",
                             derived_dir=tmp_path / "no-derived",
                             tokenizer_dir=tmp_path / "no-toks")
    assert snap["jobs"] == []


def test_snapshot_tok_train_no_progress(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    tok = toks / "bpe-x"
    tok.mkdir()
    _write_job(tok, type="tok_train", params={"corpus": "C", "vocab_size": 32768})
    _alive(monkeypatch)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    job = snap["jobs"][0]
    assert job["type"] == "tok_train"
    assert job["progress"] is None
    assert job["metrics"] is None
    assert snap["by_tok_train"]["bpe-x"] is job


def test_snapshot_tok_train_with_progress(tmp_path, monkeypatch):
    runs, derived, toks = _dirs(tmp_path)
    tok = toks / "superbpe-64k"
    tok.mkdir()
    _write_job(tok, type="tok_train",
               params={"corpus": ["A", "B"], "vocab_size": 65536,
                       "superbpe_transition": 57344, "num_special": 256})
    (tok / "progress.json").write_text(json.dumps({
        "status": "stage2",
        "stage": "stage2",
        "stage_label": "阶段 2 · 跨词 SuperBPE",
        "merges_done": 60000,
        "total_merges": 65024,
        "stage1_merges": 57088,
        "stage2_merges": 7936,
        "vocab_size": 65536,
        "chars_read": 80_000_000,
        "target_chars": 80_000_000,
        "merges_per_sec": 125.5,
        "elapsed_s": 420.0,
        "eta_s": 40.0,
        "compression_bpt": 4.21,
        "updated_at": 1000.0,
    }, ensure_ascii=False), encoding="utf-8")
    _alive(monkeypatch)
    snap = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    job = snap["jobs"][0]
    assert job["type"] == "tok_train"
    assert job["progress"]["done"] == 60000
    assert job["progress"]["total"] == 65024
    assert job["progress"]["fraction"] == pytest.approx(60000 / 65024)
    assert job["progress"]["unit"] == "merges"
    assert job["progress"]["stage"] == "stage2"
    assert job["progress"]["stage_label"] == "阶段 2 · 跨词 SuperBPE"
    assert job["progress"]["status"] == "stage2"
    assert job["rate"] == pytest.approx(125.5)
    assert job["eta_seconds"] == pytest.approx(40.0)
    assert job["metrics"]["chars_read"] == 80_000_000
    assert job["metrics"]["target_chars"] == 80_000_000
    assert job["metrics"]["vocab_size"] == 65536
    assert snap["by_tok_train"]["superbpe-64k"] is job

    # reading 阶段 merges_done=0 时 fraction=None（前端展示语料读取进度条）
    (tok / "progress.json").write_text(json.dumps({
        "status": "reading",
        "stage": "reading",
        "stage_label": "读取语料",
        "merges_done": 0,
        "total_merges": 65024,
        "chars_read": 20_000_000,
        "target_chars": 80_000_000,
        "vocab_size": 65536,
    }, ensure_ascii=False), encoding="utf-8")
    snap2 = activity.snapshot(runs_dir=runs, derived_dir=derived, tokenizer_dir=toks)
    assert snap2["jobs"][0]["progress"]["fraction"] is None
    assert snap2["jobs"][0]["metrics"]["chars_read"] == 20_000_000
