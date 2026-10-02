"""activity 模块测试：命令行解析、进程分组、进度取证、快照合并。"""
from __future__ import annotations

import json

import numpy as np
import pytest

import src.activity as activity


# ---------------------------------------------------------------------------
# 命令行解析
# ---------------------------------------------------------------------------

def test_parse_job_returns_none_for_other_commands():
    assert activity.parse_job("py -m src.dashboard") is None
    assert activity.parse_job("py scripts/probe.py") is None
    assert activity.parse_job("py -m src.tok_encodex") is None


def test_parse_job_train():
    p = activity.parse_job(
        "py -m src.train --config c.json --run-dir runs\\x --device cuda --max-steps 100")
    assert p["type"] == "train"
    assert p["dir"] == "runs\\x"
    assert p["max_steps"] == 100
    assert p["device"] == "cuda"


def test_parse_job_encode():
    p = activity.parse_job(
        '"py" -m src.tok_encode --input "F:\\data dir" --out O '
        "--limit-files 44 --workers 8")
    assert p["type"] == "encode"
    assert p["dir"] == "O"
    assert p["source"] == "F:\\data dir"
    assert p["limit"] == 44
    assert p["workers"] == 8


def test_parse_job_tok_train():
    p = activity.parse_job("py -m src.tok_train --corpus C --vocab-size 32768 --out TOK")
    assert p["type"] == "tok_train"
    assert p["dir"] == "TOK"
    assert p["corpus"] == "C"


def test_arg_forms():
    assert activity._arg("x --out=A\\B", "--out") == "A\\B"
    assert activity._arg('x --out "A B"', "--out") == "A B"
    assert activity._arg("x --output z", "--out") is None        # 不误配前缀
    assert activity._arg("x --out", "--out") is None


# ---------------------------------------------------------------------------
# 进程分组
# ---------------------------------------------------------------------------

def test_pick_main_and_root():
    group = [{"pid": 100, "ppid": 1}, {"pid": 101, "ppid": 100}]
    by_pid = {p["pid"]: p for p in group}
    assert activity._pick_main(group, by_pid)["pid"] == 101
    assert activity._pick_root(group, by_pid)["pid"] == 100


def test_descendant_count():
    procs = [
        {"pid": 1, "ppid": 0},
        {"pid": 2, "ppid": 1},
        {"pid": 3, "ppid": 2},
        {"pid": 4, "ppid": 1},
    ]
    assert activity._descendant_count(procs, 1) == 3
    assert activity._descendant_count(procs, 3) == 0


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

def test_snapshot_degraded(monkeypatch):
    monkeypatch.setattr(activity, "_scan_processes_raw", lambda: None)
    snap = activity.snapshot(ttl=0)
    assert snap["degraded"] is True
    assert snap["jobs"] == []


def test_snapshot_encode(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    for i in range(5):
        (src / f"f{i}.jsonl").write_text("{}\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    np.save(out / "a.npy", np.zeros(3, dtype=np.uint16))
    np.save(out / "b.npy", np.zeros(3, dtype=np.uint16))

    cmd = (f'"py" -m src.tok_encode --input "{src}" --out "{out}" '
           "--workers 2 --limit-files 5")
    fake = [
        {"pid": 100, "ppid": 1, "created": 1000.0, "cmd": cmd},
        {"pid": 101, "ppid": 100, "created": 1000.1, "cmd": cmd},
        {"pid": 102, "ppid": 101, "created": 1000.2,
         "cmd": 'py -c "from multiprocessing.spawn import spawn_main"'},
    ]
    monkeypatch.setattr(activity, "_scan_processes_raw", lambda: fake)
    snap = activity.snapshot(ttl=0)

    assert snap["degraded"] is False
    assert len(snap["jobs"]) == 1
    job = snap["jobs"][0]
    assert job["type"] == "encode"
    assert job["pid"] == 101 and job["root_pid"] == 100
    assert job["workers"] == 1
    assert job["external"] is True
    assert job["progress"]["done"] == 2
    assert job["progress"]["total"] == 5
    assert job["name"] == out.name
    assert snap["by_encode"][out.name] is job


def test_snapshot_external_flag_false_with_job_record(tmp_path, monkeypatch):
    out = tmp_path / "out2"
    out.mkdir()
    (out / "job.json").write_text(
        json.dumps({"pid": 300, "started_at": 1.0}), encoding="utf-8")
    cmd = f'"py" -m src.tok_encode --input X --out "{out}"'
    fake = [{"pid": 300, "ppid": 1, "created": 1000.0, "cmd": cmd}]
    monkeypatch.setattr(activity, "_scan_processes_raw", lambda: fake)
    snap = activity.snapshot(ttl=0)
    assert snap["jobs"][0]["external"] is False


def test_snapshot_train_progress(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    lines = [json.dumps({"event": "step", "step": s, "loss": 3.0, "dt_s": 2.0})
             for s in (98, 99, 100)]
    (run / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "config.json").write_text(
        json.dumps({"train": {"num_steps": 500}}), encoding="utf-8")

    cmd = f'"py" -m src.train --config c.json --run-dir "{run}" --device cpu --max-steps 200'
    monkeypatch.setattr(activity, "_scan_processes_raw",
                        lambda: [{"pid": 200, "ppid": 1, "created": 1000.0,
                                  "cmd": cmd}])
    snap = activity.snapshot(ttl=0)
    job = snap["jobs"][0]
    assert job["progress"]["done"] == 100
    assert job["progress"]["total"] == 200        # --max-steps 优先
    assert job["metrics"]["step"] == 100
    assert job["metrics"]["loss"] == pytest.approx(3.0)
    assert job["rate"] == pytest.approx(0.5)      # 1 / 2.0 步每秒
    assert job["eta_seconds"] == pytest.approx(200.0)

    cmd2 = f'"py" -m src.train --config c.json --run-dir "{run}" --device cpu'
    monkeypatch.setattr(activity, "_scan_processes_raw",
                        lambda: [{"pid": 200, "ppid": 1, "created": 1000.0,
                                  "cmd": cmd2}])
    snap2 = activity.snapshot(ttl=0)
    assert snap2["jobs"][0]["progress"]["total"] == 500   # 缺省取配置快照
