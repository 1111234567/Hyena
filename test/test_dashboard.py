"""dashboard 模块测试：数据读取、路径安全、HTTP 冒烟。"""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from src.dashboard import (DashboardHandler, list_runs, list_samples,
                           read_metrics, read_sample_text, resolve_run_dir,
                           summarize_run)


def _make_run(root: Path, name: str, steps: int = 5) -> Path:
    d = root / name
    (d / "samples").mkdir(parents=True)
    lines = []
    for i in range(steps):
        lines.append(json.dumps({"event": "step", "step": i + 1,
                                 "loss": 5.0 - i * 0.1, "lr": 0.003,
                                 "tok_per_sec": 100.0, "dt_s": 1.0}))
    lines.append(json.dumps({"event": "eval", "step": steps, "val_bpb": 2.5}))
    lines.append("坏行{{{ not json")
    (d / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"name": name}), encoding="utf-8")
    (d / "env.json").write_text(json.dumps({"device": "cpu"}), encoding="utf-8")
    (d / "samples" / "step_000005.txt").write_text("hello", encoding="utf-8")
    return d


def test_read_metrics_tolerates_bad_lines(tmp_path):
    d = _make_run(tmp_path, "a-run")
    metrics = read_metrics(d)
    assert len(metrics) == 6          # 5 step + 1 eval，坏行被跳过
    assert metrics[0]["event"] == "step"
    assert metrics[-1]["event"] == "eval"


def test_summarize_run(tmp_path):
    d = _make_run(tmp_path, "a-run", steps=5)
    s = summarize_run(d)
    assert s["name"] == "a-run"
    assert s["steps"] == 5
    assert s["loss"] == pytest.approx(4.6)
    assert s["bpb"] == 2.5
    assert s["train_time_s"] == pytest.approx(5.0)
    assert s["live"] is True             # 刚创建 → 视为进行中
    import os
    os.utime(d / "metrics.jsonl", (1000, 1000))
    assert summarize_run(d)["live"] is False


def test_list_runs_sorted_by_mtime(tmp_path):
    import os
    a = _make_run(tmp_path, "old-run")
    b = _make_run(tmp_path, "new-run")
    os.utime(a / "metrics.jsonl", (1000, 1000))
    os.utime(b / "metrics.jsonl", (2000, 2000))
    runs = list_runs(tmp_path)
    assert [r["name"] for r in runs] == ["new-run", "old-run"]


def test_resolve_run_dir_security(tmp_path):
    _make_run(tmp_path, "a-run")
    assert resolve_run_dir(tmp_path, "a-run") is not None
    assert resolve_run_dir(tmp_path, "..") is None
    assert resolve_run_dir(tmp_path, "a/../b") is None
    assert resolve_run_dir(tmp_path, "a\\b") is None
    assert resolve_run_dir(tmp_path, "not-exist") is None


def test_samples_access(tmp_path):
    d = _make_run(tmp_path, "a-run")
    assert list_samples(d) == ["step_000005.txt"]
    assert read_sample_text(d, "step_000005.txt") == "hello"
    assert read_sample_text(d, "../config.json") is None
    assert read_sample_text(d, "not-exist.txt") is None


def test_http_smoke(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    _make_run(runs_dir, "a-run")

    DashboardHandler.runs_dir = runs_dir
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), DashboardHandler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        runs = json.loads(urllib.request.urlopen(base + "/api/runs", timeout=5).read())
        assert runs[0]["name"] == "a-run"

        metrics = json.loads(urllib.request.urlopen(base + "/api/run/a-run/metrics", timeout=5).read())
        assert len(metrics) == 6

        text = urllib.request.urlopen(
            base + "/api/run/a-run/samples/step_000005.txt", timeout=5).read().decode("utf-8")
        assert text == "hello"

        page = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
        assert "<!DOCTYPE html>" in page

        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(base + "/api/run/not-exist/metrics", timeout=5)
        assert err.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
