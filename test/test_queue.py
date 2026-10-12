"""训练队列测试：入队/移除/泵（stub 依赖）/终态记录/持久化/失败标记。"""
from __future__ import annotations

import json

import pytest

from src.queue import TrainingQueue


def _mk(tmp_path, **kw):
    q = TrainingQueue(tmp_path / "console" / "queue.json")
    q.configure(
        busy_checker=kw.get("busy", lambda: False),
        launcher=kw.get("launcher",
                        lambda i, d, m: tmp_path / "runs" / (i.get("name") or "x")),
        status_getter=kw.get("status", lambda name: None),
    )
    return q


def test_add_remove_roundtrip(tmp_path):
    q = _mk(tmp_path)
    item = q.add({"name": "t1"}, device="cpu", max_steps=10)
    assert item["status"] == "queued" and item["id"]
    items = q.load()
    assert len(items) == 1 and items[0]["name"] == "t1"
    assert items[0]["device"] == "cpu" and items[0]["max_steps"] == 10

    assert q.remove(item["id"]) is True
    assert q.remove("nope") is False
    assert q.load() == []


def test_persistence_across_instances(tmp_path):
    q1 = _mk(tmp_path)
    q1.add({"name": "t1"})
    q2 = TrainingQueue(tmp_path / "console" / "queue.json")
    assert len(q2.load()) == 1


def test_pump_idle_starts_head(tmp_path):
    starts = []

    def launcher(intent, device, ms):
        starts.append((intent["name"], device, ms))
        return tmp_path / "runs" / intent["name"]

    q = _mk(tmp_path, launcher=launcher)
    q.add({"name": "a"}, device="cuda", max_steps=5)
    q.add({"name": "b"})

    launched = q.pump_once()
    assert launched["name"] == "a" and launched["status"] == "running"
    assert starts == [("a", "cuda", 5)]


def test_pump_busy_blocks_start(tmp_path):
    starts = []
    q = _mk(tmp_path, busy=lambda: True,
            launcher=lambda i, d, m: starts.append(i["name"]) or tmp_path / i["name"])
    q.add({"name": "a"})
    assert q.pump_once() is None
    assert starts == []


def test_pump_records_terminal_and_advances(tmp_path):
    starts = []
    q = _mk(tmp_path,
            status=lambda name: {"a": "done"}.get(name),
            launcher=lambda i, d, m: starts.append(i["name"]) or tmp_path / i["name"])
    a = q.add({"name": "a"})
    q.start_item(a["id"])
    assert starts == ["a"]

    q.add({"name": "b"})
    launched = q.pump_once()
    assert launched["name"] == "b"
    assert starts == ["a", "b"]
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "done"
    assert by["b"]["status"] == "running"


def test_terminal_recorded_when_busy(tmp_path):
    """其它训练在跑（busy）时，仍记录已有 running 条目的终态。"""
    path = tmp_path / "console" / "queue.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([
        {"id": "1", "name": "a", "intent": {"name": "a"},
         "status": "running", "run": "run-a", "created_at": 0},
    ]), encoding="utf-8")
    q = _mk(tmp_path, busy=lambda: True,
            status=lambda name: "error" if name == "run-a" else None)
    q.pump_once()
    assert q.load()[0]["status"] == "failed"


def test_start_item_guards(tmp_path):
    q1 = _mk(tmp_path / "one", busy=lambda: True)
    item = q1.add({"name": "a"})
    with pytest.raises(RuntimeError):
        q1.start_item(item["id"])

    q2 = _mk(tmp_path / "two")
    item2 = q2.add({"name": "b"})
    q2.start_item(item2["id"])
    with pytest.raises(ValueError):
        q2.start_item(item2["id"])
    with pytest.raises(KeyError):
        q2.start_item("nope")


def test_launch_failure_marks_failed(tmp_path):
    def boom(intent, device, ms):
        raise RuntimeError("模拟启动失败")

    q = _mk(tmp_path, launcher=boom)
    q.add({"name": "a"})
    assert q.pump_once() is None
    item = q.load()[0]
    assert item["status"] == "failed"
    assert "模拟启动失败" in item["error"]


def test_pump_running_item_blocks_next(tmp_path):
    """有 running 条目（未到终态）时，即使 busy 报告空闲也不启动队头。"""
    starts = []
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: "running",
            launcher=lambda i, d, m: starts.append(i["name"]) or tmp_path / i["name"])
    a = q.add({"name": "a"})
    q.start_item(a["id"])
    q.add({"name": "b"})
    assert q.pump_once() is None
    assert starts == ["a"]
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "running" and by["b"]["status"] == "queued"


def test_pump_marks_lost_run_failed(tmp_path):
    """running 条目的 run 失联（status 返回 None）→ 记 failed；随后同轮可衔接。"""
    starts = []
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: None,
            launcher=lambda i, d, m: starts.append(i["name"]) or tmp_path / i["name"])
    a = q.add({"name": "a"})
    q.start_item(a["id"])
    q.add({"name": "b"})
    launched = q.pump_once()
    assert launched["name"] == "b"
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "failed" and by["a"]["error"]
    assert by["b"]["status"] == "running"
    assert starts == ["a", "b"]


def test_pump_without_configure(tmp_path):
    q = TrainingQueue(tmp_path / "q.json")
    assert q.pump_once() is None
