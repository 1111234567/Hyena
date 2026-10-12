"""训练队列测试：入队/移除/重排/泵（stub 依赖）/终态记录/事件衔接/持久化/失败标记。"""
from __future__ import annotations

import json
import threading
import time

import pytest

from src.queue import TrainingQueue


def _mk(tmp_path, **kw):
    q = TrainingQueue(tmp_path / "console" / "queue.json")
    q.configure(
        busy_checker=kw.get("busy", lambda: False),
        launcher=kw.get("launcher",
                        lambda item: tmp_path / "runs" / (item.get("name") or "x")),
        status_getter=kw.get("status", lambda name: None),
    )
    return q


def _add(q, name, **kw):
    """入队一个 train 任务（测试便捷包装）。"""
    return q.add(kind="train", name=name, intent={"name": name}, **kw)


def test_add_remove_roundtrip(tmp_path):
    q = _mk(tmp_path)
    item = _add(q, "t1", device="cpu", max_steps=10)
    assert item["status"] == "queued" and item["id"]
    assert item["kind"] == "train"
    items = q.load()
    assert len(items) == 1 and items[0]["name"] == "t1"
    assert items[0]["device"] == "cpu" and items[0]["max_steps"] == 10

    assert q.remove(item["id"]) is True
    assert q.remove("nope") is False
    assert q.load() == []


def test_add_resume_item_and_validation(tmp_path):
    q = _mk(tmp_path)
    item = q.add(kind="resume", name="r1", run="r1")
    assert item["kind"] == "resume" and item["run"] == "r1"
    assert item["intent"] is None
    with pytest.raises(ValueError):
        q.add(kind="resume", name="r2")          # 缺 run
    with pytest.raises(ValueError):
        q.add(kind="train", name="x")            # 缺 intent
    with pytest.raises(ValueError):
        q.add(kind="nope", name="x")


def test_persistence_across_instances(tmp_path):
    q1 = _mk(tmp_path)
    _add(q1, "t1")
    q2 = TrainingQueue(tmp_path / "console" / "queue.json")
    assert len(q2.load()) == 1


def test_reorder(tmp_path):
    q = _mk(tmp_path)
    a, b, c = _add(q, "a"), _add(q, "b"), _add(q, "c")
    q.reorder([c["id"], a["id"], b["id"]])
    names = [i["name"] for i in q.load() if i["status"] == "queued"]
    assert names == ["c", "a", "b"]


def test_reorder_rejects_mismatch(tmp_path):
    q = _mk(tmp_path)
    a, b = _add(q, "a"), _add(q, "b")
    with pytest.raises(ValueError):
        q.reorder([a["id"]])                      # 缺一个
    with pytest.raises(ValueError):
        q.reorder([a["id"], b["id"], "ghost"])    # 多一个


def test_reorder_keeps_non_queued_positions(tmp_path):
    """非 queued 条目位置不动（running 置前、终态置后），queued 相对顺序重排。"""
    path = tmp_path / "console" / "queue.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps([
        {"id": "r", "kind": "train", "name": "run", "status": "running",
         "run": "run-1", "created_at": 0},
        {"id": "a", "kind": "train", "name": "a", "intent": {"name": "a"},
         "status": "queued", "created_at": 1},
        {"id": "d", "kind": "train", "name": "d", "status": "done",
         "created_at": 2},
        {"id": "b", "kind": "train", "name": "b", "intent": {"name": "b"},
         "status": "queued", "created_at": 3},
    ]), encoding="utf-8")
    q = _mk(tmp_path)
    q.reorder(["b", "a"])
    assert [i["id"] for i in q.load()] == ["r", "b", "d", "a"]


def test_pump_idle_starts_head(tmp_path):
    starts = []

    def launcher(item):
        starts.append((item["name"], item["device"], item["max_steps"]))
        return tmp_path / "runs" / item["name"]

    q = _mk(tmp_path, launcher=launcher)
    _add(q, "a", device="cuda", max_steps=5)
    _add(q, "b")

    launched = q.pump_once()
    assert launched["name"] == "a" and launched["status"] == "running"
    assert starts == [("a", "cuda", 5)]


def test_pump_busy_blocks_start(tmp_path):
    starts = []
    q = _mk(tmp_path, busy=lambda: True,
            launcher=lambda item: starts.append(item["name"]) or tmp_path / item["name"])
    _add(q, "a")
    assert q.pump_once() is None
    assert starts == []


def test_pump_resume_task_launcher(tmp_path):
    """resume 任务启动走同一 launcher（条目原样传入——由装配层分派）。"""
    seen = []

    def launcher(item):
        seen.append(item)
        return tmp_path / "runs" / "done-run"

    q = _mk(tmp_path, launcher=launcher)
    q.add(kind="resume", name="done-run", run="done-run")
    launched = q.pump_once()
    assert launched["kind"] == "resume" and launched["run"] == "done-run"
    assert launched["status"] == "running"
    assert seen[0]["kind"] == "resume"


def test_pump_records_terminal_and_advances(tmp_path):
    starts = []
    q = _mk(tmp_path,
            status=lambda name: {"a": "done"}.get(name),
            launcher=lambda item: starts.append(item["name"]) or tmp_path / item["name"])
    _add(q, "a")
    assert q.pump_once() is not None                    # 启动 a
    assert starts == ["a"]

    _add(q, "b")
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
        {"id": "1", "kind": "train", "name": "a", "intent": {"name": "a"},
         "status": "running", "run": "run-a", "created_at": 0},
    ]), encoding="utf-8")
    q = _mk(tmp_path, busy=lambda: True,
            status=lambda name: "error" if name == "run-a" else None)
    q.pump_once()
    assert q.load()[0]["status"] == "failed"


def test_launch_failure_marks_failed(tmp_path):
    def boom(item):
        raise RuntimeError("模拟启动失败")

    q = _mk(tmp_path, launcher=boom)
    _add(q, "a")
    assert q.pump_once() is None
    item = q.load()[0]
    assert item["status"] == "failed"
    assert "模拟启动失败" in item["error"]


def test_pump_running_item_blocks_next(tmp_path):
    """有 running 条目（未到终态）时，即使 busy 报告空闲也不启动队头。"""
    starts = []
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: "running",
            launcher=lambda item: starts.append(item["name"]) or tmp_path / item["name"])
    _add(q, "a")
    q.pump_once()                                       # 启动 a
    _add(q, "b")
    assert q.pump_once() is None
    assert starts == ["a"]
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "running" and by["b"]["status"] == "queued"


def test_pump_marks_lost_run_failed(tmp_path):
    """running 条目的 run 失联（status 返回 None）→ 记 failed；随后同轮可衔接。"""
    starts = []
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: None,
            launcher=lambda item: starts.append(item["name"]) or tmp_path / item["name"])
    _add(q, "a")
    q.pump_once()                                       # 启动 a（run 名 = a）
    _add(q, "b")
    launched = q.pump_once()
    assert launched["name"] == "b"
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "failed" and by["a"]["error"]
    assert by["b"]["status"] == "running"
    assert starts == ["a", "b"]


def test_watch_settles_on_exit(tmp_path):
    """等待句柄（模拟进程句柄）返回 → 条目标终态并自动衔接下一个。"""
    evs = {}

    def launcher(item):
        e = threading.Event()
        evs[item["name"]] = e
        return tmp_path / "runs" / item["name"], e

    q = _mk(tmp_path, busy=lambda: False, status=lambda name: "running",
            launcher=launcher)
    q.add(kind="train", name="a", intent={"name": "a"})
    launched = q.pump_once()
    assert launched["name"] == "a" and launched["status"] == "running"
    q.add(kind="train", name="b", intent={"name": "b"})

    evs["a"].set()                             # 模拟 a 的进程退出
    deadline = time.time() + 5.0
    while time.time() < deadline:
        by = {i["name"]: i for i in q.load()}
        if by["a"]["status"] != "running" and by["b"]["status"] == "running":
            break
        time.sleep(0.02)
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "stopped"      # 无 terminal_getter → stopped
    assert by["b"]["status"] == "running"      # 事件后自动衔接


def test_settle_idempotent(tmp_path):
    """事件与兜底竞态：已标终态的条目再次 settle 为 no-op。"""
    ev = threading.Event()
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: "running",
            launcher=lambda item: (tmp_path / "runs" / item["name"], ev))
    a = q.add(kind="train", name="a", intent={"name": "a"})
    q.pump_once()
    q._settle_task(a["id"])                    # 手动先标（模拟兜底先到）
    q._settle_task(a["id"])                    # 再标 → no-op
    assert q.load()[0]["status"] == "stopped"
    ev.set()                                   # 事件后到 → 不再变更
    time.sleep(0.15)
    assert q.load()[0]["status"] == "stopped"


def test_terminal_getter_used_on_settle(tmp_path):
    """事件 settle 经 terminal_getter 归类（done / failed）。"""
    ev = threading.Event()
    q = _mk(tmp_path, busy=lambda: False, status=lambda name: "running",
            launcher=lambda item: (tmp_path / "runs" / item["name"], ev))
    q.configure(busy_checker=lambda: False,
                launcher=lambda item: (tmp_path / "runs" / item["name"], ev),
                status_getter=lambda name: "running",
                terminal_getter=lambda name: "done")
    a = q.add(kind="train", name="a", intent={"name": "a"})
    q.pump_once()
    ev.set()
    deadline = time.time() + 5.0
    while time.time() < deadline and q.load()[0]["status"] == "running":
        time.sleep(0.02)
    assert q.load()[0]["status"] == "done"


def test_pump_without_configure(tmp_path):
    q = TrainingQueue(tmp_path / "q.json")
    assert q.pump_once() is None
