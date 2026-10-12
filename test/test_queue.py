"""训练队列测试：入队/移除/重排/泵（stub 依赖）/事件衔接/继承恢复/外部等待。
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from src.queue import TrainingQueue


class FakeWaiter:
    """可控制的假等待器（模拟进程句柄）；默认阻塞，finish() 放行。"""

    def __init__(self):
        self._ev = threading.Event()

    def wait(self):
        self._ev.wait()

    def finish(self):
        self._ev.set()


def _mk(tmp_path, **kw):
    q = TrainingQueue(tmp_path / "console" / "queue.json")
    q.configure(
        active_getter=kw.get("active", lambda: []),
        launcher=kw.get("launcher",
                        lambda item: tmp_path / "runs" / (item.get("name") or "x")),
        status_getter=kw.get("status", lambda name: None),
        terminal_getter=kw.get("terminal", lambda name: None),
        waiter_factory=kw.get("waiter", lambda pid, started: FakeWaiter()),
    )
    return q


def _add(q, name, **kw):
    """入队一个 train 任务（测试便捷包装）。"""
    return q.add(kind="train", name=name, intent={"name": name}, **kw)


def _wait_for(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _write_items(tmp_path, items):
    path = tmp_path / "console" / "queue.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 基本操作
# ---------------------------------------------------------------------------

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
    _write_items(tmp_path, [
        {"id": "r", "kind": "train", "name": "run", "status": "running",
         "run": "run-1", "created_at": 0},
        {"id": "a", "kind": "train", "name": "a", "intent": {"name": "a"},
         "status": "queued", "created_at": 1},
        {"id": "d", "kind": "train", "name": "d", "status": "done",
         "created_at": 2},
        {"id": "b", "kind": "train", "name": "b", "intent": {"name": "b"},
         "status": "queued", "created_at": 3},
    ])
    q = _mk(tmp_path, status=lambda name: "running")
    q.reorder(["b", "a"])
    assert [i["id"] for i in q.load()] == ["r", "b", "d", "a"]


# ---------------------------------------------------------------------------
# 泵：启动 / 事件衔接
# ---------------------------------------------------------------------------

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
    q = _mk(tmp_path,
            active=lambda: [{"name": "ext", "pid": 1, "started_at": 0}],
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


def test_event_settle_and_advance(tmp_path):
    """任务退出事件：标终态并自动衔接下一个任务。"""
    holders = {}

    def launcher(item):
        w = FakeWaiter()
        holders[item["name"]] = w
        return tmp_path / "runs" / item["name"], w

    q = _mk(tmp_path, launcher=launcher, terminal=lambda name: "done")
    _add(q, "a")
    launched = q.pump_once()
    assert launched["name"] == "a" and launched["status"] == "running"
    _add(q, "b")

    holders["a"].finish()                        # 模拟 a 的进程退出
    assert _wait_for(lambda: {i["name"]: i for i in q.load()}
                     .get("b", {}).get("status") == "running")
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "done"           # terminal_getter 归类
    assert by["b"]["status"] == "running"        # 事件后自动衔接


def test_settle_idempotent(tmp_path):
    """事件与维持竞态：已标终态的条目再次 settle 为 no-op。"""
    ev = FakeWaiter()
    q = _mk(tmp_path, launcher=lambda item: (tmp_path / "runs" / item["name"], ev))
    a = _add(q, "a")
    q.pump_once()
    q._settle_task(a["id"])                    # 手动先标（模拟竞态）
    q._settle_task(a["id"])                    # 再标 → no-op
    assert q.load()[0]["status"] == "stopped"
    ev.finish()                                # 事件后到 → 不再变更
    time.sleep(0.15)
    assert q.load()[0]["status"] == "stopped"


def test_pump_running_item_blocks_next(tmp_path):
    """有 running 条目（等待中）时，即使系统空闲也不启动队头。"""
    starts = []

    def launcher(item):
        starts.append(item["name"])
        return tmp_path / "runs" / item["name"], FakeWaiter()

    q = _mk(tmp_path, launcher=launcher, status=lambda name: "running")
    _add(q, "a")
    assert q.pump_once() is not None
    _add(q, "b")
    assert q.pump_once() is None
    assert starts == ["a"]
    by = {i["name"]: i for i in q.load()}
    assert by["a"]["status"] == "running" and by["b"]["status"] == "queued"


def test_launch_failure_marks_failed(tmp_path):
    def boom(item):
        raise RuntimeError("模拟启动失败")

    q = _mk(tmp_path, launcher=boom)
    _add(q, "a")
    assert q.pump_once() is None
    item = q.load()[0]
    assert item["status"] == "failed"
    assert "模拟启动失败" in item["error"]


# ---------------------------------------------------------------------------
# 继承恢复（控制台重启）/ 外部训练等待
# ---------------------------------------------------------------------------

def test_inherited_running_reattached(tmp_path):
    """继承条目：进程存活 → 重开句柄挂等待（不结算）；退出后标终态。"""
    _write_items(tmp_path, [
        {"id": "1", "kind": "train", "name": "live-1", "intent": {"name": "live-1"},
         "status": "running", "run": "live-1", "created_at": 0},
    ])
    made = []

    def waiter_factory(pid, started_at):
        w = FakeWaiter()
        made.append((pid, started_at, w))
        return w

    q = _mk(tmp_path,
            active=lambda: [{"name": "live-1", "pid": 555, "started_at": 123.0}],
            status=lambda name: "running", terminal=lambda name: "done",
            waiter=waiter_factory)
    q.pump_once()
    assert q.load()[0]["status"] == "running"    # 未结算
    assert made and made[0][0] == 555             # 句柄已挂（pid 传递）
    made[0][2].finish()
    assert _wait_for(lambda: q.load()[0]["status"] == "done")


def test_inherited_dead_settled(tmp_path):
    """继承条目：进程已结束 → 按终态事件结算。"""
    _write_items(tmp_path, [
        {"id": "1", "kind": "train", "name": "old-1", "intent": {"name": "old-1"},
         "status": "running", "run": "old-1", "created_at": 0},
    ])
    q = _mk(tmp_path, active=lambda: [], status=lambda name: "done")
    q.pump_once()
    assert q.load()[0]["status"] == "done"


def test_inherited_lost_run_failed_then_advance(tmp_path):
    """继承条目：run 失联（status None）→ failed；随后同轮衔接等待任务。"""
    _write_items(tmp_path, [
        {"id": "1", "kind": "train", "name": "ghost", "intent": {"name": "ghost"},
         "status": "running", "run": "ghost", "created_at": 0},
    ])
    q = _mk(tmp_path, active=lambda: [], status=lambda name: None)
    _add(q, "b")
    launched = q.pump_once()
    assert launched["name"] == "b"
    by = {i["name"]: i for i in q.load()}
    assert by["ghost"]["status"] == "failed" and by["ghost"]["error"]
    assert by["b"]["status"] == "running"


def test_external_watch_then_start(tmp_path):
    """外部训练：忙时挂等待（不启动）；外部结束 → 自动衔接等待任务。"""
    state = {"active": [{"name": "ext-1", "pid": 77, "started_at": 0}]}
    ext = FakeWaiter()
    started = []

    def launcher(item):
        started.append(item["name"])
        return tmp_path / "runs" / item["name"], FakeWaiter()

    q = _mk(tmp_path, active=lambda: state["active"], launcher=launcher,
            waiter=lambda pid, started_at: ext)
    _add(q, "a")
    assert q.pump_once() is None                  # 忙（外部）→ 不启动
    assert started == []

    state["active"] = []                          # 外部训练结束
    ext.finish()                                  # 等待器放行 → 衔接
    assert _wait_for(lambda: started == ["a"])
    assert q.load()[0]["status"] == "running"


def test_pump_without_configure(tmp_path):
    q = TrainingQueue(tmp_path / "q.json")
    assert q.pump_once() is None
