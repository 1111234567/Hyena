"""训练队列：统一的任务调度面。

队列存 console/queue.json（跨重启存活）；条目状态：queued / running / done /
failed / stopped。任务两种形态（kind）：「train」跑一个新 run（payload 为
intent 与 device / max_steps）；「resume」继续一个已有 run（payload 为 run
名）。「泵」由控制台守护线程驱动（每 30 秒一次）：空闲时启动队头；running
条目对应的 run 到达终态时记录结果。繁忙判定与启动函数由调用方注入
（dashboard 在装配时 configure）——模块自身不依赖 activity / jobs。

边界：控制台进程关闭时队列停摆（本机自用工具，控制台开着是常态）。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

PUMP_INTERVAL_S = 30.0

_TERMINAL = {"done": "done", "error": "failed",
             "stopped": "stopped", "ended": "stopped"}


class TrainingQueue:
    """训练队列（线程安全；泵为守护线程，随控制台生命周期启停）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy_checker = None
        self._launcher = None
        self._status_getter = None
        self._terminal_getter = None

    # ---- 装配（组合根注入依赖） ----

    def configure(self, *, busy_checker, launcher, status_getter,
                  terminal_getter=None) -> None:
        """busy_checker() -> bool（有活跃训练作业）；
        launcher(item) -> run 目录，或 (run 目录, 进程句柄)（按条目 kind 分派启动——
        train / resume；句柄用于退出事件——实现 wait() 即可，如 Popen）；
        status_getter(run_name) -> str | None（run 当前状态词，与 /api/runs 同口径）；
        terminal_getter(run_name) -> str | None（终态词——仅读文件，供退出事件用）。"""
        self._busy_checker = busy_checker
        self._launcher = launcher
        self._status_getter = status_getter
        self._terminal_getter = terminal_getter

    def start(self) -> None:
        """启动泵线程（幂等）。"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="queue-pump",
                                            daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(PUMP_INTERVAL_S):
            try:
                self.pump_once()
            except Exception:      # noqa: BLE001（泵不因单次异常退出）
                pass

    # ---- 存储 ----

    def load(self) -> list[dict]:
        with self._lock:
            return self._load_unlocked()

    def _load_unlocked(self) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            obj = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return obj if isinstance(obj, list) else []

    def _save_unlocked(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, self.path)

    # ---- 操作 ----

    def add(self, *, kind: str, name: str, intent: dict | None = None,
            run: str | None = None, device: str = "auto",
            max_steps: int | None = None) -> dict:
        """入队一个训练任务（payload 应在调用侧先校验）；返回条目。

        kind="train"：intent 必填（新训练 / 重跑）；kind="resume"：run 必填（续训目标）。
        """
        if kind not in ("train", "resume"):
            raise ValueError(f"未知任务类型：{kind!r}")
        if kind == "train" and not isinstance(intent, dict):
            raise ValueError("train 任务需要 intent")
        if kind == "resume" and not run:
            raise ValueError("resume 任务需要 run 名")
        with self._lock:
            items = self._load_unlocked()
            item = {
                "id": uuid.uuid4().hex[:8],
                "kind": kind,
                "name": str(name),
                "intent": intent if kind == "train" else None,
                "run": run,          # train：启动后填产出名；resume：提交时即目标名
                "device": device,
                "max_steps": max_steps,
                "status": "queued",
                "created_at": time.time(),
            }
            items.append(item)
            self._save_unlocked(items)
            return dict(item)

    def remove(self, item_id: str) -> bool:
        with self._lock:
            items = self._load_unlocked()
            kept = [i for i in items if i.get("id") != item_id]
            if len(kept) == len(items):
                return False
            self._save_unlocked(kept)
            return True

    def reorder(self, ids: list[str]) -> None:
        """按给定顺序重排等待中的条目（ids = 其完整新顺序）。

        集合不一致时抛 ValueError（并发的状态漂移——调用方刷新后重试）；
        其它状态的条目位置不变——调度顺序只由 queued 的相对顺序决定。
        """
        with self._lock:
            items = self._load_unlocked()
            queued = [i for i in items if i.get("status") == "queued"]
            if sorted(i["id"] for i in queued) != sorted(ids):
                raise ValueError("队列已变化，请刷新后重试")
            by_id = {i["id"]: i for i in queued}
            it = iter(by_id[i] for i in ids)
            rebuilt = [next(it) if i.get("status") == "queued" else i
                       for i in items]
            self._save_unlocked(rebuilt)

    def pump_once(self) -> dict | None:
        """一次泵：记录 running 条目结局（终态 / 失联）；无进行中条目且无外部训练时
        启动队头。返回本次启动的条目（或 None）。

        本方法兼顾两条驱动：事件路径（进程退出→_settle_task→pump_once）与
        兜底轮询（继承条目 / 外部训练 / 失联）；启动了的条目带进程句柄时，
        自动挂等待线程（退出瞬间再次 pump→衔接）。
        """
        pending_watch: list = []
        launched = None
        with self._lock:
            if self._busy_checker is None or self._launcher is None:
                return None
            items = self._load_unlocked()
            changed = False

            # 1) running 条目的结局判定 → 记录结果（不依赖其它训练是否在跑）
            for it in items:
                if it.get("status") != "running":
                    continue
                if self._status_getter is None:
                    continue
                st = self._status_getter(it.get("run"))
                if st in _TERMINAL:
                    it["status"] = _TERMINAL[st]
                    it["ended_at"] = time.time()
                    changed = True
                elif st is None:
                    # run 失联（目录不存在）——不会再推进，记 failed
                    it["status"] = "failed"
                    it["error"] = "run 目录失联"
                    it["ended_at"] = time.time()
                    changed = True

            # 2) 无进行中条目且无外部训练 → 启动队头
            has_running = any(i.get("status") == "running" for i in items)
            if not has_running and not self._busy_checker():
                nxt = next((i for i in items if i.get("status") == "queued"), None)
                if nxt is not None:
                    try:
                        run_name, waitable = self._launch(nxt)
                        nxt["run"] = run_name
                        nxt["status"] = "running"
                        nxt["started_at"] = time.time()
                        launched = dict(nxt)
                        if waitable is not None:
                            pending_watch.append((nxt["id"], waitable))
                    except Exception as exc:      # noqa: BLE001（启动失败标 failed）
                        nxt["status"] = "failed"
                        nxt["error"] = str(exc)
                    changed = True

            if changed:
                self._save_unlocked(items)
        for item_id, waitable in pending_watch:
            self._start_watcher(item_id, waitable)
        return launched

    def _start_watcher(self, item_id: str, waitable) -> None:
        """为已启动条目挂进程退出等待（事件路径）；wait 返回→标终态→衔接。"""
        def _watch() -> None:
            try:
                waitable.wait()
            except Exception:      # noqa: BLE001（无法可靠等待→留给兜底轮询）
                return
            self._settle_task(item_id)
        threading.Thread(target=_watch, name=f"task-watch-{item_id}",
                         daemon=True).start()

    def _settle_task(self, item_id: str) -> None:
        """退出事件：标终态（仅读文件）→ 泵一次衔接下一任务；幂等。"""
        with self._lock:
            items = self._load_unlocked()
            it = next((i for i in items if i.get("id") == item_id), None)
            if it is None or it.get("status") != "running":
                return
            st = self._terminal_getter(it.get("run")) if self._terminal_getter else None
            it["status"] = _TERMINAL.get(st, "stopped")
            it["ended_at"] = time.time()
            self._save_unlocked(items)
        self.pump_once()

    def _launch(self, item: dict) -> tuple[str, object | None]:
        """执行启动；launcher 可返回 run 目录（无句柄）或 (run 目录, 进程句柄)。"""
        result = self._launcher(item)
        if isinstance(result, tuple):
            run_dir, waitable = result
        else:
            run_dir, waitable = result, None
        run_name = getattr(run_dir, "name", None) or Path(str(run_dir)).name
        return run_name, waitable
