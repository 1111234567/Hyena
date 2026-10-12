"""训练作业队列：排队与自动衔接。

队列存 console/queue.json（跨重启存活）；条目状态：queued / running / done /
failed / stopped。「泵」由控制台守护线程驱动（每 30 秒一次）：空闲时启动队头；
running 条目对应的 run 到达终态时记录结果。繁忙判定与启动函数由调用方注入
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

    # ---- 装配（组合根注入依赖） ----

    def configure(self, *, busy_checker, launcher, status_getter) -> None:
        """busy_checker() -> bool（有活跃训练作业）；
        launcher(intent, device, max_steps) -> run 目录（启动训练）；
        status_getter(run_name) -> str | None（run 当前状态词，与 /api/runs 同口径）。"""
        self._busy_checker = busy_checker
        self._launcher = launcher
        self._status_getter = status_getter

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

    def add(self, intent: dict, *, device: str = "auto",
            max_steps: int | None = None) -> dict:
        """入队（intent 应在调用侧先校验）；返回条目。"""
        with self._lock:
            items = self._load_unlocked()
            item = {
                "id": uuid.uuid4().hex[:8],
                "name": str(intent.get("name") or "unnamed"),
                "intent": intent,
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

    def start_item(self, item_id: str) -> dict:
        """立即启动某条目（需无活跃训练）；失败抛 KeyError / ValueError / RuntimeError。"""
        with self._lock:
            items = self._load_unlocked()
            item = next((i for i in items if i.get("id") == item_id), None)
            if item is None:
                raise KeyError(item_id)
            if item.get("status") != "queued":
                raise ValueError(f"条目状态为 {item.get('status')}，无法启动")
            if self._busy_checker is not None and self._busy_checker():
                raise RuntimeError("已有训练在运行，暂不能立即启动")
            item["run"] = self._launch(item)
            item["status"] = "running"
            item["started_at"] = time.time()
            self._save_unlocked(items)
            return dict(item)

    def pump_once(self) -> dict | None:
        """一次泵：记录 running 条目结局（终态 / 失联）；无进行中条目且无外部训练时
        启动队头。返回本次启动的条目（或 None）。"""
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
            launched = None
            if not has_running and not self._busy_checker():
                nxt = next((i for i in items if i.get("status") == "queued"), None)
                if nxt is not None:
                    try:
                        nxt["run"] = self._launch(nxt)
                        nxt["status"] = "running"
                        nxt["started_at"] = time.time()
                        launched = dict(nxt)
                    except Exception as exc:      # noqa: BLE001（启动失败标 failed）
                        nxt["status"] = "failed"
                        nxt["error"] = str(exc)
                    changed = True

            if changed:
                self._save_unlocked(items)
            return launched

    def _launch(self, item: dict) -> str:
        run_dir = self._launcher(item.get("intent") or {},
                                 item.get("device") or "auto",
                                 item.get("max_steps"))
        return getattr(run_dir, "name", None) or Path(str(run_dir)).name
