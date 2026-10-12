"""训练队列：统一的任务调度面（事件驱动）。

队列存 console/queue.json（跨重启存活）；条目状态：queued / running / done /
failed / stopped。任务两种形态（kind）：「train」跑一个新 run（payload 为
intent 与 device / max_steps）；「resume」继续一个已有 run（payload 为 run
名）。

驱动方式为事件，无周期性轮询：
- 本进程启动的任务：launcher 返回进程句柄，等待线程在退出瞬间结算并衔接下一个；
- 控制台重启后的继承条目：按活跃进程表重开句柄挂等待（或对已结束的直接结算）；
- 外部训练（命令行 / 脚本启动）：队列发现「有等待任务而系统忙且无自管任务」
  时对活跃进程挂等待，全部结束后衔接。
繁忙判定 / 启动 / 状态读取 / 等待器构造均由调用方注入（dashboard 装配时
configure）——模块自身不依赖 activity / jobs。

边界：控制台进程关闭时队列停摆（本机自用工具，控制台开着是常态）。
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

_TERMINAL = {"done": "done", "error": "failed",
             "stopped": "stopped", "ended": "stopped"}


class TrainingQueue:
    """训练队列（线程安全；事件驱动——等待线程随任务生命周期启停）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._active_getter = None      # () -> list[dict]（活跃训练进程；空=闲）
        self._launcher = None           # (item) -> run 目录 或 (run 目录, 进程句柄)
        self._status_getter = None      # (run 名) -> 状态词 | None
        self._terminal_getter = None    # (run 名) -> 终态词 | None
        self._waiter_factory = None     # (pid, started_at) -> 等待器（有 .wait()）
        self._watched: set[str] = set()          # 已挂等待的条目 id
        self._external_watch = False             # 外部训练等待是否已挂

    # ---- 装配（组合根注入依赖） ----

    def configure(self, *, active_getter, launcher, status_getter,
                  waiter_factory, terminal_getter=None) -> None:
        """active_getter() -> list[dict]（活跃训练进程 [{"name", "pid", "started_at"}]；
        空列表 = 系统空闲）；
        launcher(item) -> run 目录，或 (run 目录, 进程句柄)（按条目 kind 分派启动——
        train / resume；句柄实现 wait() 即可，如 Popen）；
        status_getter(run_name) -> str | None（run 当前状态词，与 /api/runs 同口径）；
        waiter_factory(pid, started_at) -> 等待器（由 pid 重开句柄等待；有 .wait()）；
        terminal_getter(run_name) -> str | None（终态词——仅读文件，供退出事件用）。"""
        self._active_getter = active_getter
        self._launcher = launcher
        self._status_getter = status_getter
        self._terminal_getter = terminal_getter
        self._waiter_factory = waiter_factory

    def start(self) -> None:
        """初始化（幂等）：恢复继承条目（挂等待或结算）并泵一次。"""
        self.pump_once()

    def stop(self) -> None:
        """停止（幂等）：清等待标记（守护线程随进程退出）。"""
        with self._lock:
            self._watched.clear()
            self._external_watch = False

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
        if not isinstance(obj, list):
            return []
        return [i for i in obj if isinstance(i, dict)]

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

    # ---- 泵 ----

    def pump_once(self) -> dict | None:
        """一次泵：维持 running 条目（挂等待 / 结算）→ 启动队头 → 外部等待。

        触发点：提交 / 重排 / 任务退出（_settle_task）/ 控制台启动（start）。
        无周期性轮询——所有等待都挂在进程句柄上。
        """
        pending_watch: list = []      # [(条目 id, 等待器)]
        pending_external: list = []   # 外部活跃进程列表（挂等待）
        launched = None
        with self._lock:
            if self._launcher is None or self._active_getter is None:
                return None
            items = self._load_unlocked()
            changed = False
            active = self._active_getter() or []
            active_by_name = {e.get("name"): e for e in active}

            # 1) running 条目的维持：无等待者 → 挂（存活）或结算（已结束 / 失联）
            for it in items:
                if it.get("status") != "running" or it["id"] in self._watched:
                    continue
                entry = active_by_name.get(it.get("run"))
                if entry is not None:
                    # 继承条目且进程存活：重开句柄挂等待（等待线程负责结算）
                    waiter = self._make_waiter(entry)
                    if waiter is not None:
                        self._watched.add(it["id"])      # 先标记（防并发重挂）
                        pending_watch.append((it["id"], waiter))
                        continue
                # 进程不在（或无法构造等待器）→ 结算
                st = self._status_getter(it.get("run")) if self._status_getter else None
                if st in _TERMINAL:
                    it["status"] = _TERMINAL[st]
                    it["ended_at"] = time.time()
                    changed = True
                elif st is None or st == "empty":
                    # 不会再推进（run 目录失联 / 无痕迹）
                    it["status"] = "failed"
                    it["error"] = "run 目录失联"
                    it["ended_at"] = time.time()
                    changed = True
                # 其它状态词（异常组合）：下一轮再判

            # 2) 无进行中条目且无活跃训练 → 启动队头
            has_running = any(i.get("status") == "running" for i in items)
            if not has_running and not active:
                nxt = next((i for i in items if i.get("status") == "queued"), None)
                if nxt is not None:
                    try:
                        run_name, waitable = self._launch(nxt)
                        nxt["run"] = run_name
                        nxt["status"] = "running"
                        nxt["started_at"] = time.time()
                        launched = dict(nxt)
                        if waitable is not None:
                            self._watched.add(nxt["id"])
                            pending_watch.append((nxt["id"], waitable))
                    except Exception as exc:      # noqa: BLE001（启动失败标 failed）
                        nxt["status"] = "failed"
                        nxt["error"] = str(exc)
                    changed = True

            # 3) 有等待任务而系统忙（外部训练）→ 挂外部等待（结束即衔接）
            has_queued = any(i.get("status") == "queued" for i in items)
            if (has_queued
                    and not any(i.get("status") == "running" for i in items)
                    and active and not self._external_watch):
                self._external_watch = True
                pending_external = [dict(e) for e in active]

            if changed:
                self._save_unlocked(items)
        for item_id, waitable in pending_watch:
            self._start_watcher(item_id, waitable)
        if pending_external:
            self._start_external_watch(pending_external)
        return launched

    # ---- 事件等待 ----

    def _start_watcher(self, item_id: str, waitable) -> None:
        """挂进程退出等待；wait 返回 → 结算并衔接。"""
        def _watch() -> None:
            try:
                waitable.wait()
            except Exception:      # noqa: BLE001（等待失败：下次泵的维持路径会重试）
                with self._lock:
                    self._watched.discard(item_id)
                return
            self._settle_task(item_id)
        threading.Thread(target=_watch, name=f"task-watch-{item_id}",
                         daemon=True).start()

    def _start_external_watch(self, entries: list) -> None:
        """挂外部训练等待（全部结束 → 清标记 → 泵一次衔接等待任务）。"""
        def _watch() -> None:
            try:
                for e in entries:
                    waiter = self._make_waiter(e)
                    if waiter is not None:
                        waiter.wait()
            except Exception:      # noqa: BLE001
                pass
            finally:
                with self._lock:
                    self._external_watch = False
            self.pump_once()
        threading.Thread(target=_watch, name="external-watch", daemon=True).start()

    def _settle_task(self, item_id: str) -> None:
        """退出事件：标终态（仅读文件）→ 清等待标记 → 泵一次衔接；幂等。"""
        with self._lock:
            self._watched.discard(item_id)
            items = self._load_unlocked()
            it = next((i for i in items if i.get("id") == item_id), None)
            if it is None or it.get("status") != "running":
                return
            st = self._terminal_getter(it.get("run")) if self._terminal_getter else None
            it["status"] = _TERMINAL.get(st, "stopped")
            it["ended_at"] = time.time()
            self._save_unlocked(items)
        self.pump_once()

    def _make_waiter(self, entry: dict):
        """由活跃进程条目构造等待器（缺 pid / 工厂缺失 → None）。"""
        if self._waiter_factory is None:
            return None
        pid = entry.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            return None
        try:
            return self._waiter_factory(pid, entry.get("started_at"))
        except Exception:      # noqa: BLE001
            return None

    def _launch(self, item: dict) -> tuple[str, object | None]:
        """执行启动；launcher 可返回 run 目录（无句柄）或 (run 目录, 进程句柄)。"""
        result = self._launcher(item)
        if isinstance(result, tuple):
            run_dir, waitable = result
        else:
            run_dir, waitable = result, None
        run_name = getattr(run_dir, "name", None) or Path(str(run_dir)).name
        return run_name, waitable
