"""控制台推送流：SSE 下行长流（连接管理 + 观察循环 + 变化广播）。

与 Pando 的推送形态对齐（快照 + 增量）；载体为 SSE（text/event-stream）
单向下行长流：客户端经 REST 发命令，经本流接收状态推送。

- StreamHub：连接注册（每连接一个发送队列）+ 观察循环（按节奏组装 → 与上轮
  对比 → 变化域广播 update 帧）+ wake（动作后立即跑一轮）；
- RunFeed：run 详情增量源（metrics / 日志 / 低频件），观察 runs 目录下的全部
  run（文件有变化才读；无变化零输出）；首轮为基准建立（记 offset，不推）——
  历史由前端经 REST 首拉获取。

阈值与节奏由调用方（dashboard.serve）注入——模块自身不依赖 dashboard。
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

PING_FRAME = b"event: ping\ndata: {}\n\n"


def encode_frame(event: str, data) -> bytes:
    """SSE 帧编码：event 行 + 单行 JSON data + 空行（\n\n 分隔）。"""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


def _read_new_lines(path: Path, offset: int) -> tuple[list[str], int]:
    """从 offset 读文本文件的新完整行（半行留待下轮）：(lines, new_offset)。

    无完整行 / 文件不可读时返回空列表、offset 不变。
    """
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if size <= offset:
        return [], offset
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            raw = fh.read()
    except OSError:
        return [], offset
    cut = raw.rfind(b"\n")
    if cut < 0:
        return [], offset
    new_offset = offset + cut + 1
    text = raw[: cut + 1].decode("utf-8", errors="replace")
    return text.splitlines(), new_offset


class PushConnection:
    """一条推送连接：广播方投递帧、连接线程取出写出（单写者）。"""

    def __init__(self, max_pending: int = 1000):
        self.queue: queue.Queue = queue.Queue(maxsize=max_pending)
        self.alive = True

    def put(self, frame: bytes) -> None:
        """投递一帧；积压（慢客户端）时放弃该连接（连接线程据此退出）。"""
        if not self.alive:
            return
        try:
            self.queue.put_nowait(frame)
        except queue.Full:
            self.alive = False
            try:
                self.queue.get_nowait()      # 腾位后放入哨兵
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(b"")
            except queue.Full:
                pass

    def get(self, timeout: float) -> bytes | None:
        """取一帧；超时返回 None（心跳时机）；哨兵为空字节串。"""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None


class StreamHub:
    """推送中枢：连接注册 + 观察循环 + 变化广播。

    assemblers：[(interval_s, fn)]——fn() -> {domain: data}；循环按各自节奏调用，
                逐域与上次结果对比，有变化的域以 update 帧广播（无变化零输出）。
    feeds：      [fn]——fn() -> [(event, data)]；增量源每轮调用，返回要广播的帧。
    无客户端连接时整轮跳过（含资源采样）。
    """

    def __init__(self, *, assemblers, feeds=(), tick: float = 1.0,
                 heartbeat: float = 15.0):
        self._assemblers = [(float(i), fn) for i, fn in assemblers]
        self._feeds = list(feeds)
        self.tick = float(tick)
        self.heartbeat = float(heartbeat)
        self._lock = threading.Lock()
        self._connections: list[PushConnection] = []
        self._last: dict[str, object] = {}
        self._asm_at: list[float] = [0.0] * len(self._assemblers)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---- 生命周期 ----

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="stream-loop",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def wake(self) -> None:
        """动作后立即跑一轮（由写请求路径调用）。"""
        self._wake.set()

    # ---- 连接 ----

    def register(self) -> PushConnection:
        conn = PushConnection()
        with self._lock:
            self._connections.append(conn)
        return conn

    def unregister(self, conn: PushConnection) -> None:
        with self._lock:
            if conn in self._connections:
                self._connections.remove(conn)

    def _has_connections(self) -> bool:
        with self._lock:
            return bool(self._connections)

    def snapshot_frame(self) -> bytes:
        """全量快照帧（连接建立时发）：逐一调用全部组装器取当前值。

        单个组装器失败时跳过其域（快照部分可用；循环侧下一轮会有 update 补）。
        """
        domains: dict[str, object] = {}
        for _, fn in self._assemblers:
            try:
                domains.update(fn())
            except Exception as exc:      # noqa: BLE001（观察循环不因单域失败中断）
                print(f"[stream] snapshot assembler failed: {exc!r}")
        return encode_frame("snapshot", {"domains": domains})

    def _broadcast(self, event: str, data) -> None:
        frame = encode_frame(event, data)
        with self._lock:
            conns = list(self._connections)
        for conn in conns:
            conn.put(frame)

    # ---- 观察循环 ----

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self.tick)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                self._poll_once()
            except Exception as exc:      # noqa: BLE001（循环不因单轮失败停止）
                print(f"[stream] poll error: {exc!r}")

    def _poll_once(self) -> None:
        if not self._has_connections():
            return                        # 无连接：整轮跳过（含采样与增量读取）
        now = time.time()
        for i, (interval, fn) in enumerate(self._assemblers):
            if now - self._asm_at[i] < interval:
                continue
            self._asm_at[i] = now
            domains = fn()
            for name, data in domains.items():
                if name in self._last and data == self._last[name]:
                    continue
                self._last[name] = data
                self._broadcast("update", {"domain": name, "data": data})
        for feed in self._feeds:
            for event, data in feed():
                self._broadcast(event, data)


class RunFeed:
    """run 详情增量源：metrics / 日志 / 低频件的「变化 → 帧」。

    观察 runs 目录下的全部 run（惰性：metrics / 日志按字节 offset 增量读，文件
    无变化零读取；低频件全量组装后与上轮对比）。首轮为基准建立（记 offset 与
    低频件基准，不产生帧）。

    注入项：read_jsonl_range / read_head（读取原语，来自 dashboard）、
    assemble_low（低频件组装回调：checkpoints / samples / files / manualLog）。
    """

    def __init__(self, *, runs_dir, read_jsonl_range, read_head, assemble_low,
                 log_files=(("stdout", "stdout.log"), ("launch", "launch.log"))):
        self._runs_dir = Path(runs_dir)
        self._read_jsonl_range = read_jsonl_range
        self._read_head = read_head
        self._assemble_low = assemble_low
        self._log_files = tuple(log_files)
        self._state: dict[str, dict] = {}

    def _make_state(self, run_dir: Path) -> dict:
        """基准状态：当前文件尾 offset + 低频件当前值（首轮不推）。"""
        state = {
            "metrics_offset": _file_size(run_dir / "metrics.jsonl"),
            "metrics_head": self._read_head(run_dir / "metrics.jsonl"),
            "metrics_mtime": _file_mtime(run_dir / "metrics.jsonl"),
            "log_offsets": {key: _file_size(run_dir / fname)
                            for key, fname in self._log_files},
            "low": None,
        }
        try:
            state["low"] = self._assemble_low(run_dir)
        except OSError:
            state["low"] = None
        return state

    def _metrics_reset(self, path: Path, state: dict) -> bool:
        """重写检测（与 REST 端点同源判据）：文件回退 / 首部变化 / 等长重写。"""
        try:
            st = path.stat()
        except OSError:
            return False
        offset = state.get("metrics_offset", 0)
        head = self._read_head(path)
        prev_head = state.get("metrics_head")
        prev_mtime = state.get("metrics_mtime")
        reset = (
            st.st_size < offset
            or (offset > 0 and prev_head is not None and head is not None
                and head != prev_head)
            or (offset > 0 and st.st_size == offset and prev_mtime is not None
                and abs(st.st_mtime - prev_mtime) > 1e-6)
        )
        state["metrics_head"] = head
        state["metrics_mtime"] = st.st_mtime
        return reset

    def _poll_run(self, run_dir: Path, state: dict) -> list[tuple[str, dict]]:
        out: list[tuple[str, dict]] = []
        path = run_dir / "metrics.jsonl"
        if self._metrics_reset(path, state):
            events, offset = self._read_jsonl_range(path, 0)
            state["metrics_offset"] = offset
            out.append(("run-metrics", {"run": run_dir.name, "reset": True,
                                        "events": events, "offset": offset,
                                        "mtime": _file_mtime(path)}))
        else:
            events, offset = self._read_jsonl_range(path,
                                                    state["metrics_offset"])
            if offset != state["metrics_offset"]:
                state["metrics_offset"] = offset
            if events:
                out.append(("run-metrics", {"run": run_dir.name, "reset": False,
                                            "events": events, "offset": offset,
                                            "mtime": _file_mtime(path)}))

        log_update: dict[str, list[str]] = {}
        for key, fname in self._log_files:
            offset = state["log_offsets"].get(key, 0)
            lines, new_offset = _read_new_lines(run_dir / fname, offset)
            if new_offset != offset:
                state["log_offsets"][key] = new_offset
            if lines:
                log_update[key] = lines
        if log_update:
            out.append(("run-log", {"run": run_dir.name, **log_update}))

        try:
            low = self._assemble_low(run_dir)
        except OSError:
            low = None
        if low is not None and low != state["low"]:
            state["low"] = low
            out.append(("run-files", {"run": run_dir.name, **low}))
        return out

    def poll(self) -> list[tuple[str, dict]]:
        """一轮观察：返回要广播的帧列表（无变化为空列表）。"""
        frames: list[tuple[str, dict]] = []
        if not self._runs_dir.is_dir():
            return frames
        seen = set()
        for d in sorted(self._runs_dir.iterdir()):
            if not d.is_dir():
                continue
            seen.add(d.name)
            state = self._state.get(d.name)
            if state is None:
                self._state[d.name] = self._make_state(d)
                continue
            frames.extend(self._poll_run(d, state))
        for name in list(self._state):
            if name not in seen:
                del self._state[name]           # run 已删除：清理状态
        return frames


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _file_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None
