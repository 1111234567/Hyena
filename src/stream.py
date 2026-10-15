"""控制台推送流：per-客户端消息序列（SSE 下行长流）。

模型：每个客户端一条独立序列——服务端为每个客户端独立编号、独立发送
（不广播）。客户端只维护一个数字 last（已收最大消息 id）：

- 缺口重发：客户端发现跳号 → POST /api/stream/resync（带 last）→ 服务端
  重发缺口；服务端从建连参数 last 发现缺口 → 重发；
- 重发依据 = 每客户端已发窗口（id → 重放依据）；窗口外 / 无会话状态 →
  全量重建（rebuild 标记 + 初始批次）。
- 「全量 = 前缀为零的增量」：初始批次即普通分段消息（不做巨型帧）。

结构：
- GzipStream：流式 gzip 写封装（每帧 Z_SYNC_FLUSH——帧级实时）。
- encode_frame：SSE 帧编码（消息 payload 携带 id；心跳不编号）。
- ClientSession：客户端会话（跨连接存活）——编号器 / 发送进度 / 已发窗口。
- StreamHub：组装器（域数据共享计算）+ 会话管理 + 会话发送步骤。

数据读取经注入（read_jsonl_range / read_head / read_log_tail / read_json /
resolve_run / assemble_low / running_runs / read_sample_text）——模块自身
不依赖 dashboard。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
import zlib
from collections import deque
from pathlib import Path

PING_FRAME = b"event: ping\ndata: {}\n\n"

_HEAD_BYTES = 256             # 重写检测首部采样字节数（与 dashboard 同值）
_LOG_FILES = (("stdout", "stdout.log"), ("launch", "launch.log"))
_LOG_TAIL_BYTES = 262144      # 日志尾部窗口字节数（与 dashboard._LOG_TAIL_BYTES 对齐）

DEFAULT_WINDOW_SIZE = 16384   # 已发消息窗口（条）——覆盖断线 20+ 分钟的续传
DEFAULT_BATCH_BYTES = 262144  # 初始批次单段上限（字节）——全量分段消息
DEFAULT_SESSION_TTL = 1800.0  # 会话保留时长（断线超过它重连 → 全量重建）
LOW_CHECK_INTERVAL = 2.0      # 低频件（检查点/采样/文件）检查节流（秒）


def encode_frame(event: str, data) -> bytes:
    """SSE 帧编码：event 行 + 单行 JSON data + 空行（\n\n 分隔）。"""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


class GzipStream:
    """流式 gzip 写封装（统一编码管线的流式出口）。

    enabled 时每帧 compress + Z_SYNC_FLUSH（帧级实时：心跳与更新不被压缩
    缓冲扣住）；close() 收尾（Z_FINISH 写出 gzip 尾部）。
    """

    def __init__(self, wfile, enabled: bool):
        self._wfile = wfile
        self.enabled = bool(enabled)
        if self.enabled:
            self._comp = zlib.compressobj(6, zlib.DEFLATED, 16 + 15)

    def write(self, data: bytes) -> None:
        if self.enabled:
            out = self._comp.compress(data)
            out += self._comp.flush(zlib.Z_SYNC_FLUSH)
        else:
            out = data
        self._wfile.write(out)
        self._wfile.flush()

    def close(self) -> None:
        if not self.enabled:
            return
        out = self._comp.flush()
        if out:
            self._wfile.write(out)
            self._wfile.flush()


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


def _file_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


class ClientConn:
    """一条连接的写侧：writer + 存活标志（新连接替换旧连接时置 False）。"""

    def __init__(self, writer):
        self.writer = writer
        self.alive = True


class ClientSession:
    """客户端会话（跨连接存活）：编号器 / 发送进度 / 已发窗口。"""

    def __init__(self, client_id: str, window_size: int = DEFAULT_WINDOW_SIZE):
        self.client_id = client_id
        self.lock = threading.RLock()
        self.next_id = 1
        self.last_sent = 0
        self.window: deque = deque(maxlen=int(window_size))   # (id, replay)
        self.progress: dict[str, dict] = {}   # run -> 发送进度（数据位置）
        self.dom_gen: dict[str, int] = {}     # domain -> 已发代数
        self.pending_resend: int | None = None
        self.conn: ClientConn | None = None
        self.last_seen = time.time()
        self.last_hb = time.time()


class StreamHub:
    """推送中枢：组装器（域数据共享计算）+ 客户端会话表。

    - 域数据：按组装器节奏计算（共享一份）；各会话对比代数、自行发更新消息。
    - 会话发送步骤（step）：连接线程每 tick 调用——重发处理 / 域更新 /
      run 增量（含新 run 出生 / 重写 reset）/ 心跳。
    """

    def __init__(self, *, assemblers, tick: float = 0.5, heartbeat: float = 15.0,
                 window_size: int = DEFAULT_WINDOW_SIZE,
                 batch_bytes: int = DEFAULT_BATCH_BYTES,
                 session_ttl: float = DEFAULT_SESSION_TTL,
                 read_jsonl_range, read_head, read_log_tail, read_json,
                 resolve_run, assemble_low, running_runs, read_sample_text):
        self._assemblers = [(float(i), fn) for i, fn in assemblers]
        self.tick = float(tick)
        self.heartbeat = float(heartbeat)
        self.window_size = int(window_size)
        self.batch_bytes = int(batch_bytes)
        self.session_ttl = float(session_ttl)
        self._read_jsonl_range = read_jsonl_range
        self._read_head = read_head
        self._read_log_tail = read_log_tail
        self._read_json = read_json
        self._resolve_run = resolve_run
        self._assemble_low = assemble_low
        self._running_runs = running_runs
        self._read_sample_text = read_sample_text
        self._lock = threading.RLock()        # 锁序：仅「会话锁 → hub 锁」单向嵌套（无环）
        self._sessions: dict[str, ClientSession] = {}
        self._domains: dict[str, dict] = {}   # name -> {"gen": g, "data": d}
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
        with self._lock:
            conns = [s.conn for s in self._sessions.values() if s.conn is not None]
        for c in conns:
            c.alive = False                   # 连接线程据此自行退出

    def wake(self) -> None:
        """动作后立即跑一轮组装（由写请求路径调用）。"""
        self._wake.set()

    # ---- 会话 ----

    def acquire(self, client_id: str | None,
                last: int | None) -> tuple[ClientSession, str, int | None]:
        """连接建立：取/建会话并判定起步模式。

        返回 (session, mode, resume_last)——mode ∈ initial / resend / resume /
        rebuild。
        """
        with self._lock:
            if not client_id:
                client_id = f"anon-{uuid.uuid4().hex[:12]}"
            session = self._sessions.get(client_id)
            if session is None:
                session = ClientSession(client_id, self.window_size)
                self._sessions[client_id] = session
                return session, "initial", None
            if last is None:
                return session, "rebuild", None
            if last >= session.last_sent:
                return session, "resume", last
            earliest = session.window[0][0] if session.window else None
            if earliest is not None and last + 1 >= earliest:
                return session, "resend", last
            return session, "rebuild", None

    def attach(self, session: ClientSession, writer) -> ClientConn:
        """绑定新连接（替换旧连接：旧连接标记关闭后自行退出）。

        锁序：不嵌套持锁（先 hub 锁短段、后会话锁段）——与连接线程的
        「会话锁 → hub 锁」方向不构成环。
        """
        conn = ClientConn(writer)
        with self._lock:
            session.last_seen = time.time()   # 会话清理保护（两段之间不被清理）
        with session.lock:
            old = session.conn
            if old is not None:
                old.alive = False
            session.conn = conn
            session.last_seen = time.time()
            session.last_hb = time.time()
        return conn

    def release(self, session: ClientSession, conn: ClientConn) -> None:
        with session.lock:
            if session.conn is conn:
                session.conn = None
            session.last_seen = time.time()

    def request_resend(self, client_id: str, last: int) -> bool:
        """客户端报告缺口（跳号 / 落后）——待发送步骤处理。"""
        with self._lock:
            session = self._sessions.get(client_id)
        if session is None:
            return False
        with session.lock:
            if session.conn is None:
                return False
            session.pending_resend = last
        return True

    # ---- 连接线程入口 ----

    def begin_session(self, session: ClientSession, mode: str,
                      last: int | None) -> None:
        """连接起步动作：初始批次 / 重发缺口 / 重建 / 直接续实时。"""
        with session.lock:
            conn = session.conn
            if conn is None or not conn.alive:
                return
            if mode == "initial":
                self._send_initial(session)
            elif mode == "rebuild":
                self._rebuild(session, reason="no-session-state")
            elif mode == "resend":
                if not self._resend(session, last):
                    self._rebuild(session, reason="resend-out-of-window")
            # resume：无需动作（直接进入实时）

    def step(self, session: ClientSession) -> None:
        """会话发送步骤（连接线程每 tick 调用）。"""
        with session.lock:
            conn = session.conn
            if conn is None or not conn.alive:
                return
            if session.pending_resend is not None:
                last = session.pending_resend
                session.pending_resend = None
                if not self._resend(session, last):
                    self._rebuild(session, reason="resend-out-of-window")
            self._poll_domains(session)
            try:
                running = self._running_runs() or {}
            except Exception:                  # noqa: BLE001（探测失败不中断推送）
                running = {}
            for name in running:
                st = session.progress.get(name)
                if st is None or not st.get("batch_done"):
                    self._send_run_batch(session, name)   # 新 run 出生 / 批次续推
                else:
                    self._poll_run_increments(session, name, st)
            now = time.time()
            if now - session.last_hb >= self.heartbeat:
                conn.writer.write(PING_FRAME)
                session.last_hb = now
            session.last_seen = now

    # ---- 发送 ----

    def _emit(self, session: ClientSession, event: str, data: dict,
              replay: tuple) -> None:
        """新消息：编号 + 发送 + 记入窗口。

        写失败（连接已断）时异常直接飞出——编号 / 窗口 / 发送进度均不推进
        （该号留给下一次成功发送；上层据此退出连接循环）。
        """
        conn = session.conn
        msg_id = session.next_id
        payload = {"id": msg_id, **data}
        conn.writer.write(encode_frame(event, payload))
        session.next_id = msg_id + 1
        session.window.append((msg_id, replay))
        session.last_sent = msg_id

    def _emit_replay(self, session: ClientSession, msg_id: int, event: str,
                     data: dict) -> None:
        """重发：原编号原样重发（不推进编号器 / 不记窗口）。"""
        conn = session.conn
        payload = {"id": msg_id, **data}
        conn.writer.write(encode_frame(event, payload))

    # ---- 初始批次 / 重建 ----

    def _send_initial(self, session: ClientSession) -> None:
        """初始批次：域快照 → 运行中训练逐个推（static / files / metrics
        全量[分段] / logs 尾部 / 最新样本）。"""
        with self._lock:
            domains = {name: e["data"] for name, e in self._domains.items()}
            gens = {name: e["gen"] for name, e in self._domains.items()}
        self._emit(session, "snapshot", {"domains": domains}, ("domains",))
        session.dom_gen = dict(gens)
        try:
            running = self._running_runs() or {}
        except Exception:                      # noqa: BLE001
            running = {}
        for name in running:
            self._send_run_batch(session, name)

    def _rebuild(self, session: ClientSession, reason: str) -> bool:
        """全量重建：清发送进度 → rebuild 标记 → 初始批次。"""
        session.progress.clear()
        session.dom_gen.clear()
        self._emit(session, "rebuild", {"reason": reason}, ("rebuild",))
        self._send_initial(session)
        return True

    def _send_run_batch(self, session: ClientSession, run: str) -> None:
        """单个 run 的初始批次（也用于新 run 出生 / 中断后续推）。

        断点续推：发送进度保存在 session.progress[run]（static/files 只发一次，
        metrics 逐段推进）——中途断开后重入从断点继续（不重已发段、不漏）。
        """
        run_dir = self._resolve_run(run)
        if run_dir is None:
            return
        st = session.progress.get(run)
        if st is None:
            st = {"metrics": 0, "metrics_head": None, "metrics_mtime": None,
                  "logs": {}, "low": None, "low_at": 0.0,
                  "static_sent": False, "logs_sent": False,
                  "batch_done": False}
            session.progress[run] = st
        # 静态件 + 低频件（一次）
        if not st.get("static_sent"):
            try:
                static = {"config": self._read_json(run_dir / "config.json") or {},
                          "env": self._read_json(run_dir / "env.json") or {},
                          "intent": self._read_json(run_dir / "intent.json") or {}}
            except Exception:                  # noqa: BLE001
                static = {"config": {}, "env": {}, "intent": {}}
            self._emit(session, "run-static", {"run": run, **static},
                       ("run-static", run))
            try:
                low = self._assemble_low(run_dir)
            except OSError:
                low = {}
            self._emit(session, "run-files", {"run": run, **low},
                       ("run-files", run))
            st["static_sent"] = True
            st["low"] = low
            st["low_at"] = time.time()
        # metrics 全量（分段消息；从已发位置续）
        path = run_dir / "metrics.jsonl"
        offset = st.get("metrics", 0)
        for _ in range(100000):                # 防御上限（正常远不可达）
            try:
                size = path.stat().st_size
            except OSError:
                break
            if offset >= size:
                break
            events, end = self._read_jsonl_range(path, offset,
                                                 max_bytes=self.batch_bytes)
            if not events and end == offset:
                break                          # 只剩半行（或不可读）：留待实时
            self._emit(session, "run-metrics",
                       {"run": run, "start": offset, "end": end,
                        "events": events, "mtime": _file_mtime(path),
                        "reset": False},
                       ("run-metrics", run, offset, end, False))
            offset = end
            st["metrics"] = offset             # 逐段推进（中断安全）
        st["metrics_head"] = (self._read_head(path, min(offset, _HEAD_BYTES))
                              if offset > 0 else None)
        st["metrics_mtime"] = _file_mtime(path)
        # logs 尾部窗口 + 最新样本（一次）
        if not st.get("logs_sent"):
            try:
                log_tail = self._read_log_tail(run_dir)
            except Exception:                  # noqa: BLE001
                log_tail = {"stdout": "", "launch": ""}
            for key, fname in _LOG_FILES:
                text = (log_tail or {}).get(key) or ""
                try:
                    size = (run_dir / fname).stat().st_size
                except OSError:
                    size = 0
                lines = text.split("\n") if text else []
                start = max(0, size - _LOG_TAIL_BYTES)
                self._emit(session, "run-log",
                           {"run": run, key: {"start": start, "end": size,
                                               "lines": lines}},
                           ("run-log", run, key, start, size))
                st["logs"][key] = size
            sample = self._latest_sample(run_dir)
            if sample is not None:
                self._emit(session, "run-sample", {"run": run, **sample},
                           ("run-sample", run))
            st["logs_sent"] = True
        st["batch_done"] = True

    # ---- 重发 ----

    def _resend(self, session: ClientSession, last: int) -> bool:
        """重发窗口内 [last+1, last_sent] 的消息（原编号）；不可精确重发 → False。"""
        items = [(mid, replay) for (mid, replay) in session.window if mid > last]
        if not items:
            return True
        if items[0][0] != last + 1:
            return False                       # 窗口不连续（防御）
        for mid, replay in items:
            if not self._replay_item(session, mid, replay):
                return False
        return True

    def _replay_item(self, session: ClientSession, msg_id: int,
                     replay: tuple) -> bool:
        """按重放依据重发一条消息。返回 False = 无法精确重放（转重建）。"""
        kind = replay[0]
        args = replay[1:]
        if kind == "domains":
            with self._lock:
                domains = {name: e["data"] for name, e in self._domains.items()}
            self._emit_replay(session, msg_id, "snapshot", {"domains": domains})
            return True
        if kind == "domain":
            name = args[0]
            with self._lock:
                e = self._domains.get(name)
            self._emit_replay(session, msg_id, "update",
                              {"domain": name,
                               "data": (e or {}).get("data")})
            return True
        if kind == "run-static":
            run = args[0]
            run_dir = self._resolve_run(run)
            static = {"config": {}, "env": {}, "intent": {}}
            if run_dir is not None:
                try:
                    static = {"config": self._read_json(run_dir / "config.json") or {},
                              "env": self._read_json(run_dir / "env.json") or {},
                              "intent": self._read_json(run_dir / "intent.json") or {}}
                except Exception:              # noqa: BLE001
                    pass
            self._emit_replay(session, msg_id, "run-static",
                              {"run": run, **static})
            return True
        if kind == "run-files":
            run = args[0]
            run_dir = self._resolve_run(run)
            data: dict = {"run": run}
            if run_dir is not None:
                try:
                    data.update(self._assemble_low(run_dir))
                except OSError:
                    pass
            self._emit_replay(session, msg_id, "run-files", data)
            return True
        if kind == "run-metrics":
            run, start, end, reset = args
            run_dir = self._resolve_run(run)
            if run_dir is None:
                return False
            events, end2 = self._read_jsonl_range(
                run_dir / "metrics.jsonl", start, max_bytes=max(0, end - start))
            if end2 != end:
                return False                   # 文件已变（重写 / 截断）
            self._emit_replay(session, msg_id, "run-metrics",
                              {"run": run, "start": start, "end": end,
                               "events": events,
                               "mtime": _file_mtime(run_dir / "metrics.jsonl"),
                               "reset": reset})
            return True
        if kind == "run-log":
            run, key, start, end = args
            run_dir = self._resolve_run(run)
            lines: list[str] = []
            new_end = end
            if run_dir is not None:
                # 日志为重放优先的展示窗口：直接给当前尾部（尽力语义）
                try:
                    tail = self._read_log_tail(run_dir) or {}
                except Exception:              # noqa: BLE001
                    tail = {}
                text = tail.get(key) or ""
                try:
                    new_end = (run_dir / dict(_LOG_FILES).get(key, "stdout.log")).stat().st_size
                except OSError:
                    new_end = end
                lines = text.split("\n") if text else []
                start = max(0, new_end - _LOG_TAIL_BYTES)
            self._emit_replay(session, msg_id, "run-log",
                              {"run": run, key: {"start": start, "end": new_end,
                                                  "lines": lines}})
            return True
        if kind == "run-sample":
            run = args[0]
            run_dir = self._resolve_run(run)
            data = {"run": run, "name": None, "text": None}
            if run_dir is not None:
                sample = self._latest_sample(run_dir)
                if sample is not None:
                    data.update(sample)
            self._emit_replay(session, msg_id, "run-sample", data)
            return True
        if kind == "rebuild":
            self._emit_replay(session, msg_id, "rebuild", {"reason": "replayed"})
            return True
        return True

    # ---- 实时轮询 ----

    def _poll_domains(self, session: ClientSession) -> None:
        with self._lock:
            items = list(self._domains.items())
        for name, e in items:
            if session.dom_gen.get(name) != e["gen"]:
                self._emit(session, "update", {"domain": name, "data": e["data"]},
                           ("domain", name))
                session.dom_gen[name] = e["gen"]

    def _poll_run_increments(self, session: ClientSession, run: str,
                             st: dict) -> None:
        run_dir = self._resolve_run(run)
        if run_dir is None:
            return
        path = run_dir / "metrics.jsonl"
        if self._metrics_rewritten(path, st):
            # 重写：分段全量（首段带 reset 标记）
            offset = 0
            for _ in range(100000):
                try:
                    size = path.stat().st_size
                except OSError:
                    break
                if offset >= size:
                    break
                events, end = self._read_jsonl_range(path, offset,
                                                     max_bytes=self.batch_bytes)
                if not events and end == offset:
                    break
                self._emit(session, "run-metrics",
                           {"run": run, "start": offset, "end": end,
                            "events": events, "mtime": _file_mtime(path),
                            "reset": offset == 0},
                           ("run-metrics", run, offset, end, offset == 0))
                offset = end
            st["metrics"] = offset
            st["metrics_head"] = (self._read_head(path, min(offset, _HEAD_BYTES))
                                  if offset > 0 else None)
            st["metrics_mtime"] = _file_mtime(path)
        else:
            try:
                events, end = self._read_jsonl_range(path, st["metrics"])
            except Exception:                  # noqa: BLE001
                events, end = [], st["metrics"]
            if end != st["metrics"]:
                self._emit(session, "run-metrics",
                           {"run": run, "start": st["metrics"], "end": end,
                            "events": events, "mtime": _file_mtime(path),
                            "reset": False},
                           ("run-metrics", run, st["metrics"], end, False))
                st["metrics"] = end
                st["metrics_head"] = (self._read_head(path, min(end, _HEAD_BYTES))
                                      if end > 0 else None)
                st["metrics_mtime"] = _file_mtime(path)
        for key, fname in _LOG_FILES:
            offset = st["logs"].get(key, 0)
            lines, new_off = _read_new_lines(run_dir / fname, offset)
            if new_off != offset:
                st["logs"][key] = new_off
            if lines:
                self._emit(session, "run-log",
                           {"run": run, key: {"start": offset, "end": new_off,
                                               "lines": lines}},
                           ("run-log", run, key, offset, new_off))
        now = time.time()
        if now - st.get("low_at", 0.0) >= LOW_CHECK_INTERVAL:
            st["low_at"] = now
            try:
                low = self._assemble_low(run_dir)
            except OSError:
                low = None
            if low is not None and low != st.get("low"):
                st["low"] = low
                self._emit(session, "run-files", {"run": run, **low},
                           ("run-files", run))

    def _metrics_rewritten(self, path: Path, st: dict) -> bool:
        """重写检测（与 dashboard.metrics_stats 同源三判据）。"""
        prev = st.get("metrics", 0)
        if prev <= 0:
            return False
        try:
            size = path.stat().st_size
        except OSError:
            return False
        head = self._read_head(path, min(prev, _HEAD_BYTES))
        prev_head = st.get("metrics_head")
        if head is not None and prev_head is not None:
            k = min(len(head), len(prev_head))
            if prev_head[:k] != head[:k]:
                return True
        if size < prev:
            return True
        prev_mtime = st.get("metrics_mtime")
        if (size == prev and prev_mtime is not None
                and abs((_file_mtime(path) or 0.0) - prev_mtime) > 1e-6):
            return True
        return False

    def _latest_sample(self, run_dir: Path) -> dict | None:
        """最新样本文本（{name, text}）；无样本返回 None。"""
        samples_dir = run_dir / "samples"
        try:
            names = sorted(p.name for p in samples_dir.glob("*.txt"))
        except OSError:
            return None
        if not names:
            return None
        fname = names[-1]
        try:
            text = self._read_sample_text(run_dir, fname) or ""
        except Exception:                      # noqa: BLE001
            text = ""
        return {"name": fname, "text": text}

    # ---- 观察循环（组装 + 会话清理） ----

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self.tick)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                self._assemble_once()
                self._sweep_sessions()
            except Exception as exc:           # noqa: BLE001（单轮失败不停止）
                print(f"[stream] hub loop error: {exc!r}")

    def _assemble_once(self) -> None:
        now = time.time()
        for i, (interval, fn) in enumerate(self._assemblers):
            if now - self._asm_at[i] < interval:
                continue
            self._asm_at[i] = now
            try:
                domains = fn()
            except Exception:                  # noqa: BLE001
                continue
            if not isinstance(domains, dict):
                continue
            with self._lock:
                for name, data in domains.items():
                    e = self._domains.get(name)
                    if e is None or e.get("data") != data:
                        gen = (e or {}).get("gen", 0) + 1
                        self._domains[name] = {"gen": gen, "data": data}

    def _sweep_sessions(self) -> None:
        now = time.time()
        stale: list[str] = []
        with self._lock:
            for cid, s in self._sessions.items():
                if s.conn is None and now - s.last_seen > self.session_ttl:
                    stale.append(cid)
            for cid in stale:
                del self._sessions[cid]
