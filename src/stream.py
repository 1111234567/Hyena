"""控制台推送流：per-客户端消息序列（SSE 下行长流）。

架构（单一写者 + 消息传递——零锁）：

- 观察线程（唯一生产者）：独占全部「数据 → 消息」状态——域组装、run
  增量读取、每客户端编号器 / 已发历史 / 发送队列 / 数据位置。消息的
  生成、编号、入队均在此线程内完成（无第二方触碰，无需锁）。
- 发送循环（每连接一个，handler 线程内）：只消费自己的队列、只写自己
  的 socket（gzip 状态与心跳亦归它）。
- 连接事件邮箱：handler 只投递事件（connect / disconnect / resend），
  不触碰任何共享状态。

消息（事件名）：snapshot / update（域数据）；rebuild（全量重建标记）；
run-static / run-files / run-log / run-sample / run-metrics（训练详情）；
ping（心跳，不编号）。

交付语义：
- 「全量 = 前缀为零的增量」：新客户端 / 新 run 的初次交付即分段消息
  （不做巨型帧）；其后每拍增量推进（每客户端限步数，首次直推全量）。
- 缺口重发：客户端跳号 → POST /api/stream/resync（带 last）→ resend
  事件 → 从已发历史重发缺口；重连（connect 带 last）同路径。
- 窗口外 / 无会话状态 / 无法精确重放 → rebuild + 初始批次。
- 慢客户端：队列满即断开该连接（它自行重连按缺口续传）。

数据读取经注入（read_jsonl_range / read_head / read_log_tail / read_json /
resolve_run / assemble_low / running_runs / read_sample_text）——模块自身
不依赖 dashboard。
"""
from __future__ import annotations

import json
import queue as queue_mod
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
DEFAULT_BATCH_BYTES = 262144  # 单段消息字节上限（分段推进）
DEFAULT_SESSION_TTL = 1800.0  # 会话保留时长（断线超过它重连 → 全量重建）
DEFAULT_QUEUE_SIZE = 2048     # 每连接发送队列容量（条）——满即断开该连接
SEGMENTS_PER_TICK = 8         # 常规推进：每客户端每拍最多段数（首次 / 重写直推不限）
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


class _Client:
    """客户端会话（观察线程独占——零锁）。

    字段：编号器 / 已发历史窗口 / 发送队列（None = 离线） / 各运行中 run
    的数据位置与已发标记。
    """

    def __init__(self, client_id: str, window_size: int):
        self.client_id = client_id
        self.next_id = 1
        self.last_sent = 0
        self.history: deque = deque(maxlen=int(window_size))   # (id, replay)
        self.queue = None                    # 当前连接的发送队列（消息 bytes）
        self.runs: dict[str, dict] = {}      # run -> {"metrics": pos, "logs": {}}
        self.last_seen = time.time()


class StreamHub:
    """推送中枢：观察线程（唯一生产者）+ 每连接发送队列 + 连接事件邮箱。"""

    def __init__(self, *, assemblers, tick: float = 0.5, heartbeat: float = 15.0,
                 window_size: int = DEFAULT_WINDOW_SIZE,
                 batch_bytes: int = DEFAULT_BATCH_BYTES,
                 session_ttl: float = DEFAULT_SESSION_TTL,
                 queue_size: int = DEFAULT_QUEUE_SIZE,
                 read_jsonl_range, read_head, read_log_tail, read_json,
                 resolve_run, assemble_low, running_runs, read_sample_text):
        self._assemblers = [(float(i), fn) for i, fn in assemblers]
        self.tick = float(tick)
        self.heartbeat = float(heartbeat)
        self.window_size = int(window_size)
        self.batch_bytes = int(batch_bytes)
        self.session_ttl = float(session_ttl)
        self.queue_size = int(queue_size)
        self._read_jsonl_range = read_jsonl_range
        self._read_head = read_head
        self._read_log_tail = read_log_tail
        self._read_json = read_json
        self._resolve_run = resolve_run
        self._assemble_low = assemble_low
        self._running_runs = running_runs
        self._read_sample_text = read_sample_text
        # 观察线程独占状态（无锁）：
        self._clients: dict[str, _Client] = {}
        self._domains: dict[str, dict] = {}          # name -> data
        self._run_meta: dict[str, dict] = {}         # run -> 重写检测基线 / 低频件
        self._asm_at: list[float] = [0.0] * len(self._assemblers)
        # 跨线程通信（消息，非共享状态）：
        self._events: queue_mod.Queue = queue_mod.Queue()   # handler -> 观察线程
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
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def wake(self) -> None:
        """动作后立即跑一轮（由写请求路径调用）。"""
        self._wake.set()

    # ---- 对外接口（handler 调用：只投递事件） ----

    def connect(self, client_id: str | None, last: int | None):
        """连接建立：投递事件，返回（规范化客户端 id, 消息队列）。"""
        cid = client_id or f"anon-{uuid.uuid4().hex[:12]}"
        q: queue_mod.Queue = queue_mod.Queue(maxsize=self.queue_size)
        self._events.put(("connect", cid, last, q))
        self.wake()
        return cid, q

    def disconnect(self, client_id: str, q) -> None:
        """连接断开：投递事件（观察线程比对当前队列后清理）。"""
        self._events.put(("disconnect", client_id, q))
        self.wake()

    def request_resend(self, client_id: str, last: int) -> bool:
        """客户端报告缺口（跳号 / 落后）→ 投递 resend 事件。"""
        self._events.put(("resend", client_id, last))
        self.wake()
        return True

    # ---- 观察线程 ----

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                self._wake.wait(timeout=self.tick)
                self._wake.clear()
                if self._stop.is_set():
                    return
                try:
                    self._drain_events()
                    self._assemble_domains()
                    self._advance_runs()
                    self._sweep()
                except Exception as exc:           # noqa: BLE001（单轮失败不停止）
                    print(f"[stream] hub loop error: {exc!r}")
        finally:
            self._close_all()                      # 停机：唤醒全部发送循环退出

    def _close_all(self) -> None:
        for c in self._clients.values():
            if c.queue is not None:
                self._close_queue(c.queue)
                c.queue = None

    def _close_queue(self, q) -> None:
        """关闭一个发送队列：清掉积压、投 None（发送循环见 None 退出）。"""
        try:
            while True:
                q.get_nowait()
        except queue_mod.Empty:
            pass
        try:
            q.put_nowait(None)
        except queue_mod.Full:
            pass

    # ---- 连接事件 ----

    def _drain_events(self) -> None:
        while True:
            try:
                ev = self._events.get_nowait()
            except queue_mod.Empty:
                return
            kind = ev[0]
            if kind == "connect":
                _, cid, last, q = ev
                self._on_connect(cid, last, q)
            elif kind == "disconnect":
                _, cid, q = ev
                c = self._clients.get(cid)
                if c is not None and c.queue is q:
                    c.queue = None
            elif kind == "resend":
                _, cid, last = ev
                c = self._clients.get(cid)
                if c is not None and c.queue is not None:
                    if not self._resend(c, last):
                        self._rebuild(c, "resend-out-of-window")

    def _on_connect(self, cid: str, last: int | None, q) -> None:
        c = self._clients.get(cid)
        if c is None:
            c = _Client(cid, self.window_size)
            self._clients[cid] = c
            c.queue = q
            if last is not None and last > 0:
                self._rebuild(c, "session-expired")
            else:
                self._start_client(c)
            return
        old = c.queue
        c.queue = q
        if old is not None and old is not q:
            self._close_queue(old)                 # 替换旧连接：旧发送循环退出
        if last is None:
            self._rebuild(c, "no-session-state")
        elif last >= c.last_sent:
            pass                                   # resume：直接续实时
        else:
            earliest = c.history[0][0] if c.history else None
            if earliest is not None and last + 1 >= earliest:
                if not self._resend(c, last):
                    self._rebuild(c, "resend-out-of-window")
            else:
                self._rebuild(c, "resend-out-of-window")
        c.last_seen = time.time()

    def _start_client(self, c: _Client) -> None:
        """初始交付：域快照 → 各运行中 run 初发（static / files / logs /
        样本 / metrics 全量分段直推）。"""
        self._send(c, "snapshot", {"domains": dict(self._domains)}, ("domains",))
        try:
            running = self._running_runs() or {}
        except Exception:                          # noqa: BLE001
            running = {}
        for run in running:
            run_dir = self._resolve_run(run)
            if run_dir is None:
                continue
            self._ensure_run_meta(run, run_dir)   # 重写检测基线（初读前建立）
            st = c.runs.get(run)
            if st is None:
                st = {"metrics": 0, "logs": {}}
                c.runs[run] = st
            if not self._send_run_initial(c, run, run_dir, st):
                return                             # 客户端掉线：中止

    def _ensure_run_meta(self, run: str, run_dir: Path) -> dict:
        """确保 run 的全局元（重写检测基线 / 低频件节流）已建立。"""
        meta = self._run_meta.get(run)
        if meta is None:
            meta = {"low": None, "low_at": 0.0, "sample_name": None}
            self._run_meta[run] = meta
            self._metrics_rewritten(run_dir / "metrics.jsonl", meta)
        return meta

    def _rebuild(self, c: _Client, reason: str) -> None:
        """全量重建：rebuild 标记 + 清进度 + 初始交付。"""
        if not self._send(c, "rebuild", {"reason": reason}, ("rebuild",)):
            return
        c.runs.clear()
        self._start_client(c)

    # ---- 发送（编号 + 入队 + 记历史） ----

    def _send(self, c: _Client, event: str, data: dict, replay: tuple) -> bool:
        """新消息：编号 + 入队 + 记历史。入队失败（慢客户端被断开）→ False。"""
        msg_id = c.next_id
        payload = {"id": msg_id, **data}
        if not self._enqueue(c, encode_frame(event, payload)):
            return False
        c.next_id = msg_id + 1
        c.history.append((msg_id, replay))
        c.last_sent = msg_id
        return True

    def _send_replay(self, c: _Client, msg_id: int, event: str, data: dict) -> bool:
        """重发：原编号原样重发（不推进编号器 / 不记历史）。"""
        return self._enqueue(c, encode_frame(event, {"id": msg_id, **data}))

    def _enqueue(self, c: _Client, message: bytes) -> bool:
        q = c.queue
        if q is None:
            return False
        try:
            q.put_nowait(message)
            return True
        except queue_mod.Full:
            # 慢客户端：断开该连接（它自行重连按缺口续传）
            c.queue = None
            self._close_queue(q)
            return False

    def _broadcast(self, event: str, data: dict, replay: tuple) -> None:
        for c in list(self._clients.values()):
            if c.queue is not None:
                self._send(c, event, data, replay)

    # ---- 重发（从已发历史回放缺口） ----

    def _resend(self, c: _Client, last: int) -> bool:
        """重发 [last+1, last_sent]；不可精确重放 → False（转重建）。"""
        items = [(mid, rp) for (mid, rp) in c.history if mid > last]
        if not items:
            return True
        if items[0][0] != last + 1:
            return False                           # 窗口不连续（防御）
        for mid, rp in items:
            if not self._replay_item(c, mid, rp):
                return False
        return True

    def _replay_item(self, c: _Client, msg_id: int, replay: tuple) -> bool:
        """按重放依据重发一条消息。返回 False = 无法精确重放（转重建）。"""
        kind = replay[0]
        args = replay[1:]
        if kind == "domains":
            return self._send_replay(c, msg_id, "snapshot",
                                     {"domains": dict(self._domains)})
        if kind == "domain":
            name = args[0]
            return self._send_replay(c, msg_id, "update",
                                     {"domain": name,
                                      "data": self._domains.get(name)})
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
            return self._send_replay(c, msg_id, "run-static",
                                     {"run": run, **static})
        if kind == "run-files":
            run = args[0]
            run_dir = self._resolve_run(run)
            data: dict = {"run": run}
            if run_dir is not None:
                try:
                    data.update(self._assemble_low(run_dir))
                except OSError:
                    pass
            return self._send_replay(c, msg_id, "run-files", data)
        if kind == "run-metrics":
            run, start, end, reset = args
            run_dir = self._resolve_run(run)
            if run_dir is None:
                return False
            events, end2 = self._read_jsonl_range(
                run_dir / "metrics.jsonl", start, max_bytes=max(0, end - start))
            if end2 != end:
                return False                       # 文件已变（重写 / 截断）
            return self._send_replay(c, msg_id, "run-metrics",
                                     {"run": run, "start": start, "end": end,
                                      "events": events,
                                      "mtime": _file_mtime(run_dir / "metrics.jsonl"),
                                      "reset": reset})
        if kind == "run-log":
            run, key, start, end = args
            run_dir = self._resolve_run(run)
            lines: list[str] = []
            new_end = end
            if run_dir is not None:
                # 日志为重放优先的展示窗口：直接给当前尾部（尽力语义）
                seg = self._log_tail_segment(run_dir, key)
                start, new_end, lines = seg
            return self._send_replay(c, msg_id, "run-log",
                                     {"run": run, key: {"start": start, "end": new_end,
                                                         "lines": lines}})
        if kind == "run-sample":
            run = args[0]
            run_dir = self._resolve_run(run)
            data = {"run": run, "name": None, "text": None}
            if run_dir is not None:
                sample = self._latest_sample(run_dir)
                if sample is not None:
                    data.update(sample)
            return self._send_replay(c, msg_id, "run-sample", data)
        if kind == "rebuild":
            return self._send_replay(c, msg_id, "rebuild", {"reason": "replayed"})
        return True

    # ---- 域数据 ----

    def _assemble_domains(self) -> None:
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
            for name, data in domains.items():
                if self._domains.get(name) == data:
                    continue
                self._domains[name] = data
                self._broadcast("update", {"domain": name, "data": data},
                                ("domain", name))

    # ---- 运行中训练推进 ----

    def _advance_runs(self) -> None:
        try:
            running = self._running_runs() or {}
        except Exception:                      # noqa: BLE001
            running = {}
        for run in list(self._run_meta):
            if run not in running:
                del self._run_meta[run]        # 运行结束后不再保留全局检测基线
        for run in running:
            run_dir = self._resolve_run(run)
            if run_dir is None:
                continue
            meta = self._ensure_run_meta(run, run_dir)
            path = run_dir / "metrics.jsonl"
            if self._metrics_rewritten(path, meta):
                # 文件重写：所有看过该 run 的在线客户端 → 重置 + 全量重推
                for c in list(self._clients.values()):
                    if c.queue is None:
                        continue
                    st = c.runs.get(run)
                    if st is None:
                        continue
                    st["metrics"] = 0
                    self._push_metrics(c, run, run_dir, st, max_segments=None,
                                       reset=True)
            # 逐客户端推进（全部在观察线程内串行——无并发）
            for c in list(self._clients.values()):
                if c.queue is None:
                    continue
                st = c.runs.get(run)
                if st is None:
                    # 首次见该 run（新客户端 / 新 run 出生）：初发
                    st = {"metrics": 0, "logs": {}}
                    c.runs[run] = st
                    if not self._send_run_initial(c, run, run_dir, st):
                        continue
                    continue
                self._push_metrics(c, run, run_dir, st,
                                   max_segments=SEGMENTS_PER_TICK)
                self._push_logs(c, run, run_dir, st)
            # 低频件（全局节流；变化即广播）
            now = time.time()
            if now - meta.get("low_at", 0.0) >= LOW_CHECK_INTERVAL:
                meta["low_at"] = now
                try:
                    low = self._assemble_low(run_dir)
                except OSError:
                    low = None
                if low is not None and low != meta.get("low"):
                    meta["low"] = low
                    self._broadcast("run-files", {"run": run, **low},
                                    ("run-files", run))
                    samples = low.get("samples") or []
                    if samples:
                        latest = self._latest_sample(run_dir)
                        if latest and latest["name"] != meta.get("sample_name"):
                            meta["sample_name"] = latest["name"]
                            self._broadcast("run-sample", {"run": run, **latest},
                                            ("run-sample", run))

    def _send_run_initial(self, c: _Client, run: str, run_dir: Path,
                          st: dict) -> bool:
        """run 初发：static / files / logs 尾部窗口 / 样本 / metrics 全量分段。"""
        try:
            static = {"config": self._read_json(run_dir / "config.json") or {},
                      "env": self._read_json(run_dir / "env.json") or {},
                      "intent": self._read_json(run_dir / "intent.json") or {}}
        except Exception:                      # noqa: BLE001
            static = {"config": {}, "env": {}, "intent": {}}
        if not self._send(c, "run-static", {"run": run, **static},
                          ("run-static", run)):
            return False
        try:
            low = self._assemble_low(run_dir)
        except OSError:
            low = {}
        if not self._send(c, "run-files", {"run": run, **low},
                          ("run-files", run)):
            return False
        for key, _fname in _LOG_FILES:
            start, end, lines = self._log_tail_segment(run_dir, key)
            if not self._send(c, "run-log",
                              {"run": run, key: {"start": start, "end": end,
                                                  "lines": lines}},
                              ("run-log", run, key, start, end)):
                return False
            st["logs"][key] = end
        sample = self._latest_sample(run_dir)
        if sample is not None:
            if not self._send(c, "run-sample", {"run": run, **sample},
                              ("run-sample", run)):
                return False
        self._push_metrics(c, run, run_dir, st, max_segments=None)
        return True

    def _push_metrics(self, c: _Client, run: str, run_dir: Path, st: dict,
                      max_segments: int | None, reset: bool = False) -> None:
        """从客户端进度推进 metrics 分段（max_segments=None = 直到追平）。"""
        path = run_dir / "metrics.jsonl"
        pos = st.get("metrics", 0)
        segs = 0
        first = True
        while max_segments is None or segs < max_segments:
            try:
                size = path.stat().st_size
            except OSError:
                break
            if pos >= size:
                break
            events, end = self._read_jsonl_range(path, pos,
                                                 max_bytes=self.batch_bytes)
            if not events and end == pos:
                break                          # 只剩半行（或不可读）：留待下轮
            if not self._send(c, "run-metrics",
                              {"run": run, "start": pos, "end": end,
                               "events": events, "mtime": _file_mtime(path),
                               "reset": reset and first},
                              ("run-metrics", run, pos, end, reset and first)):
                return                         # 客户端掉线：进度保留在 st
            pos = end
            st["metrics"] = pos
            segs += 1
            first = False

    def _push_logs(self, c: _Client, run: str, run_dir: Path, st: dict) -> None:
        for key, fname in _LOG_FILES:
            pos = st["logs"].get(key, 0)
            lines, new_pos = _read_new_lines(run_dir / fname, pos)
            if new_pos == pos:
                continue
            st["logs"][key] = new_pos
            self._send(c, "run-log",
                       {"run": run, key: {"start": pos, "end": new_pos,
                                           "lines": lines}},
                       ("run-log", run, key, pos, new_pos))

    def _log_tail_segment(self, run_dir: Path, key: str) -> tuple[int, int, list[str]]:
        """日志尾部窗口段（初发 / 重放的近似段）：(start, end, lines)。"""
        fname = dict(_LOG_FILES).get(key, "stdout.log")
        path = run_dir / fname
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        try:
            tail = self._read_log_tail(run_dir) or {}
        except Exception:                      # noqa: BLE001
            tail = {}
        text = tail.get(key) or ""
        lines = text.split("\n") if text else []
        start = max(0, size - _LOG_TAIL_BYTES)
        return start, size, lines

    def _metrics_rewritten(self, path: Path, meta: dict) -> bool:
        """重写检测（与 dashboard.metrics_stats 同源三判据；基线随检测更新）。"""
        try:
            size = path.stat().st_size
        except OSError:
            return False
        cur_head = self._read_head(path, _HEAD_BYTES)
        cur_mtime = _file_mtime(path)
        prev_size = meta.get("size")
        prev_head = meta.get("head")
        prev_mtime = meta.get("mtime")
        rewritten = False
        if prev_size is not None:
            if size < prev_size:
                rewritten = True               # 截断
            elif cur_head is not None and prev_head is not None:
                k = min(len(cur_head), len(prev_head))
                if prev_head[:k] != cur_head[:k]:
                    rewritten = True           # 已消费区前缀被改（重写嫌疑）
            if (not rewritten and size == prev_size and prev_mtime is not None
                    and abs((cur_mtime or 0.0) - prev_mtime) > 1e-6):
                rewritten = True               # 等长重写
        meta["size"] = size
        meta["head"] = cur_head
        meta["mtime"] = cur_mtime
        return rewritten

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

    # ---- 会话清理 ----

    def _sweep(self) -> None:
        now = time.time()
        for cid in [cid for cid, c in self._clients.items()
                    if c.queue is None and now - c.last_seen > self.session_ttl]:
            del self._clients[cid]
