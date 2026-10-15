"""stream 模块测试：per-客户端消息序列（编号 / 初始批次 / 增量 / 缺口重发 /
重建 / 心跳 / 会话清理）与流式 gzip 封装。"""
from __future__ import annotations

import json
import threading
import time
import zlib

import pytest

from src.dashboard import _read_head, read_jsonl_range
from src.stream import (GzipStream, StreamHub, _read_new_lines, encode_frame)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _decode_frame(raw: bytes):
    """解析一帧 SSE 字节：返回 (event, data)。"""
    text = raw.decode("utf-8")
    event = None
    data = None
    for line in text.split("\n"):
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
    return event, data


class _FakeWriter:
    """收集写入字节的假 writer（hub 只调 write / flush）。"""

    def __init__(self):
        self.frames = []

    def write(self, data: bytes) -> None:
        self.frames.append(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FailingWriter(_FakeWriter):
    """在第 fail_at 次 write 起抛 OSError（模拟连接断开）。"""

    def __init__(self, fail_at):
        super().__init__()
        self.fail_at = fail_at

    def write(self, data: bytes) -> None:
        if len(self.frames) >= self.fail_at:
            raise OSError("broken pipe (模拟)")
        super().write(data)


def _drain(writer: _FakeWriter):
    """取出并解析 writer 收集的全部帧。"""
    frames = [_decode_frame(b) for b in writer.frames]
    writer.frames.clear()
    return frames


def _make_run(runs_dir, name="r1", metrics_lines=None, logs=None, samples=None):
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({"train": {"num_steps": 100}}), encoding="utf-8")
    if metrics_lines:
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(x) for x in metrics_lines) + "\n",
            encoding="utf-8")
    if logs:
        for key, fname in (("stdout", "stdout.log"), ("launch", "launch.log")):
            if key in logs:
                (run_dir / fname).write_text(logs[key], encoding="utf-8")
    if samples:
        d = run_dir / "samples"
        d.mkdir(exist_ok=True)
        for fname, text in samples.items():
            (d / fname).write_text(text, encoding="utf-8")
    return run_dir


def _make_hub(tmp_path, *, running=None, assemblers=None,
              window_size=16384, batch_bytes=262144, heartbeat=100.0):
    """构造 hub（假注入：真文件系统 + 内存 running 表）。"""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(exist_ok=True)
    state = {"running": running if running is not None else {}}

    def resolve_run(name):
        p = runs_dir / name
        return p if p.is_dir() else None

    def assemble_low(run_dir):
        samples = []
        sd = run_dir / "samples"
        if sd.is_dir():
            samples = sorted(p.name for p in sd.glob("*.txt"))
        return {"checkpoints": [], "samples": samples, "files": None,
                "manualLog": ""}

    def read_sample_text(run_dir, fname):
        p = run_dir / "samples" / fname
        if not p.is_file():
            return None
        return p.read_text(encoding="utf-8", errors="replace")

    def read_log_tail(run_dir, tail=400):
        out = {}
        for key, fname in (("stdout", "stdout.log"), ("launch", "launch.log")):
            p = run_dir / fname
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            out[key] = "\n".join(text.splitlines()[-tail:])
        return out

    def read_json(path):
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    hub = StreamHub(assemblers=assemblers or [], tick=0.01, heartbeat=heartbeat,
                    window_size=window_size, batch_bytes=batch_bytes,
                    read_jsonl_range=read_jsonl_range,
                    read_head=_read_head,
                    read_log_tail=read_log_tail,
                    read_json=read_json,
                    resolve_run=resolve_run,
                    assemble_low=assemble_low,
                    running_runs=lambda: dict(state["running"]),
                    read_sample_text=read_sample_text)
    return hub, state, runs_dir


def _open(hub, client_id="c1", last=None):
    """打开一条连接：acquire + attach + begin，返回 (session, conn, writer)。"""
    session, mode, resume_last = hub.acquire(client_id, last)
    w = _FakeWriter()
    conn = hub.attach(session, w)
    hub.begin_session(session, mode, resume_last)
    return session, conn, w


# ---------------------------------------------------------------------------
# 编码 / 流式 gzip
# ---------------------------------------------------------------------------

def test_encode_frame_roundtrip():
    raw = encode_frame("update", {"域": "值"})
    assert raw.endswith(b"\n\n")
    assert _decode_frame(raw) == ("update", {"域": "值"})


def test_gzip_stream_roundtrip():
    class W:
        def __init__(self):
            self.buf = b""

        def write(self, b):
            self.buf += b

        def flush(self):
            pass

    w = W()
    gz = GzipStream(w, True)
    gz.write(b"frame-one\n")
    gz.write(b"frame-two\n")
    gz.close()
    d = zlib.decompressobj(16 + 15)
    out = d.decompress(w.buf) + d.flush()
    assert out == b"frame-one\nframe-two\n"

    w2 = W()
    gz2 = GzipStream(w2, False)
    gz2.write(b"plain")
    gz2.close()
    assert w2.buf == b"plain"


# ---------------------------------------------------------------------------
# 初始批次
# ---------------------------------------------------------------------------

def test_initial_batch(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1",
              metrics_lines=[{"event": "step", "step": 1, "loss": 5.0}],
              logs={"stdout": "line-a\nline-b\n"},
              samples={"step_1.txt": "hello"})
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    frames = _drain(w)
    kinds = [e for e, _ in frames]
    assert kinds[0] == "snapshot"
    assert frames[0][1]["id"] == 1
    assert [d["id"] for _, d in frames] == list(range(1, len(frames) + 1))
    assert "run-static" in kinds and "run-files" in kinds
    assert "run-metrics" in kinds and "run-log" in kinds and "run-sample" in kinds
    m = next(d for e, d in frames if e == "run-metrics")
    assert m["run"] == "r1" and m["reset"] is False
    assert m["events"][0]["step"] == 1
    assert session.progress["r1"]["metrics"] > 0


def test_initial_no_running(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    session, conn, w = _open(hub)
    frames = _drain(w)
    assert len(frames) == 1 and frames[0][0] == "snapshot"


def test_initial_batch_split(tmp_path):
    """全量 = 前缀为零的增量：小段上限下 metrics 拆多条消息。"""
    hub, state, runs_dir = _make_hub(tmp_path, batch_bytes=64)
    lines = [{"event": "step", "step": i, "pad": "x" * 30} for i in range(1, 6)]
    _make_run(runs_dir, "r1", metrics_lines=lines)
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    frames = _drain(w)
    ms = [d for e, d in frames if e == "run-metrics"]
    assert len(ms) >= 2
    # 段连续（start 接上一段 end）
    for prev, cur in zip(ms, ms[1:]):
        assert cur["start"] == prev["end"]


# ---------------------------------------------------------------------------
# 增量
# ---------------------------------------------------------------------------

def test_metrics_increment(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1")
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    p = runs_dir / "r1" / "metrics.jsonl"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "step", "step": 2, "loss": 4.0}) + "\n")
    hub.step(session)
    frames = _drain(w)
    m = next((d for e, d in frames if e == "run-metrics"), None)
    assert m is not None and m["reset"] is False
    assert m["events"][0]["step"] == 2
    hub.step(session)
    assert _drain(w) == []          # 无新数据：无新帧


def test_new_run_birth(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    session, conn, w = _open(hub)
    _drain(w)
    _make_run(runs_dir, "r2", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r2"] = {"name": "r2"}
    hub.step(session)
    frames = _drain(w)
    kinds = [e for e, _ in frames]
    assert "run-static" in kinds and "run-metrics" in kinds
    m = next(d for e, d in frames if e == "run-metrics")
    assert m["run"] == "r2"


def test_log_increment(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", logs={"stdout": "a\n"})
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    with open(runs_dir / "r1" / "stdout.log", "a", encoding="utf-8") as fh:
        fh.write("b\n")
    hub.step(session)
    frames = _drain(w)
    log = next(d for e, d in frames if e == "run-log")
    assert log["stdout"]["lines"] == ["b"]


def test_domain_updates(tmp_path):
    box = {"v": 1}
    hub, state, runs_dir = _make_hub(
        tmp_path, assemblers=[(0.0, lambda: {"demo": {"v": box["v"]}})])
    hub._assemble_once()
    session, conn, w = _open(hub)
    frames = _drain(w)
    assert frames[0][0] == "snapshot"
    assert frames[0][1]["domains"]["demo"] == {"v": 1}
    box["v"] = 2
    hub._assemble_once()
    hub.step(session)
    frames = _drain(w)
    assert len(frames) == 1
    event, data = frames[0]
    assert event == "update" and data["domain"] == "demo"
    assert data["data"] == {"v": 2}
    hub._assemble_once()
    hub.step(session)
    assert _drain(w) == []          # 无变化：无新帧


def test_metrics_rewrite_reset(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    p = runs_dir / "r1" / "metrics.jsonl"
    p.write_text(json.dumps({"event": "step", "step": 100}) + "\n",
                 encoding="utf-8")
    hub.step(session)
    frames = _drain(w)
    m = next((d for e, d in frames if e == "run-metrics"), None)
    assert m is not None and m["reset"] is True
    assert m["events"][0]["step"] == 100


# ---------------------------------------------------------------------------
# 缺口重发 / 重建 / 心跳 / 会话
# ---------------------------------------------------------------------------

def test_resend_gap(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    p = runs_dir / "r1" / "metrics.jsonl"
    for i in range(2, 5):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "step", "step": i}) + "\n")
        hub.step(session)
    _drain(w)
    total = session.last_sent
    assert total > 3
    k = total - 2
    session2, mode, resume_last = hub.acquire("c1", k)
    assert session2 is session and mode == "resend"
    w2 = _FakeWriter()
    hub.attach(session, w2)
    hub.begin_session(session, mode, resume_last)
    frames = _drain(w2)
    assert [d["id"] for _, d in frames] == [k + 1, k + 2]


def test_resume_no_gap(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    session, conn, w = _open(hub)
    _drain(w)
    k = session.last_sent
    session2, mode, resume_last = hub.acquire("c1", k)
    assert mode == "resume"
    w2 = _FakeWriter()
    hub.attach(session, w2)
    hub.begin_session(session, mode, resume_last)
    assert _drain(w2) == []         # 无动作：直接续实时


def test_rebuild_out_of_window(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path, window_size=3)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    p = runs_dir / "r1" / "metrics.jsonl"
    for i in range(2, 8):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "step", "step": i}) + "\n")
        hub.step(session)
    _drain(w)
    session2, mode, resume_last = hub.acquire("c1", 1)   # 远低于窗口最早
    assert mode == "rebuild"
    w2 = _FakeWriter()
    hub.attach(session, w2)
    hub.begin_session(session, mode, resume_last)
    frames = _drain(w2)
    assert frames[0][0] == "rebuild"
    assert any(e == "snapshot" for e, _ in frames)
    assert "r1" in session.progress


def test_rebuild_when_no_last(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    session, conn, w = _open(hub)
    _drain(w)
    session2, mode, resume_last = hub.acquire("c1", None)
    assert mode == "rebuild"


def test_attach_replaces_conn(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    session, conn, w = _open(hub)
    assert conn.alive
    w2 = _FakeWriter()
    conn2 = hub.attach(session, w2)
    assert not conn.alive and conn2.alive
    assert session.conn is conn2
    hub.release(session, conn)      # 旧连接释放不弹掉新连接
    assert session.conn is conn2


def test_request_resend(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    session, conn, w = _open(hub)
    _drain(w)
    total = session.last_sent
    assert total >= 2
    assert hub.request_resend("c1", 1) is True
    hub.step(session)
    frames = _drain(w)
    assert [d["id"] for _, d in frames] == list(range(2, total + 1))


def test_heartbeat(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path, heartbeat=0.0)
    session, conn, w = _open(hub)
    _drain(w)
    hub.step(session)
    frames = _drain(w)
    assert any(e == "ping" for e, _ in frames)


def test_session_sweep(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    hub.session_ttl = -1.0
    session, conn, w = _open(hub)
    hub.release(session, conn)
    hub._sweep_sessions()
    session2, mode, resume_last = hub.acquire("c1", None)
    assert session2 is not session and mode == "initial"


def test_acquire_anonymous(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    s1, m1, _ = hub.acquire(None, None)
    s2, m2, _ = hub.acquire(None, None)
    assert s1 is not s2 and m1 == "initial" and m2 == "initial"
    assert s1.client_id.startswith("anon-")


# ---------------------------------------------------------------------------
# 读取原语
# ---------------------------------------------------------------------------

def test_read_new_lines_semantics(tmp_path):
    p = tmp_path / "f.log"
    p.write_bytes(b"a\nb\nhalf")
    lines, off = _read_new_lines(p, 0)
    assert lines == ["a", "b"] and off == 4
    lines2, off2 = _read_new_lines(p, off)
    assert lines2 == [] and off2 == off             # 半行留待下轮
    with open(p, "ab") as fh:
        fh.write(b"-line\n")
    lines3, off3 = _read_new_lines(p, off)
    assert lines3 == ["half-line"] and off3 > off


# ---------------------------------------------------------------------------
# 写失败语义：不烧号 / 批次断点续推 / 并发不死锁
# ---------------------------------------------------------------------------

def test_emit_write_failure_does_not_burn_id(tmp_path):
    """写失败：编号 / 窗口 / 进度均不推进——该号留给下一次成功发送。"""
    hub, state, runs_dir = _make_hub(tmp_path)
    session, mode, rl = hub.acquire("c1", None)
    fw = _FailingWriter(0)          # 立即失败
    hub.attach(session, fw)
    old_next = session.next_id
    old_sent = session.last_sent
    with pytest.raises(OSError):
        hub._emit(session, "update", {"domain": "d", "data": {}},
                  ("domain", "d"))
    assert session.next_id == old_next          # 编号未消耗
    assert session.last_sent == old_sent
    assert len(session.window) == 0
    w = _FakeWriter()
    hub.attach(session, w)
    hub._emit(session, "update", {"domain": "d", "data": {}},
              ("domain", "d"))
    frames = _drain(w)
    assert frames[0][1]["id"] == old_next       # 同号可用（未烧）


def test_batch_resume_after_interrupt(tmp_path):
    """批次中断后续推：已发段不重发、metrics 从断点继续、完成后转增量。"""
    hub, state, runs_dir = _make_hub(tmp_path, batch_bytes=64)
    lines = [{"event": "step", "step": i, "pad": "x" * 30} for i in range(1, 6)]
    _make_run(runs_dir, "r1", metrics_lines=lines)
    state["running"]["r1"] = {"name": "r1"}
    session, mode, rl = hub.acquire("c1", None)
    fw = _FailingWriter(fail_at=5)   # snapshot/static/files/段1/段2 后失败
    hub.attach(session, fw)
    with pytest.raises(OSError):
        hub.begin_session(session, mode, rl)
    st = session.progress["r1"]
    assert st["metrics"] > 0 and st["batch_done"] is False
    sent_upto = st["metrics"]
    # 重连（resume）：step 续推批次
    w2 = _FakeWriter()
    hub.attach(session, w2)
    hub.begin_session(session, "resume", session.last_sent)
    hub.step(session)
    frames = _drain(w2)
    kinds = [e for e, _ in frames]
    assert "run-static" not in kinds             # 已发过：不重发
    ms = [d for e, d in frames if e == "run-metrics"]
    assert ms and ms[0]["start"] == sent_upto    # 从断点续（不漏）
    assert session.progress["r1"]["batch_done"] is True


def test_concurrent_step_and_attach_no_deadlock(tmp_path):
    """并发压力：连接线程 step 与请求线程 acquire/attach 交替——不死锁。"""
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    session, mode, rl = hub.acquire("c1", None)
    w = _FakeWriter()
    hub.attach(session, w)
    hub.begin_session(session, mode, rl)
    _drain(w)
    stop = threading.Event()
    errors = []

    def stepper():
        try:
            while not stop.is_set():
                hub.step(session)
        except Exception as exc:               # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=stepper, daemon=True)
    t.start()
    try:
        for _ in range(60):
            s2, m2, rl2 = hub.acquire("c1", session.last_sent)
            w2 = _FakeWriter()
            hub.attach(session, w2)
            hub.begin_session(session, m2, rl2)
            time.sleep(0.001)
    finally:
        stop.set()
        t.join(timeout=5.0)
    assert not t.is_alive(), "死锁：stepper 线程未能退出"
    assert not errors
