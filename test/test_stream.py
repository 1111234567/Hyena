"""stream 模块测试：per-客户端消息序列（编号 / 初始批次 / 增量 / 缺口重发 /
重建 / 慢客户端断开 / 会话清理）与流式 gzip 封装。

驱动方式：同步直调观察线程的步骤方法（_drain_events / _advance_runs /
_assemble_domains）——确定性、无需起线程；另备线程冒烟。
"""
from __future__ import annotations

import json
import queue as queue_mod
import time
import zlib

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


def _drain(q):
    """取出并解析队列中的全部帧（None 关闭标记记作 ("__close__", None)）。"""
    frames = []
    while True:
        try:
            item = q.get_nowait()
        except queue_mod.Empty:
            break
        if item is None:
            frames.append(("__close__", None))
        else:
            frames.append(_decode_frame(item))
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
              window_size=16384, batch_bytes=262144, queue_size=2048):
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

    hub = StreamHub(assemblers=assemblers or [], tick=0.01, heartbeat=999.0,
                    window_size=window_size, batch_bytes=batch_bytes,
                    queue_size=queue_size,
                    read_jsonl_range=read_jsonl_range,
                    read_head=_read_head,
                    read_log_tail=read_log_tail,
                    read_json=read_json,
                    resolve_run=resolve_run,
                    assemble_low=assemble_low,
                    running_runs=lambda: dict(state["running"]),
                    read_sample_text=read_sample_text)
    return hub, state, runs_dir


def _connect(hub, client_id="c1", last=None):
    """同步连接：投事件 + 处理（生成初始交付），返回 (cid, q)。"""
    cid, q = hub.connect(client_id, last)
    hub._drain_events()
    return cid, q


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

def test_connect_initial(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1",
              metrics_lines=[{"event": "step", "step": 1, "loss": 5.0}],
              logs={"stdout": "line-a\nline-b\n"},
              samples={"step_1.txt": "hello"})
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    frames = _drain(q)
    kinds = [e for e, _ in frames]
    assert kinds[0] == "snapshot"
    assert frames[0][1]["id"] == 1
    assert [d["id"] for _, d in frames] == list(range(1, len(frames) + 1))
    assert "run-static" in kinds and "run-files" in kinds
    assert "run-metrics" in kinds and "run-log" in kinds and "run-sample" in kinds
    m = next(d for e, d in frames if e == "run-metrics")
    assert m["run"] == "r1" and m["reset"] is False
    assert m["events"][0]["step"] == 1
    c = hub._clients[cid]
    assert c.runs["r1"]["metrics"] > 0


def test_connect_no_running(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid, q = _connect(hub)
    frames = _drain(q)
    assert len(frames) == 1 and frames[0][0] == "snapshot"


def test_initial_segments_split(tmp_path):
    """全量 = 前缀为零的增量：小段上限下 metrics 拆多条消息（首推直达到尾）。"""
    hub, state, runs_dir = _make_hub(tmp_path, batch_bytes=64)
    lines = [{"event": "step", "step": i, "pad": "x" * 30} for i in range(1, 6)]
    _make_run(runs_dir, "r1", metrics_lines=lines)
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    frames = _drain(q)
    ms = [d for e, d in frames if e == "run-metrics"]
    assert len(ms) >= 2
    for prev, cur in zip(ms, ms[1:]):
        assert cur["start"] == prev["end"]
    c = hub._clients[cid]
    size = (runs_dir / "r1" / "metrics.jsonl").stat().st_size
    assert c.runs["r1"]["metrics"] == size


# ---------------------------------------------------------------------------
# 增量
# ---------------------------------------------------------------------------

def test_metrics_increment(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1")
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    p = runs_dir / "r1" / "metrics.jsonl"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "step", "step": 2, "loss": 4.0}) + "\n")
    hub._advance_runs()
    frames = _drain(q)
    m = next((d for e, d in frames if e == "run-metrics"), None)
    assert m is not None and m["reset"] is False
    assert m["events"][0]["step"] == 2
    hub._advance_runs()
    assert _drain(q) == []          # 无新数据：无新帧（low 变化无）


def test_new_run_birth(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid, q = _connect(hub)
    _drain(q)
    _make_run(runs_dir, "r2", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r2"] = {"name": "r2"}
    hub._advance_runs()
    frames = _drain(q)
    kinds = [e for e, _ in frames]
    assert "run-static" in kinds and "run-metrics" in kinds
    m = next(d for e, d in frames if e == "run-metrics")
    assert m["run"] == "r2"


def test_log_increment(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", logs={"stdout": "a\n"})
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    with open(runs_dir / "r1" / "stdout.log", "a", encoding="utf-8") as fh:
        fh.write("b\n")
    hub._advance_runs()
    frames = _drain(q)
    log = next(d for e, d in frames if e == "run-log")
    assert log["stdout"]["lines"] == ["b"]


def test_domain_updates(tmp_path):
    box = {"v": 1}
    hub, state, runs_dir = _make_hub(
        tmp_path, assemblers=[(0.0, lambda: {"demo": {"v": box["v"]}})])
    hub._assemble_domains()
    cid, q = _connect(hub)
    frames = _drain(q)
    assert frames[0][0] == "snapshot"
    assert frames[0][1]["domains"]["demo"] == {"v": 1}
    box["v"] = 2
    hub._assemble_domains()
    frames = _drain(q)
    assert len(frames) == 1
    event, data = frames[0]
    assert event == "update" and data["domain"] == "demo"
    assert data["data"] == {"v": 2}
    hub._assemble_domains()
    assert _drain(q) == []          # 无变化：无新帧


def test_metrics_rewrite_reset(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    p = runs_dir / "r1" / "metrics.jsonl"
    p.write_text(json.dumps({"event": "step", "step": 100}) + "\n",
                 encoding="utf-8")
    hub._advance_runs()
    frames = _drain(q)
    m = next((d for e, d in frames if e == "run-metrics"), None)
    assert m is not None and m["reset"] is True
    assert m["events"][0]["step"] == 100


# ---------------------------------------------------------------------------
# 缺口重发 / 重建 / 连接替换
# ---------------------------------------------------------------------------

def test_resend_gap(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    p = runs_dir / "r1" / "metrics.jsonl"
    for i in range(2, 5):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "step", "step": i}) + "\n")
        hub._advance_runs()
    _drain(q)
    total = hub._clients[cid].last_sent
    assert total > 3
    k = total - 2
    assert hub.request_resend(cid, k) is True
    hub._drain_events()
    frames = _drain(q)
    assert [d["id"] for _, d in frames] == [k + 1, k + 2]


def test_resume_no_gap(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid, q = _connect(hub)
    _drain(q)
    k = hub._clients[cid].last_sent
    cid2, q2 = _connect(hub, "c1", last=k)
    assert cid2 == cid
    frames = _drain(q2)
    # 旧队列被替换（收到关闭标记）；新队列无重发（直接续实时）
    assert all(e != "rebuild" for e, _ in frames)


def test_rebuild_out_of_window(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path, window_size=3)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    p = runs_dir / "r1" / "metrics.jsonl"
    for i in range(2, 8):
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "step", "step": i}) + "\n")
        hub._advance_runs()
    _drain(q)
    cid2, q2 = _connect(hub, "c1", last=1)   # 远低于窗口最早
    frames = _drain(q2)
    assert frames[0][0] == "rebuild"
    assert any(e == "snapshot" for e, _ in frames)
    assert "r1" in hub._clients[cid].runs


def test_rebuild_when_no_last(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid, q = _connect(hub)
    _drain(q)
    cid2, q2 = _connect(hub, "c1", last=None)
    frames = _drain(q2)
    assert frames[0][0] == "rebuild"


def test_reconnect_replaces_queue(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid, q = _connect(hub)
    _drain(q)
    k = hub._clients[cid].last_sent
    cid2, q2 = _connect(hub, "c1", last=k)
    assert cid2 == cid
    old_frames = _drain(q)                 # 旧队列：清空 + 关闭标记
    assert ("__close__", None) in old_frames or old_frames == []
    c = hub._clients[cid]
    assert c.queue is q2


def test_queue_full_drops_client(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path, queue_size=2)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}],
              logs={"stdout": "a\n"})
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    c = hub._clients[cid]
    assert c.queue is None                 # 初始批次撑满队列：断开该客户端
    assert cid in hub._clients             # 会话保留（等重连）


def test_disconnect_stops_delivery(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    _drain(q)
    hub.disconnect(cid, q)
    hub._drain_events()
    assert hub._clients[cid].queue is None
    p = runs_dir / "r1" / "metrics.jsonl"
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "step", "step": 2}) + "\n")
    hub._advance_runs()
    assert _drain(q) == []                 # 不再入队


def test_session_sweep(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    hub.session_ttl = -1.0
    cid, q = _connect(hub)
    hub.disconnect(cid, q)
    hub._drain_events()
    hub._sweep()
    cid2, q2 = _connect(hub, "c1", last=None)
    frames = _drain(q2)
    assert frames[0][0] == "snapshot"     # 新会话（无 last → 全新初始交付）


def test_session_expired_reconnect_sends_rebuild_first(tmp_path):
    """会话被回收（c is None）且客户端携带 last > 0 重连：必须先发 rebuild(id=1, session-expired) 再发 snapshot。"""
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1, "loss": 4.0}])
    state["running"]["r1"] = {"name": "r1"}
    hub.session_ttl = -1.0
    cid, q = _connect(hub, "c1", last=0)
    first_frames = _drain(q)
    assert first_frames[0][0] == "snapshot"
    last_id = first_frames[-1][1]["id"]
    assert last_id > 0

    hub.disconnect(cid, q)
    hub._drain_events()
    hub._sweep()
    assert "c1" not in hub._clients

    cid2, q2 = _connect(hub, "c1", last=last_id)
    assert cid2 == "c1"
    frames = _drain(q2)
    assert frames[0][0] == "rebuild"
    assert frames[0][1] == {"id": 1, "reason": "session-expired"}
    assert frames[1][0] == "snapshot"
    assert frames[1][1]["id"] == 2
    assert [d["id"] for _, d in frames] == list(range(1, len(frames) + 1))
    assert any(e == "run-metrics" for e, _ in frames)


def test_server_restart_reconnect_with_last_vs_fresh_zero(tmp_path):
    """模拟服务重启后的新 hub：旧客户端带 last > 0 → 先发 rebuild；全新客户端 last=0 → 直接 snapshot。"""
    hub, state, runs_dir = _make_hub(tmp_path)

    # 全新客户端（首次打开页面带 last=0）：不发 rebuild
    _, q_fresh = _connect(hub, "fresh-client", last=0)
    fresh_frames = _drain(q_fresh)
    assert len(fresh_frames) == 1
    assert fresh_frames[0][0] == "snapshot"
    assert fresh_frames[0][1]["id"] == 1

    # 旧页面在服务端重启后携带 last=42 重连：显式先发 rebuild(reason="session-expired")
    _, q_stale = _connect(hub, "stale-client", last=42)
    stale_frames = _drain(q_stale)
    assert [e for e, _ in stale_frames] == ["rebuild", "snapshot"]
    assert stale_frames[0][1] == {"id": 1, "reason": "session-expired"}
    assert stale_frames[1][1]["id"] == 2


def test_connect_anonymous(tmp_path):
    hub, state, runs_dir = _make_hub(tmp_path)
    cid1, q1 = _connect(hub, None)
    cid2, q2 = _connect(hub, None)
    assert cid1 != cid2
    assert cid1.startswith("anon-") and cid2.startswith("anon-")


def test_catchup_resumes_after_interrupt(tmp_path):
    """批次中断后续推：进度逐段保留；重连后从断点继续（start 接续不漏）。"""
    hub, state, runs_dir = _make_hub(tmp_path, batch_bytes=64, queue_size=6)
    lines = [{"event": "step", "step": i, "pad": "x" * 30} for i in range(1, 30)]
    _make_run(runs_dir, "r1", metrics_lines=lines)
    state["running"]["r1"] = {"name": "r1"}
    cid, q = _connect(hub)
    c = hub._clients[cid]
    # 前 5 条（snapshot + static + files + log×2）+ metrics 段 1 入队后撑满：
    # metrics 直推中途断开，但进度停在已发位置
    assert c.queue is None
    sent_upto = c.runs["r1"]["metrics"]
    assert sent_upto > 0
    size = (runs_dir / "r1" / "metrics.jsonl").stat().st_size
    assert sent_upto < size
    # 重连（resume，客户端已收前 6 条）+ 每拍消费：从断点续（多拍补齐）
    last_recv = c.last_sent
    hub.queue_size = 64              # 重连容量足够（模拟正常消费端）
    cid2, q2 = hub.connect("c1", last=last_recv)
    hub._drain_events()
    ms = []
    for _ in range(200):
        hub._advance_runs()
        ms.extend(d for e, d in _drain(q2) if e == "run-metrics")
        if c.runs["r1"]["metrics"] >= size:
            break
    assert c.runs["r1"]["metrics"] == size
    assert ms and ms[0]["start"] == sent_upto      # 从断点续（不漏）


# ---------------------------------------------------------------------------
# 读取原语 / 线程冒烟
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


def test_hub_threaded_smoke(tmp_path):
    """真线程冒烟：start → 连接 → 收初始批次；写新数据 → 收增量；stop 收关闭标记。"""
    hub, state, runs_dir = _make_hub(tmp_path)
    _make_run(runs_dir, "r1", metrics_lines=[{"event": "step", "step": 1}])
    state["running"]["r1"] = {"name": "r1"}
    hub.start()
    try:
        cid, q = hub.connect("tc", None)
        frames = []
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                item = q.get(timeout=0.2)
            except queue_mod.Empty:
                continue
            if item is None:
                break
            frames.append(_decode_frame(item))
            if any(e == "run-metrics" for e, _ in frames):
                break
        assert any(e == "snapshot" for e, _ in frames)
        assert any(e == "run-metrics" for e, _ in frames)
    finally:
        hub.stop()
    # stop 后：队列收到关闭标记（观察线程 finally → _close_all）
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue_mod.Empty:
            break
    assert None in items
