"""stream 模块测试：推送循环（变化检测 / 广播 / 连接管理 / wake）与 RunFeed 增量。"""
from __future__ import annotations

import json
import queue
import shutil
import time

from src.dashboard import _read_head, read_jsonl_range
from src.stream import (PushConnection, RunFeed, StreamHub, _read_new_lines,
                        encode_frame)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _wait_for(cond, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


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


def _next(conn: PushConnection, timeout=5.0):
    """从连接队列取一帧（超时返回 None）。"""
    try:
        raw = conn.queue.get(timeout=timeout)
    except queue.Empty:
        return None
    return _decode_frame(raw)


# ---------------------------------------------------------------------------
# StreamHub
# ---------------------------------------------------------------------------

def test_encode_frame_roundtrip():
    raw = encode_frame("update", {"域": "值"})
    assert raw.endswith(b"\n\n")
    assert _decode_frame(raw) == ("update", {"域": "值"})


def test_hub_broadcasts_on_change_once():
    box = {"v": 0}
    hub = StreamHub(assemblers=[(0.05, lambda: {"d": {"v": box["v"]}})],
                    tick=0.05)
    conn = hub.register()
    hub.start()
    try:
        event, data = _next(conn)
        assert event == "update"
        assert data == {"domain": "d", "data": {"v": 0}}
        box["v"] = 1
        event, data = _next(conn)
        assert data == {"domain": "d", "data": {"v": 1}}
        assert _next(conn, timeout=0.3) is None      # 无变化零输出
    finally:
        hub.stop()


def test_hub_skips_without_connections():
    calls = {"n": 0}

    def assembler():
        calls["n"] += 1
        return {"d": 1}

    hub = StreamHub(assemblers=[(0.01, assembler)], tick=0.01)
    hub.start()
    try:
        time.sleep(0.2)
        assert calls["n"] == 0                       # 无连接：不组装
        hub.register()
        assert _wait_for(lambda: calls["n"] > 0, timeout=2.0)
    finally:
        hub.stop()


def test_hub_snapshot_frame():
    hub = StreamHub(assemblers=[(1.0, lambda: {"a": 1, "b": [1, 2]})])
    event, data = _decode_frame(hub.snapshot_frame())
    assert event == "snapshot"
    assert data["domains"] == {"a": 1, "b": [1, 2]}


def test_hub_snapshot_tolerates_failing_assembler():
    def bad():
        raise RuntimeError("boom")

    hub = StreamHub(assemblers=[(1.0, bad), (1.0, lambda: {"ok": 1})])
    event, data = _decode_frame(hub.snapshot_frame())
    assert event == "snapshot"
    assert data["domains"] == {"ok": 1}


def test_hub_wake_triggers_poll():
    box = {"v": 0}
    hub = StreamHub(assemblers=[(60.0, lambda: {"d": box["v"]})], tick=60.0)
    conn = hub.register()
    hub.start()
    try:
        box["v"] = 1
        hub.wake()
        frame = _next(conn, timeout=2.0)
        assert frame is not None and frame[1]["data"] == 1
    finally:
        hub.stop()


def test_hub_unregister_stops_delivery():
    box = {"v": 0}
    hub = StreamHub(assemblers=[(0.05, lambda: {"d": box["v"]})], tick=0.05)
    conn = hub.register()
    hub.start()
    try:
        assert _next(conn) is not None
        hub.unregister(conn)
        box["v"] = 5
        time.sleep(0.2)
        assert conn.queue.empty()                     # 已注销：不再投递
    finally:
        hub.stop()


def test_connection_slow_client_sentinel():
    conn = PushConnection(max_pending=2)
    conn.put(b"1")
    conn.put(b"2")
    conn.put(b"3")                                   # 满：放弃 + 哨兵
    assert conn.alive is False
    raws = []
    while True:
        try:
            raws.append(conn.queue.get_nowait())
        except queue.Empty:
            break
    assert b"" in raws


# ---------------------------------------------------------------------------
# RunFeed
# ---------------------------------------------------------------------------

def _fake_log_tail(run_dir):
    """简化版日志尾部读（测试用：小文件直接全文读）。"""
    out = {}
    for key, fname in (("stdout", "stdout.log"), ("launch", "launch.log")):
        try:
            out[key] = (run_dir / fname).read_text(encoding="utf-8")
        except OSError:
            out[key] = ""
    return out


def _feed(tmp_path, low=None):
    return RunFeed(runs_dir=tmp_path, read_jsonl_range=read_jsonl_range,
                   read_head=_read_head,
                   assemble_low=low if low is not None else (lambda p: {"v": 1}),
                   read_log_tail=_fake_log_tail)


def _make_run(tmp_path, name="r1"):
    d = tmp_path / name
    d.mkdir(parents=True)
    return d


def test_feed_baseline_no_frames(tmp_path):
    d = _make_run(tmp_path)
    (d / "metrics.jsonl").write_text('{"event":"step","step":1}\n',
                                     encoding="utf-8")
    feed = _feed(tmp_path)
    assert feed.poll() == []                         # 首轮：基准建立
    assert feed.poll() == []                         # 无变化


def test_feed_metrics_increment(tmp_path):
    d = _make_run(tmp_path)
    f = d / "metrics.jsonl"
    f.write_text("", encoding="utf-8")
    feed = _feed(tmp_path)
    feed.poll()
    with open(f, "a", encoding="utf-8") as fh:
        fh.write('{"event":"step","step":2}\n')
    frames = feed.poll()
    assert len(frames) == 1
    event, data = frames[0]
    assert event == "run-metrics"
    assert data["run"] == "r1"
    assert data["events"] == [{"event": "step", "step": 2}]
    assert data["reset"] is False
    assert feed.poll() == []


def test_feed_metrics_reset_detected(tmp_path):
    d = _make_run(tmp_path)
    f = d / "metrics.jsonl"
    f.write_text('{"event":"step","step":1}\n', encoding="utf-8")
    feed = _feed(tmp_path)
    feed.poll()
    f.write_text('{"r": 9}\n', encoding="utf-8")    # 截短重写
    frames = feed.poll()
    assert len(frames) == 1
    event, data = frames[0]
    assert event == "run-metrics" and data["reset"] is True
    assert data["events"] == [{"r": 9}]


def test_feed_log_increment_half_line(tmp_path):
    d = _make_run(tmp_path)
    (d / "metrics.jsonl").write_text("", encoding="utf-8")
    log = d / "stdout.log"
    log.write_text("line1\n", encoding="utf-8")
    feed = _feed(tmp_path)
    feed.poll()
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("line2\nline3")                     # 半行 line3 留待下轮
    frames = feed.poll()
    assert len(frames) == 1
    event, data = frames[0]
    assert event == "run-log"
    assert data["stdout"] == ["line2"]
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("\n")
    frames = feed.poll()
    assert frames[0][1]["stdout"] == ["line3"]


def test_feed_low_change(tmp_path):
    d = _make_run(tmp_path)
    (d / "metrics.jsonl").write_text("", encoding="utf-8")
    box = {"v": 1}
    feed = _feed(tmp_path, low=lambda p: {"v": box["v"]})
    feed.poll()
    box["v"] = 2
    frames = feed.poll()
    assert frames[0][0] == "run-files"
    assert frames[0][1] == {"run": "r1", "v": 2}


def test_feed_state_cleanup_on_remove(tmp_path):
    d = _make_run(tmp_path)
    (d / "metrics.jsonl").write_text("", encoding="utf-8")
    feed = _feed(tmp_path)
    feed.poll()
    assert "r1" in feed._state
    shutil.rmtree(d)
    feed.poll()
    assert "r1" not in feed._state


def test_read_new_lines_semantics(tmp_path):
    p = tmp_path / "t.log"
    p.write_bytes(b"a\nb")
    lines, off = _read_new_lines(p, 0)
    assert lines == ["a"] and off == 2               # 半行不消费
    p.write_bytes(b"a\nb\n")
    lines, off = _read_new_lines(p, off)
    assert lines == ["b"] and off == 4
    lines, off = _read_new_lines(p, off)
    assert lines == [] and off == 4


def test_hub_initial_frames_with_details():
    """初始帧序列：快照 + 预推送详情（run-detail——独立帧，不撑大快照）。"""
    hub = StreamHub(assemblers=[(1.0, lambda: {"a": 1})],
                    details_provider=lambda: {"r1": {"metrics": {"events": []},
                                                    "logs": {}, "low": {}}})
    frames = hub.initial_frames()
    assert len(frames) == 2
    event, data = _decode_frame(frames[0])
    assert event == "snapshot" and data["domains"] == {"a": 1}
    event, data = _decode_frame(frames[1])
    assert event == "run-detail" and data["run"] == "r1"


def test_hub_initial_frames_without_details():
    hub = StreamHub(assemblers=[(1.0, lambda: {"a": 1})])
    assert len(hub.initial_frames()) == 1         # 无 provider：仅快照


def test_hub_initial_frames_provider_failure():
    def bad():
        raise RuntimeError("boom")

    hub = StreamHub(assemblers=[(1.0, lambda: {"a": 1})], details_provider=bad)
    frames = hub.initial_frames()
    assert len(frames) == 1                       # 详情失败：跳过，快照不受阻
    event, _ = _decode_frame(frames[0])
    assert event == "snapshot"


def test_feed_snapshot_detail_alignment(tmp_path):
    """预推送详情：读全量 + 基准对齐——后续 poll 从末尾继续（不重不漏）。"""
    d = _make_run(tmp_path)
    f = d / "metrics.jsonl"
    log = d / "stdout.log"
    f.write_text('{"event":"step","step":1}\n{"event":"step","step":2}\n',
                 encoding="utf-8")
    log.write_text("line1\n", encoding="utf-8")
    feed = _feed(tmp_path)

    detail = feed.snapshot_detail(d)
    assert [e["step"] for e in detail["metrics"]["events"]] == [1, 2]
    assert detail["metrics"]["offset"] > 0
    assert detail["logs"]["stdout"] == "line1\n"
    assert detail["low"] == {"v": 1}

    assert feed.poll() == []                     # 对齐后无新增：零输出（不重）

    with open(f, "a", encoding="utf-8") as fh:
        fh.write('{"event":"step","step":3}\n')
    with open(log, "a", encoding="utf-8") as fh:
        fh.write("line2\n")
    frames = feed.poll()
    events = {e: d2 for e, d2 in frames}
    assert events["run-metrics"]["events"] == [{"event": "step", "step": 3}]
    assert events["run-log"]["stdout"] == ["line2"]   # 不重不漏


def test_feed_snapshot_detail_then_poll_baseline(tmp_path):
    """snapshot_detail 对未见过 run：全量读 + 建基准；二次调用幂等。"""
    d = _make_run(tmp_path)
    (d / "metrics.jsonl").write_text('{"event":"step","step":1}\n',
                                      encoding="utf-8")
    feed = _feed(tmp_path)
    one = feed.snapshot_detail(d)
    two = feed.snapshot_detail(d)
    assert one["metrics"]["events"] == two["metrics"]["events"]
    assert one["metrics"]["offset"] == two["metrics"]["offset"]
