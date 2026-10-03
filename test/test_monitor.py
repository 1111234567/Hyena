"""资源监视测试：CPU / IO 差分逻辑（注入假读取）、磁盘域与缓存、真实采样冒烟。"""
from __future__ import annotations

import time

import src.monitor as monitor_mod
from src.monitor import MonitorSampler, _dir_size


def test_real_sample_smoke(tmp_path):
    """真实系统采样（本机 Windows）：结构完整，内存为真值。"""
    sampler = MonitorSampler(project_root=tmp_path)
    r = sampler.sample([])
    assert r["ts"] > 0
    assert r["cpu"] is not None
    assert "per_core" in r["cpu"] and "cores" in r["cpu"]
    assert isinstance(r["memory"], dict)
    assert r["memory"]["total"] > 0
    assert 0.0 <= r["memory"]["percent"] <= 1.0
    assert r["tasks"] == []
    assert "domains" in r["disk"]


def test_cpu_rates_from_diff(tmp_path, monkeypatch):
    seq = [
        [(0, 100, 50), (0, 100, 50)],
        [(10, 200, 100), (40, 300, 150)],
    ]
    calls = {"i": 0}

    def fake():
        v = seq[min(calls["i"], len(seq) - 1)]
        calls["i"] += 1
        return v

    monkeypatch.setattr(monitor_mod, "_read_cpu_times", fake)
    sampler = MonitorSampler(project_root=tmp_path, min_window_s=0.001)
    r1 = sampler.sample([])
    assert r1["cpu"]["total"] is None          # 首次：无前值
    time.sleep(0.01)
    r2 = sampler.sample([])
    assert abs(r2["cpu"]["per_core"][0] - 140 / 150) < 1e-9
    assert abs(r2["cpu"]["per_core"][1] - 260 / 300) < 1e-9
    assert abs(r2["cpu"]["total"] - (140 / 150 + 260 / 300) / 2) < 1e-9


def test_cpu_reuse_below_window(tmp_path, monkeypatch):
    """间隔过短：复用上次结果，不做差分。"""
    raw = [[(0, 100, 50)], [(10, 200, 100)]]
    calls = {"i": 0}

    def fake():
        v = raw[min(calls["i"], len(raw) - 1)]
        calls["i"] += 1
        return v

    monkeypatch.setattr(monitor_mod, "_read_cpu_times", fake)
    sampler = MonitorSampler(project_root=tmp_path, min_window_s=10.0)
    sampler.sample([])
    r2 = sampler.sample([])                     # dt≈0 < 10 → 复用首次结果
    assert r2["cpu"]["total"] is None


def test_io_rates_from_diff(tmp_path, monkeypatch):
    counters = {123: (1_000_000, 200_000)}
    monkeypatch.setattr(monitor_mod, "_read_process_io",
                        lambda pid: counters.get(pid))
    sampler = MonitorSampler(project_root=tmp_path, min_window_s=0.001)
    tasks = [{"type": "encode", "name": "x", "pids": [123, 456]}]   # 456 不存在

    r1 = sampler.sample(tasks)
    assert r1["tasks"][0]["read_mb_s"] is None   # 首次：无基线
    assert r1["tasks"][0]["pids"] == 2           # 进程数按传入集合计

    time.sleep(0.01)
    counters[123] = (3_000_000, 400_000)
    r2 = sampler.sample(tasks)
    item = r2["tasks"][0]
    assert item["read_mb_s"] > 0
    assert item["write_mb_s"] > 0


def test_task_cleanup(tmp_path, monkeypatch):
    """任务消失后清除 IO 基线（防累积）。"""
    monkeypatch.setattr(monitor_mod, "_read_process_io", lambda pid: (0, 0))
    sampler = MonitorSampler(project_root=tmp_path, min_window_s=0.001)
    sampler.sample([{"type": "encode", "name": "gone", "pids": [1]}])
    assert ("encode", "gone") in sampler._io_prev
    sampler.sample([])
    assert ("encode", "gone") not in sampler._io_prev


def test_dir_size(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.bin").write_bytes(b"x" * 100)
    (tmp_path / "sub" / "b.bin").write_bytes(b"y" * 50)
    assert _dir_size(tmp_path) == 150
    assert _dir_size(tmp_path / "nope") == 0


def test_disk_domains_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor_mod, "_read_process_io", lambda pid: None)
    d = tmp_path / "data" / "derived" / "p1"
    d.mkdir(parents=True)
    (d / "x.npy").write_bytes(b"z" * 1000)

    sampler = MonitorSampler(project_root=tmp_path)
    r1 = sampler.sample([])
    assert r1["disk"]["domains"]["derived"] == 1000
    assert r1["disk"]["domains"]["runs"] == 0

    # 缓存未过期：新增文件不改变已缓存值
    (d / "y.npy").write_bytes(b"z" * 100)
    r2 = sampler.sample([])
    assert r2["disk"]["domains"]["derived"] == 1000


def test_sample_thread_safety(tmp_path, monkeypatch):
    """并发采样（控制台多线程请求）：锁串行化，不异常。"""
    import threading

    monkeypatch.setattr(monitor_mod, "_read_process_io", lambda pid: (pid, pid))
    sampler = MonitorSampler(project_root=tmp_path)
    errors = []

    def worker():
        try:
            for _ in range(10):
                sampler.sample([{"type": "encode", "name": "t", "pids": [1]}])
        except Exception as exc:      # noqa: BLE001（测试收集任何异常）
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
