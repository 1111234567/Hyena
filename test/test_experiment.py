"""experiment 模块测试：run 目录规划、控制协议（stop.flag）、启动元信息。"""
from __future__ import annotations

import json
import time

from src.experiment import RunLogger, plan_run_dir, write_job_record


def test_plan_run_dir_not_created_and_unique(tmp_path):
    a = plan_run_dir(tmp_path, "exp")
    assert a.name.startswith("exp-")
    assert not a.exists()                    # 仅规划，不创建
    a.mkdir()
    b = plan_run_dir(tmp_path, "exp")
    assert b != a                            # 冲突时换名
    assert not b.exists()


def test_run_logger_create_and_direct(tmp_path):
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        assert run.run_dir.is_dir()
        assert (run.run_dir / "checkpoints").is_dir()
        assert (run.run_dir / "samples").is_dir()
    finally:
        run.close()

    # 以既有目录直接构造（控制台启动路径：目录已由控制台预分配）
    given = tmp_path / "given"
    given.mkdir()
    run2 = RunLogger(given)
    try:
        assert run2.run_dir == given
    finally:
        run2.close()


def test_stop_flag_protocol(tmp_path):
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        assert run.stop_requested() is False
        run.stop_flag_path.write_text("{}", encoding="utf-8")
        assert run.stop_requested() is True

        # 清陈旧：早于 since（进程启动时刻）的标记被删除
        run.clear_stale_stop_flag(time.time() + 1)
        assert run.stop_requested() is False

        # 保新请求：晚于 since 的标记保留
        run.stop_flag_path.write_text("{}", encoding="utf-8")
        run.clear_stale_stop_flag(time.time() - 100)
        assert run.stop_requested() is True
    finally:
        run.close()


def test_write_intent_no_overwrite(tmp_path):
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        run.write_intent({"name": "a"})
        run.write_intent({"name": "b"})     # 已存在不覆盖
        data = json.loads((run.run_dir / "intent.json").read_text(encoding="utf-8"))
        assert data == {"name": "a"}
    finally:
        run.close()


def test_write_job_info(tmp_path, monkeypatch):
    import os
    monkeypatch.delenv("MT_SOURCE", raising=False)
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        run.write_job_info()
        info = json.loads((run.run_dir / "job.json").read_text(encoding="utf-8"))
        assert info["pid"] == os.getpid()
        assert isinstance(info["started_at"], float)
        assert isinstance(info["argv"], list) and info["argv"]
        assert info["type"] == "train"
        assert info["source"] == "external"
    finally:
        run.close()


def test_write_job_record(tmp_path, monkeypatch):
    """三类作业共用自述记录：type / params / source（MT_SOURCE 环境识别）。"""
    import os
    monkeypatch.setenv("MT_SOURCE", "console")
    d = tmp_path / "out"
    d.mkdir()
    write_job_record(d, type="encode", params={"total": 5, "workers": 8})
    info = json.loads((d / "job.json").read_text(encoding="utf-8"))
    assert info["type"] == "encode"
    assert info["params"] == {"total": 5, "workers": 8}
    assert info["source"] == "console"
    assert info["pid"] == os.getpid()
    assert isinstance(info["started_at"], float)
