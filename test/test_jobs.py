"""jobs 模块测试：启动参数校验、run 目录与意图落盘、停止协议、强杀错误路径。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import ConfigError
from src.experiment import STOP_FLAG_NAME
from src.jobs import default_python, force_kill, request_stop, start_training


class FakeSpawn:
    """假的游离启动器：记录调用，不真启进程。"""

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, *, cwd, log_path):
        log_path = Path(log_path)
        self.calls.append({"cmd": list(cmd), "cwd": cwd, "log_path": log_path})
        log_path.write_text("fake launch\n", encoding="utf-8")


def _intent(name="t", **over):
    base = {
        "name": name,
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.1},
        "train": {"total_tokens": 512, "batch_tokens": 128, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0},
        "eval": {"eval_every": 2, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    base.update(over)
    return base


def test_start_training_creates_run_and_spawns(tmp_path):
    spawn = FakeSpawn()
    run_dir = start_training(_intent("exp-a"), runs_dir=tmp_path / "runs",
                             device="cpu", max_steps=5, spawn=spawn,
                             project_root=tmp_path)
    assert run_dir.is_dir()
    assert run_dir.name.startswith("exp-a-")

    intent = json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))
    assert intent["name"] == "exp-a"

    assert len(spawn.calls) == 1
    call = spawn.calls[0]
    cmd = call["cmd"]
    assert "-m" in cmd and "src.train" in cmd
    assert "--config" in cmd and str(run_dir / "intent.json") in cmd
    assert "--run-dir" in cmd and str(run_dir) in cmd
    assert "--device" in cmd and "cpu" in cmd
    assert "--max-steps" in cmd and "5" in cmd
    assert call["log_path"] == run_dir / "launch.log"
    assert call["cwd"] == str(tmp_path)


def test_start_training_without_max_steps(tmp_path):
    spawn = FakeSpawn()
    start_training(_intent(), runs_dir=tmp_path / "runs", spawn=spawn,
                   project_root=tmp_path)
    assert "--max-steps" not in spawn.calls[0]["cmd"]


def test_start_training_bad_intent(tmp_path):
    with pytest.raises(ConfigError):
        start_training({"name": "x"}, runs_dir=tmp_path / "runs",
                       spawn=FakeSpawn(), project_root=tmp_path)


def test_start_training_param_validation(tmp_path):
    spawn = FakeSpawn()
    with pytest.raises(ValueError):
        start_training(_intent(), runs_dir=tmp_path / "runs", device="tpu",
                       spawn=spawn, project_root=tmp_path)
    with pytest.raises(ValueError):
        start_training(_intent(), runs_dir=tmp_path / "runs", max_steps=0,
                       spawn=spawn, project_root=tmp_path)
    with pytest.raises(ValueError):
        start_training(_intent("bad/name"), runs_dir=tmp_path / "runs",
                       spawn=spawn, project_root=tmp_path)


def test_request_stop(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    request_stop(d)
    flag = d / STOP_FLAG_NAME
    assert flag.is_file()
    data = json.loads(flag.read_text(encoding="utf-8"))
    assert isinstance(data["requested_at"], float)


def test_force_kill_missing_pid(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    res = force_kill(d)                                     # 无 job.json
    assert res["ok"] is False
    (d / "job.json").write_text(json.dumps({"pid": 99999999}), encoding="utf-8")
    res = force_kill(d)                                     # 进程不存在
    assert res["ok"] is False


def test_default_python():
    p = default_python()
    assert isinstance(p, str) and p.lower().endswith("python.exe")
