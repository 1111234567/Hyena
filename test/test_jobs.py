"""jobs 模块测试：启动参数校验、run 目录与意图落盘、停止协议、强杀错误路径。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from src.config import ConfigError
from src.experiment import STOP_FLAG_NAME
from src.jobs import (any_active_training, default_python, force_kill,
                      is_process_alive, list_jobs, request_stop, run_process_alive,
                      spawn_detached, start_encode, start_resume, start_sample,
                      start_tok_train, start_training)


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
                  "log_every": 1, "seed": 0, "compute": "bf16"},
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


def test_spawn_detached_injects_source_env(tmp_path):
    """spawn_detached 注入 MT_SOURCE=console（作业自述记录的来源标记通道）。"""
    log = tmp_path / "launch.log"
    code = "import os; print(os.environ.get('MT_SOURCE'))"
    proc = spawn_detached([default_python(), "-c", code],
                          cwd=str(tmp_path), log_path=log)
    proc.wait(timeout=60)
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "console" in text


def test_default_python():
    p = default_python()
    assert isinstance(p, str) and p.lower().endswith("python.exe")


def test_is_process_alive():
    import subprocess as sp

    assert is_process_alive(os.getpid()) is True
    assert is_process_alive(os.getpid(), time.time() + 100000) is False   # 创建时间不匹配
    assert is_process_alive(99999999) is False                            # 不存在

    # 现场起短命子进程校验 started_at 容差（避免全量长跑 pytest 存活 >120s 误报）
    p = sp.Popen([sp.sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        now = time.time()
        assert is_process_alive(p.pid, now) is True
        assert is_process_alive(p.pid, now + 100000) is False
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except sp.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)


def test_is_process_alive_zombie_handle():
    """进程已终止但句柄未关闭（僵尸态）时必须判 False（OpenProcess 仍会成功）。"""
    import subprocess as sp

    p = sp.Popen([sp.sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert is_process_alive(p.pid, time.time()) is True
        sp.run(["taskkill", "/PID", str(p.pid), "/F"],
               capture_output=True, text=True)
        time.sleep(0.5)
        # 父进程（本测试）仍持有 Popen 句柄 → 僵尸态
        assert is_process_alive(p.pid, time.time()) is False
    finally:
        p.poll()
        p.wait(timeout=5)


def test_any_active_training(tmp_path, monkeypatch):
    """runs 目录存活训练扫描：job.json pid 存活 → True；否则 False。"""
    import src.jobs as jobs_mod

    runs = tmp_path / "runs"
    d = runs / "t1"
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"pid": 4321, "started_at": 0.0}),
                                encoding="utf-8")
    assert any_active_training(runs) is False              # 假 pid → 不活
    assert run_process_alive(d) is False

    monkeypatch.setattr(jobs_mod, "is_process_alive",
                        lambda pid, started=None: True)
    assert any_active_training(runs) is True               # 存活（patch）
    assert run_process_alive(d) is True

    empty = runs / "t2"                                    # 无 job.json → False
    empty.mkdir()
    assert run_process_alive(empty) is False
    assert any_active_training(tmp_path / "nope") is False  # 目录不存在


def test_start_encode_creates_job_and_spawns(tmp_path):
    src = tmp_path / "corpus"
    src.mkdir()
    for i in range(3):
        (src / f"f{i}.jsonl").write_text("{}\n", encoding="utf-8")
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}", encoding="utf-8")

    spawn = FakeSpawn()
    out = start_encode(source=src, out_dir=tmp_path / "out", tokenizer_dir=tok,
                       limit=2, workers=4, spawn=spawn, project_root=tmp_path)
    assert out.is_dir()

    # job.json 由编码进程自写（控制台不代写）——FakeSpawn 未启动真进程，故不存在
    assert not (out / "job.json").exists()

    cmd = spawn.calls[0]["cmd"]
    assert "src.tok_encode" in cmd
    assert "--limit-files" in cmd and "2" in cmd
    assert "--workers" in cmd and "4" in cmd
    assert str(out) in cmd
    assert spawn.calls[0]["log_path"] == out / "launch.log"


def test_start_encode_validation(tmp_path):
    src = tmp_path / "corpus"
    src.mkdir()
    (src / "a.jsonl").write_text("{}\n", encoding="utf-8")
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        start_encode(source=tmp_path / "nope", out_dir=tmp_path / "o1",
                     tokenizer_dir=tok, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_encode(source=src, out_dir=tmp_path / "o2", tokenizer_dir=tok,
                     limit=0, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_encode(source=src, out_dir=tmp_path / "o3", tokenizer_dir=tok,
                     workers=0, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_encode(source=src, out_dir=tmp_path / "o4",
                     tokenizer_dir=tmp_path / "notok", spawn=FakeSpawn(),
                     project_root=tmp_path)
    empty = tmp_path / "empty-src"
    empty.mkdir()
    with pytest.raises(ValueError):
        start_encode(source=empty, out_dir=tmp_path / "o5", tokenizer_dir=tok,
                     spawn=FakeSpawn(), project_root=tmp_path)


def test_start_tok_train_creates_job_and_spawns(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text("{}\n", encoding="utf-8")

    spawn = FakeSpawn()
    out = start_tok_train(corpus=corpus, out_dir=tmp_path / "tok-out",
                          vocab_size=16384, max_chars=1_000_000,
                          spawn=spawn, project_root=tmp_path)
    assert out.is_dir()

    # job.json 由词表训练进程自写（控制台不代写）——FakeSpawn 未启动真进程
    assert not (out / "job.json").exists()

    cmd = spawn.calls[0]["cmd"]
    assert "src.tok_train" in cmd
    assert "--vocab-size" in cmd and "16384" in cmd
    assert "--max-chars" in cmd and "1000000" in cmd
    assert str(out) in cmd
    assert spawn.calls[0]["log_path"] == out / "launch.log"


def test_start_tok_train_validation(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.jsonl").write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError):
        start_tok_train(corpus=tmp_path / "nope", out_dir=tmp_path / "o1",
                        spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=tmp_path / "o2",
                        vocab_size=0, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=tmp_path / "o3",
                        max_chars=0, spawn=FakeSpawn(), project_root=tmp_path)
    existing = tmp_path / "o4"
    existing.mkdir()
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=existing,
                        spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=tmp_path / "o5",
                        vocab_size=65537, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=[], out_dir=tmp_path / "o6",
                        spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=tmp_path / "o7",
                        vocab_size=65536, superbpe_transition=256,
                        spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_tok_train(corpus=corpus, out_dir=tmp_path / "o8",
                        vocab_size=65536, superbpe_transition=65280, num_special=256,
                        spawn=FakeSpawn(), project_root=tmp_path)


def test_start_tok_train_multi_corpus_and_superbpe(tmp_path):
    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    c1.mkdir()
    c2.mkdir()
    (c1 / "a.jsonl").write_text("{}\n", encoding="utf-8")
    (c2 / "b.jsonl").write_text("{}\n", encoding="utf-8")

    spawn = FakeSpawn()
    out = start_tok_train(corpus=[c1, c2], out_dir=tmp_path / "superbpe-64k",
                          vocab_size=65536, max_chars=80_000_000,
                          superbpe_transition=57344, num_special=256,
                          spawn=spawn, project_root=tmp_path)
    assert out.is_dir()
    cmd = spawn.calls[0]["cmd"]
    corpus_args = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--corpus"]
    assert corpus_args == [str(c1), str(c2)]
    assert "--vocab-size" in cmd and "65536" in cmd
    assert "--max-chars" in cmd and "80000000" in cmd
    assert "--superbpe-transition" in cmd and "57344" in cmd
    assert "--num-special" in cmd and "256" in cmd


def test_start_encode_full_params(tmp_path):
    """全参数透传：pin / segment_chars / overwrite → 命令行与 job.json。"""
    src = tmp_path / "corpus"
    src.mkdir()
    (src / "a.jsonl").write_text("{}\n", encoding="utf-8")
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}", encoding="utf-8")

    spawn = FakeSpawn()
    out = start_encode(source=src, out_dir=tmp_path / "out", tokenizer_dir=tok,
                       workers=20, pin=True, segment_chars=5000000, overwrite=True,
                       spawn=spawn, project_root=tmp_path)
    cmd = spawn.calls[0]["cmd"]
    assert "--pin" in cmd
    assert "--segment-chars" in cmd and "5000000" in cmd
    assert "--overwrite" in cmd

    with pytest.raises(ValueError):
        start_encode(source=src, out_dir=tmp_path / "o2", tokenizer_dir=tok,
                     segment_chars=0, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_encode(source=src, out_dir=tmp_path / "o3", tokenizer_dir=tok,
                     pin="yes", spawn=FakeSpawn(), project_root=tmp_path)


def test_start_resume_and_sample(tmp_path):
    """续训 / 采样启动：前置校验（intent / 检查点）与命令行拼接。"""
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "intent.json").write_text("{}", encoding="utf-8")

    # 无检查点 → 报错
    with pytest.raises(ValueError):
        start_resume(run_dir, spawn=FakeSpawn(), project_root=tmp_path)
    with pytest.raises(ValueError):
        start_sample(run_dir, spawn=FakeSpawn(), project_root=tmp_path)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir()
    (ckpt_dir / "step_000010.pt").write_bytes(b"x")

    spawn = FakeSpawn()
    start_resume(run_dir, spawn=spawn, project_root=tmp_path)
    cmd = spawn.calls[0]["cmd"]
    assert "src.train" in cmd and "--resume" in cmd
    assert str(run_dir) in cmd
    assert spawn.calls[0]["log_path"] == run_dir / "launch.log"

    spawn2 = FakeSpawn()
    start_sample(run_dir, eval=True, spawn=spawn2, project_root=tmp_path)
    cmd2 = spawn2.calls[0]["cmd"]
    assert "src.sample" in cmd2 and "--eval" in cmd2
    assert spawn2.calls[0]["log_path"] == run_dir / "samples" / "manual.log"


def test_start_resume_missing_intent(tmp_path):
    """无 intent.json 时续训拒绝（即使有检查点）。"""
    run_dir = tmp_path / "runs" / "no-intent"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "checkpoints" / "step_000001.pt").write_bytes(b"x")
    with pytest.raises(ValueError):
        start_resume(run_dir, spawn=FakeSpawn(), project_root=tmp_path)


def test_list_jobs_scan(tmp_path):
    run1 = tmp_path / "runs" / "run-1"
    run1.mkdir(parents=True)
    (run1 / "job.json").write_text(json.dumps(
        {"pid": 99999999, "started_at": time.time()}), encoding="utf-8")
    enc1 = tmp_path / "derived" / "enc-1"
    enc1.mkdir(parents=True)
    (enc1 / "job.json").write_text(json.dumps(
        {"type": "encode", "pid": 99999999, "started_at": time.time(),
         "params": {"total": 5}}), encoding="utf-8")
    tok1 = tmp_path / "tok" / "t1"
    tok1.mkdir(parents=True)
    (tok1 / "job.json").write_text(json.dumps(
        {"type": "tok_train", "pid": 99999999}), encoding="utf-8")

    out = list_jobs(runs_dir=tmp_path / "runs", derived_dir=tmp_path / "derived",
                    tokenizer_dir=tmp_path / "tok")
    by = {(j["type"], j["name"]): j for j in out}
    assert len(out) == 3
    assert by[("train", "run-1")]["alive"] is False
    assert by[("encode", "enc-1")]["params"]["total"] == 5
    assert by[("tok_train", "t1")]["pid"] == 99999999
    assert all(j["alive"] is False for j in out)


def test_force_kill_tree(tmp_path):
    """强杀会终止整棵进程树（父进程 + 派生子进程），不留孤儿。"""
    import subprocess as sp

    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = sp.Popen([sp.sys.executable, "-c", parent_code],
                      stdout=sp.PIPE, text=True)
    try:
        child_pid = int(parent.stdout.readline().strip())

        d = tmp_path / "job"
        d.mkdir()
        (d / "job.json").write_text(json.dumps(
            {"pid": parent.pid, "started_at": time.time()}), encoding="utf-8")

        res = force_kill(d)
        assert res["ok"] is True, res
        time.sleep(0.8)
        assert parent.poll() is not None
        parent.wait(timeout=5)
    finally:
        if parent.stdout:
            parent.stdout.close()

    probe = sp.run(
        [sp.sys.executable, "-c",
         "import ctypes; "
         f"h = ctypes.windll.kernel32.OpenProcess(0x1000, False, {child_pid}); "
         "print('alive' if h else 'dead')"],
        capture_output=True, text=True)
    assert "dead" in probe.stdout
