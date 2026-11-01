"""训练链路测试：单批过拟合、端到端微跑、终态事件与停止协议（集成）。"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import numpy as np
import torch

import src.train as train_mod
from src.config import ModelConfig, derive
from src.evaluate import EVAL_BATCH_ROWS
from src.experiment import RunLogger
from src.model import build_model
from src.train import run_training


def _mini_model():
    mc = ModelConfig(depth=2, sequence_len=64, aspect_ratio=64, head_dim=64,
                     n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2,
                     n_head_kv=2)
    return build_model(mc, compute_dtype=torch.float32)


def _intent(corpus_path: str) -> dict:
    return {
        "name": "smoke",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": corpus_path, "val_fraction": 0.2},
        "train": {"total_tokens": 8192, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }


def _write_corpus(tmp_path, repeats: int = 400):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * repeats, encoding="utf-8", newline="\n")
    return corpus


def _read_metrics(run_dir):
    return [json.loads(line) for line in
            (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------------------
# 单体与装配
# ---------------------------------------------------------------------------

def test_overfit_single_batch():
    """小模型对固定的一小段文本训练，loss 应显著下降。"""
    torch.manual_seed(0)
    model = _mini_model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)

    pattern = ("hello world, this is a tiny corpus. " * 8).encode()
    n_rows, row = 4, 65
    need = n_rows * row
    arr = np.array(list(pattern * (need // len(pattern) + 1))[:need], dtype=np.int64)
    arr = arr.reshape(n_rows, row)
    x = torch.from_numpy(arr[:, :64].copy())
    y = torch.from_numpy(arr[:, 1:].copy())

    losses = []
    for _ in range(60):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < 2.0, f"loss 未显著下降：{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_end_to_end_micro(tmp_path):
    """装配链微跑：数据 → 模型 → 训练 → 评估 → 采样 → run 记录。"""
    corpus = _write_corpus(tmp_path)

    cfg = derive(_intent(str(corpus)))
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        out = run_training(cfg, run, device=torch.device("cpu"), max_steps=6,
                           project_root=tmp_path)
    finally:
        run.close()

    assert out["steps"] == 6
    assert out["stopped"] is False
    assert out["final_bpb"] is not None and math.isfinite(out["final_bpb"])
    assert (run.run_dir / "config.json").exists()
    assert (run.run_dir / "env.json").exists()
    assert (run.run_dir / "metrics.jsonl").exists()
    lines = (run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any('"eval"' in ln for ln in lines)


# ---------------------------------------------------------------------------
# main：终态事件与停止协议
# ---------------------------------------------------------------------------

def test_main_exit_done(tmp_path, monkeypatch):
    """main 正常跑完：写入终态事件 exit=done；intent / job 元信息落盘。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _intent(str(corpus))
    intent["eval"]["eval_every"] = 3
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "norm-test"

    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "3"])

    metrics = _read_metrics(run_dir)
    exits = [m for m in metrics if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"

    saved_intent = json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))
    assert saved_intent["name"] == "smoke"
    info = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
    assert info["pid"] == os.getpid()


def test_main_clears_stale_stop_flag(tmp_path, monkeypatch):
    """先于进程启动写入的 stop.flag（陈旧）被清理，训练正常完成。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _intent(str(corpus))
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "stale-test"
    run_dir.mkdir(parents=True)
    flag = run_dir / "stop.flag"
    flag.write_text("{}", encoding="utf-8")
    old = time.time() - 3600
    os.utime(flag, (old, old))

    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "2"])

    assert not flag.exists()
    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"


def test_main_stop_request(tmp_path, monkeypatch):
    """运行中写入 stop.flag：训练在步边界停止，exit=stopped。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path, repeats=800)
    intent = _intent(str(corpus))
    intent["train"]["total_tokens"] = 32768      # 128 步，给停止留窗口
    intent["train"]["log_every"] = 1000
    intent["eval"]["eval_every"] = 100000
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "stop-test"

    def run():
        train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                        "--device", "cpu"])

    t = threading.Thread(target=run, daemon=True)
    t.start()

    metrics_path = run_dir / "metrics.jsonl"
    deadline = time.time() + 120
    while time.time() < deadline:
        if metrics_path.is_file() and '"step"' in metrics_path.read_text(encoding="utf-8"):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("训练未在时间内产生第一步指标")

    (run_dir / "stop.flag").write_text("{}", encoding="utf-8")
    t.join(timeout=180)
    assert not t.is_alive(), "训练未在停止请求后退出"

    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "stopped"


def test_eval_rows_independent_of_micro(tmp_path, monkeypatch):
    """评估装载行数固定为 EVAL_BATCH_ROWS，不随 micro_batch_size 变。

    锁住「评估口径与显存参数解耦」：改 micro 不能让 val bpb 的历史不可比。
    """
    seen = []
    real = train_mod.take_eval_batches

    def spy(stream, n_batches, rows_per_batch):
        seen.append(rows_per_batch)
        return real(stream, n_batches, rows_per_batch)

    monkeypatch.setattr(train_mod, "take_eval_batches", spy)

    for micro in (1, 2):
        sub = tmp_path / f"micro{micro}"
        sub.mkdir()
        intent = _intent(str(_write_corpus(sub)))
        intent["train"]["micro_batch_size"] = micro
        intent["eval"]["eval_every"] = 2
        cfg = derive(intent)
        run = RunLogger.create(sub / "runs", "t")
        try:
            run_training(cfg, run, device=torch.device("cpu"), max_steps=2,
                         project_root=sub)
        finally:
            run.close()

    assert seen, "评估未触发"
    assert all(r == EVAL_BATCH_ROWS for r in seen), seen
