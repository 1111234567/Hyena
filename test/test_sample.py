"""采样入口测试：从检查点采样端到端、manual 命名、--eval 写 metrics。"""
from __future__ import annotations

import json

import pytest

import src.sample as sample_mod
import src.train as train_mod


def _train_once(tmp_path, monkeypatch, steps=2):
    """跑一个小训练（截断 steps 步）并返回 run 目录。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sample_mod, "PROJECT_ROOT", tmp_path)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * 400, encoding="utf-8", newline="\n")
    intent = {
        "name": "sample-test",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {"total_tokens": 1536, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "s"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", str(steps)])
    return run_dir


def _metrics(run_dir):
    return [json.loads(line) for line in
            (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def test_sample_from_checkpoint(tmp_path, monkeypatch):
    """从最新检查点采样：manual 文件存在、内容含提示词；metrics 追加 manual 事件。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=2)
    sample_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                     "--prompts", "hello", "--max-new-tokens", "8"])

    out = run_dir / "samples" / "step_000002_manual.txt"
    assert out.is_file(), "manual 采样文件应存在"
    text = out.read_text(encoding="utf-8")
    assert "prompt 0" in text and "hello" in text
    # 不覆盖自动样本目录中的其他文件
    assert not (run_dir / "samples" / "step_000002.txt").exists()

    manual = [m for m in _metrics(run_dir)
              if m.get("event") == "sample" and m.get("manual")]
    assert manual and manual[-1]["file"] == "step_000002_manual.txt"


def test_sample_eval_writes_metric(tmp_path, monkeypatch):
    """--eval：计算 bpb 并追加带 manual 标记的 eval 事件。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=2)
    sample_mod.main(["--run-dir", str(run_dir), "--device", "cpu", "--eval",
                     "--prompts", "hi", "--max-new-tokens", "4"])

    evals = [m for m in _metrics(run_dir)
             if m.get("event") == "eval" and m.get("manual")]
    assert evals and evals[-1]["step"] == 2
    assert isinstance(evals[-1]["val_bpb"], float)


def test_sample_missing_checkpoint(tmp_path, monkeypatch):
    """run 目录没有检查点时，入口以非零退出并给出提示。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=1)
    for f in (run_dir / "checkpoints").glob("step_*.pt"):
        f.unlink()
    with pytest.raises(SystemExit):
        sample_mod.main(["--run-dir", str(run_dir), "--device", "cpu"])
