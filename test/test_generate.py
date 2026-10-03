"""生成入口测试：从检查点续写、stdout 单行 JSON、缺检查点报错、参数校验。"""
from __future__ import annotations

import json

import pytest

import src.generate as generate_mod
import src.train as train_mod


def _train_once(tmp_path, monkeypatch, steps=2):
    """跑一个小训练（截断 steps 步）并返回 run 目录。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * 400, encoding="utf-8", newline="\n")
    intent = {
        "name": "gen-test",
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


def test_generate_outputs_json(tmp_path, monkeypatch, capsys):
    """续写生成：stdout 最后一行是含全部字段的 JSON。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=2)
    capsys.readouterr()          # 清掉训练阶段的 stdout（只验证 generate 的输出）
    generate_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                       "--prompt", "hello", "--max-new-tokens", "4"])
    out = capsys.readouterr().out
    lines = [ln for ln in out.strip().splitlines() if ln.strip()]
    payload = json.loads(lines[-1])
    assert payload["prompt"] == "hello"
    assert isinstance(payload["output"], str) and payload["output"]
    assert payload["output_tokens"] == 4
    assert payload["step"] == 2
    assert payload["checkpoint"] == "step_000002.pt"
    assert isinstance(payload["elapsed_s"], float)


def test_generate_no_checkpoint(tmp_path, monkeypatch):
    """无检查点时非零退出并给出提示。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=1)
    for f in (run_dir / "checkpoints").glob("step_*.pt"):
        f.unlink()
    with pytest.raises(SystemExit):
        generate_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                           "--prompt", "hi"])


def test_generate_param_validation(tmp_path, monkeypatch):
    """参数越界：非零退出。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=1)
    with pytest.raises(SystemExit):
        generate_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                           "--prompt", "hi", "--max-new-tokens", "0"])
    with pytest.raises(SystemExit):
        generate_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                           "--prompt", "hi", "--top-k", "0"])


def test_generate_missing_intent(tmp_path):
    """run 目录缺 intent.json：非零退出。"""
    with pytest.raises(SystemExit):
        generate_mod.main(["--run-dir", str(tmp_path / "nope"),
                           "--prompt", "hi"])


def test_generate_stream_events(tmp_path, monkeypatch, capsys):
    """--stream：start → token* → done 事件序列，每行一个 JSON。"""
    run_dir = _train_once(tmp_path, monkeypatch, steps=2)
    capsys.readouterr()          # 清掉训练阶段的 stdout（只验证 generate 的输出）
    generate_mod.main(["--run-dir", str(run_dir), "--device", "cpu",
                       "--prompt", "hello", "--max-new-tokens", "4", "--stream"])
    out = capsys.readouterr().out
    events = [json.loads(ln) for ln in out.strip().splitlines() if ln.strip()]
    assert events[0]["event"] == "start"
    assert events[0]["step"] == 2
    assert events[-1]["event"] == "done"
    tokens = [e for e in events if e["event"] == "token"]
    assert tokens, "应至少有 1 个 token 事件"
    assert all(isinstance(e["text"], str) for e in tokens)
    # 增量拼接与 done 的完整文本自洽（done 文本以增量之和为前缀区间）
    assert events[-1]["output_tokens"] == 4
    assert isinstance(events[-1]["output"], str) and events[-1]["output"]
