"""训练链路测试：单批过拟合（模型能学）与端到端微跑（装配链完整）。"""
from __future__ import annotations

import math

import numpy as np
import torch

from src.config import ModelConfig, derive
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
                  "log_every": 1, "seed": 0},
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": 3,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }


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
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * 400, encoding="utf-8", newline="\n")

    cfg = derive(_intent(str(corpus)))
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        out = run_training(cfg, run, device=torch.device("cpu"), max_steps=6,
                           project_root=tmp_path)
    finally:
        run.close()

    assert out["steps"] == 6
    assert out["final_bpb"] is not None and math.isfinite(out["final_bpb"])
    assert (run.run_dir / "config.json").exists()
    assert (run.run_dir / "env.json").exists()
    assert (run.run_dir / "metrics.jsonl").exists()
    lines = (run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any('"eval"' in ln for ln in lines)
    assert any('"sample"' in ln for ln in lines)
