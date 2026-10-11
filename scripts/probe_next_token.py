"""探针：检查模型对给定前缀的 next-token 预测（teacher-forced）。

用法：
    .venv\\Scripts\\python.exe scripts\probe_next_token.py <run-dir> "前缀1" "前缀2" ...

对每个前缀：打印末位置的 top-10 预测（token id / 解码文本 / 概率）与分布熵。
判定：若 top-10 里出现合乎语境的高概率字（如「中国的首都是」→「北」），
说明模型 teacher-forced 预测正常，问题在采样/生成链；否则查模型/数据侧。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.checkpoint import assert_matches, load_checkpoint, latest_checkpoint
from src.common import pick_compute_dtype, pick_device
from src.config import load_config
from src.model import build_model
from src.tokenizer import load_tokenizer


def main():
    if len(sys.argv) < 3:
        raise SystemExit("用法: probe_next_token.py <run-dir> <前缀> [前缀2 ...]")
    run_dir = Path(sys.argv[1])
    prompts = sys.argv[2:]

    cfg = load_config(run_dir / "intent.json")
    device = pick_device("auto")
    dt = pick_compute_dtype(device)

    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size

    ckpt = latest_checkpoint(run_dir)
    payload = load_checkpoint(ckpt, device=device)
    assert_matches(payload, cfg=cfg, tokenizer=tokenizer)

    model = build_model(cfg.model, compute_dtype=dt).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    print(f"checkpoint: {ckpt.name} | step {payload['step']} | vocab {tokenizer.vocab_size}")

    for p in prompts:
        ids = tokenizer.encode(p) or [tokenizer.bos_id]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, _ = model(idx)
        last = logits[0, -1].float()
        probs = torch.softmax(last, dim=-1)
        top = torch.topk(probs, 10)
        print()
        print(f"prompt: {p!r}")
        print(f"  ids(len={len(ids)}): {ids[:16]}{' ...' if len(ids) > 16 else ''}")
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            piece = tokenizer.decode([int(i)])
            print(f"  p={v:.4f}  id={i:6d}  {piece!r}")
        ent = float(-(probs * torch.log(probs + 1e-12)).sum())
        print(f"  entropy={ent:.3f} nats | ppl={2.718281828459045 ** ent:.1f}")


if __name__ == "__main__":
    main()
