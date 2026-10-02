"""训练循环与命令行入口。

用法：
    python -m src.train --config configs/<实验>.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .common import Timer, pick_compute_dtype, pick_device, seed_all
from .config import Config, config_to_dict, load_config
from .dataloader import TokenStream, take_eval_batches
from .dataset import prepare_corpus
from .evaluate import evaluate_bpb, sample_and_save
from .experiment import RunLogger
from .model import build_model
from .optim import build_optimizer, lr_multiplier, set_lr
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_training(cfg: Config, run: RunLogger, device: torch.device | None = None,
                 max_steps: int | None = None,
                 project_root: Path | None = None) -> dict:
    """跑一次完整训练。max_steps 非空时截断步数（冒烟 / 测试用）；返回摘要。"""
    root = project_root if project_root is not None else PROJECT_ROOT
    device = device if device is not None else pick_device("auto")
    compute_dtype = pick_compute_dtype(device)
    seed_all(cfg.train.seed)

    run.write_config_snapshot(config_to_dict(cfg))
    run.write_env_info(device, compute_dtype)

    # ---- 数据 ----
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = root / tok_dir
    tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size          # 装配期注入
    data = prepare_corpus(cfg.data, tokenizer, root)
    train_stream = TokenStream(data["train_path"], cfg.model.sequence_len, device)
    val_stream = TokenStream(data["val_path"], cfg.model.sequence_len, device)
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    # ---- 模型与优化器 ----
    model = build_model(cfg.model, compute_dtype=compute_dtype).to(device)
    optimizer = build_optimizer(model, cfg.train)

    total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
    micro = cfg.train.micro_batch_size
    accum = cfg.train.grad_accum_steps

    run.log_line(f"配置 {cfg.name} | 设备 {device} | 计算精度 {compute_dtype}")
    run.log_line(f"模型参数 {model.num_params():,}（推导基准 {model.num_scaling_params():,}）")
    run.log_line(f"数据 train {data['train_tokens']:,} / val {data['val_tokens']:,} token")
    run.log_line(f"训练 {total_steps} 步 × {cfg.train.batch_tokens} token"
                 f"（micro {micro} × 累积 {accum}）")

    timer = Timer(device)

    def do_eval(step: int) -> float:
        batches = take_eval_batches(val_stream, cfg.eval.eval_batches, micro)
        bpb = evaluate_bpb(model, batches, token_bytes)
        run.log_line(f"[eval] step {step} | val bpb {bpb:.4f}")
        run.log_metrics({"event": "eval", "step": step, "val_bpb": bpb})
        return bpb

    def do_sample(step: int) -> None:
        path = sample_and_save(model, tokenizer, cfg.eval.sample_prompts,
                               device, run.run_dir / "samples", step)
        run.log_line(f"[sample] step {step} -> {path.name}")
        run.log_metrics({"event": "sample", "step": step, "file": path.name})

    final_bpb: float | None = None
    for step in range(total_steps):
        set_lr(optimizer, lr_multiplier(step, cfg.train))
        optimizer.zero_grad(set_to_none=True)
        timer.start()
        loss_acc = torch.zeros((), device=device)
        for _ in range(accum):
            x, y = train_stream.next_batch(micro)
            _, loss = model(x, y)
            (loss / accum).backward()
            loss_acc += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        dt = timer.stop()
        loss_val = float(loss_acc) / accum
        tok_per_sec = cfg.train.batch_tokens / dt

        lr_now = max(g["lr"] for g in optimizer.param_groups)
        run.log_metrics({"event": "step", "step": step + 1, "loss": loss_val,
                         "lr": lr_now, "tok_per_sec": tok_per_sec,
                         "epoch": train_stream.epoch, "dt_s": dt})
        if step % cfg.train.log_every == 0 or step == total_steps - 1:
            run.log_line(f"step {step + 1}/{total_steps} | loss {loss_val:.4f} | "
                         f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s")

        if (step + 1) % cfg.eval.eval_every == 0 or step == total_steps - 1:
            final_bpb = do_eval(step + 1)
        if cfg.eval.sample_every > 0 and (
                (step + 1) % cfg.eval.sample_every == 0 or step == total_steps - 1):
            do_sample(step + 1)

    run.log_line(f"训练结束 | 最终 val bpb {final_bpb}")
    return {"final_bpb": final_bpb, "steps": total_steps}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练入口")
    parser.add_argument("--config", required=True, help="意图配置 JSON 路径")
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    run = RunLogger.create(args.runs_dir, cfg.name)
    run.log_line(f"run 目录 {run.run_dir}")
    try:
        run_training(cfg, run)
    finally:
        run.close()


if __name__ == "__main__":
    main()
