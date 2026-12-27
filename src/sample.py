"""从检查点采样（薄入口）。

用法：
    python -m src.sample --run-dir runs/<name> [--checkpoint <文件>] [--prompts "..."]
                         [--max-new-tokens N] [--eval] [--device auto]

从 run 目录的 intent.json 重推导配置、加载检查点（缺省用步数最大的），用固定提示
集合采样；--eval 时另在验证集上计算 bpb。采样写入 samples/step_XXXXXX_manual.txt
（manual 后缀与训练内自动样本区分，不覆盖）。本入口只读：不写检查点、不改训练记录
（metrics.jsonl 仅追加标注 manual 的事件）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .checkpoint import assert_matches, latest_checkpoint, load_checkpoint, restore_rng
from .common import pick_compute_dtype, pick_device, supports_fp8
from .config import load_config
from .dataloader import TokenStream, take_eval_batches
from .dataset import prepare_corpus
from .evaluate import EVAL_BATCH_ROWS, evaluate_bpb, sample_and_save
from .model import build_model, enable_matmul_fp8
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _append_metric(run_dir: Path, record: dict) -> None:
    """向 run 的 metrics.jsonl 追加一条记录（只追加，不改动既有行）。"""
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _resolve_tokenizer_dir(cfg):
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    return tok_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="从检查点采样（离线检视入口）")
    parser.add_argument("--run-dir", required=True,
                        help="run 目录（含 intent.json 与 checkpoints/）")
    parser.add_argument("--checkpoint", default=None,
                        help="指定检查点（相对 run 目录或绝对路径）；缺省用步数最大的")
    parser.add_argument("--prompts", action="append", default=None,
                        help="提示词（可多次）；缺省用 run 意图中的 sample_prompts")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--eval", action="store_true",
                        help="另在验证集上计算 bpb（固定评估集）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    intent_path = run_dir / "intent.json"
    if not intent_path.is_file():
        raise SystemExit(f"run 目录缺少 intent.json: {intent_path}")
    cfg = load_config(intent_path)

    if args.checkpoint is not None:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = run_dir / ckpt_path
        if not ckpt_path.is_file():
            raise SystemExit(f"检查点不存在: {ckpt_path}")
    else:
        ckpt_path = latest_checkpoint(run_dir)
        if ckpt_path is None:
            raise SystemExit(f"run 目录没有检查点: {run_dir / 'checkpoints'}")

    device = pick_device(args.device)
    compute_dtype = pick_compute_dtype(device)

    tokenizer = load_tokenizer(cfg.data.kind, _resolve_tokenizer_dir(cfg))
    cfg.model.vocab_size = tokenizer.vocab_size       # 装配期注入（与训练入口一致）

    payload = load_checkpoint(ckpt_path, device="cpu")
    assert_matches(payload, cfg=cfg, tokenizer=tokenizer, allow_batch_change=True)

    model = build_model(cfg.model, compute_dtype=compute_dtype).to(device)
    if hasattr(model, "set_bos_id"):
        model.set_bos_id(tokenizer.bos_id)
    if cfg.train.compute == "fp8":
        if not supports_fp8(device):
            raise SystemExit(
                f"该 run 为 FP8 实验路径，但设备不支持：{device}（需要 CUDA 算力 >= 8.9）"
            )
        if hasattr(model, "enable_selective_fp8"):
            model.enable_selective_fp8()
        elif hasattr(model, "enable_fp8"):
            model.enable_fp8()
        else:
            enable_matmul_fp8(model)
    model.load_state_dict(payload.pop("model"))
    payload.pop("optimizer", None)
    restore_rng(payload["rng"])

    step = int(payload["step"])
    prompts = list(args.prompts) if args.prompts else list(cfg.eval.sample_prompts)
    path = sample_and_save(model, tokenizer, prompts, device,
                           run_dir / "samples", step,
                           max_new_tokens=args.max_new_tokens, suffix="_manual")
    print(f"[sample] step {step} | 检查点 {ckpt_path.name} | -> {path.name}")
    _append_metric(run_dir, {"event": "sample", "step": step, "file": path.name,
                             "manual": True})

    if args.eval:
        token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32,
                                   device=device)
        if cfg.data.kind == "mm_v3":
            from .mm_dataloader import MMShardedDataset
            from .train import _evaluate_mm_v3_bpb, _move_batch_to_device

            corpus_path = Path(cfg.data.corpus)
            if not corpus_path.is_absolute():
                corpus_path = PROJECT_ROOT / corpus_path
            val_stream = MMShardedDataset(
                corpus_path,
                sequence_len=int(cfg.model.sequence_len),
                split="val",
                rank=0,
                world_size=1,
                seed=cfg.train.seed,
                device=device,
                require_gate=True,
            )
            if hasattr(val_stream, "reset"):
                val_stream.reset()
            eval_batches_list = []
            for _ in range(cfg.eval.eval_batches):
                b_raw = (
                    val_stream.next_batch(EVAL_BATCH_ROWS)
                    if hasattr(val_stream, "next_batch")
                    else next(val_stream)
                )
                eval_batches_list.append(_move_batch_to_device(b_raw, device))
            bpb = _evaluate_mm_v3_bpb(model, eval_batches_list, token_bytes)
        else:
            data = prepare_corpus(cfg.data, tokenizer, PROJECT_ROOT)
            if data["kind"] == "encoded":
                val_stream = TokenStream(data["files"], cfg.model.sequence_len, device,
                                         start=data["val_start"])
            else:
                val_stream = TokenStream([data["val_path"]], cfg.model.sequence_len, device)
            batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
            bpb = evaluate_bpb(model, batches, token_bytes)
        print(f"[eval] step {step} | val bpb {bpb:.4f}")
        _append_metric(run_dir, {"event": "eval", "step": step, "val_bpb": bpb,
                                 "manual": True})


if __name__ == "__main__":
    main()
