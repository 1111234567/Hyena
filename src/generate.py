"""从检查点生成（简易推理入口）。

用法：
    python -m src.generate --run-dir runs/<name> --prompt "..." [--max-new-tokens 120]
                           [--temperature 0.8] [--top-k 50] [--checkpoint <文件>] [--device auto]

从 run 目录的 intent.json 重推导配置、加载检查点（缺省用步数最大的），对提示词
续写生成；结果以单行 JSON 写 stdout（供控制台解析）：
    {"prompt", "output", "output_tokens", "elapsed_s", "checkpoint", "step"}

本入口只读：不写任何文件、不改训练记录。生成当前无 KV 缓存（每个新 token 重算
整个序列）——小模型试跑够用；大模型会慢。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from .checkpoint import assert_matches, latest_checkpoint, load_checkpoint
from .common import pick_compute_dtype, pick_device, supports_fp8
from .config import load_config
from .model import build_model, enable_matmul_fp8
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _resolve_tokenizer_dir(cfg):
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    return tok_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="从检查点生成（简易推理入口）")
    parser.add_argument("--run-dir", required=True,
                        help="run 目录（含 intent.json 与 checkpoints/）")
    parser.add_argument("--prompt", required=True, help="提示词")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.15,
                        help="重复惩罚（>1 抑制已出现 token；1.0 关闭）")
    parser.add_argument("--no-repeat-ngram-size", type=int, default=3,
                        help="禁止重复的 n-gram 长度（0 关闭）")
    parser.add_argument("--checkpoint", default=None,
                        help="指定检查点（相对 run 目录或绝对路径）；缺省用步数最大的")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--stream", action="store_true",
                        help="流式输出：每事件一行 JSON（NDJSON）——start / token / done")
    args = parser.parse_args(argv)

    if not 1 <= args.max_new_tokens <= 2000:
        raise SystemExit("max-new-tokens 必须在 [1, 2000] 范围内")
    if args.top_k is not None and args.top_k < 1:
        raise SystemExit("top-k 必须 >= 1")
    if args.repetition_penalty < 1.0:
        raise SystemExit("repetition-penalty 必须 >= 1.0（1.0 = 关闭）")
    if args.no_repeat_ngram_size < 0:
        raise SystemExit("no-repeat-ngram-size 必须 >= 0（0 = 关闭）")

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
    cfg.model.vocab_size = tokenizer.vocab_size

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
        enable_matmul_fp8(model)
    model.load_state_dict(payload.pop("model"))
    payload.pop("optimizer", None)
    model.eval()

    ids = tokenizer.encode(args.prompt) or [tokenizer.bos_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    if args.stream:
        _run_stream(model, tokenizer, idx, args, ckpt_path, payload)
        return

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_k=args.top_k,
                             repetition_penalty=args.repetition_penalty,
                             no_repeat_ngram_size=args.no_repeat_ngram_size)
    elapsed = time.perf_counter() - t0

    text = tokenizer.decode(out[0].tolist())
    result = {
        "prompt": args.prompt,
        "output": text,
        "output_tokens": int(out.shape[1] - idx.shape[1]),
        "elapsed_s": round(elapsed, 3),
        "checkpoint": ckpt_path.name,
        "step": int(payload["step"]),
    }
    # 结果只以单行 JSON 写 stdout（其他信息一律走 stderr，方便调用方解析）
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))


def _run_stream(model, tokenizer, idx, args, ckpt_path, payload) -> None:
    """流式输出：start → token* → done（每行一个 JSON 事件）。

    token 事件的 text 为「增量解码」：解码「提示词 + 已生成」全序列后取新增
    部分——避免单个 token 截断 UTF-8 字符产生乱码的累计。done 事件含完整
    文本（调用方可用它做最终校正）。
    """
    def send(obj) -> None:
        print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), flush=True)

    send({"event": "start", "checkpoint": ckpt_path.name,
          "step": int(payload["step"])})
    prompt_ids = idx[0].tolist()
    generated: list[int] = []
    prev_len = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for token_id in model.generate_iter(idx, args.max_new_tokens,
                                            temperature=args.temperature,
                                            top_k=args.top_k,
                                            repetition_penalty=args.repetition_penalty,
                                            no_repeat_ngram_size=args.no_repeat_ngram_size):
            generated.append(token_id)
            full = tokenizer.decode(prompt_ids + generated)
            delta = full[prev_len:]
            prev_len = len(full)
            if delta:
                send({"event": "token", "text": delta})
    elapsed = time.perf_counter() - t0
    send({"event": "done", "output_tokens": len(generated),
          "elapsed_s": round(elapsed, 3), "checkpoint": ckpt_path.name,
          "step": int(payload["step"]),
          "output": tokenizer.decode(prompt_ids + generated)})


if __name__ == "__main__":
    main()
