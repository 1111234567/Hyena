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
import inspect
import json
import math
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


def _build_arg_parser() -> argparse.ArgumentParser:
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
    parser.add_argument("--beta-compute", type=float, default=None,
                        help="Loop-Omni v0.4.0 算力报价倍率 β_compute（>0；1.0 为基准，0.2 为深思档）")
    parser.add_argument("--beta-cold", type=float, default=None,
                        help="Loop-Omni v0.4.0 L1 冷槽存储报价倍率 β_cold（>0；1.0 为基准，0.2 为高密档）")
    parser.add_argument("--beta-storage", "--beta-s", dest="beta_storage", type=float, default=None,
                        help="Loop-Omni v0.3/v0.4 存储报价倍率 β_storage（--beta-cold 向后兼容别名，>0）")
    parser.add_argument("--beta-hot", type=float, default=None,
                        help="Loop-Omni v0.4.0 L2 热章页报价倍率 β_hot（>0；1.0 为基准，0.5 为细页档）")
    parser.add_argument("--beta-bw", type=float, default=None,
                        help="Loop-Omni v0.4.0 跨层带宽报价倍率 β_bw（>0；1.0 为基准，0.2 为高回查档）")
    parser.add_argument("--loop-bias-offset", type=float, default=None,
                        help="LoopGate 手动偏置偏移（非 None 时覆写 β_compute 衍生偏置）")
    parser.add_argument("--slot-bias-offset", type=float, default=None,
                        help="SlotGate 手动偏置偏移（非 None 时覆写 β_cold / β_storage 衍生偏置）")
    parser.add_argument("--page-bias-offset", type=float, default=None,
                        help="PageGate 手动偏置偏移（非 None 时覆写 β_hot 衍生偏置）")
    parser.add_argument("--bw-bias-offset", type=float, default=None,
                        help="FetchGate 手动偏置偏移（非 None 时覆写 β_bw 衍生偏置）")
    parser.add_argument("--sleep-delta", "--delta-e", dest="sleep_delta", default=None,
                        help="Loop-Omni v0.4.0 全网 6 功能组睡眠增量权重路径（.pt，含参数名->Tensor 字典）")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not 1 <= args.max_new_tokens <= 2000:
        raise SystemExit("max-new-tokens 必须在 [1, 2000] 范围内")
    if args.top_k is not None and args.top_k < 1:
        raise SystemExit("top-k 必须 >= 1")
    if args.repetition_penalty < 1.0:
        raise SystemExit("repetition-penalty 必须 >= 1.0（1.0 = 关闭）")
    if args.no_repeat_ngram_size < 0:
        raise SystemExit("no-repeat-ngram-size 必须 >= 0（0 = 关闭）")
    for flag_name, val in (
        ("beta-compute", args.beta_compute),
        ("beta-cold", args.beta_cold),
        ("beta-storage", args.beta_storage),
        ("beta-hot", args.beta_hot),
        ("beta-bw", args.beta_bw),
    ):
        if val is not None and (not math.isfinite(val) or val <= 0.0):
            raise SystemExit(f"{flag_name} 必须为有限正数 (> 0)")
    for flag_name, val in (
        ("loop-bias-offset", args.loop_bias_offset),
        ("slot-bias-offset", args.slot_bias_offset),
        ("page-bias-offset", args.page_bias_offset),
        ("bw-bias-offset", args.bw_bias_offset),
    ):
        if val is not None and not math.isfinite(val):
            raise SystemExit(f"{flag_name} 必须为有限浮点数")


def main(argv=None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _validate_args(args)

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
        if hasattr(model, "enable_selective_fp8"):
            model.enable_selective_fp8()
        elif hasattr(model, "enable_fp8"):
            model.enable_fp8()
        else:
            enable_matmul_fp8(model)
    model.load_state_dict(payload.pop("model"))
    payload.pop("optimizer", None)
    model.eval()

    ids = tokenizer.encode(args.prompt) or [tokenizer.bos_id]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    gen_kwargs = _build_generate_kwargs(model, args, run_dir=run_dir, device=device)
    if args.stream:
        _run_stream(model, tokenizer, idx, args, ckpt_path, payload, gen_kwargs)
        return

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=args.max_new_tokens, **gen_kwargs)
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


def _load_sleep_delta(
    sleep_delta_arg: str,
    *,
    run_dir: Path,
    device: torch.device,
    model=None,
) -> dict[str, torch.Tensor]:
    """加载并校验 Loop-Omni v0.4.0 Phase 3A 全网 6 功能组睡眠增量权重（仅限合法 >=2D 清醒矩阵）。"""
    from .sleep_v4 import sleep_waking_group_map

    p = Path(sleep_delta_arg)
    if not p.is_file() and not p.is_absolute():
        cand = run_dir / p
        if cand.is_file():
            p = cand
    if not p.is_file():
        raise SystemExit(f"sleep-delta 文件不存在: {p}")
    try:
        raw = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise SystemExit(f"无法加载 sleep-delta 文件 ({p}): {exc}") from exc
    if isinstance(raw, dict):
        for wrapper_key in ("sleep_delta", "delta"):
            if (
                wrapper_key in raw
                and isinstance(raw[wrapper_key], dict)
                and not any(torch.is_tensor(v) for v in raw.values())
            ):
                raw = raw[wrapper_key]
                break
    if not isinstance(raw, dict) or len(raw) == 0:
        raise SystemExit(f"sleep-delta 文件内容必须为非空 dict[str, Tensor]，得到 {type(raw).__name__}")

    allowed = sleep_waking_group_map(model) if model is not None else None
    sleep_delta: dict[str, torch.Tensor] = {}
    for k, val in raw.items():
        if not isinstance(k, str):
            raise SystemExit(f"sleep-delta 键必须为参数名字符串，得到 {type(k).__name__}")
        if allowed is not None and k not in allowed:
            raise SystemExit(f"sleep-delta 包含非法或受保护参数键: {k!r}（严禁修改 1D 标量/STE 门控/非矩阵参数）")
        if not torch.is_tensor(val):
            raise SystemExit(f"sleep-delta[{k!r}] 必须为 torch.Tensor，得到 {type(val).__name__}")
        if not torch.isfinite(val).all().item():
            raise SystemExit(f"sleep-delta[{k!r}] 包含非有限值 (NaN/Inf)")
        if model is not None:
            ref = model.get_parameter(k)
            if tuple(val.shape) != tuple(ref.shape):
                raise SystemExit(
                    f"sleep-delta[{k!r}] 形状 {tuple(val.shape)} 与模型参数 {tuple(ref.shape)} 不匹配"
                )
        sleep_delta[k] = val.detach().to(device=device)
    return sleep_delta


def _build_generate_kwargs(
    model,
    args,
    *,
    run_dir: Path | None = None,
    device: torch.device | None = None,
) -> dict:
    """构造 generate / generate_iter 参数，并按模型签名透传 Loop-Omni v0.3/v0.4 推理控制旋钮与全网 sleep_delta。"""
    kwargs: dict = {
        "temperature": args.temperature,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
    }
    optional_flags = {
        "beta_compute": getattr(args, "beta_compute", None),
        "beta_cold": getattr(args, "beta_cold", None),
        "beta_storage": getattr(args, "beta_storage", None),
        "beta_hot": getattr(args, "beta_hot", None),
        "beta_bw": getattr(args, "beta_bw", None),
        "loop_bias_offset": getattr(args, "loop_bias_offset", None),
        "slot_bias_offset": getattr(args, "slot_bias_offset", None),
        "page_bias_offset": getattr(args, "page_bias_offset", None),
        "bw_bias_offset": getattr(args, "bw_bias_offset", None),
    }
    target_fn = model.generate_iter if args.stream else model.generate
    try:
        sig_params = set(inspect.signature(target_fn).parameters)
    except (TypeError, ValueError):
        sig_params = set()
    unsupported: list[str] = []
    for key, val in optional_flags.items():
        if val is not None:
            if key in sig_params:
                kwargs[key] = float(val)
            else:
                unsupported.append(f"--{key.replace('_', '-')}")
    sd_arg = getattr(args, "sleep_delta", None)
    if sd_arg is None:
        sd_arg = getattr(args, "delta_e", None)
    if sd_arg is not None and "sleep_delta" not in sig_params:
        unsupported.append("--sleep-delta")
    if unsupported:
        raise SystemExit(
            f"当前模型 ({type(model).__name__}) 不支持推理控制参数: {', '.join(unsupported)}"
        )
    if sd_arg is not None:
        eff_run_dir = run_dir if run_dir is not None else Path(args.run_dir)
        if device is not None:
            eff_dev = device
        else:
            first_p = next(model.parameters(), None)
            eff_dev = first_p.device if first_p is not None else torch.device("cpu")
        kwargs["sleep_delta"] = _load_sleep_delta(
            sd_arg, run_dir=eff_run_dir, device=eff_dev, model=model,
        )
    return kwargs


def _run_stream(model, tokenizer, idx, args, ckpt_path, payload, gen_kwargs: dict) -> None:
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
        for token_id in model.generate_iter(idx, args.max_new_tokens, **gen_kwargs):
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
