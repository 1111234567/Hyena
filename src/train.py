"""训练循环与命令行入口。

用法：
    python -m src.train --config configs/<配置名>.json
    python -m src.train --config <intent.json> --run-dir runs/<目录>   # 控制台启动路径

停止协议：控制面（控制台）向 run 目录写入 stop.flag 请求停止；训练循环在步边界
响应，正常收尾并记录终态事件 {"event": "exit", "reason": "done"|"stopped"|"error"}。
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path

import torch

from .checkpoint import (assert_matches, checkpoint_name, latest_checkpoint,
                         load_checkpoint, restore_rng, save_checkpoint)
from .common import Timer, pick_compute_dtype, pick_device, seed_all, supports_fp8
from .config import Config, config_to_dict, load_config
from .dataloader import TokenStream, take_eval_batches
from .dataset import prepare_corpus
from .evaluate import EVAL_BATCH_ROWS, evaluate_bpb, sample_and_save
from .experiment import RunLogger, plan_run_dir
from .model import build_model, enable_matmul_fp8
from .optim import build_optimizer, lr_multiplier, set_lr
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_training(cfg: Config, run: RunLogger, device: torch.device | None = None,
                 max_steps: int | None = None,
                 project_root: Path | None = None,
                 resume: bool = False) -> dict:
    """跑一次完整训练。max_steps 非空时截断步数（冒烟 / 测试用）。

    resume=True 时从 run 目录的最新检查点恢复全部状态（模型 / 优化器 / 数据流
    位置 / 随机状态）并从已完成步数继续；检查点与当前配置不一致时立即报错。

    返回：{"final_bpb", "steps", "stopped"}——steps 为实际完成步数；
    stopped 表示因停止请求提前退出（步边界响应）。
    """
    root = project_root if project_root is not None else PROJECT_ROOT
    device = device if device is not None else pick_device("auto")
    compute_dtype = pick_compute_dtype(device)
    seed_all(cfg.train.seed)

    if not resume:
        # 续训保留首段的配置与环境快照（意图由 run 目录的 intent.json 提供）
        run.write_config_snapshot(config_to_dict(cfg))
        run.write_env_info(device, compute_dtype)

    # ---- 数据 ----
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = root / tok_dir
    tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size          # 装配期注入
    data = prepare_corpus(cfg.data, tokenizer, root)
    if data["kind"] == "encoded":
        files = data["files"]
        train_stream = TokenStream(files, cfg.model.sequence_len, device,
                                   stop=data["val_start"])
        val_stream = TokenStream(files, cfg.model.sequence_len, device,
                                 start=data["val_start"])
        run.log_line(f"语料 {data['derived_dir'].name} | 文件 {len(files)} 个 | "
                     f"文档 {data['total_docs']:,} 篇 | "
                     f"val 起点 {data['val_start'][0]}:{data['val_start'][1]}")
    else:
        train_stream = TokenStream([data["train_path"]], cfg.model.sequence_len, device)
        val_stream = TokenStream([data["val_path"]], cfg.model.sequence_len, device)
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    # ---- 模型与优化器 ----
    model = build_model(cfg.model, compute_dtype=compute_dtype).to(device)
    if hasattr(model, "set_bos_id"):
        model.set_bos_id(tokenizer.bos_id)
    if cfg.train.compute == "fp8":
        if not supports_fp8(device):
            raise RuntimeError(
                f"配置要求 FP8 训练（train.compute=fp8），但设备不支持：{device}"
                "（需要 CUDA 且算力 >= 8.9）"
            )
        enable_matmul_fp8(model)
    optimizer = build_optimizer(model, cfg.train)

    total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
    micro = cfg.train.micro_batch_size
    accum = cfg.train.grad_accum_steps

    # ---- 续训：从检查点恢复全部状态 ----
    start_step = 0
    plan_diffs: list[str] = []
    if resume:
        ckpt_path = latest_checkpoint(run.run_dir)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"续训需要检查点，但 {run.run_dir / 'checkpoints'} 下没有 step_*.pt")
        payload = load_checkpoint(ckpt_path, device="cpu")
        plan_diffs = assert_matches(payload, cfg=cfg, tokenizer=tokenizer)
        start_step = int(payload["step"])
        if start_step >= total_steps:
            raise ValueError(
                f"检查点已完成 {start_step} 步，达到目标 {total_steps} 步，无需续训")
        model.load_state_dict(payload.pop("model"))
        optimizer.load_state_dict(payload.pop("optimizer"))
        # ---- 数据位置续点 ----
        old_state = payload.get("data_state") or {}
        if old_state.get("kind") == "stream-position":
            train_stream.load_state(old_state)          # 同代：精确恢复（含语料前缀校验）
        else:
            # 旧代位置记录（文档水位线）已废弃：按「已训 token 数」恒等式续点——
            # 每步推进 = 行数 × 行长（行 = sequence_len + 1 个连续 token）。
            pos = start_step * cfg.train.rows_per_batch * (cfg.model.sequence_len + 1)
            train_stream.seek(pos)
            run.log_line(f"旧代数据位置记录已废弃：按已训 {start_step} 步续点（流位置 {pos:,}）")
        restore_rng(payload["rng"])
        run.log_line(f"从检查点恢复：{ckpt_path.name}（已完成 {start_step} 步）")
        if plan_diffs:
            run.log_line("训练计划已变更（延长）：" + "；".join(plan_diffs))
        run.log_metrics({"event": "resume", "step": start_step, "checkpoint": ckpt_path.name})
        if plan_diffs:
            run.log_metrics({"event": "extend", "step": start_step, "diffs": plan_diffs})

    precision_note = "（矩阵乘 FP8 实验）" if cfg.train.compute == "fp8" else ""
    run.log_line(f"配置 {cfg.name} | 设备 {device} | 计算精度 {compute_dtype}{precision_note}")
    run.log_line(f"模型参数 {model.num_params():,}（推导基准 {model.num_scaling_params():,}）")
    run.log_line(f"数据 train {data['train_tokens']:,} / val {data['val_tokens']:,} token")
    run.log_line(f"训练 {total_steps} 步 × {cfg.train.batch_tokens} token"
                 f"（micro {micro} × 累积 {accum}）")

    # 学习率取用函数：默认原曲线原坐标；计划延长时切换为「接管段」——
    # 段坐标（自 start_step 起）+ 起点倍率接管，与旧段终点连续衔接。
    if plan_diffs:
        snap_train = replace(
            cfg.train, num_steps=int(payload["config"]["train"]["num_steps"]))
        start_frac = lr_multiplier(max(start_step - 1, 0), snap_train)
        seg_train = replace(cfg.train, num_steps=cfg.train.num_steps - start_step)
        run.log_line(f"[lr] 延长接管段：段长 {seg_train.num_steps} 步，"
                     f"起点倍率 {start_frac:.3f}（自检查点末步连续接入）")

        def lr_at(step: int) -> float:
            return lr_multiplier(step - start_step, seg_train,
                                 start_frac=start_frac)
    else:
        def lr_at(step: int) -> float:
            return lr_multiplier(step, cfg.train)

    timer = Timer(device)

    def do_eval(step: int) -> float:
        # 评估集大小 = eval_batches × EVAL_BATCH_ROWS（固定行数，与 micro 无关）
        batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
        bpb = evaluate_bpb(model, batches, token_bytes)
        run.log_line(f"[eval] step {step} | val bpb {bpb:.4f}")
        run.log_metrics({"event": "eval", "step": step, "val_bpb": bpb})
        return bpb

    def do_sample(step: int) -> None:
        path = sample_and_save(model, tokenizer, cfg.eval.sample_prompts,
                               device, run.run_dir / "samples", step)
        run.log_line(f"[sample] step {step} -> {path.name}")
        run.log_metrics({"event": "sample", "step": step, "file": path.name})

    last_saved = start_step if resume else 0

    def save_step(step_done: int) -> None:
        """保存一次检查点（原子写；更新 last_saved 供收尾去重）。"""
        nonlocal last_saved
        path = run.run_dir / "checkpoints" / checkpoint_name(step_done)
        save_checkpoint(path, step=step_done, model=model, optimizer=optimizer,
                        data_state=train_stream.state(), cfg=cfg, tokenizer=tokenizer)
        last_saved = step_done
        run.log_line(f"[ckpt] step {step_done} -> {path.name}")
        run.log_metrics({"event": "ckpt", "step": step_done, "file": path.name})

    final_bpb: float | None = None
    completed = start_step
    stopped = False
    try:
        for step in range(start_step, total_steps):
            set_lr(optimizer, lr_at(step))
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
            if hasattr(model, "post_step"):
                model.post_step()
            dt = timer.stop()
            loss_val = float(loss_acc) / accum
            tok_per_sec = cfg.train.batch_tokens / dt

            lr_now = max(g["lr"] for g in optimizer.param_groups)
            completed = step + 1
            run.log_metrics({"event": "step", "step": step + 1, "loss": loss_val,
                             "lr": lr_now, "tok_per_sec": tok_per_sec,
                             "epoch": train_stream.epoch, "dt_s": dt})
            if step % cfg.train.log_every == 0 or step == total_steps - 1:
                run.log_line(f"step {step + 1}/{total_steps} | loss {loss_val:.4f} | "
                             f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s")

            if run.stop_requested():
                stopped = True
                run.log_line("收到停止请求，提前收尾")
                break

            if (step + 1) % cfg.eval.eval_every == 0 or step == total_steps - 1:
                final_bpb = do_eval(step + 1)
            if (cfg.checkpoint.save_every > 0
                    and (step + 1) % cfg.checkpoint.save_every == 0
                    and step + 1 > last_saved):
                save_step(step + 1)
            if cfg.eval.sample_every > 0 and (
                    (step + 1) % cfg.eval.sample_every == 0 or step == total_steps - 1):
                do_sample(step + 1)
    finally:
        # 收尾检查点：正常完成 / 停止 / 异常均尽力保存（失败不影响退出流程）
        if completed > last_saved:
            try:
                save_step(completed)
            except Exception as exc:
                run.log_line(f"[ckpt] 收尾保存失败（不影响退出）：{exc!r}")

    if stopped:
        run.log_line(f"训练停止（已跑 {completed}/{total_steps} 步）")
    else:
        run.log_line(f"训练结束 | 最终 val bpb {final_bpb}")
    return {"final_bpb": final_bpb, "steps": completed, "stopped": stopped}


def _read_intent(path: Path) -> dict | None:
    """读取意图配置原文（供 run 目录留档）；不可读时返回 None。"""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="训练入口")
    parser.add_argument("--config", default=None,
                        help="意图配置 JSON 路径（新训练必填；--resume 时不用）")
    parser.add_argument("--resume", action="store_true",
                        help="从 run 目录的最新检查点续训（意图从 run 目录的 intent.json 读取）")
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"),
                        help="run 根目录（未指定 --run-dir 时使用）")
    parser.add_argument("--run-dir", default=None,
                        help="显式指定 run 目录（控制台启动时预分配）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-steps", type=int, default=None,
                        help="截断步数（冒烟用；缺省跑完配置全部步数）")
    args = parser.parse_args(argv)
    t_started = time.time()          # 进程启动时刻：用于区分陈旧停止标记与用户新请求

    # ---- 意图来源：新训练用 --config；续训用 run 目录内 intent.json（与 --config 互斥） ----
    if args.resume:
        if args.run_dir is None:
            parser.error("--resume 需要 --run-dir（要续训的 run 目录）")
        if args.config is not None:
            parser.error("--resume 与 --config 互斥：续训的意图从 run 目录的 intent.json 读取")
        run_dir = Path(args.run_dir)
        intent_path = run_dir / "intent.json"
        if not intent_path.is_file():
            parser.error(f"续训需要 {intent_path}（启动意图），但文件不存在")
        cfg = load_config(intent_path)
    else:
        if args.config is None:
            parser.error("缺少 --config（新训练需要意图配置；续训请用 --resume）")
        cfg = load_config(args.config)
        if args.run_dir is not None:
            run_dir = Path(args.run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
        else:
            run_dir = plan_run_dir(Path(args.runs_dir), cfg.name)
            run_dir.mkdir(parents=True)

    run = RunLogger(run_dir)

    # 启动意图原文留档（控制台启动时已写入同一份，不覆盖；续训沿用已有 intent.json）
    if not args.resume:
        intent = _read_intent(Path(args.config))
        if intent is not None:
            run.write_intent(intent)
    run.write_job_info()
    run.clear_stale_stop_flag(t_started)
    run.log_line(f"run 目录 {run.run_dir}")

    reason = "done"
    try:
        device = pick_device(args.device)
        result = run_training(cfg, run, device=device, max_steps=args.max_steps,
                              resume=args.resume)
        if result["stopped"]:
            reason = "stopped"
    except KeyboardInterrupt:
        reason = "stopped"
        run.log_line("收到键盘中断（Ctrl+C），收尾退出")
    except Exception as exc:
        reason = "error"
        run.log_line(f"训练异常退出：{exc!r}")
        traceback.print_exc()
        raise
    finally:
        run.log_metrics({"event": "exit", "reason": reason})
        run.close()


if __name__ == "__main__":
    main()
