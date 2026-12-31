"""训练循环与命令行入口。

用法：
    python -m src.train --config configs/<配置名>.json
    python -m src.train --config <intent.json> --run-dir runs/<目录>   # 控制台启动路径

停止协议：控制面（控制台）向 run 目录写入 stop.flag 请求停止；训练循环在步边界
响应，正常收尾并记录终态事件 {"event": "exit", "reason": "done"|"stopped"|"error"|"health_abort"}。
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import replace
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import statistics
import time
import traceback
from typing import Any, Callable

import torch

from .checkpoint import (assert_matches, checkpoint_name, latest_checkpoint,
                         load_checkpoint, restore_rng, save_checkpoint)
from .common import Timer, pick_compute_dtype, pick_device, seed_all, supports_fp8
from .config import Config, TrainConfig, config_to_dict, load_config
from .dataloader import AsyncCudaPrefetcher, TokenStream, take_eval_batches
from .dataset import prepare_corpus
from .ddp_utils import (
    DistContext,
    align_batch_tokens_for_world_size,
    barrier as ddp_barrier,
    broadcast_int,
    broadcast_object,
    build_geometric_loop_probs,
    build_sharded_token_stream,
    cleanup_distributed,
    compute_lr_multiplier,
    extract_all_rank_data_states,
    extract_rank_data_state,
    gather_data_states,
    init_distributed,
    lr_phase,
    reduce_mean_tensor,
    reduce_sum_tensor,
    sync_loop_steps,
    wrap_ddp_model,
    wsd_decay_start_step,
)
from .evaluate import (
    EVAL_BATCH_ROWS,
    SAMPLE_MAX_NEW_TOKENS,
    SAMPLE_NO_REPEAT_NGRAM_SIZE,
    SAMPLE_REPETITION_PENALTY,
    SAMPLE_TEMPERATURE,
    SAMPLE_TOP_K,
    evaluate_bpb,
    sample_and_save,
)
from .experiment import RunLogger, plan_run_dir
from .model import build_model, enable_matmul_fp8
from .optim import build_optimizer, format_optimizer_ledger, set_lr
from .tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class HealthAbortError(RuntimeError):
    """Tier-3 健康探针自动熔断异常（保存 abort 检查点并以 health_abort 非零退出）。"""

    def __init__(
        self,
        step: int,
        reasons: list[str],
        stats: dict[str, Any] | None = None,
        abort_checkpoint: Path | None = None,
    ):
        self.step = int(step)
        self.reasons = list(reasons)
        self.stats = dict(stats or {})
        self.abort_checkpoint = abort_checkpoint
        super().__init__(f"step {step} 触发健康熔断: {'; '.join(self.reasons)}")


def evaluate_health_probe(
    stats: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    bias_clamp: float = 2.0,
    loop_steps: int = 4,
    progress: float = 0.0,
    grad_high_frac_50: float | None = None,
) -> dict[str, Any]:
    """按 Loop-Omni v0.2.0 健康探针规则判定结构状态（ok / warn / redline / critical）。"""
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    loss_val = stats.get("loss")
    if loss_val is not None and not math.isfinite(float(loss_val)):
        criticals.append(f"loss={loss_val} (NaN/Inf)")

    # 1. 梯度范数与 50 步滑窗高梯度占比（防随机深度下浅步插花掩盖深步连炸）
    grad_norm = stats.get("grad_norm")
    gh_frac = float(
        grad_high_frac_50
        if grad_high_frac_50 is not None
        else stats.get("grad_high_frac_50", 0.0)
    )
    gh_win_steps = int(stats.get("grad_high_window_steps", 50))
    if grad_norm is not None:
        gn = float(grad_norm)
        if not math.isfinite(gn):
            criticals.append(f"grad_norm={gn} (NaN/Inf)")
        elif gh_win_steps >= 10 and gh_frac >= 0.25:
            criticals.append(
                f"grad_high_frac_50={gh_frac:.2f} >= 0.25 (近{gh_win_steps}步 grad_norm>15 占比越严重线)"
            )
        elif gh_win_steps >= 10 and gh_frac >= 0.10:
            redlines.append(
                f"grad_high_frac_50={gh_frac:.2f} >= 0.10 (近{gh_win_steps}步 grad_norm>15 占比越红线)"
            )
        elif gn > 5.0:
            warnings.append(f"grad_norm={gn:.2f} > 5.0")
    elif gh_win_steps >= 10 and gh_frac >= 0.25:
        criticals.append(
            f"grad_high_frac_50={gh_frac:.2f} >= 0.25 (近{gh_win_steps}步 grad_norm>15 占比越严重线)"
        )
    elif gh_win_steps >= 10 and gh_frac >= 0.10:
        redlines.append(
            f"grad_high_frac_50={gh_frac:.2f} >= 0.10 (近{gh_win_steps}步 grad_norm>15 占比越红线)"
        )

    loss_std_50 = stats.get("loss_std_50")
    if loss_std_50 is not None:
        ls = float(loss_std_50)
        if ls > 0.80:
            warnings.append(f"loss_std_50={ls:.3f} > 0.80 (疑似数据混排异常)")
        elif ls > 0.50:
            warnings.append(f"loss_std_50={ls:.3f} > 0.50")

    # 2. InfiLoop gamma_r
    gamma_r = stats.get("infi_gamma_r")
    s_abs_mean = float(stats.get("infi_s_abs_mean", 0.0))
    if isinstance(gamma_r, (list, tuple)) and len(gamma_r) >= 1:
        g1 = float(gamma_r[0])
        if g1 < 0.999:
            criticals.append(f"infi_gamma_r[0]={g1:.6f} < 0.999 (违反 D_0=0 硬锁)")
        if len(gamma_r) >= 2:
            g_tail = [float(x) for x in gamma_r[1:]]
            g_tail_mean = sum(g_tail) / len(g_tail)
            g_tail_min = min(g_tail)
            if g_tail_mean < 0.05 or g_tail_min < 0.03:
                redlines.append(
                    f"infi_gamma_r 过低 (tail_mean={g_tail_mean:.4f}, tail_min={g_tail_min:.4f})"
                )
            elif g_tail_min < 0.08 or s_abs_mean > 1.7:
                warnings.append(
                    f"infi_gamma 偏紧 (tail_min={g_tail_min:.4f}, |s|_mean={s_abs_mean:.3f})"
                )

    # 3. Core 有效差分（仅 R >= 2 有意义）与正交工作区稳态指标 h_orth_ratio
    core_rd = stats.get("core_rel_diff")
    if loop_steps >= 2 and core_rd is not None:
        crd = float(core_rd)
        if crd < 0.015 or crd > 3.0:
            criticals.append(f"core_rel_diff={crd:.5f} 越临界线 [0.015, 3.0]")
        elif crd < 0.03:
            redlines.append(f"core_rel_diff={crd:.5f} < 0.03 (Core 循环死锁风险)")
        elif crd < 0.06 or crd > 2.0:
            warnings.append(f"core_rel_diff={crd:.5f} 偏离健康区 [0.06, 2.0]")

    h_orth = stats.get("h_orth_ratio")
    if h_orth is not None and float(h_orth) > 2.5:
        warnings.append(f"h_orth_ratio={float(h_orth):.3f} > 2.5 (正交工作区范数偏高)")

    # 4. 循环深度净收益（仅告警，不熔断）
    delta_bpb = stats.get("loop_depth_delta_bpb")
    if delta_bpb is not None and progress >= 0.30 and float(delta_bpb) <= 0.0:
        warnings.append(f"loop_depth_delta_bpb={float(delta_bpb):.4f} <= 0 (30% 进度后无深度净收益)")

    # 5. MoE 活跃度、最大负载与偏置幅值（warmup 期内豁免 max_load > 4.0x warn，保留 > 10.0x 红线）
    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    moe_core_act = stats.get("moe_core_active_ratio")
    moe_pc_act = stats.get("moe_pc_active_ratio")
    moe_max_load = stats.get("moe_core_max_load")
    moe_bias_max = stats.get("moe_bias_abs_max")
    moe_win_toks = int(stats.get("moe_window_tokens", 32768))
    has_moe_sample = moe_win_toks >= 4096

    if moe_core_act is not None:
        act_c = float(moe_core_act)
        act_pc = float(moe_pc_act) if moe_pc_act is not None else 1.0
        mload = float(moe_max_load) if moe_max_load is not None else 1.0
        if has_moe_sample and (act_c < 0.70 or act_pc < 0.80 or mload > 10.0):
            redlines.append(
                f"MoE 活跃度/负载越红线 (core_act={act_c:.3f}, pc_act={act_pc:.3f}, max_load={mload:.2f}x)"
            )
        elif act_c < 0.80 or (not in_warmup and mload > 4.0):
            warnings.append(
                f"MoE 均衡告警 (core_act={act_c:.3f}, max_load={mload:.2f}x)"
            )
        if moe_bias_max is not None:
            bmax = float(moe_bias_max)
            if bmax >= 0.95 * bias_clamp and act_c < 0.80:
                redlines.append(
                    f"moe_bias_abs_max={bmax:.3f} 逼近上限 {bias_clamp} 且 active_ratio={act_c:.3f} < 0.80"
                )
            elif bmax > 1.20:
                warnings.append(f"moe_bias_abs_max={bmax:.3f} > 1.20")

    jacc = stats.get("moe_core_loop_jaccard")
    if jacc is not None and progress >= 0.30 and float(jacc) > 0.85:
        warnings.append(f"moe_core_loop_jaccard={float(jacc):.3f} > 0.85")

    # 6. MLA Logit 峰值 & MuonClip 触发率
    mla_peak = stats.get("mla_max_logit_peak")
    clip_rate = stats.get("muon_clip_rate")
    clip_win_steps = int(stats.get("muon_clip_window_steps", 100))
    if mla_peak is not None and float(mla_peak) > 200.0:
        criticals.append(f"mla_max_logit_peak={float(mla_peak):.2f} > 200")
    elif clip_rate is not None and clip_win_steps >= 10 and float(clip_rate) > 0.20:
        redlines.append(f"muon_clip_rate={float(clip_rate):.3f} > 0.20 (win={clip_win_steps} steps)")
    elif (mla_peak is not None and float(mla_peak) > 90.0) or (
        clip_rate is not None and float(clip_rate) > 0.10
    ):
        warnings.append(f"MLA 偏热 (peak={mla_peak}, clip_rate={clip_rate})")

    if criticals:
        status = "critical"
    elif redlines:
        status = "redline"
    elif warnings:
        status = "warn"
    else:
        status = "ok"
    return {
        "status": status,
        "warnings": warnings,
        "redlines": redlines,
        "criticals": criticals,
    }


def _check_mix_manifest_gate(derived_dir: Path | None, run: RunLogger) -> None:
    """若语料目录下存在 mix_manifest.json，强制校验 gate_passed is True 才允许开训。"""
    if derived_dir is None:
        return
    manifest_path = Path(derived_dir) / "mix_manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取语料门禁清单 {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("gate_passed") is not True:
        val = manifest.get("gate_passed") if isinstance(manifest, dict) else None
        raise ValueError(
            f"语料门禁未通过（mix_manifest.json 中 gate_passed={val!r}），拒绝开训: {manifest_path}"
        )
    run.log_line(f"[data] mix_manifest.json 门禁校验通过 (gate_passed=True): {manifest_path.name}")


def _merge_env_json(env_path: Path, extra: dict[str, Any]) -> None:
    """将启动期自检摘要（如 KDA 核信息）合并写入 env.json。"""
    if not env_path.is_file():
        return
    try:
        obj = json.loads(env_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(obj, dict):
        return
    obj.update(extra)
    env_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.no_grad()
def _eval_loop_bpb_at_depths(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    token_bytes: torch.Tensor,
    depths: tuple[int, ...],
) -> dict[int, float]:
    """轻量评估多个循环深度 R 下的 bpb（逐行前向防峰值显存膨胀，结束后恢复 train/eval 模式）。"""
    was_training = model.training
    out: dict[int, float] = {}
    try:
        for r in dict.fromkeys(int(d) for d in depths if int(d) >= 1):
            out[r] = evaluate_bpb(model, [(x, y)], token_bytes, loop_steps=r)
    finally:
        model.train(was_training)
    return out


def _assess_wddm_step(
    *,
    dt_s: float,
    tok_per_sec: float,
    eff_layers: int,
    vram_res_gib: float,
    norm_tps_window: deque[float],
    dt_per_layer_window: deque[float],
) -> dict[str, Any]:
    """按等效层数 P + C * R + D 归一化判定 WDDM 自身换页风险与外部桌面抢显存停顿。"""
    eff_l = max(1, int(eff_layers))
    norm_tps = float(tok_per_sec) * eff_l
    dt_per_layer = float(dt_s) / eff_l
    med_norm_tps = statistics.median(norm_tps_window) if len(norm_tps_window) >= 20 else None
    med_dt = (
        statistics.median(dt_per_layer_window) * eff_l
        if len(dt_per_layer_window) >= 20
        else None
    )
    vram_warn = vram_res_gib > 5.0
    paging_risk = (vram_res_gib > 5.5) or (
        med_norm_tps is not None
        and vram_res_gib > 5.2
        and norm_tps < 0.70 * med_norm_tps
    )
    ext_gpu_contention = (
        med_dt is not None
        and vram_res_gib <= 5.0
        and dt_s > max(30.0, 10.0 * med_dt)
    )
    return {
        "vram_warn": bool(vram_warn or paging_risk),
        "wddm_paging_risk": bool(paging_risk),
        "ext_gpu_contention": bool(ext_gpu_contention),
        "norm_tps": norm_tps,
        "dt_per_layer": dt_per_layer,
        "med_dt": med_dt,
    }


def _apply_micro_batch_override(cfg: Config, micro_batch_size: int | None) -> Config:
    """按 CLI --micro-batch-size 覆写微批大小并自动重算 grad_accum_steps。

    仅当 micro_batch_size >= 1 且 batch_tokens % (sequence_len * micro_batch_size) == 0 时放行，
    保持 batch_tokens / rows_per_batch / sequence_len 严格不变以匹配 checkpoint 执行等价白名单。
    """
    if micro_batch_size is None:
        return cfg
    mb = int(micro_batch_size)
    denom = cfg.model.sequence_len * mb
    if mb < 1 or cfg.train.batch_tokens % denom != 0:
        raise ValueError(
            f"--micro-batch-size={mb} 非法：必须 >= 1 且满足 "
            f"batch_tokens ({cfg.train.batch_tokens}) % "
            f"(sequence_len ({cfg.model.sequence_len}) * micro_batch_size) == 0"
        )
    new_accum = cfg.train.batch_tokens // denom
    return replace(
        cfg,
        train=replace(cfg.train, micro_batch_size=mb, grad_accum_steps=new_accum),
    )


def _apply_batch_tokens_override(cfg: Config, batch_tokens: int | None) -> Config:
    """按 CLI --batch-tokens 覆写全局批 token 数并重算 rows_per_batch / grad_accum_steps / num_steps。

    严格校验 batch_tokens > 0 且 batch_tokens % (sequence_len * micro_batch_size) == 0；
    若 total_tokens 不能被新 batch_tokens 整除，按 num_steps * batch_tokens 对齐 total_tokens
    以确保后续 --resume 读取 intent.json 时满足 config.py 整除约束。
    """
    if batch_tokens is None:
        return cfg
    if isinstance(batch_tokens, bool):
        raise ValueError(f"--batch-tokens={batch_tokens!r} 非法：必须为正整数")
    bt = int(batch_tokens)
    seq_len = int(cfg.model.sequence_len)
    mb = int(cfg.train.micro_batch_size)
    denom = seq_len * mb
    if bt <= 0 or denom <= 0 or bt % denom != 0:
        raise ValueError(
            f"--batch-tokens={bt} 非法：必须 > 0 且满足 "
            f"batch_tokens % (sequence_len ({seq_len}) * micro_batch_size ({mb})) == 0"
        )
    new_rows = bt // seq_len
    new_accum = new_rows // mb
    old_total = int(cfg.train.total_tokens)
    new_steps = max(1, old_total // bt)
    new_total = old_total if (old_total % bt == 0 and old_total >= bt) else new_steps * bt
    return replace(
        cfg,
        train=replace(
            cfg.train,
            batch_tokens=bt,
            rows_per_batch=new_rows,
            grad_accum_steps=new_accum,
            num_steps=new_steps,
            total_tokens=new_total,
        ),
    )


def _extract_tokens_seen(payload: dict, start_step: int, fallback_batch_tokens: int) -> int:
    """从检查点提取已训练物理 token 总数（优先显式 tokens_seen，回退 start_step * old_batch_tokens）。"""
    raw_ts = payload.get("tokens_seen")
    if isinstance(raw_ts, int) and not isinstance(raw_ts, bool) and raw_ts >= 0:
        return int(raw_ts)
    ds = payload.get("data_state")
    if isinstance(ds, dict):
        ds_ts = ds.get("tokens_seen")
        if isinstance(ds_ts, int) and not isinstance(ds_ts, bool) and ds_ts >= 0:
            return int(ds_ts)
    return max(0, int(start_step)) * max(1, int(fallback_batch_tokens))


def _compute_resume_step_plan(
    *,
    start_step: int,
    tokens_seen: int,
    old_batch_tokens: int,
    new_batch_tokens: int,
    target_total_tokens: int,
    cfg_num_steps: int,
) -> tuple[int, int]:
    """计算续训时的 (remaining_steps, resolved_total_steps)。

    当 batch_tokens 发生变化（例如多卡数切换 --resume --auto-align-batch）时，按物理剩余 token 数
    remaining_tokens = max(0, target_total_tokens - tokens_seen) 折算剩余步数，而非直接用
    total_tokens // new_batch_tokens 忽略旧批大小下已消耗的 token 预算。
    """
    if int(old_batch_tokens) == int(new_batch_tokens):
        resolved_total = int(cfg_num_steps)
        rem_steps = max(0, resolved_total - int(start_step))
        return rem_steps, resolved_total
    rem_tokens = max(0, int(target_total_tokens) - int(tokens_seen))
    if rem_tokens == 0:
        return 0, int(start_step)
    bt = max(1, int(new_batch_tokens))
    rem_steps = (rem_tokens + bt - 1) // bt
    return rem_steps, int(start_step) + rem_steps


def _build_lr_schedule(
    train_cfg: TrainConfig,
    *,
    start_step: int,
    plan_diffs: list[str],
    saved_num_steps: int | None = None,
) -> tuple[Callable[[int], float], int, str | None]:
    """构造 (lr_at, wsd_plateau_end, log_note)。

    - 无 plan_diffs：沿原曲线原坐标执行。
    - plan_diffs 非空（预算延长或跨卡数批变更续训）：
      - WSD：锚定总训练步数口径的退火步数 decay_steps（不塌缩为 0.1 * remaining_steps）；
        若 start_step >= warmup_steps 则绝不重跑预热（若已进入退火期且剩余步数 <= decay_steps，
        自检查点末步倍率 start_frac 平滑余弦退火至 final_lr_frac）。
      - linear / cosine：保持既有接管段平滑接入语义。
    """
    lr_sched_name = str(getattr(train_cfg, "lr_schedule", "linear")).lower()
    if not plan_diffs:
        def lr_at(step: int) -> float:
            return compute_lr_multiplier(step, train_cfg)

        wsd_plateau_end = wsd_decay_start_step(train_cfg) if lr_sched_name == "wsd" else -1
        return lr_at, wsd_plateau_end, None

    prev_num_steps = int(saved_num_steps) if saved_num_steps is not None else int(train_cfg.num_steps)
    snap_train = replace(train_cfg, num_steps=prev_num_steps)
    start_frac = compute_lr_multiplier(max(start_step - 1, 0), snap_train) if start_step > 0 else 0.0
    rem_steps = max(1, int(train_cfg.num_steps) - int(start_step))

    if lr_sched_name == "wsd":
        total_num_steps = int(train_cfg.num_steps)
        full_decay_start = wsd_decay_start_step(train_cfg)
        total_decay_steps = max(0, total_num_steps - full_decay_start)
        seg_warmup = (
            0
            if int(start_step) >= int(train_cfg.warmup_steps)
            else max(0, int(train_cfg.warmup_steps) - int(start_step))
        )

        # 已处于退火期且剩余步数不超过总退火长度：直接自 start_frac 单调余弦退火至 final_lr_frac
        if seg_warmup == 0 and start_frac < 1.0 - 1e-6 and rem_steps <= total_decay_steps:
            final_frac = float(train_cfg.final_lr_frac)

            def lr_at(step: int) -> float:
                rel = max(0, int(step) - int(start_step))
                if rel >= rem_steps - 1:
                    return final_frac
                t = (rel + 1) / float(rem_steps)
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
                return final_frac + (start_frac - final_frac) * cosine_decay

            note = (
                f"[lr] WSD 退火段接管：剩余 {rem_steps} 步（不重复预热），"
                f"起点倍率 {start_frac:.3f} -> {final_frac:.3f}"
            )
            return lr_at, int(start_step), note

        seg_decay_steps = min(total_decay_steps, max(0, rem_steps - seg_warmup))
        seg_train = replace(
            train_cfg,
            num_steps=rem_steps,
            warmup_steps=seg_warmup,
            wsd_decay_steps=seg_decay_steps,
        )
        wsd_plateau_end = int(start_step) + wsd_decay_start_step(seg_train)

        def lr_at(step: int) -> float:
            return compute_lr_multiplier(step - start_step, seg_train, start_frac=start_frac)

        note = (
            f"[lr] WSD 接管段：剩余 {rem_steps} 步，剩余预热 {seg_warmup} 步，"
            f"锚定总退火 {seg_decay_steps} 步（平台止于 step {wsd_plateau_end}），"
            f"起点倍率 {start_frac:.3f}"
        )
        return lr_at, wsd_plateau_end, note

    seg_train = replace(train_cfg, num_steps=rem_steps, warmup_steps=train_cfg.warmup_steps)

    def lr_at(step: int) -> float:
        return compute_lr_multiplier(step - start_step, seg_train, start_frac=start_frac)

    note = (
        f"[lr] 延长接管段：段长 {seg_train.num_steps} 步，"
        f"起点倍率 {start_frac:.3f}（自检查点末步连续接入）"
    )
    return lr_at, -1, note


VALID_CKPT_MODES: tuple[str, ...] = ("all", "kda", "deep3", "kda+deep3", "none")

# Plan A 训练期 Pareto 采样中 beta_hot 下界保护（防止 beta_hot=0.2 触发爆页 58s 尖峰）
PARETO_BETA_HOT_MIN: float = 0.5


def _pareto_beta_hot_bounds(beta_min: float, beta_max: float) -> tuple[float, float]:
    """返回训练期 Pareto 采样 beta_hot 安全上下界（下界强制 >= 0.5）。"""
    lo = max(PARETO_BETA_HOT_MIN, float(beta_min))
    hi = max(lo, float(beta_max))
    return lo, hi


@torch.no_grad()
def _reset_v4_dual_step_counters(raw_model: torch.nn.Module) -> None:
    """清零 v4 步内统计缓冲（纯 Pareto 步刷新日志探针后调用，确保阈值与 KKT 影子价仅由名义步更新）。"""
    reset_fn = getattr(raw_model, "reset_dual_step_counters", None)
    if callable(reset_fn):
        reset_fn()
        return
    for attr in (
        "_step_loop_depth_sum",
        "_step_loop_tok_cnt",
        "_step_loop_h_sum",
        "_step_loop_h_cnt",
        "_step_loop_dh_sum",
        "_step_loop_rel_sum",
        "_step_loop_dh_cnt",
        "_step_loop_z0_sum",
        "_step_loop_z0_sq_sum",
        "_step_loop_z0_cnt",
        "_step_loop_zr_sum",
        "_step_loop_zr_sq_sum",
        "_step_loop_zr_cnt",
        "_step_loop_x_sum",
        "_step_loop_z_sum",
        "_step_loop_z_sq_sum",
        "_step_loop_stat_cnt",
        "_step_loop_g_ce_sum",
        "_step_loop_gc_w_sum",
        "_step_loop_gc_num",
        "_step_loop_gc_den",
    ):
        buf = getattr(raw_model, attr, None)
        if torch.is_tensor(buf):
            buf.zero_()
    for sm in getattr(raw_model, "_slot_modules", ()):
        for attr in (
            "_step_k_step_sq_sum",
            "_step_k_step_cnt",
            "_step_slot_step_sq_sum",
            "_step_slot_step_cnt",
            "_step_k_sum",
            "_step_k_sq_sum",
            "_step_k_cnt",
            "_step_nonforced_cnt",
            "_step_nonforced_hard",
            "_step_page_nonforced_cnt",
            "_step_page_nonforced_hard",
            "_step_page_tok_cnt",
            "_step_fetch_cnt",
            "_step_fetch_hard",
            "_step_bw_slots_sum",
            "_step_bw_tok_cnt",
        ):
            buf = getattr(sm, attr, None)
            if torch.is_tensor(buf):
                buf.zero_()


def _plan_v4_microbatch_pareto(
    *,
    seed: int,
    step: int,
    mb_idx: int,
    total_mbs: int,
    pareto_beta_prob: float,
    pareto_start_step: int,
    pareto_beta_min: float,
    pareto_beta_max: float,
    adaptive_l2_on: bool,
    supports_beta_cold: bool,
    supports_beta_hot: bool,
    is_log_step: bool,
    need_health: bool,
    log_every: int,
    is_first_step: bool,
    step_had_nominal: bool,
) -> tuple[dict[str, Any], bool, bool]:
    """构造 v4 单微批的 Pareto 预算参数，返回 `(extra_kw, is_pareto, reset_dual_after)`。

    不变量：
    1. `beta_cold / beta_hot / beta_bw` 现为零训练几何/VOI 阈值，训练期一律保持名义 `1.0`，
       Pareto 采样仅对全网唯一学习型门控 `LoopGate` 随机采样 `beta_compute ∈ [pareto_beta_min, pareto_beta_max]`；
    2. 步内名义统计（`b_ctrl_loop`、KKT `lambda_loop`、因果 EMA 与 `tau_cold/hot/bw`）仅由名义微批（`beta_compute = 1.0`）更新；
    3. 当 `local_accum == 1`（或整步全部微批均命中 `is_pareto`）落在日志/健康步时：
       - 若允许保底名义微批（`pareto_beta_prob < 1.0` 且满足 `is_first_step / need_health` 或 `total_mbs > 1 / log_every > 1`），
         在末微批回落名义 `beta=1.0`；
       - 否则（如 `total_mbs == 1` 且 `log_every == 1`，或 `pareto_beta_prob >= 1.0`），仍执行 Pareto 采样但开启
         `record_stats=True` 并置 `reset_dual_after=True`，在步末 `post_step` 前清零步内统计，既刷新日志探针不卡滞，
         又不污染名义控制器。
    """
    _ = adaptive_l2_on
    pareto_rng = random.Random(
        (int(seed) ^ (int(step) * 1000003 + int(mb_idx) * 9176)) & 0xFFFFFFFF
    )
    is_pareto = (
        pareto_beta_prob > 0.0
        and step >= pareto_start_step
        and pareto_rng.random() < pareto_beta_prob
    )
    is_last_mb = (mb_idx == total_mbs - 1)
    can_force_nominal = (pareto_beta_prob < 1.0)
    need_nominal_for_probe = bool(
        is_first_step
        or need_health
        or (is_log_step and (total_mbs > 1 or log_every > 1))
    )
    if (
        is_pareto
        and can_force_nominal
        and is_last_mb
        and (not step_had_nominal)
        and need_nominal_for_probe
    ):
        is_pareto = False

    cold_key = "beta_cold" if supports_beta_cold else "beta_storage"
    if is_pareto:
        log_min = math.log(max(float(pareto_beta_min), 1e-6))
        log_max = math.log(max(float(pareto_beta_max), float(pareto_beta_min), 1e-6))
        b_comp = math.exp(pareto_rng.uniform(log_min, log_max))
        refresh_probe_only = bool(
            is_last_mb and (not step_had_nominal) and (is_log_step or need_health)
        )
        extra_kw: dict[str, Any] = {
            "beta_compute": b_comp,
            cold_key: 1.0,
            "beta_bw": 1.0,
            "record_stats": refresh_probe_only,
        }
        if supports_beta_hot:
            extra_kw["beta_hot"] = 1.0
        return extra_kw, True, refresh_probe_only

    extra_kw = {
        "beta_compute": 1.0,
        cold_key: 1.0,
        "beta_bw": 1.0,
        "record_stats": True,
    }
    if supports_beta_hot:
        extra_kw["beta_hot"] = 1.0
    return extra_kw, False, False


@torch.no_grad()
def _compute_grad_norm(parameters) -> torch.Tensor:
    """仅计算梯度 L2 范数（复用 torch.nn.utils.get_total_norm，不原地改写 p.grad）。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.nn.utils.get_total_norm(
        grads, norm_type=2.0, error_if_nonfinite=False, foreach=None,
    )


def _apply_grad_checkpoint_override(cfg: Config, grad_checkpoint: bool | None) -> Config:
    """按 CLI --grad-checkpoint / --no-grad-checkpoint 覆写 model.loop_omni*(.grad_checkpoint)。

    缺省 None 不改动配置；显式传值时与 checkpoint.py `_EXEC_EQUIV_FIELDS` 协同放行续训切换。
    """
    if grad_checkpoint is None:
        return cfg
    if cfg.model.arch == "loop_omni_v4":
        v4_dict = getattr(cfg.model, "loop_omni_v4", None)
        if isinstance(v4_dict, dict):
            updated_v4 = {**v4_dict, "grad_checkpoint": bool(grad_checkpoint)}
            if not grad_checkpoint:
                updated_v4["ckpt_mode"] = "none"
            return replace(
                cfg,
                model=replace(
                    cfg.model,
                    loop_omni_v4=updated_v4,
                ),
            )
    if cfg.model.arch == "loop_omni_v3":
        v3_dict = getattr(cfg.model, "loop_omni_v3", None)
        if isinstance(v3_dict, dict):
            return replace(
                cfg,
                model=replace(
                    cfg.model,
                    loop_omni_v3={**v3_dict, "grad_checkpoint": bool(grad_checkpoint)},
                ),
            )
        if cfg.model.loop_omni is not None:
            return replace(
                cfg,
                model=replace(
                    cfg.model,
                    loop_omni={**cfg.model.loop_omni, "grad_checkpoint": bool(grad_checkpoint)},
                ),
            )
    if cfg.model.arch != "loop_omni" or cfg.model.loop_omni is None:
        raise ValueError("--grad-checkpoint / --no-grad-checkpoint 仅适用于 arch=loop_omni* 模型")
    return replace(
        cfg,
        model=replace(
            cfg.model,
            loop_omni={**cfg.model.loop_omni, "grad_checkpoint": bool(grad_checkpoint)},
        ),
    )


def _resolve_ckpt_mode(
    cfg: Config,
    grad_checkpoint: bool | None,
    ckpt_mode: str | None,
) -> tuple[Config, str | None]:
    """校验并合并 --grad-checkpoint 与 --ckpt-mode，不向 config.loop_omni 写入未声明键。"""
    if ckpt_mode is None:
        return _apply_grad_checkpoint_override(cfg, grad_checkpoint), None
    mode = str(ckpt_mode)
    allowed_modes = VALID_CKPT_MODES
    if mode not in allowed_modes:
        raise ValueError(
            f"--ckpt-mode={mode!r} 非法：仅支持 {', '.join(allowed_modes)}"
        )
    has_loop_dict = (
        (cfg.model.arch == "loop_omni" and cfg.model.loop_omni is not None)
        or (
            cfg.model.arch == "loop_omni_v3"
            and (
                getattr(cfg.model, "loop_omni_v3", None) is not None
                or cfg.model.loop_omni is not None
            )
        )
        or (
            cfg.model.arch == "loop_omni_v4"
            and getattr(cfg.model, "loop_omni_v4", None) is not None
        )
    )
    if not has_loop_dict:
        raise ValueError("--ckpt-mode 仅适用于 arch=loop_omni* 模型")
    mode_enables_ckpt = (mode != "none")
    if grad_checkpoint is not None and bool(grad_checkpoint) != mode_enables_ckpt:
        raise ValueError(
            f"--ckpt-mode={mode} 与 --{'grad-checkpoint' if grad_checkpoint else 'no-grad-checkpoint'} 冲突"
        )
    updated = _apply_grad_checkpoint_override(cfg, mode_enables_ckpt)
    if cfg.model.arch == "loop_omni_v4" and isinstance(updated.model.loop_omni_v4, dict):
        updated = replace(
            updated,
            model=replace(
                updated.model,
                loop_omni_v4={**updated.model.loop_omni_v4, "ckpt_mode": mode},
            ),
        )
    return updated, mode


class _CudaGraphMicroStep:
    """Windows WDDM 安全的单 micro-step torch.cuda.CUDAGraph 捕获与复放管理器。

    设计要点：
    - 前 `warmup_steps`（默认 2）个训练步在专用侧流 `capture_stream` 上 eager 执行，确保全部
      NVRTC .cubin 编译、cuBLAS/cuDNN workspace、p.grad 与优化器状态在同流上完全就位；
    - 配合 `optimizer.zero_grad(set_to_none=False)` 固定所有活跃 `p.grad` 地址与共享 `loss_acc`
      地址，捕获单次 `forward + (loss / accum).backward() + loss_acc.add_(loss.detach())`；
    - 使用 `capture_error_mode="thread_local"` 避免后台 `AsyncCudaPrefetcher` 线程在独立
      `copy_stream` 上执行异步 H2D 时误触全局捕获冲突；
    - 多微步 `grad_accum` 逐微步 `static_x/y.copy_(..., non_blocking=True); graph.replay()`，
      累加 `p.grad`、`loss_acc`、MLA `_max_logit` 与 MoE `_step_counts/_window_counts` 与 eager
      严格等价，且单次 replay 耗时极短（<< 0.5s），绝不触碰 WDDM 2s TDR；
    - CPU / `--no-cuda-graph` / FP8 / 非目标 shape / 捕获异常时自动无缝回退 eager。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        target_shape: tuple[int, int],
        accum: int,
        enabled: bool,
        run: RunLogger | None = None,
        warmup_steps: int = 2,
        max_graph_loop_steps: int | None = 8,
    ):
        self.model = model
        self.device = device
        self.target_shape = (int(target_shape[0]), int(target_shape[1]))
        self.accum = int(accum)
        self.enabled = bool(enabled and device.type == "cuda" and torch.cuda.is_available())
        self.run = run
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_graph_loop_steps = (
            int(max_graph_loop_steps) if max_graph_loop_steps is not None else None
        )
        self.capture_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if self.enabled else None
        )
        self._supports_mem_pool = bool(
            self.enabled
            and hasattr(torch.cuda, "MemPool")
            and hasattr(torch.cuda, "use_mem_pool")
        )
        self.pool: Any = None
        self.graphs: dict[int | None, torch.cuda.CUDAGraph] = {}
        self.static_x: torch.Tensor | None = None
        self.static_y: torch.Tensor | None = None
        self._loss_acc_ptr: int | None = None
        self._warmed_up = False
        self._capture_count = 0
        self._logged_loop_steps: set[int | None] = set()
        self.failed = False
        try:
            self._supports_grad_scale = "grad_scale" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            self._supports_grad_scale = False
        self._micro_grad_scale = 1.0 / float(self.accum)

    @property
    def is_captured(self) -> bool:
        return bool(self.graphs)

    @property
    def zero_grad_set_to_none(self) -> bool:
        # 启用且未失败时固定 p.grad 地址（set_to_none=False）供 CUDAGraph 原地累加梯度
        return not (self.enabled and not self.failed)

    def _run_eager(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_acc: torch.Tensor,
        *,
        loop_steps: int | None = None,
    ) -> None:
        if self._supports_grad_scale:
            if loop_steps is not None:
                _, loss = self.model(x, y, loop_steps=loop_steps, grad_scale=self._micro_grad_scale)
            else:
                _, loss = self.model(x, y, grad_scale=self._micro_grad_scale)
            loss.backward()
        else:
            if loop_steps is not None:
                _, loss = self.model(x, y, loop_steps=loop_steps)
            else:
                _, loss = self.model(x, y)
            (loss / self.accum).backward()
        loss_acc.add_(loss.detach())
        del loss

    def _compact_active_grads(self) -> None:
        """紧缩活跃参数的 p.grad，清除 eager warmup 期间与激活块交错造成的段碎片。

        仅在每步首个微批（p.grad 刚清零）捕获前调用；严格保持休眠参数 p.grad is None 不变。
        """
        active_ps = [p for p in self.model.parameters() if p.grad is not None]
        if not active_ps:
            return
        for p in active_ps:
            p.grad = None
        gc.collect()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        for p in active_ps:
            p.grad = torch.zeros_like(p)

    def run_micro_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_acc: torch.Tensor,
        *,
        step_index: int,
        mb_index: int = 0,
        loop_steps: int | None = None,
    ) -> None:
        shape_ok = (tuple(x.shape) == self.target_shape and tuple(y.shape) == self.target_shape)
        graph_allowed = not (
            loop_steps is not None
            and self.max_graph_loop_steps is not None
            and loop_steps > self.max_graph_loop_steps
        )
        # 深尾 (loop_steps > max_graph_loop_steps) 复用已捕获图共享 MemPool 跑完整 eager，避免默认池双份激活显存
        if (
            not graph_allowed
            and self.enabled
            and not self.failed
            and shape_ok
            and bool(self.graphs)
            and self.pool is not None
            and self.capture_stream is not None
        ):
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            x.record_stream(self.capture_stream)
            y.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream), torch.cuda.use_mem_pool(self.pool):
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            cur.wait_stream(self.capture_stream)
            return
        if not self.enabled or self.failed or not shape_ok or not graph_allowed:
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        graph = self.graphs.get(loop_steps)
        if graph is not None:
            if loss_acc.data_ptr() != self._loss_acc_ptr:
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
                return
            assert self.static_x is not None and self.static_y is not None
            self.static_x.copy_(x, non_blocking=True)
            self.static_y.copy_(y, non_blocking=True)
            graph.replay()
            return

        assert self.capture_stream is not None
        if not self._warmed_up and step_index < self.warmup_steps:
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            x.record_stream(self.capture_stream)
            y.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream):
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            cur.wait_stream(self.capture_stream)
            return

        self._warmed_up = True
        # 仅在步首微批（p.grad 为全零）执行捕获，防止中途覆盖已累加梯度
        if mb_index != 0:
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        # 致命内存红线：仅在首次捕获任何图前执行一次梯度紧缩、静态张量与共享 MemPool 创建；
        # 后续遇到新 loop_steps 绝不再调用 _compact_active_grads()，防止旧图内 p.grad 地址失效。
        if not self.graphs:
            self._compact_active_grads()
            self.static_x = x.detach().clone()
            self.static_y = y.detach().clone()
            self._loss_acc_ptr = int(loss_acc.data_ptr())
            self.pool = torch.cuda.MemPool() if self._supports_mem_pool else None
            gc.collect()
        else:
            if loss_acc.data_ptr() != self._loss_acc_ptr:
                self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
                return
            assert self.static_x is not None and self.static_y is not None
            self.static_x.copy_(x, non_blocking=True)
            self.static_y.copy_(y, non_blocking=True)

        graph = torch.cuda.CUDAGraph()
        try:
            graph_kwargs: dict[str, Any] = {
                "stream": self.capture_stream,
                "capture_error_mode": "thread_local",
            }
            if self.pool is not None:
                graph_kwargs["pool"] = self.pool
            with torch.cuda.graph(graph, **graph_kwargs):
                if self._supports_grad_scale:
                    if loop_steps is not None:
                        _, g_loss = self.model(
                            self.static_x, self.static_y,
                            loop_steps=loop_steps, grad_scale=self._micro_grad_scale,
                        )
                    else:
                        _, g_loss = self.model(
                            self.static_x, self.static_y, grad_scale=self._micro_grad_scale,
                        )
                    g_loss.backward()
                else:
                    if loop_steps is not None:
                        _, g_loss = self.model(self.static_x, self.static_y, loop_steps=loop_steps)
                    else:
                        _, g_loss = self.model(self.static_x, self.static_y)
                    (g_loss / self.accum).backward()
                loss_acc.add_(g_loss.detach())
                del g_loss
            self.graphs[loop_steps] = graph
            self._capture_count += 1
            if self.run is not None and loop_steps not in self._logged_loop_steps:
                self._logged_loop_steps.add(loop_steps)
                loop_tag = f" loop_steps={loop_steps}" if loop_steps is not None else ""
                self.run.log_line(
                    f"[cuda-graph] 已捕获训练微步图{loop_tag} shape={self.target_shape} accum={self.accum}"
                )
        except Exception as exc:
            self.failed = True
            self.pause()
            if self.run is not None:
                self.run.log_line(f"[cuda-graph] 捕获失败，自动回退 eager：{exc!r}")
            try:
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            except Exception:
                pass
            # 捕获失败时原微批未实际执行计算，立即走 eager 补跑保证零丢批
            self._run_eager(x, y, loss_acc, loop_steps=loop_steps)
            return

        # 捕获本身仅录制不执行：立即复放完成当前微批
        graph.replay()

    def run_optimizer_and_post_step(
        self,
        optimizer,
        post_step_fn=None,
        *,
        grad_scale: torch.Tensor | float | None = None,
    ) -> None:
        """在图就绪时于同流共享 MemPool 内执行 optimizer.step() + post_step()，避免默认池双份峰值。"""
        def _do_step() -> None:
            if grad_scale is not None:
                optimizer.step(grad_scale=grad_scale)
            else:
                optimizer.step()
            if post_step_fn is not None:
                post_step_fn()

        if bool(self.graphs) and self.pool is not None and self.capture_stream is not None:
            cur = torch.cuda.current_stream(self.device)
            self.capture_stream.wait_stream(cur)
            if isinstance(grad_scale, torch.Tensor) and grad_scale.is_cuda:
                grad_scale.record_stream(self.capture_stream)
            with torch.cuda.stream(self.capture_stream), torch.cuda.use_mem_pool(self.pool):
                _do_step()
            cur.wait_stream(self.capture_stream)
            return
        _do_step()

    def pause(self) -> None:
        """在评估/健康探针/采样前临时释放图私有显存池（保留预热态，下步首微批即时重捕）。"""
        had_graph = bool(self.graphs) or self.pool is not None
        for g in self.graphs.values():
            try:
                g.reset()
            except Exception:
                pass
        self.graphs.clear()
        self.pool = None
        self.static_x = None
        self.static_y = None
        self._loss_acc_ptr = None
        if had_graph and self.device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def close(self) -> None:
        """释放已捕获图及其私有显存池（幂等）。"""
        self.pause()
        self.capture_stream = None


_build_geometric_loop_probs = build_geometric_loop_probs


class _NoopRunLogger:
    """DDP 非主进程（rank != 0）使用的空日志记录器，防止多进程并发写日志/指标文件冲突。"""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)

    def stop_requested(self) -> bool:
        return False

    def clear_stale_stop_flag(self, since: float) -> None:
        _ = since

    def write_intent(self, intent: dict) -> None:
        _ = intent

    def write_job_info(self) -> None:
        pass

    def log_line(self, msg: str) -> None:
        _ = msg

    def write_config_snapshot(self, cfg_dict: dict) -> None:
        _ = cfg_dict

    def write_env_info(self, device, compute_dtype) -> None:
        _ = (device, compute_dtype)

    def log_metrics(self, record: dict) -> None:
        _ = record

    def close(self) -> None:
        pass


def _get_loop_cfg(cfg: Config) -> dict[str, Any]:
    """统一读取 loop_omni_v4 / loop_omni_v3 / loop_omni 子配置字典。"""
    v4_cfg = getattr(cfg.model, "loop_omni_v4", None)
    if isinstance(v4_cfg, dict):
        return v4_cfg
    v3_cfg = getattr(cfg.model, "loop_omni_v3", None)
    if isinstance(v3_cfg, dict):
        return v3_cfg
    if isinstance(cfg.model.loop_omni, dict):
        return cfg.model.loop_omni
    return {}


def _is_loop_omni_v4_model(raw_model: torch.nn.Module) -> bool:
    """判断模型实例是否为 LoopOmniV4Model（不强制在 GPT 路径导入 loop_omni_v4）。"""
    if getattr(raw_model, "_is_loop_omni_v4", False):
        return True
    try:
        from .loop_omni_v4 import LoopOmniV4Model
        return isinstance(raw_model, LoopOmniV4Model)
    except ImportError:
        return False


def _build_model_for_cfg(model_cfg, compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """按 arch 分派模型构建：loop_omni_v3/v4 走对应工厂；gpt/loop_omni 复用 build_model（兼容测试桩）。"""
    arch = getattr(model_cfg, "arch", "gpt")
    if arch == "loop_omni_v4":
        from . import loop_omni_v4 as _v4_mod
        factory = getattr(_v4_mod, "build_loop_omni_v4_model", None)
        if callable(factory):
            return factory(model_cfg, compute_dtype=compute_dtype)
        cls = getattr(_v4_mod, "LoopOmniV4Model")
        return cls(model_cfg, compute_dtype=compute_dtype)
    if arch == "loop_omni_v3":
        from .legacy import loop_omni_v3 as _v3_mod
        factory = getattr(_v3_mod, "build_loop_omni_v3_model", None)
        if callable(factory):
            return factory(model_cfg, compute_dtype=compute_dtype)
        cls = getattr(_v3_mod, "LoopOmniV3Model")
        return cls(model_cfg, compute_dtype=compute_dtype)
    return build_model(model_cfg, compute_dtype=compute_dtype)


def _to_python_probe_value(val: Any) -> Any:
    if torch.is_tensor(val):
        t = val.detach()
        if t.numel() == 1:
            v = float(t.item())
            return round(v, 6) if math.isfinite(v) else v
        return [round(float(x), 6) if math.isfinite(float(x)) else float(x) for x in t.reshape(-1).tolist()]
    if isinstance(val, dict):
        return {str(k): _to_python_probe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_python_probe_value(v) for v in val]
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return int(val)
    if isinstance(val, float):
        return round(val, 6) if math.isfinite(val) else val
    return val


_CORE_ACTIVE_RATE_MOD_KEYS = (
    "core_active_rate_text",
    "core_active_rate_vis",
    "core_active_rate_aud",
)

_LOOP_DEPTH_MEAN_MOD_KEYS = (
    "loop_depth_mean_text",
    "loop_depth_mean_vis",
    "loop_depth_mean_aud",
)

_COUNT_PROBE_KEYS = frozenset({
    "slot_overflow_count",
    "mm_skip_count",
    "mm_active_count",
})


@contextlib.contextmanager
def _preserve_v3_probes(raw_model: torch.nn.Module):
    """在 eval / sample 期间保存并还原训练期 v3 探针，防止单卡评估覆盖形状导致 DDP 死锁。"""
    has_lp = hasattr(raw_model, "last_probes")
    prev_lp = getattr(raw_model, "last_probes", None)
    if isinstance(prev_lp, dict):
        snap_lp: Any = {
            k: (v.detach().clone() if torch.is_tensor(v) else v)
            for k, v in prev_lp.items()
        }
    else:
        snap_lp = prev_lp
    c_num = getattr(raw_model, "_last_core_active_num", None)
    c_den = getattr(raw_model, "_last_core_active_den", None)
    snap_num = c_num.detach().clone() if torch.is_tensor(c_num) else None
    snap_den = c_den.detach().clone() if torch.is_tensor(c_den) else None
    l_num = getattr(raw_model, "_last_loop_depth_num", None)
    l_den = getattr(raw_model, "_last_loop_depth_den", None)
    snap_l_num = l_num.detach().clone() if torch.is_tensor(l_num) else None
    snap_l_den = l_den.detach().clone() if torch.is_tensor(l_den) else None
    try:
        yield
    finally:
        if has_lp:
            raw_model.last_probes = snap_lp
        if snap_num is not None and torch.is_tensor(c_num):
            c_num.copy_(snap_num)
        if snap_den is not None and torch.is_tensor(c_den):
            c_den.copy_(snap_den)
        if snap_l_num is not None and torch.is_tensor(l_num):
            l_num.copy_(snap_l_num)
        if snap_l_den is not None and torch.is_tensor(l_den):
            l_den.copy_(snap_l_den)


def _all_reduce_sum_tensor(t: torch.Tensor, dist_ctx: DistContext) -> torch.Tensor:
    if torch.distributed.get_backend() == "nccl" and not t.is_cuda and torch.cuda.is_available():
        t_dev = t.to(dist_ctx.device)
        torch.distributed.all_reduce(t_dev, op=torch.distributed.ReduceOp.SUM)
        return t_dev.to(t.device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return t


def _all_reduce_min_int64(val: int, dist_ctx: DistContext) -> int:
    backend = torch.distributed.get_backend()
    dev = dist_ctx.device if (backend == "nccl" and torch.cuda.is_available()) else torch.device("cpu")
    t = torch.tensor([int(val)], dtype=torch.int64, device=dev)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
    return int(t.item())


@torch.no_grad()
def _extract_v3_probes(raw_model: torch.nn.Module, dist_ctx: DistContext) -> dict[str, Any]:
    """收集 LoopOmniV3Model.last_probes（仅在 log/eval 步转换标量，零常驻同步开销）。

    DDP 下对 `core_active_rate_{text,vis,aud}` 与 `loop_depth_mean_{text,vis,aud}`
    禁止直接均值归约 `-1.0` 缺失哨兵：优先使用模型记录的 `(num, den)` 做精确全局 token 加权归约；
    若缺失缓冲则回退有效卡掩码归约。
    """
    raw = getattr(raw_model, "last_probes", None)
    has_raw = isinstance(raw, dict) and bool(raw)
    if dist_ctx.distributed:
        if _all_reduce_min_int64(1 if has_raw else 0, dist_ctx) == 0:
            return {}
    elif not has_raw:
        return {}
    assert isinstance(raw, dict)

    global_mod_rates: dict[str, float] = {}
    if dist_ctx.distributed:
        c_num = getattr(raw_model, "_last_core_active_num", None)
        c_den = getattr(raw_model, "_last_core_active_den", None)
        if torch.is_tensor(c_num) and torch.is_tensor(c_den) and c_num.numel() == 3 and c_den.numel() == 3:
            packed = torch.cat([c_num.detach().float().reshape(3), c_den.detach().float().reshape(3)], dim=0)
            packed = _all_reduce_sum_tensor(packed, dist_ctx)
            g_num, g_den = packed[:3], packed[3:]
            for idx_m, m_key in enumerate(_CORE_ACTIVE_RATE_MOD_KEYS):
                d_val = float(g_den[idx_m].item())
                if d_val > 0.0:
                    r_val = float(g_num[idx_m].item()) / d_val
                    global_mod_rates[m_key] = round(r_val, 6) if math.isfinite(r_val) else r_val
                else:
                    global_mod_rates[m_key] = -1.0
        l_num = getattr(raw_model, "_last_loop_depth_num", None)
        l_den = getattr(raw_model, "_last_loop_depth_den", None)
        if torch.is_tensor(l_num) and torch.is_tensor(l_den) and l_num.numel() == 3 and l_den.numel() == 3:
            packed_l = torch.cat([l_num.detach().float().reshape(3), l_den.detach().float().reshape(3)], dim=0)
            packed_l = _all_reduce_sum_tensor(packed_l, dist_ctx)
            g_lnum, g_lden = packed_l[:3], packed_l[3:]
            for idx_m, m_key in enumerate(_LOOP_DEPTH_MEAN_MOD_KEYS):
                d_val = float(g_lden[idx_m].item())
                if d_val > 0.0:
                    r_val = float(g_lnum[idx_m].item()) / d_val
                    global_mod_rates[m_key] = round(r_val, 6) if math.isfinite(r_val) else r_val
                else:
                    global_mod_rates[m_key] = -1.0

    out: dict[str, Any] = {}
    for raw_key in sorted(raw.keys(), key=str):
        v = raw[raw_key]
        key = str(raw_key)
        if key in global_mod_rates:
            out[key] = global_mod_rates[key]
            continue
        if torch.is_tensor(v):
            t = v.detach().float().clone()
            if dist_ctx.distributed and t.numel() > 0:
                if key in _CORE_ACTIVE_RATE_MOD_KEYS or key in _LOOP_DEPTH_MEAN_MOD_KEYS:
                    valid = (t >= 0.0).float()
                    v_sum = torch.where(t >= 0.0, t, torch.zeros_like(t))
                    packed = torch.stack([v_sum.reshape(()), valid.reshape(())])
                    packed = _all_reduce_sum_tensor(packed, dist_ctx)
                    t = torch.where(
                        packed[1] > 0.0,
                        packed[0] / packed[1].clamp_min(1.0),
                        t.new_full((), -1.0),
                    )
                else:
                    if t.numel() > 1:
                        t = t.reshape(-1)
                        min_len = _all_reduce_min_int64(int(t.numel()), dist_ctx)
                        if min_len <= 0:
                            out[key] = []
                            continue
                        t = t[:min_len].contiguous()
                    if "max" in key and "min" not in key:
                        if torch.distributed.get_backend() == "nccl" and not t.is_cuda and torch.cuda.is_available():
                            t_dev = t.to(dist_ctx.device)
                            torch.distributed.all_reduce(t_dev, op=torch.distributed.ReduceOp.MAX)
                            t = t_dev.to(t.device)
                        else:
                            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
                    elif "min" in key and "max" not in key:
                        if torch.distributed.get_backend() == "nccl" and not t.is_cuda and torch.cuda.is_available():
                            t_dev = t.to(dist_ctx.device)
                            torch.distributed.all_reduce(t_dev, op=torch.distributed.ReduceOp.MIN)
                            t = t_dev.to(t.device)
                        else:
                            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN)
                    elif key in _COUNT_PROBE_KEYS or key.endswith("_count"):
                        reduce_sum_tensor(t)
                    else:
                        reduce_mean_tensor(t)
            out[key] = _to_python_probe_value(t)
        else:
            out[key] = _to_python_probe_value(v)
    return out


def evaluate_v3_health_probe(
    probes: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    v3_cfg: dict[str, Any],
    loss_val: float,
    grad_norm_val: float,
) -> dict[str, Any]:
    """按 Loop-Omni v0.3.0 §5.3 九项生死探针判定健康状态。"""
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    if not math.isfinite(loss_val):
        criticals.append(f"loss={loss_val} (NaN/Inf)")
    if not math.isfinite(grad_norm_val):
        criticals.append(f"grad_norm={grad_norm_val} (NaN/Inf)")

    if probes.get("raw_leak_check_passed") is False:
        criticals.append(
            f"G=16 vs G=1 原文表因果泄漏检验失败 (max_diff={probes.get('raw_leak_check_max_diff')})"
        )

    kda_s_norm = probes.get("kda_state_norm_max")
    if isinstance(kda_s_norm, (int, float)):
        if not math.isfinite(float(kda_s_norm)) or float(kda_s_norm) > 1e4:
            criticals.append(f"kda_state_norm_max={kda_s_norm} 异常爆炸")

    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    sat_frac = probes.get("slot_gate_tanh_saturation_frac")
    if isinstance(sat_frac, (int, float)) and not in_warmup:
        if float(sat_frac) > 0.90:
            redlines.append(f"slot_gate_tanh_saturation_frac={float(sat_frac):.3f} > 0.90")
        elif float(sat_frac) > 0.70:
            warnings.append(f"slot_gate_tanh_saturation_frac={float(sat_frac):.3f} > 0.70")

    loop_sat_frac = probes.get("loop_gate_tanh_saturation_frac")
    if isinstance(loop_sat_frac, (int, float)) and not in_warmup:
        if float(loop_sat_frac) > 0.90:
            redlines.append(f"loop_gate_tanh_saturation_frac={float(loop_sat_frac):.3f} > 0.90")
        elif float(loop_sat_frac) > 0.70:
            warnings.append(f"loop_gate_tanh_saturation_frac={float(loop_sat_frac):.3f} > 0.70")

    ovf_cnt = probes.get("slot_overflow_count")
    if isinstance(ovf_cnt, (int, float)) and math.isfinite(float(ovf_cnt)) and float(ovf_cnt) > 0:
        warnings.append(f"slot_overflow_count={max(1, int(round(float(ovf_cnt))))} > 0")

    if not in_warmup and v3_cfg.get("enable_core_skip", False):
        if "loop_depth_mean_vis" in probes or "loop_depth_mean_aud" in probes:
            min_d = float(v3_cfg.get("loop_min_mod_depth", 0.15))
            vis_d = probes.get("loop_depth_mean_vis")
            aud_d = probes.get("loop_depth_mean_aud")
            if isinstance(vis_d, (int, float)) and float(vis_d) >= 0.0 and float(vis_d) < 0.5 * min_d:
                warnings.append(f"loop_depth_mean_vis={float(vis_d):.3f} < 0.5*floor({min_d:.2f})")
            if isinstance(aud_d, (int, float)) and float(aud_d) >= 0.0 and float(aud_d) < 0.5 * min_d:
                warnings.append(f"loop_depth_mean_aud={float(aud_d):.3f} < 0.5*floor({min_d:.2f})")
        else:
            min_vis = float(v3_cfg.get("core_min_vis_rate", 0.15))
            min_aud = float(v3_cfg.get("core_min_aud_rate", 0.15))
            vis_r = probes.get("core_active_rate_vis")
            aud_r = probes.get("core_active_rate_aud")
            if isinstance(vis_r, (int, float)) and float(vis_r) >= 0.0 and float(vis_r) < 0.5 * min_vis:
                warnings.append(f"core_active_rate_vis={float(vis_r):.3f} < 0.5*floor({min_vis:.2f})")
            if isinstance(aud_r, (int, float)) and float(aud_r) >= 0.0 and float(aud_r) < 0.5 * min_aud:
                warnings.append(f"core_active_rate_aud={float(aud_r):.3f} < 0.5*floor({min_aud:.2f})")

    if criticals:
        status = "critical"
    elif redlines:
        status = "redline"
    elif warnings:
        status = "warn"
    else:
        status = "ok"
    return {"status": status, "warnings": warnings, "redlines": redlines, "criticals": criticals}


def _format_v4_probe_summary(probes: dict[str, Any]) -> str:
    """格式化 Loop-Omni v0.4.0 紧凑单行探针摘要（兼容新旧探针键，缺失回退 '-'）。"""
    depth = probes.get("depth_mean", probes.get("loop_depth_mean", "-"))
    slot = probes.get("slot_rate", "-")
    s_min = probes.get("slot_min_head_rate", "-")
    s_max = probes.get("slot_max_head_rate", "-")
    page = probes.get("page_rate", "-")
    aps = probes.get("avg_page_slots", "-")
    hot = probes.get("hot_pages_per_tok", "-")
    fetch = probes.get("fetch_rate", "-")
    bw = probes.get("bw_slots_per_tok", "-")
    tau_c = probes.get("tau_cold", "-")
    tau_h = probes.get("tau_hot", "-")
    tau_b = probes.get("tau_bw", "-")
    b_l = probes.get("b_ctrl_loop", probes.get("b_loop", "-"))
    alpha_l = probes.get("alpha_loop", "-")
    lam_l = probes.get("lambda_loop_kkt", probes.get("lambda_loop", "-"))
    w_beta_l = probes.get("w_beta_loop", "-")
    return (
        f"depth={depth} "
        f"slot={slot}({s_min}/{s_max}) "
        f"page={page}(s={aps}) "
        f"hot={hot} "
        f"fetch={fetch}(bw={bw}) "
        f"tau(c/h/b)={tau_c}/{tau_h}/{tau_b} "
        f"b_l={b_l} "
        f"alpha_l={alpha_l} "
        f"lam_l={lam_l} "
        f"w_beta_l={w_beta_l}"
    )


def evaluate_v4_health_probe(
    probes: dict[str, Any],
    *,
    step_done: int,
    warmup_steps: int,
    v4_cfg: dict[str, Any],
    loss_val: float,
    grad_norm_val: float,
) -> dict[str, Any]:
    """按 Loop-Omni v0.4.0 生死监控探针判定健康状态（兼容新全几何探针与旧键缺失）。"""
    _ = v4_cfg
    warnings: list[str] = []
    redlines: list[str] = []
    criticals: list[str] = []

    if not math.isfinite(loss_val):
        criticals.append(f"loss={loss_val} (NaN/Inf)")
    if not math.isfinite(grad_norm_val):
        criticals.append(f"grad_norm={grad_norm_val} (NaN/Inf)")

    if "raw_leak_check_passed" in probes and probes.get("raw_leak_check_passed") is False:
        criticals.append(
            f"原文表因果泄漏检验失败 (max_diff={probes.get('raw_leak_check_max_diff')})"
        )

    kda_s_norm = probes.get("kda_state_norm_max")
    if isinstance(kda_s_norm, (int, float)) and not isinstance(kda_s_norm, bool):
        if not math.isfinite(float(kda_s_norm)) or float(kda_s_norm) > 1e4:
            criticals.append(f"kda_state_norm_max={kda_s_norm} 异常爆炸")

    for scalar_key in (
        "kda_beta_e_max",
        "depth_mean",
        "slot_rate", "slot_min_head_rate", "slot_max_head_rate",
        "page_rate", "avg_page_slots", "hot_pages_per_tok",
        "fetch_rate", "bw_slots_per_tok",
        "tau_cold", "tau_hot", "tau_bw",
        "b_ctrl_loop", "b_loop", "alpha_loop", "loop_w_depth", "loop_b_r0",
        "lambda_loop", "lambda_loop_kkt",
        "w_beta_loop",
        # 向后兼容旧版探针键（缺失时不误报）
        "lambda_slot", "lambda_page", "lambda_bw",
        "lambda_loop_eff", "lambda_slot_eff", "lambda_page_eff", "lambda_bw_eff",
        "w_beta_slot", "w_beta_page", "w_beta_bw",
    ):
        v = probes.get(scalar_key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
            criticals.append(f"{scalar_key}={v} (NaN/Inf)")

    in_warmup = warmup_steps > 0 and step_done <= warmup_steps
    for sat_key in (
        "loop_gate_tanh_saturation_frac",
        "slot_gate_tanh_saturation_frac",
        "page_gate_tanh_saturation_frac",
        "fetch_gate_tanh_saturation_frac",
    ):
        sat_val = probes.get(sat_key)
        if isinstance(sat_val, (int, float)) and not isinstance(sat_val, bool):
            if not math.isfinite(float(sat_val)):
                criticals.append(f"{sat_key}={sat_val} (NaN/Inf)")
            elif not in_warmup:
                if float(sat_val) > 0.90:
                    redlines.append(f"{sat_key}={float(sat_val):.3f} > 0.90")
                elif float(sat_val) > 0.70:
                    warnings.append(f"{sat_key}={float(sat_val):.3f} > 0.70")

    if criticals:
        status = "critical"
    elif redlines:
        status = "redline"
    elif warnings:
        status = "warn"
    else:
        status = "ok"
    return {"status": status, "warnings": warnings, "redlines": redlines, "criticals": criticals}


def _open_mm_v3_streams(
    cfg: Config,
    root: Path,
    device: torch.device,
    dist_ctx: DistContext,
    run: Any,
) -> tuple[Any, Any, dict[str, Any]]:
    """加载 v0.3.0 多模态二进制数据流（train 走 MMBatchPrefetcher；val 走无线程 MMShardedDataset）。"""
    from .mm_dataloader import MMBatchPrefetcher, MMShardedDataset

    corpus_path = Path(cfg.data.corpus)
    if not corpus_path.is_absolute():
        corpus_path = root / corpus_path
    _check_mix_manifest_gate(corpus_path, run)

    micro = int(cfg.train.micro_batch_size)
    seq_len = int(cfg.model.sequence_len)
    multi_lane_text = bool(getattr(cfg.train, "multi_lane_batch", False))

    train_loader = MMBatchPrefetcher(
        corpus_path,
        batch_size=micro,
        sequence_len=seq_len,
        split="train",
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
        seed=cfg.train.seed,
        device=device,
        num_buffers=2,
        require_gate=True,
        multi_lane_text=multi_lane_text,
    )
    val_loader = MMShardedDataset(
        corpus_path,
        sequence_len=seq_len,
        split="val",
        rank=0,
        world_size=1,
        seed=cfg.train.seed,
        device=device,
        require_gate=True,
    )
    manifest_path = corpus_path / "mix_manifest.json"
    meta_info: dict[str, Any] = {"derived_dir": corpus_path, "train_tokens": 0, "val_tokens": 0}
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            total_tok = int(m.get("total_tokens", 0))
            val_tok = int(
                m.get(
                    "val_tokens",
                    (m.get("audit") or {}).get("val_split", {}).get("total_tokens", 0),
                )
            )
            train_tok = int(m.get("train_tokens", max(0, total_tok - val_tok)))
            meta_info["train_tokens"] = train_tok
            meta_info["val_tokens"] = val_tok
        except Exception as exc:
            run.log_line(
                f"[mm_v3][warn] 读取/解析 {manifest_path} 元数据失败 ({type(exc).__name__}: {exc})，token 统计回退为 0"
            )
    run.log_line(
        f"[mm_v3] 挂载多模态分片目录 {corpus_path.name} "
        f"(rank={dist_ctx.rank}/{dist_ctx.world_size}, train={meta_info['train_tokens']:,}, val={meta_info['val_tokens']:,})"
    )
    return train_loader, val_loader, meta_info


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True) if batch.device != device else batch
    if isinstance(batch, dict):
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, tuple):
        return tuple(_move_batch_to_device(v, device) for v in batch)
    if isinstance(batch, list):
        return [_move_batch_to_device(v, device) for v in batch]
    return batch


def _invoke_model_forward(
    model: torch.nn.Module,
    batch: Any,
    *,
    loop_steps: int | None = None,
    grad_scale: float | None = None,
    supports_grad_scale: bool = False,
    forward_params: set[str] | None = None,
    extra_kw: dict[str, Any] | None = None,
):
    """统一前向分派：兼容 (x, y) 文本元组与 v0.3.0/v0.4.0 多模态字典批次，支持透传 Pareto β / record_stats。"""
    params = forward_params or set()
    if isinstance(batch, dict):
        kw: dict[str, Any] = {}
        if "batch" in params:
            kw["batch"] = batch
        else:
            for k, v in batch.items():
                if k in params:
                    kw[k] = v
            if "idx" in params and "idx" not in kw and "tokens" in batch:
                kw["idx"] = batch["tokens"]
            if "targets" in params and "targets" not in kw and "targets" in batch:
                kw["targets"] = batch["targets"]
        if loop_steps is not None and "loop_steps" in params:
            kw["loop_steps"] = loop_steps
        if grad_scale is not None and supports_grad_scale:
            kw["grad_scale"] = grad_scale
        if extra_kw:
            for k, v in extra_kw.items():
                if not params or k in params:
                    kw[k] = v
        return model(**kw)

    x, y = batch
    call_kw: dict[str, Any] = {}
    if loop_steps is not None:
        call_kw["loop_steps"] = loop_steps
    if grad_scale is not None and supports_grad_scale:
        call_kw["grad_scale"] = grad_scale
    if extra_kw:
        for k, v in extra_kw.items():
            if not params or k in params:
                call_kw[k] = v
    return model(x, y, **call_kw)


@torch.no_grad()
def _evaluate_mm_v3_bpb(
    raw_model: torch.nn.Module,
    val_batches: list[Any],
    token_bytes: torch.Tensor,
) -> float:
    """v0.3.0 多模态评估 BPB（严格跳过 targets == -100 的视觉/音频占位槽）。"""
    was_training = raw_model.training
    raw_model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=token_bytes.device)
    total_bytes = torch.zeros((), dtype=torch.float64, device=token_bytes.device)
    try:
        try:
            f_params = set(inspect.signature(raw_model.forward).parameters)
        except (TypeError, ValueError):
            f_params = set()
        for batch in val_batches:
            if isinstance(batch, dict):
                targets = batch.get("targets")
                _, loss = _invoke_model_forward(raw_model, batch, forward_params=f_params)
            else:
                _, targets = batch
                _, loss = raw_model(batch[0], targets)
            if loss is None or targets is None:
                continue
            flat_t = targets.reshape(-1)
            valid = (flat_t >= 0) & (flat_t < token_bytes.numel())
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue
            total_loss += float(loss.detach().float().item()) * float(n_valid)
            total_bytes += token_bytes[flat_t[valid]].sum().double()
    finally:
        raw_model.train(was_training)
    denom = float(total_bytes.item())
    if denom <= 0.0:
        return float("nan")
    return float(total_loss.item() / (math.log(2.0) * denom))


def _detect_is_lowp(
    model: torch.nn.Module,
    extra_dtypes: list[torch.dtype] | None = None,
) -> bool:
    if any(p.dtype in (torch.bfloat16, torch.float16) for p in model.parameters()):
        return True
    if extra_dtypes and any(dt in (torch.bfloat16, torch.float16) for dt in extra_dtypes):
        return True
    try:
        if (
            torch.cuda.is_available()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
        ):
            return True
        if (
            torch.is_autocast_enabled("cpu")
            and torch.get_autocast_dtype("cpu") in (torch.bfloat16, torch.float16)
        ):
            return True
    except TypeError:
        if torch.is_autocast_enabled():
            return True
    return False


@torch.no_grad()
def _run_v3_eval_checks(
    raw_model: torch.nn.Module,
    sample_batch: Any,
    v3_cfg: dict[str, Any],
) -> dict[str, Any]:
    """评估期执行 v0.3.0 §5.3 探针 4 (G=16 vs G=1 因果零泄漏) / 探针 5 (Raw-Drop) / 探针 9 (视觉可达性)。"""
    out: dict[str, Any] = {}
    if sample_batch is None:
        return out
    was_training = raw_model.training
    raw_model.eval()
    try:
        try:
            f_params = set(inspect.signature(raw_model.forward).parameters)
        except (TypeError, ValueError):
            f_params = set()

        # 取单行/小切片降低额外显存开销（严格保持 vision_patches / audio_mels 与 modality_id 前缀对齐）
        if isinstance(sample_batch, dict):
            sub = {}
            b_lim = min(1, int(sample_batch["tokens"].size(0))) if "tokens" in sample_batch else 1
            mod_sub = sample_batch["modality_id"][:b_lim] if "modality_id" in sample_batch else None
            n_vis_sub = int((mod_sub == 1).sum().item()) if mod_sub is not None else None
            n_aud_sub = int((mod_sub == 2).sum().item()) if mod_sub is not None else None
            for k, v in sample_batch.items():
                if not torch.is_tensor(v) or v.ndim == 0:
                    sub[k] = v
                elif k == "vision_patches" and n_vis_sub is not None:
                    sub[k] = v[:n_vis_sub]
                elif k in ("audio_mels", "audio_seg_id") and n_aud_sub is not None:
                    sub[k] = v[:n_aud_sub]
                else:
                    sub[k] = v[:b_lim]
        else:
            x0, y0 = sample_batch
            sub = (x0[:1], y0[:1])

        loss16: torch.Tensor | None = None
        # 探针 4：G=16 vs G=1 原文表因果零泄漏抽检
        # 对真实 LoopOmniV3Model 避开 65k BF16 logits 在 DynPKM/MoE top-k 翻边上的 1-ULP 放大：
        # 同时检验 (1) L5 首圈未分叉层输出 (2) FP32 raw_mqa G=16 vs G=1 与未来词对抗隔离 (3) 全模型平均 loss_diff
        if v3_cfg.get("enable_raw_expand", False):
            can_group_kw = "raw_group_size" in f_params
            has_group_attr = hasattr(raw_model, "raw_group_size")
            has_cfg_group = hasattr(getattr(raw_model, "cfg", None), "raw_group_size")
            if can_group_kw or has_group_attr or has_cfg_group:
                def _run_with_g(g_val: int, batch_in: Any, *, extra_kw: dict[str, Any] | None = None):
                    if can_group_kw:
                        if isinstance(batch_in, dict):
                            merged = {**batch_in, "raw_group_size": g_val}
                            if extra_kw:
                                merged.update(extra_kw)
                            return _invoke_model_forward(raw_model, merged, forward_params=f_params)
                        return raw_model(batch_in[0], batch_in[1], raw_group_size=g_val)
                    if has_group_attr:
                        old_g = getattr(raw_model, "raw_group_size")
                        setattr(raw_model, "raw_group_size", g_val)
                        try:
                            return _invoke_model_forward(raw_model, batch_in, forward_params=f_params)
                        finally:
                            setattr(raw_model, "raw_group_size", old_g)
                    old_g = getattr(raw_model.cfg, "raw_group_size")
                    setattr(raw_model.cfg, "raw_group_size", g_val)
                    try:
                        return _invoke_model_forward(raw_model, batch_in, forward_params=f_params)
                    finally:
                        setattr(raw_model.cfg, "raw_group_size", old_g)

                slot_mods = getattr(raw_model, "_slot_modules", None)
                has_real_slot = bool(slot_mods) and len(slot_mods) > 0 and isinstance(sub, dict) and ("doc_id" in sub)

                if has_real_slot:
                    l5_r0_cap: list[torch.Tensor] = []
                    l5_out_dtypes: list[torch.dtype] = []

                    def _capture_first_l5(_mod, _inp, mod_out):
                        if not l5_r0_cap and torch.is_tensor(mod_out):
                            l5_out_dtypes.append(mod_out.dtype)
                            l5_r0_cap.append(mod_out.detach().float())

                    hook_h = slot_mods[0].register_forward_hook(_capture_first_l5)
                    try:
                        _, loss16 = _run_with_g(16, sub)
                        l5_16 = l5_r0_cap[0] if l5_r0_cap else None
                        l5_r0_cap.clear()
                        _, loss1 = _run_with_g(1, sub)
                        l5_1 = l5_r0_cap[0] if l5_r0_cap else None
                    finally:
                        hook_h.remove()

                    is_lowp = _detect_is_lowp(raw_model, l5_out_dtypes)
                    loss_diff = (
                        abs(float(loss16.item()) - float(loss1.item()))
                        if (loss16 is not None and loss1 is not None)
                        else 0.0
                    )
                    l5_diff = 0.0
                    l5_tol = 2e-2 if is_lowp else 1e-3
                    if l5_16 is not None and l5_1 is not None and l5_16.shape == l5_1.shape:
                        l5_diff = float((l5_16 - l5_1).abs().max().item())
                        if is_lowp:
                            abs_m = max(float(l5_16.abs().max().item()), float(l5_1.abs().max().item()), 1.0)
                            l5_tol = max(2e-2, 0.03125 * abs_m)

                    kernel_diff = 0.0
                    future_diff = 0.0
                    kernel_tol = 1e-4
                    try:
                        from .legacy.slot_mha_nvrtc import raw_mqa_micro_attn

                        sm0 = slot_mods[0]
                        doc_k = sub["doc_id"][:1].to(dtype=torch.int32)
                        T_k = int(doc_k.size(1))
                        frm_k = (
                            sub["frame_id"][:1].to(dtype=torch.int32)
                            if "frame_id" in sub
                            else torch.full_like(doc_k, -1)
                        )
                        H_k = int(sm0.theta_raw.numel())
                        d_raw_half = int(getattr(sm0.q_raw_proj, "shape", (H_k, 64, 64))[-1])
                        dev_k = doc_k.device
                        gen_k = torch.Generator(device=dev_k).manual_seed(0)
                        q_k = torch.randn((1, T_k, H_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                        k_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                        v_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                        top_k = max(1, int(getattr(sm0, "max_top_slots", 4))) if hasattr(sm0, "max_top_slots") else 4
                        starts_k = torch.zeros((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                        lens_k = torch.ones((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                        if T_k >= 2:
                            t_adv = T_k - 1
                            frm_k = frm_k.clone()
                            frm_k[:, t_adv] = -1
                            starts_k[:, :, :, 0] = torch.arange(T_k, dtype=torch.int32, device=dev_k).view(1, T_k, 1)
                            starts_k[:, t_adv - 1, :, 0] = t_adv
                            starts_k[:, t_adv, :, 0] = t_adv
                        alpha_k = torch.full((1, T_k, H_k, top_k), 0.25, dtype=torch.float32, device=dev_k)
                        qpos_k = torch.arange(T_k, dtype=torch.int32, device=dev_k).unsqueeze(0)
                        theta_k = sm0.theta_raw.detach().float()
                        lam_k = float(getattr(sm0, "raw_lambda_route", 0.1))
                        mraw_k = int(getattr(sm0, "max_raw_tokens", 64))

                        o16_k, _ = raw_mqa_micro_attn(
                            q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, frm_k, theta_k,
                            lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=16,
                        )
                        o1_k, _ = raw_mqa_micro_attn(
                            q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, frm_k, theta_k,
                            lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=1,
                        )
                        kernel_diff = float((o16_k - o1_k).abs().max().item())
                        if T_k >= 2:
                            k_adv = k_k.clone()
                            v_adv = v_k.clone()
                            k_adv[:, -1:] += 50.0
                            v_adv[:, -1:] += 50.0
                            o16_adv, _ = raw_mqa_micro_attn(
                                q_k, k_adv, v_adv, starts_k, lens_k, alpha_k, qpos_k, doc_k, frm_k, theta_k,
                                lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=16,
                            )
                            future_diff = float((o16_adv[:, :-1] - o16_k[:, :-1]).abs().max().item())
                    except ImportError:
                        pass

                    loss_tol = 5e-2 if is_lowp else 1e-2
                    max_diff = max(loss_diff, l5_diff, kernel_diff, future_diff)
                    passed = bool(
                        math.isfinite(max_diff)
                        and loss_diff <= loss_tol
                        and l5_diff <= l5_tol
                        and kernel_diff <= kernel_tol
                        and future_diff <= kernel_tol
                    )
                    out["raw_leak_check_loss_diff"] = round(loss_diff, 7)
                    out["raw_leak_check_l5_diff"] = round(l5_diff, 7)
                    out["raw_leak_check_kernel_diff"] = round(kernel_diff, 7)
                    out["raw_leak_check_future_diff"] = round(future_diff, 7)
                    out["raw_leak_check_max_diff"] = round(max_diff, 7)
                    out["raw_leak_check_passed"] = passed
                else:
                    logits16, loss16 = _run_with_g(16, sub)
                    logits1, loss1 = _run_with_g(1, sub)
                    is_lowp = _detect_is_lowp(
                        raw_model,
                        [logits16.dtype] if torch.is_tensor(logits16) else None,
                    )
                    loss_diff = abs(float(loss16.item()) - float(loss1.item())) if (loss16 is not None and loss1 is not None) else 0.0
                    if logits16 is not None and logits1 is not None:
                        logit_diff = float((logits16.float() - logits1.float()).abs().max().item())
                        max_diff = max(loss_diff, logit_diff)
                    else:
                        max_diff = loss_diff
                    tol = 2e-2 if is_lowp else 1e-2
                    out["raw_leak_check_loss_diff"] = round(loss_diff, 7)
                    out["raw_leak_check_max_diff"] = round(max_diff, 7)
                    out["raw_leak_check_passed"] = bool(math.isfinite(max_diff) and max_diff <= tol and loss_diff <= tol)

        # 探针 5（评估态）：关闭原文表展开后的独立粗槽 PPL 差
        if (
            isinstance(sub, dict)
            and v3_cfg.get("enable_raw_expand", False)
            and "enable_raw_expand" in f_params
            and loss16 is not None
        ):
            _, loss_no_raw = _invoke_model_forward(
                raw_model, {**sub, "enable_raw_expand": False}, forward_params=f_params
            )
            if loss_no_raw is not None:
                l_with = float(loss16.item())
                l_no = float(loss_no_raw.item())
                out["raw_drop_eval_loss_with_raw"] = round(l_with, 6)
                out["raw_drop_eval_loss_no_raw"] = round(l_no, 6)
                out["raw_drop_eval_loss_diff"] = round(l_no - l_with, 6)
                out["raw_drop_eval_ppl_diff"] = round(
                    math.exp(min(l_no, 20.0)) - math.exp(min(l_with, 20.0)), 6
                )

        # 探针 9：视觉端到端可达性探针
        if hasattr(raw_model, "probe_visual_reachability") and callable(getattr(raw_model, "probe_visual_reachability")):
            vis_res = raw_model.probe_visual_reachability(sub)
            if isinstance(vis_res, dict):
                out.update(_to_python_probe_value(vis_res))
        elif (
            isinstance(sub, dict)
            and (n_vis_sub or 0) > 0
            and "enable_multimodal" in f_params
        ):
            base_loss = loss16
            if base_loss is None:
                _, base_loss = _invoke_model_forward(raw_model, sub, forward_params=f_params)
            _, loss_no_mm = _invoke_model_forward(
                raw_model, {**sub, "enable_multimodal": False}, forward_params=f_params
            )
            if base_loss is not None and loss_no_mm is not None:
                vis_diff = float(loss_no_mm.item()) - float(base_loss.item())
                out["vis_reachability_loss_diff"] = round(vis_diff, 6)
                out["vis_reachability_abs_diff"] = round(abs(vis_diff), 6)
    finally:
        raw_model.train(was_training)
    return out


@torch.no_grad()
def _run_v4_eval_checks(
    raw_model: torch.nn.Module,
    sample_batch: Any,
    v4_cfg: dict[str, Any],
) -> dict[str, Any]:
    """评估期轻量抽检 Loop-Omni v0.4.0 原文表因果隔离/增益、视觉可达性与 Pareto β 扫描（不依赖 v3 内核）。"""
    out: dict[str, Any] = {}
    if sample_batch is None:
        return out
    was_training = raw_model.training
    has_last_probes = hasattr(raw_model, "last_probes")
    saved_probes = raw_model.last_probes if has_last_probes else None
    raw_model.eval()
    try:
        try:
            f_params = set(inspect.signature(raw_model.forward).parameters)
        except (TypeError, ValueError):
            f_params = set()

        def _extract_depth_mean() -> float:
            lp = getattr(raw_model, "last_probes", None)
            if not isinstance(lp, dict):
                return float("nan")
            d_val = lp.get("depth_mean", lp.get("loop_depth_mean"))
            if torch.is_tensor(d_val) and d_val.numel() == 1:
                return float(d_val.detach().float().item())
            if isinstance(d_val, (int, float)):
                return float(d_val)
            return float("nan")

        if isinstance(sample_batch, dict):
            sub: Any = {}
            b_lim = min(1, int(sample_batch["tokens"].size(0))) if "tokens" in sample_batch else 1
            mod_sub = sample_batch["modality_id"][:b_lim] if "modality_id" in sample_batch else None
            n_vis_sub = int((mod_sub == 1).sum().item()) if mod_sub is not None else None
            n_aud_sub = int((mod_sub == 2).sum().item()) if mod_sub is not None else None
            for k, v in sample_batch.items():
                if not torch.is_tensor(v) or v.ndim == 0:
                    sub[k] = v
                elif k == "vision_patches" and n_vis_sub is not None:
                    sub[k] = v[:n_vis_sub]
                elif k in ("audio_mels", "audio_seg_id") and n_aud_sub is not None:
                    sub[k] = v[:n_aud_sub]
                else:
                    sub[k] = v[:b_lim]
        else:
            x0, y0 = sample_batch
            sub = (x0[:1], y0[:1])
            n_vis_sub = 0

        # 1. 原文微注意因果零泄漏抽检（v4 FP32 G vs G=1 + 末尾未来词 +50 对抗扰动）
        slot_mods = getattr(raw_model, "_slot_modules", None)
        if v4_cfg.get("enable_raw_expand", False) and slot_mods and len(slot_mods) > 0:
            doc_k: torch.Tensor | None = None
            if isinstance(sub, dict) and "doc_id" in sub and torch.is_tensor(sub["doc_id"]):
                doc_k = sub["doc_id"][:1].to(dtype=torch.int32)
            elif isinstance(sub, tuple) and len(sub) >= 1 and torch.is_tensor(sub[0]):
                doc_k = torch.zeros((1, int(sub[0].size(1))), dtype=torch.int32, device=sub[0].device)
            if doc_k is not None and int(doc_k.size(1)) >= 2:
                try:
                    from .slot_mha_v4_nvrtc import raw_mqa_micro_attn_v4

                    sm0 = slot_mods[0]
                    T_k = min(int(doc_k.size(1)), 256)
                    doc_k = doc_k[:, :T_k].contiguous()
                    H_k = int(sm0.theta_raw.numel())
                    d_raw_half = int(getattr(sm0.q_raw_proj, "shape", (H_k, 64, 64))[-1])
                    dev_k = doc_k.device
                    gen_k = torch.Generator(device=dev_k).manual_seed(0)
                    q_k = torch.randn((1, T_k, H_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                    k_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                    v_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=dev_k, generator=gen_k)
                    top_k = max(1, int(getattr(sm0, "raw_top_slots", v4_cfg.get("raw_top_slots", 4))))
                    starts_k = torch.zeros((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                    lens_k = torch.ones((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                    t_adv = T_k - 1
                    starts_k[:, :, :, 0] = torch.arange(T_k, dtype=torch.int32, device=dev_k).view(1, T_k, 1)
                    starts_k[:, t_adv - 1, :, 0] = t_adv
                    starts_k[:, t_adv, :, 0] = t_adv
                    alpha_k = torch.full((1, T_k, H_k, top_k), 0.25, dtype=torch.float32, device=dev_k)
                    qpos_k = torch.arange(T_k, dtype=torch.int32, device=dev_k).unsqueeze(0)
                    theta_k = sm0.theta_raw.detach().float()
                    lam_k = float(getattr(sm0, "raw_lambda_route", v4_cfg.get("raw_lambda_route", 0.1)))
                    mraw_k = int(getattr(sm0, "max_raw_tokens", v4_cfg.get("max_raw_tokens", 96)))
                    g_cfg = max(2, int(getattr(sm0, "raw_group_size", v4_cfg.get("raw_group_size", 10))))

                    og_k, _ = raw_mqa_micro_attn_v4(
                        q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=g_cfg,
                    )
                    o1_k, _ = raw_mqa_micro_attn_v4(
                        q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=1,
                    )
                    kernel_diff = float((og_k - o1_k).abs().max().item())
                    k_adv = k_k.clone()
                    v_adv = v_k.clone()
                    k_adv[:, -1:] += 50.0
                    v_adv[:, -1:] += 50.0
                    og_adv, _ = raw_mqa_micro_attn_v4(
                        q_k, k_adv, v_adv, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=g_cfg,
                    )
                    future_diff = float((og_adv[:, :-1] - og_k[:, :-1]).abs().max().item())
                    max_diff = max(kernel_diff, future_diff)
                    passed = bool(
                        math.isfinite(max_diff)
                        and kernel_diff <= 1e-4
                        and future_diff <= 1e-4
                    )
                    out["raw_leak_check_kernel_diff"] = round(kernel_diff, 7)
                    out["raw_leak_check_future_diff"] = round(future_diff, 7)
                    out["raw_leak_check_max_diff"] = round(max_diff, 7)
                    out["raw_leak_check_passed"] = passed
                except ImportError:
                    pass

        # 2. Raw-Drop 增益抽检（同时支持 mm_v3 字典批次与 bpe/byte 元组批次；保存 loss_with/depth_with 供复用）
        loss_with: torch.Tensor | None = None
        depth_with: float | None = None
        if (
            v4_cfg.get("enable_raw_expand", False)
            and "enable_raw_expand" in f_params
        ):
            if has_last_probes:
                raw_model.last_probes = {}
            _, loss_with = _invoke_model_forward(
                raw_model, sub, forward_params=f_params, extra_kw={"record_stats": False},
            )
            depth_with = _extract_depth_mean()
            _, loss_no_raw = _invoke_model_forward(
                raw_model, sub,
                forward_params=f_params,
                extra_kw={"enable_raw_expand": False, "record_stats": False},
            )
            if loss_with is not None and loss_no_raw is not None:
                l_with = float(loss_with.item())
                l_no = float(loss_no_raw.item())
                out["raw_drop_eval_loss_with_raw"] = round(l_with, 6)
                out["raw_drop_eval_loss_no_raw"] = round(l_no, 6)
                out["raw_drop_eval_loss_diff"] = round(l_no - l_with, 6)
                out["raw_drop_eval_ppl_diff"] = round(
                    math.exp(min(l_no, 20.0)) - math.exp(min(l_with, 20.0)), 6
                )

        # 3. 视觉可达性抽检（复用 loss_with，消除重复 base_loss 前向）
        if hasattr(raw_model, "probe_visual_reachability") and callable(getattr(raw_model, "probe_visual_reachability")):
            vis_res = raw_model.probe_visual_reachability(sub)
            if isinstance(vis_res, dict):
                out.update(_to_python_probe_value(vis_res))
        elif isinstance(sub, dict) and (n_vis_sub or 0) > 0 and "enable_multimodal" in f_params:
            base_loss = loss_with
            if base_loss is None:
                _, base_loss = _invoke_model_forward(
                    raw_model, sub, forward_params=f_params, extra_kw={"record_stats": False},
                )
            _, loss_no_mm = _invoke_model_forward(
                raw_model, sub,
                forward_params=f_params,
                extra_kw={"enable_multimodal": False, "record_stats": False},
            )
            if base_loss is not None and loss_no_mm is not None:
                vis_diff = float(loss_no_mm.item()) - float(base_loss.item())
                out["vis_reachability_loss_diff"] = round(vis_diff, 6)
                out["vis_reachability_abs_diff"] = round(abs(vis_diff), 6)

        # 4. Pareto β_compute 轻量扫描（单行 B=1，β ∈ (2.0, 1.0, 0.5, 0.2)，record_stats=False；复用 β=1.0）
        if "beta_compute" in f_params:
            sweep_losses: dict[str, float | None] = {}
            sweep_depths: dict[str, float | None] = {}
            all_finite = True
            for b_val in (2.0, 1.0, 0.5, 0.2):
                b_key = f"{b_val:.1f}"
                if (
                    b_val == 1.0
                    and loss_with is not None
                    and depth_with is not None
                    and math.isfinite(depth_with)
                ):
                    ce_v = float(loss_with.item())
                    dp_v = depth_with
                else:
                    if has_last_probes:
                        raw_model.last_probes = {}
                    _, b_loss = _invoke_model_forward(
                        raw_model,
                        sub,
                        forward_params=f_params,
                        extra_kw={"beta_compute": float(b_val), "record_stats": False},
                    )
                    ce_v = float(b_loss.item()) if b_loss is not None else float("nan")
                    dp_v = _extract_depth_mean()
                l_ok = math.isfinite(ce_v)
                d_ok = math.isfinite(dp_v)
                sweep_losses[b_key] = round(ce_v, 6) if l_ok else None
                sweep_depths[b_key] = round(dp_v, 6) if d_ok else None
                if not (l_ok and d_ok):
                    all_finite = False
            out["beta_sweep_losses"] = sweep_losses
            out["beta_sweep_depths"] = sweep_depths
            out["beta_sweep_finite"] = bool(all_finite)
    finally:
        if has_last_probes:
            raw_model.last_probes = saved_probes
        raw_model.train(was_training)
    return out


class _LongShortTokenScheduler:
    """每步严格守恒 local_step_tokens 的短微批 + 整本长书微批调度器（支持断点续训）。"""

    def __init__(
        self,
        *,
        local_step_tokens: int,
        short_mb_tokens: int,
        long_mb_tokens: int,
        long_book_ratio: float,
    ) -> None:
        self.local_step_tokens = int(local_step_tokens)
        self.short_mb_tokens = int(short_mb_tokens)
        self.long_mb_tokens = int(long_mb_tokens)
        self.long_book_ratio = float(long_book_ratio)
        if self.local_step_tokens <= 0 or self.short_mb_tokens <= 0 or self.long_mb_tokens <= 0:
            raise ValueError(
                f"token 数必须为正整数: local_step={local_step_tokens}, "
                f"short_mb={short_mb_tokens}, long_mb={long_mb_tokens}"
            )
        if self.local_step_tokens % self.short_mb_tokens != 0:
            raise ValueError(
                f"local_step_tokens ({self.local_step_tokens}) 必须整除 short_mb_tokens ({self.short_mb_tokens})"
            )
        if not (0.0 <= self.long_book_ratio <= 1.0):
            raise ValueError(f"long_book_ratio 必须在 [0, 1] 内，收到 {long_book_ratio}")
        self.base_short_slots = self.local_step_tokens // self.short_mb_tokens
        g = math.gcd(self.short_mb_tokens, self.long_mb_tokens)
        self.unit_tokens = (self.short_mb_tokens // g) * self.long_mb_tokens
        self.slots_per_unit = self.unit_tokens // self.short_mb_tokens
        self.longs_per_unit = self.unit_tokens // self.long_mb_tokens
        self.max_units_per_step = self.base_short_slots // self.slots_per_unit
        if self.max_units_per_step < 1:
            raise ValueError(
                f"无法守恒每步总 token：long_seq_len={self.long_mb_tokens} 与 "
                f"short_mb={self.short_mb_tokens} 的最小公倍置换单元 {self.unit_tokens} > "
                f"单卡每步额度 local_step_tokens={self.local_step_tokens}"
            )
        self.credit: float = 0.0
        self.total_long_tokens: int = 0
        self.total_short_tokens: int = 0

    def next_step_plan(self) -> list[tuple[str, int]]:
        """返回本步微批计划 [(kind, mb_tokens), ...]，严格保证 sum(mb_tokens) == local_step_tokens。"""
        self.credit += float(self.local_step_tokens) * self.long_book_ratio
        want_units = int(math.floor((self.credit + 1e-6) / float(self.unit_tokens)))
        n_units = max(0, min(self.max_units_per_step, want_units))
        n_long = n_units * self.longs_per_unit
        n_short = self.base_short_slots - n_units * self.slots_per_unit
        self.credit -= float(n_long * self.long_mb_tokens)
        self.total_long_tokens += n_long * self.long_mb_tokens
        self.total_short_tokens += n_short * self.short_mb_tokens
        plan: list[tuple[str, int]] = [("long", self.long_mb_tokens)] * n_long
        plan.extend([("short", self.short_mb_tokens)] * n_short)
        return plan

    def state_dict(self) -> dict[str, Any]:
        return {
            "credit": float(self.credit),
            "total_long_tokens": int(self.total_long_tokens),
            "total_short_tokens": int(self.total_short_tokens),
        }

    def load_state_dict(self, s: dict[str, Any]) -> None:
        if isinstance(s, dict):
            self.credit = float(s.get("credit", 0.0))
            self.total_long_tokens = int(s.get("total_long_tokens", 0))
            self.total_short_tokens = int(s.get("total_short_tokens", 0))


@torch.no_grad()
def _fill_missing_v4_page_metrics(raw_model: torch.nn.Module, probes: dict[str, Any]) -> None:
    """补齐 v0.4.0 几何阈值、LoopGate 控制量与兼容旧版标量（若模型已写入 last_probes 则保持原值不变）。"""
    for attr in ("b_ctrl_loop", "tau_cold", "tau_hot", "tau_bw", "lambda_loop", "lambda_page"):
        if attr not in probes and hasattr(raw_model, attr):
            buf = getattr(raw_model, attr)
            if torch.is_tensor(buf) and buf.numel() == 1:
                probes[attr] = _to_python_probe_value(buf)
    if "lambda_loop_kkt" not in probes and "lambda_loop" in probes:
        probes["lambda_loop_kkt"] = probes["lambda_loop"]
    if "b_loop" not in probes and "b_ctrl_loop" in probes:
        probes["b_loop"] = probes["b_ctrl_loop"]
    if "w_beta_loop" not in probes and hasattr(raw_model, "w_beta_loop") and callable(raw_model.w_beta_loop):
        probes["w_beta_loop"] = _to_python_probe_value(raw_model.w_beta_loop())
    if "alpha_loop" not in probes and hasattr(raw_model, "alpha_loop"):
        al_attr = getattr(raw_model, "alpha_loop")
        if callable(al_attr):
            probes["alpha_loop"] = _to_python_probe_value(al_attr())
        elif torch.is_tensor(al_attr) and al_attr.numel() == 1:
            probes["alpha_loop"] = _to_python_probe_value(al_attr)
    if "w_beta_page" not in probes and hasattr(raw_model, "w_beta_page") and callable(raw_model.w_beta_page):
        probes["w_beta_page"] = _to_python_probe_value(raw_model.w_beta_page())


def run_training(cfg: Config, run: RunLogger, device: torch.device | None = None,
                 max_steps: int | None = None,
                 project_root: Path | None = None,
                 resume: bool = False,
                 use_cuda_graph: bool = True,
                 kda_ckpt_step: int | None = None,
                 ckpt_mode: str | None = None,
                 dist_ctx: DistContext | None = None,
                 allow_batch_change: bool = False,
                 target_total_tokens: int | None = None) -> dict:
    """跑一次完整训练。max_steps 非空时截断步数（冒烟 / 测试用）。

    resume=True 时从 run 目录的最新检查点恢复全部状态（模型 / 优化器 / 数据流
    位置 / 随机状态）并从已完成步数继续；检查点与当前配置不一致时立即报错。

    返回：{"final_bpb", "steps", "stopped"}——steps 为实际完成步数；
    stopped 表示因停止请求提前退出（步边界响应）。
    """
    root = project_root if project_root is not None else PROJECT_ROOT
    if dist_ctx is None:
        resolved_dev = device if device is not None else pick_device("auto")
        dist_ctx = DistContext(
            distributed=False,
            rank=0,
            local_rank=0,
            world_size=1,
            backend=None,
            device=resolved_dev,
        )
    device = device if device is not None else dist_ctx.device
    compute_dtype = pick_compute_dtype(device)
    seed_all(cfg.train.seed)

    if not resume and dist_ctx.is_main:
        # 续训保留首段的配置与环境快照（意图由 run 目录的 intent.json 提供）
        run.write_config_snapshot(config_to_dict(cfg))
        run.write_env_info(device, compute_dtype)

    # ---- 数据 ----
    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = root / tok_dir
    tok_kind = "bpe" if cfg.data.kind == "mm_v3" else cfg.data.kind
    tokenizer = load_tokenizer(tok_kind, tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size          # 装配期注入

    is_mm_v3 = (cfg.data.kind == "mm_v3")
    use_multi_lane = bool(getattr(cfg.train, "multi_lane_batch", False))
    if is_mm_v3:
        train_stream, val_stream, data = _open_mm_v3_streams(cfg, root, device, dist_ctx, run)
    else:
        data = prepare_corpus(cfg.data, tokenizer, root)
        _check_mix_manifest_gate(data.get("derived_dir"), run)
        if data["kind"] == "encoded":
            files = data["files"]
            train_stream = build_sharded_token_stream(
                files, cfg.model.sequence_len, device,
                stop=data["val_start"], rank=dist_ctx.rank, world_size=dist_ctx.world_size,
            )
            val_stream = TokenStream(files, cfg.model.sequence_len, device,
                                     start=data["val_start"])
            run.log_line(f"语料 {data['derived_dir'].name} | 文件 {len(files)} 个 | "
                         f"文档 {data['total_docs']:,} 篇 | "
                         f"val 起点 {data['val_start'][0]}:{data['val_start'][1]}")
        else:
            train_stream = build_sharded_token_stream(
                [data["train_path"]], cfg.model.sequence_len, device,
                rank=dist_ctx.rank, world_size=dist_ctx.world_size,
            )
            val_stream = TokenStream([data["val_path"]], cfg.model.sequence_len, device)
        if use_multi_lane:
            if hasattr(train_stream, "set_multi_lane"):
                train_stream.set_multi_lane(True)
            elif hasattr(train_stream, "_stream") and hasattr(train_stream._stream, "set_multi_lane"):
                train_stream._stream.set_multi_lane(True)
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    long_books_dir_str = str(getattr(cfg.train, "long_books_dir", "") or "").strip()
    long_seq_len_cfg = int(getattr(cfg.train, "long_seq_len", 0))
    long_book_ratio_cfg = float(getattr(cfg.train, "long_book_ratio", 0.0))
    long_ckpt_mode_cfg = str(getattr(cfg.train, "long_ckpt_mode", "all") or "")
    use_long_books = bool(long_books_dir_str and long_seq_len_cfg > 0 and long_book_ratio_cfg > 0.0)
    long_book_stream: Any = None
    long_scheduler: _LongShortTokenScheduler | None = None
    if use_long_books:
        from .sleep_books import LongBookLaneStream

        lb_path = Path(long_books_dir_str)
        if not lb_path.is_absolute():
            lb_path = root / lb_path
        long_book_stream = LongBookLaneStream(
            lb_path,
            seq_len=long_seq_len_cfg,
            split="train",
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            seed=int(cfg.train.seed) + 17,
            device=device,
            require_gate=True,
        )
        run.log_line(
            f"[tier1-long] 挂载整本长书流 {lb_path.name} | long_seq_len={long_seq_len_cfg} | "
            f"ratio={long_book_ratio_cfg:.3f} | long_ckpt_mode={long_ckpt_mode_cfg!r} | "
            f"books={len(long_book_stream.book_ids):,} (rank={dist_ctx.rank}/{dist_ctx.world_size})"
        )

    # ---- 模型与优化器 ----
    raw_model = _build_model_for_cfg(cfg.model, compute_dtype=compute_dtype).to(device)
    if hasattr(raw_model, "set_bos_id"):
        raw_model.set_bos_id(tokenizer.bos_id)
    effective_ckpt_mode = ckpt_mode
    v3_or_v2_cfg = _get_loop_cfg(cfg)
    if effective_ckpt_mode is None and v3_or_v2_cfg:
        cfg_cm = v3_or_v2_cfg.get("ckpt_mode")
        if cfg_cm is not None:
            cfg_cm_s = str(cfg_cm)
            if cfg_cm_s != "none":
                effective_ckpt_mode = cfg_cm_s
            elif bool(v3_or_v2_cfg.get("grad_checkpoint", False)):
                effective_ckpt_mode = "all"
            else:
                effective_ckpt_mode = "none"
    if effective_ckpt_mode is not None:
        allowed_modes = VALID_CKPT_MODES
        if effective_ckpt_mode not in allowed_modes:
            raise ValueError(
                f"ckpt_mode={effective_ckpt_mode!r} 非法：仅支持 {', '.join(allowed_modes)}"
            )
        if hasattr(raw_model, "set_ckpt_mode"):
            raw_model.set_ckpt_mode(effective_ckpt_mode)
            run.log_line(f"[{cfg.model.arch}] ckpt_mode={effective_ckpt_mode}")
    if hasattr(raw_model, "set_kda_ckpt_step"):
        if kda_ckpt_step is not None:
            raw_model.set_kda_ckpt_step(kda_ckpt_step)
        elif (
            device.type == "cuda"
            and cfg.model.head_dim == 64
            and cfg.train.micro_batch_size >= 4
            and not os.environ.get("KDA_CKPT_STEP", "").strip()
        ):
            # D=64 且 micro>=4 (B*H*8>=128 块) 自动启用 ckpt_step=8 -> 22.8KB SMEM / 4 blks/SM 单波跑满
            raw_model.set_kda_ckpt_step(8)
    if cfg.train.compute == "fp8":
        if not supports_fp8(device):
            raise RuntimeError(
                f"配置要求 FP8 训练（train.compute=fp8），但设备不支持：{device}"
                "（需要 CUDA 且算力 >= 8.9）"
            )
        if hasattr(raw_model, "enable_selective_fp8"):
            raw_model.enable_selective_fp8()
        elif hasattr(raw_model, "enable_fp8"):
            raw_model.enable_fp8()
        else:
            enable_matmul_fp8(raw_model)

    # ---- 冷启动手写先验初始化（仅 not resume；DDP 下 rank 0 计算并广播至全卡）----
    if not resume:
        prior_logs: dict[str, Any] = {}
        if bool(getattr(cfg.train, "init_vocab_stat_prior", False)):
            from .init_priors import apply_vocab_stat_prior

            stat_info = apply_vocab_stat_prior(
                raw_model,
                data,
                device=device,
                dist_ctx=dist_ctx,
            )
            prior_logs["vocab_stat"] = stat_info
            if dist_ctx.is_main:
                run.log_line(
                    f"[init-prior] A0_stat applied={stat_info.get('applied')} | "
                    f"sampled={stat_info.get('sampled_tokens', 0):,} tok | "
                    f"dims={stat_info.get('stat_dims', 0)} | "
                    f"active_vocab={stat_info.get('active_vocab', 0)} "
                    f"(protected={stat_info.get('protected_control_slots', 0)}) | "
                    f"wte_std={stat_info.get('wte_active_std', 'n/a')}"
                )
        if bool(getattr(cfg.train, "init_copy_prior", False)):
            from .init_priors import apply_copy_induction_prior

            copy_info = apply_copy_induction_prior(
                raw_model,
                dist_ctx=dist_ctx,
            )
            prior_logs["copy_induction"] = copy_info
            if dist_ctx.is_main:
                run.log_line(
                    f"[init-prior] A0_copy kda={copy_info.get('kda_induction_layers')} | "
                    f"slot_chain={copy_info.get('slot_induction_chain')} | "
                    f"lag1_conv={copy_info.get('lag1_conv_kernel')}"
                )
        if prior_logs and dist_ctx.is_main:
            _merge_env_json(run.run_dir / "env.json", {"init_priors": prior_logs})

    optimizer = build_optimizer(raw_model, cfg.train)

    # ---- KDA / KDA+ / Slot-MHA NVRTC 核自检（零溢出门禁）----
    if cfg.model.arch == "loop_omni" and device.type == "cuda" and cfg.model.head_dim in (64, 128):
        try:
            from .legacy.kda_nvrtc import get_kda_kernel_info
            kda_info = get_kda_kernel_info(
                cfg.model.head_dim,
                ckpt_step=getattr(raw_model, "kda_ckpt_step", None),
            )
            run.log_line(
                f"[kda] sm={kda_info.get('sm')} bin={kda_info.get('bin_kind')} "
                f"cache_hit={kda_info.get('cache_hit')} "
                f"ckpt_step={kda_info.get('ckpt_step')} "
                f"fwd_spill={kda_info.get('fwd_local_spill_bytes')}B "
                f"bwd_spill={kda_info.get('bwd_local_spill_bytes')}B "
                f"red_spill={kda_info.get('reduce_local_spill_bytes', 0)}B "
                f"bwd_smem={kda_info.get('bwd_shared_bytes')}B "
                f"bwd_occ={kda_info.get('bwd_blocks_per_sm', -1)}blks/SM"
            )
            if not resume and dist_ctx.is_main:
                _merge_env_json(run.run_dir / "env.json", {"kda_kernel": kda_info})
            if kda_info.get("available") and (
                int(kda_info.get("fwd_local_spill_bytes", 0)) > 0
                or int(kda_info.get("bwd_local_spill_bytes", 0)) > 0
                or int(kda_info.get("reduce_local_spill_bytes", 0)) > 0
            ):
                raise RuntimeError(
                    f"NVRTC KDA 核存在局部内存溢出（违反 §6.4.3 零溢出门禁）：{kda_info}"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            run.log_line(f"[kda] NVRTC 核信息采集跳过：{exc!r}")
    elif cfg.model.arch == "loop_omni_v3" and device.type == "cuda":
        def _collect_v3_kernels() -> dict[str, Any]:
            vk: dict[str, Any] = {}
            for tag, mod_name, fn_name in (
                ("kda_plus", "kda_plus_nvrtc", "get_kda_plus_kernel_info"),
                ("slot_mha", "slot_mha_nvrtc", "get_slot_mha_kernel_info"),
            ):
                try:
                    mod = __import__(f"{__package__}.{mod_name}", fromlist=[fn_name])
                    info_fn = getattr(mod, fn_name)
                    sig_p = set(inspect.signature(info_fn).parameters)
                    info = info_fn(head_dim=cfg.model.head_dim) if "head_dim" in sig_p else info_fn()
                    vk[tag] = info
                    if dist_ctx.is_main:
                        run.log_line(
                            f"[{tag}] sm={info.get('sm')} bin={info.get('bin_kind')} "
                            f"cache_hit={info.get('cache_hit')} "
                            f"spill={info.get('local_spill_bytes', 0)}B "
                            f"max_regs={info.get('max_regs', -1)}"
                        )
                    if info.get("available") and int(info.get("local_spill_bytes", 0)) > 0:
                        raise RuntimeError(
                            f"NVRTC {tag} 核存在局部内存溢出（违反 §4.1 零溢出门禁）：{info}"
                        )
                except RuntimeError:
                    raise
                except Exception as exc:
                    if dist_ctx.is_main:
                        run.log_line(f"[{tag}] NVRTC 核信息采集跳过：{exc!r}")
            return vk

        if dist_ctx.distributed:
            if dist_ctx.is_main:
                v3_kernels = _collect_v3_kernels()
                ddp_barrier()
            else:
                ddp_barrier()
                v3_kernels = _collect_v3_kernels()
        else:
            v3_kernels = _collect_v3_kernels()
        if v3_kernels and not resume and dist_ctx.is_main:
            _merge_env_json(run.run_dir / "env.json", {"v3_kernels": v3_kernels})
    elif cfg.model.arch == "loop_omni_v4" and device.type == "cuda":
        def _collect_v4_kernels() -> dict[str, Any]:
            vk: dict[str, Any] = {}
            for tag, mod_name, info_fn_name, avail_fn_name in (
                ("kda_plus_v4", "kda_plus_v4_nvrtc", "get_kda_plus_v4_kernel_info", "kda_plus_v4_available"),
                ("slot_mha_v4", "slot_mha_v4_nvrtc", "get_slot_mha_v4_kernel_info", "slot_mha_v4_available"),
            ):
                try:
                    mod = __import__(f"{__package__}.{mod_name}", fromlist=[info_fn_name, avail_fn_name])
                    info_fn = getattr(mod, info_fn_name, None)
                    avail_fn = getattr(mod, avail_fn_name, None)
                    if callable(info_fn):
                        sig_p = set(inspect.signature(info_fn).parameters)
                        info = info_fn(head_dim=cfg.model.head_dim) if "head_dim" in sig_p else info_fn()
                        vk[tag] = info
                        if dist_ctx.is_main:
                            run.log_line(
                                f"[{tag}] sm={info.get('sm')} bin={info.get('bin_kind')} "
                                f"cache_hit={info.get('cache_hit')} "
                                f"spill={info.get('local_spill_bytes', 0)}B "
                                f"max_regs={info.get('max_regs', -1)}"
                            )
                        if info.get("available") and int(info.get("local_spill_bytes", 0)) > 0:
                            raise RuntimeError(
                                f"NVRTC {tag} 核存在局部内存溢出（违反 §4 零溢出门禁）：{info}"
                            )
                    elif callable(avail_fn):
                        avail = bool(avail_fn())
                        vk[tag] = {"available": avail}
                        if dist_ctx.is_main:
                            run.log_line(f"[{tag}] available={avail}")
                except RuntimeError:
                    raise
                except Exception as exc:
                    if dist_ctx.is_main:
                        run.log_line(f"[{tag}] NVRTC 核信息采集跳过：{exc!r}")
            return vk

        if dist_ctx.distributed:
            if dist_ctx.is_main:
                v4_kernels = _collect_v4_kernels()
                ddp_barrier()
            else:
                ddp_barrier()
                v4_kernels = _collect_v4_kernels()
        else:
            v4_kernels = _collect_v4_kernels()
        if v4_kernels and not resume and dist_ctx.is_main:
            _merge_env_json(run.run_dir / "env.json", {"v4_kernels": v4_kernels})

    total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
    micro = cfg.train.micro_batch_size
    accum = cfg.train.grad_accum_steps
    if accum % dist_ctx.world_size != 0:
        raise ValueError(
            f"DDP world_size={dist_ctx.world_size} 必须整除 grad_accum_steps={accum} "
            f"(rows_per_batch={cfg.train.rows_per_batch}, micro_batch_size={micro})"
        )
    local_accum = accum // dist_ctx.world_size
    if use_long_books:
        short_mb_tokens = int(micro) * int(cfg.model.sequence_len)
        local_step_tokens = int(local_accum) * short_mb_tokens
        long_scheduler = _LongShortTokenScheduler(
            local_step_tokens=local_step_tokens,
            short_mb_tokens=short_mb_tokens,
            long_mb_tokens=long_seq_len_cfg,
            long_book_ratio=long_book_ratio_cfg,
        )

    # ---- 续训：从检查点恢复全部状态（在 DDP 包装前载入，确保多卡初态一致） ----
    start_step = 0
    tokens_seen_at_start = 0
    resolved_target_total_tokens = (
        int(target_total_tokens) if target_total_tokens is not None else int(cfg.train.total_tokens)
    )
    saved_num_steps: int | None = None
    plan_diffs: list[str] = []
    if resume:
        ckpt_path = latest_checkpoint(run.run_dir)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"续训需要检查点，但 {run.run_dir / 'checkpoints'} 下没有 step_*.pt")
        payload = load_checkpoint(ckpt_path, device="cpu")
        plan_diffs = assert_matches(
            payload, cfg=cfg, tokenizer=tokenizer, allow_batch_change=allow_batch_change
        )
        start_step = int(payload["step"])
        saved_train_dict = (payload.get("config") or {}).get("train") or {}
        if "num_steps" in saved_train_dict:
            saved_num_steps = int(saved_train_dict["num_steps"])
        old_batch_tokens = int(saved_train_dict.get("batch_tokens", cfg.train.batch_tokens))
        tokens_seen_at_start = _extract_tokens_seen(payload, start_step, old_batch_tokens)
        saved_cfg_total = int(saved_train_dict.get("total_tokens", resolved_target_total_tokens))
        saved_ds = payload.get("data_state") if isinstance(payload.get("data_state"), dict) else {}
        saved_true_target = saved_ds.get("target_total_tokens")
        if (
            isinstance(saved_true_target, int)
            and not isinstance(saved_true_target, bool)
            and saved_true_target > 0
            and resolved_target_total_tokens == saved_cfg_total
        ):
            resolved_target_total_tokens = int(saved_true_target)
        if old_batch_tokens != int(cfg.train.batch_tokens):
            rem_steps, resolved_num_steps = _compute_resume_step_plan(
                start_step=start_step,
                tokens_seen=tokens_seen_at_start,
                old_batch_tokens=old_batch_tokens,
                new_batch_tokens=int(cfg.train.batch_tokens),
                target_total_tokens=resolved_target_total_tokens,
                cfg_num_steps=int(cfg.train.num_steps),
            )
            cfg = replace(
                cfg,
                train=replace(
                    cfg.train,
                    num_steps=resolved_num_steps,
                    total_tokens=resolved_num_steps * int(cfg.train.batch_tokens),
                ),
            )
            total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
            run.log_line(
                f"[resume] 批大小变更 ({old_batch_tokens:,} -> {cfg.train.batch_tokens:,} tok/step): "
                f"已训 {tokens_seen_at_start:,} / 目标 {resolved_target_total_tokens:,} tok，"
                f"剩余 {rem_steps} 步 -> 折算总步数 {cfg.train.num_steps}"
            )
        if start_step >= total_steps:
            raise ValueError(
                f"检查点已完成 {start_step} 步，达到目标 {total_steps} 步，无需续训")
        raw_model.load_state_dict(payload.pop("model"))
        if hasattr(raw_model, "refresh_bf16_shadows"):
            raw_model.refresh_bf16_shadows()
        optimizer.load_state_dict(payload.pop("optimizer"))
        # ---- 数据位置续点 ----
        old_state = extract_rank_data_state(payload.get("data_state"), dist_ctx.rank, dist_ctx.world_size) or {}
        if is_mm_v3:
            if old_state:
                if hasattr(train_stream, "load_state_dict"):
                    train_stream.load_state_dict(old_state)
                elif hasattr(train_stream, "load_state"):
                    train_stream.load_state(old_state)
            else:
                all_states = extract_all_rank_data_states(payload.get("data_state"))
                if all_states and hasattr(train_stream, "load_state_from_ranks"):
                    info = train_stream.load_state_from_ranks(all_states)
                    run.log_line(
                        f"[mm_v3] 跨卡数续训重分片：{info.get('old_world_size')} 卡 -> "
                        f"{info.get('new_world_size')} 卡 | mode={info.get('mode')} | progress={info.get('progress')}"
                    )
        elif old_state.get("kind") == "stream-position":
            train_stream.load_state(old_state)          # 同代同拓扑：精确恢复（含语料前缀校验）
        else:
            # 跨卡数拓扑切换或旧代位置记录：按「已训 token 数」映射到当前 rank 分片区间内安全续点
            saved_rows = int(
                (payload.get("config") or {}).get("train", {}).get("rows_per_batch", cfg.train.rows_per_batch)
            )
            total_consumed = start_step * saved_rows * (cfg.model.sequence_len + 1)
            base_ts = getattr(train_stream, "_stream", train_stream)
            base_ts = getattr(base_ts, "_stream", base_ts)
            if hasattr(base_ts, "_start") and hasattr(base_ts, "_stop"):
                r_start = int(base_ts._start)
                r_stop = int(base_ts._stop)
                span = max(1, r_stop - r_start)
                per_rank_consumed = total_consumed // max(1, dist_ctx.world_size)
                pos = r_start + (per_rank_consumed % span)
            else:
                pos = total_consumed
            if hasattr(train_stream, "seek"):
                train_stream.seek(pos)
            run.log_line(f"跨拓扑/旧代数据位置已重映射：按已训 {start_step} 步续点（本卡流位置 {pos:,}）")
        if long_book_stream is not None:
            lb_saved = old_state.get("long_book_state") if isinstance(old_state, dict) else None
            if isinstance(lb_saved, dict):
                long_book_stream.load_state_dict(lb_saved)
            else:
                all_lb = [
                    st["long_book_state"]
                    for st in extract_all_rank_data_states(payload.get("data_state"))
                    if isinstance(st.get("long_book_state"), dict)
                ]
                if all_lb:
                    lb_info = long_book_stream.load_state_from_ranks(all_lb)
                    run.log_line(f"[tier1-long] 长书流续训重分片：{lb_info}")
            sched_saved = old_state.get("long_scheduler_state") if isinstance(old_state, dict) else None
            if long_scheduler is not None and isinstance(sched_saved, dict):
                long_scheduler.load_state_dict(sched_saved)
        if dist_ctx.is_main:
            restore_rng(payload["rng"])
        else:
            seed_all(cfg.train.seed + dist_ctx.rank * 1009 + start_step)
        run.log_line(f"从检查点恢复：{ckpt_path.name}（已完成 {start_step} 步）")
        if plan_diffs:
            run.log_line("训练计划已变更（延长）：" + "；".join(plan_diffs))
        run.log_metrics({"event": "resume", "step": start_step, "checkpoint": ckpt_path.name})
        if plan_diffs:
            run.log_metrics({"event": "extend", "step": start_step, "diffs": plan_diffs})
    elif dist_ctx.distributed and not dist_ctx.is_main:
        # 权重初始化一致后，其余卡错开 RNG 以保证 2% 破局/5% 探索/15% Drop 样本独立性
        seed_all(cfg.train.seed + dist_ctx.rank * 1009)

    model = wrap_ddp_model(
        raw_model,
        dist_ctx,
        bucket_cap_mb=64.0,
        gradient_as_bucket_view=True,
        find_unused_parameters=False,
    )
    if dist_ctx.distributed and bool(getattr(cfg.train, "ddp_bf16_compress", False)):
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
        if hasattr(model, "register_comm_hook"):
            model.register_comm_hook(state=None, hook=bf16_compress_hook)
            run.log_line("[ddp] 已注册 bf16_compress_hook 梯度通信压缩钩子")

    loop_omni_cfg = _get_loop_cfg(cfg)
    is_v3_arch = (cfg.model.arch == "loop_omni_v3")
    is_v4_arch = (cfg.model.arch == "loop_omni_v4") or _is_loop_omni_v4_model(raw_model)
    is_loop_arch = cfg.model.arch in ("loop_omni", "loop_omni_v3", "loop_omni_v4") or is_v4_arch
    v3_native_adaptive = bool(is_v3_arch and loop_omni_cfg.get("enable_core_skip", False))
    v4_native_adaptive = bool(is_v4_arch and loop_omni_cfg.get("enable_core_skip", False))
    is_native_adaptive = v3_native_adaptive or v4_native_adaptive
    pareto_beta_prob = float(getattr(cfg.train, "pareto_beta_prob", 0.20))
    pareto_beta_min = float(getattr(cfg.train, "pareto_beta_min", 0.2))
    pareto_beta_max = float(getattr(cfg.train, "pareto_beta_max", 2.0))
    pareto_beta_hot_min, pareto_beta_hot_max = _pareto_beta_hot_bounds(
        pareto_beta_min, pareto_beta_max
    )
    pareto_start_step = (
        min(500, max(1, int(cfg.train.warmup_steps) // 2))
        if total_steps > 50
        else 0
    )
    loop_max_steps_val = int(loop_omni_cfg.get("loop_max_steps", 8))
    loop_target_depth_val = float(loop_omni_cfg.get("loop_target_depth", 2.5))
    loop_warmup_depth_val = float(loop_omni_cfg.get("loop_warmup_depth", 4.0))
    loop_warmup_steps_val = int(loop_omni_cfg.get("loop_warmup_steps", 1000))
    loop_min_mod_depth_val = float(loop_omni_cfg.get("loop_min_mod_depth", 0.15))
    last_adaptive_r = int(round(loop_target_depth_val))
    default_pre_l = 3 if is_v4_arch else (2 if is_v3_arch else 4)
    default_coda_l = 1 if is_v4_arch else (2 if is_v3_arch else 4)
    bias_clamp_val = float(getattr(getattr(raw_model, "cfg", None), "bias_clamp", 2.0))
    prelude_layers_val = int(loop_omni_cfg.get("prelude_layers", default_pre_l))
    core_layers_val = int(loop_omni_cfg.get("core_layers", 4))
    coda_layers_val = int(loop_omni_cfg.get("coda_layers", default_coda_l))
    loop_steps_val = int(loop_omni_cfg.get("loop_steps", 1))
    loop_train_min = int(loop_omni_cfg.get("loop_train_min", 0))
    loop_train_max = int(loop_omni_cfg.get("loop_train_max", 0))
    loop_train_peak = int(loop_omni_cfg.get("loop_train_peak", 0))
    loop_train_decay = float(loop_omni_cfg.get("loop_train_decay", 0.0))
    muon_clip_tau_val = float(loop_omni_cfg.get("muon_clip_tau", 0.0))
    use_random_loop_steps = bool(
        is_loop_arch
        and not is_native_adaptive
        and loop_train_min > 0
        and loop_train_max > loop_train_min
    )
    loop_probs = (
        _build_geometric_loop_probs(
            loop_train_min, loop_train_max, loop_train_decay, peak=loop_train_peak,
        )
        if (use_random_loop_steps and loop_train_decay > 0.0)
        else None
    )

    precision_note = "（矩阵乘 FP8 实验）" if cfg.train.compute == "fp8" else ""
    run.log_line(f"配置 {cfg.name} | 设备 {device} | 计算精度 {compute_dtype}{precision_note}"
                 + (f" | DDP world_size={dist_ctx.world_size}" if dist_ctx.distributed else ""))
    num_params_fn = getattr(raw_model, "num_params", None)
    num_scaling_fn = getattr(raw_model, "num_scaling_params", None)
    total_p = int(num_params_fn()) if callable(num_params_fn) else sum(p.numel() for p in raw_model.parameters())
    scale_p = int(num_scaling_fn()) if callable(num_scaling_fn) else total_p
    run.log_line(f"模型参数 {total_p:,}（推导基准 {scale_p:,}）")
    if cfg.train.optimizer == "normuon":
        run.log_line(f"[optim] {format_optimizer_ledger(optimizer)}")
    if is_loop_arch:
        if v4_native_adaptive:
            run.log_line(
                f"[{cfg.model.arch}] 原生逐词自适应深度 R∈[0, {loop_max_steps_val}] "
                f"(target={loop_target_depth_val}, warmup={loop_warmup_depth_val}->{loop_target_depth_val}/{loop_warmup_steps_val}s) "
                f"| Pareto β_compute∈[{pareto_beta_min}, {pareto_beta_max}] (β_cold/hot/bw=1.0 几何零训练) "
                f"prob={pareto_beta_prob:.2f} start_step={pareto_start_step}"
            )
        elif v3_native_adaptive:
            run.log_line(
                f"[{cfg.model.arch}] 原生逐词自适应深度 R∈[0, {loop_max_steps_val}] "
                f"(target={loop_target_depth_val}, warmup={loop_warmup_depth_val}->{loop_target_depth_val}/{loop_warmup_steps_val}s, "
                f"floor={loop_min_mod_depth_val})"
            )
        else:
            if loop_probs is not None:
                r_vals = torch.arange(loop_train_min, loop_train_max + 1, dtype=torch.float64)
                mean_r = float((r_vals * loop_probs).sum().item())
                if loop_train_peak > 0:
                    loop_desc = (
                        f"峰值={loop_train_peak} 对称衰减 [{loop_train_min}, {loop_train_max}] "
                        f"(decay={loop_train_decay}, E[R]={mean_r:.2f})"
                    )
                else:
                    loop_desc = (
                        f"峰值=1 几何递减 [{loop_train_min}, {loop_train_max}] "
                        f"(decay={loop_train_decay}, E[R]={mean_r:.2f})"
                    )
            elif use_random_loop_steps:
                loop_desc = f"随机循环 [{loop_train_min}, {loop_train_max}] (基准 {loop_steps_val})"
            else:
                loop_desc = f"固定循环 {loop_steps_val}"
            run.log_line(f"[{cfg.model.arch}] {loop_desc} | muon_clip_tau={muon_clip_tau_val}")
    run.log_line(f"数据 train {data['train_tokens']:,} / val {data['val_tokens']:,} token")
    run.log_line(f"训练 {total_steps} 步 × {cfg.train.batch_tokens} token"
                 f"（micro {micro} × local_accum {local_accum} × world {dist_ctx.world_size}）")

    # 学习率取用函数：默认原曲线原坐标；计划变更 / 跨卡数续训时交由 _build_lr_schedule 衔接
    lr_sched_name = str(getattr(cfg.train, "lr_schedule", "linear")).lower()
    lr_at, wsd_plateau_end, lr_note = _build_lr_schedule(
        cfg.train,
        start_step=start_step,
        plan_diffs=plan_diffs,
        saved_num_steps=saved_num_steps,
    )
    if lr_note:
        run.log_line(lr_note)

    timer = Timer(device)
    is_wddm_8gb = False
    if device.type == "cuda":
        total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        is_wddm_8gb = (os.name == "nt" and total_vram_gib <= 9.0)

    def _empty_cuda_cache(*, force: bool = False) -> None:
        if device.type == "cuda" and (force or is_wddm_8gb or not dist_ctx.distributed):
            torch.cuda.empty_cache()

    def _get_local_data_state() -> dict:
        base_st: dict = {}
        if hasattr(prefetcher, "state") and callable(prefetcher.state):
            st = prefetcher.state()
            if isinstance(st, dict):
                base_st = st
        elif hasattr(prefetcher, "state_dict") and callable(prefetcher.state_dict):
            st = prefetcher.state_dict()
            if isinstance(st, dict):
                base_st = st
        elif hasattr(train_stream, "state") and callable(train_stream.state):
            st = train_stream.state()
            if isinstance(st, dict):
                base_st = st
        elif hasattr(train_stream, "state_dict") and callable(train_stream.state_dict):
            st = train_stream.state_dict()
            if isinstance(st, dict):
                base_st = st
        if long_book_stream is not None:
            base_st = dict(base_st)
            base_st["long_book_state"] = long_book_stream.state_dict()
            if long_scheduler is not None:
                base_st["long_scheduler_state"] = long_scheduler.state_dict()
        return base_st

    last_v3_eval_checks: dict[str, Any] = {}

    def do_eval(step: int) -> float:
        nonlocal last_v3_eval_checks
        last_v3_eval_checks = {}
        bpb_val = float("nan")
        if is_mm_v3:
            if dist_ctx.is_main:
                with _preserve_v3_probes(raw_model):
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
                    bpb_val = _evaluate_mm_v3_bpb(raw_model, eval_batches_list, token_bytes)
                    if is_v4_arch:
                        last_v3_eval_checks = _run_v4_eval_checks(
                            raw_model,
                            eval_batches_list[0] if eval_batches_list else None,
                            v3_or_v2_cfg,
                        )
                    else:
                        last_v3_eval_checks = _run_v3_eval_checks(
                            raw_model,
                            eval_batches_list[0] if eval_batches_list else None,
                            v3_or_v2_cfg,
                        )
            if dist_ctx.distributed:
                bpb_val = float(broadcast_object(bpb_val, src=0))
                last_v3_eval_checks = broadcast_object(last_v3_eval_checks, src=0) or {}
                ddp_barrier()
        elif dist_ctx.distributed:
            if dist_ctx.is_main:
                with _preserve_v3_probes(raw_model):
                    batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
                    bpb_val = evaluate_bpb(raw_model, batches, token_bytes)
                    if is_v4_arch and batches:
                        last_v3_eval_checks = _run_v4_eval_checks(raw_model, batches[0], v3_or_v2_cfg)
                    elif is_v3_arch and batches:
                        last_v3_eval_checks = _run_v3_eval_checks(raw_model, batches[0], v3_or_v2_cfg)
            bpb_val = float(broadcast_object(bpb_val, src=0))
            last_v3_eval_checks = broadcast_object(last_v3_eval_checks, src=0) or {}
            ddp_barrier()
        else:
            # 评估集大小 = eval_batches × EVAL_BATCH_ROWS（固定行数，与 micro 无关）
            with _preserve_v3_probes(raw_model):
                batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
                bpb_val = evaluate_bpb(raw_model, batches, token_bytes)
                if is_v4_arch and batches:
                    last_v3_eval_checks = _run_v4_eval_checks(raw_model, batches[0], v3_or_v2_cfg)
                elif is_v3_arch and batches:
                    last_v3_eval_checks = _run_v3_eval_checks(raw_model, batches[0], v3_or_v2_cfg)

        ev_rec: dict[str, Any] = {"event": "eval", "step": step, "val_bpb": bpb_val}
        if last_v3_eval_checks:
            ev_rec.update(last_v3_eval_checks)
        extra_str = ""
        if "raw_leak_check_max_diff" in last_v3_eval_checks:
            extra_str = (
                f" | raw_leak_diff={last_v3_eval_checks['raw_leak_check_max_diff']:.2e}"
                f"(pass={last_v3_eval_checks.get('raw_leak_check_passed')})"
            )
        if "beta_sweep_depths" in last_v3_eval_checks:
            bs_d = last_v3_eval_checks["beta_sweep_depths"]
            extra_str += (
                f" | beta_depth(2/1/0.5/0.2)={bs_d.get('2.0')}/{bs_d.get('1.0')}/"
                f"{bs_d.get('0.5')}/{bs_d.get('0.2')}"
                f"(fin={last_v3_eval_checks.get('beta_sweep_finite')})"
            )
        run.log_line(f"[eval] step {step} | val bpb {bpb_val:.4f}{extra_str}")
        run.log_metrics(ev_rec)
        _empty_cuda_cache()
        if last_v3_eval_checks.get("raw_leak_check_passed") is False:
            abort_with_checkpoint(
                step,
                [f"G=16 vs G=1 原文表因果零泄漏抽检失败: max_diff={last_v3_eval_checks.get('raw_leak_check_max_diff')}"],
                ev_rec,
            )
        return bpb_val

    def do_sample(step: int) -> None:
        if dist_ctx.is_main:
            with _preserve_v3_probes(raw_model):
                t_samp0 = time.perf_counter()
                prompts = cfg.eval.sample_prompts
                samples_dir = run.run_dir / "samples"
                if len(prompts) > 1 and hasattr(raw_model, "generate_batch"):
                    raw_model.eval()
                    try:
                        prompt_ids = [tokenizer.encode(p) or [tokenizer.bos_id] for p in prompts]
                        out_seqs = raw_model.generate_batch(
                            prompt_ids,
                            max_new_tokens=SAMPLE_MAX_NEW_TOKENS,
                            temperature=SAMPLE_TEMPERATURE,
                            top_k=SAMPLE_TOP_K,
                            repetition_penalty=SAMPLE_REPETITION_PENALTY,
                            no_repeat_ngram_size=SAMPLE_NO_REPEAT_NGRAM_SIZE,
                            device=device,
                        )
                        lines = [
                            f"### prompt {i}: {prompt!r}\n{tokenizer.decode(seq)}\n"
                            for i, (prompt, seq) in enumerate(zip(prompts, out_seqs))
                        ]
                        samples_dir.mkdir(parents=True, exist_ok=True)
                        path = samples_dir / f"step_{step:06d}.txt"
                        path.write_text("\n".join(lines), encoding="utf-8")
                    finally:
                        raw_model.train()
                else:
                    path = sample_and_save(raw_model, tokenizer, prompts,
                                           device, samples_dir, step)
                samp_sec = time.perf_counter() - t_samp0
                run.log_line(f"[sample] step {step} -> {path.name} ({samp_sec:.2f}s)")
                run.log_metrics({"event": "sample", "step": step, "file": path.name, "elapsed_sec": round(samp_sec, 3)})
        if dist_ctx.distributed:
            ddp_barrier()
        _empty_cuda_cache()

    last_saved = start_step if resume else 0

    def save_step(
        step_done: int,
        *,
        data_state_override: dict | None = None,
        filename: str | None = None,
        event_name: str = "ckpt",
        update_last_saved: bool = True,
        skip_gather: bool = False,
    ) -> None:
        """保存一次检查点（DDP 收集全部卡数据游标并仅 rank 0 原子写）。"""
        nonlocal last_saved
        local_ds = data_state_override if data_state_override is not None else _get_local_data_state()
        if skip_gather or not dist_ctx.distributed:
            ds_global = dict(local_ds) if not dist_ctx.distributed else {
                "kind": "ddp-sharded-state",
                "world_size": int(dist_ctx.world_size),
                "ranks": [dict(local_ds)],
            }
        else:
            ds_global = gather_data_states(local_ds, dist_ctx)

        ds_global = dict(ds_global)
        ds_global["tokens_seen"] = int(
            tokens_seen_at_start + max(0, int(step_done) - int(start_step)) * int(cfg.train.batch_tokens)
        )
        if resolved_target_total_tokens != int(cfg.train.total_tokens):
            ds_global["target_total_tokens"] = int(resolved_target_total_tokens)

        if dist_ctx.is_main:
            fname = filename if filename is not None else checkpoint_name(step_done)
            path = run.run_dir / "checkpoints" / fname
            save_checkpoint(path, step=step_done, model=raw_model, optimizer=optimizer,
                            data_state=ds_global, cfg=cfg, tokenizer=tokenizer)
            run.log_line(f"[{event_name}] step {step_done} -> {path.name}")
            run.log_metrics({"event": event_name, "step": step_done, "file": path.name})
        if update_last_saved:
            last_saved = step_done
        if dist_ctx.distributed and not skip_gather:
            ddp_barrier()
        _empty_cuda_cache()

    def abort_with_checkpoint(
        step_done: int,
        reasons: list[str],
        stats: dict[str, Any],
        *,
        data_state_override: dict | None = None,
    ) -> None:
        """Tier-3 自动熔断：落盘 step_XXXXXX_abort.pt，写 health_abort 事件并抛 HealthAbortError。"""
        nonlocal last_saved
        abort_path = run.run_dir / "checkpoints" / f"step_{step_done:06d}_abort.pt"
        ds = data_state_override if data_state_override is not None else _get_local_data_state()
        if dist_ctx.is_main:
            try:
                save_checkpoint(
                    abort_path, step=step_done, model=raw_model, optimizer=optimizer,
                    data_state=ds, cfg=cfg, tokenizer=tokenizer,
                )
                last_saved = step_done
            except Exception as exc:
                run.log_line(f"[health][ABORT] 熔断快照保存失败：{exc!r}")
                abort_path = None
            run.log_line(f"[health][ABORT] step {step_done} | {'; '.join(reasons)}")
            run.log_metrics({
                "event": "health_abort",
                "step": step_done,
                "reasons": reasons,
                "checkpoint": abort_path.name if abort_path is not None else None,
                "stats": stats,
            })
        else:
            last_saved = step_done
        _empty_cuda_cache()
        raise HealthAbortError(step_done, reasons, stats=stats, abort_checkpoint=abort_path)

    # ---- Tier-1 / Tier-2 滑动统计缓冲 ----
    has_diag = hasattr(raw_model, "diagnostic_stats")
    has_step_stats = hasattr(raw_model, "step_window_stats") or hasattr(raw_model, "pop_step_stats")
    has_v3_probes = is_v3_arch
    has_v4_probes = is_v4_arch
    has_adaptive_probes = has_v3_probes or has_v4_probes
    loss_window: deque[float] = deque(maxlen=50)
    grad_high_window: deque[int] = deque(maxlen=50)
    norm_tps_window: deque[float] = deque(maxlen=100)
    dt_per_layer_window: deque[float] = deque(maxlen=100)
    # 近期 ~100 步 MLA 峰值与 MuonClip 触发窗口：(prev_step_done, step_done, peak, triggers, steps)
    mla_history: deque[tuple[int, int, float, int, int]] = deque(maxlen=128)
    mla_last_pop_step = start_step
    consecutive_redlines = 0
    wddm_warn_last_step = -1000

    def _window_mla_summary(cur_step: int) -> tuple[float, float, int]:
        cutoff = cur_step - 100
        matched = [row for row in mla_history if row[0] >= cutoff and row[1] <= cur_step]
        if not matched:
            matched = [row for row in mla_history if row[1] > cutoff and row[1] <= cur_step]
        peak = 0.0
        trigs = 0
        steps_cnt = 0
        for _, _, pk, tr, sc in matched:
            peak = max(peak, pk)
            trigs += tr
            steps_cnt += sc
        rate = (trigs / steps_cnt) if steps_cnt > 0 else 0.0
        return peak, rate, steps_cnt

    def _collect_tier1_mla(step_done: int) -> dict[str, float | int] | None:
        nonlocal mla_last_pop_step
        if not has_step_stats:
            return None
        if hasattr(raw_model, "step_window_stats"):
            s = raw_model.step_window_stats(reset=True)
        else:
            s = raw_model.pop_step_stats()
        mla_history.append((
            mla_last_pop_step,
            step_done,
            float(s["mla_max_logit_peak"]),
            int(s["muon_clip_triggers"]),
            int(s["muon_clip_steps"]),
        ))
        mla_last_pop_step = step_done
        return s

    def do_health_probe(step_done: int, loss_val: float, grad_norm_val: float) -> dict[str, Any]:
        nonlocal consecutive_redlines

        if is_v4_arch and not has_diag:
            v4_probes = _extract_v3_probes(raw_model, dist_ctx)
            _fill_missing_v4_page_metrics(raw_model, v4_probes)
            if last_v3_eval_checks:
                v4_probes.update(last_v3_eval_checks)
            verdict = evaluate_v4_health_probe(
                v4_probes,
                step_done=step_done,
                warmup_steps=cfg.train.warmup_steps,
                v4_cfg=v3_or_v2_cfg,
                loss_val=loss_val,
                grad_norm_val=grad_norm_val,
            )
            record = {
                "event": "health",
                "step": step_done,
                "status": verdict["status"],
                **v4_probes,
                "loss": round(loss_val, 6) if math.isfinite(loss_val) else loss_val,
                "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else grad_norm_val,
                "warnings": verdict["warnings"],
                "redlines": verdict["redlines"],
                "criticals": verdict["criticals"],
            }
            run.log_metrics(record)
            run.log_line(
                f"[health-v4] step {step_done} | status={verdict['status']} | "
                f"{_format_v4_probe_summary(v4_probes)} | "
                f"kda_be_max={v4_probes.get('kda_beta_e_max', '-')}"
            )
            if verdict["criticals"]:
                abort_with_checkpoint(step_done, verdict["criticals"], record)
            if verdict["redlines"]:
                if step_done >= cfg.train.warmup_steps:
                    consecutive_redlines += 1
                    if consecutive_redlines >= 2:
                        abort_with_checkpoint(
                            step_done,
                            [f"连续 {consecutive_redlines} 次红线越界: " + "; ".join(verdict["redlines"])],
                            record,
                        )
            else:
                consecutive_redlines = 0
            return record

        if is_v3_arch and not has_diag:
            v3_probes = _extract_v3_probes(raw_model, dist_ctx)
            if last_v3_eval_checks:
                v3_probes.update(last_v3_eval_checks)
            verdict = evaluate_v3_health_probe(
                v3_probes,
                step_done=step_done,
                warmup_steps=cfg.train.warmup_steps,
                v3_cfg=v3_or_v2_cfg,
                loss_val=loss_val,
                grad_norm_val=grad_norm_val,
            )
            record = {
                "event": "health",
                "step": step_done,
                "status": verdict["status"],
                **v3_probes,
                "loss": round(loss_val, 6) if math.isfinite(loss_val) else loss_val,
                "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else grad_norm_val,
                "warnings": verdict["warnings"],
                "redlines": verdict["redlines"],
                "criticals": verdict["criticals"],
            }
            run.log_metrics(record)
            slot_l5 = v3_probes.get("slot_hard_rate_l5", v3_probes.get("slot_hard_rate_L5", "n/a"))
            slot_l7 = v3_probes.get("slot_hard_rate_l7", v3_probes.get("slot_hard_rate_L7", "n/a"))
            run.log_line(
                f"[health-v3] step {step_done} | status={verdict['status']} | "
                f"depth(all/t/v/a)={v3_probes.get('loop_depth_mean', 'n/a')}/"
                f"{v3_probes.get('loop_depth_mean_text', 'n/a')}/"
                f"{v3_probes.get('loop_depth_mean_vis', 'n/a')}/"
                f"{v3_probes.get('loop_depth_mean_aud', 'n/a')} | "
                f"slot(L5/L7)={slot_l5}/{slot_l7} | "
                f"sat(s/l)={v3_probes.get('slot_gate_tanh_saturation_frac', 'n/a')}/"
                f"{v3_probes.get('loop_gate_tanh_saturation_frac', 'n/a')} | "
                f"ovf={v3_probes.get('slot_overflow_count', 'n/a')} | "
                f"lam(l/s)={v3_probes.get('lambda_loop', 'n/a')}/{v3_probes.get('lambda_slot', 'n/a')} | "
                f"b(l/s)={v3_probes.get('b_loop', 'n/a')}/{v3_probes.get('b_slot_mean', 'n/a')} | "
                f"g_raw={v3_probes.get('g_raw_mean', 'n/a')}"
            )
            if verdict["criticals"]:
                abort_with_checkpoint(step_done, verdict["criticals"], record)
            if verdict["redlines"]:
                if step_done >= cfg.train.warmup_steps:
                    consecutive_redlines += 1
                    if consecutive_redlines >= 2:
                        abort_with_checkpoint(
                            step_done,
                            [f"连续 {consecutive_redlines} 次红线越界: " + "; ".join(verdict["redlines"])],
                            record,
                        )
            else:
                consecutive_redlines = 0
            return record

        # 直接从 val_stream 取 2 行固定验证样本（不调 take_eval_batches，不干扰评估行契约）
        val_stream.reset()
        diag_x, diag_y = val_stream.next_batch(2)
        # 关键时序：先调 diagnostic_stats 读取未清零的训练期 MLA 窗口统计，再由 _collect_tier1_mla 归档清零
        stats = raw_model.diagnostic_stats(diag_x, reset_moe_window=True)
        _collect_tier1_mla(step_done)

        # 多深度 bpb 增益与 2×/4× 外推观测（如 R=1->4, R=4->8, R=4->16）
        r_base = max(1, loop_steps_val)
        r_2x = 2 * r_base
        r_4x = 4 * r_base
        bpbs = _eval_loop_bpb_at_depths(
            raw_model, diag_x, diag_y, token_bytes, (1, r_base, r_2x, r_4x)
        )
        delta_bpb = round(bpbs[1] - bpbs[r_base], 6) if r_base > 1 else None
        extrap_delta_bpb = round(bpbs[r_base] - bpbs[r_2x], 6)
        extrap16_delta_bpb = round(bpbs[r_base] - bpbs[r_4x], 6)
        if delta_bpb is not None:
            stats["loop_depth_delta_bpb"] = delta_bpb
        stats["loop_extrap_delta_bpb"] = extrap_delta_bpb
        stats["loop_extrap16_delta_bpb"] = extrap16_delta_bpb

        win_peak, win_clip_rate, win_clip_steps = _window_mla_summary(step_done)
        stats["mla_max_logit_peak"] = round(max(float(stats.get("mla_max_logit_peak", 0.0)), win_peak), 4)
        if win_clip_steps > 0:
            stats["muon_clip_rate"] = round(win_clip_rate, 6)
        stats["muon_clip_window_steps"] = win_clip_steps
        stats["grad_norm"] = round(grad_norm_val, 4)
        stats["loss"] = round(loss_val, 6)
        grad_high_frac = (
            sum(grad_high_window) / len(grad_high_window)
            if grad_high_window
            else 0.0
        )
        stats["grad_high_frac_50"] = round(grad_high_frac, 6)
        stats["grad_high_window_steps"] = len(grad_high_window)
        if len(loss_window) >= 20:
            l_list = list(loss_window)
            stats["loss_std_50"] = round(statistics.pstdev(l_list), 6)
            jumps = sum(1 for a, b in zip(l_list, l_list[1:]) if abs(b - a) > 0.5)
            stats["loss_jump_frac_50"] = round(jumps / max(1, len(l_list) - 1), 6)

        progress = step_done / max(1, cfg.train.num_steps)
        verdict = evaluate_health_probe(
            stats,
            step_done=step_done,
            warmup_steps=cfg.train.warmup_steps,
            bias_clamp=bias_clamp_val,
            loop_steps=loop_steps_val,
            progress=progress,
            grad_high_frac_50=grad_high_frac,
        )
        status = verdict["status"]
        record = {
            "event": "health",
            "step": step_done,
            "status": status,
            **stats,
            "warnings": verdict["warnings"],
            "redlines": verdict["redlines"],
            "criticals": verdict["criticals"],
        }
        run.log_metrics(record)
        h_orth_v = stats.get("h_orth_ratio")
        h_orth_str = f"{float(h_orth_v):.3f}" if h_orth_v is not None else "n/a"
        depth_str = f"{delta_bpb:+.4f}" if delta_bpb is not None else "n/a"
        extrap_str = f"{extrap_delta_bpb:+.4f}"
        extrap16_str = f"{extrap16_delta_bpb:+.4f}"
        pkm_str = ""
        if "pkm_slot_active_ratio" in stats:
            pkm_str = (
                f" | pkm_act={float(stats['pkm_slot_active_ratio']):.2f} "
                f"mload={float(stats.get('pkm_slot_max_load', 0.0)):.2f}x "
                f"bmax={float(stats.get('pkm_bias_abs_max', 0.0)):.3f} "
                f"g={float(stats.get('pkm_gate_prelude', 0.0)):.2f}/{float(stats.get('pkm_gate_core_mean', 0.0)):.2f} "
                f"qcos={float(stats.get('pkm_adj_query_cos', 0.0)):.3f}"
            )
        run.log_line(
            f"[health] step {step_done} | status={status} | "
            f"core_rd={float(stats.get('core_rel_diff', 0.0)):.3f} h_orth={h_orth_str} | "
            f"gamma={stats.get('infi_gamma_r', [])} | "
            f"moe_act={float(stats.get('moe_core_active_ratio', 0.0)):.2f} "
            f"mload={float(stats.get('moe_core_max_load', 0.0)):.2f}x "
            f"bmax={float(stats.get('moe_bias_abs_max', 0.0)):.3f} "
            f"jacc={float(stats.get('moe_core_loop_jaccard', 0.0)):.2f} | "
            f"mla_pk={float(stats.get('mla_max_logit_peak', 0.0)):.1f} | "
            f"dbpb(1->R/R->2R/R->4R)={depth_str}/{extrap_str}/{extrap16_str}{pkm_str}"
        )
        _empty_cuda_cache()

        if verdict["criticals"]:
            abort_with_checkpoint(step_done, verdict["criticals"], stats)
        if verdict["redlines"]:
            if step_done >= cfg.train.warmup_steps:
                consecutive_redlines += 1
                if consecutive_redlines >= 2:
                    abort_with_checkpoint(
                        step_done,
                        [f"连续 {consecutive_redlines} 次红线越界: " + "; ".join(verdict["redlines"])],
                        stats,
                    )
        else:
            consecutive_redlines = 0
        return record

    final_bpb: float | None = None
    completed = start_step
    stopped = False
    had_error = False
    if is_mm_v3:
        prefetcher = train_stream
    else:
        prefetcher = AsyncCudaPrefetcher(train_stream, micro, device=device, num_buffers=4)
    try:
        forward_params = set(inspect.signature(raw_model.forward).parameters)
    except (TypeError, ValueError):
        forward_params = set()
    supports_grad_scale = ("grad_scale" in forward_params)
    use_kda_carry = bool(getattr(cfg.train, "kda_carry", False)) and ("kda_carry_state" in forward_params)
    supports_beta_cold = ("beta_cold" in forward_params)
    supports_beta_hot = ("beta_hot" in forward_params)
    supports_return_kda_carry = ("return_kda_carry" in forward_params)
    adaptive_l2_on = bool(loop_omni_cfg.get("enable_adaptive_l2_pages", True))
    short_kda_carry: dict[str, Any] | None = None
    long_kda_carry: dict[str, Any] | None = None
    if use_multi_lane or use_kda_carry:
        run.log_line(
            f"[tier1] multi_lane_batch={use_multi_lane} | kda_carry={use_kda_carry} | "
            f"adaptive_l2_pages={adaptive_l2_on if is_v4_arch else 'n/a'}"
        )

    cg_enabled = bool(
        use_cuda_graph
        and device.type == "cuda"
        and not dist_ctx.distributed
        and not is_mm_v3
        and not is_v3_arch
        and not is_v4_arch
        and not use_kda_carry
        and not use_long_books
        and cfg.train.compute != "fp8"
        and (total_steps - start_step) > 2
    )
    cg_runner = _CudaGraphMicroStep(
        raw_model,
        device=device,
        target_shape=(micro, cfg.model.sequence_len),
        accum=local_accum,
        enabled=cg_enabled,
        run=run,
        warmup_steps=2,
        max_graph_loop_steps=8,
    )
    micro_grad_scale = 1.0 / float(local_accum)

    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    cur_lr_mult_ref = [1.0]
    raw_post_step = getattr(raw_model, "post_step", None)
    if raw_post_step is not None:
        try:
            ps_params = inspect.signature(raw_post_step).parameters
            supports_reduce_fn = "reduce_fn" in ps_params
            supports_lr_mult = "lr_mult" in ps_params
        except (TypeError, ValueError):
            supports_reduce_fn = False
            supports_lr_mult = False
        post_step_reduce_fn = reduce_sum_tensor if is_v4_arch else reduce_mean_tensor
        if supports_reduce_fn and dist_ctx.distributed and supports_lr_mult:
            post_step_fn = lambda: raw_post_step(reduce_fn=post_step_reduce_fn, lr_mult=cur_lr_mult_ref[0])
        elif supports_reduce_fn and dist_ctx.distributed:
            post_step_fn = lambda: raw_post_step(reduce_fn=post_step_reduce_fn)
        elif supports_lr_mult:
            post_step_fn = lambda: raw_post_step(lr_mult=cur_lr_mult_ref[0])
        else:
            post_step_fn = raw_post_step
    else:
        post_step_fn = None
    use_folded_clip = bool(getattr(optimizer, "supports_grad_scale", False))

    use_async_cuda_readback = (device.type == "cuda")
    gpu_scalars: list[torch.Tensor] = []
    host_scalars: list[torch.Tensor] = []
    start_evts: list[torch.cuda.Event] = []
    end_evts: list[torch.cuda.Event] = []
    if use_async_cuda_readback:
        gpu_scalars = [torch.empty(2, dtype=torch.float32, device=device) for _ in range(2)]
        host_scalars = [torch.empty(2, dtype=torch.float32, pin_memory=True) for _ in range(2)]
        start_evts = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        end_evts = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    pending_step: dict[str, Any] | None = None
    defer_wddm_pause = False

    def _should_pause_graph_for_aux() -> bool:
        if device.type != "cuda" or not cg_runner.is_captured:
            return False
        return (torch.cuda.memory_reserved(device) / (1024 ** 3)) > 3.5

    def _run_with_graph_oom_fallback(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except torch.OutOfMemoryError:
            if device.type == "cuda" and cg_runner.is_captured:
                run.log_line("[cuda-graph] 辅助阶段 OOM，释放图池并清理缓存后重试")
                cg_runner.pause()
                _empty_cuda_cache(force=True)
                return fn(*args, **kwargs)
            raise

    def _finalize_step_record(
        meta: dict[str, Any],
        loss_val: float,
        grad_norm_val: float,
        dt: float,
        *,
        allow_pause_now: bool,
    ) -> tuple[float, float]:
        nonlocal wddm_warn_last_step, defer_wddm_pause, last_adaptive_r
        dt_safe = max(float(dt), 1e-6)
        tok_per_sec = cfg.train.batch_tokens / dt_safe
        step_done = int(meta["completed"])
        step_idx_0 = int(meta["step"])
        lr_now = float(meta["lr_now"])
        step_loop_steps_m = meta["step_loop_steps"]
        eff_layers = int(meta["eff_layers"])
        is_log_m = bool(meta["is_log_step"])
        ds_override = meta.get("data_state")

        step_record: dict[str, Any] = {
            "event": "step",
            "step": step_done,
            "loss": loss_val,
            "lr": lr_now,
            "tok_per_sec": tok_per_sec,
            "epoch": int(meta["epoch"]),
            "dt_s": dt_safe,
            "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
        }
        if lr_sched_name in ("wsd", "cosine"):
            step_record["lr_phase"] = lr_phase(step_idx_0, cfg.train)
        if is_native_adaptive:
            step_record["loop_steps"] = last_adaptive_r
        elif is_loop_arch:
            eff_r = step_loop_steps_m if step_loop_steps_m is not None else loop_steps_val
            step_record["loop_steps"] = eff_r

        # Tier-1 WDDM 显存与外部抢占监控（纯分配器查询，按等效层数归一化）
        if device.type == "cuda":
            vram_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
            vram_res = torch.cuda.memory_reserved(device) / (1024 ** 3)
            step_record["vram_alloc_gib"] = round(vram_alloc, 3)
            step_record["vram_res_gib"] = round(vram_res, 3)
            if is_wddm_8gb:
                wddm = _assess_wddm_step(
                    dt_s=dt_safe,
                    tok_per_sec=tok_per_sec,
                    eff_layers=eff_layers,
                    vram_res_gib=vram_res,
                    norm_tps_window=norm_tps_window,
                    dt_per_layer_window=dt_per_layer_window,
                )
                if wddm["vram_warn"]:
                    step_record["vram_warn"] = True
                if wddm["wddm_paging_risk"]:
                    step_record["wddm_paging_risk"] = True
                    if step_done - wddm_warn_last_step >= max(1, cfg.train.log_every):
                        wddm_warn_last_step = step_done
                        run.log_line(
                            f"[WDDM-PAGING-RISK] step {step_done} | reserved={vram_res:.2f} GiB "
                            f"alloc={vram_alloc:.2f} GiB | L_eff={eff_layers} {tok_per_sec:,.0f} tok/s — 强制清理缓存"
                        )
                    if allow_pause_now:
                        cg_runner.pause()
                        _empty_cuda_cache(force=True)
                    else:
                        # 图复放已在流上排队：延迟至本步末尾同步后再释放图池，避免释放正在执行的图内存
                        defer_wddm_pause = True
                if wddm["ext_gpu_contention"]:
                    step_record["ext_gpu_contention"] = True
                    run.log_line(
                        f"[WDDM-EXT-CONTENTION] step {step_done} | dt={dt_safe:.1f}s "
                        f"(med≈{wddm['med_dt']:.2f}s, L_eff={eff_layers}) | "
                        f"reserved={vram_res:.2f} GiB alloc={vram_alloc:.2f} GiB — 外部进程抢占 GPU/显存"
                    )
                else:
                    norm_tps_window.append(wddm["norm_tps"])
                    dt_per_layer_window.append(wddm["dt_per_layer"])

        if math.isfinite(loss_val):
            loss_window.append(loss_val)
        if math.isfinite(grad_norm_val):
            grad_high_window.append(1 if grad_norm_val > 15.0 else 0)

        if is_log_m and has_step_stats:
            s1 = _collect_tier1_mla(step_done)
            if s1 is not None:
                step_record["mla_max_logit_peak"] = round(float(s1["mla_max_logit_peak"]), 3)
                step_record["muon_clip_triggers"] = int(s1["muon_clip_triggers"])
                if float(s1["mla_max_logit_peak"]) > 200.0:
                    run.log_metrics(step_record)
                    abort_with_checkpoint(
                        step_done,
                        [f"mla_max_logit_peak={float(s1['mla_max_logit_peak']):.2f} > 200"],
                        {"mla_max_logit_peak": float(s1["mla_max_logit_peak"]), "loss": loss_val},
                        data_state_override=ds_override,
                    )

        v3_probe_str = ""
        if is_log_m and has_v4_probes:
            v4_probes = _extract_v3_probes(raw_model, dist_ctx)
            _fill_missing_v4_page_metrics(raw_model, v4_probes)
            if v4_probes:
                step_record.update(v4_probes)
                if v4_native_adaptive:
                    ld_m = v4_probes.get("depth_mean", v4_probes.get("loop_depth_mean"))
                    if isinstance(ld_m, (int, float)) and math.isfinite(float(ld_m)):
                        last_adaptive_r = int(round(float(ld_m)))
                        step_record["loop_steps"] = last_adaptive_r
                        eff_layers = prelude_layers_val + core_layers_val * last_adaptive_r + coda_layers_val
                v3_probe_str = f" | {_format_v4_probe_summary(v4_probes)}"
        elif is_log_m and has_v3_probes:
            v3_probes = _extract_v3_probes(raw_model, dist_ctx)
            if v3_probes:
                step_record.update(v3_probes)
                if v3_native_adaptive:
                    ld_m = v3_probes.get("loop_depth_mean")
                    if isinstance(ld_m, (int, float)) and math.isfinite(float(ld_m)):
                        last_adaptive_r = int(round(float(ld_m)))
                        step_record["loop_steps"] = last_adaptive_r
                        eff_layers = prelude_layers_val + core_layers_val * last_adaptive_r + coda_layers_val
                slot_l5 = v3_probes.get("slot_hard_rate_l5", v3_probes.get("slot_hard_rate_L5", "-"))
                slot_l7 = v3_probes.get("slot_hard_rate_l7", v3_probes.get("slot_hard_rate_L7", "-"))
                v3_probe_str = (
                    f" | depth(all/t/v/a)={v3_probes.get('loop_depth_mean', '-')}/"
                    f"{v3_probes.get('loop_depth_mean_text', '-')}/"
                    f"{v3_probes.get('loop_depth_mean_vis', '-')}/"
                    f"{v3_probes.get('loop_depth_mean_aud', '-')}"
                    f" slot(L5/L7)={slot_l5}/{slot_l7}"
                    f" sat(s/l)={v3_probes.get('slot_gate_tanh_saturation_frac', '-')}/"
                    f"{v3_probes.get('loop_gate_tanh_saturation_frac', '-')}"
                    f" ovf={v3_probes.get('slot_overflow_count', '-')}"
                    f" lam(l/s)={v3_probes.get('lambda_loop', '-')}/{v3_probes.get('lambda_slot', '-')}"
                    f" b(l/s)={v3_probes.get('b_loop', '-')}/{v3_probes.get('b_slot_mean', '-')}"
                    f" g_raw={v3_probes.get('g_raw_mean', '-')}"
                )

        run.log_metrics(step_record)
        if is_log_m:
            vram_str = f" | vram={step_record.get('vram_alloc_gib', 0.0):.2f}G" if device.type == "cuda" else ""
            run.log_line(f"step {step_done}/{total_steps} | loss {loss_val:.4f} | "
                         f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s{vram_str}{v3_probe_str}")

        # Tier-1 致命数值熔断（NaN/Inf 立即落盘退出）
        if not math.isfinite(loss_val) or not math.isfinite(grad_norm_val):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            abort_with_checkpoint(
                step_done,
                [f"数值溢出 loss={loss_val}, grad_norm={grad_norm_val}"],
                {"loss": loss_val, "grad_norm": grad_norm_val},
                data_state_override=ds_override,
            )
        return loss_val, grad_norm_val

    def _flush_pending_step(*, allow_pause_now: bool) -> tuple[float, float] | None:
        nonlocal pending_step
        if pending_step is None:
            return None
        meta = pending_step
        pending_step = None
        pslot = int(meta["slot"])
        end_evts[pslot].synchronize()
        dt_p = max(float(start_evts[pslot].elapsed_time(end_evts[pslot])) / 1000.0, 1e-6)
        loss_p = float(host_scalars[pslot][0].item()) / local_accum
        gn_p = float(host_scalars[pslot][1].item())
        return _finalize_step_record(
            meta, loss_p, gn_p, dt_p, allow_pause_now=allow_pause_now,
        )

    try:
        for step in range(start_step, total_steps):
            cur_lr_mult_ref[0] = float(lr_at(step))
            set_lr(optimizer, cur_lr_mult_ref[0])
            step_in_run = step - start_step
            slot = step_in_run & 1

            if is_v3_arch or is_v4_arch:
                step_loop_steps = None
            else:
                step_loop_steps = (
                    sync_loop_steps(
                        r_min=loop_train_min,
                        r_max=loop_train_max,
                        probs=loop_probs,
                        fixed_r=None,
                        device=device,
                    )
                    if use_random_loop_steps
                    else None
                )

            if use_async_cuda_readback and pending_step is not None and cg_runner.enabled:
                # 首次捕获新 R 的图会触发流同步：提前清空上一步挂起读回，避免中段 WDDM 冲突
                will_capture_new = (
                    not cg_runner.failed
                    and step_in_run >= cg_runner.warmup_steps
                    and (
                        cg_runner.max_graph_loop_steps is None
                        or step_loop_steps is None
                        or step_loop_steps <= cg_runner.max_graph_loop_steps
                    )
                    and step_loop_steps not in cg_runner.graphs
                )
                if will_capture_new:
                    _flush_pending_step(allow_pause_now=True)

            optimizer.zero_grad(set_to_none=cg_runner.zero_grad_set_to_none)
            if use_async_cuda_readback:
                start_evts[slot].record()
            else:
                timer.start()
            loss_acc.zero_()

            step_r_list: list[int] = []
            short_mb_toks = int(micro) * int(cfg.model.sequence_len)
            local_step_toks = int(local_accum) * short_mb_toks
            mb_plan: list[tuple[str, int]] = (
                long_scheduler.next_step_plan()
                if long_scheduler is not None
                else [("short", short_mb_toks)] * local_accum
            )
            total_mbs = len(mb_plan)
            completed_cur = step + 1
            is_log_step_cur = (step % cfg.train.log_every == 0 or step == total_steps - 1)
            need_eval_cur = (completed_cur % cfg.eval.eval_every == 0 or step == total_steps - 1)
            is_warmup_probe_cur = (cfg.train.warmup_steps > 0 and completed_cur == cfg.train.warmup_steps)
            need_health_cur = bool((has_diag or has_adaptive_probes) and (need_eval_cur or is_warmup_probe_cur))
            step_had_nominal = False

            for mb_idx, (mb_kind, mb_tokens) in enumerate(mb_plan):
                mb_grad_scale = float(mb_tokens) / float(local_step_toks)
                mb_loss_alpha = float(mb_tokens) / float(short_mb_toks)
                long_doc_id_t: torch.Tensor | None = None
                lane_cont_t: torch.Tensor | None = None

                if mb_kind == "long":
                    assert long_book_stream is not None
                    lx, ly, long_doc_id_t, lane_cont_t = long_book_stream.next_batch(1)
                    batch: Any = (lx, ly)
                elif is_mm_v3:
                    batch = prefetcher.next_batch(micro) if hasattr(prefetcher, "next_batch") else next(prefetcher)
                    batch = _move_batch_to_device(batch, device)
                    if isinstance(batch, dict):
                        lc_b = batch.get("lane_continued")
                        if torch.is_tensor(lc_b):
                            lane_cont_t = lc_b.to(device=device, dtype=torch.bool, non_blocking=True)
                else:
                    batch = prefetcher.next_batch(micro)
                    lc_np = getattr(prefetcher, "last_lane_continued", None)
                    if lc_np is None:
                        lc_np = getattr(train_stream, "last_lane_continued", None)
                    if lc_np is not None:
                        lane_cont_t = torch.from_numpy(lc_np).to(
                            device=device, dtype=torch.bool, non_blocking=True
                        )

                if (
                    mb_kind == "short"
                    and not is_v3_arch
                    and not is_v4_arch
                    and not is_mm_v3
                    and not dist_ctx.distributed
                    and not use_kda_carry
                    and not use_long_books
                ):
                    x, y = batch
                    cg_runner.run_micro_step(
                        x, y, loss_acc,
                        step_index=step_in_run, mb_index=mb_idx,
                        loop_steps=step_loop_steps,
                    )
                else:
                    mb_r = step_loop_steps
                    mb_extra_kw: dict[str, Any] = {}
                    reset_dual_after = False
                    if is_v4_arch:
                        if v4_native_adaptive:
                            mb_r = None
                        else:
                            mb_r = loop_steps_val
                        if mb_r is not None:
                            step_r_list.append(int(mb_r))
                        pareto_kw, mb_is_pareto, reset_dual_after = _plan_v4_microbatch_pareto(
                            seed=cfg.train.seed,
                            step=step,
                            mb_idx=mb_idx,
                            total_mbs=total_mbs,
                            pareto_beta_prob=pareto_beta_prob,
                            pareto_start_step=pareto_start_step,
                            pareto_beta_min=pareto_beta_min,
                            pareto_beta_max=pareto_beta_max,
                            adaptive_l2_on=adaptive_l2_on,
                            supports_beta_cold=supports_beta_cold,
                            supports_beta_hot=supports_beta_hot,
                            is_log_step=is_log_step_cur,
                            need_health=need_health_cur,
                            log_every=cfg.train.log_every,
                            is_first_step=(step == start_step),
                            step_had_nominal=step_had_nominal,
                        )
                        if not mb_is_pareto:
                            step_had_nominal = True
                        mb_extra_kw.update(pareto_kw)
                    elif is_v3_arch:
                        if v3_native_adaptive:
                            mb_r = None
                        elif use_random_loop_steps:
                            mb_r = sync_loop_steps(
                                r_min=loop_train_min,
                                r_max=loop_train_max,
                                probs=loop_probs,
                                fixed_r=loop_steps_val,
                                device=device,
                            )
                        else:
                            mb_r = loop_steps_val
                        if mb_r is not None:
                            step_r_list.append(int(mb_r))

                    if mb_kind == "long":
                        assert long_doc_id_t is not None
                        active_carry = long_kda_carry if use_kda_carry else None
                        eff_carry_mask = (
                            lane_cont_t
                            if (use_kda_carry and active_carry is not None and lane_cont_t is not None)
                            else None
                        )
                        col0_rst = (
                            (~eff_carry_mask).unsqueeze(1)
                            if eff_carry_mask is not None
                            else torch.ones((long_doc_id_t.size(0), 1), dtype=torch.bool, device=device)
                        )
                        rst_long = torch.cat(
                            [col0_rst, long_doc_id_t[:, 1:] != long_doc_id_t[:, :-1]], dim=1
                        )
                        mb_extra_kw["doc_id"] = long_doc_id_t
                        mb_extra_kw["reset_mask"] = rst_long
                        if use_kda_carry:
                            mb_extra_kw["kda_carry_state"] = active_carry
                            mb_extra_kw["kda_carry_mask"] = eff_carry_mask
                            if supports_return_kda_carry:
                                mb_extra_kw["return_kda_carry"] = True
                    elif use_kda_carry:
                        active_carry = short_kda_carry
                        if isinstance(batch, dict):
                            eff_carry_mask = (
                                lane_cont_t
                                if (active_carry is not None and lane_cont_t is not None)
                                else None
                            )
                            doc_t = batch.get("doc_id")
                            if torch.is_tensor(doc_t):
                                col0_rst = (
                                    (~eff_carry_mask).unsqueeze(1)
                                    if eff_carry_mask is not None
                                    else torch.ones((doc_t.size(0), 1), dtype=torch.bool, device=device)
                                )
                                mb_extra_kw["reset_mask"] = torch.cat(
                                    [col0_rst, doc_t[:, 1:] != doc_t[:, :-1]], dim=1
                                )
                        else:
                            x_s = batch[0]
                            bos_id_val = getattr(tokenizer, "bos_id", None)
                            rst_s = (
                                (x_s == bos_id_val)
                                if bos_id_val is not None
                                else torch.zeros_like(x_s, dtype=torch.bool)
                            )
                            if active_carry is not None and lane_cont_t is not None:
                                eff_carry_mask = lane_cont_t & (~rst_s[:, 0])
                                rst_s[:, 0] = ~eff_carry_mask
                            else:
                                rst_s[:, 0] = True
                                eff_carry_mask = None
                            mb_extra_kw["reset_mask"] = rst_s
                            mb_extra_kw["doc_id"] = rst_s.to(torch.int32).cumsum(dim=1)
                        mb_extra_kw["kda_carry_state"] = active_carry
                        mb_extra_kw["kda_carry_mask"] = eff_carry_mask
                        if supports_return_kda_carry:
                            mb_extra_kw["return_kda_carry"] = True

                    need_ckpt_switch = (
                        mb_kind == "long"
                        and bool(long_ckpt_mode_cfg)
                        and hasattr(raw_model, "set_ckpt_mode")
                        and hasattr(raw_model, "ckpt_mode")
                    )
                    prev_ckpt_mode = raw_model.ckpt_mode if need_ckpt_switch else None
                    if need_ckpt_switch and long_ckpt_mode_cfg != prev_ckpt_mode:
                        raw_model.set_ckpt_mode(long_ckpt_mode_cfg)
                    try:
                        sync_ctx = (
                            model.no_sync()
                            if (dist_ctx.distributed and hasattr(model, "no_sync") and mb_idx < total_mbs - 1)
                            else contextlib.nullcontext()
                        )
                        with sync_ctx:
                            fwd_out = _invoke_model_forward(
                                model,
                                batch,
                                loop_steps=mb_r,
                                grad_scale=(mb_grad_scale if supports_grad_scale else None),
                                supports_grad_scale=supports_grad_scale,
                                forward_params=forward_params,
                                extra_kw=(mb_extra_kw or None),
                            )
                            mb_loss = fwd_out[1]
                            new_carry = (
                                (
                                    fwd_out[2]
                                    if (isinstance(fwd_out, tuple) and len(fwd_out) >= 3)
                                    else getattr(raw_model, "last_kda_carry", None)
                                )
                                if use_kda_carry
                                else None
                            )
                            if supports_grad_scale:
                                mb_loss.backward()
                            else:
                                (mb_loss * mb_grad_scale).backward()
                        if reset_dual_after:
                            _reset_v4_dual_step_counters(raw_model)
                        if use_kda_carry:
                            if mb_kind == "long":
                                long_kda_carry = new_carry
                            else:
                                short_kda_carry = new_carry
                    finally:
                        if (
                            need_ckpt_switch
                            and prev_ckpt_mode is not None
                            and raw_model.ckpt_mode != prev_ckpt_mode
                        ):
                            raw_model.set_ckpt_mode(prev_ckpt_mode)

                    if mb_loss_alpha == 1.0:
                        loss_acc.add_(mb_loss.detach())
                    else:
                        loss_acc.add_(mb_loss.detach(), alpha=mb_loss_alpha)
                    del mb_loss

                if use_async_cuda_readback and mb_idx == 0 and pending_step is not None:
                    # 下一步首微批已入 GPU 队列，此时同步并读回上一步标量零空闲气泡
                    _flush_pending_step(allow_pause_now=False)

            if (is_v3_arch or is_v4_arch) and step_r_list:
                step_loop_steps = (
                    step_r_list[0]
                    if len(set(step_r_list)) == 1
                    else int(round(sum(step_r_list) / len(step_r_list)))
                )

            if use_folded_clip:
                grad_norm_t = _compute_grad_norm(raw_model.parameters())
                clip_coef_t = torch.clamp(
                    float(cfg.train.grad_clip) / (grad_norm_t + 1e-6), max=1.0,
                )
                cg_runner.run_optimizer_and_post_step(
                    optimizer, post_step_fn, grad_scale=clip_coef_t,
                )
            else:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.train.grad_clip)
                cg_runner.run_optimizer_and_post_step(optimizer, post_step_fn)

            lr_now = max(g["lr"] for g in optimizer.param_groups)
            completed = step + 1
            if is_native_adaptive:
                eff_r = last_adaptive_r
                if not use_async_cuda_readback:
                    lp = getattr(raw_model, "last_probes", None)
                    ld_t = (
                        lp.get("depth_mean", lp.get("loop_depth_mean"))
                        if isinstance(lp, dict)
                        else None
                    )
                    if torch.is_tensor(ld_t) and ld_t.numel() == 1:
                        ld_v = float(ld_t.detach().item())
                        if math.isfinite(ld_v):
                            eff_r = int(round(ld_v))
                            last_adaptive_r = eff_r
                    elif isinstance(ld_t, (int, float)) and math.isfinite(float(ld_t)):
                        eff_r = int(round(float(ld_t)))
                        last_adaptive_r = eff_r
                eff_layers = prelude_layers_val + core_layers_val * eff_r + coda_layers_val
            elif is_loop_arch:
                eff_r = step_loop_steps if step_loop_steps is not None else loop_steps_val
                eff_layers = prelude_layers_val + core_layers_val * eff_r + coda_layers_val
            else:
                eff_layers = cfg.model.depth

            is_log_step = (step % cfg.train.log_every == 0 or step == total_steps - 1)
            need_eval = (completed % cfg.eval.eval_every == 0 or step == total_steps - 1)
            is_warmup_probe = (cfg.train.warmup_steps > 0 and completed == cfg.train.warmup_steps)
            need_health = bool((has_diag or has_adaptive_probes) and (need_eval or is_warmup_probe))
            need_sample = bool(
                cfg.eval.sample_every > 0
                and (completed % cfg.eval.sample_every == 0 or step == total_steps - 1)
            )
            need_save = bool(
                cfg.checkpoint.save_every > 0
                and completed % cfg.checkpoint.save_every == 0
                and completed > last_saved
            )
            need_plateau_master = bool(
                lr_sched_name == "wsd"
                and wsd_plateau_end > cfg.train.warmup_steps
                and wsd_plateau_end < total_steps
                and completed == wsd_plateau_end
            )
            if dist_ctx.distributed:
                stop_now = bool(broadcast_int(1 if run.stop_requested() else 0, src=0, device=device))
            else:
                stop_now = run.stop_requested()

            cur_epoch = int(getattr(prefetcher, "epoch", getattr(train_stream, "epoch", 0)))

            if use_async_cuda_readback:
                loss_for_log = loss_acc
                if dist_ctx.distributed:
                    loss_for_log = loss_acc.detach().clone()
                    reduce_mean_tensor(loss_for_log)
                gn_dev = grad_norm_t.to(device=device, dtype=torch.float32, non_blocking=True)
                torch.stack((loss_for_log, gn_dev), out=gpu_scalars[slot])
                host_scalars[slot].copy_(gpu_scalars[slot], non_blocking=True)
                end_evts[slot].record()
                must_sync_now = bool(
                    step_in_run < cg_runner.warmup_steps
                    or is_log_step
                    or need_eval
                    or need_health
                    or need_sample
                    or need_save
                    or need_plateau_master
                    or stop_now
                    or step == total_steps - 1
                    or defer_wddm_pause
                )
                pending_step = {
                    "slot": slot,
                    "step": step,
                    "completed": completed,
                    "lr_now": lr_now,
                    "epoch": cur_epoch,
                    "step_loop_steps": step_loop_steps,
                    "eff_layers": eff_layers,
                    "is_log_step": is_log_step,
                    "data_state": None if must_sync_now else _get_local_data_state(),
                }
                if not must_sync_now:
                    continue
                flushed = _flush_pending_step(allow_pause_now=True)
                assert flushed is not None
                loss_val, grad_norm_val = flushed
                if defer_wddm_pause:
                    defer_wddm_pause = False
                    cg_runner.pause()
                    _empty_cuda_cache(force=True)
            else:
                dt = timer.stop()
                if dist_ctx.distributed:
                    reduce_mean_tensor(loss_acc)
                grad_norm_val = float(grad_norm_t)
                loss_val = float(loss_acc) / local_accum
                meta_cpu = {
                    "step": step,
                    "completed": completed,
                    "lr_now": lr_now,
                    "epoch": cur_epoch,
                    "step_loop_steps": step_loop_steps,
                    "eff_layers": eff_layers,
                    "is_log_step": is_log_step,
                    "data_state": None,
                }
                loss_val, grad_norm_val = _finalize_step_record(
                    meta_cpu, loss_val, grad_norm_val, dt, allow_pause_now=True,
                )

            if stop_now:
                stopped = True
                run.log_line("收到停止请求，提前收尾")
                break

            did_eval = False
            if (need_eval or need_health or need_sample) and _should_pause_graph_for_aux():
                # 仅在显存保留量 > 3.5 GiB 时主动释放 CUDAGraph 私有池，避免每次 eval/sample 白白重捕
                cg_runner.pause()

            if need_eval:
                final_bpb = _run_with_graph_oom_fallback(do_eval, completed)
                did_eval = True

            # Tier-2 健康探针：warmup_steps 首次 + eval_every（及末步）执行
            if (has_diag or has_adaptive_probes) and (did_eval or is_warmup_probe):
                _run_with_graph_oom_fallback(do_health_probe, completed, loss_val, grad_norm_val)

            if need_plateau_master:
                save_step(
                    completed,
                    filename=f"plateau_step_{completed:06d}.pt",
                    event_name="plateau_ckpt",
                    update_last_saved=False,
                )

            if (cfg.checkpoint.save_every > 0
                    and completed % cfg.checkpoint.save_every == 0
                    and completed > last_saved):
                save_step(completed)
            if need_sample:
                _run_with_graph_oom_fallback(do_sample, completed)
    except Exception:
        had_error = True
        raise
    finally:
        fallback_data_state = None
        if use_async_cuda_readback and pending_step is not None:
            fallback_data_state = pending_step.get("data_state")
            pending_step = None
            try:
                torch.cuda.synchronize(device)
            except Exception:
                pass
        # 先释放 CUDAGraph 私有显存池并安全停止后台预取线程（确保 TokenStream 游标严格对齐最后消费批）
        cg_runner.close()
        if hasattr(prefetcher, "close") and callable(prefetcher.close):
            prefetcher.close()
        if long_book_stream is not None and hasattr(long_book_stream, "close"):
            long_book_stream.close()
        if hasattr(val_stream, "close") and callable(val_stream.close):
            val_stream.close()
        # 收尾检查点：正常完成 / 停止 / 异常均尽力保存（失败不影响退出流程）
        if completed > last_saved:
            try:
                save_step(
                    completed,
                    data_state_override=fallback_data_state,
                    skip_gather=had_error,
                )
            except Exception as exc:
                run.log_line(f"[ckpt] 收尾保存失败（不影响退出）：{exc!r}")

    if stopped:
        run.log_line(f"训练停止（已跑 {completed}/{total_steps} 步）")
    else:
        run.log_line(f"训练结束 | 最终 val bpb {final_bpb}")
    return {
        "final_bpb": final_bpb,
        "steps": completed,
        "stopped": stopped,
        "resolved_train": {
            "batch_tokens": int(cfg.train.batch_tokens),
            "total_tokens": int(cfg.train.total_tokens),
            "micro_batch_size": int(cfg.train.micro_batch_size),
            "num_steps": int(cfg.train.num_steps),
        },
    }


def _read_intent(path: Path) -> dict | None:
    """读取意图配置原文（供 run 目录留档）；不可读时返回 None。"""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def _apply_cuda_memory_fraction(device: torch.device, fraction: float | None) -> int | None:
    """在独立 CLI 进程对 CUDA 设备启用显存上限（兼容无 index 的 torch.device('cuda')）。"""
    if device.type != "cuda" or fraction is None or not (0.0 < fraction <= 1.0):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
    return int(dev_idx)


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
    parser.add_argument("--micro-batch-size", type=int, default=None,
                        help="覆盖配置微批大小并自动重算 grad_accum_steps（需整除 batch_tokens / sequence_len；支持 --resume 一键切换微批）")
    parser.add_argument("--batch-tokens", type=int, default=None,
                        help="覆盖全局批 token 数并自动重算 rows_per_batch / grad_accum_steps / num_steps（需整除 sequence_len * micro_batch_size）")
    parser.add_argument("--allow-batch-change", action="store_true", default=False,
                        help="允许 --resume 在 1–8 卡切换时变更 batch_tokens/rows_per_batch/micro_batch_size/grad_accum_steps/num_steps（仍锁死 sequence_len 与模型超参）")
    parser.add_argument("--auto-align-batch", action="store_true", default=False,
                        help="自动将 batch_tokens 对齐到 world_size * micro_batch_size * sequence_len 的最近整数倍（续训时若发生改动则自动放开 allow_batch_change）")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None,
                        help="覆盖 model.loop_omni.grad_checkpoint（--grad-checkpoint 开启 / --no-grad-checkpoint 关闭；支持 --resume 切换）")
    parser.add_argument("--ckpt-mode", default=None, choices=list(VALID_CKPT_MODES),
                        help="覆盖 Loop-Omni 选择性激活重算模式（all/kda/deep3/kda+deep3/none；支持 --resume 切换）")
    parser.add_argument("--no-cuda-graph", action="store_true", default=False,
                        help="禁用 CUDA 训练微步 CUDAGraph 捕获，回退至 eager 执行（调试/对账用）")
    parser.add_argument(
        "--cuda-mem-fraction",
        type=float,
        default=(0.75 if os.name == "nt" else 0.0),
        help="独立 CLI 进程 CUDA 显存上限比例（Windows WDDM 默认 0.75 防静默换页；<=0 关闭）",
    )
    args = parser.parse_args(argv)
    t_started = time.time()          # 进程启动时刻：用于区分陈旧停止标记与用户新请求

    dist_ctx = init_distributed(prefer_device=args.device)
    run: Any = None
    reason = "done"
    try:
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
                if dist_ctx.is_main:
                    run_dir.mkdir(parents=True, exist_ok=True)
            else:
                if dist_ctx.is_main:
                    run_dir = plan_run_dir(Path(args.runs_dir), cfg.name)
                    run_dir.mkdir(parents=True)
                else:
                    run_dir = Path(".")
            if dist_ctx.distributed:
                run_dir = Path(str(broadcast_object(str(run_dir) if dist_ctx.is_main else "", src=0)))

        pre_align_total_tokens = int(cfg.train.total_tokens)
        if args.batch_tokens is not None and args.micro_batch_size is not None:
            mb = int(args.micro_batch_size)
            if mb < 1:
                parser.error(f"--micro-batch-size={mb} 非法：必须 >= 1")
            cfg = replace(cfg, train=replace(cfg.train, micro_batch_size=mb))
            try:
                cfg = _apply_batch_tokens_override(cfg, args.batch_tokens)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.batch_tokens is not None:
            try:
                cfg = _apply_batch_tokens_override(cfg, args.batch_tokens)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.micro_batch_size is not None:
            try:
                cfg = _apply_micro_batch_override(cfg, args.micro_batch_size)
            except ValueError as exc:
                parser.error(str(exc))
        auto_aligned_changed = False
        if args.auto_align_batch and args.batch_tokens is None:
            aligned_bt, was_changed = align_batch_tokens_for_world_size(
                cfg.train.batch_tokens,
                cfg.train.micro_batch_size,
                cfg.model.sequence_len,
                dist_ctx.world_size,
            )
            if was_changed:
                try:
                    cfg = _apply_batch_tokens_override(cfg, aligned_bt)
                    auto_aligned_changed = True
                except ValueError as exc:
                    parser.error(str(exc))

        effective_allow_batch_change = bool(args.allow_batch_change or auto_aligned_changed)
        effective_ckpt_mode: str | None = None
        if args.grad_checkpoint is not None or args.ckpt_mode is not None:
            try:
                cfg, effective_ckpt_mode = _resolve_ckpt_mode(cfg, args.grad_checkpoint, args.ckpt_mode)
            except ValueError as exc:
                parser.error(str(exc))

        if dist_ctx.is_main:
            run = RunLogger(run_dir)
            # 启动意图原文留档（控制台启动时已写入同一份，不覆盖；续训沿用已有 intent.json）
            if not args.resume:
                intent = _read_intent(Path(args.config))
                if intent is not None:
                    if (
                        args.micro_batch_size is not None
                        or args.batch_tokens is not None
                        or args.grad_checkpoint is not None
                        or args.ckpt_mode is not None
                    ):
                        intent = json.loads(json.dumps(intent))
                    if args.micro_batch_size is not None and isinstance(intent.get("train"), dict):
                        intent["train"]["micro_batch_size"] = cfg.train.micro_batch_size
                    if (
                        (args.batch_tokens is not None or auto_aligned_changed)
                        and isinstance(intent.get("train"), dict)
                    ):
                        intent["train"]["batch_tokens"] = cfg.train.batch_tokens
                        intent["train"]["total_tokens"] = cfg.train.total_tokens
                    if (
                        (args.grad_checkpoint is not None or args.ckpt_mode is not None)
                        and isinstance(intent.get("model"), dict)
                    ):
                        for sub_key, cfg_sub in (
                            ("loop_omni", cfg.model.loop_omni),
                            ("loop_omni_v3", cfg.model.loop_omni_v3),
                            ("loop_omni_v4", cfg.model.loop_omni_v4),
                        ):
                            if isinstance(intent["model"].get(sub_key), dict) and isinstance(cfg_sub, dict):
                                intent["model"][sub_key]["grad_checkpoint"] = bool(
                                    cfg_sub["grad_checkpoint"]
                                )
                                if sub_key == "loop_omni_v4" and "ckpt_mode" in cfg_sub:
                                    intent["model"][sub_key]["ckpt_mode"] = str(cfg_sub["ckpt_mode"])
                    run.write_intent(intent)
                    if args.batch_tokens is not None or auto_aligned_changed:
                        (run_dir / "intent.json").write_text(
                            json.dumps(intent, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
            run.write_job_info()
            run.clear_stale_stop_flag(t_started)
            run.log_line(f"run 目录 {run.run_dir}")
        else:
            run = _NoopRunLogger(run_dir)

        if dist_ctx.distributed:
            ddp_barrier()

        device = dist_ctx.device
        dev_idx = _apply_cuda_memory_fraction(device, args.cuda_mem_fraction)
        if dev_idx is not None:
            run.log_line(
                f"[cuda] 独立训练进程显存上限已锁定 device=cuda:{dev_idx} fraction={args.cuda_mem_fraction:.2f}"
            )
        result = run_training(cfg, run, device=device, max_steps=args.max_steps,
                              resume=args.resume, use_cuda_graph=(not args.no_cuda_graph),
                              ckpt_mode=effective_ckpt_mode, dist_ctx=dist_ctx,
                              allow_batch_change=effective_allow_batch_change,
                              target_total_tokens=pre_align_total_tokens)
        if args.resume and dist_ctx.is_main and (args.batch_tokens is not None or auto_aligned_changed):
            intent_path = run_dir / "intent.json"
            intent = _read_intent(intent_path)
            if intent is not None and isinstance(intent.get("train"), dict):
                resolved_tr = result.get("resolved_train") if isinstance(result, dict) else None
                intent["train"]["batch_tokens"] = int(
                    resolved_tr["batch_tokens"] if resolved_tr else cfg.train.batch_tokens
                )
                intent["train"]["total_tokens"] = int(
                    resolved_tr["total_tokens"] if resolved_tr else cfg.train.total_tokens
                )
                if args.micro_batch_size is not None:
                    intent["train"]["micro_batch_size"] = int(
                        resolved_tr["micro_batch_size"] if resolved_tr else cfg.train.micro_batch_size
                    )
                intent_path.write_text(
                    json.dumps(intent, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        if result["stopped"]:
            reason = "stopped"
    except HealthAbortError as exc:
        reason = "health_abort"
        if run is not None:
            run.log_line(f"健康探针熔断退出：{exc}")
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        reason = "stopped"
        if run is not None:
            run.log_line("收到键盘中断（Ctrl+C），收尾退出")
    except Exception as exc:
        reason = "error"
        if run is not None:
            run.log_line(f"训练异常退出：{exc!r}")
        traceback.print_exc()
        raise
    finally:
        if run is not None:
            run.log_metrics({"event": "exit", "reason": reason})
            run.close()
        cleanup_distributed()


if __name__ == "__main__":
    main()
