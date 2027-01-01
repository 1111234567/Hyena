"""Pure, side-effect-free WSD / Cosine / Linear learning-rate schedules and ``lr_phase``.

Single source of truth for learning-rate curves across ``src.optim``,
``src.loop_omni.engine.dist`` (formerly ``src.ddp_utils``), and
``src.loop_omni.engine.trainer`` (formerly ``src.train``).

Has zero top-level ``torch`` dependency so schedule inspection, resume planning,
and CLI dry-runs incur zero CUDA/PyTorch import overhead.
"""
from __future__ import annotations

from dataclasses import is_dataclass, replace
import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    import torch


def _resolve_wsd_decay_steps(cfg: Any) -> int:
    """解析 WSD 退火段总步数（优先显式 wsd_decay_steps/decay_steps/wsd_decay_ratio，回退 warmdown_ratio）。"""
    num_steps = int(cfg.num_steps)
    for attr in ("wsd_decay_steps", "decay_steps"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return max(0, int(val))
    decay_ratio = getattr(cfg, "wsd_decay_ratio", None)
    if decay_ratio is not None:
        return max(0, int(round(num_steps * float(decay_ratio))))
    stable_ratio = getattr(cfg, "wsd_stable_ratio", None)
    if stable_ratio is not None:
        warmup = max(0, int(cfg.warmup_steps))
        stable_steps = int(round(num_steps * float(stable_ratio)))
        return max(0, num_steps - warmup - stable_steps)
    return max(0, int(round(num_steps * float(getattr(cfg, "warmdown_ratio", 0.0)))))


def wsd_decay_start_step(cfg: Any) -> int:
    """返回 WSD 恒定平台结束 / 余弦退火开始的步号（0 起；即平台期末步数 completed）。"""
    num_steps = int(cfg.num_steps)
    warmup_steps = max(0, int(cfg.warmup_steps))
    decay_steps = _resolve_wsd_decay_steps(cfg)
    if decay_steps <= 0:
        return num_steps
    return max(warmup_steps, min(num_steps, num_steps - decay_steps))


def lr_phase(step: int, cfg: Any) -> str:
    """返回第 step 步的学习率阶段标签：warmup / stable / decay。"""
    if step < int(cfg.warmup_steps):
        return "warmup"
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return "stable" if step < wsd_decay_start_step(cfg) else "decay"
    if sched == "cosine":
        return "decay"
    warmdown_steps = int(round(int(cfg.num_steps) * float(cfg.warmdown_ratio)))
    warmdown_start = int(cfg.num_steps) - warmdown_steps
    return "stable" if step < warmdown_start else "decay"


def linear_lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """梯形线性调度（Warmup -> 恒定平台 -> 线性退火至 final_lr_frac）学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t

    num_steps = int(cfg.num_steps)
    warmdown_steps = int(round(num_steps * float(cfg.warmdown_ratio)))
    warmdown_start = num_steps - warmdown_steps
    if step < warmdown_start:
        return 1.0
    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - warmdown_start) / max(num_steps - 1 - warmdown_start, 1)
    return 1.0 - t * (1.0 - final_frac)


def wsd_lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """WSD（Warmup -> 恒定平台 Stable -> 余弦退火 Cosine Decay）学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t

    num_steps = int(cfg.num_steps)
    decay_start = wsd_decay_start_step(cfg)
    if step < decay_start or decay_start >= num_steps:
        return 1.0

    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - decay_start) / max(num_steps - 1 - decay_start, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def cosine_lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """标准 Warmup + 余弦退火学习率倍率。"""
    warmup_steps = int(cfg.warmup_steps)
    if step < warmup_steps:
        t = (step + 1) / max(warmup_steps, 1)
        return float(start_frac) + (1.0 - float(start_frac)) * t
    num_steps = int(cfg.num_steps)
    final_frac = float(cfg.final_lr_frac)
    if step >= num_steps - 1:
        return final_frac
    t = (step - warmup_steps) / max(num_steps - 1 - warmup_steps, 1)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * t))
    return final_frac + (1.0 - final_frac) * cosine_decay


def lr_multiplier(step: int, cfg: Any, start_frac: float = 0.0) -> float:
    """第 step 步（0 起）的学习率倍率（乘在每组 base_lr 上；单一真源）。

    支持 linear（默认 v0.2.1 梯形线性）/ cosine / wsd（Warmup -> Stable -> Cosine Decay）。
    start_frac：warmup 的起始倍率（默认 0——从零预热；训练延长的接管段传入
    旧段终点倍率，使新旧段落衔接连续）。
    """
    sched = str(getattr(cfg, "lr_schedule", "linear")).lower()
    if sched == "wsd":
        return wsd_lr_multiplier(step, cfg, start_frac=start_frac)
    if sched == "cosine":
        return cosine_lr_multiplier(step, cfg, start_frac=start_frac)
    return linear_lr_multiplier(step, cfg, start_frac=start_frac)


compute_lr_multiplier = lr_multiplier


def _clone_schedule_cfg(cfg: Any, **overrides: Any) -> Any:
    """Purely clone a dataclass or duck-typed schedule config with overridden fields."""
    if is_dataclass(cfg) and not isinstance(cfg, type):
        return replace(cfg, **overrides)
    data = {
        "num_steps": int(cfg.num_steps),
        "warmup_steps": int(cfg.warmup_steps),
        "warmdown_ratio": float(getattr(cfg, "warmdown_ratio", 0.0)),
        "final_lr_frac": float(cfg.final_lr_frac),
        "lr_schedule": getattr(cfg, "lr_schedule", "linear"),
        "wsd_decay_steps": getattr(cfg, "wsd_decay_steps", None),
        "wsd_decay_ratio": getattr(cfg, "wsd_decay_ratio", None),
        "wsd_stable_ratio": getattr(cfg, "wsd_stable_ratio", None),
    }
    if hasattr(cfg, "decay_steps"):
        data["decay_steps"] = getattr(cfg, "decay_steps")
    data.update(overrides)
    return SimpleNamespace(**data)


def build_lr_schedule(
    train_cfg: Any,
    *,
    start_step: int = 0,
    plan_diffs: Sequence[str] = (),
    saved_num_steps: int | None = None,
) -> tuple[Callable[[int], float], int, str | None]:
    """构造 ``(lr_at, wsd_plateau_end, log_note)``（纯净无副作用）。

    - 无 ``plan_diffs``：沿原曲线原坐标执行。
    - ``plan_diffs`` 非空（预算延长或跨卡数批变更续训）：
      - WSD：锚定总训练步数口径的退火步数 ``decay_steps``（不塌缩为 ``0.1 * remaining_steps``）；
        若 ``start_step >= warmup_steps`` 则绝不重跑预热（若已进入退火期且剩余步数 <= ``decay_steps``，
        自检查点末步倍率 ``start_frac`` 平滑余弦退火至 ``final_lr_frac``）。
      - linear / cosine：保持既有接管段平滑接入语义。
    """
    lr_sched_name = str(getattr(train_cfg, "lr_schedule", "linear")).lower()
    if not plan_diffs:
        def lr_at(step: int) -> float:
            return compute_lr_multiplier(step, train_cfg)

        wsd_plateau_end = wsd_decay_start_step(train_cfg) if lr_sched_name == "wsd" else -1
        return lr_at, wsd_plateau_end, None

    prev_num_steps = int(saved_num_steps) if saved_num_steps is not None else int(train_cfg.num_steps)
    snap_train = _clone_schedule_cfg(train_cfg, num_steps=prev_num_steps)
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
        seg_train = _clone_schedule_cfg(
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

    seg_train = _clone_schedule_cfg(
        train_cfg,
        num_steps=rem_steps,
        warmup_steps=train_cfg.warmup_steps,
    )

    def lr_at(step: int) -> float:
        return compute_lr_multiplier(step - start_step, seg_train, start_frac=start_frac)

    note = (
        f"[lr] 延长接管段：段长 {seg_train.num_steps} 步，"
        f"起点倍率 {start_frac:.3f}（自检查点末步连续接入）"
    )
    return lr_at, -1, note


def set_lr(optimizer: torch.optim.Optimizer, multiplier: float) -> float:
    """把倍率应用到各参数组，返回实际生效的峰值组学习率（供记录）。"""
    peak = 0.0
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * multiplier
        peak = max(peak, g["lr"])
    return peak


__all__ = [
    "_resolve_wsd_decay_steps",
    "build_lr_schedule",
    "compute_lr_multiplier",
    "cosine_lr_multiplier",
    "linear_lr_multiplier",
    "lr_multiplier",
    "lr_phase",
    "set_lr",
    "wsd_decay_start_step",
    "wsd_lr_multiplier",
]
