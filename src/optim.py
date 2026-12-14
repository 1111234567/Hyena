"""优化器装配：参数分组 + AdamW + 学习率调度。

分组规则（自动，不需要模型参与）：
    nn.Embedding 参数，或名称含 embed / lm_head / wte / wpe → 嵌入组（无权重衰减）
    二维及以上参数                                           → 矩阵组（权重衰减 = 配置值）
    其余（一维 / 标量）                                      → 标量组（无权重衰减）

学习率调度：线性预热 → 峰值 → 线性衰减到 final_lr_frac。
"""
from __future__ import annotations

import torch

from .config import TrainConfig


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """按分组规则装配 AdamW。"""
    embed_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, torch.nn.Embedding)
        for p in m.parameters(recurse=False)
    }
    groups: dict[str, list] = {"matrix": [], "embed": [], "scalar": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        if (id(p) in embed_param_ids
                or "embed" in low or "lm_head" in low
                or "wte" in low or "wpe" in low):
            groups["embed"].append(p)
        elif p.ndim >= 2:
            groups["matrix"].append(p)
        else:
            groups["scalar"].append(p)

    param_groups = [
        {"params": groups["matrix"], "lr": cfg.lr, "base_lr": cfg.lr,
         "weight_decay": cfg.weight_decay},
        {"params": groups["embed"], "lr": cfg.lr, "base_lr": cfg.lr,
         "weight_decay": 0.0},
        {"params": groups["scalar"], "lr": cfg.lr, "base_lr": cfg.lr,
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)


def lr_multiplier(step: int, cfg: TrainConfig, start_frac: float = 0.0) -> float:
    """第 step 步（0 起）的学习率倍率（乘在每组 base_lr 上）。

    start_frac：warmup 的起始倍率（默认 0——从零预热；训练延长的接管段传入
    旧段终点倍率，使新旧段落衔接连续）。
    """
    if step < cfg.warmup_steps:
        t = (step + 1) / max(cfg.warmup_steps, 1)
        return start_frac + (1.0 - start_frac) * t

    warmdown_steps = int(round(cfg.num_steps * cfg.warmdown_ratio))
    warmdown_start = cfg.num_steps - warmdown_steps
    if step < warmdown_start:
        return 1.0
    if step >= cfg.num_steps - 1:
        return cfg.final_lr_frac
    t = (step - warmdown_start) / max(cfg.num_steps - 1 - warmdown_start, 1)
    return 1.0 - t * (1.0 - cfg.final_lr_frac)


def set_lr(optimizer: torch.optim.Optimizer, multiplier: float) -> float:
    """把倍率应用到各参数组，返回实际生效的峰值组学习率（供记录）。"""
    peak = 0.0
    for g in optimizer.param_groups:
        g["lr"] = g["base_lr"] * multiplier
        peak = max(peak, g["lr"])
    return peak
