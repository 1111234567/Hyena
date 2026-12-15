"""优化器装配：参数分组 + AdamW / NorMuon(Polar Express + CWD + C-AdamW) + 学习率调度。

分组规则：
    AdamW 模式（cfg.optimizer == "adamw"，既有基线默认）：
        nn.Embedding 或 embed/lm_head/wte/wpe → 嵌入组（无权重衰减）
        二维及以上参数                        → 矩阵组（权重衰减 = 配置值）
        其余（一维 / 标量）                   → 标量组（无权重衰减）

    NorMuon 模式（cfg.optimizer == "normuon"，Loop-Omni-∞ 推荐栈）：
        muon_pc      : Prelude/Coda 等 2D/3D 权重矩阵 → Polar Express + NorMuon + CWD
        muon_core    : Core 循环层内 2D/3D 权重矩阵   → 同上（lr * core_lr_scale）
        adamw_embed  : Embedding / wte / lm_head     → C-AdamW（无权重衰减）
        adamw_scalar : Norm / Bias / Router / Conv / 门控小参 → C-AdamW（无权重衰减）

学习率调度：线性预热 → 峰值 → 线性衰减到 final_lr_frac。
"""
from __future__ import annotations

import math

import torch

from .config import TrainConfig


def _polar_express_5(g: torch.Tensor) -> torch.Tensor:
    """5 步五阶 Newton-Schulz（Polar Express）正交化，支持 2D 与 3D 专家堆栈。"""
    transposed = g.size(-2) > g.size(-1)
    x = g.mT if transposed else g
    work_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=work_dtype)
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (norm * 1.02 + 1e-7)
    coeffs = (
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
        (3.4445, -4.7750, 2.0315),
    )
    for a, b, c in coeffs:
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    return x.mT if transposed else x


class NorMuon(torch.optim.Optimizer):
    """NorMuon（Polar Express 正交化 + 行方差归一 + Cautious Weight Decay）+ 混合 C-AdamW。"""

    def __init__(
        self,
        params,
        lr: float = 0.01,
        momentum: float = 0.95,
        beta2: float = 0.95,
        adamw_betas: tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        weight_decay: float = 0.1,
    ):
        defaults = dict(
            lr=lr,
            base_lr=lr,
            momentum=momentum,
            beta2=beta2,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            weight_decay=weight_decay,
            kind="muon",
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            kind = group.get("kind", "muon")

            if kind == "muon":
                mom = float(group.get("momentum", 0.95))
                beta2 = float(group.get("beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    if p.ndim < 2:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        st["row_var"] = torch.ones((*p.shape[:-1], 1), dtype=torch.float32, device=p.device)

                    buf = st["momentum_buffer"]
                    buf.lerp_(g, 1.0 - mom)
                    m = g.lerp(buf, mom)

                    o_f = _polar_express_5(m).float()
                    v_row = st["row_var"]
                    row_sq = (o_f * o_f).mean(dim=-1, keepdim=True)
                    v_row.lerp_(row_sq, 1.0 - beta2)

                    o_norm = o_f * torch.rsqrt(v_row + 1e-10)
                    raw_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                    cur_norm = o_norm.norm(dim=(-2, -1), keepdim=True)
                    aspect = math.sqrt(max(1.0, p.size(-2) / max(1, p.size(-1))))
                    upd = o_norm * (raw_norm / cur_norm.clamp_min(1e-8)) * aspect

                    p_f = p.data.float()
                    if wd > 0.0:
                        mask = (upd * p_f) > 0.0
                        p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
                    p_f.add_(upd, alpha=-lr)
                    p.data.copy_(p_f.to(dtype=p.dtype))
            else:
                b1, b2 = group.get("adamw_betas", (0.9, 0.95))
                eps = float(group.get("adamw_eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.detach().float()
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    st["step"] += 1
                    t = st["step"]
                    exp_avg = st["exp_avg"]
                    exp_avg_sq = st["exp_avg_sq"]
                    exp_avg.lerp_(g, 1.0 - b1)
                    exp_avg_sq.lerp_(g * g, 1.0 - b2)

                    bc1 = 1.0 - (b1 ** t)
                    bc2 = 1.0 - (b2 ** t)
                    m_hat = exp_avg / bc1
                    v_hat = exp_avg_sq / bc2
                    upd = m_hat / (v_hat.sqrt() + eps)

                    p_f = p.data.float()
                    if wd > 0.0:
                        mask = (upd * p_f) > 0.0
                        p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
                    p_f.add_(upd, alpha=-lr)
                    p.data.copy_(p_f.to(dtype=p.dtype))
        return loss


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """按配置装配 AdamW（默认）或 NorMuon + C-AdamW 优化器。"""
    embed_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, torch.nn.Embedding)
        for p in m.parameters(recurse=False)
    }

    opt_kind = getattr(cfg, "optimizer", "adamw")
    if opt_kind == "adamw":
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

    if opt_kind != "normuon":
        raise ValueError(f"不支持的 optimizer={opt_kind!r}（仅支持 'adamw' 或 'normuon'）")

    core_scale = 0.5
    m_cfg = getattr(model, "cfg", None)
    if m_cfg is not None and hasattr(m_cfg, "core_lr_scale"):
        core_scale = float(m_cfg.core_lr_scale)

    muon_pc: list[torch.nn.Parameter] = []
    muon_core: list[torch.nn.Parameter] = []
    adamw_embed: list[torch.nn.Parameter] = []
    adamw_scalar: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        if (id(p) in embed_param_ids
                or "embed" in low or "lm_head" in low
                or "wte" in low or "wpe" in low):
            adamw_embed.append(p)
        elif ("router" in low or "conv" in low
              or p.ndim < 2 or min(p.shape[-2:]) < 16):
            adamw_scalar.append(p)
        elif ".core." in low or low.startswith("core."):
            muon_core.append(p)
        else:
            muon_pc.append(p)

    scalar_lr = cfg.lr * 0.25
    param_groups = [
        {"params": muon_pc, "lr": cfg.lr, "base_lr": cfg.lr,
         "weight_decay": cfg.weight_decay, "kind": "muon"},
        {"params": muon_core, "lr": cfg.lr * core_scale, "base_lr": cfg.lr * core_scale,
         "weight_decay": cfg.weight_decay, "kind": "muon"},
        {"params": adamw_embed, "lr": scalar_lr, "base_lr": scalar_lr,
         "weight_decay": 0.0, "kind": "adamw"},
        {"params": adamw_scalar, "lr": scalar_lr, "base_lr": scalar_lr,
         "weight_decay": 0.0, "kind": "adamw"},
    ]
    return NorMuon(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)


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
