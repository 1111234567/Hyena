"""优化器装配：参数分组 + AdamW / NorMuon(Polar Express + CWD + C-AdamW) + 学习率调度。

分组规则：
    AdamW 模式（cfg.optimizer == "adamw"，既有基线默认）：
        nn.Embedding 或 embed/lm_head/wte/wpe → 嵌入组（无权重衰减）
        二维及以上参数                        → 矩阵组（权重衰减 = 配置值）
        其余（一维 / 标量）                   → 标量组（无权重衰减）

    NorMuon 模式（cfg.optimizer == "normuon"，严格遵循规格书 §5.2.1 五组白/黑名单契约）：
        muon_pc      : Prelude/Coda/MTP 骨干白名单 2D/3D 权重 → Polar Express + NorMuon + CWD (wd=cfg.weight_decay)
        muon_core    : Core 骨干白名单 2D/3D 权重             → 同上（lr * core_lr_scale）
        adamw_embed  : Embedding / wte / wpe / lm_head        → C-AdamW（lr * adamw_embed_scale, wd=0.0）
        adamw_ctrl   : 2D 控制/门控/路由/计划黑名单权重       → C-AdamW + 轻 CWD（lr * adamw_lr_scale, wd=0.01）
        adamw_nodcy  : Norm / Bias / Conv / 0D-1D 黑名单      → C-AdamW（lr * adamw_lr_scale, wd=0.0）
    并在装配末尾执行 MUON_ALLOWED_LEAVES 硬断言，杜绝任何控制/偏置/卷积参数漏入 NorMuon。

学习率调度：线性预热 → 峰值 → 线性衰减到 final_lr_frac。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import TrainConfig

# §5.2.1 NorMuon 强制白名单叶子名（按参数全名末两段匹配，如 "wq.weight" / "moe.w_gate" / "mtp_proj.weight"）
MUON_ALLOWED_LEAVES: frozenset[str] = frozenset({
    "wq.weight", "wk.weight", "wv.weight", "wo.weight",
    "w_a1.weight", "w_a2.weight", "wg1.weight", "wg2.weight",
    "w_dkv.weight", "w_q_nope.weight", "w_uk.weight", "w_uv.weight",
    "w_q2_nope.weight", "w_uk2.weight", "w_q_rope.weight", "w_q2_rope.weight",
    "w_gate.weight",
    "w_s_gate.weight", "w_s_up.weight", "w_s_down.weight",
    "moe.w_gate", "moe.w_up", "moe.w_down",
    "mtp_proj.weight",
})

_CTRL_EXACT_SEGMENTS: frozenset[str] = frozenset({
    "router", "film_net", "plan_slots", "infi_scorer",
    "halt_head", "energy_head", "budget_head",
    "w_beta", "w_lambda", "mla_read_gate",
})
_CTRL_PREFIXES: tuple[str, ...] = ("zoom_", "dms_", "pyramid_")
_CONV_SEGMENTS: frozenset[str] = frozenset({"q_conv", "k_conv", "v_conv"})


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


def _param_leaf_name(full_name: str) -> str:
    parts = full_name.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _is_norm_module(m: nn.Module) -> bool:
    if isinstance(m, nn.LayerNorm):
        return True
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(m, rms_cls):
        return True
    cname = type(m).__name__.lower()
    return "rmsnorm" in cname or "layernorm" in cname


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """按配置装配 AdamW（默认）或五组白名单 NorMuon + C-AdamW 优化器。"""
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

    m_cfg = getattr(model, "cfg", None)
    core_scale = float(getattr(m_cfg, "core_lr_scale", 0.5)) if m_cfg is not None else 0.5
    adamw_lr_scale = float(getattr(m_cfg, "adamw_lr_scale", 0.125)) if m_cfg is not None else 0.125
    adamw_embed_scale = float(getattr(m_cfg, "adamw_embed_scale", 0.125)) if m_cfg is not None else 0.125
    adamw_eps = float(getattr(m_cfg, "adamw_eps", 1e-8)) if m_cfg is not None else 1e-8

    norm_param_ids = {
        id(p)
        for m in model.modules()
        if _is_norm_module(m)
        for p in m.parameters(recurse=False)
    }
    conv_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        for p in m.parameters(recurse=False)
    }

    muon_pc: list[torch.nn.Parameter] = []
    muon_core: list[torch.nn.Parameter] = []
    adamw_embed: list[torch.nn.Parameter] = []
    adamw_ctrl: list[torch.nn.Parameter] = []
    adamw_nodcy: list[torch.nn.Parameter] = []

    muon_assigned: list[tuple[str, torch.nn.Parameter]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        parts = low.split(".")
        last = parts[-1]

        # 1. 词嵌入与输出头 → adamw_embed (wd=0.0)
        if (id(p) in embed_param_ids
                or "embed" in low or "lm_head" in low
                or "wte" in low or "wpe" in low):
            adamw_embed.append(p)
            continue

        # 2. Norm / Bias / Conv / 0D-1D 黑名单 → adamw_nodcy (wd=0.0)
        #    必须先于 adamw_ctrl 判定，确保控制头自身的 bias / norm / scalar 归入无衰减组
        if (id(p) in norm_param_ids
                or id(p) in conv_param_ids
                or p.ndim < 2
                or last == "bias"
                or "bias" in last
                or last in _CONV_SEGMENTS
                or "conv" in last):
            adamw_nodcy.append(p)
            continue

        # 3. 2D 控制 / 门控 / 路由 / 计划黑名单 → adamw_ctrl (wd=0.01)
        if any(seg in _CTRL_EXACT_SEGMENTS or seg.startswith(_CTRL_PREFIXES) for seg in parts):
            adamw_ctrl.append(p)
            continue

        # 4. 其余归入 NorMuon 骨干组（随后接受 MUON_ALLOWED_LEAVES 硬断言）
        muon_assigned.append((name, p))
        if ".core." in low or low.startswith("core."):
            muon_core.append(p)
        else:
            muon_pc.append(p)

    # §5.2.1 NorMuon 强制白名单硬断言（彻底杜绝控制参数漏入 NorMuon）
    disallowed = [
        f"{n} (ndim={p.ndim}, leaf={_param_leaf_name(n)})"
        for n, p in muon_assigned
        if p.ndim not in (2, 3) or _param_leaf_name(n) not in MUON_ALLOWED_LEAVES
    ]
    if disallowed:
        raise ValueError(
            "NorMuon 白名单硬断言失败：以下参数不在 MUON_ALLOWED_LEAVES 允许集合或维度非法："
            + ", ".join(disallowed)
        )

    embed_lr = cfg.lr * adamw_embed_scale
    ctrl_lr = cfg.lr * adamw_lr_scale
    param_groups = [
        {
            "name": "muon_pc",
            "params": muon_pc,
            "lr": cfg.lr,
            "base_lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "muon_core",
            "params": muon_core,
            "lr": cfg.lr * core_scale,
            "base_lr": cfg.lr * core_scale,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "adamw_embed",
            "params": adamw_embed,
            "lr": embed_lr,
            "base_lr": embed_lr,
            "weight_decay": 0.0,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_ctrl",
            "params": adamw_ctrl,
            "lr": ctrl_lr,
            "base_lr": ctrl_lr,
            "weight_decay": 0.01,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_nodcy",
            "params": adamw_nodcy,
            "lr": ctrl_lr,
            "base_lr": ctrl_lr,
            "weight_decay": 0.0,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
    ]
    return NorMuon(
        param_groups,
        lr=cfg.lr,
        adamw_eps=adamw_eps,
        weight_decay=cfg.weight_decay,
    )


def optimizer_group_ledger(optimizer: torch.optim.Optimizer) -> list[dict]:
    """返回各参数组的张量数、参数量、学习率、衰减与优化器类型清账。"""
    rows: list[dict] = []
    for idx, g in enumerate(optimizer.param_groups):
        params = g.get("params", [])
        rows.append({
            "name": g.get("name", f"group_{idx}"),
            "kind": g.get("kind", type(optimizer).__name__.lower()),
            "tensors": len(params),
            "params": sum(int(p.numel()) for p in params),
            "base_lr": float(g.get("base_lr", g.get("lr", 0.0))),
            "weight_decay": float(g.get("weight_decay", 0.0)),
        })
    return rows


def format_optimizer_ledger(optimizer: torch.optim.Optimizer) -> str:
    """格式化优化器参数分组清账单行日志。"""
    rows = optimizer_group_ledger(optimizer)
    total_params = sum(r["params"] for r in rows)
    total_tensors = sum(r["tensors"] for r in rows)
    parts = [
        f"{r['name']}={r['tensors']}t/{r['params']:,}p(lr={r['base_lr']:.2e},wd={r['weight_decay']:g})"
        for r in rows
    ]
    return f"参数清账 total={total_tensors}t/{total_params:,}p | " + " | ".join(parts)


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
