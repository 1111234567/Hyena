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


_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
    (3.4445, -4.7750, 2.0315),
)


def _polar_express_5_batched(g3d: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """对 [N, m, n] 批量矩阵用 torch.bmm 执行 5 步五阶 Newton-Schulz（Polar Express）正交化。"""
    if g3d.ndim != 3:
        raise ValueError(f"_polar_express_5_batched 期望 3D 张量 [N, m, n]，得到 ndim={g3d.ndim}")
    transposed = g3d.size(-2) > g3d.size(-1)
    x = g3d.transpose(-2, -1) if transposed else g3d
    work_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=work_dtype).contiguous()
    if not inplace and x.data_ptr() == g3d.data_ptr():
        x = x.clone()
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x.div_(norm * 1.02 + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        a_mat = torch.bmm(x, x.transpose(-2, -1))
        aa = torch.bmm(a_mat, a_mat)
        a_mat.mul_(b)
        aa.mul_(c)
        a_mat.add_(aa)
        del aa
        bx = torch.bmm(a_mat, x)
        del a_mat
        x.mul_(a)
        x.add_(bx)
        del bx
    return x.transpose(-2, -1) if transposed else x


def _polar_express_5(g: torch.Tensor) -> torch.Tensor:
    """5 步五阶 Newton-Schulz（Polar Express）正交化，支持 2D 与 3D 专家堆栈。"""
    if g.ndim == 3:
        return _polar_express_5_batched(g, inplace=False)
    transposed = g.size(-2) > g.size(-1)
    x = g.mT if transposed else g
    work_dtype = torch.bfloat16 if x.is_cuda else torch.float32
    x = x.to(dtype=work_dtype)
    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (norm * 1.02 + 1e-7)
    for a, b, c in _POLAR_EXPRESS_COEFFS:
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    return x.mT if transposed else x


def _apply_cwd_update_(
    params: list[torch.nn.Parameter],
    upds: list[torch.Tensor],
    *,
    lr: float,
    wd: float,
    p_dtype: torch.dtype,
) -> None:
    """对同设备同 dtype 参数列表用 _foreach 执行 Cautious Weight Decay（wd>0）与参数步进。

    严格等价于：
        if wd > 0:
            mask = (upd * p_f) > 0.0
            p_f.add_(-lr * wd * p_f * mask.to(torch.float32))
        p_f.add_(upd, alpha=-lr)
    （对任意有限浮点数，clamp_min(sign(upd * p_f), 0.0) 逐位等于 ((upd * p_f) > 0.0).float()。）
    """
    if p_dtype == torch.float32:
        p_fs = [p.data for p in params]
        if wd > 0.0:
            prod = torch._foreach_mul(upds, p_fs)
            torch._foreach_sign_(prod)
            torch._foreach_clamp_min_(prod, 0.0)
            torch._foreach_addcmul_(p_fs, p_fs, prod, value=-lr * wd)
        torch._foreach_add_(p_fs, upds, alpha=-lr)
    else:
        p_datas = [p.data for p in params]
        p_fs = [d.float() for d in p_datas]
        if wd > 0.0:
            prod = torch._foreach_mul(upds, p_fs)
            torch._foreach_sign_(prod)
            torch._foreach_clamp_min_(prod, 0.0)
            torch._foreach_addcmul_(p_fs, p_fs, prod, value=-lr * wd)
        torch._foreach_add_(p_fs, upds, alpha=-lr)
        torch._foreach_copy_(p_datas, p_fs)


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

    def load_state_dict(self, state_dict: dict) -> None:
        """加载优化器状态，并保持浮点状态张量为 fp32、step 为 Python int。"""
        raw_state = state_dict.get("state", {})
        super().load_state_dict(state_dict)
        idx_to_param: dict[int, torch.nn.Parameter] = {}
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                idx_to_param[idx] = p
                idx += 1
        for pid, src_st in raw_state.items():
            p = idx_to_param.get(pid)
            if p is None or p not in self.state:
                continue
            dst_st = self.state[p]
            for k in ("momentum_buffer", "row_var", "exp_avg", "exp_avg_sq"):
                src_v = src_st.get(k)
                if torch.is_tensor(src_v) and src_v.is_floating_point():
                    if dst_st[k].dtype != torch.float32:
                        dst_st[k] = src_v.to(device=p.device, dtype=torch.float32, copy=True)
            if "step" in dst_st and not isinstance(dst_st["step"], int):
                dst_st["step"] = int(dst_st["step"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Pass 1：严格按原 param_groups / params 顺序初始化 state 并分拣活跃参数，
        # 保证 state_dict 键、插入顺序与 dtype 与原逐参数循环 100% 一致。
        muon_mom_groups: dict[
            tuple[torch.device, float],
            list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, int, float, float, float]],
        ] = {}
        adamw_tasks: list[tuple[dict, list[torch.nn.Parameter]]] = []

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            kind = group.get("kind", "muon")

            if kind == "muon":
                mom = float(group.get("momentum", 0.95))
                beta2 = float(group.get("beta2", 0.95))
                for p in group["params"]:
                    if p.grad is None or p.ndim < 2 or p.numel() == 0:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                        st["row_var"] = torch.ones((*p.shape[:-1], 1), dtype=torch.float32, device=p.device)
                    else:
                        if st["momentum_buffer"].dtype != torch.float32:
                            st["momentum_buffer"] = st["momentum_buffer"].float()
                        if st["row_var"].dtype != torch.float32:
                            st["row_var"] = st["row_var"].float()
                        if not st["row_var"].is_contiguous():
                            st["row_var"] = st["row_var"].contiguous()
                    g_f = p.grad.detach()
                    if g_f.dtype != torch.float32:
                        g_f = g_f.float()
                    if not g_f.is_contiguous():
                        g_f = g_f.contiguous()
                    muon_mom_groups.setdefault((p.device, mom), []).append(
                        (p, g_f, st["momentum_buffer"], g_idx, beta2, lr, wd)
                    )
            else:
                active_params: list[torch.nn.Parameter] = []
                for p in group["params"]:
                    if p.grad is None or p.numel() == 0:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    else:
                        if st["exp_avg"].dtype != torch.float32:
                            st["exp_avg"] = st["exp_avg"].float()
                        if st["exp_avg_sq"].dtype != torch.float32:
                            st["exp_avg_sq"] = st["exp_avg_sq"].float()
                    active_params.append(p)
                if active_params:
                    adamw_tasks.append((group, active_params))

        # Pass 2：Muon 分组批量化（_foreach 动量 + 按 (device, m, n) 打包 3D 批量 bmm NS 正交 + _foreach CWD）
        if muon_mom_groups:
            shape_buckets: dict[
                tuple[torch.device, int, int],
                list[tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor, int, float, float, float, int]],
            ] = {}
            for (device, mom), items in muon_mom_groups.items():
                gs = [it[1] for it in items]
                bufs = [it[2] for it in items]
                torch._foreach_lerp_(bufs, gs, 1.0 - mom)
                ms = torch._foreach_lerp(gs, bufs, mom)
                for it, m_t in zip(items, ms):
                    p, _, _, g_idx, beta2, lr, wd = it
                    m_dim, n_dim = int(p.size(-2)), int(p.size(-1))
                    k_mat = m_t.numel() // (m_dim * n_dim)
                    shape_buckets.setdefault((device, m_dim, n_dim), []).append(
                        (p, m_t, self.state[p]["row_var"], g_idx, beta2, lr, wd, k_mat)
                    )
                del gs, bufs, ms

            for (device, m_dim, n_dim), bucket in shape_buckets.items():
                counts = [it[7] for it in bucket]
                total_n = sum(counts)
                work_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

                # 一次 _foreach_copy_ 将同形 2D/3D 切片打包并转换至 [N, m, n]
                m_cat = torch.empty((total_n, m_dim, n_dim), dtype=work_dtype, device=device)
                m_dst = torch.split(m_cat, counts, dim=0)
                m_src = [it[1].reshape(-1, m_dim, n_dim) for it in bucket]
                torch._foreach_copy_(m_dst, m_src)
                del m_dst, m_src

                v_cat = torch.empty((total_n, m_dim, 1), dtype=torch.float32, device=device)
                v_dst = torch.split(v_cat, counts, dim=0)
                v_src = [it[2].view(-1, m_dim, 1) for it in bucket]
                torch._foreach_copy_(v_dst, v_src)

                o_work = _polar_express_5_batched(m_cat, inplace=True)
                del m_cat
                o_f = o_work.float().contiguous()
                del o_work

                row_sq = (o_f * o_f).mean(dim=-1, keepdim=True)
                beta2_first = bucket[0][4]
                if all(it[4] == beta2_first for it in bucket):
                    v_cat.lerp_(row_sq, 1.0 - beta2_first)
                else:
                    w_list = [1.0 - it[4] for it in bucket for _ in range(it[7])]
                    w_t = torch.tensor(w_list, dtype=torch.float32, device=device).view(total_n, 1, 1)
                    v_cat.lerp_(row_sq, w_t)
                del row_sq
                torch._foreach_copy_(v_src, v_dst)
                del v_dst, v_src

                raw_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                o_f.mul_(torch.rsqrt(v_cat + 1e-10))
                del v_cat
                cur_norm = o_f.norm(dim=(-2, -1), keepdim=True)
                aspect = math.sqrt(max(1.0, m_dim / max(1, n_dim)))
                o_f.mul_((raw_norm / cur_norm.clamp_min(1e-8)) * aspect)
                del raw_norm, cur_norm

                upd_views = torch.split(o_f, counts, dim=0)
                subgroups: dict[
                    tuple[int, torch.dtype],
                    tuple[float, float, list[torch.nn.Parameter], list[torch.Tensor]],
                ] = {}
                for it, u_view in zip(bucket, upd_views):
                    p = it[0]
                    g_idx, lr, wd = it[3], it[5], it[6]
                    key = (g_idx, p.dtype)
                    entry = subgroups.get(key)
                    if entry is None:
                        subgroups[key] = (lr, wd, [p], [u_view.reshape(p.shape)])
                    else:
                        entry[2].append(p)
                        entry[3].append(u_view.reshape(p.shape))

                for (_, p_dtype), (lr, wd, sub_ps, sub_upds) in subgroups.items():
                    _apply_cwd_update_(sub_ps, sub_upds, lr=lr, wd=wd, p_dtype=p_dtype)
                del upd_views, subgroups, o_f

        # Pass 3：AdamW 组：wd==0.0 在 CUDA fp32 上走 torch._fused_adamw_（保持 state["step"] 为 Python int），
        # wd>0.0（adamw_ctrl Cautious Weight Decay）与 CPU/非 fp32 走 _foreach 向量化。
        has_fused_adamw = hasattr(torch, "_fused_adamw_")
        step_tensor_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

        for group, active_params in adamw_tasks:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            b1, b2 = group.get("adamw_betas", (0.9, 0.95))
            b1 = float(b1)
            b2 = float(b2)
            eps = float(group.get("adamw_eps", 1e-8))

            fused_by_dev: dict[
                torch.device,
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            foreach_buckets: dict[
                tuple[torch.device, int, torch.dtype],
                tuple[list[torch.nn.Parameter], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}

            for p in active_params:
                st = self.state[p]
                t = int(st["step"]) + 1
                st["step"] = t
                exp_avg = st["exp_avg"]
                exp_avg_sq = st["exp_avg_sq"]
                g = p.grad.detach()

                can_fuse = (
                    has_fused_adamw
                    and wd == 0.0
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and g.dtype == torch.float32
                    and exp_avg.dtype == torch.float32
                    and exp_avg_sq.dtype == torch.float32
                    and not g.is_sparse
                    and not p.is_complex()
                    and p.data.is_contiguous()
                    and exp_avg.is_contiguous()
                    and exp_avg_sq.is_contiguous()
                )
                if can_fuse:
                    if not g.is_contiguous():
                        g = g.contiguous()
                    key_st = (p.device, t)
                    step_t = step_tensor_cache.get(key_st)
                    if step_t is None:
                        step_t = torch.full((), float(t), dtype=torch.float32, device=p.device)
                        step_tensor_cache[key_st] = step_t
                    entry = fused_by_dev.get(p.device)
                    if entry is None:
                        fused_by_dev[p.device] = ([p.data], [g], [exp_avg], [exp_avg_sq], [step_t])
                    else:
                        entry[0].append(p.data)
                        entry[1].append(g)
                        entry[2].append(exp_avg)
                        entry[3].append(exp_avg_sq)
                        entry[4].append(step_t)
                else:
                    g_f = g if g.dtype == torch.float32 else g.float()
                    fkey = (p.device, t, p.dtype)
                    fentry = foreach_buckets.get(fkey)
                    if fentry is None:
                        foreach_buckets[fkey] = ([p], [g_f], [exp_avg], [exp_avg_sq])
                    else:
                        fentry[0].append(p)
                        fentry[1].append(g_f)
                        fentry[2].append(exp_avg)
                        fentry[3].append(exp_avg_sq)

            for _, (ps, gs, eas, eass, steps) in fused_by_dev.items():
                torch._fused_adamw_(
                    ps,
                    gs,
                    eas,
                    eass,
                    [],
                    steps,
                    amsgrad=False,
                    lr=lr,
                    beta1=b1,
                    beta2=b2,
                    weight_decay=0.0,
                    eps=eps,
                    maximize=False,
                    grad_scale=None,
                    found_inf=None,
                )

            for (_, t, p_dtype), (ps, gs, eas, eass) in foreach_buckets.items():
                torch._foreach_lerp_(eas, gs, 1.0 - b1)
                g_sq = torch._foreach_mul(gs, gs)
                torch._foreach_lerp_(eass, g_sq, 1.0 - b2)
                del g_sq
                bc1 = 1.0 - (b1 ** t)
                bc2 = 1.0 - (b2 ** t)
                m_hat = torch._foreach_div(eas, bc1)
                v_hat = torch._foreach_div(eass, bc2)
                denom = torch._foreach_sqrt(v_hat)
                del v_hat
                torch._foreach_add_(denom, eps)
                upds = torch._foreach_div(m_hat, denom)
                del m_hat, denom
                _apply_cwd_update_(ps, upds, lr=lr, wd=wd, p_dtype=p_dtype)
                del upds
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
