# -*- coding: utf-8 -*-
"""Split r=0/r>=1 spherical-EMA LoopGate, 4D oscillation-free budget controller, and fused DDP reduction.

Provides two complementary layers of abstraction:
1. **Stateless mathematical primitives** (used directly by `LoopOmniV4Model` so all v0.4.0
   parameters and buffers remain registered at root level with 100% unchanged `state_dict()`
   key names and ordering):
   - `_symmetric_trapezoidal_ste` / `symmetric_trapezoidal_ste`
   - `ht_survival_weight` (Horvitz-Thompson `(1 - eps)^(-r)` survival weight)
   - `loop_alpha`, `loop_depth_slope`, `loop_r0_bias`, `loop_beta_weight`
   - `_resolve_beta_cold`, `_validate_positive_beta`, `_validate_budget_betas`
   - `resolve_geo_thresholds`, `compute_budget_targets`
   - `compute_split_loop_gate_logits` (split `r=0 / r>=1` spherical EMA + bounded outside-tanh `w_depth / b_r0`)
   - `record_split_loop_gate_step_stats`, `update_split_loop_gate_controller`
   - `update_geo_memory_controllers`, `fused_reduce_tensors`
2. **Standalone reusable `SplitLoopGate(nn.Module)`** (ready for `v0.5.0+` models to attach
   directly without rewriting 300 lines of gating, envelope-KKT, Newton threshold, and DDP reduction code).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.fused_ops import fused_soft_floor_norm_nvrtc
from .norm import AnchorRMSNorm, BF16Linear, _DELTA_H_SOFT_FLOOR_SQ


# ---------------------------------------------------------------------------
# 1. Symmetric Trapezoidal Probe STE & Horvitz-Thompson survival weight
# ---------------------------------------------------------------------------

def _symmetric_trapezoidal_ste(
    p: torch.Tensor,
    valid: torch.Tensor,
    *,
    eps: float,
    training_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对称梯形探针 STE 原语（LoopGate 与通用稀疏预算门控统一共用）。

    返回 `(want, run_mask, m_fwd, m_ste, next_keep)`:
      - `want = (p >= 0.5) & valid`
      - 训练态：`want=1` 中 `1-ε` 走 `m_fwd=1` (STE 缩放 `0.5/(1-ε)`)、`ε` 走 `probe_skip m_fwd=0` (缩放 `0.5/ε`)；
                `want=0` 中 `ε` 走 `explore_0 m_fwd=0`、`ε` 走 `explore_1 m_fwd=1` 单步不晋级，缩放均为 `0.5/ε`；
                `run_mask = want | explore_0 | explore_1`；
                期望梯度 `E[dL_CE/dp] = 0.5*(f'(0) + f'(1)) = f(1) - f(0)` 精确等于离散边际收益！
      - 推理/无梯度态：严格二元 `run_mask = want`, `m_fwd = m_ste = want.float()`, `next_keep = want`。
    """
    want = (p >= 0.5) & valid
    if (not training_grad) or eps <= 0.0:
        mf = want.float()
        return want, want, mf, mf, want
    u_rand = torch.rand_like(p)
    probe_skip = want & (u_rand < eps)
    keep_normal = want & (~probe_skip)
    explore_0 = (~want) & valid & (u_rand < eps)
    explore_1 = (~want) & valid & (u_rand >= eps) & (u_rand < 2.0 * eps)
    run_mask = want | explore_0 | explore_1
    m_fwd = (keep_normal | explore_1).float()
    s_keep = 0.5 / max(1.0 - eps, 1e-6)
    s_probe = 0.5 / max(eps, 1e-6)
    s_ste = torch.where(
        keep_normal,
        p.new_full((), s_keep),
        torch.where(probe_skip | explore_0 | explore_1, p.new_full((), s_probe), p.new_zeros(())),
    )
    m_ste = (m_fwd.detach() + s_ste * (p - p.detach())) * valid.float()
    return want, run_mask, m_fwd, m_ste, keep_normal


symmetric_trapezoidal_ste = _symmetric_trapezoidal_ste


def ht_survival_weight(r: int, *, eps: float, training_grad: bool) -> float:
    """Horvitz-Thompson `(1 - ε)^(-r)` 生存加权因子，保证每圈期望预算/梯度无偏。"""
    if training_grad and eps > 0.0:
        return 1.0 / ((1.0 - float(eps)) ** int(r))
    return 1.0


# ---------------------------------------------------------------------------
# 2. Bounded LoopGate parameter transforms & 4D budget beta/threshold helpers
# ---------------------------------------------------------------------------

def loop_alpha(raw_alpha_loop: torch.Tensor) -> torch.Tensor:
    return F.softplus(raw_alpha_loop)


def loop_depth_slope(w_loop_meta: torch.Tensor) -> torch.Tensor:
    """有界非正线性深度衰减斜率 w_depth ∈ (-1.2, 0.0)（置于 4·tanh(·/4) 之外，确保外推 R→16 必然停机且永不推偏 tanh）。"""
    return -1.2 * torch.sigmoid(w_loop_meta[0])


def loop_r0_bias(w_loop_meta: torch.Tensor) -> torch.Tensor:
    """有界独立 r=0 首次入核截距 b_r0 ∈ (-2.0, +2.0)（解耦 r=0 与 r>=1，避免高 b_ctrl_loop 绑死模态入核）。"""
    return 2.0 * torch.tanh(w_loop_meta[2] / 2.0)


def loop_beta_weight(raw_w_beta_loop: torch.Tensor) -> torch.Tensor:
    return F.softplus(raw_w_beta_loop)


def _resolve_beta_cold(beta_cold: float | None, beta_storage: float | None) -> float:
    """四维预算轴向后兼容解析：优先 beta_cold，其次旧别名 beta_storage，缺省 1.0。"""
    if beta_cold is not None:
        return float(beta_cold)
    if beta_storage is not None:
        return float(beta_storage)
    return 1.0


def _validate_positive_beta(name: str, val: float) -> float:
    fval = float(val)
    if not (math.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} 必须为有限正数 (> 0)，得到 {val!r}")
    return fval


def _validate_budget_betas(
    beta_compute: float,
    beta_cold: float | None,
    beta_storage: float | None,
    beta_hot: float,
    beta_bw: float,
) -> tuple[float, float, float, float]:
    """统一校验四门控预算倍率均为有限正数，返回 `(beta_compute, eff_beta_cold, beta_hot, beta_bw)`。"""
    bc = _validate_positive_beta("beta_compute", beta_compute)
    if beta_cold is not None:
        _validate_positive_beta("beta_cold", beta_cold)
    if beta_storage is not None:
        _validate_positive_beta("beta_storage", beta_storage)
    eff_cold = _resolve_beta_cold(beta_cold, beta_storage)
    bh = _validate_positive_beta("beta_hot", beta_hot)
    bb = _validate_positive_beta("beta_bw", beta_bw)
    return bc, eff_cold, bh, bb


resolve_beta_cold = _resolve_beta_cold
validate_positive_beta = _validate_positive_beta
validate_budget_betas = _validate_budget_betas


def resolve_geo_thresholds(
    tau_cold: torch.Tensor,
    tau_hot: torch.Tensor,
    tau_bw: torch.Tensor,
    *,
    eff_beta_cold: float,
    beta_hot: float,
    beta_bw: float,
    slot_bias_offset: float | None = None,
    page_bias_offset: float | None = None,
    bw_bias_offset: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """无 `.item()` 同步解析全几何三轴有效阈值 `(tau_cold_eff, tau_hot_eff, tau_bw_eff)`（显式 offset 严格覆写 beta）。"""
    if slot_bias_offset is not None:
        exp_c = max(-20.0, min(20.0, -0.5 * float(slot_bias_offset)))
        tau_cold_eff = tau_cold * math.exp(exp_c)
    else:
        tau_cold_eff = tau_cold * (max(eff_beta_cold, 1e-6) ** 0.5)

    if page_bias_offset is not None:
        exp_h = max(-20.0, min(20.0, -0.5 * float(page_bias_offset)))
        tau_hot_eff = tau_hot * math.exp(exp_h)
    else:
        tau_hot_eff = tau_hot * (max(beta_hot, 1e-6) ** 0.5)

    if bw_bias_offset is not None:
        tau_bw_eff = tau_bw - float(bw_bias_offset)
    else:
        tau_bw_eff = tau_bw + math.log(max(beta_bw, 1e-6))

    return tau_cold_eff, tau_hot_eff, tau_bw_eff


def compute_budget_targets(
    opt_step: torch.Tensor,
    cfg: Any,
    *,
    n_slot: int,
    n_coda_slot: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """无 `.item()` 纯张量四维物理硬件总量目标 `(T_comp, T_cold, T_hot, T_bw)`。"""
    step_f = opt_step.float()

    if cfg.enable_core_skip:
        prog_l = (step_f / float(max(1, cfg.loop_warmup_steps))).clamp(0.0, 1.0)
        t_comp = float(cfg.loop_warmup_depth) + prog_l * float(cfg.loop_target_depth - cfg.loop_warmup_depth)
    else:
        t_comp = step_f.new_full((), float(cfg.loop_steps))
    t_comp = t_comp.clamp_min(1e-4)

    if cfg.enable_slot_compression:
        prog_s = (step_f / float(max(1, cfg.slot_warmup_steps))).clamp(0.0, 1.0)
        t_cold = float(cfg.slot_warmup_rate) + prog_s * float(cfg.slot_target_rate - cfg.slot_warmup_rate)
    else:
        t_cold = step_f.new_full((), 1.0)
    t_cold = t_cold.clamp_min(1e-4)

    prog_p = (step_f / float(max(1, cfg.page_warmup_steps))).clamp(0.0, 1.0)
    t_page_rate = float(cfg.page_warmup_rate) + prog_p * float(cfg.page_target_rate - cfg.page_warmup_rate)
    t_hot = (t_cold * t_page_rate).clamp_min(1e-6)

    w_l0 = (float(cfg.d_raw) / float(2 * cfg.n_head * cfg.head_dim)) if cfg.enable_raw_expand else 0.0
    raw_hist_cap = max(0, min(32, int(cfg.max_raw_tokens) - int(cfg.raw_local_window)))
    slots_per_fetch_ref = float(cfg.l2_top_pages * cfg.l2_page_size) + w_l0 * float(raw_hist_cap)
    prog_b = (step_f / float(max(1, cfg.bw_warmup_steps))).clamp(0.0, 1.0)
    t_fetch_rate = float(cfg.bw_warmup_rate) + prog_b * float(cfg.bw_target_rate - cfg.bw_warmup_rate)
    t_bw = (
        ((t_comp + float(n_coda_slot)) / float(max(1, n_slot))) * t_fetch_rate * slots_per_fetch_ref
    ).clamp_min(1e-4)

    return t_comp, t_cold, t_hot, t_bw


# ---------------------------------------------------------------------------
# 3. Stateless split r=0/r>=1 spherical-EMA LoopGate math & controller updates
# ---------------------------------------------------------------------------

def compute_split_loop_gate_logits(
    h_in: torch.Tensor,
    dh_in: torch.Tensor,
    *,
    r: int,
    skip_norm: nn.Module,
    w_h_unit: torch.Tensor,
    w_dh_unit: torch.Tensor,
    w_loop_meta: torch.Tensor,
    alpha_l: torch.Tensor,
    w_depth: torch.Tensor,
    b_r0: torch.Tensor,
    b_ctrl_loop: torch.Tensor,
    lb_term: torch.Tensor | float,
    loop_h_mean_ema: torch.Tensor,
    loop_dh_mean_ema: torch.Tensor,
    loop_rel_mean_ema: torch.Tensor,
    loop_z0_mean_ema: torch.Tensor,
    z0_std_inv: torch.Tensor,
    loop_zr_mean_ema: torch.Tensor,
    zr_std_inv: torch.Tensor,
    sqrt_d: float,
    decouple_r0_ctrl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """拆分 `r=0 / r>=1` 因果球面 EMA 标准化 + `tanh` 外有界 `b_r0 / w_depth` 门控 logit 计算。

    当 `decouple_r0_ctrl=False`（默认）时，运算次序与原 `LoopOmniV4Model` 100% 逐比特一致；
    当 `decouple_r0_ctrl=True` 时，`r=0` 去除 `+ b_ctrl_loop`，避免全局深度截距锁死易词入核。
    """
    h_n = skip_norm(h_in)
    h_c = h_n.float() - loop_h_mean_ema
    proj_h = sqrt_d * F.linear(F.normalize(h_c, dim=-1, eps=1e-6), w_h_unit).squeeze(-1)

    if r == 0:
        z_raw = proj_h
        z_std = (z_raw - loop_z0_mean_ema) * z0_std_inv
        s_raw = alpha_l * z_std
        if decouple_r0_ctrl:
            u_r = 4.0 * torch.tanh(s_raw / 4.0) + b_r0 + lb_term
        else:
            u_r = 4.0 * torch.tanh(s_raw / 4.0) + b_r0 + b_ctrl_loop + lb_term
        return u_r, s_raw, z_raw, h_n, None, None

    dh_n = fused_soft_floor_norm_nvrtc(dh_in, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
    dh_c = dh_n.float() - loop_dh_mean_ema
    rms_h = h_in.float().pow(2).mean(dim=-1).add(1e-12).sqrt()
    rms_dh = dh_in.float().pow(2).mean(dim=-1).add(1e-12).sqrt()
    rel_dh = rms_dh / (rms_h + 1e-6)
    log1p_rel = torch.log1p(rel_dh)
    rel_c = log1p_rel - loop_rel_mean_ema
    proj_dh = sqrt_d * F.linear(F.normalize(dh_c, dim=-1, eps=1e-6), w_dh_unit).squeeze(-1)
    z_raw = proj_h + proj_dh + w_loop_meta[1] * rel_c
    z_std = (z_raw - loop_zr_mean_ema) * zr_std_inv
    s_raw = alpha_l * z_std
    u_r = 4.0 * torch.tanh(s_raw / 4.0) + w_depth * float(r - 1) + b_ctrl_loop + lb_term
    return u_r, s_raw, z_raw, h_n, dh_n, log1p_rel


@torch.no_grad()
def record_split_loop_gate_step_stats(
    *,
    r: int,
    h_n: torch.Tensor,
    dh_n: torch.Tensor | None,
    log1p_rel: torch.Tensor | None,
    z_raw: torch.Tensor,
    p_r_bud: torch.Tensor,
    alive_valid: torch.Tensor,
    ht_w: float,
    t_comp: torch.Tensor,
    b_scale: float,
    total_tokens: int,
    step_h_sum: torch.Tensor,
    step_h_cnt: torch.Tensor,
    step_dh_sum: torch.Tensor,
    step_rel_sum: torch.Tensor,
    step_z0_sum: torch.Tensor,
    step_z0_sq_sum: torch.Tensor,
    step_z0_cnt: torch.Tensor,
    step_zr_sum: torch.Tensor,
    step_zr_sq_sum: torch.Tensor,
    step_zr_cnt: torch.Tensor,
    step_gc_num: torch.Tensor,
    step_gc_w_sum: torch.Tensor,
) -> None:
    """无 `.item()` 同步累记单圈 `r` 的拆分球面 EMA 与一阶灵敏度统计。"""
    av_f = alive_valid.float()
    av_cnt = av_f.sum()
    step_h_sum.add_((h_n.detach().float() * av_f.unsqueeze(-1)).sum(dim=(0, 1)))
    step_h_cnt.add_(av_cnt)
    zr_det = z_raw.detach()
    if r == 0:
        step_z0_sum.add_((zr_det * av_f).sum())
        step_z0_sq_sum.add_((zr_det.pow(2) * av_f).sum())
        step_z0_cnt.add_(av_cnt)
    else:
        assert dh_n is not None and log1p_rel is not None
        step_dh_sum.add_((dh_n.detach().float() * av_f.unsqueeze(-1)).sum(dim=(0, 1)))
        step_rel_sum.add_((log1p_rel.detach() * av_f).sum())
        step_zr_sum.add_((zr_det * av_f).sum())
        step_zr_sq_sum.add_((zr_det.pow(2) * av_f).sum())
        step_zr_cnt.add_(av_cnt)
    gc_r = (p_r_bud.detach() * (1.0 - p_r_bud.detach()) * av_f * ht_w).sum() / t_comp
    step_gc_num.add_(gc_r)
    step_gc_w_sum.add_(float(b_scale) * gc_r / float(max(1, total_tokens)))


@torch.no_grad()
def update_split_loop_gate_controller(
    *,
    t_comp: torch.Tensor,
    b_ctrl_loop: torch.Tensor,
    loop_h_mean_ema: torch.Tensor,
    loop_dh_mean_ema: torch.Tensor,
    loop_rel_mean_ema: torch.Tensor,
    loop_z0_mean_ema: torch.Tensor,
    loop_z0_var_ema: torch.Tensor,
    loop_zr_mean_ema: torch.Tensor,
    loop_zr_var_ema: torch.Tensor,
    loop_g_ce_ema: torch.Tensor,
    loop_g_c_ema: torch.Tensor,
    lambda_loop: torch.Tensor,
    step_depth_sum: torch.Tensor,
    step_tok_cnt: torch.Tensor,
    step_h_sum: torch.Tensor,
    step_h_cnt: torch.Tensor,
    step_dh_sum: torch.Tensor,
    step_rel_sum: torch.Tensor,
    step_z0_sum: torch.Tensor,
    step_z0_sq_sum: torch.Tensor,
    step_z0_cnt: torch.Tensor,
    step_zr_sum: torch.Tensor,
    step_zr_sq_sum: torch.Tensor,
    step_zr_cnt: torch.Tensor,
    step_g_ce_sum: torch.Tensor,
    step_gc_w_sum: torch.Tensor,
    step_gc_num: torch.Tensor,
    step_gc_den: torch.Tensor,
) -> None:
    """零 `.item()` 同步一阶无振荡 LoopGate 更新（拆分 r=0/r>=1 EMA + 包络 KKT + 一阶牛顿阈值），随后清零步内缓冲。"""
    has_h = step_h_cnt > 0.5
    cnt_h = step_h_cnt.clamp_min(1.0)
    bh = step_h_sum / cnt_h
    loop_h_mean_ema.copy_(torch.where(has_h, 0.95 * loop_h_mean_ema + 0.05 * bh, loop_h_mean_ema))

    has_z0 = step_z0_cnt > 0.5
    cnt_z0 = step_z0_cnt.clamp_min(1.0)
    bz0 = step_z0_sum / cnt_z0
    bz0_var = (step_z0_sq_sum / cnt_z0 - bz0.pow(2)).clamp_min(1e-4)
    loop_z0_mean_ema.copy_(torch.where(has_z0, 0.95 * loop_z0_mean_ema + 0.05 * bz0, loop_z0_mean_ema))
    loop_z0_var_ema.copy_(torch.where(has_z0, 0.95 * loop_z0_var_ema + 0.05 * bz0_var, loop_z0_var_ema))

    has_zr = step_zr_cnt > 0.5
    cnt_zr = step_zr_cnt.clamp_min(1.0)
    bdh = step_dh_sum / cnt_zr
    brel = step_rel_sum / cnt_zr
    bzr = step_zr_sum / cnt_zr
    bzr_var = (step_zr_sq_sum / cnt_zr - bzr.pow(2)).clamp_min(1e-4)
    loop_dh_mean_ema.copy_(torch.where(has_zr, 0.95 * loop_dh_mean_ema + 0.05 * bdh, loop_dh_mean_ema))
    loop_rel_mean_ema.copy_(torch.where(has_zr, 0.95 * loop_rel_mean_ema + 0.05 * brel, loop_rel_mean_ema))
    loop_zr_mean_ema.copy_(torch.where(has_zr, 0.95 * loop_zr_mean_ema + 0.05 * bzr, loop_zr_mean_ema))
    loop_zr_var_ema.copy_(torch.where(has_zr, 0.95 * loop_zr_var_ema + 0.05 * bzr_var, loop_zr_var_ema))

    has_kkt = step_gc_w_sum > 1e-8
    new_g_ce = 0.85 * loop_g_ce_ema + 0.15 * step_g_ce_sum
    new_g_c = 0.85 * loop_g_c_ema + 0.15 * step_gc_w_sum
    loop_g_ce_ema.copy_(torch.where(has_kkt, new_g_ce, loop_g_ce_ema))
    loop_g_c_ema.copy_(torch.where(has_kkt, new_g_c, loop_g_c_ema))
    new_lam_l = (loop_g_ce_ema / (loop_g_c_ema + 1e-4)).clamp(0.0, 2.0)
    lambda_loop.copy_(torch.where(has_kkt, new_lam_l, lambda_loop))

    tot_cnt_l = step_tok_cnt.sum()
    has_l = tot_cnt_l > 1e-6
    global_d = step_depth_sum.sum() / tot_cnt_l.clamp_min(1e-6)
    err_l = (global_d - t_comp) / t_comp.clamp_min(1e-4)
    gc_unweighted = (step_gc_num / step_gc_den.clamp_min(1.0)).clamp_min(0.15)
    delta_b = (0.06 * err_l / gc_unweighted).clamp(-0.15, 0.15)
    new_b_ctrl = (b_ctrl_loop - delta_b).clamp(-6.0, 6.0)
    b_ctrl_loop.copy_(torch.where(has_l, new_b_ctrl, b_ctrl_loop))

    step_depth_sum.zero_()
    step_tok_cnt.zero_()
    step_h_sum.zero_()
    step_h_cnt.zero_()
    step_dh_sum.zero_()
    step_rel_sum.zero_()
    step_z0_sum.zero_()
    step_z0_sq_sum.zero_()
    step_z0_cnt.zero_()
    step_zr_sum.zero_()
    step_zr_sq_sum.zero_()
    step_zr_cnt.zero_()
    step_g_ce_sum.zero_()
    step_gc_w_sum.zero_()
    step_gc_num.zero_()
    step_gc_den.zero_()


@torch.no_grad()
def update_geo_memory_controllers(
    slot_modules: Sequence[Any],
    *,
    n_head: int,
    enable_slot_compression: bool,
    enable_l2_fetch_gate: bool,
    enable_adaptive_l2_pages: bool,
    t_cold: torch.Tensor,
    t_hot: torch.Tensor,
    t_bw: torch.Tensor,
    tau_cold: torch.Tensor,
    tau_hot: torch.Tensor,
    tau_bw: torch.Tensor,
) -> None:
    """零 `.item()` 更新冷/热/带宽三轴几何阈值（`tau_cold`, `tau_hot`, `tau_bw`）与 L1/L2 步进方差 EMA。"""
    if enable_slot_compression and slot_modules:
        tot_cnt_s = torch.stack([sm._step_nonforced_cnt for sm in slot_modules]).sum()
        tot_h_s = torch.stack([sm._step_nonforced_hard.sum() for sm in slot_modules]).sum()
        has_s = tot_cnt_s > 1e-6
        global_r = tot_h_s / (float(n_head) * tot_cnt_s).clamp_min(1e-6)
        err_cold = ((global_r - t_cold) / t_cold.clamp_min(1e-4)).clamp(-1.0, 2.0)
        new_tau_cold = (tau_cold * torch.exp(0.05 * err_cold)).clamp(0.05, 4.0)
        tau_cold.copy_(torch.where(has_s, new_tau_cold, tau_cold))
        for sm in slot_modules:
            sm._step_nonforced_cnt.zero_()
            sm._step_nonforced_hard.zero_()

    if enable_l2_fetch_gate and enable_adaptive_l2_pages and slot_modules:
        tot_tok_p = torch.stack([sm._step_page_tok_cnt for sm in slot_modules]).sum()
        tot_h_p = torch.stack([sm._step_page_nonforced_hard for sm in slot_modules]).sum()
        has_p = tot_tok_p > 1e-6
        global_hot = tot_h_p / tot_tok_p.clamp_min(1e-6)
        err_hot = ((global_hot - t_hot) / t_hot.clamp_min(1e-6)).clamp(-1.0, 2.0)
        new_tau_hot = (tau_hot * torch.exp(0.05 * err_hot)).clamp(0.05, 4.0)
        tau_hot.copy_(torch.where(has_p, new_tau_hot, tau_hot))
        for sm in slot_modules:
            sm._step_page_nonforced_cnt.zero_()
            sm._step_page_nonforced_hard.zero_()
            sm._step_page_tok_cnt.zero_()

    if enable_l2_fetch_gate and slot_modules:
        tot_bw_tok = torch.stack([sm._step_bw_tok_cnt for sm in slot_modules]).sum()
        tot_bw_slots = torch.stack([sm._step_bw_slots_sum for sm in slot_modules]).sum()
        has_b = tot_bw_tok > 1e-6
        global_bw = tot_bw_slots / tot_bw_tok.clamp_min(1e-6)
        err_bw = ((global_bw - t_bw) / t_bw.clamp_min(1e-4)).clamp(-1.0, 2.0)
        new_tau_bw = (tau_bw + 0.15 * err_bw).clamp(-10.0, 10.0)
        tau_bw.copy_(torch.where(has_b, new_tau_bw, tau_bw))
        for sm in slot_modules:
            sm._step_fetch_cnt.zero_()
            sm._step_fetch_hard.zero_()
            sm._step_bw_slots_sum.zero_()
            sm._step_bw_tok_cnt.zero_()

    for sm in slot_modules:
        has_k = sm._step_k_step_cnt > 0.5
        k_cnt_safe = sm._step_k_step_cnt.clamp_min(1.0)
        batch_k_var = (sm._step_k_step_sq_sum / k_cnt_safe).clamp_min(1e-4)
        sm.k_var_ema.copy_(torch.where(has_k, 0.95 * sm.k_var_ema + 0.05 * batch_k_var, sm.k_var_ema))
        sm._step_k_step_sq_sum.zero_()
        sm._step_k_step_cnt.zero_()

        has_sl = sm._step_slot_step_cnt > 0.5
        sl_cnt_safe = sm._step_slot_step_cnt.clamp_min(1.0)
        batch_sl_var = (sm._step_slot_step_sq_sum / sl_cnt_safe).clamp_min(1e-4)
        sm.slot_var_ema.copy_(torch.where(has_sl, 0.95 * sm.slot_var_ema + 0.05 * batch_sl_var, sm.slot_var_ema))
        sm._step_slot_step_sq_sum.zero_()
        sm._step_slot_step_cnt.zero_()


@torch.no_grad()
def fused_reduce_tensors(
    items: Sequence[tuple[torch.Tensor, bool]],
    reduce_fn: Callable[[torch.Tensor], torch.Tensor | None],
) -> None:
    """将多组标量/向量统计缓冲打包成单一 1D FP32 张量执行单次 DDP `all_reduce`，再原位写回。

    `items`: 序列 `[(dst_tensor, to_long_flag), ...]`。
    """
    if not items:
        return
    chunks = [
        (t.float().reshape(1) if t.ndim == 0 else t.float().reshape(-1))
        for t, _ in items
    ]
    packed = torch.cat(chunks, dim=0)
    reduced = reduce_fn(packed)
    if reduced is None:
        reduced = packed
    off = 0
    for dst, to_long in items:
        n = dst.numel()
        sl = reduced[off:off + n].view_as(dst)
        dst.copy_(sl.round().to(torch.long) if to_long else sl.to(dtype=dst.dtype))
        off += n


# ---------------------------------------------------------------------------
# 4. Standalone reusable SplitLoopGate nn.Module (ready for v0.5.0+ models)
# ---------------------------------------------------------------------------

class SplitLoopGate(nn.Module):
    """独立可挂接的拆分 `r=0 / r>=1` 球面 EMA LoopGate + 一阶无振荡牛顿阈值 + 包络 KKT 模块。

    供下一代架构（如 `v0.5.0`）直接组合复用，彻底免去重写 300 行门控/探针 STE/预算控制器/DDP 归约代码；
    底层与 `LoopOmniV4Model` 共享同一套无状态数学原语，保证数值与动力学行为完全一致。
    """

    def __init__(
        self,
        d_model: int,
        *,
        explore_prob: float = 0.05,
        n_modalities: int = 3,
        init_alpha: float = 0.35,
        init_b_ctrl: float = 1.6,
        init_lambda: float = 0.002,
        decouple_r0_ctrl: bool = False,
        init_b_r0_raw: float | None = None,
    ):
        super().__init__()
        d = int(d_model)
        self.d_model = d
        self.explore_prob = float(explore_prob)
        self.n_modalities = max(1, int(n_modalities))
        self._init_alpha = float(init_alpha)
        self._init_b_ctrl = float(init_b_ctrl)
        self._init_lambda = float(init_lambda)
        self.decouple_r0_ctrl = bool(decouple_r0_ctrl)
        self._init_b_r0_raw = (
            (0.0 if self.decouple_r0_ctrl else 0.65)
            if init_b_r0_raw is None
            else float(init_b_r0_raw)
        )

        self.skip_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.w_loop = BF16Linear(2 * d, 1, bias=False)
        self.w_loop_meta = nn.Parameter(torch.tensor([0.0, 0.3, self._init_b_r0_raw], dtype=torch.float32))
        init_raw_alpha = math.log(math.exp(self._init_alpha) - 1.0)
        self.raw_alpha_loop = nn.Parameter(torch.tensor(init_raw_alpha, dtype=torch.float32))
        init_raw_wb = math.log(math.e - 1.0)
        self.raw_w_beta_loop = nn.Parameter(torch.tensor(init_raw_wb, dtype=torch.float32))

        # Persistent controller & causal EMA buffers
        self.register_buffer("b_ctrl_loop", torch.full((), self._init_b_ctrl, dtype=torch.float32))
        self.register_buffer("loop_h_mean_ema", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("loop_dh_mean_ema", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("loop_rel_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_z0_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_z0_var_ema", torch.ones((), dtype=torch.float32))
        self.register_buffer("loop_zr_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_zr_var_ema", torch.ones((), dtype=torch.float32))
        self.register_buffer("loop_g_ce_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_g_c_ema", torch.full((), 0.5, dtype=torch.float32))
        self.register_buffer("lambda_loop", torch.full((), self._init_lambda, dtype=torch.float32))

        # Non-persistent per-step accumulators
        self.register_buffer("_step_loop_depth_sum", torch.zeros(self.n_modalities, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_tok_cnt", torch.zeros(self.n_modalities, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_h_sum", torch.zeros(d, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_h_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_dh_sum", torch.zeros(d, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_rel_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_g_ce_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_w_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_den", torch.zeros((), dtype=torch.float32), persistent=False)

        self.init_weights()

    def init_weights(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.skip_norm.weight)
            nn.init.normal_(self.w_loop.weight, mean=0.0, std=0.5)
            self.w_loop_meta[0] = 0.0
            self.w_loop_meta[1] = 0.3
            self.w_loop_meta[2] = self._init_b_r0_raw
            self.raw_alpha_loop.fill_(math.log(math.exp(self._init_alpha) - 1.0))
            self.raw_w_beta_loop.fill_(math.log(math.e - 1.0))
            self.b_ctrl_loop.fill_(self._init_b_ctrl)
            self.loop_h_mean_ema.zero_()
            self.loop_dh_mean_ema.zero_()
            self.loop_rel_mean_ema.zero_()
            self.loop_z0_mean_ema.zero_()
            self.loop_z0_var_ema.fill_(1.0)
            self.loop_zr_mean_ema.zero_()
            self.loop_zr_var_ema.fill_(1.0)
            self.loop_g_ce_ema.zero_()
            self.loop_g_c_ema.fill_(0.5)
            self.lambda_loop.fill_(self._init_lambda)
            self.reset_step_counters()

    def set_trainable(self, enabled: bool) -> None:
        flag = bool(enabled)
        for p in self.parameters():
            p.requires_grad_(flag)

    def alpha_loop(self) -> torch.Tensor:
        return loop_alpha(self.raw_alpha_loop)

    def loop_depth_slope(self) -> torch.Tensor:
        return loop_depth_slope(self.w_loop_meta)

    def loop_r0_bias(self) -> torch.Tensor:
        return loop_r0_bias(self.w_loop_meta)

    def w_beta_loop(self) -> torch.Tensor:
        return loop_beta_weight(self.raw_w_beta_loop)

    def prepare_step_cache(self) -> dict[str, Any]:
        """预计算单次前向内跨圈共享的单位投影向量与反标准差，免除每圈重复 normalize。"""
        d = self.d_model
        return {
            "sqrt_d": math.sqrt(float(d)),
            "alpha_l": self.alpha_loop(),
            "w_depth": self.loop_depth_slope(),
            "b_r0": self.loop_r0_bias(),
            "w_h_unit": F.normalize(self.w_loop.weight[:, :d].float(), dim=-1, eps=1e-6),
            "w_dh_unit": F.normalize(self.w_loop.weight[:, d:].float(), dim=-1, eps=1e-6),
            "z0_std_inv": torch.rsqrt(self.loop_z0_var_ema.clamp_min(1e-4)),
            "zr_std_inv": torch.rsqrt(self.loop_zr_var_ema.clamp_min(1e-4)),
        }

    def forward_round(
        self,
        h_alive: torch.Tensor,
        dh_alive: torch.Tensor,
        alive_valid: torch.Tensor,
        *,
        r: int,
        lb_term: torch.Tensor | float,
        t_comp: torch.Tensor,
        beta_compute: float = 1.0,
        b_scale: float = 1.0,
        total_tokens: int | None = None,
        record_stats: bool = True,
        step_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """执行单圈 `r` 的门控前向、HT 预算累加、纯 CE hook 注册与对称梯形探针 STE。"""
        cache = self.prepare_step_cache() if step_cache is None else step_cache
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        h_det = h_alive.detach()
        dh_det = dh_alive.detach()

        u_r, s_raw, z_raw, h_n, dh_n, log1p_rel = compute_split_loop_gate_logits(
            h_det,
            dh_det,
            r=r,
            skip_norm=self.skip_norm,
            w_h_unit=cache["w_h_unit"],
            w_dh_unit=cache["w_dh_unit"],
            w_loop_meta=self.w_loop_meta,
            alpha_l=cache["alpha_l"],
            w_depth=cache["w_depth"],
            b_r0=cache["b_r0"],
            b_ctrl_loop=self.b_ctrl_loop,
            lb_term=lb_term,
            loop_h_mean_ema=self.loop_h_mean_ema,
            loop_dh_mean_ema=self.loop_dh_mean_ema,
            loop_rel_mean_ema=self.loop_rel_mean_ema,
            loop_z0_mean_ema=self.loop_z0_mean_ema,
            z0_std_inv=cache["z0_std_inv"],
            loop_zr_mean_ema=self.loop_zr_mean_ema,
            zr_std_inv=cache["zr_std_inv"],
            sqrt_d=cache["sqrt_d"],
            decouple_r0_ctrl=self.decouple_r0_ctrl,
        )
        p_r_bud = torch.sigmoid(u_r)
        ht_w = ht_survival_weight(r, eps=self.explore_prob, training_grad=in_train_grad)

        budget_term = h_alive.new_zeros((), dtype=torch.float32)
        if in_train_grad:
            eff_lam_l = float(beta_compute) * self.lambda_loop
            budget_term = (eff_lam_l * (p_r_bud / t_comp) * alive_valid.float() * ht_w).sum()

        if in_train_grad and record_stats:
            tot_tok = int(h_alive.size(0) * h_alive.size(1)) if total_tokens is None else int(total_tokens)
            record_split_loop_gate_step_stats(
                r=r,
                h_n=h_n,
                dh_n=dh_n,
                log1p_rel=log1p_rel,
                z_raw=z_raw,
                p_r_bud=p_r_bud,
                alive_valid=alive_valid,
                ht_w=ht_w,
                t_comp=t_comp,
                b_scale=b_scale,
                total_tokens=tot_tok,
                step_h_sum=self._step_loop_h_sum,
                step_h_cnt=self._step_loop_h_cnt,
                step_dh_sum=self._step_loop_dh_sum,
                step_rel_sum=self._step_loop_rel_sum,
                step_z0_sum=self._step_loop_z0_sum,
                step_z0_sq_sum=self._step_loop_z0_sq_sum,
                step_z0_cnt=self._step_loop_z0_cnt,
                step_zr_sum=self._step_loop_zr_sum,
                step_zr_sq_sum=self._step_loop_zr_sq_sum,
                step_zr_cnt=self._step_loop_zr_cnt,
                step_gc_num=self._step_loop_gc_num,
                step_gc_w_sum=self._step_loop_gc_w_sum,
            )
            if u_r.requires_grad:
                u_r_ce = u_r + 0.0
                _gce_buf = self._step_loop_g_ce_sum

                def _accum_loop_g_ce(g: torch.Tensor, _b: torch.Tensor = _gce_buf) -> None:
                    _b.add_((-g.detach().float()).sum())

                u_r_ce.register_hook(_accum_loop_g_ce)
                p_r_ce = torch.sigmoid(u_r_ce)
            else:
                p_r_ce = p_r_bud
        else:
            p_r_ce = p_r_bud

        want, run_mask, m_fwd, m_r, next_keep = _symmetric_trapezoidal_ste(
            p_r_ce, alive_valid, eps=self.explore_prob, training_grad=in_train_grad
        )
        return {
            "u_r": u_r,
            "s_raw": s_raw,
            "p_r_bud": p_r_bud,
            "ht_w": ht_w,
            "budget_term": budget_term,
            "want": want,
            "run_mask": run_mask,
            "m_fwd": m_fwd,
            "m_r": m_r,
            "next_keep": next_keep,
        }

    def finalize_forward_stats(
        self,
        token_depth: torch.Tensor,
        *,
        modality_id: torch.Tensor | None = None,
        record_stats: bool = True,
    ) -> None:
        """在循环结束后记入有效总词数与各模态期望深度，供 `update_controller` 消费。"""
        if not (record_stats and self.training and torch.is_grad_enabled()):
            return
        with torch.no_grad():
            B, T = token_depth.shape
            self._step_loop_gc_den.add_(float(B * T))
            if modality_id is None:
                self._step_loop_tok_cnt[0].add_(float(B * T))
                self._step_loop_depth_sum[0].add_(token_depth.sum())
            else:
                for m_idx in range(self.n_modalities):
                    m_sel = (modality_id == m_idx).float()
                    self._step_loop_tok_cnt[m_idx].add_(m_sel.sum())
                    self._step_loop_depth_sum[m_idx].add_((token_depth * m_sel).sum())

    def step_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        """返回需并入融合 DDP `all_reduce` 的全部步内缓冲列表。"""
        return [
            (self._step_loop_depth_sum, False),
            (self._step_loop_tok_cnt, False),
            (self._step_loop_h_sum, False),
            (self._step_loop_h_cnt, False),
            (self._step_loop_dh_sum, False),
            (self._step_loop_rel_sum, False),
            (self._step_loop_z0_sum, False),
            (self._step_loop_z0_sq_sum, False),
            (self._step_loop_z0_cnt, False),
            (self._step_loop_zr_sum, False),
            (self._step_loop_zr_sq_sum, False),
            (self._step_loop_zr_cnt, False),
            (self._step_loop_g_ce_sum, False),
            (self._step_loop_gc_w_sum, False),
            (self._step_loop_gc_num, False),
            (self._step_loop_gc_den, False),
        ]

    @torch.no_grad()
    def reset_step_counters(self) -> None:
        for buf, _ in self.step_reduction_items():
            buf.zero_()

    @torch.no_grad()
    def update_controller(
        self,
        t_comp: torch.Tensor | float,
        *,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor | None] | None = None,
    ) -> None:
        """执行可选 DDP 融合归约 + 拆分球面 EMA / 包络 KKT / 一阶牛顿阈值更新。"""
        if reduce_fn is not None:
            fused_reduce_tensors(self.step_reduction_items(), reduce_fn)
        tc = t_comp if torch.is_tensor(t_comp) else self.b_ctrl_loop.new_tensor(float(t_comp))
        update_split_loop_gate_controller(
            t_comp=tc.clamp_min(1e-4),
            b_ctrl_loop=self.b_ctrl_loop,
            loop_h_mean_ema=self.loop_h_mean_ema,
            loop_dh_mean_ema=self.loop_dh_mean_ema,
            loop_rel_mean_ema=self.loop_rel_mean_ema,
            loop_z0_mean_ema=self.loop_z0_mean_ema,
            loop_z0_var_ema=self.loop_z0_var_ema,
            loop_zr_mean_ema=self.loop_zr_mean_ema,
            loop_zr_var_ema=self.loop_zr_var_ema,
            loop_g_ce_ema=self.loop_g_ce_ema,
            loop_g_c_ema=self.loop_g_c_ema,
            lambda_loop=self.lambda_loop,
            step_depth_sum=self._step_loop_depth_sum,
            step_tok_cnt=self._step_loop_tok_cnt,
            step_h_sum=self._step_loop_h_sum,
            step_h_cnt=self._step_loop_h_cnt,
            step_dh_sum=self._step_loop_dh_sum,
            step_rel_sum=self._step_loop_rel_sum,
            step_z0_sum=self._step_loop_z0_sum,
            step_z0_sq_sum=self._step_loop_z0_sq_sum,
            step_z0_cnt=self._step_loop_z0_cnt,
            step_zr_sum=self._step_loop_zr_sum,
            step_zr_sq_sum=self._step_loop_zr_sq_sum,
            step_zr_cnt=self._step_loop_zr_cnt,
            step_g_ce_sum=self._step_loop_g_ce_sum,
            step_gc_w_sum=self._step_loop_gc_w_sum,
            step_gc_num=self._step_loop_gc_num,
            step_gc_den=self._step_loop_gc_den,
        )


__all__ = [
    "SplitLoopGate",
    "_resolve_beta_cold",
    "_symmetric_trapezoidal_ste",
    "_validate_budget_betas",
    "_validate_positive_beta",
    "compute_budget_targets",
    "compute_split_loop_gate_logits",
    "fused_reduce_tensors",
    "ht_survival_weight",
    "loop_alpha",
    "loop_beta_weight",
    "loop_depth_slope",
    "loop_r0_bias",
    "record_split_loop_gate_step_stats",
    "resolve_beta_cold",
    "resolve_geo_thresholds",
    "symmetric_trapezoidal_ste",
    "update_geo_memory_controllers",
    "update_split_loop_gate_controller",
    "validate_budget_betas",
    "validate_positive_beta",
]
