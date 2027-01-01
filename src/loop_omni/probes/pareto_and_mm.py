# -*- coding: utf-8 -*-
"""四维 Pareto 预算扫描、多模态 R=0 跳核/动态 K·M 探针与原文/视觉抽检。

核心能力：
1. ``pareto_beta_hot_bounds`` / ``_pareto_beta_hot_bounds`` 与 ``evaluate_pareto_4d_sweep``：
   只读提炼自 ``scripts/run_v040_cloud_ablation.py`` 与 ``src/train.py``，对
   ``beta_compute / beta_cold / beta_hot / beta_bw`` 四轴做单调性扫描；
2. ``evaluate_mm_r0_probe``：在多模态验证流上分模态精确统计（token 加权）：
   - ``r0_frac_{text,vis,aud}``
   - ``core_active_rate_{text,vis,aud}``
   - ``loop_depth_mean_{text,vis,aud}``
   并完整兼容 v0.5.0 动态 K/M 模型额外上报：
   - ``mean_k_{text,vis,aud}``、``std_k_text``
   - ``mean_m_{text,vis,aud}``、``std_m_text``
   - ``va_to_text_boundary_active_rate``（支持按 ``modality_id`` 边界自动检测或模型探针直报）；
3. ``evaluate_raw_and_vis_checks``：复用版 Raw-Drop 增益、视觉可达性与轻量 ``beta_compute`` 抽检。
"""
from __future__ import annotations

from collections.abc import Sequence
import inspect
import math
from typing import Any

import torch

from .val_bpb import (
    _get_forward_params,
    _slice_batch_row,
    _unpack_forward_output,
    evaluate_mm_bpb,
    invoke_model_forward,
)

# Plan A 训练期 Pareto 采样中 beta_hot 下界保护（防止 beta_hot=0.2 触发爆页 58s 尖峰）
PARETO_BETA_HOT_MIN: float = 0.5

_MOD_NAMES: tuple[str, str, str] = ("text", "vis", "aud")


def pareto_beta_hot_bounds(beta_min: float, beta_max: float) -> tuple[float, float]:
    """返回训练期 Pareto 采样 ``beta_hot`` 安全上下界（下界强制 ``>= 0.5``）。"""
    lo = max(PARETO_BETA_HOT_MIN, float(beta_min))
    hi = max(lo, float(beta_max))
    return lo, hi


# 向后兼容 src/train.py 私有命名
_pareto_beta_hot_bounds = pareto_beta_hot_bounds


def _probe_scalar(probes: dict[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(probes, dict):
        return None
    for k in keys:
        if k not in probes:
            continue
        v = probes[k]
        if torch.is_tensor(v):
            if v.numel() == 1:
                fv = float(v.detach().float().item())
                return fv if math.isfinite(fv) else None
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
    return None


def _round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _infer_device(model: torch.nn.Module, device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


@torch.no_grad()
def evaluate_pareto_4d_sweep(
    model: torch.nn.Module,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    device: torch.device | str | None = None,
    *,
    betas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """四维正交 Pareto 预算扫描：分别拨动 ``beta_compute / beta_cold / beta_hot / beta_bw``。"""
    dev = _infer_device(model, device)
    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    try:
        f_params = _get_forward_params(model)
        x = probe_x[:1].to(dev)
        y = probe_y[:1].to(dev)
        rst = torch.zeros_like(x, dtype=torch.bool)
        rst[:, 0] = True
        doc = torch.zeros_like(x, dtype=torch.int32)

        cold_key = "beta_cold" if "beta_cold" in f_params else "beta_storage"
        has_compute = "beta_compute" in f_params
        has_cold = cold_key in f_params
        has_hot = "beta_hot" in f_params
        has_bw = "beta_bw" in f_params

        if betas is not None:
            beta_vals = tuple(float(b) for b in betas)
        else:
            beta_vals = (max(0.5, PARETO_BETA_HOT_MIN), 1.0, 2.0)

        axes_spec = [
            ("beta_compute", "beta_compute", "depth_mean", has_compute),
            ("beta_cold", cold_key, "slot_rate", has_cold),
            ("beta_hot", "beta_hot", "page_rate", has_hot),
            ("beta_bw", "beta_bw", "fetch_rate", has_bw),
        ]

        out: dict[str, Any] = {}
        for axis_label, kw_name, primary_metric, supported in axes_spec:
            if not supported:
                out[axis_label] = {"supported": False, "points": {}}
                continue

            axis_rows: dict[str, Any] = {}
            for bv in beta_vals:
                call_kw: dict[str, Any] = {}
                if "reset_mask" in f_params:
                    call_kw["reset_mask"] = rst
                if "doc_id" in f_params:
                    call_kw["doc_id"] = doc
                if "record_stats" in f_params:
                    call_kw["record_stats"] = True
                if has_compute:
                    call_kw["beta_compute"] = 1.0
                if has_cold:
                    call_kw[cold_key] = 1.0
                if has_hot:
                    call_kw["beta_hot"] = 1.0
                if has_bw:
                    call_kw["beta_bw"] = 1.0
                call_kw[kw_name] = float(bv)

                if has_lp:
                    model.last_probes = {}
                _, loss_t = _unpack_forward_output(model(x, y, **call_kw))
                lp = getattr(model, "last_probes", None)
                axis_rows[f"{bv:.1f}"] = {
                    "loss": _round_opt(float(loss_t.detach().float().item())) if loss_t is not None else None,
                    "depth_mean": _round_opt(_probe_scalar(lp, "depth_mean", "loop_depth_mean"), 5),
                    "slot_rate": _round_opt(_probe_scalar(lp, "slot_rate"), 5),
                    "slot_min_head_rate": _round_opt(_probe_scalar(lp, "slot_min_head_rate"), 5),
                    "slot_max_head_rate": _round_opt(_probe_scalar(lp, "slot_max_head_rate"), 5),
                    "page_rate": _round_opt(_probe_scalar(lp, "page_rate"), 5),
                    "hot_pages_per_tok": _round_opt(_probe_scalar(lp, "hot_pages_per_tok"), 6),
                    "avg_page_slots": _round_opt(_probe_scalar(lp, "avg_page_slots"), 3),
                    "fetch_rate": _round_opt(_probe_scalar(lp, "fetch_rate"), 5),
                    "bw_slots_per_tok": _round_opt(_probe_scalar(lp, "bw_slots_per_tok"), 4),
                }

            sorted_keys = [f"{b:.1f}" for b in sorted(beta_vals)]
            vals = [axis_rows[k].get(primary_metric) for k in sorted_keys]
            monotonic = all(v is not None for v in vals) and all(
                vals[i] + 1e-4 >= vals[i + 1] for i in range(len(vals) - 1)
            )
            out[axis_label] = {
                "supported": True,
                "primary_metric": primary_metric,
                "monotonic_non_increasing": bool(monotonic),
                "points": axis_rows,
            }
        return out
    finally:
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)


class _MomentAcc:
    """精确合并多批均值与方差（支持逐样本张量与批汇总均值/标准差的全方差定律合并）。"""

    def __init__(self) -> None:
        self.sum_x: float = 0.0
        self.sum_x2: float = 0.0
        self.weight: float = 0.0

    def add_tensor(self, t: torch.Tensor) -> None:
        if t.numel() == 0:
            return
        vals = t.detach().double().reshape(-1)
        finite = torch.isfinite(vals)
        vals = vals[finite]
        if vals.numel() == 0:
            return
        self.sum_x += float(vals.sum().item())
        self.sum_x2 += float((vals * vals).sum().item())
        self.weight += float(vals.numel())

    def add_moments(self, mean: float, std: float | None, weight: float) -> None:
        if weight <= 0.0 or not math.isfinite(mean):
            return
        self.sum_x += weight * mean
        var = (std * std) if (std is not None and math.isfinite(std) and std >= 0.0) else 0.0
        self.sum_x2 += weight * (var + mean * mean)
        self.weight += weight

    @property
    def mean(self) -> float | None:
        if self.weight <= 0.0:
            return None
        return self.sum_x / self.weight

    @property
    def std(self) -> float | None:
        if self.weight <= 0.0:
            return None
        mu = self.sum_x / self.weight
        var = max(0.0, self.sum_x2 / self.weight - mu * mu)
        return math.sqrt(var)


def _find_first_tensor(probes: dict[str, Any] | None, *keys: str) -> torch.Tensor | None:
    if not isinstance(probes, dict):
        return None
    for k in keys:
        v = probes.get(k)
        if torch.is_tensor(v):
            return v
    return None


@torch.no_grad()
def evaluate_mm_r0_probe(
    model: torch.nn.Module,
    val_batches,
    device: torch.device | str | None = None,
    *,
    token_bytes: torch.Tensor | None = None,
) -> dict[str, Any]:
    """多模态验证流分模态 ``R=0`` 跳核、核心活跃率、循环深度与 v5 动态 K/M 统一探针。

    精确按 token 数量加权统计：
    - ``r0_frac_{text,vis,aud}``
    - ``core_active_rate_{text,vis,aud}``
    - ``loop_depth_mean_{text,vis,aud}``
    并完整兼容 v5 动态 K/M 模型额外上报：
    - ``mean_k_{text,vis,aud}``、``std_k_text``
    - ``mean_m_{text,vis,aud}``、``std_m_text``
    - ``va_to_text_boundary_active_rate``
    """
    dev = _infer_device(model, device)
    batch_list = list(val_batches)
    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()

    f_params = _get_forward_params(model)

    # 逐模态 token 加权累计器（0=text, 1=vis, 2=aud）
    mod_tok_cnt = [0, 0, 0]
    core_act_num = [0.0, 0.0, 0.0]
    core_act_den = [0.0, 0.0, 0.0]
    r0_num = [0.0, 0.0, 0.0]
    r0_den = [0.0, 0.0, 0.0]
    depth_num = [0.0, 0.0, 0.0]
    depth_den = [0.0, 0.0, 0.0]

    # v5 动态 K / M 累计器
    k_acc = [_MomentAcc(), _MomentAcc(), _MomentAcc()]
    m_acc = [_MomentAcc(), _MomentAcc(), _MomentAcc()]
    has_any_km = False

    # V/A -> Text 边界活跃率累计器
    va_bdy_num = 0.0
    va_bdy_den = 0.0
    va_bdy_tokens_total = 0

    try:
        for batch in batch_list:
            if isinstance(batch, dict):
                tokens = batch.get("tokens")
                if tokens is None:
                    continue
                mod = batch.get("modality_id")
                if not torch.is_tensor(mod):
                    mod = torch.zeros_like(tokens, dtype=torch.int64)
                else:
                    mod = mod.to(device=dev)
                call_batch = {
                    k: (v.to(dev) if torch.is_tensor(v) and v.device != dev else v)
                    for k, v in batch.items()
                }
            else:
                x, y = batch
                tokens = x.to(dev)
                mod = torch.zeros_like(tokens, dtype=torch.int64)
                call_batch = (tokens, y.to(dev))

            B, T = int(mod.size(0)), int(mod.size(1))
            batch_mod_counts = [int((mod == mi).sum().item()) for mi in range(3)]
            for mi in range(3):
                mod_tok_cnt[mi] += batch_mod_counts[mi]

            # 自动识别 V/A -> Text 边界位：t >= 1 且 modality[t-1] in {1, 2} 且 modality[t] == 0
            va_to_text_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
            if T >= 2:
                va_to_text_mask[:, 1:] = (mod[:, :-1] != 0) & (mod[:, 1:] == 0)
            n_bdy_batch = int(va_to_text_mask.sum().item())
            va_bdy_tokens_total += n_bdy_batch

            if has_lp:
                model.last_probes = {}
            invoke_model_forward(
                model,
                call_batch,
                forward_params=f_params,
                extra_kw={"record_stats": True},
            )
            lp = getattr(model, "last_probes", None)
            if not isinstance(lp, dict):
                lp = {}

            # --- 1. 核心活跃率 / R=0 跳核率 / 循环深度 ---
            per_tok_depth = _find_first_tensor(lp, "loop_depth_per_tok", "token_loop_depths", "depth_per_tok")
            per_tok_act = _find_first_tensor(lp, "core_active_mask", "core_active_per_tok")
            per_tok_r0 = _find_first_tensor(lp, "r0_mask", "r0_per_tok")

            if per_tok_act is not None and tuple(per_tok_act.shape[:2]) == (B, T):
                act_f = per_tok_act.detach().float().to(dev)
                for mi in range(3):
                    m_sel = mod == mi
                    cnt = int(m_sel.sum().item())
                    if cnt > 0:
                        core_act_num[mi] += float(act_f[m_sel].sum().item())
                        core_act_den[mi] += float(cnt)
            elif per_tok_depth is not None and tuple(per_tok_depth.shape[:2]) == (B, T):
                d_f = per_tok_depth.detach().float().to(dev)
                act_f = (d_f > 0.0).float()
                for mi in range(3):
                    m_sel = mod == mi
                    cnt = int(m_sel.sum().item())
                    if cnt > 0:
                        core_act_num[mi] += float(act_f[m_sel].sum().item())
                        core_act_den[mi] += float(cnt)
            else:
                # 优先读取 LoopOmniV4Model 精确 (num, den) 缓冲
                c_num = getattr(model, "_last_core_active_num", None)
                c_den = getattr(model, "_last_core_active_den", None)
                if torch.is_tensor(c_num) and torch.is_tensor(c_den) and c_num.numel() == 3 and c_den.numel() == 3:
                    for mi in range(3):
                        dv = float(c_den[mi].detach().float().item())
                        if dv > 0.0:
                            core_act_num[mi] += float(c_num[mi].detach().float().item())
                            core_act_den[mi] += dv
                else:
                    for mi, mname in enumerate(_MOD_NAMES):
                        rv = _probe_scalar(lp, f"core_active_rate_{mname}")
                        if rv is not None and rv >= 0.0 and batch_mod_counts[mi] > 0:
                            core_act_num[mi] += rv * float(batch_mod_counts[mi])
                            core_act_den[mi] += float(batch_mod_counts[mi])

            if per_tok_r0 is not None and tuple(per_tok_r0.shape[:2]) == (B, T):
                r0_f = per_tok_r0.detach().float().to(dev)
                for mi in range(3):
                    m_sel = mod == mi
                    cnt = int(m_sel.sum().item())
                    if cnt > 0:
                        r0_num[mi] += float(r0_f[m_sel].sum().item())
                        r0_den[mi] += float(cnt)
            elif per_tok_depth is not None and tuple(per_tok_depth.shape[:2]) == (B, T):
                r0_f = (per_tok_depth.detach().float().to(dev) <= 0.0).float()
                for mi in range(3):
                    m_sel = mod == mi
                    cnt = int(m_sel.sum().item())
                    if cnt > 0:
                        r0_num[mi] += float(r0_f[m_sel].sum().item())
                        r0_den[mi] += float(cnt)
            else:
                for mi, mname in enumerate(_MOD_NAMES):
                    r0v = _probe_scalar(lp, f"r0_frac_{mname}")
                    if r0v is not None and r0v >= 0.0 and batch_mod_counts[mi] > 0:
                        r0_num[mi] += r0v * float(batch_mod_counts[mi])
                        r0_den[mi] += float(batch_mod_counts[mi])

            if per_tok_depth is not None and tuple(per_tok_depth.shape[:2]) == (B, T):
                d_f = per_tok_depth.detach().float().to(dev)
                for mi in range(3):
                    m_sel = mod == mi
                    cnt = int(m_sel.sum().item())
                    if cnt > 0:
                        depth_num[mi] += float(d_f[m_sel].sum().item())
                        depth_den[mi] += float(cnt)
            else:
                l_num = getattr(model, "_last_loop_depth_num", None)
                l_den = getattr(model, "_last_loop_depth_den", None)
                if torch.is_tensor(l_num) and torch.is_tensor(l_den) and l_num.numel() == 3 and l_den.numel() == 3:
                    for mi in range(3):
                        dv = float(l_den[mi].detach().float().item())
                        if dv > 0.0:
                            depth_num[mi] += float(l_num[mi].detach().float().item())
                            depth_den[mi] += dv
                else:
                    for mi, mname in enumerate(_MOD_NAMES):
                        dv = _probe_scalar(lp, f"loop_depth_mean_{mname}")
                        if dv is not None and dv >= 0.0 and batch_mod_counts[mi] > 0:
                            depth_num[mi] += dv * float(batch_mod_counts[mi])
                            depth_den[mi] += float(batch_mod_counts[mi])

            # --- 2. V/A -> Text 边界活跃率 ---
            explicit_bdy_mask = _find_first_tensor(lp, "va_to_text_boundary_mask")
            eff_bdy_mask = (
                explicit_bdy_mask.detach().to(device=dev, dtype=torch.bool)
                if (explicit_bdy_mask is not None and tuple(explicit_bdy_mask.shape[:2]) == (B, T))
                else va_to_text_mask
            )
            eff_bdy_cnt = int(eff_bdy_mask.sum().item())

            b_num = getattr(model, "_last_va_to_text_num", None)
            b_den = getattr(model, "_last_va_to_text_den", None)
            if torch.is_tensor(b_num) and torch.is_tensor(b_den) and float(b_den.detach().float().item()) > 0.0:
                va_bdy_num += float(b_num.detach().float().item())
                va_bdy_den += float(b_den.detach().float().item())
            elif per_tok_act is not None and tuple(per_tok_act.shape[:2]) == (B, T) and eff_bdy_cnt > 0:
                va_bdy_num += float(per_tok_act.detach().float().to(dev)[eff_bdy_mask].sum().item())
                va_bdy_den += float(eff_bdy_cnt)
            elif per_tok_depth is not None and tuple(per_tok_depth.shape[:2]) == (B, T) and eff_bdy_cnt > 0:
                va_bdy_num += float((per_tok_depth.detach().float().to(dev)[eff_bdy_mask] > 0.0).float().sum().item())
                va_bdy_den += float(eff_bdy_cnt)
            else:
                bdy_scalar = _probe_scalar(lp, "va_to_text_boundary_active_rate")
                if bdy_scalar is not None and bdy_scalar >= 0.0:
                    w = float(eff_bdy_cnt) if eff_bdy_cnt > 0 else 1.0
                    va_bdy_num += bdy_scalar * w
                    va_bdy_den += w

            # --- 3. v5 动态 K / M 统计（兼容逐 token 张量、逐块张量或标量探针） ---
            k_tok = _find_first_tensor(lp, "k_per_tok", "token_k")
            m_tok = _find_first_tensor(lp, "m_per_tok", "token_m")
            block_k = _find_first_tensor(lp, "block_k")
            block_m = _find_first_tensor(lp, "block_m")
            block_mod = _find_first_tensor(lp, "block_modality", "block_modality_id")

            if k_tok is not None and tuple(k_tok.shape[:2]) == (B, T):
                has_any_km = True
                kt = k_tok.detach().to(dev)
                for mi in range(3):
                    m_sel = mod == mi
                    if bool(m_sel.any().item()):
                        k_acc[mi].add_tensor(kt[m_sel])
            elif block_k is not None and block_mod is not None and block_k.shape == block_mod.shape:
                has_any_km = True
                bk = block_k.detach().to(dev)
                bm_id = block_mod.detach().to(dev)
                for mi in range(3):
                    m_sel = bm_id == mi
                    if bool(m_sel.any().item()):
                        k_acc[mi].add_tensor(bk[m_sel])
            else:
                for mi, mname in enumerate(_MOD_NAMES):
                    kv_t = _find_first_tensor(lp, f"k_values_{mname}", f"block_k_{mname}")
                    if kv_t is not None and kv_t.numel() > 0:
                        has_any_km = True
                        k_acc[mi].add_tensor(kv_t)
                    else:
                        km = _probe_scalar(lp, f"mean_k_{mname}")
                        ks = _probe_scalar(lp, f"std_k_{mname}")
                        if km is not None and km >= 0.0:
                            has_any_km = True
                            w = float(batch_mod_counts[mi]) if batch_mod_counts[mi] > 0 else 1.0
                            k_acc[mi].add_moments(km, ks, w)

            if m_tok is not None and tuple(m_tok.shape[:2]) == (B, T):
                has_any_km = True
                mt = m_tok.detach().to(dev)
                for mi in range(3):
                    m_sel = mod == mi
                    if bool(m_sel.any().item()):
                        m_acc[mi].add_tensor(mt[m_sel])
            elif block_m is not None and block_mod is not None and block_m.shape == block_mod.shape:
                has_any_km = True
                bm_v = block_m.detach().to(dev)
                bm_id = block_mod.detach().to(dev)
                for mi in range(3):
                    m_sel = bm_id == mi
                    if bool(m_sel.any().item()):
                        m_acc[mi].add_tensor(bm_v[m_sel])
            else:
                for mi, mname in enumerate(_MOD_NAMES):
                    mv_t = _find_first_tensor(lp, f"m_values_{mname}", f"block_m_{mname}")
                    if mv_t is not None and mv_t.numel() > 0:
                        has_any_km = True
                        m_acc[mi].add_tensor(mv_t)
                    else:
                        mm = _probe_scalar(lp, f"mean_m_{mname}")
                        ms = _probe_scalar(lp, f"std_m_{mname}")
                        if mm is not None and mm >= 0.0:
                            has_any_km = True
                            w = float(batch_mod_counts[mi]) if batch_mod_counts[mi] > 0 else 1.0
                            m_acc[mi].add_moments(mm, ms, w)
    finally:
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)

    res: dict[str, Any] = {
        "mod_token_counts": {
            "text": int(mod_tok_cnt[0]),
            "vis": int(mod_tok_cnt[1]),
            "aud": int(mod_tok_cnt[2]),
        },
        "va_to_text_boundary_tokens": int(va_bdy_tokens_total),
        "has_dynamic_km": bool(has_any_km),
    }

    for mi, mname in enumerate(_MOD_NAMES):
        act_rate = (core_act_num[mi] / core_act_den[mi]) if core_act_den[mi] > 0.0 else None
        if r0_den[mi] > 0.0:
            r0_rate = r0_num[mi] / r0_den[mi]
        elif act_rate is not None:
            r0_rate = max(0.0, min(1.0, 1.0 - act_rate))
        else:
            r0_rate = None
        d_mean = (depth_num[mi] / depth_den[mi]) if depth_den[mi] > 0.0 else None

        res[f"r0_frac_{mname}"] = _round_opt(r0_rate, 6)
        res[f"core_active_rate_{mname}"] = _round_opt(act_rate, 6)
        res[f"loop_depth_mean_{mname}"] = _round_opt(d_mean, 6)

    res["va_to_text_boundary_active_rate"] = _round_opt(
        (va_bdy_num / va_bdy_den) if va_bdy_den > 0.0 else None, 6
    )

    if has_any_km:
        for mi, mname in enumerate(_MOD_NAMES):
            res[f"mean_k_{mname}"] = _round_opt(k_acc[mi].mean, 5)
            res[f"mean_m_{mname}"] = _round_opt(m_acc[mi].mean, 5)
        res["std_k_text"] = _round_opt(k_acc[0].std, 5)
        res["std_m_text"] = _round_opt(m_acc[0].std, 5)

    if token_bytes is not None:
        mm_bpb = evaluate_mm_bpb(model, batch_list, token_bytes)
        assert isinstance(mm_bpb, float)
        res["val_bpb_mm"] = _round_opt(mm_bpb, 6)

    return res


@torch.no_grad()
def evaluate_raw_and_vis_checks(
    model: torch.nn.Module,
    sample_batch: Any,
    *,
    enable_raw_expand: bool = True,
    beta_compute_values: Sequence[float] = (2.0, 1.0, 0.5, 0.2),
) -> dict[str, Any]:
    """轻量评估抽检：Raw-Drop 增益、视觉端到端可达性与 ``beta_compute`` 单行扫描。"""
    out: dict[str, Any] = {}
    if sample_batch is None:
        return out
    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    try:
        f_params = _get_forward_params(model)
        sub = _slice_batch_row(sample_batch, 0)
        n_vis_sub = 0
        if isinstance(sub, dict) and torch.is_tensor(sub.get("modality_id")):
            n_vis_sub = int((sub["modality_id"] == 1).sum().item())

        loss_with: torch.Tensor | None = None
        depth_with: float | None = None

        if enable_raw_expand and "enable_raw_expand" in f_params:
            if has_lp:
                model.last_probes = {}
            _, loss_with = _unpack_forward_output(
                invoke_model_forward(model, sub, forward_params=f_params, extra_kw={"record_stats": False})
            )
            depth_with = _probe_scalar(getattr(model, "last_probes", None), "depth_mean", "loop_depth_mean")
            _, loss_no_raw = _unpack_forward_output(
                invoke_model_forward(
                    model,
                    sub,
                    forward_params=f_params,
                    extra_kw={"enable_raw_expand": False, "record_stats": False},
                )
            )
            if loss_with is not None and loss_no_raw is not None:
                l_w = float(loss_with.detach().float().item())
                l_n = float(loss_no_raw.detach().float().item())
                out["raw_drop_eval_loss_with_raw"] = round(l_w, 6)
                out["raw_drop_eval_loss_no_raw"] = round(l_n, 6)
                out["raw_drop_eval_loss_diff"] = round(l_n - l_w, 6)
                out["raw_drop_eval_ppl_diff"] = round(
                    math.exp(min(l_n, 20.0)) - math.exp(min(l_w, 20.0)), 6
                )

        if hasattr(model, "probe_visual_reachability") and callable(getattr(model, "probe_visual_reachability")):
            vis_res = model.probe_visual_reachability(sub)
            if isinstance(vis_res, dict):
                out.update(vis_res)
        elif isinstance(sub, dict) and n_vis_sub > 0 and "enable_multimodal" in f_params:
            base_loss = loss_with
            if base_loss is None:
                _, base_loss = _unpack_forward_output(
                    invoke_model_forward(model, sub, forward_params=f_params, extra_kw={"record_stats": False})
                )
            _, loss_no_mm = _unpack_forward_output(
                invoke_model_forward(
                    model,
                    sub,
                    forward_params=f_params,
                    extra_kw={"enable_multimodal": False, "record_stats": False},
                )
            )
            if base_loss is not None and loss_no_mm is not None:
                vis_diff = float(loss_no_mm.detach().float().item()) - float(base_loss.detach().float().item())
                out["vis_reachability_loss_diff"] = round(vis_diff, 6)
                out["vis_reachability_abs_diff"] = round(abs(vis_diff), 6)

        if "beta_compute" in f_params:
            sweep_losses: dict[str, float | None] = {}
            sweep_depths: dict[str, float | None] = {}
            all_finite = True
            for b_val in beta_compute_values:
                b_key = f"{float(b_val):.1f}"
                if float(b_val) == 1.0 and loss_with is not None and depth_with is not None:
                    ce_v = float(loss_with.detach().float().item())
                    dp_v = depth_with
                else:
                    if has_lp:
                        model.last_probes = {}
                    _, b_loss = _unpack_forward_output(
                        invoke_model_forward(
                            model,
                            sub,
                            forward_params=f_params,
                            extra_kw={"beta_compute": float(b_val), "record_stats": False},
                        )
                    )
                    ce_v = float(b_loss.detach().float().item()) if b_loss is not None else float("nan")
                    dp_v = _probe_scalar(getattr(model, "last_probes", None), "depth_mean", "loop_depth_mean")
                l_ok = math.isfinite(ce_v)
                d_ok = dp_v is not None and math.isfinite(dp_v)
                sweep_losses[b_key] = round(ce_v, 6) if l_ok else None
                sweep_depths[b_key] = round(float(dp_v), 6) if (d_ok and dp_v is not None) else None
                if not (l_ok and d_ok):
                    all_finite = False
            out["beta_sweep_losses"] = sweep_losses
            out["beta_sweep_depths"] = sweep_depths
            out["beta_sweep_finite"] = bool(all_finite)
    finally:
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)
    return out


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_pareto_4d_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    probe_x: torch.Tensor | None = None,
    probe_y: torch.Tensor | None = None,
    batches: Any = None,
    device: torch.device | str | None = None,
    betas: Sequence[float] | None = None,
) -> dict[str, Any]:
    dev = device if device is not None else getattr(bundle, "device", None)
    if probe_x is None or probe_y is None:
        src = list(batches) if batches is not None else (
            bundle.take_val_batches(1, 2) if (bundle is not None and hasattr(bundle, "take_val_batches")) else []
        )
        if not src:
            raise ValueError("pareto_4d 探针需要提供 (probe_x, probe_y)、batches 或 DataBundle")
        b0 = src[0]
        if isinstance(b0, dict):
            probe_x = b0["tokens"][:1]
            probe_y = b0["targets"][:1]
        else:
            probe_x = b0[0][:1]
            probe_y = b0[1][:1]
    return evaluate_pareto_4d_sweep(model, probe_x, probe_y, device=dev, betas=betas)


def run_mm_r0_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    val_batches: Any = None,
    batches: Any = None,
    device: torch.device | str | None = None,
    token_bytes: torch.Tensor | None = None,
    eval_batches: int = 4,
    rows_per_batch: int = 8,
) -> dict[str, Any]:
    dev = device if device is not None else getattr(bundle, "device", None)
    tb = token_bytes if token_bytes is not None else getattr(bundle, "token_bytes", None)
    src = val_batches if val_batches is not None else batches
    if src is None:
        if bundle is None or not hasattr(bundle, "take_val_batches"):
            raise ValueError("mm_r0 探针需要提供 val_batches 或含 val_loader 的 DataBundle")
        src = bundle.take_val_batches(int(eval_batches), int(rows_per_batch))
    return evaluate_mm_r0_probe(model, src, device=dev, token_bytes=tb)


__all__ = [
    "PARETO_BETA_HOT_MIN",
    "_pareto_beta_hot_bounds",
    "evaluate_mm_r0_probe",
    "evaluate_pareto_4d_sweep",
    "evaluate_raw_and_vis_checks",
    "pareto_beta_hot_bounds",
    "run_mm_r0_probe",
    "run_pareto_4d_probe",
]
