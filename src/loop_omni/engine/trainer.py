# -*- coding: utf-8 -*-
"""通用单机 / DDP 训练外壳与 CLI 编排引擎（``src.loop_omni.engine.trainer``）。

职责与解耦设计：
- 显式消费 ``src.loop_omni.spec.TrainHooks``，彻底消除模块级全局隐式耦合，同时由
  ``src/train.py`` 在每次调用时动态打包模块全局以 100% 保住既有 ``monkeypatch.setattr``；
- 复用公共库单一真源：
  - ``src.loop_omni.engine.cuda_graph.CudaGraphMicroStep``
  - ``src.loop_omni.optim.schedule``（WSD / Cosine / Linear）
  - ``src.loop_omni.data.bundle.build_data_bundle`` & ``LongShortTokenScheduler``
  - ``src.loop_omni.probes.{val_bpb,health,pareto_and_mm}``
  - ``src.loop_omni.kernels.assert_zero_spill``（全核统一零溢出门禁）
  - ``src.loop_omni.models.MODEL_REGISTRY``（基于 ``ModelSpec`` 能力标志驱动，对未来
    ``loop_omni_v5+`` 零侵入）；
- 严守零 ``src.legacy`` 导入约束（旧代 v2/v3 兼容钩子由外层 ``src/train.py`` 按需经
  ``TrainHooks`` 注入）。
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
from dataclasses import dataclass, replace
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

from src.common import Timer, pick_compute_dtype, pick_device, seed_all, supports_fp8
from src.config import Config, TrainConfig, config_to_dict, load_config
from src.experiment import RunLogger, plan_run_dir

from ..data.bundle import (
    DataBundle,
    build_data_bundle,
    check_mix_manifest_gate,
    move_batch_to_device,
)
from ..data.long_books import LongShortTokenScheduler
from ..data.text_stream import take_eval_batches
from ..kernels import assert_zero_spill
from ..models import MODEL_REGISTRY, build_model as registry_build_model
from ..optim import build_optimizer, format_optimizer_ledger
from ..optim.schedule import (
    build_lr_schedule,
    compute_lr_multiplier,
    lr_phase,
    set_lr,
    wsd_decay_start_step,
)
from ..probes.health import (
    HealthAbortError,
    evaluate_adaptive_health_probe,
    evaluate_health_probe,
    evaluate_v3_health_probe,
    evaluate_v4_health_probe,
    extract_probes_ddp,
    format_v4_probe_summary,
    preserve_model_probes,
    to_python_probe_value,
)
from ..probes.pareto_and_mm import (
    PARETO_BETA_HOT_MIN,
    evaluate_raw_and_vis_checks,
    pareto_beta_hot_bounds,
)
from ..probes.val_bpb import (
    EVAL_BATCH_ROWS,
    SAMPLE_MAX_NEW_TOKENS,
    SAMPLE_NO_REPEAT_NGRAM_SIZE,
    SAMPLE_REPETITION_PENALTY,
    SAMPLE_TEMPERATURE,
    SAMPLE_TOP_K,
    evaluate_bpb,
    evaluate_mm_bpb,
    invoke_model_forward,
    sample_and_save,
)
from ..spec import ModelSpec, TrainHooks, call_with_supported_kwargs
from .checkpoint import (
    assert_matches,
    checkpoint_name,
    latest_checkpoint,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
)
from .cuda_graph import CudaGraphMicroStep
from .dist import (
    DistContext,
    align_batch_tokens_for_world_size,
    all_reduce_min_int64,
    barrier as ddp_barrier,
    broadcast_int,
    broadcast_object,
    build_geometric_loop_probs,
    cleanup_distributed,
    gather_data_states,
    init_distributed,
    reduce_mean_tensor,
    reduce_sum_tensor,
    sync_loop_steps,
    wrap_ddp_model,
)

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[3]
VALID_CKPT_MODES: tuple[str, ...] = ("all", "kda", "deep3", "kda+deep3", "none")


# ---------------------------------------------------------------------------
# 通用日志空壳、配置覆写与训练辅助
# ---------------------------------------------------------------------------

class NoopRunLogger:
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


_NoopRunLogger = NoopRunLogger


def _merge_env_json(env_path: Path, extra: dict[str, Any]) -> None:
    """将启动期自检摘要合并写入 ``env.json``。"""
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
    model: torch.nn.Module,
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


def assess_wddm_step(
    *,
    dt_s: float,
    tok_per_sec: float,
    eff_layers: int,
    vram_res_gib: float,
    norm_tps_window: deque[float],
    dt_per_layer_window: deque[float],
) -> dict[str, Any]:
    """按等效层数 ``P + C * R + D`` 归一化判定 WDDM 自身换页风险与外部桌面抢显存停顿。"""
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


def apply_micro_batch_override(cfg: Config, micro_batch_size: int | None) -> Config:
    """按 CLI ``--micro-batch-size`` 覆写微批大小并自动重算 ``grad_accum_steps``。"""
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


def apply_batch_tokens_override(cfg: Config, batch_tokens: int | None) -> Config:
    """按 CLI ``--batch-tokens`` 覆写全局批 token 数并重算 ``rows_per_batch / grad_accum_steps / num_steps``。"""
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


def extract_tokens_seen(payload: dict, start_step: int, fallback_batch_tokens: int) -> int:
    """从检查点提取已训练物理 token 总数（优先显式 ``tokens_seen``，回退 ``start_step * old_batch_tokens``）。"""
    raw_ts = payload.get("tokens_seen")
    if isinstance(raw_ts, int) and not isinstance(raw_ts, bool) and raw_ts >= 0:
        return int(raw_ts)
    ds = payload.get("data_state")
    if isinstance(ds, dict):
        ds_ts = ds.get("tokens_seen")
        if isinstance(ds_ts, int) and not isinstance(ds_ts, bool) and ds_ts >= 0:
            return int(ds_ts)
    return max(0, int(start_step)) * max(1, int(fallback_batch_tokens))


def compute_resume_step_plan(
    *,
    start_step: int,
    tokens_seen: int,
    old_batch_tokens: int,
    new_batch_tokens: int,
    target_total_tokens: int,
    cfg_num_steps: int,
) -> tuple[int, int]:
    """计算续训时的 ``(remaining_steps, resolved_total_steps)``。"""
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


@torch.no_grad()
def compute_grad_norm(parameters) -> torch.Tensor:
    """仅计算梯度 L2 范数（复用 ``torch.nn.utils.get_total_norm``，不原地改写 ``p.grad``）。"""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.nn.utils.get_total_norm(
        grads, norm_type=2.0, error_if_nonfinite=False, foreach=None,
    )


def get_arch_sub_config(cfg: Config, spec: ModelSpec | None = None) -> dict[str, Any]:
    """统一读取架构子配置字典（兼容 ``loop_omni / v3 / v4`` 及 ``MODEL_REGISTRY`` 动态架构）。"""
    m = cfg.model
    if spec is not None:
        sec = spec.resolved_config_section
        if sec:
            get_fn = getattr(m, "get_arch_config", None)
            if callable(get_fn):
                sub = get_fn(sec)
                if isinstance(sub, dict):
                    return sub
            attr = getattr(m, sec, None)
            if isinstance(attr, dict):
                return attr
    v4_cfg = getattr(m, "loop_omni_v4", None)
    if isinstance(v4_cfg, dict):
        return v4_cfg
    v3_cfg = getattr(m, "loop_omni_v3", None)
    if isinstance(v3_cfg, dict):
        return v3_cfg
    if isinstance(getattr(m, "loop_omni", None), dict):
        return m.loop_omni
    dyn_fn = getattr(m, "dynamic_arch_configs", None)
    dyn_cfgs = dyn_fn() if callable(dyn_fn) else None
    if isinstance(dyn_cfgs, dict) and dyn_cfgs:
        if m.arch in dyn_cfgs and isinstance(dyn_cfgs[m.arch], dict):
            return dyn_cfgs[m.arch]
        for v in dyn_cfgs.values():
            if isinstance(v, dict):
                return v
    return {}


def _resolve_dynamic_arch_section(cfg: Config) -> tuple[str | None, dict[str, Any] | None]:
    dyn_fn = getattr(cfg.model, "dynamic_arch_configs", None)
    dyn_cfgs = dyn_fn() if callable(dyn_fn) else None
    if not isinstance(dyn_cfgs, dict) or not dyn_cfgs:
        return None, None
    spec = MODEL_REGISTRY.get(cfg.model.arch) or MODEL_REGISTRY.get(cfg.model.arch.lower())
    sec = spec.resolved_config_section if spec is not None else cfg.model.arch
    if sec and isinstance(dyn_cfgs.get(sec), dict):
        return sec, dyn_cfgs[sec]
    for k, v in dyn_cfgs.items():
        if isinstance(v, dict):
            return k, v
    return None, None


def _replace_model_with_dynamic_section(model_cfg: Any, sec_key: str, sec_val: dict[str, Any]) -> Any:
    new_m = replace(model_cfg)
    dyn_fn = getattr(model_cfg, "dynamic_arch_configs", None)
    if callable(dyn_fn):
        for k, v in dyn_fn().items():
            setattr(new_m, k, dict(v))
    setattr(new_m, sec_key, sec_val)
    return new_m


def apply_grad_checkpoint_override(cfg: Config, grad_checkpoint: bool | None) -> Config:
    """按 CLI ``--grad-checkpoint / --no-grad-checkpoint`` 覆写子配置的 ``grad_checkpoint``。"""
    if grad_checkpoint is None:
        return cfg
    if cfg.model.arch == "loop_omni_v4":
        v4_dict = getattr(cfg.model, "loop_omni_v4", None)
        if isinstance(v4_dict, dict):
            updated_v4 = {**v4_dict, "grad_checkpoint": bool(grad_checkpoint)}
            if not grad_checkpoint:
                updated_v4["ckpt_mode"] = "none"
            return replace(cfg, model=replace(cfg.model, loop_omni_v4=updated_v4))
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
    if cfg.model.arch == "loop_omni" and cfg.model.loop_omni is not None:
        return replace(
            cfg,
            model=replace(
                cfg.model,
                loop_omni={**cfg.model.loop_omni, "grad_checkpoint": bool(grad_checkpoint)},
            ),
        )
    dyn_sec, dyn_dict = _resolve_dynamic_arch_section(cfg)
    if dyn_sec is not None and isinstance(dyn_dict, dict):
        updated_dyn = {**dyn_dict, "grad_checkpoint": bool(grad_checkpoint)}
        if not grad_checkpoint and "ckpt_mode" in updated_dyn:
            updated_dyn["ckpt_mode"] = "none"
        return replace(cfg, model=_replace_model_with_dynamic_section(cfg.model, dyn_sec, updated_dyn))
    raise ValueError("--grad-checkpoint / --no-grad-checkpoint 仅适用于 arch=loop_omni* 模型")


def resolve_ckpt_mode(
    cfg: Config,
    grad_checkpoint: bool | None,
    ckpt_mode: str | None,
) -> tuple[Config, str | None]:
    """校验并合并 ``--grad-checkpoint`` 与 ``--ckpt-mode``，不向旧代配置写入未声明键。"""
    if ckpt_mode is None:
        return apply_grad_checkpoint_override(cfg, grad_checkpoint), None
    mode = str(ckpt_mode)
    if mode not in VALID_CKPT_MODES:
        raise ValueError(f"--ckpt-mode={mode!r} 非法：仅支持 {', '.join(VALID_CKPT_MODES)}")
    dyn_sec, dyn_dict = _resolve_dynamic_arch_section(cfg)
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
        or (dyn_sec is not None and isinstance(dyn_dict, dict))
    )
    if not has_loop_dict:
        raise ValueError("--ckpt-mode 仅适用于 arch=loop_omni* 模型")
    mode_enables_ckpt = (mode != "none")
    if grad_checkpoint is not None and bool(grad_checkpoint) != mode_enables_ckpt:
        raise ValueError(
            f"--ckpt-mode={mode} 与 --{'grad-checkpoint' if grad_checkpoint else 'no-grad-checkpoint'} 冲突"
        )
    updated = apply_grad_checkpoint_override(cfg, mode_enables_ckpt)
    if cfg.model.arch == "loop_omni_v4" and isinstance(updated.model.loop_omni_v4, dict):
        updated = replace(
            updated,
            model=replace(
                updated.model,
                loop_omni_v4={**updated.model.loop_omni_v4, "ckpt_mode": mode},
            ),
        )
    elif dyn_sec is not None:
        cur_dyn = updated.model.get_arch_config(dyn_sec) if hasattr(updated.model, "get_arch_config") else None
        if isinstance(cur_dyn, dict) and "ckpt_mode" in cur_dyn:
            updated = replace(
                updated,
                model=_replace_model_with_dynamic_section(updated.model, dyn_sec, {**cur_dyn, "ckpt_mode": mode}),
            )
    return updated, mode


@torch.no_grad()
def reset_v4_dual_step_counters(raw_model: torch.nn.Module) -> None:
    """清零步内统计缓冲（纯 Pareto 步刷新日志探针后调用，确保阈值与 KKT 影子价仅由名义步更新）。"""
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


def plan_v4_microbatch_pareto(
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
    """构造单微批的 Pareto 预算参数，返回 ``(extra_kw, is_pareto, reset_dual_after)``。"""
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
def fill_missing_v4_page_metrics(raw_model: torch.nn.Module, probes: dict[str, Any]) -> None:
    """补齐几何阈值、LoopGate 控制量与兼容旧版标量（若模型已写入 ``last_probes`` 则保持原值不变）。"""
    for attr in ("b_ctrl_loop", "tau_cold", "tau_hot", "tau_bw", "lambda_loop", "lambda_page"):
        if attr not in probes and hasattr(raw_model, attr):
            buf = getattr(raw_model, attr)
            if torch.is_tensor(buf) and buf.numel() == 1:
                probes[attr] = to_python_probe_value(buf)
    if "lambda_loop_kkt" not in probes and "lambda_loop" in probes:
        probes["lambda_loop_kkt"] = probes["lambda_loop"]
    if "b_loop" not in probes and "b_ctrl_loop" in probes:
        probes["b_loop"] = probes["b_ctrl_loop"]
    if "w_beta_loop" not in probes and hasattr(raw_model, "w_beta_loop") and callable(raw_model.w_beta_loop):
        probes["w_beta_loop"] = to_python_probe_value(raw_model.w_beta_loop())
    if "alpha_loop" not in probes and hasattr(raw_model, "alpha_loop"):
        al_attr = getattr(raw_model, "alpha_loop")
        if callable(al_attr):
            probes["alpha_loop"] = to_python_probe_value(al_attr())
        elif torch.is_tensor(al_attr) and al_attr.numel() == 1:
            probes["alpha_loop"] = to_python_probe_value(al_attr)
    if "w_beta_page" not in probes and hasattr(raw_model, "w_beta_page") and callable(raw_model.w_beta_page):
        probes["w_beta_page"] = to_python_probe_value(raw_model.w_beta_page())


@torch.no_grad()
def run_v4_eval_checks(
    raw_model: torch.nn.Module,
    sample_batch: Any,
    arch_cfg: dict[str, Any],
) -> dict[str, Any]:
    """评估期轻量抽检原文微注意因果零泄漏、Raw-Drop 增益、视觉可达性与 Pareto ``beta_compute`` 扫描。"""
    out: dict[str, Any] = {}
    if sample_batch is None:
        return out
    was_training = bool(raw_model.training)
    has_last_probes = hasattr(raw_model, "last_probes")
    saved_probes = raw_model.last_probes if has_last_probes else None
    raw_model.eval()
    try:
        # 1. 原文微注意因果零泄漏抽检（FP32 G vs G=1 + 末尾未来词 +50 对抗扰动）
        slot_mods = getattr(raw_model, "_slot_modules", None)
        if arch_cfg.get("enable_raw_expand", False) and slot_mods and len(slot_mods) > 0:
            doc_k: torch.Tensor | None = None
            if isinstance(sample_batch, dict) and "doc_id" in sample_batch and torch.is_tensor(sample_batch["doc_id"]):
                doc_k = sample_batch["doc_id"][:1].to(dtype=torch.int32)
            elif isinstance(sample_batch, tuple) and len(sample_batch) >= 1 and torch.is_tensor(sample_batch[0]):
                doc_k = torch.zeros((1, int(sample_batch[0].size(1))), dtype=torch.int32, device=sample_batch[0].device)
            if doc_k is not None and int(doc_k.size(1)) >= 2:
                try:
                    from ..kernels.slot_mha import raw_mqa_micro_attn_v4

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
                    top_k = max(1, int(getattr(sm0, "raw_top_slots", arch_cfg.get("raw_top_slots", 4))))
                    starts_k = torch.zeros((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                    lens_k = torch.ones((1, T_k, H_k, top_k), dtype=torch.int32, device=dev_k)
                    t_adv = T_k - 1
                    starts_k[:, :, :, 0] = torch.arange(T_k, dtype=torch.int32, device=dev_k).view(1, T_k, 1)
                    starts_k[:, t_adv - 1, :, 0] = t_adv
                    starts_k[:, t_adv, :, 0] = t_adv
                    alpha_k = torch.full((1, T_k, H_k, top_k), 0.25, dtype=torch.float32, device=dev_k)
                    qpos_k = torch.arange(T_k, dtype=torch.int32, device=dev_k).unsqueeze(0)
                    theta_k = sm0.theta_raw.detach().float()
                    lam_k = float(getattr(sm0, "raw_lambda_route", arch_cfg.get("raw_lambda_route", 0.1)))
                    mraw_k = int(getattr(sm0, "max_raw_tokens", arch_cfg.get("max_raw_tokens", 96)))
                    g_cfg = max(2, int(getattr(sm0, "raw_group_size", arch_cfg.get("raw_group_size", 10))))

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

        # 2-4. Raw-Drop 增益、视觉可达性与 Pareto beta_compute 扫描（复用公共探针库）
        out.update(
            evaluate_raw_and_vis_checks(
                raw_model,
                sample_batch,
                enable_raw_expand=bool(arch_cfg.get("enable_raw_expand", False)),
                beta_compute_values=(2.0, 1.0, 0.5, 0.2),
            )
        )
    finally:
        if has_last_probes:
            raw_model.last_probes = saved_probes
        raw_model.train(was_training)
    return out


def apply_cuda_memory_fraction(device: torch.device, fraction: float | None) -> int | None:
    """在独立 CLI 进程对 CUDA 设备启用显存上限（兼容无 index 的 ``torch.device('cuda')``）。"""
    if device.type != "cuda" or fraction is None or not (0.0 < fraction <= 1.0):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(fraction, device=dev_idx)
    return int(dev_idx)


def build_model_for_cfg(model_cfg: Any, compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """默认按 ``MODEL_REGISTRY`` 构建模型（兼容旧代路由，不直接导入 ``src.legacy``）。"""
    return registry_build_model(model_cfg, compute_dtype=compute_dtype)


# ---------------------------------------------------------------------------
# 基于 ModelSpec 的能力标志解析（彻底替代硬编码 is_v4 分支）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ModelCapabilities:
    spec: ModelSpec | None
    arch: str
    arch_cfg: dict[str, Any]
    is_legacy_v3: bool
    is_modern_adaptive: bool
    is_loop_arch: bool
    supports_dynamic_loop: bool
    supports_pareto_beta: bool
    supports_kda_carry: bool
    native_adaptive: bool
    uses_sum_post_step_reduce: bool
    run_unified_zero_spill: bool
    kernel_names: tuple[str, ...] | None


def _resolve_model_capabilities(
    cfg: Config,
    raw_model: torch.nn.Module,
    forward_params: set[str],
    model_spec: ModelSpec | None = None,
) -> _ModelCapabilities:
    arch = str(getattr(cfg.model, "arch", "gpt"))
    spec = model_spec
    if spec is None:
        cand = getattr(raw_model, "model_spec", None)
        if isinstance(cand, ModelSpec):
            spec = cand
        else:
            spec = MODEL_REGISTRY.get(arch) or MODEL_REGISTRY.get(arch.lower())

    arch_cfg = get_arch_sub_config(cfg, spec=spec)
    is_legacy_v3 = (arch == "loop_omni_v3")
    is_legacy_v2 = (arch == "loop_omni")
    is_v4_flag = bool(getattr(raw_model, "_is_loop_omni_v4", False))

    supports_dynamic_loop = (
        bool(spec.supports_dynamic_loop)
        if spec is not None
        else (is_legacy_v3 or is_v4_flag)
    )
    supports_pareto_beta = (
        bool(spec.supports_pareto_beta)
        if spec is not None
        else (is_v4_flag or ("beta_compute" in forward_params and not is_legacy_v3))
    )
    supports_kda_carry = (
        bool(spec.supports_kda_carry)
        if spec is not None
        else ("kda_carry_state" in forward_params)
    )
    is_modern_adaptive = bool(
        (not is_legacy_v3 and not is_legacy_v2)
        and (supports_dynamic_loop or supports_pareto_beta or is_v4_flag)
    )
    is_loop_arch = bool(
        is_modern_adaptive
        or is_legacy_v3
        or is_legacy_v2
        or bool(arch_cfg)
    )
    native_adaptive = bool(
        (supports_dynamic_loop or is_legacy_v3)
        and bool(arch_cfg.get("enable_core_skip", False))
    )
    if spec is not None and spec.name != "gpt":
        uses_sum_post_step_reduce = (
            str(spec.extra.get("post_step_reduce_mode", "sum")).lower() == "sum"
        )
    else:
        uses_sum_post_step_reduce = bool(is_v4_flag or is_modern_adaptive)

    raw_knames = spec.extra.get("kernel_names") if (spec is not None and isinstance(spec.extra, dict)) else None
    kernel_names = (
        tuple(str(x) for x in raw_knames)
        if isinstance(raw_knames, (list, tuple))
        else None
    )
    run_unified_zero_spill = bool(
        (spec is not None and spec.name != "gpt" and not is_legacy_v2 and not is_legacy_v3)
        or (is_v4_flag and not is_legacy_v2 and not is_legacy_v3)
    )

    return _ModelCapabilities(
        spec=spec,
        arch=arch,
        arch_cfg=arch_cfg,
        is_legacy_v3=is_legacy_v3,
        is_modern_adaptive=is_modern_adaptive,
        is_loop_arch=is_loop_arch,
        supports_dynamic_loop=supports_dynamic_loop,
        supports_pareto_beta=supports_pareto_beta,
        supports_kda_carry=supports_kda_carry,
        native_adaptive=native_adaptive,
        uses_sum_post_step_reduce=uses_sum_post_step_reduce,
        run_unified_zero_spill=run_unified_zero_spill,
        kernel_names=kernel_names,
    )


def _run_startup_kernel_gate(
    *,
    cfg: Config,
    caps: _ModelCapabilities,
    raw_model: torch.nn.Module,
    device: torch.device,
    dist_ctx: DistContext,
    run: Any,
    resume: bool,
    hooks: TrainHooks,
) -> None:
    """统一启动期 NVRTC 零溢出门禁（现役注册模型走 ``kernels.assert_zero_spill``；旧代走注入钩子）。"""
    if device.type != "cuda":
        return

    legacy_probe = hooks.extra.get("legacy_kernel_probe_fn")
    if callable(legacy_probe) and cfg.model.arch in ("loop_omni", "loop_omni_v3"):
        legacy_probe(
            cfg=cfg,
            raw_model=raw_model,
            device=device,
            dist_ctx=dist_ctx,
            run=run,
            resume=resume,
        )
        return

    if not caps.run_unified_zero_spill:
        return

    eff_hd = int(cfg.model.head_dim) if int(cfg.model.head_dim) in (64, 128) else 64

    cold_allow: tuple[str, ...] = (
        ("pkm.bf16.pkm_prep_bwd_generic_kernel", "pkm.fp32.pkm_prep_bwd_generic_kernel")
        if int(getattr(cfg.model, "n_embd", 0)) in (256, 512)
        else ()
    )

    def _collect_all() -> dict[str, Any]:
        rep = assert_zero_spill(
            head_dim=eff_hd,
            names=caps.kernel_names,
            allow_cold_fallback_kernels=cold_allow,
        )
        if dist_ctx.is_main:
            mod_parts = []
            for mname, mrep in rep.get("modules", {}).items():
                mod_parts.append(
                    f"{mname}({mrep.get('kernel_count', 0)}k,"
                    f"spill={mrep.get('local_spill_bytes', 0)}B,"
                    f"regs<={mrep.get('max_regs', 0)})"
                )
            run.log_line(
                f"[nvrtc-gate] sm={rep.get('sm')} head_dim={eff_hd} "
                f"total={rep.get('total_kernels', 0)}k spill={rep.get('local_spill_bytes', 0)}B | "
                + " ".join(mod_parts)
            )
        return rep

    if dist_ctx.distributed:
        if dist_ctx.is_main:
            k_rep = _collect_all()
            ddp_barrier()
        else:
            ddp_barrier()
            k_rep = _collect_all()
    else:
        k_rep = _collect_all()

    if k_rep and not resume and dist_ctx.is_main:
        compact = {
            "sm": k_rep.get("sm"),
            "head_dim": eff_hd,
            "total_kernels": int(k_rep.get("total_kernels", 0)),
            "local_spill_bytes": int(k_rep.get("local_spill_bytes", 0)),
            "max_regs": int(k_rep.get("max_regs", 0)),
            "modules": {
                m: {
                    "available": bool(mr.get("available", False)),
                    "bin_kind": mr.get("bin_kind"),
                    "kernel_count": int(mr.get("kernel_count", 0)),
                    "local_spill_bytes": int(mr.get("local_spill_bytes", 0)),
                    "max_regs": int(mr.get("max_regs", 0)),
                }
                for m, mr in k_rep.get("modules", {}).items()
            },
        }
        _merge_env_json(run.run_dir / "env.json", {"nvrtc_kernels": compact})


# ---------------------------------------------------------------------------
# 核心通用训练外壳：run_training
# ---------------------------------------------------------------------------

def run_training(
    cfg: Config,
    run: Any,
    device: torch.device | None = None,
    max_steps: int | None = None,
    project_root: Path | None = None,
    resume: bool = False,
    use_cuda_graph: bool = True,
    kda_ckpt_step: int | None = None,
    ckpt_mode: str | None = None,
    dist_ctx: DistContext | None = None,
    allow_batch_change: bool = False,
    target_total_tokens: int | None = None,
    *,
    hooks: TrainHooks | None = None,
    model_spec: ModelSpec | None = None,
) -> dict[str, Any]:
    """运行通用单机 / DDP 训练循环。

    Args:
        cfg: 校验后的完整 ``Config``。
        run: ``RunLogger`` 或 ``NoopRunLogger``。
        device: 训练设备（缺省取 ``dist_ctx.device`` 或自动探测）。
        max_steps: 截断步数（冒烟 / 测试用）。
        project_root: 项目根目录（覆盖 ``hooks.project_root``）。
        resume: 是否从 ``run.run_dir/checkpoints`` 最新检查点续训。
        use_cuda_graph: 是否在符合条件时启用 ``CudaGraphMicroStep``。
        kda_ckpt_step: 可选 KDA 检查点步距覆盖。
        ckpt_mode: 选择性激活重算模式。
        dist_ctx: 可选 ``DistContext``。
        allow_batch_change: 续训时是否允许跨卡数批变更。
        target_total_tokens: 批对齐前的原始物理目标 token 总数。
        hooks: 显式依赖注入容器 ``TrainHooks``。
        model_spec: 可选 ``ModelSpec`` 显式覆盖。
    """
    eff_hooks = hooks if hooks is not None else TrainHooks()
    root = project_root if project_root is not None else eff_hooks.resolve("project_root", DEFAULT_PROJECT_ROOT)
    eff_take_eval_batches = eff_hooks.resolve("take_eval_batches_fn", take_eval_batches)
    eff_reduce_sum = eff_hooks.resolve("reduce_sum_fn", reduce_sum_tensor)
    eff_reduce_mean = eff_hooks.resolve("reduce_mean_fn", reduce_mean_tensor)
    eff_all_reduce_min_i64 = eff_hooks.resolve("all_reduce_min_int64_fn", all_reduce_min_int64)
    eff_build_optimizer = eff_hooks.resolve("build_optimizer_fn", build_optimizer)
    eff_build_data_bundle = eff_hooks.resolve("build_data_bundle_fn", build_data_bundle)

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
        run.write_config_snapshot(config_to_dict(cfg))
        run.write_env_info(device, compute_dtype)

    # ---- 数据装配（先不启动文本异步预取器，确保续训恢复游标后再启动线程） ----
    is_mm_v3 = (cfg.data.kind == "mm_v3")
    use_multi_lane = bool(getattr(cfg.train, "multi_lane_batch", False))
    micro = int(cfg.train.micro_batch_size)
    accum = int(cfg.train.grad_accum_steps)

    # 注意：与旧行为保持一致，在打开数据与模型后校验 DDP world_size 整除 grad_accum_steps，
    # 但传给 build_data_bundle 的 local_accum 在非整除时先传 0，由下方统一抛出明确错误。
    init_local_accum = (accum // dist_ctx.world_size) if (accum % dist_ctx.world_size == 0) else 0
    bundle: DataBundle = eff_build_data_bundle(
        cfg,
        root=root,
        device=device,
        dist_ctx=dist_ctx,
        include_train=True,
        include_val=True,
        prefetch=is_mm_v3,
        text_prefetch_buffers=4,
        mm_prefetch_buffers=2,
        require_gate=True,
        inject_vocab_size=True,
        local_accum=init_local_accum,
        run=run,
    )
    tokenizer = bundle.tokenizer
    token_bytes = bundle.token_bytes
    train_stream = bundle.train_stream
    val_stream = bundle.val_loader
    long_book_stream = bundle.long_book_stream
    long_scheduler = bundle.long_scheduler
    long_ckpt_mode_cfg = bundle.long_ckpt_mode
    use_long_books = bundle.has_long_books
    data = bundle.data_meta

    try:
        # ---- 模型构建与能力解析 ----
        if eff_hooks.build_model_for_cfg_fn is not None:
            raw_model = eff_hooks.build_model_for_cfg_fn(cfg.model, compute_dtype=compute_dtype).to(device)
        elif eff_hooks.build_model_fn is not None:
            raw_model = eff_hooks.build_model_fn(cfg.model, compute_dtype=compute_dtype).to(device)
        else:
            raw_model = build_model_for_cfg(cfg.model, compute_dtype=compute_dtype).to(device)

        if hasattr(raw_model, "set_bos_id"):
            raw_model.set_bos_id(tokenizer.bos_id)

        try:
            forward_params = set(inspect.signature(raw_model.forward).parameters)
        except (TypeError, ValueError):
            forward_params = set()

        caps = _resolve_model_capabilities(cfg, raw_model, forward_params, model_spec=model_spec)
        arch_cfg = caps.arch_cfg

        effective_ckpt_mode = ckpt_mode
        if effective_ckpt_mode is None and arch_cfg:
            cfg_cm = arch_cfg.get("ckpt_mode")
            if cfg_cm is not None:
                cfg_cm_s = str(cfg_cm)
                if cfg_cm_s != "none":
                    effective_ckpt_mode = cfg_cm_s
                elif bool(arch_cfg.get("grad_checkpoint", False)):
                    effective_ckpt_mode = "all"
                else:
                    effective_ckpt_mode = "none"
        if effective_ckpt_mode is not None:
            if effective_ckpt_mode not in VALID_CKPT_MODES:
                raise ValueError(
                    f"ckpt_mode={effective_ckpt_mode!r} 非法：仅支持 {', '.join(VALID_CKPT_MODES)}"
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
                from ..models.gpt import enable_matmul_fp8
                enable_matmul_fp8(raw_model)

        # ---- 冷启动先验初始化（仅 not resume） ----
        if not resume:
            prior_logs: dict[str, Any] = {}
            if bool(getattr(cfg.train, "init_vocab_stat_prior", False)):
                from ..nn.init_priors import apply_vocab_stat_prior

                stat_info = apply_vocab_stat_prior(
                    raw_model, data, device=device, dist_ctx=dist_ctx,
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
                from ..nn.init_priors import apply_copy_induction_prior

                copy_info = apply_copy_induction_prior(raw_model, dist_ctx=dist_ctx)
                prior_logs["copy_induction"] = copy_info
                if dist_ctx.is_main:
                    run.log_line(
                        f"[init-prior] A0_copy kda={copy_info.get('kda_induction_layers')} | "
                        f"slot_chain={copy_info.get('slot_induction_chain')} | "
                        f"lag1_conv={copy_info.get('lag1_conv_kernel')}"
                    )
            if prior_logs and dist_ctx.is_main:
                _merge_env_json(run.run_dir / "env.json", {"init_priors": prior_logs})

        optimizer = eff_build_optimizer(raw_model, cfg.train)

        # ---- 统一 NVRTC 零溢出门禁 ----
        _run_startup_kernel_gate(
            cfg=cfg,
            caps=caps,
            raw_model=raw_model,
            device=device,
            dist_ctx=dist_ctx,
            run=run,
            resume=resume,
            hooks=eff_hooks,
        )

        total_steps = cfg.train.num_steps if max_steps is None else min(cfg.train.num_steps, max_steps)
        if accum % dist_ctx.world_size != 0:
            raise ValueError(
                f"DDP world_size={dist_ctx.world_size} 必须整除 grad_accum_steps={accum} "
                f"(rows_per_batch={cfg.train.rows_per_batch}, micro_batch_size={micro})"
            )
        local_accum = accum // dist_ctx.world_size
        if use_long_books and long_scheduler is None:
            short_mb_tokens = int(micro) * int(cfg.model.sequence_len)
            local_step_tokens = int(local_accum) * short_mb_tokens
            long_scheduler = LongShortTokenScheduler(
                local_step_tokens=local_step_tokens,
                short_mb_tokens=short_mb_tokens,
                long_mb_tokens=bundle.long_seq_len,
                long_book_ratio=bundle.long_book_ratio,
            )
            bundle.long_scheduler = long_scheduler

        # ---- 续训恢复（DDP 包装前载入，确保多卡初态一致） ----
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
                    f"续训需要检查点，但 {run.run_dir / 'checkpoints'} 下没有 step_*.pt"
                )
            payload = load_checkpoint(ckpt_path, device="cpu")
            plan_diffs = assert_matches(
                payload,
                cfg=cfg,
                tokenizer=tokenizer,
                allow_batch_change=allow_batch_change,
                model_spec=caps.spec,
            )
            start_step = int(payload["step"])
            saved_train_dict = (payload.get("config") or {}).get("train") or {}
            if "num_steps" in saved_train_dict:
                saved_num_steps = int(saved_train_dict["num_steps"])
            old_batch_tokens = int(saved_train_dict.get("batch_tokens", cfg.train.batch_tokens))
            tokens_seen_at_start = extract_tokens_seen(payload, start_step, old_batch_tokens)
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
                rem_steps, resolved_num_steps = compute_resume_step_plan(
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
                    f"检查点已完成 {start_step} 步，达到目标 {total_steps} 步，无需续训"
                )
            raw_model.load_state_dict(payload.pop("model"))
            if hasattr(raw_model, "refresh_bf16_shadows"):
                raw_model.refresh_bf16_shadows()
            optimizer.load_state_dict(payload.pop("optimizer"))

            saved_rows = int(saved_train_dict.get("rows_per_batch", cfg.train.rows_per_batch))
            bundle.restore_state(
                payload.get("data_state"),
                start_step=start_step,
                saved_rows_per_batch=saved_rows,
                run=run,
            )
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

        # ---- 能力驱动超参与调度参数 ----
        is_v3_arch = caps.is_legacy_v3
        is_modern_adaptive = caps.is_modern_adaptive
        is_loop_arch = caps.is_loop_arch
        v3_native_adaptive = bool(is_v3_arch and caps.native_adaptive)
        modern_native_adaptive = bool(is_modern_adaptive and caps.native_adaptive)
        is_native_adaptive = caps.native_adaptive

        pareto_beta_prob = float(getattr(cfg.train, "pareto_beta_prob", 0.20))
        pareto_beta_min = float(getattr(cfg.train, "pareto_beta_min", 0.2))
        pareto_beta_max = float(getattr(cfg.train, "pareto_beta_max", 2.0))
        pareto_start_step = (
            min(500, max(1, int(cfg.train.warmup_steps) // 2))
            if total_steps > 50
            else 0
        )
        loop_max_steps_val = int(arch_cfg.get("loop_max_steps", 8))
        loop_target_depth_val = float(arch_cfg.get("loop_target_depth", 2.5))
        loop_warmup_depth_val = float(arch_cfg.get("loop_warmup_depth", 4.0))
        loop_warmup_steps_val = int(arch_cfg.get("loop_warmup_steps", 1000))
        loop_min_mod_depth_val = float(arch_cfg.get("loop_min_mod_depth", 0.15))
        last_adaptive_r = int(round(loop_target_depth_val))
        default_pre_l = 3 if is_modern_adaptive else (2 if is_v3_arch else 4)
        default_coda_l = 1 if is_modern_adaptive else (2 if is_v3_arch else 4)
        bias_clamp_val = float(getattr(getattr(raw_model, "cfg", None), "bias_clamp", 2.0))
        prelude_layers_val = int(arch_cfg.get("prelude_layers", default_pre_l))
        core_layers_val = int(arch_cfg.get("core_layers", 4))
        coda_layers_val = int(arch_cfg.get("coda_layers", default_coda_l))
        loop_steps_val = int(arch_cfg.get("loop_steps", 1))
        loop_train_min = int(arch_cfg.get("loop_train_min", 0))
        loop_train_max = int(arch_cfg.get("loop_train_max", 0))
        loop_train_peak = int(arch_cfg.get("loop_train_peak", 0))
        loop_train_decay = float(arch_cfg.get("loop_train_decay", 0.0))
        muon_clip_tau_val = float(arch_cfg.get("muon_clip_tau", 0.0))
        use_random_loop_steps = bool(
            is_loop_arch
            and not is_native_adaptive
            and loop_train_min > 0
            and loop_train_max > loop_train_min
        )
        loop_probs = (
            build_geometric_loop_probs(
                loop_train_min, loop_train_max, loop_train_decay, peak=loop_train_peak,
            )
            if (use_random_loop_steps and loop_train_decay > 0.0)
            else None
        )

        precision_note = "（矩阵乘 FP8 实验）" if cfg.train.compute == "fp8" else ""
        run.log_line(
            f"配置 {cfg.name} | 设备 {device} | 计算精度 {compute_dtype}{precision_note}"
            + (f" | DDP world_size={dist_ctx.world_size}" if dist_ctx.distributed else "")
        )
        num_params_fn = getattr(raw_model, "num_params", None)
        num_scaling_fn = getattr(raw_model, "num_scaling_params", None)
        total_p = int(num_params_fn()) if callable(num_params_fn) else sum(p.numel() for p in raw_model.parameters())
        scale_p = int(num_scaling_fn()) if callable(num_scaling_fn) else total_p
        run.log_line(f"模型参数 {total_p:,}（推导基准 {scale_p:,}）")
        if cfg.train.optimizer == "normuon":
            run.log_line(f"[optim] {format_optimizer_ledger(optimizer)}")
        if is_loop_arch:
            if modern_native_adaptive:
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
        run.log_line(f"数据 train {bundle.train_tokens:,} / val {bundle.val_tokens:,} token")
        run.log_line(
            f"训练 {total_steps} 步 × {cfg.train.batch_tokens} token"
            f"（micro {micro} × local_accum {local_accum} × world {dist_ctx.world_size}）"
        )

        # ---- 单一真源学习率调度 ----
        lr_sched_name = str(getattr(cfg.train, "lr_schedule", "linear")).lower()
        lr_at, wsd_plateau_end, lr_note = build_lr_schedule(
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

        def _get_local_data_state() -> dict[str, Any]:
            st = bundle.local_state_dict()
            if dist_ctx.world_size == 1:
                return st
            return st

        def _extract_probes() -> dict[str, Any]:
            if caps.spec is not None and caps.spec.extract_probes_fn is not None:
                res = call_with_supported_kwargs(
                    caps.spec.extract_probes_fn,
                    raw_model=raw_model,
                    model=raw_model,
                    dist_ctx=dist_ctx,
                    reduce_sum_fn=eff_reduce_sum,
                    reduce_mean_fn=eff_reduce_mean,
                    all_reduce_min_int64_fn=eff_all_reduce_min_i64,
                )
                return dict(res) if isinstance(res, dict) else {}
            return extract_probes_ddp(
                raw_model,
                dist_ctx,
                reduce_sum_fn=eff_reduce_sum,
                reduce_mean_fn=eff_reduce_mean,
                all_reduce_min_int64_fn=eff_all_reduce_min_i64,
            )

        last_eval_checks: dict[str, Any] = {}
        v3_eval_checks_hook = eff_hooks.extra.get("v3_eval_checks_fn")

        def _run_arch_eval_checks(first_batch: Any) -> dict[str, Any]:
            if first_batch is None:
                return {}
            if is_v3_arch:
                if callable(v3_eval_checks_hook):
                    return dict(v3_eval_checks_hook(raw_model, first_batch, arch_cfg))
                return evaluate_raw_and_vis_checks(
                    raw_model,
                    first_batch,
                    enable_raw_expand=bool(arch_cfg.get("enable_raw_expand", False)),
                )
            if is_modern_adaptive or caps.supports_pareto_beta:
                return run_v4_eval_checks(raw_model, first_batch, arch_cfg)
            return {}

        def do_eval(step: int) -> float:
            nonlocal last_eval_checks
            last_eval_checks = {}
            bpb_val = float("nan")
            if is_mm_v3:
                if dist_ctx.is_main:
                    with preserve_model_probes(raw_model):
                        eval_batches_list = bundle.take_val_batches(
                            cfg.eval.eval_batches,
                            EVAL_BATCH_ROWS,
                            take_eval_batches_fn=eff_take_eval_batches,
                        )
                        bpb_res = evaluate_mm_bpb(raw_model, eval_batches_list, token_bytes)
                        bpb_val = float(bpb_res) if not isinstance(bpb_res, dict) else float(bpb_res["val_bpb_mm"])
                        last_eval_checks = _run_arch_eval_checks(
                            eval_batches_list[0] if eval_batches_list else None
                        )
                if dist_ctx.distributed:
                    bpb_val = float(broadcast_object(bpb_val, src=0))
                    last_eval_checks = broadcast_object(last_eval_checks, src=0) or {}
                    ddp_barrier()
            elif dist_ctx.distributed:
                if dist_ctx.is_main:
                    with preserve_model_probes(raw_model):
                        batches = bundle.take_val_batches(
                            cfg.eval.eval_batches,
                            EVAL_BATCH_ROWS,
                            take_eval_batches_fn=eff_take_eval_batches,
                        )
                        bpb_val = evaluate_bpb(raw_model, batches, token_bytes)
                        if batches:
                            last_eval_checks = _run_arch_eval_checks(batches[0])
                bpb_val = float(broadcast_object(bpb_val, src=0))
                last_eval_checks = broadcast_object(last_eval_checks, src=0) or {}
                ddp_barrier()
            else:
                with preserve_model_probes(raw_model):
                    batches = bundle.take_val_batches(
                        cfg.eval.eval_batches,
                        EVAL_BATCH_ROWS,
                        take_eval_batches_fn=eff_take_eval_batches,
                    )
                    bpb_val = evaluate_bpb(raw_model, batches, token_bytes)
                    if batches:
                        last_eval_checks = _run_arch_eval_checks(batches[0])

            ev_rec: dict[str, Any] = {"event": "eval", "step": step, "val_bpb": bpb_val}
            if last_eval_checks:
                ev_rec.update(last_eval_checks)
            if eff_hooks.on_eval_fn is not None:
                extra_ev = call_with_supported_kwargs(
                    eff_hooks.on_eval_fn,
                    step=step,
                    val_bpb=bpb_val,
                    eval_record=ev_rec,
                    model=raw_model,
                    cfg=cfg,
                    bundle=bundle,
                    dist_ctx=dist_ctx,
                )
                if isinstance(extra_ev, dict):
                    ev_rec.update(extra_ev)

            extra_str = ""
            if "raw_leak_check_max_diff" in last_eval_checks:
                extra_str = (
                    f" | raw_leak_diff={last_eval_checks['raw_leak_check_max_diff']:.2e}"
                    f"(pass={last_eval_checks.get('raw_leak_check_passed')})"
                )
            if "beta_sweep_depths" in last_eval_checks:
                bs_d = last_eval_checks["beta_sweep_depths"]
                extra_str += (
                    f" | beta_depth(2/1/0.5/0.2)={bs_d.get('2.0')}/{bs_d.get('1.0')}/"
                    f"{bs_d.get('0.5')}/{bs_d.get('0.2')}"
                    f"(fin={last_eval_checks.get('beta_sweep_finite')})"
                )
            run.log_line(f"[eval] step {step} | val bpb {bpb_val:.4f}{extra_str}")
            run.log_metrics(ev_rec)
            _empty_cuda_cache()
            if last_eval_checks.get("raw_leak_check_passed") is False:
                abort_with_checkpoint(
                    step,
                    [
                        f"G=16 vs G=1 原文表因果零泄漏抽检失败: "
                        f"max_diff={last_eval_checks.get('raw_leak_check_max_diff')}"
                    ],
                    ev_rec,
                )
            return bpb_val

        def do_sample(step: int) -> None:
            if dist_ctx.is_main:
                with preserve_model_probes(raw_model):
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
                        path = sample_and_save(
                            raw_model, tokenizer, prompts, device, samples_dir, step
                        )
                    samp_sec = time.perf_counter() - t_samp0
                    run.log_line(f"[sample] step {step} -> {path.name} ({samp_sec:.2f}s)")
                    run.log_metrics({
                        "event": "sample",
                        "step": step,
                        "file": path.name,
                        "elapsed_sec": round(samp_sec, 3),
                    })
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
                save_checkpoint(
                    path,
                    step=step_done,
                    model=raw_model,
                    optimizer=optimizer,
                    data_state=ds_global,
                    cfg=cfg,
                    tokenizer=tokenizer,
                )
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
            nonlocal last_saved
            abort_path = run.run_dir / "checkpoints" / f"step_{step_done:06d}_abort.pt"
            ds = data_state_override if data_state_override is not None else _get_local_data_state()
            if dist_ctx.is_main:
                try:
                    save_checkpoint(
                        abort_path,
                        step=step_done,
                        model=raw_model,
                        optimizer=optimizer,
                        data_state=ds,
                        cfg=cfg,
                        tokenizer=tokenizer,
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
        has_modern_probes = is_modern_adaptive
        has_adaptive_probes = has_v3_probes or has_modern_probes
        loss_window: deque[float] = deque(maxlen=50)
        grad_high_window: deque[int] = deque(maxlen=50)
        norm_tps_window: deque[float] = deque(maxlen=100)
        dt_per_layer_window: deque[float] = deque(maxlen=100)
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

            if is_modern_adaptive and not has_diag:
                probes = _extract_probes()
                fill_missing_v4_page_metrics(raw_model, probes)
                if last_eval_checks:
                    probes.update(last_eval_checks)
                if caps.spec is not None and caps.spec.health_probe_fn is not None:
                    verdict = call_with_supported_kwargs(
                        caps.spec.health_probe_fn,
                        probes=probes,
                        step_done=step_done,
                        warmup_steps=cfg.train.warmup_steps,
                        cfg=cfg,
                        arch_cfg=arch_cfg,
                        v4_cfg=arch_cfg,
                        loss_val=loss_val,
                        grad_norm_val=grad_norm_val,
                    )
                else:
                    verdict = evaluate_adaptive_health_probe(
                        probes,
                        arch=cfg.model.arch,
                        step_done=step_done,
                        warmup_steps=cfg.train.warmup_steps,
                        cfg_section=arch_cfg,
                        loss_val=loss_val,
                        grad_norm_val=grad_norm_val,
                    )
                record = {
                    "event": "health",
                    "step": step_done,
                    "status": verdict["status"],
                    **probes,
                    "loss": round(loss_val, 6) if math.isfinite(loss_val) else loss_val,
                    "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else grad_norm_val,
                    "warnings": list(verdict["warnings"]),
                    "redlines": list(verdict["redlines"]),
                    "criticals": list(verdict["criticals"]),
                }
                run.log_metrics(record)
                tag = "health-v4" if cfg.model.arch == "loop_omni_v4" else f"health-{cfg.model.arch}"
                run.log_line(
                    f"[{tag}] step {step_done} | status={verdict['status']} | "
                    f"{format_v4_probe_summary(probes)} | "
                    f"kda_be_max={probes.get('kda_beta_e_max', '-')}"
                )
                if verdict["criticals"]:
                    abort_with_checkpoint(step_done, list(verdict["criticals"]), record)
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
                v3_probes = _extract_probes()
                if last_eval_checks:
                    v3_probes.update(last_eval_checks)
                verdict = evaluate_v3_health_probe(
                    v3_probes,
                    step_done=step_done,
                    warmup_steps=cfg.train.warmup_steps,
                    v3_cfg=arch_cfg,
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

            # v0.2.x diagnostic_stats 路径（先读未清零 MLA 窗口，再 pop/reset）
            val_stream.reset()
            diag_x, diag_y = val_stream.next_batch(2)
            stats = raw_model.diagnostic_stats(diag_x, reset_moe_window=True)
            _collect_tier1_mla(step_done)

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
            stats["mla_max_logit_peak"] = round(
                max(float(stats.get("mla_max_logit_peak", 0.0)), win_peak), 4
            )
            if win_clip_steps > 0:
                stats["muon_clip_rate"] = round(win_clip_rate, 6)
            stats["muon_clip_window_steps"] = win_clip_steps
            stats["grad_norm"] = round(grad_norm_val, 4)
            stats["loss"] = round(loss_val, 6)
            grad_high_frac = (
                sum(grad_high_window) / len(grad_high_window) if grad_high_window else 0.0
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

        # ---- 异步预取器、KDA Carry 与 CudaGraphMicroStep ----
        final_bpb: float | None = None
        completed = start_step
        stopped = False
        had_error = False
        prefetcher = bundle.ensure_prefetcher(num_buffers=4)

        supports_grad_scale = ("grad_scale" in forward_params)
        use_kda_carry = bool(getattr(cfg.train, "kda_carry", False)) and (
            caps.supports_kda_carry and "kda_carry_state" in forward_params
        )
        supports_beta_cold = ("beta_cold" in forward_params)
        supports_beta_hot = ("beta_hot" in forward_params)
        supports_return_kda_carry = ("return_kda_carry" in forward_params)
        adaptive_l2_on = bool(arch_cfg.get("enable_adaptive_l2_pages", True))
        short_kda_carry: dict[str, Any] | None = None
        long_kda_carry: dict[str, Any] | None = None
        if use_multi_lane or use_kda_carry:
            run.log_line(
                f"[tier1] multi_lane_batch={use_multi_lane} | kda_carry={use_kda_carry} | "
                f"adaptive_l2_pages={adaptive_l2_on if is_modern_adaptive else 'n/a'}"
            )

        cg_enabled = bool(
            use_cuda_graph
            and device.type == "cuda"
            and not dist_ctx.distributed
            and not is_mm_v3
            and not is_v3_arch
            and not is_modern_adaptive
            and not use_kda_carry
            and not use_long_books
            and cfg.train.compute != "fp8"
            and (total_steps - start_step) > 2
        )
        cg_runner = CudaGraphMicroStep(
            raw_model,
            device=device,
            target_shape=(micro, cfg.model.sequence_len),
            accum=local_accum,
            enabled=cg_enabled,
            run=run,
            warmup_steps=2,
            max_graph_loop_steps=8,
        )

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
            post_step_reduce_fn = eff_reduce_sum if caps.uses_sum_post_step_reduce else eff_reduce_mean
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

            if device.type == "cuda":
                vram_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
                vram_res = torch.cuda.memory_reserved(device) / (1024 ** 3)
                step_record["vram_alloc_gib"] = round(vram_alloc, 3)
                step_record["vram_res_gib"] = round(vram_res, 3)
                if is_wddm_8gb:
                    wddm = assess_wddm_step(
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

            probe_str = ""
            if is_log_m and has_modern_probes:
                m_probes = _extract_probes()
                fill_missing_v4_page_metrics(raw_model, m_probes)
                if m_probes:
                    step_record.update(m_probes)
                    if modern_native_adaptive:
                        ld_m = m_probes.get("depth_mean", m_probes.get("loop_depth_mean"))
                        if isinstance(ld_m, (int, float)) and math.isfinite(float(ld_m)):
                            last_adaptive_r = int(round(float(ld_m)))
                            step_record["loop_steps"] = last_adaptive_r
                            eff_layers = prelude_layers_val + core_layers_val * last_adaptive_r + coda_layers_val
                    probe_str = f" | {format_v4_probe_summary(m_probes)}"
            elif is_log_m and has_v3_probes:
                v3_probes = _extract_probes()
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
                    probe_str = (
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
                run.log_line(
                    f"step {step_done}/{total_steps} | loss {loss_val:.4f} | "
                    f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s{vram_str}{probe_str}"
                )

            if eff_hooks.on_step_end_fn is not None:
                call_with_supported_kwargs(
                    eff_hooks.on_step_end_fn,
                    step=step_done,
                    loss=loss_val,
                    grad_norm=grad_norm_val,
                    step_record=step_record,
                    model=raw_model,
                    optimizer=optimizer,
                    cfg=cfg,
                    dist_ctx=dist_ctx,
                )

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

        # ---- 主训练循环 ----
        try:
            for step in range(start_step, total_steps):
                cur_lr_mult_ref[0] = float(lr_at(step))
                set_lr(optimizer, cur_lr_mult_ref[0])
                step_in_run = step - start_step
                slot = step_in_run & 1

                if is_v3_arch or is_modern_adaptive:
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
                        batch = move_batch_to_device(batch, device)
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
                        and not is_modern_adaptive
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
                        if is_modern_adaptive:
                            mb_r = None if modern_native_adaptive else loop_steps_val
                            if mb_r is not None:
                                step_r_list.append(int(mb_r))
                            if caps.supports_pareto_beta:
                                pareto_kw, mb_is_pareto, reset_dual_after = plan_v4_microbatch_pareto(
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
                            elif "record_stats" in forward_params:
                                mb_extra_kw["record_stats"] = True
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
                                fwd_out = invoke_model_forward(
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
                                reset_v4_dual_step_counters(raw_model)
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
                        _flush_pending_step(allow_pause_now=False)

                if (is_v3_arch or is_modern_adaptive) and step_r_list:
                    step_loop_steps = (
                        step_r_list[0]
                        if len(set(step_r_list)) == 1
                        else int(round(sum(step_r_list) / len(step_r_list)))
                    )

                if use_folded_clip:
                    grad_norm_t = compute_grad_norm(raw_model.parameters())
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
                        eff_reduce_mean(loss_for_log)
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
                        eff_reduce_mean(loss_acc)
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
                    cg_runner.pause()

                if need_eval:
                    final_bpb = _run_with_graph_oom_fallback(do_eval, completed)
                    did_eval = True

                if (has_diag or has_adaptive_probes) and (did_eval or is_warmup_probe):
                    _run_with_graph_oom_fallback(do_health_probe, completed, loss_val, grad_norm_val)

                if need_plateau_master:
                    save_step(
                        completed,
                        filename=f"plateau_step_{completed:06d}.pt",
                        event_name="plateau_ckpt",
                        update_last_saved=False,
                    )

                if (
                    cfg.checkpoint.save_every > 0
                    and completed % cfg.checkpoint.save_every == 0
                    and completed > last_saved
                ):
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
            cg_runner.close()
            bundle.close()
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
    finally:
        bundle.close()


# ---------------------------------------------------------------------------
# CLI 入口（供 src/train.py 与未来统一 CLI 复用）
# ---------------------------------------------------------------------------

def _read_intent(path: Path) -> dict | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def run_cli(
    argv=None,
    *,
    project_root: Path | None = None,
    run_training_fn: Callable[..., dict[str, Any]] | None = None,
) -> None:
    """通用训练 CLI 入口，100% 兼容 ``python -m src.train ...`` 全部参数。"""
    eff_root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    eff_run_training = run_training_fn if run_training_fn is not None else run_training

    parser = argparse.ArgumentParser(description="训练入口")
    parser.add_argument(
        "--config",
        default=None,
        help="意图配置 JSON 路径（新训练必填；--resume 时不用）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="从 run 目录的最新检查点续训（意图从 run 目录的 intent.json 读取）",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(eff_root / "runs"),
        help="run 根目录（未指定 --run-dir 时使用）",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="显式指定 run 目录（控制台启动时预分配）",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="截断步数（冒烟用；缺省跑完配置全部步数）",
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="覆盖配置微批大小并自动重算 grad_accum_steps（需整除 batch_tokens / sequence_len；支持 --resume 一键切换微批）",
    )
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=None,
        help="覆盖全局批 token 数并自动重算 rows_per_batch / grad_accum_steps / num_steps（需整除 sequence_len * micro_batch_size）",
    )
    parser.add_argument(
        "--allow-batch-change",
        action="store_true",
        default=False,
        help="允许 --resume 在 1–8 卡切换时变更 batch_tokens/rows_per_batch/micro_batch_size/grad_accum_steps/num_steps（仍锁死 sequence_len 与模型超参）",
    )
    parser.add_argument(
        "--auto-align-batch",
        action="store_true",
        default=False,
        help="自动将 batch_tokens 对齐到 world_size * micro_batch_size * sequence_len 的最近整数倍（续训时若发生改动则自动放开 allow_batch_change）",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="覆盖 model.loop_omni.grad_checkpoint（--grad-checkpoint 开启 / --no-grad-checkpoint 关闭；支持 --resume 切换）",
    )
    parser.add_argument(
        "--ckpt-mode",
        default=None,
        choices=list(VALID_CKPT_MODES),
        help="覆盖 Loop-Omni 选择性激活重算模式（all/kda/deep3/kda+deep3/none；支持 --resume 切换）",
    )
    parser.add_argument(
        "--no-cuda-graph",
        action="store_true",
        default=False,
        help="禁用 CUDA 训练微步 CUDAGraph 捕获，回退至 eager 执行（调试/对账用）",
    )
    parser.add_argument(
        "--cuda-mem-fraction",
        type=float,
        default=(0.75 if os.name == "nt" else 0.0),
        help="独立 CLI 进程 CUDA 显存上限比例（Windows WDDM 默认 0.75 防静默换页；<=0 关闭）",
    )
    args = parser.parse_args(argv)
    t_started = time.time()

    dist_ctx = init_distributed(prefer_device=args.device)
    run: Any = None
    reason = "done"
    try:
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
                cfg = apply_batch_tokens_override(cfg, args.batch_tokens)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.batch_tokens is not None:
            try:
                cfg = apply_batch_tokens_override(cfg, args.batch_tokens)
            except ValueError as exc:
                parser.error(str(exc))
        elif args.micro_batch_size is not None:
            try:
                cfg = apply_micro_batch_override(cfg, args.micro_batch_size)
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
                    cfg = apply_batch_tokens_override(cfg, aligned_bt)
                    auto_aligned_changed = True
                except ValueError as exc:
                    parser.error(str(exc))

        effective_allow_batch_change = bool(args.allow_batch_change or auto_aligned_changed)
        effective_ckpt_mode: str | None = None
        if args.grad_checkpoint is not None or args.ckpt_mode is not None:
            try:
                cfg, effective_ckpt_mode = resolve_ckpt_mode(cfg, args.grad_checkpoint, args.ckpt_mode)
            except ValueError as exc:
                parser.error(str(exc))

        if dist_ctx.is_main:
            run = RunLogger(run_dir)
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
                        sub_pairs: list[tuple[str, Any]] = [
                            ("loop_omni", cfg.model.loop_omni),
                            ("loop_omni_v3", cfg.model.loop_omni_v3),
                            ("loop_omni_v4", cfg.model.loop_omni_v4),
                        ]
                        dyn_fn = getattr(cfg.model, "dynamic_arch_configs", None)
                        dyn_cfgs = dyn_fn() if callable(dyn_fn) else None
                        if isinstance(dyn_cfgs, dict):
                            for dk, dv in dyn_cfgs.items():
                                sub_pairs.append((dk, dv))
                        for sub_key, cfg_sub in sub_pairs:
                            if isinstance(intent["model"].get(sub_key), dict) and isinstance(cfg_sub, dict):
                                if "grad_checkpoint" in cfg_sub:
                                    intent["model"][sub_key]["grad_checkpoint"] = bool(
                                        cfg_sub["grad_checkpoint"]
                                    )
                                if sub_key != "loop_omni" and sub_key != "loop_omni_v3" and "ckpt_mode" in cfg_sub:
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
            run = NoopRunLogger(run_dir)

        if dist_ctx.distributed:
            ddp_barrier()

        device = dist_ctx.device
        dev_idx = apply_cuda_memory_fraction(device, args.cuda_mem_fraction)
        if dev_idx is not None:
            run.log_line(
                f"[cuda] 独立训练进程显存上限已锁定 device=cuda:{dev_idx} fraction={args.cuda_mem_fraction:.2f}"
            )
        result = eff_run_training(
            cfg,
            run,
            device=device,
            max_steps=args.max_steps,
            resume=args.resume,
            use_cuda_graph=(not args.no_cuda_graph),
            ckpt_mode=effective_ckpt_mode,
            dist_ctx=dist_ctx,
            allow_batch_change=effective_allow_batch_change,
            target_total_tokens=pre_align_total_tokens,
        )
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


__all__ = [
    "DEFAULT_PROJECT_ROOT",
    "HealthAbortError",
    "NoopRunLogger",
    "PARETO_BETA_HOT_MIN",
    "VALID_CKPT_MODES",
    "_NoopRunLogger",
    "apply_batch_tokens_override",
    "apply_cuda_memory_fraction",
    "apply_grad_checkpoint_override",
    "apply_micro_batch_override",
    "assess_wddm_step",
    "build_model_for_cfg",
    "compute_grad_norm",
    "compute_resume_step_plan",
    "extract_tokens_seen",
    "fill_missing_v4_page_metrics",
    "get_arch_sub_config",
    "pareto_beta_hot_bounds",
    "plan_v4_microbatch_pareto",
    "reset_v4_dual_step_counters",
    "resolve_ckpt_mode",
    "run_cli",
    "run_training",
    "run_v4_eval_checks",
]
