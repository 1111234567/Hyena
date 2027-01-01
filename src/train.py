# -*- coding: utf-8 -*-
"""训练循环与命令行入口（动态依赖注入兼容 shim）。

用法：
    python -m src.train --config configs/<配置名>.json
    python -m src.train --config <intent.json> --run-dir runs/<目录>   # 控制台启动路径

实现说明：
- 核心训练引擎已下沉至 ``src.loop_omni.engine.trainer``；
- 本模块保留全部被外部脚本与测试套件引用的公开/私有符号，并在每次调用
  ``run_training(...)``、``_extract_v3_probes(...)``、``main(...)`` 时动态读取当前模块全局
  （``PROJECT_ROOT``、``build_model``、``_build_model_for_cfg``、``take_eval_batches``、
  ``reduce_sum_tensor``、``reduce_mean_tensor``、``_all_reduce_min_int64``）打包注入
  ``TrainHooks``，确保全仓 18+ 处 ``monkeypatch.setattr(train_mod, ...)`` 100% 生效；
- 旧代 v0.2/v0.3 专属兼容钩子（``_run_v3_eval_checks`` 与旧代 NVRTC 自检）隔离保留在本 shim，
  使 ``src/loop_omni/`` 保持严格零 ``src.legacy`` 依赖。
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import torch

from .config import Config
from .dataloader import take_eval_batches
from .ddp_utils import (
    DistContext,
    barrier as _ddp_barrier,
    build_geometric_loop_probs as _build_geometric_loop_probs,
    reduce_mean_tensor,
    reduce_sum_tensor,
)
from .loop_omni.data.bundle import move_batch_to_device as _move_batch_to_device
from .loop_omni.data.long_books import LongShortTokenScheduler as _LongShortTokenScheduler
from .loop_omni.engine.cuda_graph import CudaGraphMicroStep as _CudaGraphMicroStep
from .loop_omni.engine.dist import all_reduce_min_int64 as _all_reduce_min_int64
from .loop_omni.engine.trainer import (
    NoopRunLogger as _NoopRunLogger,
    VALID_CKPT_MODES,
    _merge_env_json,
    apply_batch_tokens_override as _apply_batch_tokens_override,
    apply_cuda_memory_fraction as _apply_cuda_memory_fraction,
    apply_grad_checkpoint_override as _apply_grad_checkpoint_override,
    apply_micro_batch_override as _apply_micro_batch_override,
    assess_wddm_step as _assess_wddm_step,
    compute_grad_norm as _compute_grad_norm,
    compute_resume_step_plan as _compute_resume_step_plan,
    extract_tokens_seen as _extract_tokens_seen,
    fill_missing_v4_page_metrics as _fill_missing_v4_page_metrics,
    get_arch_sub_config as _get_loop_cfg,
    plan_v4_microbatch_pareto as _plan_v4_microbatch_pareto,
    reset_v4_dual_step_counters as _reset_v4_dual_step_counters,
    resolve_ckpt_mode as _resolve_ckpt_mode,
    run_cli as _engine_run_cli,
    run_training as _engine_run_training,
    run_v4_eval_checks as _run_v4_eval_checks,
)
from .loop_omni.optim.schedule import build_lr_schedule as _build_lr_schedule
from .loop_omni.probes.health import (
    HealthAbortError,
    evaluate_health_probe,
    evaluate_v3_health_probe,
    evaluate_v4_health_probe,
    extract_probes_ddp as _extract_probes_ddp,
    format_v4_probe_summary as _format_v4_probe_summary,
    preserve_model_probes as _preserve_v3_probes,
    to_python_probe_value as _to_python_probe_value,
)
from .loop_omni.probes.pareto_and_mm import (
    PARETO_BETA_HOT_MIN,
    pareto_beta_hot_bounds as _pareto_beta_hot_bounds,
)
from .loop_omni.probes.val_bpb import (
    evaluate_mm_bpb as _evaluate_mm_v3_bpb,
    invoke_model_forward as _invoke_model_forward,
)
from .loop_omni.spec import TrainHooks
from .model import build_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 动态读取模块全局的兼容转发器（保证 monkeypatch.setattr(train_mod, ...) 100% 生效）
# ---------------------------------------------------------------------------

def _build_model_for_cfg(model_cfg, compute_dtype: torch.dtype | None = None) -> torch.nn.Module:
    """动态调用当前模块全局 ``build_model``（同时允许测试直接 patch ``_build_model_for_cfg`` 或 ``build_model``）。"""
    return build_model(model_cfg, compute_dtype=compute_dtype)


@torch.no_grad()
def _extract_v3_probes(raw_model: torch.nn.Module, dist_ctx: DistContext) -> dict[str, Any]:
    """动态透传当前模块全局归约函数至 ``extract_probes_ddp``。"""
    return _extract_probes_ddp(
        raw_model,
        dist_ctx,
        reduce_sum_fn=reduce_sum_tensor,
        reduce_mean_fn=reduce_mean_tensor,
        all_reduce_min_int64_fn=_all_reduce_min_int64,
    )


# ---------------------------------------------------------------------------
# 旧代 v0.2 / v0.3 兼容自检（隔离在此，确保 src/loop_omni/ 零 src.legacy 导入）
# ---------------------------------------------------------------------------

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
    """评估期执行旧代 v0.3.0 探针 4 (G=16 vs G=1 因果零泄漏) / 探针 5 (Raw-Drop) / 探针 9 (视觉可达性)。"""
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
            n_vis_sub = None

        loss16: torch.Tensor | None = None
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
                    loss_diff = (
                        abs(float(loss16.item()) - float(loss1.item()))
                        if (loss16 is not None and loss1 is not None)
                        else 0.0
                    )
                    if logits16 is not None and logits1 is not None:
                        logit_diff = float((logits16.float() - logits1.float()).abs().max().item())
                        max_diff = max(loss_diff, logit_diff)
                    else:
                        max_diff = loss_diff
                    tol = 2e-2 if is_lowp else 1e-2
                    out["raw_leak_check_loss_diff"] = round(loss_diff, 7)
                    out["raw_leak_check_max_diff"] = round(max_diff, 7)
                    out["raw_leak_check_passed"] = bool(math.isfinite(max_diff) and max_diff <= tol and loss_diff <= tol)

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


def _legacy_kernel_probe(
    *,
    cfg: Config,
    raw_model: torch.nn.Module,
    device: torch.device,
    dist_ctx: DistContext,
    run: Any,
    resume: bool,
) -> None:
    """旧代 ``loop_omni`` / ``loop_omni_v3`` NVRTC 零溢出自检（仅经 ``src/train.py`` 注入）。"""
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
                ("kda_plus", "legacy.kda_plus_nvrtc", "get_kda_plus_kernel_info"),
                ("slot_mha", "legacy.slot_mha_nvrtc", "get_slot_mha_kernel_info"),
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
                _ddp_barrier()
            else:
                _ddp_barrier()
                v3_kernels = _collect_v3_kernels()
        else:
            v3_kernels = _collect_v3_kernels()
        if v3_kernels and not resume and dist_ctx.is_main:
            _merge_env_json(run.run_dir / "env.json", {"v3_kernels": v3_kernels})


# ---------------------------------------------------------------------------
# 主训练与 CLI 兼容入口（每次调用动态采集当前模块全局至 TrainHooks）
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
) -> dict[str, Any]:
    """动态采集本模块全部可 patch 全局打包为 ``TrainHooks`` 后委托 ``engine.trainer.run_training``。"""
    hooks = TrainHooks(
        project_root=PROJECT_ROOT,
        build_model_fn=build_model,
        build_model_for_cfg_fn=_build_model_for_cfg,
        take_eval_batches_fn=take_eval_batches,
        reduce_sum_fn=reduce_sum_tensor,
        reduce_mean_fn=reduce_mean_tensor,
        all_reduce_min_int64_fn=_all_reduce_min_int64,
        extra={
            "v3_eval_checks_fn": _run_v3_eval_checks,
            "legacy_kernel_probe_fn": _legacy_kernel_probe,
        },
    )
    return _engine_run_training(
        cfg,
        run,
        device=device,
        max_steps=max_steps,
        project_root=project_root,
        resume=resume,
        use_cuda_graph=use_cuda_graph,
        kda_ckpt_step=kda_ckpt_step,
        ckpt_mode=ckpt_mode,
        dist_ctx=dist_ctx,
        allow_batch_change=allow_batch_change,
        target_total_tokens=target_total_tokens,
        hooks=hooks,
    )


def main(argv=None) -> None:
    """CLI 兼容入口（动态读取当前 ``PROJECT_ROOT`` 与 ``run_training``）。"""
    _engine_run_cli(argv, project_root=PROJECT_ROOT, run_training_fn=run_training)


if __name__ == "__main__":
    main()
