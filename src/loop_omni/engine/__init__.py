# -*- coding: utf-8 -*-
"""Loop-Omni 训练、分布式、检查点、CUDA Graph 与编排引擎子包。

采用 PEP 562 惰性 ``__getattr__`` 导出，确保导入 ``src.loop_omni.engine`` 时不提前加载
``torch``、CUDA 或尚未就位的 Stage 3 引擎模块（``trainer`` / ``ablation`` / ``preflight``）。
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Stage 1 submodules (active)
    "dist": ("src.loop_omni.engine.dist", None),
    "checkpoint": ("src.loop_omni.engine.checkpoint", None),
    "cuda_graph": ("src.loop_omni.engine.cuda_graph", None),
    # Stage 3 reserved submodules (populated by WP-3A / WP-3B)
    "trainer": ("src.loop_omni.engine.trainer", None),
    "ablation": ("src.loop_omni.engine.ablation", None),
    "preflight": ("src.loop_omni.engine.preflight", None),
    # Stage 3 top-level entrypoints (wired from src/loop_omni/__init__.py)
    "run_training": ("src.loop_omni.engine.trainer", "run_training"),
    "run_ablation_arm": ("src.loop_omni.engine.ablation", "run_ablation_arm"),
    "run_ablation_cli": ("src.loop_omni.engine.ablation", "run_ablation_cli"),
    "run_preflight": ("src.loop_omni.engine.preflight", "run_preflight"),
    # Stage 1 convenience exports: dist
    "DistContext": ("src.loop_omni.engine.dist", "DistContext"),
    "is_distributed": ("src.loop_omni.engine.dist", "is_distributed"),
    "get_rank": ("src.loop_omni.engine.dist", "get_rank"),
    "get_world_size": ("src.loop_omni.engine.dist", "get_world_size"),
    "is_main_process": ("src.loop_omni.engine.dist", "is_main_process"),
    "init_distributed": ("src.loop_omni.engine.dist", "init_distributed"),
    "barrier": ("src.loop_omni.engine.dist", "barrier"),
    "cleanup_distributed": ("src.loop_omni.engine.dist", "cleanup_distributed"),
    "unwrap_model": ("src.loop_omni.engine.dist", "unwrap_model"),
    "wrap_ddp_model": ("src.loop_omni.engine.dist", "wrap_ddp_model"),
    "wrap_ddp": ("src.loop_omni.engine.dist", "wrap_ddp"),
    "reduce_mean_tensor": ("src.loop_omni.engine.dist", "reduce_mean_tensor"),
    "reduce_sum_tensor": ("src.loop_omni.engine.dist", "reduce_sum_tensor"),
    "all_reduce_min_int64": ("src.loop_omni.engine.dist", "all_reduce_min_int64"),
    "_all_reduce_min_int64": ("src.loop_omni.engine.dist", "_all_reduce_min_int64"),
    "broadcast_int": ("src.loop_omni.engine.dist", "broadcast_int"),
    "broadcast_object": ("src.loop_omni.engine.dist", "broadcast_object"),
    "build_geometric_loop_probs": ("src.loop_omni.engine.dist", "build_geometric_loop_probs"),
    "sync_loop_steps": ("src.loop_omni.engine.dist", "sync_loop_steps"),
    "StridedTokenStream": ("src.loop_omni.engine.dist", "StridedTokenStream"),
    "build_sharded_token_stream": ("src.loop_omni.engine.dist", "build_sharded_token_stream"),
    "gather_data_states": ("src.loop_omni.engine.dist", "gather_data_states"),
    "extract_rank_data_state": ("src.loop_omni.engine.dist", "extract_rank_data_state"),
    "extract_all_rank_data_states": ("src.loop_omni.engine.dist", "extract_all_rank_data_states"),
    "align_batch_tokens_for_world_size": (
        "src.loop_omni.engine.dist",
        "align_batch_tokens_for_world_size",
    ),
    # Stage 1 convenience exports: checkpoint
    "CHECKPOINT_VERSION": ("src.loop_omni.engine.checkpoint", "CHECKPOINT_VERSION"),
    "CHECKPOINT_KIND": ("src.loop_omni.engine.checkpoint", "CHECKPOINT_KIND"),
    "checkpoint_name": ("src.loop_omni.engine.checkpoint", "checkpoint_name"),
    "capture_rng": ("src.loop_omni.engine.checkpoint", "capture_rng"),
    "restore_rng": ("src.loop_omni.engine.checkpoint", "restore_rng"),
    "save_checkpoint": ("src.loop_omni.engine.checkpoint", "save_checkpoint"),
    "load_checkpoint": ("src.loop_omni.engine.checkpoint", "load_checkpoint"),
    "latest_checkpoint": ("src.loop_omni.engine.checkpoint", "latest_checkpoint"),
    "assert_matches": ("src.loop_omni.engine.checkpoint", "assert_matches"),
    "register_checkpoint_spec": ("src.loop_omni.engine.checkpoint", "register_checkpoint_spec"),
    "unregister_checkpoint_spec": (
        "src.loop_omni.engine.checkpoint",
        "unregister_checkpoint_spec",
    ),
    "get_checkpoint_model_specs": (
        "src.loop_omni.engine.checkpoint",
        "get_checkpoint_model_specs",
    ),
    # Stage 3 convenience exports: trainer (WP-3A)
    "NoopRunLogger": ("src.loop_omni.engine.trainer", "NoopRunLogger"),
    "_NoopRunLogger": ("src.loop_omni.engine.trainer", "_NoopRunLogger"),
    "VALID_CKPT_MODES": ("src.loop_omni.engine.trainer", "VALID_CKPT_MODES"),
    "apply_batch_tokens_override": ("src.loop_omni.engine.trainer", "apply_batch_tokens_override"),
    "apply_cuda_memory_fraction": ("src.loop_omni.engine.trainer", "apply_cuda_memory_fraction"),
    "apply_grad_checkpoint_override": ("src.loop_omni.engine.trainer", "apply_grad_checkpoint_override"),
    "apply_micro_batch_override": ("src.loop_omni.engine.trainer", "apply_micro_batch_override"),
    "assess_wddm_step": ("src.loop_omni.engine.trainer", "assess_wddm_step"),
    "build_model_for_cfg": ("src.loop_omni.engine.trainer", "build_model_for_cfg"),
    "compute_grad_norm": ("src.loop_omni.engine.trainer", "compute_grad_norm"),
    "compute_resume_step_plan": ("src.loop_omni.engine.trainer", "compute_resume_step_plan"),
    "fill_missing_v4_page_metrics": ("src.loop_omni.engine.trainer", "fill_missing_v4_page_metrics"),
    "plan_v4_microbatch_pareto": ("src.loop_omni.engine.trainer", "plan_v4_microbatch_pareto"),
    "reset_v4_dual_step_counters": ("src.loop_omni.engine.trainer", "reset_v4_dual_step_counters"),
    "resolve_ckpt_mode": ("src.loop_omni.engine.trainer", "resolve_ckpt_mode"),
    "run_cli": ("src.loop_omni.engine.trainer", "run_cli"),
    "run_v4_eval_checks": ("src.loop_omni.engine.trainer", "run_v4_eval_checks"),
    # Stage 3 convenience exports: preflight (WP-3A)
    "PreflightError": ("src.loop_omni.engine.preflight", "PreflightError"),
    "verify_param_ledger": ("src.loop_omni.engine.preflight", "verify_param_ledger"),
    "verify_zero_spill_kernels": ("src.loop_omni.engine.preflight", "verify_zero_spill_kernels"),
    "verify_causal_zero_leak": ("src.loop_omni.engine.preflight", "verify_causal_zero_leak"),
    "verify_one_step_fwd_bwd": ("src.loop_omni.engine.preflight", "verify_one_step_fwd_bwd"),
    "verify_streaming_b1_parity": ("src.loop_omni.engine.preflight", "verify_streaming_b1_parity"),
    # Stage 1 convenience exports: cuda_graph
    "CudaGraphMicroStep": ("src.loop_omni.engine.cuda_graph", "CudaGraphMicroStep"),
    "_CudaGraphMicroStep": ("src.loop_omni.engine.cuda_graph", "_CudaGraphMicroStep"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(_LAZY_EXPORTS)
