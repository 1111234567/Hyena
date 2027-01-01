"""Optimizer, declarative OptimPolicy parameter grouping, and LR schedule subpackage.

Uses PEP 562 lazy ``__getattr__`` exports so importing pure schedule helpers
(``from src.loop_omni.optim.schedule import ...`` or
``from src.loop_omni.optim import lr_multiplier, lr_phase``) never eagerly
imports ``torch`` or NVRTC modules.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodules
    "normuon": ("src.loop_omni.optim.normuon", None),
    "param_groups": ("src.loop_omni.optim.param_groups", None),
    "schedule": ("src.loop_omni.optim.schedule", None),
    # NorMuon + Polar Express + CWD
    "NorMuon": ("src.loop_omni.optim.normuon", "NorMuon"),
    "_POLAR_EXPRESS_COEFFS": ("src.loop_omni.optim.normuon", "_POLAR_EXPRESS_COEFFS"),
    "_apply_cwd_update_": ("src.loop_omni.optim.normuon", "_apply_cwd_update_"),
    "_polar_express_5": ("src.loop_omni.optim.normuon", "_polar_express_5"),
    "_polar_express_5_batched": ("src.loop_omni.optim.normuon", "_polar_express_5_batched"),
    # OptimPolicy presets, grouping, hard assertions & ledger
    "OptimPolicy": ("src.loop_omni.spec", "OptimPolicy"),
    "BUILTIN_OPTIM_POLICIES": ("src.loop_omni.optim.param_groups", "BUILTIN_OPTIM_POLICIES"),
    "DEFAULT_OPTIM_POLICY": ("src.loop_omni.optim.param_groups", "DEFAULT_OPTIM_POLICY"),
    "GPT_OPTIM_POLICY": ("src.loop_omni.optim.param_groups", "GPT_OPTIM_POLICY"),
    "LOOP_OMNI_V2_OPTIM_POLICY": ("src.loop_omni.optim.param_groups", "LOOP_OMNI_V2_OPTIM_POLICY"),
    "LOOP_OMNI_V3_OPTIM_POLICY": ("src.loop_omni.optim.param_groups", "LOOP_OMNI_V3_OPTIM_POLICY"),
    "LOOP_OMNI_V4_OPTIM_POLICY": ("src.loop_omni.optim.param_groups", "LOOP_OMNI_V4_OPTIM_POLICY"),
    "MUON_ALLOWED_LEAVES": ("src.loop_omni.optim.param_groups", "MUON_ALLOWED_LEAVES"),
    "V3_MUON_ALLOWED_LEAVES": ("src.loop_omni.optim.param_groups", "V3_MUON_ALLOWED_LEAVES"),
    "V4_MUON_ALLOWED_LEAVES": ("src.loop_omni.optim.param_groups", "V4_MUON_ALLOWED_LEAVES"),
    "_CONV_SEGMENTS": ("src.loop_omni.optim.param_groups", "_CONV_SEGMENTS"),
    "_CTRL_EXACT_SEGMENTS": ("src.loop_omni.optim.param_groups", "_CTRL_EXACT_SEGMENTS"),
    "_V3_CTRL_EXACT_SEGMENTS": ("src.loop_omni.optim.param_groups", "_V3_CTRL_EXACT_SEGMENTS"),
    "_V4_CTRL_EXACT_SEGMENTS": ("src.loop_omni.optim.param_groups", "_V4_CTRL_EXACT_SEGMENTS"),
    "_V4_FORBIDDEN_MUON_SEGMENTS": ("src.loop_omni.optim.param_groups", "_V4_FORBIDDEN_MUON_SEGMENTS"),
    "_is_norm_module": ("src.loop_omni.optim.param_groups", "_is_norm_module"),
    "_param_leaf_name": ("src.loop_omni.optim.param_groups", "_param_leaf_name"),
    "build_optimizer": ("src.loop_omni.optim.param_groups", "build_optimizer"),
    "format_optimizer_ledger": ("src.loop_omni.optim.param_groups", "format_optimizer_ledger"),
    "get_optim_policy": ("src.loop_omni.optim.param_groups", "get_optim_policy"),
    "group_model_parameters": ("src.loop_omni.optim.param_groups", "group_model_parameters"),
    "optimizer_group_ledger": ("src.loop_omni.optim.param_groups", "optimizer_group_ledger"),
    "register_optim_policy": ("src.loop_omni.optim.param_groups", "register_optim_policy"),
    "resolve_optim_policy": ("src.loop_omni.optim.param_groups", "resolve_optim_policy"),
    # Pure LR schedules (zero torch import)
    "_resolve_wsd_decay_steps": ("src.loop_omni.optim.schedule", "_resolve_wsd_decay_steps"),
    "build_lr_schedule": ("src.loop_omni.optim.schedule", "build_lr_schedule"),
    "compute_lr_multiplier": ("src.loop_omni.optim.schedule", "compute_lr_multiplier"),
    "cosine_lr_multiplier": ("src.loop_omni.optim.schedule", "cosine_lr_multiplier"),
    "linear_lr_multiplier": ("src.loop_omni.optim.schedule", "linear_lr_multiplier"),
    "lr_multiplier": ("src.loop_omni.optim.schedule", "lr_multiplier"),
    "lr_phase": ("src.loop_omni.optim.schedule", "lr_phase"),
    "set_lr": ("src.loop_omni.optim.schedule", "set_lr"),
    "wsd_decay_start_step": ("src.loop_omni.optim.schedule", "wsd_decay_start_step"),
    "wsd_lr_multiplier": ("src.loop_omni.optim.schedule", "wsd_lr_multiplier"),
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


__all__ = sorted(k for k in _LAZY_EXPORTS if not k.startswith("_"))
