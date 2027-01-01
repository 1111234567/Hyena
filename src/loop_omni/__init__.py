"""Loop-Omni reusable algorithm, kernel, data, probe, and training engine library.

Uses PEP 562 lazy ``__getattr__`` exports so importing ``src.loop_omni`` or
running ``python -m src.loop_omni.<submodule>`` never eagerly loads ``torch``
or NVRTC libraries and avoids ``runpy`` double-import warnings.
"""
from __future__ import annotations

import importlib
from typing import Any

# Mapping: exported symbol -> (target_module, attr_name or None to export the module itself)
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Static contracts & zero-torch I/O utilities (Stage 0)
    "spec": ("src.loop_omni.spec", None),
    "OptimPolicy": ("src.loop_omni.spec", "OptimPolicy"),
    "ModelSpec": ("src.loop_omni.spec", "ModelSpec"),
    "ProbeSpec": ("src.loop_omni.spec", "ProbeSpec"),
    "ArmSpec": ("src.loop_omni.spec", "ArmSpec"),
    "TrainHooks": ("src.loop_omni.spec", "TrainHooks"),
    "validate_compatibility": ("src.loop_omni.spec", "validate_compatibility"),
    "call_with_supported_kwargs": ("src.loop_omni.spec", "call_with_supported_kwargs"),
    "json_sanitize": ("src.loop_omni.spec", "json_sanitize"),
    "atomic_write_text": ("src.loop_omni.spec", "atomic_write_text"),
    "atomic_write_json": ("src.loop_omni.spec", "atomic_write_json"),
    # Subpackage lazy entries (populated across Stages 1-3)
    "kernels": ("src.loop_omni.kernels", None),
    "nn": ("src.loop_omni.nn", None),
    "optim": ("src.loop_omni.optim", None),
    "data": ("src.loop_omni.data", None),
    "probes": ("src.loop_omni.probes", None),
    "engine": ("src.loop_omni.engine", None),
    "models": ("src.loop_omni.models", None),
    # Planned top-level convenience entries (strictly lazy; resolved on access)
    "probe_all_kernels": ("src.loop_omni.kernels", "probe_all_kernels"),
    "compile_all_offline": ("src.loop_omni.kernels", "compile_all_offline"),
    "assert_zero_spill": ("src.loop_omni.kernels", "assert_zero_spill"),
    "NorMuon": ("src.loop_omni.optim", "NorMuon"),
    "build_optimizer": ("src.loop_omni.optim", "build_optimizer"),
    "build_data_bundle": ("src.loop_omni.data", "build_data_bundle"),
    "PROBE_REGISTRY": ("src.loop_omni.probes", "PROBE_REGISTRY"),
    "run_probe_suite": ("src.loop_omni.probes", "run_probe_suite"),
    "MODEL_REGISTRY": ("src.loop_omni.models", "MODEL_REGISTRY"),
    "register_model": ("src.loop_omni.models", "register_model"),
    "get_model_spec": ("src.loop_omni.models", "get_model_spec"),
    "run_training": ("src.loop_omni.engine", "run_training"),
    "run_ablation_arm": ("src.loop_omni.engine", "run_ablation_arm"),
    "run_ablation_cli": ("src.loop_omni.engine", "run_ablation_cli"),
    "run_preflight": ("src.loop_omni.engine", "run_preflight"),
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
