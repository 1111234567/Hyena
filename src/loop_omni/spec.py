"""Orthogonal declarative static contracts and zero-torch I/O utilities for `src.loop_omni`.

Design modeled after `F:\\agi\\experiments\\evo\\spec.py`, `io_utils.py`, and
`brains/celltype_core/adapter.py`:
- Flat, immutable `@dataclass(frozen=True)` contracts (`OptimPolicy`, `ModelSpec`,
  `ProbeSpec`, `ArmSpec`, `TrainHooks`) instead of deep OOP inheritance hierarchies.
- Strict zero top-level `torch` / NVRTC import so CLI inspection, config derivation,
  preflight checks, and `python -m` invocations incur zero GPU/CUDA startup overhead.
- Signature-reflective forwarding (`call_with_supported_kwargs`) and atomic,
  NaN/Tensor-safe JSON persistence (`json_sanitize`, `atomic_write_text`,
  `atomic_write_json`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
import inspect
import json
import math
import os
from pathlib import Path
import threading
from types import MappingProxyType
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# Default optimizer classification constants (matching legacy v0.2.1 baseline)
# ---------------------------------------------------------------------------

DEFAULT_MUON_ALLOWED_LEAVES: frozenset[str] = frozenset({
    "wq.weight",
    "wk.weight",
    "wv.weight",
    "wo.weight",
    "w_a1.weight",
    "w_a2.weight",
    "wg1.weight",
    "wg2.weight",
    "w_dkv.weight",
    "w_q_nope.weight",
    "w_uk.weight",
    "w_uv.weight",
    "w_q_rope.weight",
    "w_gate.weight",
    "w_s_gate.weight",
    "w_s_up.weight",
    "w_s_down.weight",
    "moe.w_gate",
    "moe.w_up",
    "moe.w_down",
})

DEFAULT_CTRL_EXACT_SEGMENTS: frozenset[str] = frozenset({
    "router",
    "infi_scorer",
    "w_beta",
    "dyn_pkm",
})

DEFAULT_CONV_SEGMENTS: frozenset[str] = frozenset({
    "q_conv",
    "k_conv",
    "v_conv",
})

DEFAULT_MEM_TABLE_NAMES: frozenset[str] = frozenset({
    "dyn_pkm.values.weight",
})

DEFAULT_EMBED_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "wte",
    "wpe",
)

DEFAULT_NODCY_LAST_SUBSTRINGS: tuple[str, ...] = (
    "bias",
    "conv",
)

OPTIM_GROUP_NAMES: tuple[str, ...] = (
    "muon_pc",
    "muon_core",
    "adamw_embed",
    "adamw_ctrl",
    "adamw_nodcy",
    "adamw_mem_table",
)


def _freeze_mapping(mapping: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return an immutable read-only view over a shallow copy of `mapping`."""
    if not mapping:
        return MappingProxyType({})
    return MappingProxyType(dict(mapping))


def _to_frozenset_str(items: Sequence[str] | frozenset[str] | set[str]) -> frozenset[str]:
    return frozenset(str(x) for x in items)


def _to_lower_frozenset_str(items: Sequence[str] | frozenset[str] | set[str]) -> frozenset[str]:
    return frozenset(str(x).lower() for x in items)


def _to_tuple_str(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(x) for x in items)


# ---------------------------------------------------------------------------
# 1. OptimPolicy: declarative 6-group optimizer policy (replaces hardcoded is_v4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OptimPolicy:
    """Declarative parameter-grouping & whitelist/blacklist contract for NorMuon + AdamW.

    Encodes the 6-group assignment contract (`adamw_mem_table`, `adamw_embed`,
    `adamw_nodcy`, `adamw_ctrl`, `muon_core`, `muon_pc`) plus hard whitelist and
    isolation assertions so new model generations never require branching inside
    optimizer code.
    """

    name: str = "default"
    muon_allowed_leaves: frozenset[str] = DEFAULT_MUON_ALLOWED_LEAVES
    ctrl_exact_segments: frozenset[str] = DEFAULT_CTRL_EXACT_SEGMENTS
    conv_segments: frozenset[str] = DEFAULT_CONV_SEGMENTS
    forbidden_muon_segments: frozenset[str] = frozenset()
    mem_table_names: frozenset[str] = DEFAULT_MEM_TABLE_NAMES
    embed_substrings: tuple[str, ...] = DEFAULT_EMBED_SUBSTRINGS
    nodcy_last_substrings: tuple[str, ...] = DEFAULT_NODCY_LAST_SUBSTRINGS
    nodcy_exact_segments: frozenset[str] = frozenset()
    core_prefixes: tuple[str, ...] = ("core.",)
    core_infixes: tuple[str, ...] = (".core.",)

    # LR scales & weight decays
    core_lr_scale: float = 0.5
    adamw_lr_scale: float = 0.125
    pkm_table_lr_scale: float = 5.0
    ctrl_weight_decay: float = 0.01
    embed_weight_decay: float = 0.0
    nodcy_weight_decay: float = 0.0
    mem_table_weight_decay: float = 0.0
    adamw_eps: float = 1e-8
    adamw_betas: tuple[float, float] = (0.9, 0.95)

    # Hard whitelist / isolation guards
    muon_allowed_ndims: tuple[int, ...] = (2, 3)
    enforce_muon_whitelist: bool = True
    strict_muon_isolation: bool = False

    # Optional architecture-specific predicate extensions: (param_name, param_obj) -> bool
    mem_table_predicate: Callable[[str, Any], bool] | None = None
    embed_predicate: Callable[[str, Any], bool] | None = None
    nodcy_predicate: Callable[[str, Any], bool] | None = None
    ctrl_predicate: Callable[[str, Any], bool] | None = None
    core_predicate: Callable[[str, Any], bool] | None = None
    muon_allow_predicate: Callable[[str, Any], bool] | None = None
    muon_forbid_predicate: Callable[[str, Any], bool] | None = None

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        if not clean_name:
            raise ValueError("OptimPolicy.name must be non-empty")
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "muon_allowed_leaves", _to_frozenset_str(self.muon_allowed_leaves))
        object.__setattr__(self, "ctrl_exact_segments", _to_lower_frozenset_str(self.ctrl_exact_segments))
        object.__setattr__(self, "conv_segments", _to_lower_frozenset_str(self.conv_segments))
        object.__setattr__(
            self,
            "forbidden_muon_segments",
            _to_lower_frozenset_str(self.forbidden_muon_segments),
        )
        object.__setattr__(self, "mem_table_names", _to_lower_frozenset_str(self.mem_table_names))
        object.__setattr__(self, "embed_substrings", tuple(str(s).lower() for s in self.embed_substrings))
        object.__setattr__(
            self,
            "nodcy_last_substrings",
            tuple(str(s).lower() for s in self.nodcy_last_substrings),
        )
        object.__setattr__(self, "nodcy_exact_segments", _to_lower_frozenset_str(self.nodcy_exact_segments))
        object.__setattr__(self, "core_prefixes", tuple(str(s).lower() for s in self.core_prefixes))
        object.__setattr__(self, "core_infixes", tuple(str(s).lower() for s in self.core_infixes))
        object.__setattr__(self, "muon_allowed_ndims", tuple(int(d) for d in self.muon_allowed_ndims))

        if len(self.adamw_betas) != 2:
            raise ValueError(f"adamw_betas must be a 2-tuple, got {self.adamw_betas!r}")
        b1, b2 = float(self.adamw_betas[0]), float(self.adamw_betas[1])
        if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
            raise ValueError(f"adamw_betas must be in [0, 1), got {(b1, b2)!r}")
        object.__setattr__(self, "adamw_betas", (b1, b2))

        for attr in ("core_lr_scale", "adamw_lr_scale", "pkm_table_lr_scale", "adamw_eps"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"OptimPolicy.{attr} must be finite and > 0, got {val!r}")
            object.__setattr__(self, attr, val)

        for attr in (
            "ctrl_weight_decay",
            "embed_weight_decay",
            "nodcy_weight_decay",
            "mem_table_weight_decay",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"OptimPolicy.{attr} must be finite and >= 0, got {val!r}")
            object.__setattr__(self, attr, val)

        object.__setattr__(self, "enforce_muon_whitelist", bool(self.enforce_muon_whitelist))
        object.__setattr__(self, "strict_muon_isolation", bool(self.strict_muon_isolation))

    @staticmethod
    def param_leaf_name(full_name: str) -> str:
        """Return the last two dot-separated segments (e.g. `'wq.weight'`, `'moe.w_gate'`)."""
        parts = full_name.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else parts[-1]

    def is_mem_table(self, name: str, param: Any = None) -> bool:
        if name.lower() in self.mem_table_names:
            return True
        if self.mem_table_predicate is not None:
            return bool(self.mem_table_predicate(name, param))
        return False

    def is_embed(
        self,
        name: str,
        param: Any = None,
        *,
        is_embedding_module: bool = False,
    ) -> bool:
        if is_embedding_module:
            return True
        low = name.lower()
        if any(sub in low for sub in self.embed_substrings):
            return True
        if self.embed_predicate is not None:
            return bool(self.embed_predicate(name, param))
        return False

    def is_nodcy(
        self,
        name: str,
        param: Any = None,
        *,
        is_norm_module: bool = False,
        is_conv_module: bool = False,
    ) -> bool:
        if is_norm_module or is_conv_module:
            return True
        if param is not None and hasattr(param, "ndim") and int(param.ndim) < 2:
            return True
        parts = name.lower().split(".")
        last = parts[-1]
        if last in self.conv_segments:
            return True
        if any(sub in last for sub in self.nodcy_last_substrings):
            return True
        if self.nodcy_exact_segments and any(seg in self.nodcy_exact_segments for seg in parts):
            return True
        if self.nodcy_predicate is not None:
            return bool(self.nodcy_predicate(name, param))
        return False

    def is_ctrl(self, name: str, param: Any = None) -> bool:
        parts = name.lower().split(".")
        if any(seg in self.ctrl_exact_segments for seg in parts):
            return True
        if self.ctrl_predicate is not None:
            return bool(self.ctrl_predicate(name, param))
        return False

    def is_core(self, name: str, param: Any = None) -> bool:
        low = name.lower()
        if any(low.startswith(pfx) for pfx in self.core_prefixes):
            return True
        if any(inf in low for inf in self.core_infixes):
            return True
        if self.core_predicate is not None:
            return bool(self.core_predicate(name, param))
        return False

    def is_muon_allowed(self, name: str, param: Any = None) -> bool:
        if param is not None and hasattr(param, "ndim"):
            if int(param.ndim) not in self.muon_allowed_ndims:
                return False
        if not self.enforce_muon_whitelist:
            return True
        if self.param_leaf_name(name) in self.muon_allowed_leaves:
            return True
        if self.muon_allow_predicate is not None:
            return bool(self.muon_allow_predicate(name, param))
        return False

    def is_muon_forbidden(
        self,
        name: str,
        param: Any = None,
        *,
        is_embedding_module: bool = False,
        is_norm_module: bool = False,
        is_conv_module: bool = False,
    ) -> bool:
        parts = name.lower().split(".")
        if self.forbidden_muon_segments and any(seg in self.forbidden_muon_segments for seg in parts):
            return True
        if self.strict_muon_isolation:
            if is_embedding_module or is_norm_module or is_conv_module:
                return True
            if param is not None and hasattr(param, "ndim") and int(param.ndim) not in self.muon_allowed_ndims:
                return True
            if any(seg in self.ctrl_exact_segments for seg in parts):
                return True
            if any(sub in parts[-1] for sub in self.nodcy_last_substrings):
                return True
        if self.muon_forbid_predicate is not None:
            return bool(self.muon_forbid_predicate(name, param))
        return False

    def classify_param(
        self,
        name: str,
        param: Any = None,
        *,
        is_embedding_module: bool = False,
        is_norm_module: bool = False,
        is_conv_module: bool = False,
    ) -> str:
        """Classify a single parameter into one of the 6 canonical NorMuon/AdamW groups.

        Precedence strictly mirrors `src/optim.py::build_optimizer`:
            0. `adamw_mem_table`
            1. `adamw_embed`
            2. `adamw_nodcy` (checked before `adamw_ctrl` so control biases/norms stay wd=0)
            3. `adamw_ctrl`
            4. `muon_core` vs `muon_pc`
        """
        if self.is_mem_table(name, param):
            return "adamw_mem_table"
        if self.is_embed(name, param, is_embedding_module=is_embedding_module):
            return "adamw_embed"
        if self.is_nodcy(name, param, is_norm_module=is_norm_module, is_conv_module=is_conv_module):
            return "adamw_nodcy"
        if self.is_ctrl(name, param):
            return "adamw_ctrl"
        if self.is_core(name, param):
            return "muon_core"
        return "muon_pc"

    def with_overrides(self, **kwargs: Any) -> OptimPolicy:
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# 2. ModelSpec: declarative architecture descriptor (CellTypeAdapter pattern)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """Flat declarative descriptor registering a model architecture into `MODEL_REGISTRY`."""

    name: str
    default_params: Mapping[str, Any] = field(default_factory=dict)
    derive_config_fn: Callable[..., dict[str, Any]] | None = None
    build_model_fn: Callable[..., Any] | None = None
    optim_policy: OptimPolicy = field(default_factory=OptimPolicy)

    # Optional lifecycle / telemetry / verification hooks
    param_ledger_fn: Callable[..., dict[str, int]] | None = None
    preflight_gates_fn: Callable[..., dict[str, Any]] | None = None
    extract_probes_fn: Callable[..., dict[str, Any]] | None = None
    health_probe_fn: Callable[..., Any] | None = None

    # Capability flags
    supports_multimodal: bool = False
    supports_kda_carry: bool = False
    supports_sleep: bool = False
    supports_dynamic_loop: bool = False
    supports_streaming: bool = False
    supports_pareto_beta: bool = False
    supports_fp8: bool = False

    # Metadata & config/checkpoint integration
    config_section: str | None = ""
    display_name: str = ""
    version_tag: str = ""
    description: str = ""
    checkpoint_defaults: Mapping[str, Any] = field(default_factory=dict)
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        if not clean_name:
            raise ValueError("ModelSpec.name must be non-empty")
        if not isinstance(self.optim_policy, OptimPolicy):
            raise TypeError(
                f"ModelSpec.optim_policy must be an OptimPolicy, got {type(self.optim_policy).__name__}"
            )
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "default_params", _freeze_mapping(self.default_params))
        object.__setattr__(self, "checkpoint_defaults", _freeze_mapping(self.checkpoint_defaults))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))
        object.__setattr__(self, "supports_multimodal", bool(self.supports_multimodal))
        object.__setattr__(self, "supports_kda_carry", bool(self.supports_kda_carry))
        object.__setattr__(self, "supports_sleep", bool(self.supports_sleep))
        object.__setattr__(self, "supports_dynamic_loop", bool(self.supports_dynamic_loop))
        object.__setattr__(self, "supports_streaming", bool(self.supports_streaming))
        object.__setattr__(self, "supports_pareto_beta", bool(self.supports_pareto_beta))
        object.__setattr__(self, "supports_fp8", bool(self.supports_fp8))
        if self.config_section is not None:
            object.__setattr__(self, "config_section", str(self.config_section).strip())

    @property
    def arch(self) -> str:
        """Canonical architecture key (alias of `name`)."""
        return self.name

    @property
    def resolved_config_section(self) -> str | None:
        """Sub-config key under `intent['model']` (or `None` for flat architectures like `'gpt'`)."""
        if self.config_section is None:
            return None
        return self.config_section if self.config_section else self.name

    @property
    def resolved_display_name(self) -> str:
        if self.display_name and self.display_name.strip():
            return self.display_name.strip()
        return self.name

    def with_overrides(self, **kwargs: Any) -> ModelSpec:
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# 3. ProbeSpec & ArmSpec: evaluation probes & controlled ablation arms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeSpec:
    """Declarative specification for a reusable evaluation probe in `PROBE_REGISTRY`."""

    name: str
    run_fn: Callable[..., dict[str, Any]] | None = None
    category: str = "general"
    display_name: str = ""
    description: str = ""
    requires_cuda: bool = False
    requires_multimodal: bool = False
    requires_long_books: bool = False
    requires_streaming: bool = False
    requires_kda_carry: bool = False
    requires_sleep: bool = False
    default_kwargs: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        if not clean_name:
            raise ValueError("ProbeSpec.name must be non-empty")
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "category", str(self.category).strip() or "general")
        object.__setattr__(self, "requires_cuda", bool(self.requires_cuda))
        object.__setattr__(self, "requires_multimodal", bool(self.requires_multimodal))
        object.__setattr__(self, "requires_long_books", bool(self.requires_long_books))
        object.__setattr__(self, "requires_streaming", bool(self.requires_streaming))
        object.__setattr__(self, "requires_kda_carry", bool(self.requires_kda_carry))
        object.__setattr__(self, "requires_sleep", bool(self.requires_sleep))
        object.__setattr__(self, "default_kwargs", _freeze_mapping(self.default_kwargs))
        object.__setattr__(self, "tags", _to_tuple_str(self.tags))

    @property
    def resolved_display_name(self) -> str:
        if self.display_name and self.display_name.strip():
            return self.display_name.strip()
        return self.name

    def with_overrides(self, **kwargs: Any) -> ProbeSpec:
        return replace(self, **kwargs)


@dataclass(frozen=True)
class ArmSpec:
    """Declarative specification for a controlled ablation arm."""

    name: str
    description: str = ""
    base_config: str | None = None
    arch: str | None = None
    model_overrides: Mapping[str, Any] = field(default_factory=dict)
    train_overrides: Mapping[str, Any] = field(default_factory=dict)
    data_overrides: Mapping[str, Any] = field(default_factory=dict)
    eval_overrides: Mapping[str, Any] = field(default_factory=dict)
    probe_suites: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clean_name = str(self.name).strip()
        if not clean_name:
            raise ValueError("ArmSpec.name must be non-empty")
        object.__setattr__(self, "name", clean_name)
        if self.base_config is not None:
            object.__setattr__(self, "base_config", str(self.base_config))
        if self.arch is not None:
            object.__setattr__(self, "arch", str(self.arch).strip() or None)
        object.__setattr__(self, "model_overrides", _freeze_mapping(self.model_overrides))
        object.__setattr__(self, "train_overrides", _freeze_mapping(self.train_overrides))
        object.__setattr__(self, "data_overrides", _freeze_mapping(self.data_overrides))
        object.__setattr__(self, "eval_overrides", _freeze_mapping(self.eval_overrides))
        object.__setattr__(self, "probe_suites", _to_tuple_str(self.probe_suites))
        object.__setattr__(self, "tags", _to_tuple_str(self.tags))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))

    def to_overrides_dict(self) -> dict[str, dict[str, Any]]:
        """Return mutable shallow copies of override sections for intent patching."""
        return {
            "model": dict(self.model_overrides),
            "train": dict(self.train_overrides),
            "data": dict(self.data_overrides),
            "eval": dict(self.eval_overrides),
        }

    def with_overrides(self, **kwargs: Any) -> ArmSpec:
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# 4. TrainHooks: explicit dependency injection container for `engine/trainer.py`
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainHooks:
    """Explicit dependency-injection container preserving legacy `src.train` monkeypatches.

    `src/train.py::run_training(...)` dynamically collects its own module globals
    (`PROJECT_ROOT`, `build_model`, `_build_model_for_cfg`, `take_eval_batches`,
    `reduce_sum_tensor`, `reduce_mean_tensor`, `_all_reduce_min_int64`) into a
    `TrainHooks` instance on every invocation and passes it to `engine.trainer`.
    """

    project_root: Path | None = None
    build_model_fn: Callable[..., Any] | None = None
    build_model_for_cfg_fn: Callable[..., Any] | None = None
    take_eval_batches_fn: Callable[..., Any] | None = None
    reduce_sum_fn: Callable[..., Any] | None = None
    reduce_mean_fn: Callable[..., Any] | None = None
    all_reduce_min_int64_fn: Callable[..., int] | None = None
    build_optimizer_fn: Callable[..., Any] | None = None
    build_data_bundle_fn: Callable[..., Any] | None = None
    on_step_end_fn: Callable[..., None] | None = None
    on_eval_fn: Callable[..., dict[str, Any] | None] | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.project_root is not None and not isinstance(self.project_root, Path):
            object.__setattr__(self, "project_root", Path(self.project_root))
        object.__setattr__(self, "extra", _freeze_mapping(self.extra))

    def resolve(self, field_name: str, default: Any) -> Any:
        """Return the injected hook if set (not `None`), otherwise `default`."""
        val = getattr(self, field_name)
        return default if val is None else val

    def with_overrides(self, **kwargs: Any) -> TrainHooks:
        return replace(self, **kwargs)


# ---------------------------------------------------------------------------
# 5. Compatibility validation
# ---------------------------------------------------------------------------

def validate_compatibility(
    model: ModelSpec,
    probe: ProbeSpec,
    *,
    cuda_available: bool | None = None,
    has_long_books: bool | None = None,
) -> None:
    """Validate structural capability compatibility between a `ModelSpec` and a `ProbeSpec`.

    Raises:
        ValueError: With explicit diagnostic reasons if any contract requirement fails.
    """
    errors: list[str] = []

    if probe.requires_multimodal and not model.supports_multimodal:
        errors.append(
            f"probe requires multimodal inputs but model {model.name!r} has supports_multimodal=False"
        )
    if probe.requires_streaming and not model.supports_streaming:
        errors.append(
            f"probe requires streaming prefill/step_decode but model {model.name!r} has supports_streaming=False"
        )
    if probe.requires_kda_carry and not model.supports_kda_carry:
        errors.append(
            f"probe requires kda_carry_state but model {model.name!r} has supports_kda_carry=False"
        )
    if probe.requires_sleep and not model.supports_sleep:
        errors.append(
            f"probe requires sleep dual-wing support but model {model.name!r} has supports_sleep=False"
        )
    if cuda_available is False and probe.requires_cuda:
        errors.append("probe requires CUDA but cuda_available=False")
    if has_long_books is False and probe.requires_long_books:
        errors.append("probe requires long-book corpus but has_long_books=False")

    if errors:
        joined = "; ".join(errors)
        raise ValueError(
            f"Incompatible model={model.name!r} and probe={probe.name!r}: {joined}"
        )


# ---------------------------------------------------------------------------
# 6. Signature-reflective forwarding & zero-torch atomic I/O helpers
# ---------------------------------------------------------------------------

def call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke `fn`, forwarding only keyword parameters accepted by its signature.

    If `fn` accepts `**kwargs` (`VAR_KEYWORD`), all keyword arguments are forwarded.
    Positional-only parameters are never passed by keyword.
    """
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    allowed_kinds = (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )
    filtered = {
        k: v
        for k, v in kwargs.items()
        if k in params and params[k].kind in allowed_kinds
    }
    return fn(*args, **filtered)


def json_sanitize(obj: Any) -> Any:
    """Recursively convert tensors, arrays, dataclasses, Mappings, Paths, and non-finite floats into JSON-safe primitives.

    Duck-types PyTorch tensors (`detach().cpu().tolist()`) and NumPy arrays/scalars
    (`tolist()` / `item()`) without importing `torch` or `numpy`.
    """
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Enum):
        return json_sanitize(obj.value)
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    if hasattr(obj, "detach") and callable(obj.detach):
        return json_sanitize(obj.detach().cpu().tolist())
    if isinstance(obj, Mapping):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        sanitized = [json_sanitize(x) for x in obj]
        try:
            return sorted(sanitized)
        except TypeError:
            return sorted(sanitized, key=repr)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: json_sanitize(getattr(obj, f.name)) for f in fields(obj)}
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return json_sanitize(obj.tolist())
    if hasattr(obj, "item") and callable(obj.item):
        return json_sanitize(obj.item())
    return str(obj)


def _tmp_sibling(path: Path) -> Path:
    return path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"


def atomic_write_text(path: Path | str, text: str) -> None:
    """Atomically write UTF-8 text (without BOM, LF newlines) via a same-directory temporary file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = _tmp_sibling(dst)
    try:
        with tmp_p.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_p, dst)
    except Exception:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = False,
) -> None:
    """Atomically write a strictly valid, NaN-free JSON document with UTF-8 encoding."""
    sanitized = json_sanitize(payload)
    text = json.dumps(
        sanitized,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=sort_keys,
    )
    atomic_write_text(path, text + "\n")


__all__ = [
    "ArmSpec",
    "DEFAULT_CONV_SEGMENTS",
    "DEFAULT_CTRL_EXACT_SEGMENTS",
    "DEFAULT_EMBED_SUBSTRINGS",
    "DEFAULT_MEM_TABLE_NAMES",
    "DEFAULT_MUON_ALLOWED_LEAVES",
    "DEFAULT_NODCY_LAST_SUBSTRINGS",
    "ModelSpec",
    "OPTIM_GROUP_NAMES",
    "OptimPolicy",
    "ProbeSpec",
    "TrainHooks",
    "atomic_write_json",
    "atomic_write_text",
    "call_with_supported_kwargs",
    "json_sanitize",
    "validate_compatibility",
]
