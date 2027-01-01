"""Declarative OptimPolicy-driven parameter grouping, hard whitelist/isolation guards, and ledger.

Replaces architecture-hardcoded ``is_v3 / is_v4`` branching inside ``build_optimizer``
with ``OptimPolicy`` (from ``src.loop_omni.spec``) while guaranteeing 100% zero-drift
compatibility across ``gpt``, ``loop_omni`` (v0.2.x), ``loop_omni_v3``, ``loop_omni_v4``,
and future architectures such as ``loop_omni_v5`` via custom ``OptimPolicy`` descriptors.
"""
from __future__ import annotations

import importlib
import sys
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from ..spec import (
    DEFAULT_CONV_SEGMENTS,
    DEFAULT_CTRL_EXACT_SEGMENTS,
    DEFAULT_MUON_ALLOWED_LEAVES,
    OPTIM_GROUP_NAMES,
    OptimPolicy,
)
from .normuon import NorMuon

if TYPE_CHECKING:
    from src.config import TrainConfig


# ---------------------------------------------------------------------------
# Canonical whitelist / blacklist constants (zero-drift with legacy src/optim.py)
# ---------------------------------------------------------------------------

# NorMuon 强制白名单叶子名（按参数全名末两段匹配，如 "wq.weight" / "moe.w_gate"）
MUON_ALLOWED_LEAVES: frozenset[str] = DEFAULT_MUON_ALLOWED_LEAVES

_CTRL_EXACT_SEGMENTS: frozenset[str] = DEFAULT_CTRL_EXACT_SEGMENTS
_CONV_SEGMENTS: frozenset[str] = DEFAULT_CONV_SEGMENTS

# Loop-Omni v0.3.0 兼容扩展白/黑名单（严格隔离，绝不影响 v0.2.1 现有五/六组硬断言）
V3_MUON_ALLOWED_LEAVES: frozenset[str] = MUON_ALLOWED_LEAVES | frozenset({
    "w_raw_mqa.weight",
    "g_raw.weight",
    "attn.q_raw_proj",
    "proj.weight",
})
_V3_CTRL_EXACT_SEGMENTS: frozenset[str] = _CTRL_EXACT_SEGMENTS | frozenset({
    "w_beta_e", "w_beta_w", "w_b", "w_eta0", "w_eta1", "w_w", "w_core", "w_loop",
})

# Loop-Omni v0.4.0 兼容扩展白/黑名单（严格隔离，绝不影响 v0.2.1 / v0.3.0 现有硬断言）
# 说明：sleep_prelude / sleep_coda 2D Transformer 矩阵按既有 MUON_ALLOWED_LEAVES 进 muon_pc；
# 5 个睡眠教师控制头（含零初始化 sleep_w_teach，防 NorMuon 首步正交跳变）一律入 adamw_ctrl / adamw_nodcy。
V4_MUON_ALLOWED_LEAVES: frozenset[str] = V3_MUON_ALLOWED_LEAVES
_V4_CTRL_EXACT_SEGMENTS: frozenset[str] = _V3_CTRL_EXACT_SEGMENTS | frozenset({
    "w_beta",
    "w_fetch",
    "w_page_k",
    "sleep_w_teach",
    "sleep_w_obs",
    "sleep_w_distill",
    "sleep_w_plast",
    "sleep_w_decay",
    "coord_mlp",
})
_V4_FORBIDDEN_MUON_SEGMENTS: frozenset[str] = frozenset({
    "raw_w_beta_loop",
    "raw_alpha_loop",
    "raw_w_beta_slot",
    "raw_w_beta_page",
    "raw_w_beta_bw",
    "b_loop",
    "b_ctrl_loop",
    "b_slot",
    "b_page",
    "b_fetch",
    "w_ent",
    "w_page_m",
    "w_page_cos",
    "w_loop_meta",
    "sink_sigma",
    "ssmax_gamma",
    "theta_raw",
    "beta0",
    "beta1",
})


# ---------------------------------------------------------------------------
# Built-in declarative OptimPolicy presets & registry
# ---------------------------------------------------------------------------

DEFAULT_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="default",
    muon_allowed_leaves=MUON_ALLOWED_LEAVES,
    ctrl_exact_segments=_CTRL_EXACT_SEGMENTS,
    conv_segments=_CONV_SEGMENTS,
    enforce_muon_whitelist=True,
    strict_muon_isolation=False,
)

GPT_OPTIM_POLICY: OptimPolicy = DEFAULT_OPTIM_POLICY.with_overrides(name="gpt")

LOOP_OMNI_V2_OPTIM_POLICY: OptimPolicy = DEFAULT_OPTIM_POLICY.with_overrides(name="loop_omni")

LOOP_OMNI_V3_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="loop_omni_v3",
    muon_allowed_leaves=V3_MUON_ALLOWED_LEAVES,
    ctrl_exact_segments=_V3_CTRL_EXACT_SEGMENTS,
    conv_segments=_CONV_SEGMENTS,
    enforce_muon_whitelist=True,
    strict_muon_isolation=False,
)

LOOP_OMNI_V4_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="loop_omni_v4",
    muon_allowed_leaves=V4_MUON_ALLOWED_LEAVES,
    ctrl_exact_segments=_V4_CTRL_EXACT_SEGMENTS,
    conv_segments=_CONV_SEGMENTS,
    forbidden_muon_segments=_V4_FORBIDDEN_MUON_SEGMENTS,
    enforce_muon_whitelist=True,
    strict_muon_isolation=True,
)

_BUILTIN_POLICY_MAP: dict[str, OptimPolicy] = {
    "default": DEFAULT_OPTIM_POLICY,
    "gpt": GPT_OPTIM_POLICY,
    "loop_omni": LOOP_OMNI_V2_OPTIM_POLICY,
    "loop_omni_v2": LOOP_OMNI_V2_OPTIM_POLICY,
    "loop_omni_v3": LOOP_OMNI_V3_OPTIM_POLICY,
    "loop_omni_v4": LOOP_OMNI_V4_OPTIM_POLICY,
}

BUILTIN_OPTIM_POLICIES: MappingProxyType[str, OptimPolicy] = MappingProxyType(_BUILTIN_POLICY_MAP)
_OPTIM_POLICY_REGISTRY: dict[str, OptimPolicy] = dict(_BUILTIN_POLICY_MAP)

_MODEL_CFG_OVERRIDE_ATTRS: tuple[str, ...] = (
    "core_lr_scale",
    "adamw_lr_scale",
    "pkm_table_lr_scale",
    "adamw_eps",
)


def register_optim_policy(arch: str, policy: OptimPolicy) -> OptimPolicy:
    """Register (or replace) a named architecture ``OptimPolicy`` for automatic resolution."""
    key = str(arch).strip().lower()
    if not key:
        raise ValueError("arch name must be non-empty")
    if not isinstance(policy, OptimPolicy):
        raise TypeError(f"policy must be an OptimPolicy, got {type(policy).__name__}")
    _OPTIM_POLICY_REGISTRY[key] = policy
    return policy


def get_optim_policy(arch: str) -> OptimPolicy | None:
    """Look up a registered ``OptimPolicy`` by architecture key (case-insensitive)."""
    key = str(arch).strip().lower()
    return _OPTIM_POLICY_REGISTRY.get(key)


def _lookup_model_registry_policy(arch: str) -> OptimPolicy | None:
    """Lazily query ``src.loop_omni.models`` for a registered ``ModelSpec.optim_policy``."""
    models_mod = sys.modules.get("src.loop_omni.models")
    if models_mod is None:
        try:
            models_mod = importlib.import_module("src.loop_omni.models")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("src.loop_omni.models"):
                return None
            raise
    get_spec = getattr(models_mod, "get_model_spec", None)
    if callable(get_spec):
        try:
            spec = get_spec(arch)
        except KeyError:
            spec = None
        if spec is not None and isinstance(getattr(spec, "optim_policy", None), OptimPolicy):
            return spec.optim_policy
    registry = getattr(models_mod, "MODEL_REGISTRY", None)
    if isinstance(registry, dict):
        spec = registry.get(arch)
        if spec is not None and isinstance(getattr(spec, "optim_policy", None), OptimPolicy):
            return spec.optim_policy
    return None


def _apply_model_cfg_overrides(policy: OptimPolicy, m_cfg: Any) -> OptimPolicy:
    if m_cfg is None:
        return policy
    overrides: dict[str, Any] = {}
    for attr in _MODEL_CFG_OVERRIDE_ATTRS:
        val = getattr(m_cfg, attr, None)
        if val is not None:
            overrides[attr] = float(val)
    return policy.with_overrides(**overrides) if overrides else policy


def resolve_optim_policy(
    model: nn.Module,
    cfg: Any = None,
    *,
    policy: OptimPolicy | None = None,
    apply_model_cfg_overrides: bool = True,
) -> OptimPolicy:
    """Resolve the active ``OptimPolicy`` for ``model`` without hardcoded branching in callers.

    Resolution priority:
        1. Explicit ``policy`` argument (returned verbatim without mutating hyperparams).
        2. Dynamic instance hook ``model.get_optim_policy()`` returning an ``OptimPolicy``.
        3. Explicit instance attribute ``model.optim_policy`` of type ``OptimPolicy``.
        4. Static architecture policy (``model.model_spec.optim_policy`` -> legacy v4/v3 flags ->
           ``_OPTIM_POLICY_REGISTRY[arch]`` -> ``MODEL_REGISTRY[arch].optim_policy`` ->
           ``DEFAULT_OPTIM_POLICY``), optionally overlaid with ``model.cfg`` scale/eps overrides.
    """
    del cfg  # reserved for future train-cfg policy hooks
    if policy is not None:
        if not isinstance(policy, OptimPolicy):
            raise TypeError(f"policy must be an OptimPolicy, got {type(policy).__name__}")
        return policy

    getter = getattr(model, "get_optim_policy", None)
    if callable(getter):
        got = getter()
        if isinstance(got, OptimPolicy):
            return got

    attached = getattr(model, "optim_policy", None)
    if isinstance(attached, OptimPolicy):
        return attached

    m_cfg = getattr(model, "cfg", None)
    arch_raw = getattr(m_cfg, "arch", None) if m_cfg is not None else getattr(model, "arch", None)
    arch = str(arch_raw).strip().lower() if isinstance(arch_raw, str) and arch_raw.strip() else None

    base: OptimPolicy | None = None
    mspec = getattr(model, "model_spec", None)
    if mspec is not None and isinstance(getattr(mspec, "optim_policy", None), OptimPolicy):
        base = mspec.optim_policy

    if base is None:
        is_v4 = bool(getattr(model, "_is_loop_omni_v4", False) or arch == "loop_omni_v4")
        is_v3 = (not is_v4) and bool(getattr(model, "_is_loop_omni_v3", False) or arch == "loop_omni_v3")
        if is_v4:
            base = LOOP_OMNI_V4_OPTIM_POLICY
        elif is_v3:
            base = LOOP_OMNI_V3_OPTIM_POLICY
        elif arch is not None:
            base = _OPTIM_POLICY_REGISTRY.get(arch)
            if base is None:
                base = _lookup_model_registry_policy(arch)
        if base is None:
            base = DEFAULT_OPTIM_POLICY

    if apply_model_cfg_overrides:
        return _apply_model_cfg_overrides(base, m_cfg)
    return base


# ---------------------------------------------------------------------------
# Module inspection & generic 6-group parameter classifier
# ---------------------------------------------------------------------------

def _param_leaf_name(full_name: str) -> str:
    return OptimPolicy.param_leaf_name(full_name)


def _is_norm_module(m: nn.Module) -> bool:
    if isinstance(m, nn.LayerNorm):
        return True
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(m, rms_cls):
        return True
    cname = type(m).__name__.lower()
    return "rmsnorm" in cname or "layernorm" in cname


def _collect_module_param_ids(model: nn.Module) -> tuple[set[int], set[int], set[int]]:
    """Collect parameter ids owned directly by Embedding, Norm, and Conv modules."""
    embed_param_ids: set[int] = set()
    norm_param_ids: set[int] = set()
    conv_param_ids: set[int] = set()
    for m in model.modules():
        if isinstance(m, nn.Embedding):
            for p in m.parameters(recurse=False):
                embed_param_ids.add(id(p))
        if _is_norm_module(m):
            for p in m.parameters(recurse=False):
                norm_param_ids.add(id(p))
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            for p in m.parameters(recurse=False):
                conv_param_ids.add(id(p))
    return embed_param_ids, norm_param_ids, conv_param_ids


def group_model_parameters(
    model: nn.Module,
    policy: OptimPolicy,
) -> dict[str, list[nn.Parameter]]:
    """Classify trainable parameters into the 6 canonical NorMuon/AdamW groups using ``policy``.

    Enforces both the NorMuon whitelist hard assertion (``policy.is_muon_allowed``) and the
    isolation guard (``policy.is_muon_forbidden``) on every parameter assigned to
    ``muon_pc`` or ``muon_core``.
    """
    embed_param_ids, norm_param_ids, conv_param_ids = _collect_module_param_ids(model)

    groups: dict[str, list[nn.Parameter]] = {gname: [] for gname in OPTIM_GROUP_NAMES}
    muon_assigned: list[tuple[str, nn.Parameter]] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        gname = policy.classify_param(
            name,
            p,
            is_embedding_module=(pid in embed_param_ids),
            is_norm_module=(pid in norm_param_ids),
            is_conv_module=(pid in conv_param_ids),
        )
        groups[gname].append(p)
        if gname in ("muon_pc", "muon_core"):
            muon_assigned.append((name, p))

    # §5.2.1 NorMuon 强制白名单硬断言（彻底杜绝控制参数漏入 NorMuon）
    disallowed = [
        f"{n} (ndim={p.ndim}, leaf={_param_leaf_name(n)})"
        for n, p in muon_assigned
        if not policy.is_muon_allowed(n, p)
    ]
    if disallowed:
        raise ValueError(
            "NorMuon 白名单硬断言失败：以下参数不在 MUON_ALLOWED_LEAVES 允许集合或维度非法："
            + ", ".join(disallowed)
        )

    # 策略隔离硬断言（覆盖 v0.4.0 及所有声明 strict_muon_isolation / forbidden_muon_segments 的策略）
    leaked = [
        f"{n} (ndim={p.ndim})"
        for n, p in muon_assigned
        if policy.is_muon_forbidden(
            n,
            p,
            is_embedding_module=(id(p) in embed_param_ids),
            is_norm_module=(id(p) in norm_param_ids),
            is_conv_module=(id(p) in conv_param_ids),
        )
    ]
    if leaked:
        raise ValueError(
            f"[{policy.name}] NorMuon 隔离硬断言失败：以下控制/偏置/归一/卷积参数禁止进入 NorMuon："
            + ", ".join(leaked)
        )

    return groups


# ---------------------------------------------------------------------------
# Optimizer builder & ledger reporting
# ---------------------------------------------------------------------------

def build_optimizer(
    model: torch.nn.Module,
    cfg: TrainConfig,
    *,
    policy: OptimPolicy | None = None,
) -> torch.optim.Optimizer:
    """按配置与 OptimPolicy 装配 AdamW（默认）或六组白名单 NorMuon + C-AdamW 优化器。"""
    opt_kind = getattr(cfg, "optimizer", "adamw")

    if opt_kind == "adamw":
        resolved_policy = resolve_optim_policy(
            model, cfg, policy=policy, apply_model_cfg_overrides=False
        )
        embed_param_ids = {
            id(p)
            for m in model.modules()
            if isinstance(m, torch.nn.Embedding)
            for p in m.parameters(recurse=False)
        }
        groups: dict[str, list[nn.Parameter]] = {"matrix": [], "embed": [], "scalar": []}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if resolved_policy.is_embed(name, p, is_embedding_module=(id(p) in embed_param_ids)):
                groups["embed"].append(p)
            elif p.ndim >= 2:
                groups["matrix"].append(p)
            else:
                groups["scalar"].append(p)

        param_groups = [
            {
                "params": groups["matrix"],
                "lr": cfg.lr,
                "base_lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
            },
            {
                "params": groups["embed"],
                "lr": cfg.lr,
                "base_lr": cfg.lr,
                "weight_decay": resolved_policy.embed_weight_decay,
            },
            {
                "params": groups["scalar"],
                "lr": cfg.lr,
                "base_lr": cfg.lr,
                "weight_decay": resolved_policy.nodcy_weight_decay,
            },
        ]
        return torch.optim.AdamW(
            param_groups,
            betas=resolved_policy.adamw_betas,
            eps=resolved_policy.adamw_eps,
        )

    if opt_kind != "normuon":
        raise ValueError(f"不支持的 optimizer={opt_kind!r}（仅支持 'adamw' 或 'normuon'）")

    resolved_policy = resolve_optim_policy(
        model, cfg, policy=policy, apply_model_cfg_overrides=True
    )
    grouped = group_model_parameters(model, resolved_policy)

    core_scale = resolved_policy.core_lr_scale
    adamw_lr_scale = resolved_policy.adamw_lr_scale
    pkm_table_lr_scale = resolved_policy.pkm_table_lr_scale
    adamw_eps = resolved_policy.adamw_eps
    adamw_betas = resolved_policy.adamw_betas

    adamw_lr = cfg.lr * adamw_lr_scale
    param_groups = [
        {
            "name": "muon_pc",
            "params": grouped["muon_pc"],
            "lr": cfg.lr,
            "base_lr": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "muon_core",
            "params": grouped["muon_core"],
            "lr": cfg.lr * core_scale,
            "base_lr": cfg.lr * core_scale,
            "weight_decay": cfg.weight_decay,
            "kind": "muon",
        },
        {
            "name": "adamw_embed",
            "params": grouped["adamw_embed"],
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": resolved_policy.embed_weight_decay,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_ctrl",
            "params": grouped["adamw_ctrl"],
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": resolved_policy.ctrl_weight_decay,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
        {
            "name": "adamw_nodcy",
            "params": grouped["adamw_nodcy"],
            "lr": adamw_lr,
            "base_lr": adamw_lr,
            "weight_decay": resolved_policy.nodcy_weight_decay,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        },
    ]
    if grouped["adamw_mem_table"]:
        mem_table_lr = adamw_lr * pkm_table_lr_scale
        param_groups.append({
            "name": "adamw_mem_table",
            "params": grouped["adamw_mem_table"],
            "lr": mem_table_lr,
            "base_lr": mem_table_lr,
            "weight_decay": resolved_policy.mem_table_weight_decay,
            "adamw_eps": adamw_eps,
            "kind": "adamw",
        })
    return NorMuon(
        param_groups,
        lr=cfg.lr,
        adamw_betas=adamw_betas,
        adamw_eps=adamw_eps,
        weight_decay=cfg.weight_decay,
    )


def optimizer_group_ledger(optimizer: torch.optim.Optimizer) -> list[dict[str, Any]]:
    """返回各参数组的张量数、参数量、学习率、衰减与优化器类型清账。"""
    rows: list[dict[str, Any]] = []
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


__all__ = [
    "BUILTIN_OPTIM_POLICIES",
    "DEFAULT_OPTIM_POLICY",
    "GPT_OPTIM_POLICY",
    "LOOP_OMNI_V2_OPTIM_POLICY",
    "LOOP_OMNI_V3_OPTIM_POLICY",
    "LOOP_OMNI_V4_OPTIM_POLICY",
    "MUON_ALLOWED_LEAVES",
    "V3_MUON_ALLOWED_LEAVES",
    "V4_MUON_ALLOWED_LEAVES",
    "_CONV_SEGMENTS",
    "_CTRL_EXACT_SEGMENTS",
    "_V3_CTRL_EXACT_SEGMENTS",
    "_V4_CTRL_EXACT_SEGMENTS",
    "_V4_FORBIDDEN_MUON_SEGMENTS",
    "_is_norm_module",
    "_param_leaf_name",
    "build_optimizer",
    "format_optimizer_ledger",
    "get_optim_policy",
    "group_model_parameters",
    "optimizer_group_ledger",
    "register_optim_policy",
    "resolve_optim_policy",
]
