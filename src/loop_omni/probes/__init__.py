# -*- coding: utf-8 -*-
"""Loop-Omni 8 大统一评测探针与推理基准库（PEP 562 惰性导出 + ``PROBE_REGISTRY``）。

顶层严格零 ``torch`` / NVRTC 提前加载：
- 仅导入标准库与 ``src.loop_omni.spec``；
- 所有内置探针通过惰性解析器注册进 ``PROBE_REGISTRY``；
- ``run_probe_suite(model, cfg, bundle, suites=..., **kwargs)`` 通过
  ``src.loop_omni.spec.call_with_supported_kwargs`` 安全透传参数，一次做齐供
  v0.4.0 云消融与 v0.5.0 4 臂证伪零样板复用。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import inspect
from typing import Any, Callable

from ..spec import (
    ModelSpec,
    ProbeSpec,
    call_with_supported_kwargs,
    validate_compatibility,
)


def _make_lazy_probe_runner(mod_name: str, fn_name: str) -> Callable[..., dict[str, Any]]:
    """构造零提前导入的惰性探针执行器（首次调用时按需导入并经 ``call_with_supported_kwargs`` 安全透传）。"""

    def _lazy_runner(*args: Any, **kwargs: Any) -> dict[str, Any]:
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, fn_name)
        return _invoke_probe_callable(fn, *args, **kwargs)

    _lazy_runner.__name__ = fn_name
    _lazy_runner.__qualname__ = f"{mod_name}.{fn_name}"
    _lazy_runner._lazy_target = (mod_name, fn_name)  # type: ignore[attr-defined]
    return _lazy_runner


def _invoke_probe_callable(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """安全调用任意探针函数：优先反射透传支持的关键字参数，并兼容仅位置首参签名。"""
    if args:
        return call_with_supported_kwargs(fn, *args, **kwargs)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    params = list(sig.parameters.values())
    if params and params[0].kind == inspect.Parameter.POSITIONAL_ONLY and params[0].name in kwargs:
        first_name = params[0].name
        first_val = kwargs[first_name]
        rest = {k: v for k, v in kwargs.items() if k != first_name}
        return call_with_supported_kwargs(fn, first_val, **rest)
    return call_with_supported_kwargs(fn, **kwargs)


PROBE_REGISTRY: dict[str, ProbeSpec] = {}


def register_probe(
    spec_or_name: ProbeSpec | str,
    run_fn: Callable[..., dict[str, Any]] | None = None,
    *,
    overwrite: bool = False,
    **spec_kwargs: Any,
) -> ProbeSpec:
    """向 ``PROBE_REGISTRY`` 注册评测探针（支持传 ``ProbeSpec`` 实例或 ``(name, run_fn, **kwargs)``）。"""
    if isinstance(spec_or_name, ProbeSpec):
        spec = spec_or_name
        if run_fn is not None or spec_kwargs:
            overrides = dict(spec_kwargs)
            if run_fn is not None:
                overrides["run_fn"] = run_fn
            spec = spec.with_overrides(**overrides)
    else:
        spec = ProbeSpec(name=str(spec_or_name), run_fn=run_fn, **spec_kwargs)

    if spec.name in PROBE_REGISTRY and not overwrite:
        raise ValueError(f"探针 {spec.name!r} 已注册（如需覆盖请传 overwrite=True）")
    PROBE_REGISTRY[spec.name] = spec
    return spec


def unregister_probe(name: str) -> ProbeSpec | None:
    """从 ``PROBE_REGISTRY`` 移除指定名称探针（不存在返回 ``None``）。"""
    return PROBE_REGISTRY.pop(str(name), None)


def get_probe(name: str) -> ProbeSpec:
    """按名称查询已注册的 ``ProbeSpec``（未注册时抛出清晰 ``KeyError``）。"""
    key = str(name)
    if key not in PROBE_REGISTRY:
        avail = ", ".join(sorted(PROBE_REGISTRY))
        raise KeyError(f"未注册的探针 {key!r}；可用探针: [{avail}]")
    return PROBE_REGISTRY[key]


def list_probes(category: str | None = None) -> list[str]:
    """列出已注册探针名（可按 ``category`` 过滤）。"""
    if category is None:
        return sorted(PROBE_REGISTRY)
    cat = str(category).strip()
    return sorted(k for k, v in PROBE_REGISTRY.items() if v.category == cat)


# ---------------------------------------------------------------------------
# 注册 8 大核心探针家族（全部惰性绑定，零顶层 torch 导入）
# ---------------------------------------------------------------------------

def _register_builtin_probes() -> None:
    builtins: tuple[ProbeSpec, ...] = (
        ProbeSpec(
            name="val_bpb",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.val_bpb", "run_val_bpb_probe"),
            category="bpb",
            display_name="Val BPB (Full / Body / Rare)",
            description="字节加权验证集 BPB（含 body_start_idx 切分与长尾 rare_val_bpb）",
            tags=("core", "v040", "v050"),
        ),
        ProbeSpec(
            name="rare_val_bpb",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.val_bpb", "run_rare_val_bpb_probe"),
            category="bpb",
            display_name="Rare Token Val BPB",
            description="按词频尾部 / 高 rank token 掩码评估长尾建模精度",
            tags=("bpb", "longtail", "v050"),
        ),
        ProbeSpec(
            name="mm_bpb",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.val_bpb", "run_mm_bpb_probe"),
            category="multimodal",
            display_name="Multimodal Val BPB",
            description="多模态验证集 BPB（严格跳过 targets == -100 视听占位槽）",
            requires_multimodal=True,
            tags=("multimodal", "v040", "v050"),
        ),
        ProbeSpec(
            name="copy",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.copy_niah", "run_copy_probe"),
            category="memory",
            display_name="4-Phase Copy (real32 / gap24 / gap120)",
            description="严格 4 相位均衡复制探针，杜绝固定 4 词网格偏置",
            tags=("core", "memory", "v040", "v050"),
        ),
        ProbeSpec(
            name="niah_2hop",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.copy_niah", "run_niah_2hop_probe"),
            category="memory",
            display_name="3-Shot 2-Hop NIAH (A->B->C) + R=1->4 Sweep",
            description="T=1024、全锚点间距 > W_local=64 的 3-shot 2-hop NIAH 及深度增益扫描",
            tags=("core", "reasoning", "v050"),
        ),
        ProbeSpec(
            name="niah_1hop",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.copy_niah", "run_niah_1hop_probe"),
            category="memory",
            display_name="3-Shot 1-Hop NIAH (A->B)",
            description="长距单跳针检索探针",
            tags=("memory", "niah"),
        ),
        ProbeSpec(
            name="long_books",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.longbook", "run_singlepass_long_books_probe"),
            category="long_context",
            display_name="Single-Pass Long Books (4k/16k/32k/64k)",
            description="未见长书单通分桶 bpb 评测（4k/16k/32k/64k）",
            requires_long_books=True,
            tags=("long_context", "v040"),
        ),
        ProbeSpec(
            name="longbook_carry",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.longbook", "run_longbook_carry_probe"),
            category="long_context",
            display_name="Long-Book KDA Carry Gain",
            description="连续长书段 reset_state vs kda_carry_state 对照增益",
            requires_kda_carry=True,
            tags=("long_context", "memory", "v040", "v050"),
        ),
        ProbeSpec(
            name="l2_diagnostics",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.memory_l2", "run_l2_diagnostics_probe"),
            category="memory_l2",
            display_name="L2 GaussMax/AABB Diagnostics",
            description="L2 章页检索 recall@4/8、tightness_gap、active_heads 与 aps",
            tags=("memory_l2", "v040"),
        ),
        ProbeSpec(
            name="kda_profile",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.memory_l2", "run_kda_profile_probe"),
            category="memory_l2",
            display_name="KDA+ Half-Life Profile",
            description="各层 KDA+ 遗忘半衰期分位数与写门活跃度画像",
            tags=("memory_l2", "v040", "v050"),
        ),
        ProbeSpec(
            name="pareto_4d",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.pareto_and_mm", "run_pareto_4d_probe"),
            category="pareto",
            display_name="4D Pareto Budget Sweep",
            description="四维正交预算（beta_compute/cold/hot/bw）单调性扫描",
            tags=("pareto", "v040"),
        ),
        ProbeSpec(
            name="mm_r0",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.pareto_and_mm", "run_mm_r0_probe"),
            category="multimodal",
            display_name="Multimodal R=0 & Dynamic K/M Probe",
            description="分模态 r0_frac / core_active_rate / loop_depth_mean 及 v5 动态 K/M 与 V/A->Text 边界活跃率",
            requires_multimodal=True,
            tags=("multimodal", "v040", "v050"),
        ),
        ProbeSpec(
            name="health",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.health", "run_health_probe"),
            category="health",
            display_name="Adaptive Health Verdict",
            description="统一 HealthVerdict 自适应健康判定与 DDP 归约",
            tags=("health", "v040", "v050"),
        ),
        ProbeSpec(
            name="b1_bench",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.b1_bench", "run_b1_bench_probe"),
            category="benchmark",
            display_name="Batch=1 Streaming Bench",
            description="prefill=512, decode=128 实测 TTFT / tok/s / 峰值 VRAM / 估算活跃权重读 MB/tok",
            requires_streaming=True,
            tags=("benchmark", "v040", "v050"),
        ),
        ProbeSpec(
            name="idle_speed",
            run_fn=_make_lazy_probe_runner("src.loop_omni.probes.b1_bench", "run_idle_speed_probe"),
            category="benchmark",
            display_name="Idle Step Speed Bench",
            description="空载步速基准（ms/step 分位数、tok/s 与相对 B0 折算比）",
            tags=("benchmark", "v040"),
        ),
    )
    for sp in builtins:
        PROBE_REGISTRY[sp.name] = sp


_register_builtin_probes()


def run_probe_suite(
    model: Any,
    cfg: Any = None,
    bundle: Any = None,
    suites: Sequence[str] | str | None = None,
    *,
    suite_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    model_spec: ModelSpec | None = None,
    cuda_available: bool | None = None,
    has_long_books: bool | None = None,
    skip_incompatible: bool = False,
    catch_errors: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """按注册表编排运行指定探针套件（使用 ``call_with_supported_kwargs`` 安全透传参数）。

    Args:
        model: 待评测模型。
        cfg: 可选配置对象。
        bundle: 可选 ``DataBundle``（自动供给验证批次、``token_bytes``、长书目录与设备）。
        suites: 探针名称序列（或逗号分隔字符串）；为 ``None`` 时按 ``bundle`` 能力自动选择核心探针集。
        suite_kwargs: 针对单个探针的专属覆盖参数字典 ``{suite_name: {...}}``。
        model_spec: 可选 ``ModelSpec``，传入时执行 ``validate_compatibility`` 静态能力校验。
        skip_incompatible: ``True`` 时跳过不兼容探针并写入 ``{"skipped": True, "reason": ...}``；否则抛错。
        catch_errors: ``True`` 时捕获单探针运行异常并记录 ``{"error": ...}``，不中断其余探针。
        **kwargs: 透传给各探针函数的共享关键字参数（未声明的参数将被安全忽略）。
    """
    if suites is None:
        chosen: list[str] = ["val_bpb", "copy", "niah_2hop", "kda_profile", "health", "b1_bench"]
        if bundle is not None and bool(getattr(bundle, "is_multimodal", False)):
            chosen.append("mm_r0")
        if bundle is not None and (
            bool(getattr(bundle, "has_long_books", False))
            or getattr(bundle, "long_books_dir", None) is not None
        ):
            chosen.append("long_books")
    elif isinstance(suites, str):
        chosen = [s.strip() for s in suites.split(",") if s.strip()]
    else:
        chosen = [str(s).strip() for s in suites if str(s).strip()]

    eff_has_lb = has_long_books
    if eff_has_lb is None and bundle is not None:
        eff_has_lb = bool(
            getattr(bundle, "has_long_books", False)
            or getattr(bundle, "long_books_dir", None) is not None
        )

    per_suite_kw = suite_kwargs or {}
    results: dict[str, Any] = {}

    for name in chosen:
        spec = get_probe(name)
        if spec.run_fn is None:
            raise ValueError(f"探针 {name!r} 未绑定 run_fn")

        if model_spec is not None:
            try:
                validate_compatibility(
                    model_spec,
                    spec,
                    cuda_available=cuda_available,
                    has_long_books=eff_has_lb,
                )
            except ValueError as exc:
                if skip_incompatible:
                    results[name] = {"skipped": True, "reason": str(exc)}
                    continue
                raise

        merged: dict[str, Any] = dict(spec.default_kwargs)
        merged.update(kwargs)
        if name in per_suite_kw:
            merged.update(dict(per_suite_kw[name]))
        merged.setdefault("model", model)
        merged.setdefault("cfg", cfg)
        merged.setdefault("bundle", bundle)

        try:
            results[name] = _invoke_probe_callable(spec.run_fn, **merged)
        except Exception as exc:
            if catch_errors:
                results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            else:
                raise

    return results


# ---------------------------------------------------------------------------
# PEP 562 惰性导出表（零顶层 torch 导入）
# ---------------------------------------------------------------------------

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodules
    "val_bpb": ("src.loop_omni.probes.val_bpb", None),
    "copy_niah": ("src.loop_omni.probes.copy_niah", None),
    "longbook": ("src.loop_omni.probes.longbook", None),
    "memory_l2": ("src.loop_omni.probes.memory_l2", None),
    "pareto_and_mm": ("src.loop_omni.probes.pareto_and_mm", None),
    "health": ("src.loop_omni.probes.health", None),
    "b1_bench": ("src.loop_omni.probes.b1_bench", None),
    # val_bpb
    "EVAL_BATCH_ROWS": ("src.loop_omni.probes.val_bpb", "EVAL_BATCH_ROWS"),
    "SAMPLE_MAX_NEW_TOKENS": ("src.loop_omni.probes.val_bpb", "SAMPLE_MAX_NEW_TOKENS"),
    "SAMPLE_TEMPERATURE": ("src.loop_omni.probes.val_bpb", "SAMPLE_TEMPERATURE"),
    "SAMPLE_TOP_K": ("src.loop_omni.probes.val_bpb", "SAMPLE_TOP_K"),
    "SAMPLE_REPETITION_PENALTY": ("src.loop_omni.probes.val_bpb", "SAMPLE_REPETITION_PENALTY"),
    "SAMPLE_NO_REPEAT_NGRAM_SIZE": ("src.loop_omni.probes.val_bpb", "SAMPLE_NO_REPEAT_NGRAM_SIZE"),
    "evaluate_bpb": ("src.loop_omni.probes.val_bpb", "evaluate_bpb"),
    "evaluate_bpb_split": ("src.loop_omni.probes.val_bpb", "evaluate_bpb_split"),
    "evaluate_mm_bpb": ("src.loop_omni.probes.val_bpb", "evaluate_mm_bpb"),
    "evaluate_rare_val_bpb": ("src.loop_omni.probes.val_bpb", "evaluate_rare_val_bpb"),
    "sample_and_save": ("src.loop_omni.probes.val_bpb", "sample_and_save"),
    "invoke_model_forward": ("src.loop_omni.probes.val_bpb", "invoke_model_forward"),
    # copy_niah
    "DEFAULT_LOCAL_WINDOW": ("src.loop_omni.probes.copy_niah", "DEFAULT_LOCAL_WINDOW"),
    "build_niah_1hop_dataset": ("src.loop_omni.probes.copy_niah", "build_niah_1hop_dataset"),
    "build_niah_2hop_dataset": ("src.loop_omni.probes.copy_niah", "build_niah_2hop_dataset"),
    "evaluate_copy_probe": ("src.loop_omni.probes.copy_niah", "evaluate_copy_probe"),
    "evaluate_niah_1hop": ("src.loop_omni.probes.copy_niah", "evaluate_niah_1hop"),
    "evaluate_niah_2hop": ("src.loop_omni.probes.copy_niah", "evaluate_niah_2hop"),
    # longbook
    "CANONICAL_LONG_BUCKETS": ("src.loop_omni.probes.longbook", "CANONICAL_LONG_BUCKETS"),
    "evaluate_singlepass_long_books": ("src.loop_omni.probes.longbook", "evaluate_singlepass_long_books"),
    "evaluate_longbook_carry": ("src.loop_omni.probes.longbook", "evaluate_longbook_carry"),
    # memory_l2
    "evaluate_l2_diagnostics": ("src.loop_omni.probes.memory_l2", "evaluate_l2_diagnostics"),
    "evaluate_kda_profile": ("src.loop_omni.probes.memory_l2", "evaluate_kda_profile"),
    # pareto_and_mm
    "PARETO_BETA_HOT_MIN": ("src.loop_omni.probes.pareto_and_mm", "PARETO_BETA_HOT_MIN"),
    "pareto_beta_hot_bounds": ("src.loop_omni.probes.pareto_and_mm", "pareto_beta_hot_bounds"),
    "_pareto_beta_hot_bounds": ("src.loop_omni.probes.pareto_and_mm", "_pareto_beta_hot_bounds"),
    "evaluate_pareto_4d_sweep": ("src.loop_omni.probes.pareto_and_mm", "evaluate_pareto_4d_sweep"),
    "evaluate_mm_r0_probe": ("src.loop_omni.probes.pareto_and_mm", "evaluate_mm_r0_probe"),
    "evaluate_raw_and_vis_checks": ("src.loop_omni.probes.pareto_and_mm", "evaluate_raw_and_vis_checks"),
    # health
    "HealthAbortError": ("src.loop_omni.probes.health", "HealthAbortError"),
    "HealthVerdict": ("src.loop_omni.probes.health", "HealthVerdict"),
    "evaluate_health_probe": ("src.loop_omni.probes.health", "evaluate_health_probe"),
    "evaluate_v3_health_probe": ("src.loop_omni.probes.health", "evaluate_v3_health_probe"),
    "evaluate_v4_health_probe": ("src.loop_omni.probes.health", "evaluate_v4_health_probe"),
    "evaluate_adaptive_health_probe": ("src.loop_omni.probes.health", "evaluate_adaptive_health_probe"),
    "extract_probes_ddp": ("src.loop_omni.probes.health", "extract_probes_ddp"),
    "preserve_model_probes": ("src.loop_omni.probes.health", "preserve_model_probes"),
    "format_v4_probe_summary": ("src.loop_omni.probes.health", "format_v4_probe_summary"),
    "to_python_probe_value": ("src.loop_omni.probes.health", "to_python_probe_value"),
    # b1_bench
    "benchmark_batch1_streaming": ("src.loop_omni.probes.b1_bench", "benchmark_batch1_streaming"),
    "estimate_active_weight_bytes_per_tok": (
        "src.loop_omni.probes.b1_bench",
        "estimate_active_weight_bytes_per_tok",
    ),
    "idle_speed_bench": ("src.loop_omni.probes.b1_bench", "idle_speed_bench"),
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


__all__ = sorted(
    {
        "PROBE_REGISTRY",
        "ProbeSpec",
        "get_probe",
        "list_probes",
        "register_probe",
        "run_probe_suite",
        "unregister_probe",
        *(k for k in _LAZY_EXPORTS if not k.startswith("_")),
    }
)
