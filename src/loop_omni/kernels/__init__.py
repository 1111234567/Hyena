# -*- coding: utf-8 -*-
"""Zero-dependency NVRTC kernel pool and unified zero-spill registry (`src.loop_omni.kernels`).

Provides:
- Lazy PEP 562 submodule exports (`runtime`, `fused_ops`, `kda_plus`, `slot_mha`, `moe`, `pkm`)
  so importing `src.loop_omni.kernels` NEVER eagerly imports `torch` or compiles CUDA code.
- `KernelSpec` & `KernelRegistry` + pre-populated `KERNEL_REGISTRY` covering all 5 active
  NVRTC kernel modules (`fused_ops`, `kda_plus`, `slot_mha`, `moe`, `pkm`).
- Unified gates:
  - `probe_all_kernels(head_dim=64, arch=None)` (online GPU `cuFuncGetAttribute` probe)
  - `compile_all_offline(head_dim=64, arch=None)` (pure-CPU NVRTC + ELF64 `.cubin` probe)
  - `assert_zero_spill(head_dim=64, arch=None)` (hard zero-spill enforcement across all modules)
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Callable, Iterator, Mapping, Sequence


_LAZY_SUBMODULES: frozenset[str] = frozenset({
    "runtime",
    "fused_ops",
    "kda_plus",
    "slot_mha",
    "moe",
    "pkm",
})


# ---------------------------------------------------------------------------
# Normalized kernel metric aggregation helpers
# ---------------------------------------------------------------------------

def _normalize_kernel_entry(meta: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(meta)
    out["local_spill_bytes"] = int(meta.get("local_spill_bytes", 0))
    out["regs"] = int(meta.get("regs", 0))
    out["shared_bytes"] = int(meta.get("shared_bytes", 0))
    return out


def _build_module_report(
    *,
    name: str,
    module_path: str,
    legacy_alias: str,
    available: bool,
    sm: str | None = None,
    bin_kind: str | None = None,
    kernels: Mapping[str, Mapping[str, Any]] | None = None,
    reason: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    norm_kernels: dict[str, dict[str, Any]] = {}
    spilled: dict[str, int] = {}
    max_spill = 0
    max_regs = 0
    if kernels:
        for kname, km in kernels.items():
            entry = _normalize_kernel_entry(km)
            norm_kernels[str(kname)] = entry
            spill = entry["local_spill_bytes"]
            regs = entry["regs"]
            if spill > max_spill:
                max_spill = spill
            if regs > max_regs:
                max_regs = regs
            if spill > 0:
                spilled[str(kname)] = spill
    rep: dict[str, Any] = {
        "name": name,
        "module": module_path,
        "legacy_alias": legacy_alias,
        "available": bool(available),
        "sm": sm,
        "bin_kind": bin_kind,
        "local_spill_bytes": max_spill,
        "max_regs": max_regs,
        "kernel_count": len(norm_kernels),
        "kernels": norm_kernels,
        "spilled_kernels": spilled,
    }
    if reason:
        rep["reason"] = reason
    if extra:
        rep.update(extra)
    return rep


# ---------------------------------------------------------------------------
# Per-module lazy probe & pure-CPU offline compile adapters (all 5 active modules)
# ---------------------------------------------------------------------------

def _probe_fused_ops(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim, arch
    import torch
    from . import fused_ops as fo

    if not torch.cuda.is_available():
        return _build_module_report(
            name="fused_ops",
            module_path="src.loop_omni.kernels.fused_ops",
            legacy_alias="src.fused_ops_nvrtc",
            available=False,
            reason="CUDA unavailable",
        )
    dev = torch.device("cuda", torch.cuda.current_device())
    kernels: dict[str, dict[str, Any]] = {}
    sm: str | None = None
    bin_kind = "cubin"
    for dt, dt_tag in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        info = fo.get_fused_ops_v2_kernel_info(dt)
        if not info.get("available", False):
            return _build_module_report(
                name="fused_ops",
                module_path="src.loop_omni.kernels.fused_ops",
                legacy_alias="src.fused_ops_nvrtc",
                available=False,
                reason="fused_ops unavailable",
            )
        sm = info.get("sm", sm)
        for kname, km in info["kernels"].items():
            if km.get("bin_kind") and km["bin_kind"] != "cubin":
                bin_kind = str(km["bin_kind"])
            kernels[f"{dt_tag}.{kname}"] = km
        # Also include v4 KDA gate prep kernels so all 14 CUDA sources are covered.
        gp4 = fo._get_kda_gate_prep_v4_module(dt, dev)
        if gp4.get("bin_kind") and gp4["bin_kind"] != "cubin":
            bin_kind = str(gp4["bin_kind"])
        for kname, km in gp4["meta"].items():
            kernels[f"{dt_tag}.{kname}"] = {
                **km,
                "bin_kind": gp4["bin_kind"],
                "cache_hit": gp4["cache_hit"],
            }
    return _build_module_report(
        name="fused_ops",
        module_path="src.loop_omni.kernels.fused_ops",
        legacy_alias="src.fused_ops_nvrtc",
        available=True,
        sm=sm,
        bin_kind=bin_kind,
        kernels=kernels,
    )


def _compile_fused_ops_offline(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim
    from . import fused_ops as fo
    from . import runtime as rt

    maj, min_ = rt.parse_arch(arch)
    rep = fo.compile_all_kernels_offline(
        sm_major=maj,
        sm_minor=min_,
        dtypes=(1, 0),
        include_binaries=True,
    )
    kernels: dict[str, dict[str, Any]] = {}
    bin_kind = "cubin"
    for mod_key, item in rep["modules"].items():
        if item["bin_kind"] != "cubin":
            bin_kind = str(item["bin_kind"])
        if item["bin_kind"] == "cubin":
            elf = rt.parse_cubin_elf_metrics(item["binary"])
            for kname, km in elf.items():
                kernels[f"{mod_key}.{kname}"] = km

    # Also compile v4 KDA gate prep (BF16 & FP32) purely offline.
    for dc, dt_tag in ((1, "bf16"), (0, "fp32")):
        raw_bin, kind, _hit = fo._compile_with_cache(
            "kda_gate_prep_v4",
            fo._KDA_GATE_PREP_V4_CUDA_SOURCE,
            maj,
            min_,
            [f"-DUSE_BF16={dc}", "--use_fast_math"],
            offline=True,
        )
        if kind != "cubin":
            bin_kind = kind
        if kind == "cubin":
            elf = rt.parse_cubin_elf_metrics(raw_bin)
            for kname, km in elf.items():
                kernels[f"kda_gate_prep_v4_{dt_tag}.{kname}"] = km

    return _build_module_report(
        name="fused_ops",
        module_path="src.loop_omni.kernels.fused_ops",
        legacy_alias="src.fused_ops_nvrtc",
        available=True,
        sm=f"sm_{maj}{min_}",
        bin_kind=bin_kind,
        kernels=kernels,
    )


def _probe_kda_plus(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    from . import kda_plus as kda

    info = kda.get_kda_plus_v4_kernel_info(head_dim=head_dim, arch=arch)
    if not info.get("available", False):
        return _build_module_report(
            name="kda_plus",
            module_path="src.loop_omni.kernels.kda_plus",
            legacy_alias="src.kda_plus_v4_nvrtc",
            available=False,
            reason="CUDA unavailable",
        )
    kernels: dict[str, dict[str, Any]] = {}
    for kname, km in info.get("kernels", {}).items():
        kernels[kname] = km
    for kname, km in info.get("bf16_kernels", {}).items():
        kernels[f"bf16.{kname}"] = km
    return _build_module_report(
        name="kda_plus",
        module_path="src.loop_omni.kernels.kda_plus",
        legacy_alias="src.kda_plus_v4_nvrtc",
        available=True,
        sm=info.get("sm"),
        bin_kind=info.get("bin_kind"),
        kernels=kernels,
        extra={"cache_hit": bool(info.get("cache_hit", False))},
    )


def _compile_kda_plus_offline(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    from . import kda_plus as kda
    from . import runtime as rt

    maj, min_ = rt.parse_arch(arch)
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    kernels: dict[str, dict[str, Any]] = {}
    bin_kind = "cubin"

    for dh in dims:
        raw, kind, _hit, _log = kda._compile_source_offline(
            kda._CUDA_SOURCE,
            maj,
            min_,
            [f"-DHEAD_DIM={dh}", "-DBV=8", "--use_fast_math"],
            tag="kda_plus_v4",
            prefer_cubin=True,
            use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        elf = rt.parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        for kname in kda._KERNEL_NAMES:
            if kname in elf:
                kernels[f"dh{dh}_{kname}"] = elf[kname]

        raw_bf16, kind_bf16, _hit_bf16, _log_bf16 = kda._compile_source_offline(
            kda._CUDA_SOURCE_BF16,
            maj,
            min_,
            [f"-DHEAD_DIM={dh}", "--use_fast_math"],
            tag="kda_plus_v4_bf16",
            prefer_cubin=True,
            use_cache=True,
        )
        if kind_bf16 != "cubin":
            bin_kind = kind_bf16
        elf_bf16 = rt.parse_cubin_elf_metrics(raw_bf16) if kind_bf16 == "cubin" else {}
        for kname in kda._BF16_KERNEL_NAMES:
            if kname in elf_bf16:
                kernels[f"bf16.dh{dh}_{kname}"] = elf_bf16[kname]

        for use_bf16, dt_tag in ((0, "fp32"), (1, "bf16")):
            raw_dw, kind_dw, _hit_dw, _log_dw = kda._compile_source_offline(
                kda._QKV_DWCONV_V4_CUDA_SOURCE,
                maj,
                min_,
                [f"-DKDA_DH={dh}", f"-DUSE_BF16={use_bf16}", "--use_fast_math"],
                tag="kda_qkv_dwconv_v4",
                prefer_cubin=True,
                use_cache=True,
            )
            if kind_dw != "cubin":
                bin_kind = kind_dw
            elf_dw = rt.parse_cubin_elf_metrics(raw_dw) if kind_dw == "cubin" else {}
            for kname in kda._DWCONV_KERNEL_NAMES:
                if kname in elf_dw:
                    kernels[f"dh{dh}_{dt_tag}_{kname}"] = elf_dw[kname]

    return _build_module_report(
        name="kda_plus",
        module_path="src.loop_omni.kernels.kda_plus",
        legacy_alias="src.kda_plus_v4_nvrtc",
        available=True,
        sm=f"sm_{maj}{min_}",
        bin_kind=bin_kind,
        kernels=kernels,
    )


def _probe_slot_mha(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    import torch
    from . import runtime as rt
    from . import slot_mha as slot

    info = slot.get_slot_mha_v4_kernel_info(head_dim=head_dim, arch=arch)
    if not info.get("available", False):
        return _build_module_report(
            name="slot_mha",
            module_path="src.loop_omni.kernels.slot_mha",
            legacy_alias="src.slot_mha_v4_nvrtc",
            available=False,
            reason="CUDA unavailable",
        )
    maj, min_ = rt.parse_arch(arch) if arch is not None else torch.cuda.get_device_capability()
    dims = (64, 128) if head_dim is None else (int(head_dim),)

    kernels: dict[str, dict[str, Any]] = {}
    for kname, km in info.get("kernels", {}).items():
        kernels[kname] = km
    for kname, km in info.get("l2_kernels", {}).items():
        kernels[f"l2.{kname}"] = km
    # Surface extra kernels (already loaded into module caches above) for complete auditability.
    for dh in dims:
        s_entry = slot._get_slot_kernels(dh, maj, min_)
        for kname, km in s_entry.get("extra_meta", {}).items():
            kernels[f"extra.dh{dh}_{kname}"] = km
    r_entry = slot._get_raw_kernels(maj, min_)
    for kname, km in r_entry.get("extra_meta", {}).items():
        kernels[f"extra.{kname}"] = km

    return _build_module_report(
        name="slot_mha",
        module_path="src.loop_omni.kernels.slot_mha",
        legacy_alias="src.slot_mha_v4_nvrtc",
        available=True,
        sm=info.get("sm"),
        bin_kind=info.get("bin_kind"),
        kernels=kernels,
        extra={"cache_hit": bool(info.get("cache_hit", False))},
    )


def _compile_slot_mha_offline(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    from . import runtime as rt
    from . import slot_mha as slot

    maj, min_ = rt.parse_arch(arch)
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    kernels: dict[str, dict[str, Any]] = {}
    bin_kind = "cubin"

    for dh in dims:
        raw, kind, _hit, _log = slot._compile_source_offline(
            slot._SLOT_CUDA_SOURCE,
            maj,
            min_,
            [f"-DHEAD_DIM={dh}", "-DTOP_K=4", "--use_fast_math"],
            tag="slot_mha_v4",
            prefer_cubin=True,
            use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        elf = rt.parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        for kname in slot._SLOT_FUNC_NAMES:
            if kname in elf:
                kernels[f"dh{dh}_{kname}"] = elf[kname]
        for kname in slot._SLOT_EXTRA_FUNC_NAMES:
            if kname in elf:
                kernels[f"extra.dh{dh}_{kname}"] = elf[kname]

        for tk in (4, 8):
            raw_l2, kind_l2, _hit_l2, _log_l2 = slot._compile_source_offline(
                slot._L2_CUDA_SOURCE,
                maj,
                min_,
                [f"-DHEAD_DIM={dh}", f"-DTOP_K={tk}", "--use_fast_math"],
                tag="slot_l2_v4",
                prefer_cubin=True,
                use_cache=True,
            )
            if kind_l2 != "cubin":
                bin_kind = kind_l2
            elf_l2 = rt.parse_cubin_elf_metrics(raw_l2) if kind_l2 == "cubin" else {}
            for kname in slot._L2_KERNEL_NAMES:
                if kname in elf_l2:
                    kernels[f"l2.dh{dh}_k{tk}_{kname}"] = elf_l2[kname]

    raw_mqa, kind_mqa, _hit_mqa, _log_mqa = slot._compile_source_offline(
        slot._RAW_MQA_CUDA_SOURCE,
        maj,
        min_,
        ["--use_fast_math"],
        tag="raw_mqa_v4",
        prefer_cubin=True,
        use_cache=True,
    )
    if kind_mqa != "cubin":
        bin_kind = kind_mqa
    elf_mqa = rt.parse_cubin_elf_metrics(raw_mqa) if kind_mqa == "cubin" else {}
    for kname in slot._RAW_FUNC_NAMES:
        if kname in elf_mqa:
            kernels[kname] = elf_mqa[kname]
    for kname in slot._RAW_EXTRA_FUNC_NAMES:
        if kname in elf_mqa:
            kernels[f"extra.{kname}"] = elf_mqa[kname]

    return _build_module_report(
        name="slot_mha",
        module_path="src.loop_omni.kernels.slot_mha",
        legacy_alias="src.slot_mha_v4_nvrtc",
        available=True,
        sm=f"sm_{maj}{min_}",
        bin_kind=bin_kind,
        kernels=kernels,
    )


def _probe_moe(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim, arch
    from . import moe

    info = moe.get_moe_kernel_info()
    if not info.get("available", False):
        return _build_module_report(
            name="moe",
            module_path="src.loop_omni.kernels.moe",
            legacy_alias="src.moe_nvrtc",
            available=False,
            sm=info.get("sm"),
            reason=info.get("reason", "CUDA unavailable"),
        )
    return _build_module_report(
        name="moe",
        module_path="src.loop_omni.kernels.moe",
        legacy_alias="src.moe_nvrtc",
        available=True,
        sm=info.get("sm"),
        bin_kind=info.get("bin_kind"),
        kernels=info.get("kernels", {}),
        extra={
            "cache_hit": bool(info.get("cache_hit", False)),
            "sm_count": int(info.get("sm_count", 0)),
        },
    )


def _compile_moe_offline(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim
    from . import moe
    from . import runtime as rt

    maj, min_ = rt.parse_arch(arch)
    if (maj, min_) < (8, 0):
        return _build_module_report(
            name="moe",
            module_path="src.loop_omni.kernels.moe",
            legacy_alias="src.moe_nvrtc",
            available=False,
            sm=f"sm_{maj}{min_}",
            reason="TensorCore BF16 MMA requires sm_80+",
        )
    raw, kind, _hit, _log = rt.compile_nvrtc_cached(
        moe._CUDA_SOURCE,
        maj,
        min_,
        ["--use_fast_math"],
        tag="moe_v2",
        cache_prefix="moe_v2",
        key_prefix="",
        prog_name="moe_kernel.cu",
        prefer_cubin=True,
        allow_ptx_fallback=False,
        use_cache=True,
    )
    elf = rt.parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
    kernels = {kname: elf[kname] for kname in moe._KERNEL_NAMES if kname in elf}
    for kname, km in elf.items():
        kernels.setdefault(kname, km)
    return _build_module_report(
        name="moe",
        module_path="src.loop_omni.kernels.moe",
        legacy_alias="src.moe_nvrtc",
        available=True,
        sm=f"sm_{maj}{min_}",
        bin_kind=kind,
        kernels=kernels,
    )


def _probe_pkm(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim, arch
    import torch
    from . import pkm

    if not torch.cuda.is_available():
        return _build_module_report(
            name="pkm",
            module_path="src.loop_omni.kernels.pkm",
            legacy_alias="src.pkm_nvrtc",
            available=False,
            reason="CUDA unavailable",
        )
    kernels: dict[str, dict[str, Any]] = {}
    sm: str | None = None
    bin_kind = "cubin"
    for dt, dt_tag in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        info = pkm.get_pkm_kernel_info(dt)
        if not info.get("available", False):
            return _build_module_report(
                name="pkm",
                module_path="src.loop_omni.kernels.pkm",
                legacy_alias="src.pkm_nvrtc",
                available=False,
                reason="pkm unavailable",
            )
        sm = info.get("sm", sm)
        if info.get("bin_kind") and info["bin_kind"] != "cubin":
            bin_kind = str(info["bin_kind"])
        for kname, km in info.get("kernels", {}).items():
            kernels[f"{dt_tag}.{kname}"] = km
    return _build_module_report(
        name="pkm",
        module_path="src.loop_omni.kernels.pkm",
        legacy_alias="src.pkm_nvrtc",
        available=True,
        sm=sm,
        bin_kind=bin_kind,
        kernels=kernels,
    )


def _compile_pkm_offline(*, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
    del head_dim
    from . import pkm
    from . import runtime as rt

    maj, min_ = rt.parse_arch(arch)
    kernels: dict[str, dict[str, Any]] = {}
    bin_kind = "cubin"
    for dc, dt_tag in ((1, "bf16"), (0, "fp32")):
        raw, kind, _hit, _log = pkm._compile_source_offline(
            "pkm_ops",
            pkm._PKM_CUDA_SOURCE,
            maj,
            min_,
            [f"-DUSE_BF16={dc}", "--use_fast_math"],
            prefer_cubin=True,
            use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        elf = rt.parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        for kname in pkm._PKM_FUNC_NAMES:
            if kname in elf:
                kernels[f"{dt_tag}.{kname}"] = elf[kname]
        for kname, km in elf.items():
            kernels.setdefault(f"{dt_tag}.{kname}", km)
    return _build_module_report(
        name="pkm",
        module_path="src.loop_omni.kernels.pkm",
        legacy_alias="src.pkm_nvrtc",
        available=True,
        sm=f"sm_{maj}{min_}",
        bin_kind=bin_kind,
        kernels=kernels,
    )


# ---------------------------------------------------------------------------
# KernelSpec & KernelRegistry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KernelSpec:
    """Declarative registration entry for an active NVRTC kernel module."""

    name: str
    module_path: str
    legacy_alias: str
    probe_fn: Callable[..., dict[str, Any]]
    compile_offline_fn: Callable[..., dict[str, Any]]
    description: str = ""

    def __post_init__(self) -> None:
        clean = str(self.name).strip()
        if not clean:
            raise ValueError("KernelSpec.name must be non-empty")
        object.__setattr__(self, "name", clean)


class KernelRegistry:
    """Unified registry for probing, offline-compiling, and zero-spill gating all NVRTC kernels."""

    def __init__(self, specs: Sequence[KernelSpec] = ()) -> None:
        self._specs: dict[str, KernelSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: KernelSpec, *, replace: bool = False) -> KernelSpec:
        if not isinstance(spec, KernelSpec):
            raise TypeError(f"Expected KernelSpec, got {type(spec).__name__}")
        if (spec.name in self._specs) and not replace:
            raise ValueError(f"Kernel {spec.name!r} is already registered")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> KernelSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise KeyError(f"Unknown kernel module {name!r}; registered={tuple(self._specs)}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def items(self):
        return tuple(self._specs.items())

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._specs)

    def __getitem__(self, name: str) -> KernelSpec:
        return self.get(name)

    def _select(self, names: Sequence[str] | None) -> tuple[KernelSpec, ...]:
        if names is None:
            return tuple(self._specs.values())
        return tuple(self.get(n) for n in names)

    def _aggregate(
        self,
        *,
        mode: str,
        head_dim: int | None,
        module_reports: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        from . import runtime as rt

        all_available = bool(module_reports) and all(
            bool(rep.get("available", False)) for rep in module_reports.values()
        )
        max_spill = 0
        max_regs = 0
        total_kernels = 0
        spilled_kernels: dict[str, int] = {}
        sm: str | None = None

        for mod_name, rep in module_reports.items():
            if sm is None and rep.get("sm"):
                sm = str(rep["sm"])
            mod_spill = int(rep.get("local_spill_bytes", 0))
            mod_regs = int(rep.get("max_regs", 0))
            if mod_spill > max_spill:
                max_spill = mod_spill
            if mod_regs > max_regs:
                max_regs = mod_regs
            total_kernels += int(rep.get("kernel_count", 0))
            for kname, sbytes in rep.get("spilled_kernels", {}).items():
                spilled_kernels[f"{mod_name}.{kname}"] = int(sbytes)

        return {
            "mode": mode,
            "available": all_available,
            "head_dim": head_dim,
            "sm": sm,
            "nvrtc_path": rt.get_nvrtc_path(),
            "nvrtc_version": rt.get_nvrtc_version(),
            "module_count": len(module_reports),
            "total_kernels": total_kernels,
            "local_spill_bytes": max_spill,
            "max_local_spill_bytes": max_spill,
            "max_regs": max_regs,
            "zero_spill": bool(all_available and max_spill == 0 and not spilled_kernels),
            "spilled_kernels": spilled_kernels,
            "modules": module_reports,
        }

    def probe_one(self, name: str, *, head_dim: int | None = 64, arch: Any = None) -> dict[str, Any]:
        spec = self.get(name)
        return spec.probe_fn(head_dim=head_dim, arch=arch)

    def probe_all(
        self,
        head_dim: int | None = 64,
        arch: Any = None,
        *,
        names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        selected = self._select(names)
        reports = {spec.name: spec.probe_fn(head_dim=head_dim, arch=arch) for spec in selected}
        return self._aggregate(mode="online", head_dim=head_dim, module_reports=reports)

    def compile_one_offline(
        self,
        name: str,
        *,
        head_dim: int | None = 64,
        arch: Any = None,
    ) -> dict[str, Any]:
        spec = self.get(name)
        return spec.compile_offline_fn(head_dim=head_dim, arch=arch)

    def compile_all_offline(
        self,
        head_dim: int | None = 64,
        arch: Any = None,
        *,
        names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        selected = self._select(names)
        reports = {
            spec.name: spec.compile_offline_fn(head_dim=head_dim, arch=arch)
            for spec in selected
        }
        return self._aggregate(mode="offline", head_dim=head_dim, module_reports=reports)

    def assert_zero_spill(
        self,
        head_dim: int | None = 64,
        arch: Any = None,
        *,
        offline: bool = False,
        names: Sequence[str] | None = None,
        allow_cold_fallback_kernels: Sequence[str] = (),
    ) -> dict[str, Any]:
        report = (
            self.compile_all_offline(head_dim=head_dim, arch=arch, names=names)
            if offline
            else self.probe_all(head_dim=head_dim, arch=arch, names=names)
        )
        unavailable = [
            f"{m} ({rep.get('reason', 'unavailable')})"
            for m, rep in report["modules"].items()
            if not rep.get("available", False)
        ]
        if unavailable:
            raise RuntimeError(
                f"NVRTC zero-spill gate failed ({report['mode']}): unavailable modules: {', '.join(unavailable)}"
            )
        empty = [
            m for m, rep in report["modules"].items() if int(rep.get("kernel_count", 0)) == 0
        ]
        if empty:
            raise RuntimeError(
                f"NVRTC zero-spill gate failed ({report['mode']}): zero kernels discovered in: {', '.join(empty)}"
            )
        allowed = set(allow_cold_fallback_kernels)
        spilled_hot = {
            k: v for k, v in report["spilled_kernels"].items() if k not in allowed
        }
        if spilled_hot:
            details = ", ".join(f"{k}={v}B" for k, v in sorted(spilled_hot.items()))
            max_hot = max(spilled_hot.values())
            raise RuntimeError(
                f"NVRTC zero-spill gate VIOLATED ({report['mode']}, sm={report['sm']}, "
                f"max_spill={max_hot}B): {details}"
            )
        return report


KERNEL_REGISTRY = KernelRegistry(
    (
        KernelSpec(
            name="fused_ops",
            module_path="src.loop_omni.kernels.fused_ops",
            legacy_alias="src.fused_ops_nvrtc",
            probe_fn=_probe_fused_ops,
            compile_offline_fn=_compile_fused_ops_offline,
            description="Wave 1/2 fused CE, DWConv, AnchorRMSNorm, CoreGlue, NorMuon, KDA prep, MRoPE3D, L1 sliding attn",
        ),
        KernelSpec(
            name="kda_plus",
            module_path="src.loop_omni.kernels.kda_plus",
            legacy_alias="src.kda_plus_v4_nvrtc",
            probe_fn=_probe_kda_plus,
            compile_offline_fn=_compile_kda_plus_offline,
            description="v0.4.0 KDA+ Chunkwise Parallel WY (FP32/BF16) and masked QKV DWConv+L2Norm",
        ),
        KernelSpec(
            name="slot_mha",
            module_path="src.loop_omni.kernels.slot_mha",
            legacy_alias="src.slot_mha_v4_nvrtc",
            probe_fn=_probe_slot_mha,
            compile_offline_fn=_compile_slot_mha_offline,
            description="v0.4.0 SlotMHA L1 compression/attend, Raw MQA micro-attn, and L2 adaptive page two-hop",
        ),
        KernelSpec(
            name="moe",
            module_path="src.loop_omni.kernels.moe",
            legacy_alias="src.moe_nvrtc",
            probe_fn=_probe_moe,
            compile_offline_fn=_compile_moe_offline,
            description="MoE v2 zero-atomic dispatch, TensorCore Grouped BF16 GEMM, and fused router/shared SwiGLU",
        ),
        KernelSpec(
            name="pkm",
            module_path="src.loop_omni.kernels.pkm",
            legacy_alias="src.pkm_nvrtc",
            probe_fn=_probe_pkm,
            compile_offline_fn=_compile_pkm_offline,
            description="DynPKM full-pipeline fused prep, center-L2Norm, 2-level routing, gather-SwiGLU, and outnorm-gate-res",
        ),
    )
)


def probe_all_kernels(
    head_dim: int | None = 64,
    arch: Any = None,
    *,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Probe all 5 active NVRTC kernel modules on GPU via `cuFuncGetAttribute`."""
    return KERNEL_REGISTRY.probe_all(head_dim=head_dim, arch=arch, names=names)


def compile_all_offline(
    head_dim: int | None = 64,
    arch: Any = None,
    *,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Pure-CPU offline compile all 5 active NVRTC kernel modules and parse ELF64 metrics."""
    return KERNEL_REGISTRY.compile_all_offline(head_dim=head_dim, arch=arch, names=names)


def assert_zero_spill(
    head_dim: int | None = 64,
    arch: Any = None,
    *,
    offline: bool = False,
    names: Sequence[str] | None = None,
    allow_cold_fallback_kernels: Sequence[str] = (),
) -> dict[str, Any]:
    """Assert `local_spill_bytes == 0` across all 5 active NVRTC kernel modules."""
    return KERNEL_REGISTRY.assert_zero_spill(
        head_dim=head_dim,
        arch=arch,
        offline=offline,
        names=names,
        allow_cold_fallback_kernels=allow_cold_fallback_kernels,
    )


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_SUBMODULES))


__all__ = [
    "KERNEL_REGISTRY",
    "KernelRegistry",
    "KernelSpec",
    "assert_zero_spill",
    "compile_all_offline",
    "fused_ops",
    "kda_plus",
    "moe",
    "pkm",
    "probe_all_kernels",
    "runtime",
    "slot_mha",
]
