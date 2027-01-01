# -*- coding: utf-8 -*-
"""Model-agnostic Stage-0 preflight verification harness for `src.loop_omni`.

Modeled after `F:\\agi\\experiments\\evo\\brains\\celltype_core\\preflight.py`:
- Runs a single deterministic gate battery before launching expensive training or
  cloud ablations on any architecture registered in `MODEL_REGISTRY` (GPT,
  Loop-Omni v0.4.0, future v0.5.0+, or standalone `nn.Module` prototypes).
- Gates:
  1. `gate_param_ledger`: unique parameter ledger + exact expected-ledger check +
     finite params/buffers + `OptimPolicy` 6-group classification check.
  2. `gate_zero_spill`: unified NVRTC `assert_zero_spill` across all active
     kernels (online GPU or pure-CPU offline ELF64 mode).
  3. `gate_causal_zero_leak`: end-to-end adversarial future-token perturbation
     zero-leak check (+ v4 FP32 `raw_mqa_micro_attn_v4` G vs G=1 + future +50 check
     when `_slot_modules` are present).
  4. `gate_one_step_fwd_bwd`: 1-step forward + backward with finite scalar loss,
     non-empty finite gradients, and clean grad cleanup (no weight mutation).
  5. `gate_streaming_b1_parity`: `batch=1` full-sequence `forward` vs
     `prefill + step_decode` streaming equivalence check (when supported).
  6. `ModelSpec.preflight_gates_fn`: architecture-specific extra gates merged via
     `_merge_extra_preflight_gates` and `call_with_supported_kwargs`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import math
import time
from typing import Any

import torch
import torch.nn as nn

from src.common import pick_compute_dtype, pick_device

from ..kernels import assert_zero_spill
from ..models import MODEL_REGISTRY, build_model, get_model_spec
from ..optim.param_groups import group_model_parameters, resolve_optim_policy
from ..probes.health import preserve_model_probes
from ..spec import ModelSpec, call_with_supported_kwargs, json_sanitize


class PreflightError(RuntimeError):
    """Raised by `run_preflight(..., strict=True)` when one or more Stage-0 gates fail."""

    def __init__(self, failed_gates: Sequence[str], report: dict[str, Any]) -> None:
        self.failed_gates = list(failed_gates)
        self.report = report
        super().__init__(
            f"Stage-0 preflight failed ({len(self.failed_gates)} gates): {', '.join(self.failed_gates)}"
        )


def _infer_device_and_dtype(
    model: nn.Module,
    device: str | torch.device | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.device, torch.dtype]:
    dev: torch.device | None = None
    if device is not None:
        dev = pick_device(device) if isinstance(device, str) else torch.device(device)
    else:
        for p in model.parameters():
            dev = p.device
            break
        if dev is None:
            for b in model.buffers():
                dev = b.device
                break
        if dev is None:
            dev = torch.device("cpu")

    if compute_dtype is not None:
        dt = compute_dtype
    else:
        dt_attr = getattr(model, "compute_dtype", None)
        if isinstance(dt_attr, torch.dtype):
            dt = dt_attr
        else:
            dt = None
            for p in model.parameters():
                if p.is_floating_point():
                    dt = p.dtype
                    break
            if dt is None:
                dt = pick_compute_dtype(dev)
    return dev, dt


def _infer_vocab_size(model: nn.Module, cfg: Any = None) -> int:
    for obj in (
        getattr(cfg, "model", cfg),
        getattr(model, "cfg", None),
        model,
    ):
        v = getattr(obj, "vocab_size", None)
        if isinstance(v, int) and v >= 4:
            return int(v)
    for mod in model.modules():
        if isinstance(mod, nn.Embedding) and int(mod.num_embeddings) >= 4:
            return int(mod.num_embeddings)
    return 256


def _infer_max_seq_len(model: nn.Module, cfg: Any = None) -> int:
    for obj in (
        getattr(cfg, "model", cfg),
        getattr(model, "cfg", None),
        model,
    ):
        s = getattr(obj, "sequence_len", None)
        if isinstance(s, int) and s >= 8:
            return int(s)
    return 128


def _infer_head_dim(model: nn.Module, cfg: Any = None) -> int:
    for obj in (
        getattr(cfg, "model", cfg),
        getattr(model, "cfg", None),
        model,
    ):
        hd = getattr(obj, "head_dim", None)
        if isinstance(hd, int) and hd > 0:
            return int(hd)
    return 64


def _resolve_model_and_spec(
    model_or_spec: nn.Module | ModelSpec | str | Any,
    cfg: Any = None,
    *,
    device: str | torch.device | None = None,
    compute_dtype: torch.dtype | None = None,
) -> tuple[nn.Module, ModelSpec | None, str]:
    spec: ModelSpec | None = None
    model: nn.Module

    if isinstance(model_or_spec, nn.Module):
        model = model_or_spec
        cand = getattr(model, "model_spec", None)
        if isinstance(cand, ModelSpec):
            spec = cand
        else:
            arch_guess = (
                getattr(getattr(cfg, "model", cfg), "arch", None)
                or getattr(getattr(model, "cfg", None), "arch", None)
                or ("loop_omni_v4" if getattr(model, "_is_loop_omni_v4", False) else None)
            )
            if isinstance(arch_guess, str) and arch_guess in MODEL_REGISTRY:
                spec = MODEL_REGISTRY[arch_guess]
        if device is not None:
            dev = pick_device(device) if isinstance(device, str) else torch.device(device)
            p0 = next(model.parameters(), None)
            if p0 is not None and p0.device != dev:
                model = model.to(dev)
    else:
        if isinstance(model_or_spec, ModelSpec):
            spec = model_or_spec
        elif isinstance(model_or_spec, str):
            spec = get_model_spec(model_or_spec)
        else:
            # Allow passing Config or ModelConfig directly as first argument
            if cfg is None:
                cfg = model_or_spec
            mcfg = getattr(cfg, "model", cfg)
            arch_name = str(getattr(mcfg, "arch", "gpt"))
            spec = MODEL_REGISTRY.get(arch_name)

        mcfg = getattr(cfg, "model", cfg)
        if mcfg is None:
            raise ValueError(
                "run_preflight requires either an instantiated nn.Module or a ModelConfig/Config via `cfg`"
            )
        dev = (
            pick_device(device)
            if isinstance(device, str)
            else (torch.device(device) if device is not None else pick_device("auto"))
        )
        eff_dt = compute_dtype if compute_dtype is not None else pick_compute_dtype(dev)
        if spec is not None and spec.build_model_fn is not None:
            model = spec.build_model_fn(mcfg, compute_dtype=eff_dt).to(dev)
        else:
            model = build_model(mcfg, compute_dtype=eff_dt).to(dev)

    arch_name = (
        spec.name
        if spec is not None
        else str(
            getattr(getattr(cfg, "model", cfg), "arch", None)
            or getattr(getattr(model, "cfg", None), "arch", None)
            or type(model).__name__
        )
    )
    return model, spec, arch_name


def _get_callable_params(fn: Any) -> set[str]:
    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def _unpack_logits_loss(out: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if isinstance(out, tuple):
        logits = out[0] if len(out) >= 1 and torch.is_tensor(out[0]) else None
        loss = out[1] if len(out) >= 2 and torch.is_tensor(out[1]) else None
        return logits, loss
    if torch.is_tensor(out):
        return out, None
    return None, None


# ---------------------------------------------------------------------------
# Gate 1: Parameter ledger + finiteness + OptimPolicy coverage
# ---------------------------------------------------------------------------

def verify_param_ledger(
    model: nn.Module,
    *,
    spec: ModelSpec | None = None,
    expected_ledger: Mapping[str, int] | None = None,
    check_optim_policy: bool = True,
) -> dict[str, Any]:
    """Verify unique parameter counts, optional expected ledger parity, finiteness & OptimPolicy coverage."""
    seen_ids: set[int] = set()
    unique_total = 0
    unique_trainable = 0
    nonfinite_params: list[str] = []
    nonfinite_buffers: list[str] = []

    for name, p in model.named_parameters():
        if p.is_floating_point() and not bool(torch.isfinite(p.detach()).all().item()):
            nonfinite_params.append(name)
        pid = id(p)
        if pid not in seen_ids:
            seen_ids.add(pid)
            n = int(p.numel())
            unique_total += n
            if p.requires_grad:
                unique_trainable += n

    for bname, b in model.named_buffers():
        if b.is_floating_point() and not bool(torch.isfinite(b.detach()).all().item()):
            nonfinite_buffers.append(bname)

    if spec is not None and spec.param_ledger_fn is not None:
        ledger = {str(k): int(v) for k, v in spec.param_ledger_fn(model).items()}
    elif hasattr(model, "param_ledger") and callable(model.param_ledger):
        ledger = {str(k): int(v) for k, v in model.param_ledger().items()}
    else:
        num_p = int(model.num_params()) if hasattr(model, "num_params") and callable(model.num_params) else unique_total
        non_emb = (
            int(model.num_scaling_params())
            if hasattr(model, "num_scaling_params") and callable(model.num_scaling_params)
            else unique_total
        )
        ledger = {
            "total": num_p,
            "trainable": unique_trainable,
            "non_emb": non_emb,
        }

    ledger_mismatches: dict[str, dict[str, int | None]] = {}
    eff_expected = expected_ledger
    if eff_expected is None and spec is not None:
        raw_exp = spec.extra.get("expected_param_ledger")
        if isinstance(raw_exp, Mapping):
            eff_expected = raw_exp

    if eff_expected is not None:
        for k, exp_v in eff_expected.items():
            act_v = ledger.get(str(k))
            if act_v is None or int(act_v) != int(exp_v):
                ledger_mismatches[str(k)] = {"expected": int(exp_v), "actual": act_v}

    total_matches_unique = ("total" not in ledger) or (int(ledger["total"]) == unique_total)

    optim_ok = True
    optim_error: str | None = None
    optim_groups: dict[str, int] = {}
    if check_optim_policy and unique_trainable > 0:
        try:
            pol = spec.optim_policy if spec is not None else resolve_optim_policy(model)
            grouped = group_model_parameters(model, policy=pol)
            grouped_params = 0
            for gname, entries in grouped.items():
                cnt = sum(int(p.numel()) for p in entries)
                optim_groups[gname] = cnt
                grouped_params += cnt
            optim_ok = (grouped_params == unique_trainable)
            if not optim_ok:
                optim_error = f"grouped_params={grouped_params} != unique_trainable={unique_trainable}"
        except Exception as exc:
            optim_ok = False
            optim_error = f"{type(exc).__name__}: {exc}"

    passed = bool(
        unique_total > 0
        and total_matches_unique
        and not nonfinite_params
        and not nonfinite_buffers
        and not ledger_mismatches
        and optim_ok
    )
    return {
        "passed": passed,
        "unique_total": unique_total,
        "unique_trainable": unique_trainable,
        "ledger": ledger,
        "total_matches_unique": total_matches_unique,
        "ledger_mismatches": ledger_mismatches,
        "nonfinite_params": nonfinite_params,
        "nonfinite_buffers": nonfinite_buffers,
        "optim_policy_ok": optim_ok,
        "optim_policy_error": optim_error,
        "optim_group_params": optim_groups,
    }


# ---------------------------------------------------------------------------
# Gate 2: Unified NVRTC zero-spill gate
# ---------------------------------------------------------------------------

def verify_zero_spill_kernels(
    *,
    head_dim: int | None = 64,
    arch: Any = None,
    offline: bool = False,
    names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify all registered active NVRTC kernels compile/load with strictly `0 B` local spill."""
    eff_hd = int(head_dim) if (head_dim in (64, 128)) else (None if head_dim is None else 64)
    cold_allow = (
        "pkm.bf16.pkm_prep_bwd_generic_kernel",
        "pkm.fp32.pkm_prep_bwd_generic_kernel",
    )
    try:
        rep = assert_zero_spill(
            head_dim=eff_hd,
            arch=arch,
            offline=offline,
            names=names,
            allow_cold_fallback_kernels=cold_allow,
        )
        return {
            "passed": True,
            "cold_fallback_spills": {
                k: v for k, v in rep.get("spilled_kernels", {}).items() if k in cold_allow
            },
            "mode": rep.get("mode"),
            "sm": rep.get("sm"),
            "head_dim": eff_hd,
            "module_count": int(rep.get("module_count", 0)),
            "total_kernels": int(rep.get("total_kernels", 0)),
            "max_local_spill_bytes": int(rep.get("max_local_spill_bytes", 0)),
            "max_regs": int(rep.get("max_regs", 0)),
            "spilled_kernels": dict(rep.get("spilled_kernels", {})),
            "modules": {
                m: {
                    "available": bool(mr.get("available", False)),
                    "kernel_count": int(mr.get("kernel_count", 0)),
                    "local_spill_bytes": int(mr.get("local_spill_bytes", 0)),
                    "max_regs": int(mr.get("max_regs", 0)),
                    "bin_kind": mr.get("bin_kind"),
                }
                for m, mr in rep.get("modules", {}).items()
            },
        }
    except Exception as exc:
        return {
            "passed": False,
            "mode": "offline" if offline else "online",
            "head_dim": eff_hd,
            "error": f"{type(exc).__name__}: {exc}",
        }


# ---------------------------------------------------------------------------
# Gate 3: Causal zero-leakage gate
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_causal_zero_leak(
    model: nn.Module,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    vocab_size: int,
    seq_len: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify strict prefix invariance when perturbing all future tokens `t >= t_cut`."""
    was_training = bool(model.training)
    model.eval()
    f_params = _get_callable_params(model.forward)
    T = max(8, int(seq_len))
    t_cut = T // 2

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    lo_id = 1 if vocab_size > 2 else 0
    x1 = torch.randint(lo_id, vocab_size, (1, T), generator=gen, dtype=torch.long).to(device)
    x2 = x1.clone()
    span = max(1, vocab_size - lo_id)
    x2[:, t_cut:] = lo_id + ((x1[:, t_cut:] - lo_id + max(1, span // 3)) % span)

    call_kw: dict[str, Any] = {}
    if "record_stats" in f_params:
        call_kw["record_stats"] = False
    if "doc_id" in f_params:
        call_kw["doc_id"] = torch.zeros((1, T), dtype=torch.int32, device=device)
    if "reset_mask" in f_params:
        rst = torch.zeros((1, T), dtype=torch.bool, device=device)
        rst[:, 0] = True
        call_kw["reset_mask"] = rst
    # For BF16 models with discrete dynamic loop gate, fixing loop_steps eliminates 1-ULP knife-edge flips
    is_lowp = compute_dtype in (torch.bfloat16, torch.float16) or any(
        p.dtype in (torch.bfloat16, torch.float16) for p in model.parameters()
    )
    if is_lowp and "loop_steps" in f_params:
        call_kw["loop_steps"] = 2

    prefix_max_diff = float("nan")
    suffix_max_diff = float("nan")
    kernel_g_diff: float | None = None
    kernel_future_diff: float | None = None

    try:
        with preserve_model_probes(model):
            logits1, _ = _unpack_logits_loss(model(x1, **call_kw))
            logits2, _ = _unpack_logits_loss(model(x2, **call_kw))

            if logits1 is None or logits2 is None:
                return {
                    "passed": False,
                    "error": "model.forward(x) did not return logits tensor",
                }
            l1 = logits1.detach().float()
            l2 = logits2.detach().float()
            if not (bool(torch.isfinite(l1).all().item()) and bool(torch.isfinite(l2).all().item())):
                return {
                    "passed": False,
                    "error": "non-finite logits during causal zero-leak check",
                }
            prefix_max_diff = float((l1[:, :t_cut] - l2[:, :t_cut]).abs().max().item())
            suffix_max_diff = float((l1[:, t_cut:] - l2[:, t_cut:]).abs().max().item())

            # Optional v4 raw micro-attention FP32 G vs G=1 + future +50 adversarial check
            slot_mods = getattr(model, "_slot_modules", None)
            if slot_mods and len(slot_mods) > 0 and getattr(getattr(model, "cfg", None), "enable_raw_expand", True):
                try:
                    from ..kernels.slot_mha import raw_mqa_micro_attn_v4

                    sm0 = slot_mods[0]
                    T_k = min(T, 64)
                    H_k = int(sm0.theta_raw.numel())
                    d_raw_half = int(getattr(sm0.q_raw_proj, "shape", (H_k, 64, 64))[-1])
                    gen_k = torch.Generator(device=device).manual_seed(0)
                    q_k = torch.randn((1, T_k, H_k, d_raw_half), dtype=torch.float32, device=device, generator=gen_k)
                    k_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=device, generator=gen_k)
                    v_k = torch.randn((1, T_k, d_raw_half), dtype=torch.float32, device=device, generator=gen_k)
                    top_k = max(1, int(getattr(sm0, "raw_top_slots", 4)))
                    starts_k = torch.zeros((1, T_k, H_k, top_k), dtype=torch.int32, device=device)
                    lens_k = torch.ones((1, T_k, H_k, top_k), dtype=torch.int32, device=device)
                    t_adv = T_k - 1
                    starts_k[:, :, :, 0] = torch.arange(T_k, dtype=torch.int32, device=device).view(1, T_k, 1)
                    starts_k[:, t_adv - 1, :, 0] = t_adv
                    starts_k[:, t_adv, :, 0] = t_adv
                    alpha_k = torch.full((1, T_k, H_k, top_k), 0.25, dtype=torch.float32, device=device)
                    qpos_k = torch.arange(T_k, dtype=torch.int32, device=device).unsqueeze(0)
                    doc_k = torch.zeros((1, T_k), dtype=torch.int32, device=device)
                    theta_k = sm0.theta_raw.detach().float()
                    lam_k = float(getattr(sm0, "raw_lambda_route", 0.1))
                    mraw_k = int(getattr(sm0, "max_raw_tokens", 96))
                    g_cfg = max(2, int(getattr(sm0, "raw_group_size", 10)))

                    og_k, _ = raw_mqa_micro_attn_v4(
                        q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=g_cfg,
                    )
                    o1_k, _ = raw_mqa_micro_attn_v4(
                        q_k, k_k, v_k, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=1,
                    )
                    kernel_g_diff = float((og_k - o1_k).abs().max().item())
                    k_adv = k_k.clone()
                    v_adv = v_k.clone()
                    k_adv[:, -1:] += 50.0
                    v_adv[:, -1:] += 50.0
                    og_adv, _ = raw_mqa_micro_attn_v4(
                        q_k, k_adv, v_adv, starts_k, lens_k, alpha_k, qpos_k, doc_k, theta_k,
                        lambda_route=lam_k, max_raw_tokens=mraw_k, group_size=g_cfg,
                    )
                    kernel_future_diff = float((og_adv[:, :-1] - og_k[:, :-1]).abs().max().item())
                except ImportError:
                    pass
    finally:
        model.train(was_training)

    tol = 2e-2 if is_lowp else 1e-4
    kernel_ok = (
        (kernel_g_diff is None or (math.isfinite(kernel_g_diff) and kernel_g_diff <= 1e-4))
        and (kernel_future_diff is None or (math.isfinite(kernel_future_diff) and kernel_future_diff <= 1e-4))
    )
    passed = bool(math.isfinite(prefix_max_diff) and prefix_max_diff <= tol and kernel_ok)
    return {
        "passed": passed,
        "seq_len": T,
        "split_pos": t_cut,
        "tolerance": tol,
        "prefix_max_diff": prefix_max_diff,
        "suffix_max_diff": suffix_max_diff,
        "raw_mqa_g_diff": kernel_g_diff,
        "raw_mqa_future_diff": kernel_future_diff,
    }


# ---------------------------------------------------------------------------
# Gate 4: 1-step forward + backward without NaN/Inf (leaves weights untouched)
# ---------------------------------------------------------------------------

def verify_one_step_fwd_bwd(
    model: nn.Module,
    *,
    device: torch.device,
    vocab_size: int,
    batch_size: int = 2,
    seq_len: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run 1 forward + backward pass and verify finite loss & gradients without mutating weights."""
    was_training = bool(model.training)
    model.train()
    f_params = _get_callable_params(model.forward)
    B = max(1, int(batch_size))
    T = max(8, int(seq_len))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    lo_id = 1 if vocab_size > 2 else 0
    x = torch.randint(lo_id, vocab_size, (B, T), generator=gen, dtype=torch.long).to(device)
    y = torch.randint(lo_id, vocab_size, (B, T), generator=gen, dtype=torch.long).to(device)

    call_kw: dict[str, Any] = {}
    if "record_stats" in f_params:
        call_kw["record_stats"] = False
    if "doc_id" in f_params:
        call_kw["doc_id"] = torch.zeros((B, T), dtype=torch.int32, device=device)
    if "reset_mask" in f_params:
        rst = torch.zeros((B, T), dtype=torch.bool, device=device)
        rst[:, 0] = True
        call_kw["reset_mask"] = rst

    loss_val = float("nan")
    grad_norm_val = float("nan")
    grads_count = 0
    nonfinite_grads: list[str] = []

    try:
        for p in model.parameters():
            p.grad = None
        with preserve_model_probes(model):
            _, loss = _unpack_logits_loss(model(x, y, **call_kw))
            if loss is None:
                return {"passed": False, "error": "model.forward(x, y) returned loss=None"}
            loss_val = float(loss.detach().float().item())
            if not math.isfinite(loss_val):
                return {"passed": False, "loss": loss_val, "error": f"non-finite loss={loss_val}"}
            loss.backward()

            grad_sq = 0.0
            for name, p in model.named_parameters():
                if p.grad is None:
                    continue
                grads_count += 1
                g = p.grad.detach()
                if not bool(torch.isfinite(g).all().item()):
                    nonfinite_grads.append(name)
                else:
                    gn_i = float(torch.linalg.vector_norm(g.float()).item())
                    grad_sq += gn_i * gn_i
            grad_norm_val = math.sqrt(grad_sq)
    finally:
        for p in model.parameters():
            p.grad = None
        model.train(was_training)

    passed = bool(
        math.isfinite(loss_val)
        and grads_count > 0
        and not nonfinite_grads
        and math.isfinite(grad_norm_val)
    )
    return {
        "passed": passed,
        "batch_size": B,
        "seq_len": T,
        "loss": loss_val,
        "grad_norm": grad_norm_val,
        "grads_populated": grads_count,
        "nonfinite_grads": nonfinite_grads,
    }


# ---------------------------------------------------------------------------
# Gate 5: Batch=1 streaming prefill + step_decode equivalence check
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_streaming_b1_parity(
    model: nn.Module,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    vocab_size: int,
    seq_len: int = 32,
    split: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify `batch=1` `prefill(x[:, :split]) + step_decode` matches full `forward(x)`."""
    has_prefill = hasattr(model, "prefill") and callable(model.prefill)
    has_step = hasattr(model, "step_decode") and callable(model.step_decode)
    if not (has_prefill and has_step):
        return {
            "passed": True,
            "skipped": True,
            "reason": "model does not expose prefill + step_decode",
        }

    was_training = bool(model.training)
    model.eval()
    f_params = _get_callable_params(model.forward)
    p_params = _get_callable_params(model.prefill)
    s_params = _get_callable_params(model.step_decode)

    T = max(12, int(seq_len))
    eff_split = int(split) if split is not None else max(4, T - 4)
    eff_split = max(2, min(T - 2, eff_split))

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31)
    lo_id = 1 if vocab_size > 2 else 0
    x = torch.randint(lo_id, vocab_size, (1, T), generator=gen, dtype=torch.long).to(device)
    doc_id = torch.zeros((1, T), dtype=torch.int32, device=device)
    if T - eff_split >= 3:
        doc_id[:, eff_split + 1 :] = 1  # exercise mid-decode document boundary reset

    is_lowp = compute_dtype in (torch.bfloat16, torch.float16) or any(
        p.dtype in (torch.bfloat16, torch.float16) for p in model.parameters()
    )
    use_fixed_loop = is_lowp and ("loop_steps" in f_params) and ("loop_steps" in p_params) and ("loop_steps" in s_params)

    fwd_kw: dict[str, Any] = {}
    pre_kw: dict[str, Any] = {}
    stp_kw: dict[str, Any] = {}
    if "record_stats" in f_params:
        fwd_kw["record_stats"] = False
    if "doc_id" in f_params and "doc_id" in p_params and "doc_id" in s_params:
        fwd_kw["doc_id"] = doc_id
        pre_kw["doc_id"] = doc_id[:, :eff_split]
    if use_fixed_loop:
        fwd_kw["loop_steps"] = 2
        pre_kw["loop_steps"] = 2
        stp_kw["loop_steps"] = 2

    try:
        with preserve_model_probes(model):
            logits_full, _ = _unpack_logits_loss(model(x, **fwd_kw))
            if logits_full is None:
                return {"passed": False, "error": "model.forward(x) returned logits=None"}

            l_pre, state = model.prefill(x[:, :eff_split], **pre_kw)
            chunks = [l_pre]
            for t in range(eff_split, T):
                step_call_kw = dict(stp_kw)
                if "doc_id" in s_params and "doc_id" in fwd_kw:
                    step_call_kw["doc_id"] = doc_id[:, t : t + 1]
                lt, state = model.step_decode(x[:, t : t + 1], state, **step_call_kw)
                chunks.append(lt)
            logits_stream = torch.cat(chunks, dim=1)
    finally:
        model.train(was_training)

    diff = (logits_stream.detach().float() - logits_full.detach().float()).abs()
    all_finite = bool(
        torch.isfinite(logits_full).all().item() and torch.isfinite(logits_stream).all().item()
    )
    prefill_max = float(diff[:, :eff_split].max().item())
    decode_max = float(diff[:, eff_split:].max().item())
    full_max = float(diff.max().item())
    full_mean = float(diff.mean().item())

    if is_lowp:
        max_tol, mean_tol = 0.10, 0.015
        passed = bool(all_finite and full_max < max_tol and full_mean < mean_tol)
    else:
        max_tol, mean_tol = 1e-3, 1e-4
        passed = bool(all_finite and full_max < max_tol)

    return {
        "passed": passed,
        "skipped": False,
        "seq_len": T,
        "split": eff_split,
        "fixed_loop_steps": 2 if use_fixed_loop else None,
        "max_tol": max_tol,
        "mean_tol": mean_tol,
        "prefill_max_diff": prefill_max,
        "decode_max_diff": decode_max,
        "full_max_diff": full_max,
        "full_mean_diff": full_mean,
        "all_finite": all_finite,
    }


# ---------------------------------------------------------------------------
# Extra gate normalization (mirrors F:\agi celltype_core/preflight.py)
# ---------------------------------------------------------------------------

def _merge_extra_preflight_gates(extra_res: Any) -> tuple[dict[str, bool], dict[str, Any]]:
    """Normalize return payload from `ModelSpec.preflight_gates_fn` into `(gates_dict, details_dict)`."""
    if not isinstance(extra_res, Mapping):
        return {}, {}
    if isinstance(extra_res.get("gates"), Mapping):
        gates = {str(k): bool(v) for k, v in extra_res["gates"].items()}
        details = (
            dict(extra_res["details"])
            if isinstance(extra_res.get("details"), Mapping)
            else {str(k): v for k, v in extra_res.items() if k != "gates"}
        )
        return gates, details

    gates: dict[str, bool] = {}
    for k, v in extra_res.items():
        if k in ("details", "ok", "passed"):
            continue
        if isinstance(v, bool):
            gates[str(k)] = v
        elif isinstance(v, Mapping) and "passed" in v:
            gates[str(k)] = bool(v["passed"])
    if not gates and "passed" in extra_res:
        gates["gate_extra_preflight"] = bool(extra_res["passed"])
    return gates, {str(k): v for k, v in extra_res.items()}


# ---------------------------------------------------------------------------
# Main Stage-0 entry point: run_preflight
# ---------------------------------------------------------------------------

def run_preflight(
    model_or_spec: nn.Module | ModelSpec | str | Any,
    cfg: Any = None,
    *,
    device: str | torch.device | None = None,
    compute_dtype: torch.dtype | None = None,
    expected_param_ledger: Mapping[str, int] | None = None,
    check_kernels: bool | None = None,
    offline_kernels: bool = False,
    kernel_head_dim: int | None = None,
    kernel_arch: Any = None,
    kernel_names: Sequence[str] | None = None,
    check_causality: bool = True,
    check_one_step: bool = True,
    check_streaming: bool | None = None,
    seq_len: int = 32,
    batch_size: int = 2,
    stream_split: int | None = None,
    seed: int = 2026,
    strict: bool = False,
    verbose: bool = False,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete Stage-0 preflight gate battery for any Loop-Omni or registered architecture.

    Args:
        model_or_spec: Instantiated `nn.Module`, `ModelSpec`, architecture name in
            `MODEL_REGISTRY`, or `Config`/`ModelConfig`.
        cfg: Optional `Config` / `ModelConfig` (required if `model_or_spec` is not an `nn.Module`).
        device: Target device (`"auto"`, `"cpu"`, `"cuda"`, or `torch.device`).
        compute_dtype: Optional dtype override.
        expected_param_ledger: Optional exact expected parameter counts dict.
        check_kernels: Whether to run `assert_zero_spill` (default: auto-enabled on CUDA for
            non-GPT models, or whenever `offline_kernels=True`).
        offline_kernels: Use pure-CPU NVRTC + ELF64 `.cubin` spill verification instead of online GPU.
        kernel_head_dim: Head dim for NVRTC kernel probe (defaults to model head_dim or 64).
        kernel_arch: Target SM architecture for offline kernel compilation (e.g. `"sm_89"`).
        kernel_names: Optional subset of kernel names in `KERNEL_REGISTRY`.
        check_causality: Run end-to-end prefix invariance causal zero-leakage gate.
        check_one_step: Run 1-step forward + backward finiteness gate (leaves weights untouched).
        check_streaming: Run `batch=1` streaming `prefill + step_decode` parity gate
            (default: auto-enabled when model exposes `prefill` + `step_decode` or `spec.supports_streaming`).
        seq_len: Sequence length for synthetic preflight batches (clamped to model `sequence_len`).
        batch_size: Batch size for 1-step forward+backward check.
        stream_split: Optional prefill split index for streaming parity check.
        seed: Deterministic seed for synthetic probes.
        strict: If `True`, raise `PreflightError` when any gate fails.
        verbose: Print concise per-gate pass/fail lines.
        extra_kwargs: Extra keyword arguments forwarded to `ModelSpec.preflight_gates_fn`.

    Returns:
        JSON-serializable report dict containing `ok`, `passed`, `gates`, `failed_gates`, and `details`.
    """
    t0 = time.perf_counter()
    model, spec, arch_name = _resolve_model_and_spec(
        model_or_spec,
        cfg,
        device=device,
        compute_dtype=compute_dtype,
    )
    dev, eff_dt = _infer_device_and_dtype(model, device=device, compute_dtype=compute_dtype)
    vocab_size = _infer_vocab_size(model, cfg)
    max_seq = _infer_max_seq_len(model, cfg)
    eff_seq = max(8, min(int(seq_len), max_seq))
    eff_hd = kernel_head_dim if kernel_head_dim is not None else _infer_head_dim(model, cfg)

    gates: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 1. Parameter ledger & finiteness
    train_opt = str(getattr(getattr(cfg, "train", None), "optimizer", "") or "").lower()
    should_check_optim = bool(
        (train_opt == "normuon")
        or (spec is not None and spec.name != "gpt" and train_opt != "adamw")
    )
    ledger_rep = verify_param_ledger(
        model,
        spec=spec,
        expected_ledger=expected_param_ledger,
        check_optim_policy=should_check_optim,
    )
    gates["gate_param_ledger"] = bool(ledger_rep["passed"])
    details["param_ledger"] = ledger_rep

    # 2. NVRTC zero-spill gate
    if check_kernels is None:
        run_kernels = bool(
            offline_kernels
            or (dev.type == "cuda" and (spec is None or spec.name != "gpt"))
        )
    else:
        run_kernels = bool(check_kernels)

    if run_kernels:
        eff_knames = kernel_names
        if eff_knames is None and spec is not None:
            spec_knames = spec.extra.get("kernel_names")
            if isinstance(spec_knames, (list, tuple)):
                eff_knames = tuple(str(x) for x in spec_knames)
        k_rep = verify_zero_spill_kernels(
            head_dim=eff_hd,
            arch=kernel_arch,
            offline=offline_kernels,
            names=eff_knames,
        )
        gates["gate_zero_spill"] = bool(k_rep["passed"])
        details["zero_spill"] = k_rep
    else:
        details["zero_spill"] = {"skipped": True, "reason": "disabled or CPU/GPT baseline"}

    # 3. Causal zero-leakage gate
    if check_causality:
        causal_rep = verify_causal_zero_leak(
            model,
            device=dev,
            compute_dtype=eff_dt,
            vocab_size=vocab_size,
            seq_len=eff_seq,
            seed=seed,
        )
        gates["gate_causal_zero_leak"] = bool(causal_rep["passed"])
        details["causal_zero_leak"] = causal_rep
    else:
        details["causal_zero_leak"] = {"skipped": True}

    # 4. 1-step forward + backward finiteness gate
    if check_one_step:
        step_rep = verify_one_step_fwd_bwd(
            model,
            device=dev,
            vocab_size=vocab_size,
            batch_size=batch_size,
            seq_len=eff_seq,
            seed=seed,
        )
        gates["gate_one_step_fwd_bwd"] = bool(step_rep["passed"])
        details["one_step_fwd_bwd"] = step_rep
    else:
        details["one_step_fwd_bwd"] = {"skipped": True}

    # 5. Batch=1 streaming equivalence gate
    if check_streaming is None:
        has_stream_api = (
            hasattr(model, "prefill")
            and callable(model.prefill)
            and hasattr(model, "step_decode")
            and callable(model.step_decode)
        )
        run_stream = bool(has_stream_api or (spec is not None and spec.supports_streaming))
    else:
        run_stream = bool(check_streaming)

    if run_stream:
        stream_rep = verify_streaming_b1_parity(
            model,
            device=dev,
            compute_dtype=eff_dt,
            vocab_size=vocab_size,
            seq_len=eff_seq,
            split=stream_split,
            seed=seed,
        )
        if not stream_rep.get("skipped", False):
            gates["gate_streaming_b1_parity"] = bool(stream_rep["passed"])
        details["streaming_b1_parity"] = stream_rep
    else:
        details["streaming_b1_parity"] = {"skipped": True}

    # 6. ModelSpec.preflight_gates_fn extension hook
    if spec is not None and spec.preflight_gates_fn is not None:
        hook_kw: dict[str, Any] = {
            "model": model,
            "cfg": cfg,
            "spec": spec,
            "device": dev,
            "compute_dtype": eff_dt,
            "vocab_size": vocab_size,
            "seq_len": eff_seq,
            "seed": seed,
            "verbose": verbose,
        }
        if extra_kwargs:
            hook_kw.update(extra_kwargs)
        raw_extra = call_with_supported_kwargs(spec.preflight_gates_fn, **hook_kw)
        extra_gates, extra_details = _merge_extra_preflight_gates(raw_extra)
        gates.update(extra_gates)
        details["extra"] = extra_details

    failed_gates = [g for g, ok in gates.items() if not ok]
    all_ok = len(failed_gates) == 0
    wall_sec = float(time.perf_counter() - t0)

    report = json_sanitize({
        "ok": all_ok,
        "passed": all_ok,
        "arch": arch_name,
        "device": str(dev),
        "dtype": str(eff_dt),
        "gates": gates,
        "failed_gates": failed_gates,
        "details": details,
        "wall_sec": round(wall_sec, 4),
    })

    if verbose:
        status = "PASS" if all_ok else f"FAIL ({', '.join(failed_gates)})"
        print(f"[preflight] arch={arch_name} dev={dev} dt={eff_dt} -> {status} ({wall_sec:.2f}s)")
        for gname, gok in gates.items():
            print(f"  - {gname}: {'PASS' if gok else 'FAIL'}")

    if strict and not all_ok:
        raise PreflightError(failed_gates, report)

    return report


__all__ = [
    "PreflightError",
    "run_preflight",
    "verify_causal_zero_leak",
    "verify_one_step_fwd_bwd",
    "verify_param_ledger",
    "verify_streaming_b1_parity",
    "verify_zero_spill_kernels",
]
