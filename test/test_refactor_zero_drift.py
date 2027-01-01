# -*- coding: utf-8 -*-
"""Stage-0 zero-drift golden fingerprint gate & static contract tests for `src/loop_omni/`.

Verifies:
1. `src/loop_omni/__init__.py` PEP 562 lazy exports (strict zero eager `torch`/NVRTC import).
2. `src/loop_omni/spec.py` flat frozen contracts (`OptimPolicy`, `ModelSpec`, `ProbeSpec`,
   `ArmSpec`, `TrainHooks`), `validate_compatibility`, `call_with_supported_kwargs`,
   `json_sanitize`, `atomic_write_text`, `atomic_write_json`, and 100% `OptimPolicy` vs
   `src/optim.py` classification parity on the 200M v0.4.0 model.
3. Frozen pre-refactor golden fingerprint (`test/golden_v040_fingerprint.json`):
   (a) 200M `LoopOmniV4Model` (`seed=42`, `enable_multimodal=True`, `enable_sleep=True`)
       exact param ledger (`total=211,830,213`, `waking=200,013,751`, `sleep=11,816,462`),
       exact ordered `state_dict()` keys, and bit-exact per-tensor `(shape, dtype, sha256)`.
   (b) `NorMuon` 6-group exact ledger + per-group parameter membership SHA-256
       (`enable_sleep=False` and `True`) and `classify_sleep_param_6grp`
       (`136` matrices / `196,543,488` params + exact 136-entry mapping).
   (c) 5 active NVRTC modules (`fused_ops_nvrtc`, `kda_plus_v4_nvrtc`,
       `slot_mha_v4_nvrtc`, `moe_nvrtc`, `pkm_nvrtc`) CUDA C++ source SHA-256.
   (d) 50M-width deterministic multimodal + multi-doc + `kda_carry_state` (`B=2, T=64`,
       `d=256, H=4`, `seed=1234`) GPU FP32 & BF16 bit-exact forward `(logits, loss, carry)`,
       streaming `prefill + step_decode`, backward key gradients, and post-`post_step()`
       controller scalars & EMA buffers.

Running pytest NEVER mutates `test/golden_v040_fingerprint.json`.
To regenerate the golden baseline intentionally (only before Stage 1 refactoring):
    python -B test/test_refactor_zero_drift.py --write-golden
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

# Lock deterministic cuBLAS workspace before torch initializes cuBLAS handles.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLDEN_PATH = ROOT / "test" / "golden_v040_fingerprint.json"
CONFIG_200M_REL = "configs/loop-omni-200m-v0.4.0-20b.json"

ACTIVE_NVRTC_MODULES: tuple[str, ...] = (
    "src.fused_ops_nvrtc",
    "src.kda_plus_v4_nvrtc",
    "src.slot_mha_v4_nvrtc",
    "src.moe_nvrtc",
    "src.pkm_nvrtc",
)

# Buffers updated via hardware fp32 atomicAdd inside `pkm_nvrtc` forward kernel.
# All other 48 controller/EMA/bias buffers are strictly zero-atomicAdd bit-exact.
_ATOMIC_POST_STEP_BUFFERS: frozenset[str] = frozenset({
    "dyn_pkm.q_mean_pre",
    "dyn_pkm.q_mean_core",
})

# Structurally deterministic zero-atomicAdd backward parameter roots (downstream of
# `slot_mha_v4_nvrtc` dK/dV/dE_anchor & `pkm_nvrtc` dValues atomicAdd reductions).
_FP32_EXACT_GRAD_PREFIXES: tuple[str, ...] = (
    "coda.",
    "core.1.",
    "core.2.",
    "core.3.",
    "core.0.moe.",
    "core.0.post_attn_norm.",
    "core.0.pre_mlp_norm.",
    "core.0.post_mlp_norm.",
    "core.0.attn.wo.",
    "norm_f.",
    "skip_norm.",
    "w_loop.",
    "w_loop_meta",
    "raw_alpha_loop",
    "raw_w_beta_loop",
)

# In BF16, only parameters whose gradients are directly accumulated via fp32 atomicAdd
# inside `slot_mha_v4_nvrtc` / `pkm_nvrtc` backward kernels exhibit ~1e-10 ULP jitter;
# all remaining 286 parameters across every subsystem (embed, vision, audio, prelude,
# core, coda, LoopGate, DynPKM) are 100% bit-exact.
_BF16_ATOMIC_GRAD_NAMES: frozenset[str] = frozenset({
    "core.0.attn.ssmax_gamma",
    "core.0.attn.sink_sigma",
    "core.0.attn.w_w.weight",
    "core.0.attn.w_w.bias",
    "core.0.attn.theta_raw",
    "core.0.attn.beta0",
    "core.0.attn.beta1",
    "core.0.attn.wk.weight",
    "core.0.attn.wv.weight",
    "dyn_pkm.values.weight",
})

# Subset of controller scalar & EMA buffers that MUST always be present and bit-exact.
REQUIRED_CONTROLLER_BUFFERS: tuple[str, ...] = (
    "b_ctrl_loop",
    "tau_cold",
    "tau_hot",
    "tau_bw",
    "loop_h_mean_ema",
    "loop_dh_mean_ema",
    "loop_rel_mean_ema",
    "loop_z0_mean_ema",
    "loop_z0_var_ema",
    "loop_zr_mean_ema",
    "loop_zr_var_ema",
    "loop_g_ce_ema",
    "loop_g_c_ema",
    "lambda_loop",
    "_opt_step",
    "core.0.attn.k_var_ema",
    "core.0.attn.slot_var_ema",
)


# ---------------------------------------------------------------------------
# Deterministic helpers & tensor hashing
# ---------------------------------------------------------------------------

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_strings(items: list[str]) -> str:
    return _sha256_bytes("\n".join(items).encode("utf-8"))


def _tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return _sha256_bytes(raw)


def _tensor_exact_record(t: torch.Tensor, *, include_values_le: int = 0) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "shape": [int(s) for s in t.shape],
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
        "sha256": _tensor_sha256(t),
    }
    if include_values_le > 0 and t.numel() <= include_values_le:
        vals = t.detach().cpu().to(torch.float64).reshape(-1).tolist()
        rec["values"] = [float(v) for v in vals]
    return rec


def _tensor_approx_record(t: torch.Tensor) -> dict[str, Any]:
    flat = t.detach().cpu().to(torch.float64).reshape(-1)
    l2 = float(torch.linalg.vector_norm(flat).item()) if flat.numel() > 0 else 0.0
    total = float(flat.sum().item()) if flat.numel() > 0 else 0.0
    abs_max = float(flat.abs().max().item()) if flat.numel() > 0 else 0.0
    head8 = [float(v) for v in flat[:8].tolist()]
    return {
        "shape": [int(s) for s in t.shape],
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
        "l2_norm": l2,
        "sum": total,
        "abs_max": abs_max,
        "head8": head8,
    }


def _hash_nested_carry(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return _tensor_exact_record(obj)
    if isinstance(obj, dict):
        return {str(k): _hash_nested_carry(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_hash_nested_carry(v) for v in obj]
    return obj


@contextmanager
def _deterministic_cuda_ctx():
    """Enable strict bit-exact CUDA/cuBLAS/cuDNN determinism and restore all flags on exit."""
    prev_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_bf16_red = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    prev_fp16_red = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    prev_cpu_rng = torch.get_rng_state()
    prev_cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    try:
        yield
    finally:
        if prev_cublas is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prev_cublas
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev_bf16_red
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_fp16_red
        torch.set_rng_state(prev_cpu_rng)
        if prev_cuda_rng is not None:
            torch.cuda.set_rng_state_all(prev_cuda_rng)


# ---------------------------------------------------------------------------
# Collectors (shared identically between baseline capture & verification)
# ---------------------------------------------------------------------------

def _build_200m_v040_model(seed: int = 42):
    from src.config import load_config
    from src.loop_omni_v4 import build_loop_omni_v4_model

    prev_cpu_rng = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        cfg = load_config(ROOT / CONFIG_200M_REL)
        cfg.model.vocab_size = 65536
        cfg.model.loop_omni_v4["enable_multimodal"] = True
        cfg.model.loop_omni_v4["enable_sleep"] = True
        model = build_loop_omni_v4_model(cfg.model, compute_dtype=torch.float32)
        model.init_weights()
        return model, cfg
    finally:
        torch.set_rng_state(prev_cpu_rng)


def collect_200m_model_fingerprint(model: Any) -> dict[str, Any]:
    sd = model.state_dict()
    keys = list(sd.keys())
    tensors = {k: _tensor_exact_record(sd[k]) for k in keys}
    return {
        "seed": 42,
        "vocab_size": int(model.cfg.vocab_size),
        "enable_multimodal": bool(model.cfg.enable_multimodal),
        "enable_sleep": bool(model.cfg.enable_sleep),
        "num_params": int(model.num_params()),
        "num_scaling_params": int(model.num_scaling_params()),
        "param_ledger": {k: int(v) for k, v in model.param_ledger().items()},
        "state_dict_count": len(keys),
        "state_dict_keys": keys,
        "state_dict_tensors": tensors,
    }


def collect_optimizer_and_sleep_fingerprint(model: Any, cfg: Any) -> dict[str, Any]:
    from src.optim import build_optimizer, optimizer_group_ledger
    from src.sleep_v4 import SLEEP_FUNC_GROUPS, classify_sleep_param_6grp

    name_by_id = {id(p): n for n, p in model.named_parameters()}
    prev_sleep = bool(model.cfg.enable_sleep)
    normuon_ledgers: dict[str, Any] = {}
    try:
        for sleep_flag, key in ((False, "enable_sleep_false"), (True, "enable_sleep_true")):
            model.set_stage_flags(enable_sleep=sleep_flag)
            opt = build_optimizer(model, cfg.train)
            rows = optimizer_group_ledger(opt)
            enriched_rows: list[dict[str, Any]] = []
            for g, row in zip(opt.param_groups, rows):
                pnames = [name_by_id[id(p)] for p in g["params"]]
                enriched = dict(row)
                enriched["param_names_sha256"] = _sha256_strings(pnames)
                enriched_rows.append(enriched)
            normuon_ledgers[key] = {
                "total_tensors": sum(int(r["tensors"]) for r in enriched_rows),
                "total_params": sum(int(r["params"]) for r in enriched_rows),
                "groups": enriched_rows,
            }
    finally:
        model.set_stage_flags(enable_sleep=prev_sleep)

    param_group_map: dict[str, str] = {}
    summary: dict[str, dict[str, int]] = {
        g: {"matrices": 0, "params": 0} for g in SLEEP_FUNC_GROUPS
    }
    for name, p in model.named_parameters():
        grp = classify_sleep_param_6grp(name, p)
        if grp is not None:
            param_group_map[name] = grp
            summary[grp]["matrices"] += 1
            summary[grp]["params"] += int(p.numel())

    return {
        "normuon_ledgers": normuon_ledgers,
        "sleep_6grp": {
            "total_matrices": len(param_group_map),
            "total_params": sum(v["params"] for v in summary.values()),
            "group_summary": summary,
            "param_group_map": param_group_map,
        },
    }


def collect_nvrtc_cuda_sources_fingerprint() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mod_name in ACTIVE_NVRTC_MODULES:
        mod = importlib.import_module(mod_name)
        sources: dict[str, dict[str, Any]] = {}
        combined_parts: list[str] = []
        for attr, val in sorted(vars(mod).items()):
            if attr.startswith("__") or not isinstance(val, str):
                continue
            if len(val) > 200 and any(
                tok in val for tok in ("__global__", "__device__", "__forceinline__", 'extern "C"')
            ):
                raw = val.encode("utf-8")
                h = _sha256_bytes(raw)
                sources[attr] = {"bytes": len(raw), "sha256": h}
                combined_parts.append(f"{attr}:{len(raw)}:{h}")
        if not sources:
            raise RuntimeError(f"No CUDA C++ source strings discovered in {mod_name}")
        out[mod_name] = {
            "source_count": len(sources),
            "combined_sha256": _sha256_strings(combined_parts),
            "sources": sources,
        }
    return out


def _build_50m_gpu_test_cfg():
    from src.config import DEFAULT_LOOP_OMNI_V4_PARAMS, ModelConfig

    params = dict(DEFAULT_LOOP_OMNI_V4_PARAMS)
    params.update({
        "prelude_layers": 3,
        "core_layers": 4,
        "coda_layers": 1,
        "kda_rank": 64,
        "d_raw": 128,
        "moe_shared_dim": 256,
        "moe_routed_pc": 8,
        "moe_routed_dim": 192,
        "moe_pc_topk": 2,
        "moe_core_shared_dim": 768,
        "moe_routed_core": 32,
        "moe_core_routed_dim": 128,
        "moe_core_topk": 4,
        "pkm_grid": 64,
        "pkm_key_dim": 64,
        "pkm_val_dim": 256,
        "pkm_topk": 8,
        "enable_multimodal": True,
        "enable_sleep": False,
        "enable_l2_fetch_gate": True,
        "enable_adaptive_l2_pages": True,
        "l2_page_size": 4,
        "l2_page_min_slots": 2,
        "l2_page_max_slots": 8,
        "l2_top_pages": 4,
        "loop_warmup_steps": 10,
        "slot_warmup_steps": 10,
        "page_warmup_steps": 10,
        "bw_warmup_steps": 10,
        "raw_drop_prob": 0.0,
    })
    return ModelConfig(
        depth=8,
        sequence_len=64,
        aspect_ratio=32,
        head_dim=64,
        n_kv_heads=None,
        vocab_size=512,
        n_embd=256,
        n_head=4,
        n_head_kv=4,
        arch="loop_omni_v4",
        loop_omni_v4=params,
    )


def _is_exact_grad(name: str, dtype_name: str) -> bool:
    if dtype_name == "bf16":
        return name not in _BF16_ATOMIC_GRAD_NAMES
    return any(name == pfx or name.startswith(pfx) for pfx in _FP32_EXACT_GRAD_PREFIXES)


def collect_gpu_50m_fingerprint(dtype_name: str) -> dict[str, Any]:
    """Run deterministic 50M-width multimodal + multi-doc + kda_carry_state GPU scenario."""
    from src.loop_omni_v4 import build_loop_omni_v4_model

    if dtype_name == "fp32":
        dtype = torch.float32
    elif dtype_name == "bf16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported dtype_name={dtype_name!r}")

    B, T, stream_split = 2, 64, 58
    dev = torch.device("cuda")

    with _deterministic_cuda_ctx():
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        mc = _build_50m_gpu_test_cfg()
        model = build_loop_omni_v4_model(mc, compute_dtype=dtype).to(dev)
        model.init_weights()
        with torch.no_grad():
            # Force multiple L1 slots, adaptive L2 pages, and VOI cold fetches within T=64
            model.tau_cold.fill_(0.7)
            model.tau_hot.fill_(0.8)
            model.tau_bw.fill_(-4.0)
            model.refresh_bf16_shadows()

        def _make_mm_chunk(seed_offset: int) -> dict[str, torch.Tensor]:
            torch.manual_seed(1234 + seed_offset)
            torch.cuda.manual_seed_all(1234 + seed_offset)
            idx = torch.randint(1, 512, (B, T), device=dev)
            tgt = torch.randint(1, 512, (B, T), device=dev)
            doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
            doc_id[0, 32:] = 1
            doc_id[1, 20:44] = 1
            doc_id[1, 44:60] = 2
            doc_id[1, 60:] = 3  # mid-decode doc boundary for step_decode!
            reset_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
            reset_mask[0, 32] = True
            reset_mask[1, 20] = True
            reset_mask[1, 44] = True
            reset_mask[1, 60] = True
            mod_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
            mod_id[:, 4:10] = 1   # 6 vision patches per row (12 total, 2x3 2D grid)
            mod_id[:, 14:18] = 2  # 4 audio tokens per row (8 total)
            tgt[:, 4:10] = -100
            tgt[:, 14:18] = -100
            frm_id = torch.full((B, T), -1, dtype=torch.int32, device=dev)
            frm_id[:, 4:10] = 0
            hp = torch.zeros((B, T), dtype=torch.int32, device=dev)
            wp = torch.zeros((B, T), dtype=torch.int32, device=dev)
            hp[:, 4:7] = 0
            hp[:, 7:10] = 1
            wp[:, 4:7] = torch.arange(3, device=dev, dtype=torch.int32)
            wp[:, 7:10] = torch.arange(3, device=dev, dtype=torch.int32)
            vp = torch.randint(0, 256, (12, 3, 16, 16), device=dev, dtype=torch.uint8)
            am = torch.randn(8, 80, 8, device=dev, dtype=torch.float16)
            aseg = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device=dev)
            return {
                "idx": idx,
                "tgt": tgt,
                "doc_id": doc_id,
                "reset_mask": reset_mask,
                "modality_id": mod_id,
                "frame_id": frm_id,
                "h_pos": hp,
                "w_pos": wp,
                "vision_patches": vp,
                "audio_mels": am,
                "audio_seg_id": aseg,
            }

        c0 = _make_mm_chunk(10)
        c1 = _make_mm_chunk(20)
        carry_mask = torch.tensor([True, False], dtype=torch.bool, device=dev)

        # 1. Eval forward on chunk 0 -> produce non-trivial kda_carry_state
        model.eval()
        with torch.no_grad():
            logits0, _, carry0 = model(
                c0["idx"],
                doc_id=c0["doc_id"],
                reset_mask=c0["reset_mask"],
                modality_id=c0["modality_id"],
                frame_id=c0["frame_id"],
                h_pos=c0["h_pos"],
                w_pos=c0["w_pos"],
                vision_patches=c0["vision_patches"],
                audio_mels=c0["audio_mels"],
                audio_seg_id=c0["audio_seg_id"],
                record_stats=False,
                return_kda_carry=True,
            )

            # 2. Eval forward on chunk 1 WITH kda_carry_state + mixed carry_mask=[True, False]
            logits1_eval, _, carry1_eval = model(
                c1["idx"],
                doc_id=c1["doc_id"],
                reset_mask=c1["reset_mask"],
                modality_id=c1["modality_id"],
                frame_id=c1["frame_id"],
                h_pos=c1["h_pos"],
                w_pos=c1["w_pos"],
                vision_patches=c1["vision_patches"],
                audio_mels=c1["audio_mels"],
                audio_seg_id=c1["audio_seg_id"],
                kda_carry_state=carry0,
                kda_carry_mask=carry_mask,
                record_stats=False,
                return_kda_carry=True,
            )

            # 3. Streaming prefill(T=58) + 6x step_decode crossing doc boundary at t=60
            idx_s = c1["idx"]
            doc_s = c1["doc_id"]
            l_pre, st = model.prefill(idx_s[:, :stream_split], doc_id=doc_s[:, :stream_split])
            dec_steps: list[torch.Tensor] = []
            for t in range(stream_split, T):
                lt, st = model.step_decode(idx_s[:, t : t + 1], st, doc_id=doc_s[:, t : t + 1])
                dec_steps.append(lt)
            l_dec = torch.cat(dec_steps, dim=1)
            l_stream = torch.cat([l_pre, l_dec], dim=1)

        # 4. Training forward (loss) + backward + post_step with kda_carry_state
        model.train()
        torch.manual_seed(1234 + 30)
        torch.cuda.manual_seed_all(1234 + 30)
        _, loss_tr, carry1_tr = model(
            c1["idx"],
            c1["tgt"],
            doc_id=c1["doc_id"],
            reset_mask=c1["reset_mask"],
            modality_id=c1["modality_id"],
            frame_id=c1["frame_id"],
            h_pos=c1["h_pos"],
            w_pos=c1["w_pos"],
            vision_patches=c1["vision_patches"],
            audio_mels=c1["audio_mels"],
            audio_seg_id=c1["audio_seg_id"],
            kda_carry_state=carry0,
            kda_carry_mask=carry_mask,
            record_stats=True,
            return_kda_carry=True,
        )
        loss_tr.backward()

        exact_grads: dict[str, dict[str, Any]] = {}
        atomic_grads: dict[str, dict[str, Any]] = {}
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if _is_exact_grad(name, dtype_name):
                exact_grads[name] = _tensor_exact_record(p.grad)
            else:
                atomic_grads[name] = _tensor_approx_record(p.grad)

        # 5. post_step() and capture ALL controller scalars, EMAs, and MoE/PKM biases
        model.post_step(lr_mult=1.0)
        exact_bufs: dict[str, dict[str, Any]] = {}
        atomic_bufs: dict[str, dict[str, Any]] = {}
        for bname, buf in model.named_buffers():
            if not any(
                key in bname
                for key in (
                    "b_ctrl_loop",
                    "tau_",
                    "loop_",
                    "lambda_loop",
                    "_opt_step",
                    "k_var_ema",
                    "slot_var_ema",
                    "bias",
                    "q_mean",
                )
            ):
                continue
            if bname in _ATOMIC_POST_STEP_BUFFERS:
                atomic_bufs[bname] = _tensor_approx_record(buf)
            else:
                exact_bufs[bname] = _tensor_exact_record(buf, include_values_le=16)

        torch.cuda.synchronize()
        return {
            "forward": {
                "logits_chunk0": _tensor_exact_record(logits0),
                "logits_chunk1_carry": _tensor_exact_record(logits1_eval),
                "kda_carry0": _hash_nested_carry(carry0),
                "kda_carry1_eval": _hash_nested_carry(carry1_eval),
                "kda_carry1_train": _hash_nested_carry(carry1_tr),
                "loss_train_carry": _tensor_exact_record(loss_tr, include_values_le=1),
            },
            "streaming": {
                "prefill_logits": _tensor_exact_record(l_pre),
                "decode_logits": _tensor_exact_record(l_dec),
                "full_stream_logits": _tensor_exact_record(l_stream),
            },
            "backward_exact_grads": exact_grads,
            "backward_atomic_grads": atomic_grads,
            "post_step_exact_buffers": exact_bufs,
            "post_step_atomic_buffers": atomic_bufs,
        }


def collect_full_golden_fingerprint() -> dict[str, Any]:
    """Collect the complete pre-refactor golden fingerprint with repeatability verification."""
    model_200m, cfg_200m = _build_200m_v040_model(seed=42)
    m200_fp = collect_200m_model_fingerprint(model_200m)
    opt_sleep_fp = collect_optimizer_and_sleep_fingerprint(model_200m, cfg_200m)
    del model_200m
    nvrtc_fp = collect_nvrtc_cuda_sources_fingerprint()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to capture golden_v040_fingerprint.json")

    gpu_results: dict[str, Any] = {}
    for dt_name in ("fp32", "bf16"):
        runs = [collect_gpu_50m_fingerprint(dt_name) for _ in range(3)]
        r0 = runs[0]
        # Verify 100% bit-exact repeatability across all 3 independent runs before saving!
        for run_idx, ri in enumerate(runs[1:], start=2):
            for section in ("forward", "streaming", "backward_exact_grads", "post_step_exact_buffers"):
                if r0[section] != ri[section]:
                    diffs = [
                        k for k in r0[section] if r0[section][k] != ri[section].get(k)
                    ]
                    raise RuntimeError(
                        f"Non-deterministic {dt_name}.{section} on run {run_idx}: {diffs[:10]}"
                    )
        gpu_results[dt_name] = r0

    return {
        "schema_version": "v0.4.0-golden-1",
        "meta": {
            "model_version": "0.4.0",
            "config_200m": CONFIG_200M_REL,
            "seed_200m": 42,
            "seed_gpu_50m": 1234,
            "torch_version": str(torch.__version__),
            "cuda_device": str(torch.cuda.get_device_name(0)),
            "determinism": {
                "cublas_workspace_config": ":4096:8",
                "use_deterministic_algorithms": True,
                "cudnn_deterministic": True,
                "cudnn_benchmark": False,
                "allow_tf32": False,
            },
        },
        "model_200m": m200_fp,
        "optimizer_and_sleep_200m": opt_sleep_fp,
        "nvrtc_cuda_sources": nvrtc_fp,
        "gpu_50m_multimodal_carry": {
            "config": {
                "B": 2,
                "T": 64,
                "d": 256,
                "H": 4,
                "head_dim": 64,
                "vocab_size": 512,
                "seed": 1234,
                "stream_split": 58,
            },
            "fp32": gpu_results["fp32"],
            "bf16": gpu_results["bf16"],
        },
    }


def _load_golden() -> dict[str, Any]:
    assert GOLDEN_PATH.is_file(), (
        f"Missing golden fingerprint file: {GOLDEN_PATH}. "
        "Generate with `python -B test/test_refactor_zero_drift.py --write-golden`."
    )
    raw_text = GOLDEN_PATH.read_text(encoding="utf-8")

    def _reject_nan(constant: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {constant!r} in {GOLDEN_PATH}")

    return json.loads(raw_text, parse_constant=_reject_nan)


def _assert_approx_record_close(
    label: str,
    actual: dict[str, Any],
    expected: dict[str, Any],
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> None:
    assert actual["shape"] == expected["shape"], f"{label}: shape mismatch"
    assert actual["dtype"] == expected["dtype"], f"{label}: dtype mismatch"
    assert actual["numel"] == expected["numel"], f"{label}: numel mismatch"
    for field_name in ("l2_norm", "sum", "abs_max"):
        a_val = float(actual[field_name])
        e_val = float(expected[field_name])
        assert math.isclose(a_val, e_val, rel_tol=rtol, abs_tol=atol), (
            f"{label}.{field_name}: actual={a_val:.12g} vs expected={e_val:.12g}"
        )
    assert len(actual["head8"]) == len(expected["head8"]), f"{label}: head8 length mismatch"
    for idx, (a_v, e_v) in enumerate(zip(actual["head8"], expected["head8"])):
        assert math.isclose(float(a_v), float(e_v), rel_tol=rtol, abs_tol=atol), (
            f"{label}.head8[{idx}]: actual={a_v:.12g} vs expected={e_v:.12g}"
        )


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden_data() -> dict[str, Any]:
    return _load_golden()


@pytest.fixture(scope="module")
def model_200m_and_cfg():
    return _build_200m_v040_model(seed=42)


# ---------------------------------------------------------------------------
# Section 1: Stage-0 `src/loop_omni/` lazy root & static contracts (CPU)
# ---------------------------------------------------------------------------

def test_loop_omni_lazy_init_zero_torch_import():
    """Importing `src.loop_omni` and all Stage-0 spec exports must NEVER load `torch` or NVRTC."""
    probe_code = (
        "import sys\n"
        "import src.loop_omni as lo\n"
        "from src.loop_omni import (\n"
        "    ArmSpec, ModelSpec, OptimPolicy, ProbeSpec, TrainHooks,\n"
        "    atomic_write_json, atomic_write_text, call_with_supported_kwargs,\n"
        "    json_sanitize, validate_compatibility,\n"
        ")\n"
        "assert 'torch' not in sys.modules, f'torch eagerly imported: {sorted(k for k in sys.modules if \"torch\" in k)}'\n"
        "assert not any('nvrtc' in k for k in sys.modules), 'nvrtc eagerly imported'\n"
        "assert 'ModelSpec' in dir(lo) and 'OptimPolicy' in lo.__all__\n"
        "try:\n"
        "    _ = lo.__getattr__('nonexistent_symbol_xyz')\n"
        "    raise AssertionError('Expected AttributeError')\n"
        "except AttributeError:\n"
        "    pass\n"
        "print('LAZY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_spec_contracts_immutability_and_helpers(tmp_path: Path):
    """Verify frozen dataclass immutability, compatibility checks, kwarg forwarding, and atomic I/O."""
    from dataclasses import FrozenInstanceError
    import numpy as np
    from src.loop_omni import (
        ArmSpec,
        ModelSpec,
        OptimPolicy,
        ProbeSpec,
        TrainHooks,
        atomic_write_json,
        atomic_write_text,
        call_with_supported_kwargs,
        json_sanitize,
        validate_compatibility,
    )

    pol = OptimPolicy(name="v4_test", core_lr_scale=0.5, strict_muon_isolation=True)
    with pytest.raises(FrozenInstanceError):
        pol.core_lr_scale = 0.25  # type: ignore[misc]
    pol2 = pol.with_overrides(core_lr_scale=0.25)
    assert pol.core_lr_scale == 0.5 and pol2.core_lr_scale == 0.25

    mspec = ModelSpec(
        name="loop_omni_v4",
        default_params={"prelude_layers": 3, "core_layers": 4, "coda_layers": 1},
        optim_policy=pol,
        supports_multimodal=True,
        supports_kda_carry=True,
        supports_sleep=True,
        supports_streaming=True,
    )
    assert mspec.arch == "loop_omni_v4"
    assert mspec.resolved_config_section == "loop_omni_v4"
    with pytest.raises(TypeError):
        mspec.default_params["prelude_layers"] = 99  # type: ignore[index]

    pspec_ok = ProbeSpec(name="mm_r0", requires_multimodal=True, requires_streaming=True)
    validate_compatibility(mspec, pspec_ok, cuda_available=True)

    mspec_text = mspec.with_overrides(supports_multimodal=False)
    with pytest.raises(ValueError, match="multimodal"):
        validate_compatibility(mspec_text, pspec_ok)

    arm = ArmSpec(
        name="tier1_32k_plan_a",
        model_overrides={"enable_adaptive_l2_pages": True},
        train_overrides={"long_seq_len": 32768, "long_book_ratio": 0.25},
        probe_suites=("val_bpb", "long_books", "l2_diag"),
    )
    assert arm.to_overrides_dict()["train"]["long_seq_len"] == 32768
    with pytest.raises(TypeError):
        arm.train_overrides["long_seq_len"] = 0  # type: ignore[index]

    hooks = TrainHooks(project_root=str(tmp_path), build_model_fn=lambda cfg: cfg)
    assert hooks.project_root == tmp_path
    assert hooks.resolve("take_eval_batches_fn", "fallback") == "fallback"
    assert hooks.resolve("project_root", Path(".")) == tmp_path

    # Signature-reflective call_with_supported_kwargs (incl. positional-only & **kwargs)
    def _fn_limited(a: int, /, b: int, *, c: int = 3) -> tuple[int, int, int]:
        return (a, b, c)

    assert call_with_supported_kwargs(_fn_limited, 1, b=2, c=4, a=999, ignored=123) == (1, 2, 4)

    def _fn_var(**kw: Any) -> dict[str, Any]:
        return kw

    assert call_with_supported_kwargs(_fn_var, x=1, y=2) == {"x": 1, "y": 2}

    # json_sanitize & atomic_write_json / atomic_write_text
    payload = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "path": tmp_path / "demo.json",
        "tensor": torch.tensor([1.0, float("nan")], dtype=torch.float32),
        "np_arr": np.array([1, 2], dtype=np.int64),
        "np_scalar": np.float32(3.5),
        "arm": arm,
    }
    sanitized = json_sanitize(payload)
    assert sanitized["nan"] is None and sanitized["inf"] is None and sanitized["ninf"] is None
    assert sanitized["tensor"] == [1.0, None]
    assert sanitized["np_arr"] == [1, 2]
    assert math.isclose(sanitized["np_scalar"], 3.5, rel_tol=1e-6)
    assert sanitized["arm"]["name"] == "tier1_32k_plan_a"

    txt_path = tmp_path / "sub" / "hello.txt"
    atomic_write_text(txt_path, "line1\nline2\n")
    raw_bytes = txt_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes
    assert raw_bytes == b"line1\nline2\n"

    js_path = tmp_path / "sub" / "out.json"
    atomic_write_json(js_path, payload)
    loaded = json.loads(js_path.read_text(encoding="utf-8"))
    assert loaded["nan"] is None and loaded["tensor"] == [1.0, None]
    assert not list((tmp_path / "sub").glob("*.tmp"))


def test_optim_policy_v4_matches_legacy_build_optimizer_200m(model_200m_and_cfg):
    """Verify `OptimPolicy.classify_param` matches `src/optim.py::build_optimizer` 100% on 200M v0.4.0."""
    from src.loop_omni.spec import OptimPolicy
    from src.optim import (
        V4_MUON_ALLOWED_LEAVES,
        _V4_CTRL_EXACT_SEGMENTS,
        _V4_FORBIDDEN_MUON_SEGMENTS,
        _is_norm_module,
        build_optimizer,
    )

    model, cfg = model_200m_and_cfg
    v4_policy = OptimPolicy(
        name="loop_omni_v4",
        muon_allowed_leaves=V4_MUON_ALLOWED_LEAVES,
        ctrl_exact_segments=_V4_CTRL_EXACT_SEGMENTS,
        forbidden_muon_segments=_V4_FORBIDDEN_MUON_SEGMENTS,
        core_lr_scale=float(model.cfg.core_lr_scale),
        adamw_lr_scale=float(model.cfg.adamw_lr_scale),
        pkm_table_lr_scale=float(model.cfg.pkm_table_lr_scale),
        adamw_eps=float(model.cfg.adamw_eps),
        strict_muon_isolation=True,
    )

    embed_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.Embedding)
        for p in m.parameters(recurse=False)
    }
    norm_ids = {
        id(p)
        for m in model.modules()
        if _is_norm_module(m)
        for p in m.parameters(recurse=False)
    }
    conv_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d))
        for p in m.parameters(recurse=False)
    }

    prev_sleep = bool(model.cfg.enable_sleep)
    try:
        for sleep_flag in (False, True):
            model.set_stage_flags(enable_sleep=sleep_flag)
            opt = build_optimizer(model, cfg.train)
            legacy_group_by_id: dict[int, str] = {}
            for g in opt.param_groups:
                for p in g["params"]:
                    legacy_group_by_id[id(p)] = g["name"]

            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                got = v4_policy.classify_param(
                    name,
                    p,
                    is_embedding_module=(id(p) in embed_ids),
                    is_norm_module=(id(p) in norm_ids),
                    is_conv_module=(id(p) in conv_ids),
                )
                exp = legacy_group_by_id[id(p)]
                assert got == exp, (
                    f"OptimPolicy mismatch on {name} (enable_sleep={sleep_flag}): "
                    f"policy={got!r} vs legacy={exp!r}"
                )
                if got.startswith("muon_"):
                    assert v4_policy.is_muon_allowed(name, p), f"Whitelist rejected {name}"
                    assert not v4_policy.is_muon_forbidden(
                        name,
                        p,
                        is_embedding_module=(id(p) in embed_ids),
                        is_norm_module=(id(p) in norm_ids),
                        is_conv_module=(id(p) in conv_ids),
                    ), f"Isolation rejected {name}"
    finally:
        model.set_stage_flags(enable_sleep=prev_sleep)


# ---------------------------------------------------------------------------
# Section 2: Golden Fingerprint Gates (a), (b), (c) — CPU static exact checks
# ---------------------------------------------------------------------------

def test_golden_v040_200m_param_ledger_and_state_dict_sha256(
    golden_data: dict[str, Any],
    model_200m_and_cfg,
):
    """Gate (a): 200M LoopOmniV4Model exact ledger (211,830,213) & bit-exact state_dict SHA-256."""
    model, _ = model_200m_and_cfg
    expected = golden_data["model_200m"]
    actual = collect_200m_model_fingerprint(model)

    assert actual["num_params"] == 211_830_213 == expected["num_params"]
    assert actual["num_scaling_params"] == 178_275_781 == expected["num_scaling_params"]
    assert actual["param_ledger"]["total"] == 211_830_213
    assert actual["param_ledger"]["waking"] == 200_013_751
    assert actual["param_ledger"]["sleep"] == 11_816_462
    assert actual["param_ledger"] == expected["param_ledger"]

    assert actual["state_dict_keys"] == expected["state_dict_keys"], (
        "state_dict() key list or ordering drifted!"
    )
    mismatches: list[str] = []
    for k in expected["state_dict_keys"]:
        if actual["state_dict_tensors"][k] != expected["state_dict_tensors"][k]:
            mismatches.append(k)
    assert not mismatches, (
        f"{len(mismatches)} state_dict tensors drifted from golden SHA-256: {mismatches[:10]}"
    )


def test_golden_v040_normuon_6grp_and_sleep_6grp_ledger(
    golden_data: dict[str, Any],
    model_200m_and_cfg,
):
    """Gate (b): NorMuon 6-group ledgers (sleep=False/True) & classify_sleep_param_6grp (136/196,543,488)."""
    model, cfg = model_200m_and_cfg
    expected = golden_data["optimizer_and_sleep_200m"]
    actual = collect_optimizer_and_sleep_fingerprint(model, cfg)

    assert actual["normuon_ledgers"]["enable_sleep_false"]["total_params"] == 200_013_751
    assert actual["normuon_ledgers"]["enable_sleep_true"]["total_params"] == 211_830_213
    assert actual["normuon_ledgers"] == expected["normuon_ledgers"]

    assert actual["sleep_6grp"]["total_matrices"] == 136
    assert actual["sleep_6grp"]["total_params"] == 196_543_488
    assert actual["sleep_6grp"] == expected["sleep_6grp"]


def test_golden_v040_nvrtc_cuda_sources_sha256(golden_data: dict[str, Any]):
    """Gate (c): 5 active NVRTC modules CUDA C++ source strings must remain 0-byte drifted."""
    expected = golden_data["nvrtc_cuda_sources"]
    actual = collect_nvrtc_cuda_sources_fingerprint()

    assert set(actual.keys()) == set(ACTIVE_NVRTC_MODULES) == set(expected.keys())
    for mod_name in ACTIVE_NVRTC_MODULES:
        assert actual[mod_name] == expected[mod_name], (
            f"CUDA C++ source drift detected in {mod_name}!"
        )


# ---------------------------------------------------------------------------
# Section 3: Golden Fingerprint Gate (d) — GPU FP32 & BF16 bit-exact checks
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_golden_v040_gpu_multimodal_carry_bit_exact(
    golden_data: dict[str, Any],
    dtype_name: str,
):
    """Gate (d): 50M-width multimodal + multi-doc + kda_carry_state GPU bit-exact numerical check."""
    golden_before_sha = _sha256_bytes(GOLDEN_PATH.read_bytes())
    expected = golden_data["gpu_50m_multimodal_carry"][dtype_name]
    actual = collect_gpu_50m_fingerprint(dtype_name)

    # 1. Forward (logits_chunk0, logits_chunk1_carry, kda_carry0/1, loss_train_carry): 100% bit-exact (0.0)
    assert actual["forward"] == expected["forward"], (
        f"[{dtype_name}] Forward (logits/loss/kda_carry) drifted from golden bit-exact SHA-256!"
    )

    # 2. Streaming (prefill + 6x step_decode crossing doc boundary): 100% bit-exact (0.0)
    assert actual["streaming"] == expected["streaming"], (
        f"[{dtype_name}] Streaming prefill/step_decode drifted from golden bit-exact SHA-256!"
    )

    # 3. Backward exact gradients: 100% bit-exact (0.0)
    assert set(actual["backward_exact_grads"].keys()) == set(expected["backward_exact_grads"].keys())
    grad_diffs = [
        k for k in expected["backward_exact_grads"]
        if actual["backward_exact_grads"][k] != expected["backward_exact_grads"][k]
    ]
    assert not grad_diffs, (
        f"[{dtype_name}] {len(grad_diffs)} bit-exact gradients drifted: {grad_diffs[:10]}"
    )

    # 4. Backward atomicAdd-touched gradients: tight numerical envelope (atol=1e-6, rtol=1e-5)
    assert set(actual["backward_atomic_grads"].keys()) == set(expected["backward_atomic_grads"].keys())
    for gname, exp_rec in expected["backward_atomic_grads"].items():
        _assert_approx_record_close(
            f"{dtype_name}.grad.{gname}",
            actual["backward_atomic_grads"][gname],
            exp_rec,
            atol=1e-6,
            rtol=1e-5,
        )

    # 5. Post-step controller scalars & EMA buffers: 100% bit-exact (0.0)
    for req_buf in REQUIRED_CONTROLLER_BUFFERS:
        assert req_buf in actual["post_step_exact_buffers"], f"Missing controller buffer {req_buf}"
    assert set(actual["post_step_exact_buffers"].keys()) == set(expected["post_step_exact_buffers"].keys())
    buf_diffs = [
        k for k in expected["post_step_exact_buffers"]
        if actual["post_step_exact_buffers"][k] != expected["post_step_exact_buffers"][k]
    ]
    assert not buf_diffs, (
        f"[{dtype_name}] {len(buf_diffs)} post_step controller/EMA buffers drifted: {buf_diffs[:10]}"
    )

    # 6. Post-step atomicAdd buffers (dyn_pkm.q_mean_*): tight numerical envelope
    assert set(actual["post_step_atomic_buffers"].keys()) == set(expected["post_step_atomic_buffers"].keys())
    for bname, exp_rec in expected["post_step_atomic_buffers"].items():
        _assert_approx_record_close(
            f"{dtype_name}.buf.{bname}",
            actual["post_step_atomic_buffers"][bname],
            exp_rec,
            atol=1e-6,
            rtol=1e-5,
        )

    # 7. Guarantee verification NEVER modifies golden_v040_fingerprint.json
    assert _sha256_bytes(GOLDEN_PATH.read_bytes()) == golden_before_sha


# ---------------------------------------------------------------------------
# CLI: explicit one-shot baseline capture (never invoked by pytest)
# ---------------------------------------------------------------------------

def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture v0.4.0 golden zero-drift fingerprint.")
    parser.add_argument(
        "--write-golden",
        action="store_true",
        help=f"Capture and atomically write {GOLDEN_PATH}.",
    )
    args = parser.parse_args(argv)
    if not args.write_golden:
        parser.print_help()
        return 1

    from src.loop_omni.spec import atomic_write_json

    fp = collect_full_golden_fingerprint()
    atomic_write_json(GOLDEN_PATH, fp, indent=2)
    raw = GOLDEN_PATH.read_bytes()
    print(
        f"Wrote {GOLDEN_PATH} ({len(raw):,} bytes, sha256={_sha256_bytes(raw)})\n"
        f"  200M params={fp['model_200m']['num_params']:,} "
        f"(waking={fp['model_200m']['param_ledger']['waking']:,}, "
        f"sleep={fp['model_200m']['param_ledger']['sleep']:,}, "
        f"state_dict_keys={fp['model_200m']['state_dict_count']})\n"
        f"  sleep_6grp={fp['optimizer_and_sleep_200m']['sleep_6grp']['total_matrices']} matrices / "
        f"{fp['optimizer_and_sleep_200m']['sleep_6grp']['total_params']:,} params\n"
        f"  nvrtc_modules={len(fp['nvrtc_cuda_sources'])}\n"
        f"  gpu_fp32 exact_grads={len(fp['gpu_50m_multimodal_carry']['fp32']['backward_exact_grads'])}, "
        f"exact_bufs={len(fp['gpu_50m_multimodal_carry']['fp32']['post_step_exact_buffers'])}\n"
        f"  gpu_bf16 exact_grads={len(fp['gpu_50m_multimodal_carry']['bf16']['backward_exact_grads'])}, "
        f"exact_bufs={len(fp['gpu_50m_multimodal_carry']['bf16']['post_step_exact_buffers'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
