# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0-r2 Sequential-in-Time (B=64, W=256) 3-Arm 50M Falsification CLI.

Directly comparable to frozen cloud baselines `arm0_v040 (2.0680 bpb)` and
`arm1_stateless (2.0049 bpb)` on identical dataset, tokenizer, NorMuon WSD
schedule, A0_stat prior, and 7 unified probes:

  - `seq0_stateless_k1`:  4L Prelude + 4L Stateless Core (M=1, E=28) + 1L Stateless Coda (`46,716,115`, `-0.080%`)
  - `seq1_wide_m4_k1`:    4L Prelude + TokenExpander(1->4) + 4L Wide Core (M=4, E=26, CAP=6) + MicroCoda2L (`46,782,027`, `+0.061%`)
  - `seq2_wide_m4_jump4`: Exact `seq1_wide_m4_k1` + Sequential Entropy-Stop Multi-Token Jump (`K_max=4, K_target=2.5`) (`46,782,795`, `+0.063%`)

Usage:
    python -B scripts/ablate_v050_seq_50m.py --dry-run
    python -B scripts/ablate_v050_seq_50m.py --arms all --steps 1200 --out-dir runs/ablate_v050_seq_50m
    python -B scripts/ablate_v050_seq_50m.py --arm seq2_wide_m4_jump4 --steps 1200 --resume
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from src.common import pick_compute_dtype, seed_all
from src.config import Config, config_to_dict, derive
from src.experiment import RunLogger
from src.loop_omni.data.bundle import (
    DataBundle,
    check_mix_manifest_gate,
    move_batch_to_device,
    read_mm_manifest_meta,
)
from src.loop_omni.data.mm_stream import MMBatchPrefetcher, MMShardedDataset
from src.loop_omni.engine.ablation import (
    AGGREGATE_SUMMARY_FILENAME,
    DONE_RC_FILENAME,
    SUMMARY_FILENAME,
    NoopRunLogger,
    apply_cuda_memory_fraction,
    build_ablation_summary,
    build_arm_intent_from_spec,
    find_arm_checkpoint,
    is_arm_completed,
    parse_eval_long_lens,
    resolve_device,
    run_ablation_probes,
)
from src.loop_omni.engine.checkpoint import (
    assert_matches,
    checkpoint_name,
    latest_checkpoint,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
)
from src.loop_omni.engine.dist import DistContext
from src.loop_omni.engine.preflight import run_preflight
from src.loop_omni.engine.trainer import compute_grad_norm
from src.loop_omni.kernels import assert_zero_spill
from src.loop_omni.models import build_model, get_model_spec
from src.loop_omni.nn.init_priors import apply_vocab_stat_prior
from src.loop_omni.optim import build_optimizer, format_optimizer_ledger
from src.loop_omni.optim.schedule import build_lr_schedule, lr_phase, set_lr
from src.loop_omni.probes import run_probe_suite
from src.loop_omni.probes.b1_bench import estimate_active_weight_bytes_per_tok
from src.loop_omni.probes.health import preserve_model_probes
from src.loop_omni.probes.pareto_and_mm import _MomentAcc, _probe_scalar
from src.loop_omni.probes.val_bpb import EVAL_BATCH_ROWS, _build_rare_token_mask, invoke_model_forward
from src.loop_omni.spec import ArmSpec, atomic_write_json, atomic_write_text, json_sanitize
from src.tokenizer import load_tokenizer

# ---------------------------------------------------------------------------
# Constants & Canonical 3-Arm Registry
# ---------------------------------------------------------------------------

DEFAULT_BASE_CONFIG = _REPO_ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json"
DEFAULT_MM_CORPUS = "data/derived/loop-omni-v0.4.0-books-mm"
DEFAULT_LONG_BOOKS_DIR = _REPO_ROOT / "data" / "derived" / "loop-omni-v0.4.0-sleep-books"
DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "ablate_v050_seq_50m"

DEFAULT_VIS_RATIO = 0.15
DEFAULT_AUD_RATIO = 0.10
DEFAULT_STEPS = 1200
DEFAULT_BATCH_LANES = 64
DEFAULT_WINDOW_LEN = 256
DEFAULT_EVAL_SEQ_LEN = 1024
DEFAULT_EVAL_EVERY = 400
DEFAULT_EVAL_BATCHES = 16
DEFAULT_LOG_EVERY = 20
DEFAULT_SEED = 0

# Frozen cloud baseline `arm1_stateless` waking trainable param count
ARM1_REF_WAKING_PARAMS = 46_753_511
PARITY_REL_TOL = 0.003  # ±0.3%

V050_SEQ_MID_PROBE_SUITES: tuple[str, ...] = (
    "val_bpb",
    "rare_val_bpb",
    "mm_r0",
    "copy",
    "niah_2hop",
    "longbook_carry",
)

V050_SEQ_PROBE_SUITES: tuple[str, ...] = (
    *V050_SEQ_MID_PROBE_SUITES,
    "b1_bench",
)

_COMMON_TRAIN: dict[str, Any] = {
    "batch_tokens": DEFAULT_BATCH_LANES * DEFAULT_WINDOW_LEN,  # 16,384
    "micro_batch_size": 16,                                    # 16 * 1024 = 16,384 (matching arm1_stateless)
    "total_tokens": DEFAULT_STEPS * DEFAULT_BATCH_LANES * DEFAULT_WINDOW_LEN,  # 19,660,800
    "lr": 0.008,
    "warmup_steps": 200,
    "wsd_decay_ratio": 0.2,  # 240 steps @ 1,200 total steps
    "warmdown_ratio": 0.2,
    "final_lr_frac": 0.01,
    "grad_clip": 1.0,
    "weight_decay": 0.1,
    "log_every": DEFAULT_LOG_EVERY,
    "seed": DEFAULT_SEED,
    "compute": "bf16",
    "optimizer": "normuon",
    "lr_schedule": "wsd",
    "init_vocab_stat_prior": True,
    "init_copy_prior": False,
    "multi_lane_batch": True,
    "kda_carry": True,
}

_COMMON_DATA: dict[str, Any] = {
    "kind": "mm_v3",
    "corpus": DEFAULT_MM_CORPUS,
    "val_fraction": 0.02,
    "tokenizer_dir": "assets/tokenizer/superbpe-64k",
}

_COMMON_EVAL: dict[str, Any] = {
    "eval_every": DEFAULT_EVAL_EVERY,
    "eval_batches": DEFAULT_EVAL_BATCHES,
    "sample_every": -1,
}

V050_SEQ_50M_ARMS: dict[str, ArmSpec] = {
    "seq0_stateless_k1": ArmSpec(
        name="seq0_stateless_k1",
        arch="loop_omni_v5_seq",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0-r2 Arm 0: 4L Prelude + 4L Stateless Core (M=1, E=28) + 1L Stateless Coda (K=1)",
        model_overrides={
            "arch": "loop_omni_v5_seq",
            "sequence_len": DEFAULT_EVAL_SEQ_LEN,
            "loop_omni_v4": None,
            "loop_omni_v5_seq": {
                "variant": "seq_stateless_k1",
                "k_max": 1,
                "m_slots": 1,
                "jump_target_k": 1.0,
                "prelude_layers": 4,
                "core_layers": 4,
                "coda_layers": 1,
                "moe_routed_core": 28,
                "stateless_mixer_ffn_dim": 384,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "decouple_r0_ctrl": True,
                "init_b_r0_raw": 0.0,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_SEQ_PROBE_SUITES,
    ),
    "seq1_wide_m4_k1": ArmSpec(
        name="seq1_wide_m4_k1",
        arch="loop_omni_v5_seq",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0-r2 Arm 1: 4L Prelude + Expander(1->4) + 4L Wide Core (M=4, E=26, CAP=6) + MicroCoda2L (K=1)",
        model_overrides={
            "arch": "loop_omni_v5_seq",
            "sequence_len": DEFAULT_EVAL_SEQ_LEN,
            "loop_omni_v4": None,
            "loop_omni_v5_seq": {
                "variant": "seq_wide_m4_k1",
                "k_max": 1,
                "m_slots": 4,
                "jump_target_k": 1.0,
                "prelude_layers": 4,
                "core_layers": 4,
                "coda_layers": 1,
                "moe_routed_core": 26,
                "moe_block_cap": 6,
                "micro_coda_layers": 2,
                "micro_coda_ffn_dim": 768,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "decouple_r0_ctrl": True,
                "init_b_r0_raw": 0.0,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_SEQ_PROBE_SUITES,
    ),
    "seq2_wide_m4_jump4": ArmSpec(
        name="seq2_wide_m4_jump4",
        arch="loop_omni_v5_seq",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0-r2 Arm 2: 4L Prelude + Expander(1->4) + 4L Wide Core (M=4, CAP=6) + MicroCoda2L Entropy-Stop Jump (K<=4, K_target=2.5)",
        model_overrides={
            "arch": "loop_omni_v5_seq",
            "sequence_len": DEFAULT_EVAL_SEQ_LEN,
            "loop_omni_v4": None,
            "loop_omni_v5_seq": {
                "variant": "seq_wide_m4_jump4",
                "k_max": 4,
                "m_slots": 4,
                "k_va_bypass": 16,
                "jump_target_k": 2.5,
                "jump_warmup_k": 1.0,
                "jump_warmup_steps": 200,
                "prelude_layers": 4,
                "core_layers": 4,
                "coda_layers": 1,
                "moe_routed_core": 26,
                "moe_block_cap": 6,
                "micro_coda_layers": 2,
                "micro_coda_ffn_dim": 768,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "decouple_r0_ctrl": True,
                "init_b_r0_raw": 0.0,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_SEQ_PROBE_SUITES,
    ),
}


# ---------------------------------------------------------------------------
# Strict Zero-NaN JSON Sanitization & Helper Utilities
# ---------------------------------------------------------------------------

def sanitize_no_nan(obj: Any) -> Any:
    """Recursively convert tensors / non-finite floats into strict RFC-8259 JSON values (ZERO NaN/Inf)."""
    clean = json_sanitize(obj)

    def _walk(x: Any) -> Any:
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, dict):
            return {str(k): _walk(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_walk(v) for v in x]
        return x

    out = _walk(clean)
    # Hard verification: raises ValueError if any NaN/Inf slipped through
    json.dumps(out, allow_nan=False)
    return out


def _finite_round(val: Any, ndigits: int = 6) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if torch.is_tensor(val):
        if val.numel() != 1:
            return None
        val = float(val.detach().float().item())
    elif isinstance(val, (int, float)):
        val = float(val)
    else:
        return None
    return round(val, ndigits) if math.isfinite(val) else None


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = float(q) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


# ---------------------------------------------------------------------------
# Rolling Document-Stream Data Assembly (B=64, W=256 Train + T=1024 Val Parity)
# ---------------------------------------------------------------------------

def build_v050_seq_data_bundle(
    cfg: Any,
    *,
    batch_lanes: int = DEFAULT_BATCH_LANES,
    window_len: int = DEFAULT_WINDOW_LEN,
    eval_seq_len: int = DEFAULT_EVAL_SEQ_LEN,
    vis_ratio: float = DEFAULT_VIS_RATIO,
    aud_ratio: float = DEFAULT_AUD_RATIO,
    include_train: bool = True,
    include_val: bool = True,
    prefetch: bool = True,
    require_gate: bool = True,
    device: torch.device | str = "cpu",
    tokenizer: Any = None,
    root: Path | str | None = None,
    long_books_dir: Path | str | None = None,
    run: Any = None,
) -> DataBundle:
    """Build DataBundle with rolling `(B, W)` multimodal training lanes and exact `T=1024` validation split."""
    eff_root = Path(root) if root is not None else _REPO_ROOT
    dev = torch.device(device)

    if tokenizer is None:
        tok_dir = Path(cfg.data.tokenizer_dir)
        if not tok_dir.is_absolute():
            tok_dir = eff_root / tok_dir
        tokenizer = load_tokenizer("bpe", tok_dir)
    if hasattr(cfg, "model"):
        cfg.model.vocab_size = int(tokenizer.vocab_size)
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=dev)

    corpus_path = Path(cfg.data.corpus)
    if not corpus_path.is_absolute():
        corpus_path = eff_root / corpus_path
    if require_gate:
        check_mix_manifest_gate(corpus_path, run=run)
    data_meta = read_mm_manifest_meta(corpus_path, run=run)

    seed = int(cfg.train.seed)
    train_stream = train_loader = val_loader = None

    if include_train:
        train_ds = MMShardedDataset(
            corpus_path,
            sequence_len=int(window_len),
            split="train",
            rank=0,
            world_size=1,
            seed=seed,
            device=dev,
            require_gate=require_gate,
            multi_lane_text=True,
            vis_ratio=float(vis_ratio),
            aud_ratio=float(aud_ratio),
        )
        if prefetch:
            train_stream = MMBatchPrefetcher(
                train_ds,
                batch_size=int(batch_lanes),
                device=dev,
                num_buffers=2,
            )
        else:
            train_stream = train_ds
        train_loader = train_stream

    if include_val:
        val_loader = MMShardedDataset(
            corpus_path,
            sequence_len=int(eval_seq_len),
            split="val",
            rank=0,
            world_size=1,
            seed=seed,
            device=dev,
            require_gate=require_gate,
            vis_ratio=float(vis_ratio),
            aud_ratio=float(aud_ratio),
        )

    lb_raw = long_books_dir if long_books_dir is not None else DEFAULT_LONG_BOOKS_DIR
    lb_dir = Path(lb_raw) if lb_raw else None
    if lb_dir is not None and not lb_dir.is_absolute():
        lb_dir = eff_root / lb_dir
    return DataBundle(
        kind="mm_v3",
        tokenizer=tokenizer,
        token_bytes=token_bytes,
        train_stream=train_stream,
        train_loader=train_loader,
        val_loader=val_loader,
        data_meta=data_meta,
        device=dev,
        rank=0,
        world_size=1,
        sequence_len=int(eval_seq_len),
        micro_batch_size=int(batch_lanes),
        multi_lane_batch=True,
        long_books_dir=(lb_dir if (lb_dir is not None and lb_dir.is_dir()) else None),
    )


def prepare_rolling_batch(
    raw_batch: dict[str, torch.Tensor],
    rolling_state: Any,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    """Align per-batch `doc_id` and `lane_reset_mask` with `RollingStreamState` for seamless multi-window carry.

    `MMShardedDataset` assigns fresh per-batch `doc_counter` IDs on every call while reporting
    true cross-window document continuation in `lane_continued: Bool[B]`. This helper:
      - Keeps `doc_id[b, 0] == rolling_state.last_doc_id[b]` on continued lanes (`lane_continued[b] & has_any[b]`),
        preventing spurious KDA+ / SlotPyramid resets at window boundaries;
      - Sets `lane_reset_mask[b] = True` on lanes whose document finished or switched at col 0,
        triggering selective `reset_rolling_lanes(...)` with zero padding!
    Returns `(prepared_batch, n_continued_lanes)`.
    """
    batch = move_batch_to_device(raw_batch, device)
    raw_doc = batch["doc_id"].to(device=device, dtype=torch.int32)
    B, W = raw_doc.shape

    if W > 1:
        inc = (raw_doc[:, 1:] != raw_doc[:, :-1]).to(torch.int32)
        local_doc = torch.cat(
            [torch.zeros((B, 1), dtype=torch.int32, device=device), inc.cumsum(dim=1)],
            dim=1,
        )
    else:
        local_doc = torch.zeros((B, 1), dtype=torch.int32, device=device)

    has_any = rolling_state.has_any.to(device=device, dtype=torch.bool)
    lane_cont_raw = batch.get("lane_continued")
    if torch.is_tensor(lane_cont_raw) and int(lane_cont_raw.numel()) == B:
        lane_cont = lane_cont_raw.to(device=device, dtype=torch.bool).reshape(B) & has_any
    else:
        lane_cont = torch.zeros((B,), dtype=torch.bool, device=device)

    lane_reset = (~lane_cont) & has_any
    base_doc = torch.where(
        lane_cont,
        rolling_state.last_doc_id.to(device=device, dtype=torch.int32),
        torch.zeros((B,), dtype=torch.int32, device=device),
    )
    aligned_doc = base_doc.unsqueeze(1) + local_doc

    prepared = dict(batch)
    prepared["doc_id"] = aligned_doc
    prepared["lane_reset_mask"] = lane_reset
    return prepared, int(lane_cont.sum().item())


# ---------------------------------------------------------------------------
# True Batch=1 Multi-Token Jump Streaming Decode Benchmark (`b1_bench`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def benchmark_seq_jump_b1(
    model: torch.nn.Module,
    *,
    prefill_len: int = 512,
    decode_len: int = 128,
    warmup_iters: int = 1,
    measure_iters: int = 3,
    device: torch.device | str | None = None,
    vocab_size: int | None = None,
    seed: int = 42,
    prompt_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure TRUE `batch=1` multi-token jump streaming decode throughput (`tok/s`, `mean_k_jump`, `ms/tok`, `MB/tok`)."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    p_len = max(1, int(prefill_len))
    d_len = max(1, int(decode_len))
    n_warm = max(0, int(warmup_iters))
    n_meas = max(1, int(measure_iters))
    V = int(vocab_size or getattr(getattr(model, "cfg", None), "vocab_size", 65536))

    if prompt_ids is not None:
        prompt = prompt_ids.to(device=dev, dtype=torch.long)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        prompt = prompt[:1, :p_len]
        p_len = int(prompt.size(1))
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        lo = 1 if V > 2 else 0
        prompt = torch.randint(lo, V, (1, p_len), dtype=torch.long, generator=gen).to(dev)

    def _sync() -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(dev)

    was_training = bool(model.training)
    model.eval()

    ttft_list_s: list[float] = []
    decode_list_s: list[float] = []
    total_list_s: list[float] = []
    mean_k_list: list[float] = []
    core_calls_list: list[int] = []
    all_jump_lens: list[int] = []

    def _run_once() -> tuple[float, float, float, int, list[int]]:
        with model.eval_bf16_cache():
            _sync()
            t0 = time.perf_counter()
            logits_pre, state = model.prefill(prompt)
            next_tok = logits_pre[:, -1:, :].argmax(dim=-1)
            _sync()
            t1 = time.perf_counter()
            for _ in range(d_len):
                logits_step, state = model.step_decode(next_tok, state)
                next_tok = logits_step[:, -1:, :].argmax(dim=-1)
            _sync()
            t2 = time.perf_counter()

        jl = list(getattr(state, "decode_jump_lengths", []))
        act_jl = getattr(state, "active_jump_len", None)
        if act_jl and len(act_jl) > 0 and act_jl[0] > 0:
            jl.append(int(act_jl[0]))
        core_calls = max(1, int(getattr(state, "decode_core_calls", d_len)))
        toks_dec = int(getattr(state, "decode_tokens_total", d_len))
        mk = float(toks_dec) / float(core_calls) if toks_dec > 0 else 1.0
        return (t1 - t0), (t2 - t1), mk, core_calls, jl

    try:
        for _ in range(n_warm):
            _run_once()

        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)

        for _ in range(n_meas):
            ttft_s, dec_s, mk, cc, jl = _run_once()
            ttft_list_s.append(max(1e-7, ttft_s))
            decode_list_s.append(max(1e-7, dec_s))
            total_list_s.append(max(1e-7, ttft_s + dec_s))
            mean_k_list.append(mk)
            core_calls_list.append(cc)
            all_jump_lens.extend(jl)
    finally:
        model.train(was_training)

    if dev.type == "cuda" and torch.cuda.is_available():
        peak_alloc_gib = round(float(torch.cuda.max_memory_allocated(dev)) / float(1024 ** 3), 4)
        peak_res_gib = round(float(torch.cuda.max_memory_reserved(dev)) / float(1024 ** 3), 4)
    else:
        peak_alloc_gib = 0.0
        peak_res_gib = 0.0

    mean_k_jump = sum(mean_k_list) / float(len(mean_k_list))
    std_k_jump = statistics.pstdev(all_jump_lens) if len(all_jump_lens) > 1 else 0.0
    mean_core_calls = sum(core_calls_list) / float(len(core_calls_list))

    # Refresh model.last_probes mean_k_jump so estimate_active_weight_bytes_per_tok uses measured jump length
    if isinstance(getattr(model, "last_probes", None), dict):
        model.last_probes["mean_k_jump"] = torch.tensor(mean_k_jump, dtype=torch.float32, device=dev)
        model.last_probes["mean_k_text"] = torch.tensor(mean_k_jump, dtype=torch.float32, device=dev)
    weight_est = estimate_active_weight_bytes_per_tok(model, mean_k=mean_k_jump)

    ttft_ms_vals = sorted(x * 1000.0 for x in ttft_list_s)
    dec_tps_vals = sorted(float(d_len) / x for x in decode_list_s)
    mean_ttft_s = sum(ttft_list_s) / len(ttft_list_s)
    mean_dec_s = sum(decode_list_s) / len(decode_list_s)
    mean_tot_s = sum(total_list_s) / len(total_list_s)

    decode_tps = float(d_len) / mean_dec_s
    prefill_tps = float(p_len) / mean_ttft_s
    total_tps = float(p_len + d_len) / mean_tot_s
    ms_per_tok = (mean_dec_s * 1000.0) / float(d_len)
    mb_per_tok = float(weight_est.get("est_active_weight_mb_per_tok", 0.0))
    eff_bw_gbs = (decode_tps * mb_per_tok) / 1024.0

    return sanitize_no_nan({
        "mode": "prefill_step_decode_seq_jump",
        "device": str(dev),
        "prefill_len": int(p_len),
        "decode_len": int(d_len),
        "warmup_iters": int(n_warm),
        "measure_iters": int(n_meas),
        "ttft_ms": round(mean_ttft_s * 1000.0, 3),
        "ttft_p50_ms": round(_percentile(ttft_ms_vals, 0.50), 3),
        "prefill_tok_per_sec": round(prefill_tps, 2),
        "decode_tok_per_sec": round(decode_tps, 2),
        "tok_per_sec": round(decode_tps, 2),
        "decode_p50_tok_per_sec": round(_percentile(dec_tps_vals, 0.50), 2),
        "ms_per_decode_tok": round(ms_per_tok, 4),
        "ms_per_tok": round(ms_per_tok, 4),
        "total_tok_per_sec": round(total_tps, 2),
        "mean_k_jump": round(mean_k_jump, 4),
        "std_k_jump": round(std_k_jump, 4),
        "mean_core_calls": round(mean_core_calls, 2),
        "tau_jump": _finite_round(getattr(model, "tau_jump", None), 5),
        "peak_vram_alloc_gib": peak_alloc_gib,
        "peak_vram_res_gib": peak_res_gib,
        "peak_vram_alloc_mb": round(peak_alloc_gib * 1024.0, 2),
        "peak_vram_res_mb": round(peak_res_gib * 1024.0, 2),
        **weight_est,
        "effective_bandwidth_gb_per_sec": round(eff_bw_gbs, 4),
    })


# ---------------------------------------------------------------------------
# Single-Pass Combined val_bpb + rare_val_bpb + mm_r0 Evaluator (8x Faster!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_val_bpb_rare_mm_single_pass(
    model: torch.nn.Module,
    val_batches: Sequence[Any],
    token_bytes: torch.Tensor,
    device: torch.device,
    *,
    body_start_idx: int = 4,
    rare_quantile: float = 0.20,
    chunk_size: int = 512,
    want_val_bpb: bool = True,
    want_rare: bool = True,
    want_mm_r0: bool = True,
) -> dict[str, Any]:
    """Compute exact `val_bpb` (full+body), `rare_val_bpb`, and `mm_r0` in ONE sequential pass (zero OOM).

    Uses a `norm_f` forward hook + chunked `lm_head` so `[B, T, V]` is never materialized at once
    and eliminates 7 redundant sequential passes over the 16 validation batches.
    """
    import torch.nn.functional as F

    batch_list = list(val_batches)
    tb_dev = token_bytes.to(device=device)
    vocab_n = int(tb_dev.numel())
    eff_body = max(0, int(body_start_idx))

    r_mask, rare_criterion = _build_rare_token_mask(
        batch_list, vocab_n, rare_quantile=rare_quantile, device=device
    )

    tie = bool(getattr(getattr(model, "cfg", None), "tie_embeddings", True))
    w_lm = model.wte.weight if (tie and hasattr(model, "wte")) else model.lm_head.weight

    captured_h: list[torch.Tensor] = []

    def _hook_norm_f(_mod: Any, _inp: Any, out: Any) -> None:
        if torch.is_tensor(out):
            captured_h.append(out.detach())

    hook = model.norm_f.register_forward_hook(_hook_norm_f)

    full_loss = 0.0
    full_bytes = 0.0
    full_tokens = 0
    body_loss = 0.0
    body_bytes = 0.0
    body_tokens = 0

    rare_full_loss = 0.0
    rare_full_bytes = 0.0
    rare_full_tokens = 0
    rare_body_loss = 0.0
    rare_body_bytes = 0.0
    rare_body_tokens = 0

    mod_names = ("text", "vis", "aud")
    mod_tok_cnt = [0, 0, 0]
    core_act_num = [0.0, 0.0, 0.0]
    core_act_den = [0.0, 0.0, 0.0]
    depth_num = [0.0, 0.0, 0.0]
    depth_den = [0.0, 0.0, 0.0]
    k_acc = [_MomentAcc(), _MomentAcc(), _MomentAcc()]
    m_acc = [_MomentAcc(), _MomentAcc(), _MomentAcc()]
    has_any_km = False
    va_bdy_num = 0.0
    va_bdy_den = 0.0
    va_bdy_tokens_total = 0

    try:
        for batch in batch_list:
            if isinstance(batch, dict):
                x = batch.get("tokens")
                y = batch.get("targets")
                if x is None or y is None or y.numel() == 0:
                    continue
                call_batch = {
                    k: (v.to(device) if torch.is_tensor(v) and v.device != device else v)
                    for k, v in batch.items()
                    if k != "targets"
                }
                y = y.to(device)
                mod = call_batch.get("modality_id")
                mod = mod.to(device) if torch.is_tensor(mod) else torch.zeros_like(y, dtype=torch.int64)
            else:
                x, y = batch[0].to(device), batch[1].to(device)
                if y.numel() == 0:
                    continue
                call_batch = (x, y)
                mod = torch.zeros_like(y, dtype=torch.int64)

            B, T = int(y.size(0)), int(y.size(1))
            batch_mod_counts = [int((mod == mi).sum().item()) for mi in range(3)]
            for mi in range(3):
                mod_tok_cnt[mi] += batch_mod_counts[mi]
            if T >= 2:
                va_bdy_tokens_total += int(((mod[:, :-1] != 0) & (mod[:, 1:] == 0)).sum().item())

            captured_h.clear()
            if hasattr(model, "last_probes"):
                model.last_probes = {}
            invoke_model_forward(
                model,
                call_batch,
                extra_kw={"last_token_only": True, "record_stats": True},
                omit_targets=True,
            )
            if not captured_h:
                raise RuntimeError("_eval_val_bpb_rare_mm_single_pass: norm_f hook did not capture hidden states")
            h_fin = captured_h.pop()  # [B, T, d]

            # Chunked per-token NLL (exact FP32 matmul + FP64 sum, zero OOM)
            h_flat = h_fin.reshape(B * T, -1)
            y_flat = y.reshape(B * T)
            valid_full = (y_flat >= 0) & (y_flat < vocab_n)
            nll_flat = torch.zeros((B * T,), dtype=torch.float64, device=device)
            w_f32 = w_lm.detach().float()
            ch = max(1, int(chunk_size))
            for s in range(0, B * T, ch):
                e = min(B * T, s + ch)
                vc = valid_full[s:e]
                if not bool(vc.any().item()):
                    continue
                lg = F.linear(h_flat[s:e].float(), w_f32)
                yc = torch.where(vc, y_flat[s:e], y_flat.new_full((e - s,), -100))
                nll_flat[s:e] = F.cross_entropy(lg, yc, reduction="none", ignore_index=-100).double()
                del lg
            del h_fin, h_flat

            y_safe = y_flat.clamp(0, max(vocab_n - 1, 0))
            tok_b = tb_dev[y_safe].double()
            pos_grid = torch.arange(T, device=device).unsqueeze(0).expand(B, T).reshape(B * T)
            is_body = pos_grid >= eff_body
            is_rare_full = valid_full & r_mask[y_safe]
            valid_body = valid_full & is_body
            is_rare_body = valid_body & r_mask[y_safe]

            if bool(valid_full.any().item()):
                full_loss += float(nll_flat[valid_full].sum().item())
                full_bytes += float(tok_b[valid_full].sum().item())
                full_tokens += int(valid_full.sum().item())
            if bool(valid_body.any().item()):
                body_loss += float(nll_flat[valid_body].sum().item())
                body_bytes += float(tok_b[valid_body].sum().item())
                body_tokens += int(valid_body.sum().item())
            if bool(is_rare_full.any().item()):
                rare_full_loss += float(nll_flat[is_rare_full].sum().item())
                rare_full_bytes += float(tok_b[is_rare_full].sum().item())
                rare_full_tokens += int(is_rare_full.sum().item())
            if bool(is_rare_body.any().item()):
                rare_body_loss += float(nll_flat[is_rare_body].sum().item())
                rare_body_bytes += float(tok_b[is_rare_body].sum().item())
                rare_body_tokens += int(is_rare_body.sum().item())

            # Collect exact mm_r0 telemetry from model buffers & last_probes
            lp = getattr(model, "last_probes", None) or {}
            c_num = getattr(model, "_last_core_active_num", None)
            c_den = getattr(model, "_last_core_active_den", None)
            if torch.is_tensor(c_num) and torch.is_tensor(c_den) and c_num.numel() == 3 and c_den.numel() == 3:
                for mi in range(3):
                    dv = float(c_den[mi].detach().float().item())
                    if dv > 0.0:
                        core_act_num[mi] += float(c_num[mi].detach().float().item())
                        core_act_den[mi] += dv
            l_num = getattr(model, "_last_loop_depth_num", None)
            l_den = getattr(model, "_last_loop_depth_den", None)
            if torch.is_tensor(l_num) and torch.is_tensor(l_den) and l_num.numel() == 3 and l_den.numel() == 3:
                for mi in range(3):
                    dv = float(l_den[mi].detach().float().item())
                    if dv > 0.0:
                        depth_num[mi] += float(l_num[mi].detach().float().item())
                        depth_den[mi] += dv
            b_num = getattr(model, "_last_va_to_text_num", None)
            b_den = getattr(model, "_last_va_to_text_den", None)
            if torch.is_tensor(b_num) and torch.is_tensor(b_den) and float(b_den.detach().float().item()) > 0.0:
                va_bdy_num += float(b_num.detach().float().item())
                va_bdy_den += float(b_den.detach().float().item())

            for mi, mname in enumerate(mod_names):
                km = _probe_scalar(lp, f"mean_k_{mname}")
                ks = _probe_scalar(lp, f"std_k_{mname}")
                if km is not None and km >= 0.0:
                    has_any_km = True
                    w_m = float(batch_mod_counts[mi]) if batch_mod_counts[mi] > 0 else 1.0
                    k_acc[mi].add_moments(km, ks, w_m)
                mm = _probe_scalar(lp, f"mean_m_{mname}")
                ms = _probe_scalar(lp, f"std_m_{mname}")
                if mm is not None and mm >= 0.0:
                    has_any_km = True
                    w_m = float(batch_mod_counts[mi]) if batch_mod_counts[mi] > 0 else 1.0
                    m_acc[mi].add_moments(mm, ms, w_m)
    finally:
        hook.remove()

    ln2 = math.log(2.0)
    val_full = (full_loss / (ln2 * full_bytes)) if full_bytes > 0.0 else None
    val_body = (body_loss / (ln2 * body_bytes)) if body_bytes > 0.0 else None
    delta_bf = (val_body - val_full) if (val_full is not None and val_body is not None) else None
    rare_bpb_full = (rare_full_loss / (ln2 * rare_full_bytes)) if rare_full_bytes > 0.0 else None
    rare_bpb_body = (rare_body_loss / (ln2 * rare_body_bytes)) if rare_body_bytes > 0.0 else None

    out: dict[str, Any] = {}
    if want_val_bpb:
        out["val_bpb"] = _finite_round(val_full, 6)
        out["val_bpb_details"] = {
            "val_bpb": val_full,
            "val_bpb_full": val_full,
            "val_bpb_body": val_body,
            "delta_body_minus_full": delta_bf,
            "body_start_idx": int(eff_body),
            "full_tokens": int(full_tokens),
            "body_tokens": int(body_tokens),
            "full_bytes": float(full_bytes),
            "body_bytes": float(body_bytes),
            "rare_val_bpb": rare_bpb_body,
            "rare_tokens": int(rare_body_tokens),
            "rare_frac": (float(rare_body_tokens) / float(body_tokens)) if body_tokens > 0 else 0.0,
            "rare_criterion": rare_criterion,
        }
    if want_rare:
        out["rare_val_bpb"] = {
            "rare_val_bpb": rare_bpb_full,
            "val_bpb": val_full,
            "rare_tokens": int(rare_full_tokens),
            "total_tokens": int(full_tokens),
            "rare_frac": (float(rare_full_tokens) / float(full_tokens)) if full_tokens > 0 else 0.0,
            "rare_bytes": float(rare_full_bytes),
            "rare_criterion": rare_criterion,
        }
    if want_mm_r0:
        mm_res: dict[str, Any] = {
            "mod_token_counts": {
                "text": int(mod_tok_cnt[0]),
                "vis": int(mod_tok_cnt[1]),
                "aud": int(mod_tok_cnt[2]),
            },
            "va_to_text_boundary_tokens": int(va_bdy_tokens_total),
            "has_dynamic_km": bool(has_any_km),
        }
        for mi, mname in enumerate(mod_names):
            act_r = (core_act_num[mi] / core_act_den[mi]) if core_act_den[mi] > 0.0 else None
            r0_r = max(0.0, min(1.0, 1.0 - act_r)) if act_r is not None else None
            d_m = (depth_num[mi] / depth_den[mi]) if depth_den[mi] > 0.0 else None
            mm_res[f"r0_frac_{mname}"] = _finite_round(r0_r, 6)
            mm_res[f"core_active_rate_{mname}"] = _finite_round(act_r, 6)
            mm_res[f"loop_depth_mean_{mname}"] = _finite_round(d_m, 6)
        mm_res["va_to_text_boundary_active_rate"] = _finite_round(
            (va_bdy_num / va_bdy_den) if va_bdy_den > 0.0 else None, 6
        )
        if has_any_km:
            for mi, mname in enumerate(mod_names):
                mm_res[f"mean_k_{mname}"] = _finite_round(k_acc[mi].mean, 5)
                mm_res[f"mean_m_{mname}"] = _finite_round(m_acc[mi].mean, 5)
            mm_res["std_k_text"] = _finite_round(k_acc[0].std, 5)
            mm_res["std_m_text"] = _finite_round(m_acc[0].std, 5)
        mm_res["val_bpb_mm"] = _finite_round(val_full, 6)
        out["mm_r0"] = mm_res
    return out


# ---------------------------------------------------------------------------
# Unified 6-Probe (Mid) & 7-Probe (Final) Evaluation
# ---------------------------------------------------------------------------

def run_v050_seq_eval(
    model: torch.nn.Module,
    cfg: Config,
    *,
    tokenizer: Any,
    device: torch.device,
    suites: Sequence[str] = V050_SEQ_PROBE_SUITES,
    long_books_dir: Path | None = None,
    eval_long_lens: Sequence[int] = (4096, 16384),
    eval_long_books: int = 2,
    b1_prefill_len: int = 512,
    b1_decode_len: int = 128,
    eval_bundle: DataBundle | None = None,
) -> dict[str, Any]:
    """Run unified probes on exact `T=1024` `MMShardedDataset` val split (`vis_ratio=0.15, aud_ratio=0.10`)."""
    t0 = time.perf_counter()
    suite_list = [str(s).strip() for s in suites if str(s).strip()]
    want_b1 = "b1_bench" in suite_list
    want_val_bpb = "val_bpb" in suite_list
    want_rare = "rare_val_bpb" in suite_list
    want_mm_r0 = "mm_r0" in suite_list
    other_suites = [s for s in suite_list if s not in ("val_bpb", "rare_val_bpb", "mm_r0", "b1_bench")]

    eff_lb = (
        long_books_dir
        if (long_books_dir is not None and Path(long_books_dir).is_dir())
        else (DEFAULT_LONG_BOOKS_DIR if DEFAULT_LONG_BOOKS_DIR.is_dir() else None)
    )

    def _run_with_bundle(bnd: DataBundle) -> dict[str, Any]:
        was_training = bool(model.training)
        model.eval()
        out: dict[str, Any] = {}
        try:
            cache_ctx = model.eval_bf16_cache() if hasattr(model, "eval_bf16_cache") else None
            with torch.no_grad():
                if cache_ctx is not None:
                    cache_ctx.__enter__()
                try:
                    cached_val_batches: list[Any] | None = None
                    if (want_val_bpb or want_rare or want_mm_r0) and bnd.val_loader is not None:
                        n_eb = int(getattr(getattr(cfg, "eval", None), "eval_batches", DEFAULT_EVAL_BATCHES))
                        cached_val_batches = bnd.take_val_batches(n_eb, EVAL_BATCH_ROWS)
                        out.update(
                            _eval_val_bpb_rare_mm_single_pass(
                                model,
                                cached_val_batches,
                                bnd.token_bytes,
                                device,
                                body_start_idx=4,
                                want_val_bpb=want_val_bpb,
                                want_rare=want_rare,
                                want_mm_r0=want_mm_r0,
                            )
                        )
                    if other_suites:
                        probe_kw: dict[str, Any] = {}
                        if cached_val_batches is not None:
                            probe_kw["val_batches"] = cached_val_batches[:2]
                        out.update(
                            run_ablation_probes(
                                model,
                                cfg,
                                suites=other_suites,
                                device=device,
                                bundle=bnd,
                                tokenizer=tokenizer,
                                long_books_dir=eff_lb,
                                eval_long_lens=eval_long_lens,
                                eval_long_books=eval_long_books,
                                probe_kwargs=probe_kw,
                                v040_compat=False,
                            )
                        )
                    if want_b1:
                        out["b1_bench"] = benchmark_seq_jump_b1(
                            model,
                            prefill_len=b1_prefill_len,
                            decode_len=b1_decode_len,
                            device=device,
                            vocab_size=int(cfg.model.vocab_size or 65536),
                            seed=42,
                        )
                finally:
                    if cache_ctx is not None:
                        cache_ctx.__exit__(None, None, None)
        finally:
            model.train(was_training)
        out["eval_wall_s"] = round(time.perf_counter() - t0, 2)
        return sanitize_no_nan(out)

    if eval_bundle is not None:
        return _run_with_bundle(eval_bundle)

    with build_v050_seq_data_bundle(
        cfg,
        eval_seq_len=DEFAULT_EVAL_SEQ_LEN,
        include_train=False,
        include_val=True,
        device=device,
        tokenizer=tokenizer,
        root=_REPO_ROOT,
        long_books_dir=eff_lb,
    ) as bnd:
        return _run_with_bundle(bnd)


# ---------------------------------------------------------------------------
# Sequential-in-Time Rolling Window Training Engine
# ---------------------------------------------------------------------------

def _run_startup_zero_spill_gate(
    cfg: Config,
    device: torch.device,
    run: RunLogger,
) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    eff_hd = int(cfg.model.head_dim) if int(cfg.model.head_dim) in (64, 128) else 64
    cold_allow = (
        ("pkm.bf16.pkm_prep_bwd_generic_kernel", "pkm.fp32.pkm_prep_bwd_generic_kernel")
        if int(getattr(cfg.model, "n_embd", 0)) in (256, 512)
        else ()
    )
    rep = assert_zero_spill(head_dim=eff_hd, allow_cold_fallback_kernels=cold_allow)
    from src.loop_omni.kernels.kda_ragged import check_kda_ragged_zero_spill
    from src.loop_omni.nn.stream_pyramid import check_stream_pyramid_zero_spill

    rag_rep = check_kda_ragged_zero_spill(device=str(device))
    rag_spill = max(
        (int(v.get("local_spill_bytes", 0)) for v in rag_rep.get("kernels", {}).values()),
        default=0,
    )
    if (not bool(rag_rep.get("all_zero_spill", False))) or rag_spill != 0:
        raise RuntimeError(f"kda_ragged NVRTC kernel spilled {rag_spill} B > 0 B: {rag_rep}")

    pyr_rep = check_stream_pyramid_zero_spill(device=str(device))
    pyr_spill = max(
        (int(v.get("local_spill_bytes", 0)) for v in pyr_rep.get("kernels", {}).values()),
        default=0,
    )
    if (not bool(pyr_rep.get("all_zero_spill", False))) or pyr_spill != 0:
        raise RuntimeError(f"stream_pyramid NVRTC kernel spilled {pyr_spill} B > 0 B: {pyr_rep}")

    run.log_line(
        f"[nvrtc-gate] sm={rep.get('sm')} core_kernels={rep.get('total_kernels', 0)}k "
        f"spill={rep.get('local_spill_bytes', 0)}B | "
        f"kda_ragged={len(rag_rep.get('kernels', {}))}k spill={rag_spill}B | "
        f"stream_pyramid={len(pyr_rep.get('kernels', {}))}k spill={pyr_spill}B"
    )


def run_seq_training(
    *,
    cfg: Config,
    arm: ArmSpec,
    run: RunLogger,
    device: torch.device,
    batch_lanes: int = DEFAULT_BATCH_LANES,
    window_len: int = DEFAULT_WINDOW_LEN,
    resume: bool = False,
    long_books_dir: Path | None = None,
    eval_long_lens: Sequence[int] = (4096, 16384),
    eval_long_books: int = 2,
) -> dict[str, Any]:
    """Sequential-in-time TBTT rolling-window trainer for `LoopOmniV5SeqModel`."""
    compute_dtype = pick_compute_dtype(device)
    seed_all(int(cfg.train.seed))

    if not resume:
        run.write_config_snapshot(config_to_dict(cfg))
        run.write_env_info(device, compute_dtype)

    with build_v050_seq_data_bundle(
        cfg,
        batch_lanes=batch_lanes,
        window_len=window_len,
        eval_seq_len=DEFAULT_EVAL_SEQ_LEN,
        include_train=True,
        include_val=True,
        prefetch=True,
        require_gate=True,
        device=device,
        root=_REPO_ROOT,
        long_books_dir=long_books_dir,
        run=run,
    ) as bundle:
        tokenizer = bundle.tokenizer
        model = build_model(cfg.model, compute_dtype=compute_dtype).to(device)
        if hasattr(model, "set_bos_id"):
            model.set_bos_id(tokenizer.bos_id)

        if not resume and bool(getattr(cfg.train, "init_vocab_stat_prior", False)):
            stat_info = apply_vocab_stat_prior(model, bundle.data_meta, device=device)
            run.log_line(
                f"[init-prior] A0_stat applied={stat_info.get('applied')} | "
                f"sampled={stat_info.get('sampled_tokens', 0):,} tok | "
                f"dims={stat_info.get('stat_dims', 0)} | "
                f"wte_std={stat_info.get('wte_active_std', 'n/a')}"
            )

        optimizer = build_optimizer(model, cfg.train)
        _run_startup_zero_spill_gate(cfg, device, run)

        total_steps = int(cfg.train.num_steps)
        batch_tokens = int(batch_lanes) * int(window_len)
        start_step = 0
        plan_diffs: list[str] = []
        saved_num_steps: int | None = None

        if resume:
            ckpt_path = latest_checkpoint(run.run_dir)
            if ckpt_path is not None:
                payload = load_checkpoint(ckpt_path, device="cpu")
                plan_diffs = assert_matches(
                    payload,
                    cfg=cfg,
                    tokenizer=tokenizer,
                    model_spec=get_model_spec(cfg.model.arch),
                )
                start_step = int(payload["step"])
                saved_train_d = (payload.get("config") or {}).get("train") or {}
                if "num_steps" in saved_train_d:
                    saved_num_steps = int(saved_train_d["num_steps"])
                if start_step >= total_steps:
                    run.log_line(
                        f"[resume] checkpoint {ckpt_path.name} already reached step {start_step}/{total_steps}"
                    )
                    return {
                        "steps": start_step,
                        "stopped": False,
                        "final_loss": None,
                        "tokens_seen": start_step * batch_tokens,
                    }
                model.load_state_dict(payload.pop("model"))
                if hasattr(model, "refresh_bf16_shadows"):
                    model.refresh_bf16_shadows()
                optimizer.load_state_dict(payload.pop("optimizer"))
                bundle.restore_state(payload.get("data_state"), start_step=start_step, run=run)
                restore_rng(payload["rng"])
                run.log_line(f"[resume] restored {ckpt_path.name} (step={start_step}/{total_steps})")
                run.log_metrics(sanitize_no_nan({"event": "resume", "step": start_step, "checkpoint": ckpt_path.name}))

        lr_at, _, lr_note = build_lr_schedule(
            cfg.train,
            start_step=start_step,
            plan_diffs=plan_diffs,
            saved_num_steps=saved_num_steps,
        )
        if lr_note:
            run.log_line(lr_note)

        ledger = model.param_ledger()
        run.log_line(
            f"[seq-train] arm={arm.name} | variant={model.cfg.variant} | "
            f"B={batch_lanes} W={window_len} ({batch_tokens:,} tok/step) | "
            f"steps={start_step}->{total_steps} | waking={int(ledger['waking']):,} | "
            f"compute={compute_dtype}"
        )
        if cfg.train.optimizer == "normuon":
            run.log_line(f"[optim] {format_optimizer_ledger(optimizer)}")

        use_folded_clip = bool(getattr(optimizer, "supports_grad_scale", False))
        rolling_state = model.empty_rolling_state(batch_lanes, device=device, dtype=compute_dtype)

        last_saved = start_step
        completed = start_step
        stopped = False
        last_loss_val: float | None = None

        def _save_ckpt(step_done: int) -> Path:
            nonlocal last_saved
            ds = bundle.local_state_dict()
            ds["tokens_seen"] = int(step_done * batch_tokens)
            path = run.run_dir / "checkpoints" / checkpoint_name(step_done)
            save_checkpoint(
                path,
                step=step_done,
                model=model,
                optimizer=optimizer,
                data_state=ds,
                cfg=cfg,
                tokenizer=tokenizer,
            )
            last_saved = step_done
            run.log_line(f"[ckpt] step {step_done} -> {path.name}")
            run.log_metrics(sanitize_no_nan({"event": "ckpt", "step": step_done, "file": path.name}))
            return path

        try:
            for step in range(start_step, total_steps):
                lr_mult = float(lr_at(step))
                lr_now = set_lr(optimizer, lr_mult)
                model.train()
                optimizer.zero_grad(set_to_none=True)

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()

                raw_batch = bundle.next_train_batch(batch_lanes)
                prep_batch, n_cont = prepare_rolling_batch(raw_batch, rolling_state, device)

                loss, rolling_state, win_metrics = model.forward_rolling_window(
                    prep_batch,
                    rolling_state,
                    detach_state=True,
                    record_stats=True,
                )
                loss.backward()

                if use_folded_clip:
                    grad_norm_t = compute_grad_norm(model.parameters())
                    clip_coef_t = torch.clamp(float(cfg.train.grad_clip) / (grad_norm_t + 1e-6), max=1.0)
                    optimizer.step(grad_scale=clip_coef_t)
                else:
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
                    optimizer.step()

                model.post_step()

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_s = max(1e-6, time.perf_counter() - t0)

                loss_val = float(loss.detach().float().item())
                grad_norm_val = float(grad_norm_t.detach().float().item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)
                if not (math.isfinite(loss_val) and math.isfinite(grad_norm_val)):
                    raise RuntimeError(
                        f"Non-finite training state at step {step + 1}: loss={loss_val}, grad_norm={grad_norm_val}"
                    )
                last_loss_val = loss_val
                completed = step + 1

                is_log = (step == start_step) or (completed % int(cfg.train.log_every) == 0) or (completed == total_steps)
                if is_log:
                    step_ms = dt_s * 1000.0
                    tok_per_sec = float(batch_tokens) / dt_s
                    if device.type == "cuda":
                        vram_alloc = float(torch.cuda.memory_allocated(device)) / float(1024 ** 3)
                        vram_res = float(torch.cuda.memory_reserved(device)) / float(1024 ** 3)
                        peak_vram = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
                    else:
                        vram_alloc = vram_res = peak_vram = 0.0

                    rec = sanitize_no_nan({
                        "event": "step",
                        "step": completed,
                        "loss": round(loss_val, 6),
                        "ce_loss": _finite_round(win_metrics.get("ce_loss"), 6),
                        "lr": lr_now,
                        "lr_phase": lr_phase(step, cfg.train),
                        "grad_norm": round(grad_norm_val, 4),
                        "tok_per_sec": round(tok_per_sec, 1),
                        "step_ms": round(step_ms, 2),
                        "depth_mean": _finite_round(win_metrics.get("depth_mean"), 5),
                        "r0_frac": _finite_round(win_metrics.get("r0_frac"), 5),
                        "r0_frac_text": _finite_round(win_metrics.get("r0_frac_text"), 5),
                        "r0_frac_vis": _finite_round(win_metrics.get("r0_frac_vis"), 5),
                        "r0_frac_aud": _finite_round(win_metrics.get("r0_frac_aud"), 5),
                        "mean_k_jump": _finite_round(win_metrics.get("mean_k_jump"), 4),
                        "std_k_jump": _finite_round(win_metrics.get("std_k_jump"), 4),
                        "tau_jump": _finite_round(win_metrics.get("tau_jump"), 5),
                        "va_bypass_frac": _finite_round(win_metrics.get("va_bypass_frac"), 5),
                        "slot_rate": _finite_round(win_metrics.get("slot_rate"), 5),
                        "page_rate": _finite_round(win_metrics.get("page_rate"), 5),
                        "fetch_rate": _finite_round(win_metrics.get("fetch_rate"), 5),
                        "peak_vram_gb": round(peak_vram, 3),
                        "vram_alloc_gib": round(vram_alloc, 3),
                        "vram_res_gib": round(vram_res, 3),
                        "n_accepted_tokens": int(win_metrics.get("n_accepted_tokens", 0)),
                        "n_serial_steps": int(win_metrics.get("n_serial_steps", 0)),
                        "cont_lanes": int(n_cont),
                    })
                    run.log_metrics(rec)
                    run.log_line(
                        f"step {completed:4d}/{total_steps} | loss {loss_val:.4f} | lr {lr_now:.2e} | "
                        f"{tok_per_sec:,.0f} tok/s ({step_ms:.1f}ms) | "
                        f"depth={rec['depth_mean']} r0={rec['r0_frac']} "
                        f"k={rec['mean_k_jump']}±{rec['std_k_jump']} tau_j={rec['tau_jump']} | "
                        f"va_byp={rec['va_bypass_frac']} cont={n_cont}/{batch_lanes} | "
                        f"vram={peak_vram:.2f}G"
                    )

                if run.stop_requested():
                    stopped = True
                    run.log_line(f"[stop] stop.flag detected at step {completed}; saving checkpoint and exiting.")
                    break

                # Mid-training evaluation (6 probes, skipping slow b1_bench)
                if (
                    int(cfg.eval.eval_every) > 0
                    and completed % int(cfg.eval.eval_every) == 0
                    and completed < total_steps
                ):
                    with preserve_model_probes(model):
                        mid_eval = run_v050_seq_eval(
                            model,
                            cfg,
                            tokenizer=tokenizer,
                            device=device,
                            suites=V050_SEQ_MID_PROBE_SUITES,
                            long_books_dir=long_books_dir,
                            eval_long_lens=eval_long_lens,
                            eval_long_books=eval_long_books,
                            eval_bundle=bundle,
                        )
                    ev_rec = sanitize_no_nan({"event": "eval", "step": completed, **mid_eval})
                    run.log_metrics(ev_rec)
                    run.log_line(
                        f"[eval] step {completed} | val_bpb={mid_eval.get('val_bpb')} | "
                        f"body={mid_eval.get('val_bpb_details', {}).get('val_bpb_body')} | "
                        f"copy_r32_acc={mid_eval.get('copy', {}).get('copy_real32_acc')} | "
                        f"carry_gain={mid_eval.get('longbook_carry', {}).get('longbook_carry_gain')}"
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if (
                    int(cfg.checkpoint.save_every) > 0
                    and completed % int(cfg.checkpoint.save_every) == 0
                    and completed > last_saved
                ):
                    _save_ckpt(completed)
        finally:
            if completed > last_saved:
                _save_ckpt(completed)

        return {
            "steps": completed,
            "stopped": stopped,
            "final_loss": last_loss_val,
            "tokens_seen": int(completed * batch_tokens),
        }


# ---------------------------------------------------------------------------
# Intent Derivation, 3-Arm Parity Ledger & Dry-Run Preflight
# ---------------------------------------------------------------------------

def _apply_ckpt_mode_override(arms: Mapping[str, ArmSpec], ckpt_mode: str | None) -> dict[str, ArmSpec]:
    if not ckpt_mode:
        return dict(arms)
    mode = str(ckpt_mode).strip().lower()
    use_ckpt = mode != "none"
    out: dict[str, ArmSpec] = {}
    for k, arm in arms.items():
        mo = copy.deepcopy(dict(arm.model_overrides or {}))
        if isinstance(mo.get("loop_omni_v5_seq"), dict):
            mo["loop_omni_v5_seq"]["ckpt_mode"] = mode
            mo["loop_omni_v5_seq"]["grad_checkpoint"] = use_ckpt
        out[k] = ArmSpec(
            name=arm.name,
            arch=arm.arch,
            base_config=arm.base_config,
            description=arm.description,
            model_overrides=mo,
            train_overrides=arm.train_overrides,
            data_overrides=arm.data_overrides,
            eval_overrides=arm.eval_overrides,
            probe_suites=arm.probe_suites,
            tags=arm.tags,
        )
    return out


def build_seq_arm_config(
    arm: ArmSpec,
    *,
    base_config: Path | str = DEFAULT_BASE_CONFIG,
    steps: int = DEFAULT_STEPS,
    batch_lanes: int = DEFAULT_BATCH_LANES,
    window_len: int = DEFAULT_WINDOW_LEN,
    eval_every: int | None = None,
    eval_batches: int | None = None,
    log_every: int | None = None,
    save_every: int | None = None,
    data_dir: str | None = None,
    long_books_dir: str | None = None,
    seed: int | None = None,
) -> tuple[dict[str, Any], Config, Path | None]:
    """Derive validated `(intent, Config, long_books_dir)` for any `(batch_lanes, window_len)`."""
    B = max(1, int(batch_lanes))
    W = max(2, int(window_len))
    bt = B * W
    # Keep cfg.model.sequence_len=1024 whenever divisible (parity with arm0/arm1 & generate_seq_jump),
    # falling back cleanly to window_len for tiny smoke configs (e.g., B=8, W=32 -> bt=256).
    if bt >= DEFAULT_EVAL_SEQ_LEN and (bt % DEFAULT_EVAL_SEQ_LEN) == 0:
        seq_len_cfg = DEFAULT_EVAL_SEQ_LEN
        micro_cfg = bt // DEFAULT_EVAL_SEQ_LEN
    else:
        seq_len_cfg = W
        micro_cfg = B

    cli_ov: dict[str, Any] = {
        "config": str(base_config),
        "short_seq_len": int(seq_len_cfg),
        "batch_tokens": int(bt),
        "micro_batch_size": int(micro_cfg),
        "steps": int(steps),
        "eval_every": (int(eval_every) if eval_every is not None else DEFAULT_EVAL_EVERY),
        "eval_batches": (int(eval_batches) if eval_batches is not None else DEFAULT_EVAL_BATCHES),
        "log_every": (int(log_every) if log_every is not None else DEFAULT_LOG_EVERY),
        "save_every": (int(save_every) if save_every is not None else int(steps)),
        "seed": (int(seed) if seed is not None else DEFAULT_SEED),
    }
    if data_dir is not None:
        cli_ov["data_dir"] = str(data_dir)
    if long_books_dir is not None:
        cli_ov["long_books_dir"] = str(long_books_dir)

    intent, cfg, lb_dir = build_arm_intent_from_spec(
        arm,
        base_config=base_config,
        project_root=_REPO_ROOT,
        world_size=1,
        steps=int(steps),
        cli_overrides=cli_ov,
        default_long_books_dir=DEFAULT_LONG_BOOKS_DIR,
    )
    return intent, cfg, lb_dir


def inspect_three_arm_ledger(
    selected_arms: Sequence[str] | None = None,
    *,
    arms_map: Mapping[str, ArmSpec] = V050_SEQ_50M_ARMS,
    vocab_size: int = 65536,
    base_config: Path | str = DEFAULT_BASE_CONFIG,
    steps: int = DEFAULT_STEPS,
    batch_lanes: int = DEFAULT_BATCH_LANES,
    window_len: int = DEFAULT_WINDOW_LEN,
    run_stage0_preflight: bool = True,
    assert_parity: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build selected arms on CPU, print exact waking param ledger vs `arm1_stateless = 46,753,511`, and run Stage-0 preflight."""
    names = list(selected_arms) if selected_arms else list(arms_map.keys())
    ledgers: dict[str, dict[str, Any]] = {}

    print("\n=== Loop-Omni v0.5.0-r2 Sequential 50M 3-Arm Waking Parameter Parity Ledger ===", flush=True)
    print(f"Reference baseline: arm1_stateless = {ARM1_REF_WAKING_PARAMS:,} waking params (gate: ±{PARITY_REL_TOL * 100:.1f}%)", flush=True)
    print(f"{'Arm':<20} {'Variant':<20} {'Total':>12} {'Waking':>12} {'Wake NonEmb':>12} {'Delta vs Arm1':>14} {'Stage0':>8}", flush=True)
    print("-" * 104, flush=True)

    for name in names:
        arm = arms_map[name]
        _, cfg, _ = build_seq_arm_config(
            arm,
            base_config=base_config,
            steps=steps,
            batch_lanes=batch_lanes,
            window_len=window_len,
        )
        cfg.model.vocab_size = int(vocab_size)
        model = build_model(cfg.model, compute_dtype=torch.float32)
        ledger = model.param_ledger()
        waking = int(ledger.get("waking", ledger["total"]))
        waking_non_emb = waking - int(ledger.get("emb", 0))
        rel = (waking - ARM1_REF_WAKING_PARAMS) / float(ARM1_REF_WAKING_PARAMS)
        rel_pct = 100.0 * rel

        preflight_ok = True
        if run_stage0_preflight:
            rep = run_preflight(
                model,
                cfg=cfg,
                check_kernels=False,
                check_causality=False,
                check_one_step=False,
                check_streaming=False,
                strict=False,
            )
            preflight_ok = bool(rep["ok"])
            if not preflight_ok:
                raise RuntimeError(
                    f"Stage-0 preflight failed for {name}: failed_gates={rep['failed_gates']} details={rep['details']}"
                )

        if assert_parity and abs(rel) > PARITY_REL_TOL:
            raise AssertionError(
                f"{name} waking params {waking:,} drifted {rel_pct:+.3f}% (> ±{PARITY_REL_TOL * 100:.1f}%) "
                f"vs arm1_stateless={ARM1_REF_WAKING_PARAMS:,}"
            )

        v_tag = str(cfg.model.get_arch_config("loop_omni_v5_seq")["variant"])
        print(
            f"{name:<20} {v_tag:<20} {int(ledger['total']):>12,} {waking:>12,} "
            f"{waking_non_emb:>12,} {rel_pct:>+13.3f}% {'OK' if preflight_ok else 'FAIL':>8}",
            flush=True,
        )
        ledgers[name] = sanitize_no_nan({
            "arch": cfg.model.arch,
            "variant": v_tag,
            "ledger": {k: int(v) for k, v in ledger.items()},
            "waking_delta_pct_vs_arm1": round(rel_pct, 4),
            "parity_ok": abs(rel) <= PARITY_REL_TOL,
            "preflight_ok": preflight_ok,
            "steps": int(cfg.train.num_steps),
            "batch_lanes": int(batch_lanes),
            "window_len": int(window_len),
            "batch_tokens": int(batch_lanes) * int(window_len),
            "total_tokens": int(cfg.train.total_tokens),
            "init_vocab_stat_prior": bool(cfg.train.init_vocab_stat_prior),
            "init_copy_prior": bool(cfg.train.init_copy_prior),
        })
        del model
    print("-" * 104 + "\n", flush=True)
    return ledgers


# ---------------------------------------------------------------------------
# Single-Arm Execution & CLI Entrypoint
# ---------------------------------------------------------------------------

def run_seq_arm(
    arm: ArmSpec,
    *,
    out_dir: Path | str,
    base_config: Path | str = DEFAULT_BASE_CONFIG,
    device: str | torch.device = "auto",
    steps: int = DEFAULT_STEPS,
    batch_lanes: int = DEFAULT_BATCH_LANES,
    window_len: int = DEFAULT_WINDOW_LEN,
    eval_every: int = DEFAULT_EVAL_EVERY,
    eval_batches: int = DEFAULT_EVAL_BATCHES,
    log_every: int = DEFAULT_LOG_EVERY,
    save_every: int | None = None,
    data_dir: str | None = None,
    long_books_dir: str | None = None,
    seed: int = DEFAULT_SEED,
    eval_long_lens: Sequence[int] = (4096, 16384),
    eval_long_books: int = 2,
    probe_suites: Sequence[str] | None = None,
    resume: bool = False,
    eval_only: bool = False,
    dry_run: bool = False,
    cuda_mem_fraction: float = 0.0,
) -> dict[str, Any]:
    """Execute one sequential-in-time arm: train -> checkpoint -> 7 unified probes -> strict zero-NaN summary.json."""
    eff_dev = resolve_device(device)
    out_root = Path(out_dir)
    arm_dir = out_root if out_root.name == arm.name else (out_root / arm.name)
    resolved_suites = tuple(probe_suites) if probe_suites is not None else tuple(arm.probe_suites or V050_SEQ_PROBE_SUITES)

    intent, cfg, eff_lb_dir = build_seq_arm_config(
        arm,
        base_config=base_config,
        steps=steps,
        batch_lanes=batch_lanes,
        window_len=window_len,
        eval_every=eval_every,
        eval_batches=eval_batches,
        log_every=log_every,
        save_every=save_every,
        data_dir=data_dir,
        long_books_dir=long_books_dir,
        seed=seed,
    )

    if dry_run:
        plan = sanitize_no_nan({
            "dry_run": True,
            "arm": arm.name,
            "arm_dir": str(arm_dir),
            "device": str(eff_dev),
            "steps": int(cfg.train.num_steps),
            "batch_lanes": int(batch_lanes),
            "window_len": int(window_len),
            "batch_tokens": int(batch_lanes) * int(window_len),
            "total_tokens": int(cfg.train.total_tokens),
            "eval_every": int(cfg.eval.eval_every),
            "eval_batches": int(cfg.eval.eval_batches),
            "probe_suites": list(resolved_suites),
            "resume": bool(resume),
            "eval_only": bool(eval_only),
        })
        print(
            f"[DRY-RUN][{arm.name}] steps={plan['steps']} | B={batch_lanes} W={window_len} "
            f"({plan['batch_tokens']:,} tok/step, {plan['total_tokens']:,} tot) | "
            f"probes={list(resolved_suites)} | out={arm_dir}",
            flush=True,
        )
        return plan

    if resume and not eval_only:
        done, cached = is_arm_completed(arm_dir, target_steps=int(cfg.train.num_steps))
        if done and cached is not None:
            print(f"[SKIP][{arm.name}] already completed (DONE_RC=0, summary={arm_dir / SUMMARY_FILENAME})", flush=True)
            return cached

    arm_dir.mkdir(parents=True, exist_ok=True)
    apply_cuda_memory_fraction(eff_dev, cuda_mem_fraction)
    compute_dtype = pick_compute_dtype(eff_dev)
    dist_ctx = DistContext(distributed=False, rank=0, local_rank=0, world_size=1, backend=None, device=eff_dev)

    try:
        t0 = time.perf_counter()
        train_result: dict[str, Any] | None = None
        if not eval_only:
            if eff_dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(eff_dev)
            run = RunLogger(arm_dir)
            try:
                if not resume:
                    run.write_intent(intent)
                    atomic_write_json(arm_dir / "intent.json", sanitize_no_nan(intent))
                run.write_job_info()
                train_result = run_seq_training(
                    cfg=cfg,
                    arm=arm,
                    run=run,
                    device=eff_dev,
                    batch_lanes=batch_lanes,
                    window_len=window_len,
                    resume=resume,
                    long_books_dir=eff_lb_dir,
                    eval_long_lens=eval_long_lens,
                    eval_long_books=eval_long_books,
                )
            finally:
                run.close()
        train_wall_s = time.perf_counter() - t0

        peak_alloc_gib = (
            round(float(torch.cuda.max_memory_allocated(eff_dev)) / float(1024 ** 3), 3)
            if eff_dev.type == "cuda"
            else 0.0
        )
        peak_res_gib = (
            round(float(torch.cuda.max_memory_reserved(eff_dev)) / float(1024 ** 3), 3)
            if eff_dev.type == "cuda"
            else 0.0
        )

        gc.collect()
        if eff_dev.type == "cuda":
            torch.cuda.empty_cache()

        ckpt_path = find_arm_checkpoint(arm_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in {arm_dir} / {arm_dir / 'checkpoints'}")

        tok_dir = Path(cfg.data.tokenizer_dir)
        if not tok_dir.is_absolute():
            tok_dir = _REPO_ROOT / tok_dir
        tokenizer = load_tokenizer("bpe", tok_dir)
        cfg.model.vocab_size = int(tokenizer.vocab_size)
        seed_all(int(cfg.train.seed))

        model = build_model(cfg.model, compute_dtype=compute_dtype).to(eff_dev)
        if hasattr(model, "set_bos_id"):
            model.set_bos_id(tokenizer.bos_id)
        payload = load_checkpoint(ckpt_path, device="cpu")
        model.load_state_dict(payload["model"])
        if hasattr(model, "refresh_bf16_shadows"):
            model.refresh_bf16_shadows()
        model.eval()

        eval_result = run_v050_seq_eval(
            model,
            cfg,
            tokenizer=tokenizer,
            device=eff_dev,
            suites=resolved_suites,
            long_books_dir=eff_lb_dir,
            eval_long_lens=eval_long_lens,
            eval_long_books=eval_long_books,
        )

        # Append final eval record to metrics.jsonl
        run_post = RunLogger(arm_dir)
        try:
            run_post.log_metrics(sanitize_no_nan({"event": "final_eval", "step": int(payload.get("step", 0)), **eval_result}))
        finally:
            run_post.close()

        summary = build_ablation_summary(
            arm=arm,
            cfg=cfg,
            ckpt_path=ckpt_path,
            payload=payload,
            model=model,
            device=eff_dev,
            dist_ctx=dist_ctx,
            train_result=train_result,
            train_wall_s=train_wall_s,
            peak_vram_alloc_gib=peak_alloc_gib,
            peak_vram_res_gib=peak_res_gib,
            eval_result=eval_result,
        )
        summary["train"]["batch_lanes"] = int(batch_lanes)
        summary["train"]["window_len"] = int(window_len)
        summary["train"]["seq_paradigm"] = "sequential_in_time_parallel_streams"
        summary["param_ledger"] = {k: int(v) for k, v in model.param_ledger().items()}
        summary = sanitize_no_nan(summary)

        summary_path = arm_dir / SUMMARY_FILENAME
        atomic_write_json(summary_path, summary)
        atomic_write_text(arm_dir / DONE_RC_FILENAME, "0\n")

        b1_s = eval_result.get("b1_bench") or {}
        print(
            f"[DONE][{arm.name}] step={summary.get('step')} | "
            f"val_bpb={eval_result.get('val_bpb')} | "
            f"body_bpb={(eval_result.get('val_bpb_details') or {}).get('val_bpb_body')} | "
            f"b1_tps={b1_s.get('decode_tok_per_sec')} k_jump={b1_s.get('mean_k_jump')} | "
            f"summary={summary_path}",
            flush=True,
        )
        return summary
    except Exception:
        if not dry_run:
            try:
                atomic_write_text(arm_dir / DONE_RC_FILENAME, "1\n")
            except OSError:
                pass
        raise


def build_arg_parser(arms_map: Mapping[str, ArmSpec] = V050_SEQ_50M_ARMS) -> argparse.ArgumentParser:
    arm_names = list(arms_map.keys())
    parser = argparse.ArgumentParser(
        description="Loop-Omni v0.5.0-r2 Sequential-in-Time (B=64, W=256) 3-Arm 50M Falsification CLI"
    )
    parser.add_argument("--arm", default=None, choices=arm_names, help=f"Single arm ({', '.join(arm_names)})")
    parser.add_argument("--arms", default=None, help="Comma-separated arm list or 'all' (mutually exclusive with --arm)")
    parser.add_argument("--list-arms", action="store_true", help="List available arms and exit")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help=f"Optimizer steps (default: {DEFAULT_STEPS})")
    parser.add_argument("--batch-lanes", type=int, default=DEFAULT_BATCH_LANES, help=f"Persistent stream lanes B (default: {DEFAULT_BATCH_LANES})")
    parser.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN, help=f"Rolling TBTT window length W (default: {DEFAULT_WINDOW_LEN})")
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY, help=f"Mid-training eval interval (default: {DEFAULT_EVAL_EVERY})")
    parser.add_argument("--eval-batches", type=int, default=DEFAULT_EVAL_BATCHES, help=f"Validation batches per eval (default: {DEFAULT_EVAL_BATCHES})")
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY, help=f"Telemetry log interval (default: {DEFAULT_LOG_EVERY})")
    parser.add_argument("--save-every", type=int, default=None, help="Checkpoint interval (default: --steps)")
    parser.add_argument("--data-dir", default=None, help=f"Multimodal corpus dir (default: {DEFAULT_MM_CORPUS})")
    parser.add_argument("--long-books-dir", default=str(DEFAULT_LONG_BOOKS_DIR), help="Sleep-books dir for longbook_carry")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help=f"Output root directory (default: {DEFAULT_OUT_DIR})")
    parser.add_argument("--config", default=str(DEFAULT_BASE_CONFIG), help="Base config JSON path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--device", default="auto", help="Device: auto / cpu / cuda / cuda:N")
    parser.add_argument("--ckpt-mode", default=None, choices=["none", "kda", "deep3", "kda+deep3", "all"], help="Optional activation checkpoint override")
    parser.add_argument("--eval-long-lens", default="4096,16384", help="Long-book eval lengths (comma-separated)")
    parser.add_argument("--eval-long-books", type=int, default=2, help="Number of unseen books for longbook_carry")
    parser.add_argument("--probes", default=None, help="Optional comma-separated probe suite override")
    parser.add_argument("--cuda-mem-fraction", type=float, default=0.0, help="Optional per-process CUDA VRAM cap")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate latest checkpoint")
    parser.add_argument("--dry-run", action="store_true", help="Print 3-arm param parity ledger + Stage-0 preflight without training")
    parser.add_argument("--resume", action="store_true", help="Skip completed arms (DONE_RC=0) or resume latest checkpoint")
    return parser


def _resolve_selected_arms(
    args: argparse.Namespace,
    arms_map: Mapping[str, ArmSpec],
    parser: argparse.ArgumentParser,
) -> list[str]:
    if args.arm is not None and args.arms is not None:
        parser.error("--arm and --arms are mutually exclusive")
    if args.arm is not None:
        return [str(args.arm)]
    raw = "all" if args.arms is None else str(args.arms).strip()
    if not raw or raw.lower() == "all":
        return list(arms_map.keys())
    selected: list[str] = []
    for tok in raw.split(","):
        name = tok.strip()
        if not name:
            continue
        if name not in arms_map:
            parser.error(f"Unknown arm {name!r}; expected one of {list(arms_map.keys())}")
        if name not in selected:
            selected.append(name)
    if not selected:
        parser.error("No valid arms selected")
    return selected


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser(V050_SEQ_50M_ARMS)
    args = parser.parse_args(list(argv) if argv is not None else None)
    active_arms = _apply_ckpt_mode_override(V050_SEQ_50M_ARMS, args.ckpt_mode)

    if args.list_arms:
        print("Available v0.5.0-r2 sequential ablation arms:")
        for name, spec in active_arms.items():
            print(f"  - {name}: {spec.description}")
        return {"arms": list(active_arms.keys())}

    selected = _resolve_selected_arms(args, active_arms, parser)
    eval_long_lens = parse_eval_long_lens(args.eval_long_lens)
    probe_override = (
        tuple(s.strip() for s in str(args.probes).split(",") if s.strip())
        if args.probes
        else None
    )

    if args.dry_run:
        ledgers = inspect_three_arm_ledger(
            selected,
            arms_map=active_arms,
            base_config=args.config,
            steps=args.steps,
            batch_lanes=args.batch_lanes,
            window_len=args.window_len,
            run_stage0_preflight=True,
            assert_parity=True,
        )
        plans: dict[str, Any] = {}
        for arm_name in selected:
            plans[arm_name] = run_seq_arm(
                active_arms[arm_name],
                out_dir=args.out_dir,
                base_config=args.config,
                device=args.device,
                steps=args.steps,
                batch_lanes=args.batch_lanes,
                window_len=args.window_len,
                eval_every=args.eval_every,
                eval_batches=args.eval_batches,
                log_every=args.log_every,
                save_every=args.save_every,
                data_dir=args.data_dir,
                long_books_dir=args.long_books_dir,
                seed=args.seed,
                eval_long_lens=eval_long_lens,
                eval_long_books=args.eval_long_books,
                probe_suites=probe_override,
                resume=bool(args.resume),
                eval_only=bool(args.eval_only),
                dry_run=True,
                cuda_mem_fraction=float(args.cuda_mem_fraction),
            )
        return sanitize_no_nan({"dry_run": True, "ledgers": ledgers, "plans": plans})

    results: dict[str, Any] = {}
    for arm_name in selected:
        results[arm_name] = run_seq_arm(
            active_arms[arm_name],
            out_dir=args.out_dir,
            base_config=args.config,
            device=args.device,
            steps=args.steps,
            batch_lanes=args.batch_lanes,
            window_len=args.window_len,
            eval_every=args.eval_every,
            eval_batches=args.eval_batches,
            log_every=args.log_every,
            save_every=args.save_every,
            data_dir=args.data_dir,
            long_books_dir=args.long_books_dir,
            seed=args.seed,
            eval_long_lens=eval_long_lens,
            eval_long_books=args.eval_long_books,
            probe_suites=probe_override,
            resume=bool(args.resume),
            eval_only=bool(args.eval_only),
            dry_run=False,
            cuda_mem_fraction=float(args.cuda_mem_fraction),
        )

    if len(selected) > 1:
        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            out_root / AGGREGATE_SUMMARY_FILENAME,
            sanitize_no_nan({"arms": selected, "results": results}),
        )
    return results


if __name__ == "__main__":
    main()
