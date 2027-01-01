# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0-r2 4-Arm Pareto Frontier Fill-In CLI (`seq0` vs `seq2` Iso-Bandwidth Calibration).

Reuses the exact frozen `LoopOmniV5SeqModel` engine and `run_seq_arm` pipeline from
`scripts/ablate_v050_seq_50m.py` with zero model code changes, adding 4 calibrated Pareto points:

  - `seq0_ultra_d075`    (`46,716,115`): `seq0_stateless_k1` with `loop_target_depth=0.75` (`HBM ~8.7M`, Iso-BW vs `arm2a/2b`)
  - `seq0_fast_d13`      (`46,716,115`): `seq0_stateless_k1` with `loop_target_depth=1.30` (`HBM ~11.6M`, Iso-BW vs `seq2`)
  - `seq2_k15_46m`       (`46,782,795`): `seq2_wide_m4_jump4` with `jump_target_k=1.50` (`HBM ~17.5M`, gentle jump rate)
  - `seq2_bigcore_isobw` (`59,365,707`): `seq2_wide_m4_jump4` with 2x Core MoE (`shared=1536, routed=256, cap=8`, `HBM ~18.3M` Iso-BW vs `seq0`)

Usage:
    python -B scripts/ablate_v050_seq_pareto_50m.py --list-arms
    python -B scripts/ablate_v050_seq_pareto_50m.py --dry-run
    python -B scripts/ablate_v050_seq_pareto_50m.py --arm seq0_fast_d13 --steps 1200 --ckpt-mode none
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ablate_v050_seq_50m import (
    DEFAULT_BASE_CONFIG,
    DEFAULT_BATCH_LANES,
    DEFAULT_EVAL_BATCHES,
    DEFAULT_EVAL_EVERY,
    DEFAULT_LOG_EVERY,
    DEFAULT_LONG_BOOKS_DIR,
    DEFAULT_MM_CORPUS,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    DEFAULT_WINDOW_LEN,
    V050_SEQ_50M_ARMS,
    _apply_ckpt_mode_override,
    _resolve_selected_arms,
    run_seq_arm,
    sanitize_no_nan,
)
from src.loop_omni.engine.ablation import AGGREGATE_SUMMARY_FILENAME, parse_eval_long_lens
from src.loop_omni.spec import ArmSpec, atomic_write_json

DEFAULT_PARETO_OUT_DIR = _REPO_ROOT / "runs" / "ablate_v050_seq_pareto_50m"


def _clone_seq_arm(name: str, base_name: str, ov_v5: dict[str, Any], desc: str) -> ArmSpec:
    base = V050_SEQ_50M_ARMS[base_name]
    mo = dict(base.model_overrides or {})
    mo["loop_omni_v5_seq"] = {**dict(mo["loop_omni_v5_seq"]), **ov_v5}
    return ArmSpec(
        name=name,
        arch=base.arch,
        base_config=base.base_config,
        description=desc,
        model_overrides=mo,
        train_overrides=dict(base.train_overrides or {}),
        data_overrides=dict(base.data_overrides or {}),
        eval_overrides=dict(base.eval_overrides or {}),
        probe_suites=base.probe_suites,
    )


V050_SEQ_PARETO_50M_ARMS: dict[str, ArmSpec] = {
    "seq0_ultra_d075": _clone_seq_arm(
        "seq0_ultra_d075",
        "seq0_stateless_k1",
        {"loop_target_depth": 0.75, "loop_warmup_depth": 1.50},
        "v0.5.0-r2 Pareto: seq0_stateless_k1 at target_depth=0.75 (HBM ~8.7M, Iso-BW vs arm2a/2b)",
    ),
    "seq0_fast_d13": _clone_seq_arm(
        "seq0_fast_d13",
        "seq0_stateless_k1",
        {"loop_target_depth": 1.30, "loop_warmup_depth": 2.00},
        "v0.5.0-r2 Pareto: seq0_stateless_k1 at target_depth=1.30 (HBM ~11.6M, Iso-BW vs seq2)",
    ),
    "seq2_k15_46m": _clone_seq_arm(
        "seq2_k15_46m",
        "seq2_wide_m4_jump4",
        {"jump_target_k": 1.50},
        "v0.5.0-r2 Pareto: seq2_wide_m4_jump4 at jump_target_k=1.50 (46.78M, HBM ~17.5M)",
    ),
    "seq2_bigcore_isobw": _clone_seq_arm(
        "seq2_bigcore_isobw",
        "seq2_wide_m4_jump4",
        {"moe_core_shared_dim": 1536, "moe_core_routed_dim": 256, "moe_block_cap": 8},
        "v0.5.0-r2 Pareto: seq2_wide_m4_jump4 with 2x Core MoE (59.37M, HBM ~18.3M Iso-BW vs seq0)",
    ),
}


def build_arg_parser() -> argparse.ArgumentParser:
    arm_names = list(V050_SEQ_PARETO_50M_ARMS.keys())
    ap = argparse.ArgumentParser(description="Loop-Omni v0.5.0-r2 4-Arm Pareto Fill-In CLI")
    ap.add_argument("--arm", default=None, choices=arm_names, help=f"Single arm ({', '.join(arm_names)})")
    ap.add_argument("--arms", default=None, help="Comma-separated arm list or 'all'")
    ap.add_argument("--list-arms", action="store_true", help="List available Pareto fill-in arms and exit")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--batch-lanes", type=int, default=DEFAULT_BATCH_LANES)
    ap.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN)
    ap.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    ap.add_argument("--eval-batches", type=int, default=DEFAULT_EVAL_BATCHES)
    ap.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--data-dir", default=None, help=f"Multimodal corpus dir (default: {DEFAULT_MM_CORPUS})")
    ap.add_argument("--long-books-dir", default=str(DEFAULT_LONG_BOOKS_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_PARETO_OUT_DIR))
    ap.add_argument("--config", default=str(DEFAULT_BASE_CONFIG))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-mode", default=None, choices=["none", "kda", "deep3", "kda+deep3", "all"])
    ap.add_argument("--eval-long-lens", default="4096,16384")
    ap.add_argument("--eval-long-books", type=int, default=2)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    active_arms = _apply_ckpt_mode_override(V050_SEQ_PARETO_50M_ARMS, args.ckpt_mode)

    if args.list_arms:
        print("Available v0.5.0-r2 Pareto fill-in arms:")
        for name, spec in active_arms.items():
            print(f"  - {name}: {spec.description}")
        return {"arms": list(active_arms.keys())}

    selected = _resolve_selected_arms(args, active_arms, parser)
    eval_long_lens = parse_eval_long_lens(args.eval_long_lens)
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
            resume=bool(args.resume),
            eval_only=bool(args.eval_only),
            dry_run=bool(args.dry_run),
        )
    if (not args.dry_run) and len(selected) > 1:
        out_root = Path(args.out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            out_root / AGGREGATE_SUMMARY_FILENAME,
            sanitize_no_nan({"arms": selected, "results": results}),
        )
    return results


if __name__ == "__main__":
    main()
