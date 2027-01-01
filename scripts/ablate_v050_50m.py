# -*- coding: utf-8 -*-
"""Loop-Omni v0.5.0 50M 4-Arm Dynamic-K + Dynamic-M Falsification CLI (`scripts/ablate_v050_50m.py`).

Thin declarative shell reusing `engine.ablation`, `engine.trainer`, `engine.preflight`,
`data.bundle`, `models.build_model`, and `probes/` with zero duplicated loop logic:
  - Arm 0 (`arm0_v040`):     3+4+1 v0.4.0 baseline (`46,735,119` waking trainable params)
  - Arm 1 (`arm1_stateless`): 4L Prelude + 4L Stateless Core (`E=28`) + 1L Coda (`46,753,511`, `+0.039%`)
  - Arm 2a (`arm2a_fixed44`): 4L Prelude + Fixed `K=4, M=4` Wide Core (`E=26, CAP=6`) + 2L Micro-Coda (`~46.78M`, `+0.11%`)
  - Arm 2b (`arm2b_dyn_km`):  4L Prelude + Dynamic `K in [1,8]` Route B2 + Dynamic `M in [1,8]` (`E=26, CAP=6`) (`~46.83M`, `+0.20%`)

Usage:
    python -B scripts/ablate_v050_50m.py --dry-run
    python -B scripts/ablate_v050_50m.py --arms all --steps 1200 --out-dir runs/ablate_v050_50m
    python -B scripts/ablate_v050_50m.py --arms arm2a_fixed44,arm2b_dyn_km --steps 1200 --resume
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from src.loop_omni.data.bundle import (
    DataBundle,
    build_data_bundle,
    check_mix_manifest_gate,
    read_mm_manifest_meta,
)
from src.loop_omni.data.mm_stream import MMBatchPrefetcher, MMShardedDataset
from src.loop_omni.engine.ablation import (
    build_arm_intent_from_spec,
    run_ablation_cli,
    run_ablation_probes,
)
from src.loop_omni.engine.preflight import run_preflight
from src.loop_omni.engine.trainer import run_training as core_run_training
from src.loop_omni.models import build_model, get_model_spec
from src.loop_omni.probes import run_probe_suite
from src.loop_omni.spec import ArmSpec, TrainHooks

DEFAULT_BASE_CONFIG = _REPO_ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json"
DEFAULT_MM_CORPUS = "data/derived/loop-omni-v0.4.0-books-mm"
DEFAULT_TEXT_VAL_CORPUS = "data/derived/loop-omni-50m-mix-bpe-65536-6f668b5f"
DEFAULT_LONG_BOOKS_DIR = _REPO_ROOT / "data" / "derived" / "loop-omni-v0.4.0-sleep-books"
DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "ablate_v050_50m"
DEFAULT_VIS_RATIO = 0.15
DEFAULT_AUD_RATIO = 0.10
DEFAULT_STEPS = 1200

V050_MID_PROBE_SUITES: tuple[str, ...] = (
    "val_bpb",
    "rare_val_bpb",
    "mm_r0",
    "copy",
    "niah_2hop",
    "longbook_carry",
)

V050_PROBE_SUITES: tuple[str, ...] = (
    *V050_MID_PROBE_SUITES,
    "b1_bench",
)

_COMMON_TRAIN: dict[str, Any] = {
    "batch_tokens": 16384,
    "micro_batch_size": 4,
    "total_tokens": DEFAULT_STEPS * 16384,
    "lr": 0.008,
    "warmup_steps": 200,
    "wsd_decay_ratio": 0.2,
    "seed": 0,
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
    "eval_every": 400,
    "eval_batches": 16,
    "sample_every": 800,
}

V050_50M_ARMS: dict[str, ArmSpec] = {
    "arm0_v040": ArmSpec(
        name="arm0_v040",
        arch="loop_omni_v4",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.4.0 3+4+1 single-pyramid baseline (46.74M waking, sleep disabled)",
        model_overrides={
            "arch": "loop_omni_v4",
            "sequence_len": 1024,
            "loop_omni_v4": {
                "enable_multimodal": True,
                "enable_sleep": False,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_PROBE_SUITES,
    ),
    "arm1_stateless": ArmSpec(
        name="arm1_stateless",
        arch="loop_omni_v5",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0 Arm 1: 4L Prelude + 4L Stateless Core (E=28, SwiGLU-384) + 1L Coda",
        model_overrides={
            "arch": "loop_omni_v5",
            "sequence_len": 1024,
            "loop_omni_v4": None,
            "loop_omni_v5": {
                "variant": "stateless_core",
                "prelude_layers": 4,
                "core_layers": 4,
                "coda_layers": 1,
                "moe_routed_core": 28,
                "stateless_mixer_ffn_dim": 384,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_PROBE_SUITES,
    ),
    "arm2a_fixed44": ArmSpec(
        name="arm2a_fixed44",
        arch="loop_omni_v5",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0 Arm 2a: Fixed K=4, M=4 SymPacker + WideCore (E=26, CAP=6) + 2L MicroCoda",
        model_overrides={
            "arch": "loop_omni_v5",
            "sequence_len": 1024,
            "loop_omni_v4": None,
            "loop_omni_v5": {
                "variant": "sym_packer_wide_core",
                "dynamic_k": False,
                "dynamic_m": False,
                "k_max": 4,
                "m_max": 4,
                "k_target": 4.0,
                "m_target": 4.0,
                "fixed_k": 4,
                "fixed_m": 4,
                "moe_routed_core": 26,
                "moe_block_cap": 6,
                "packer_ffn_dim": 512,
                "micro_coda_ffn_dim": 640,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_PROBE_SUITES,
    ),
    "arm2b_dyn_km": ArmSpec(
        name="arm2b_dyn_km",
        arch="loop_omni_v5",
        base_config=str(DEFAULT_BASE_CONFIG),
        description="v0.5.0 Arm 2b: Dynamic K in [1,8] Route B2 + Dynamic M in [1,8] WideCore (E=26, CAP=6)",
        model_overrides={
            "arch": "loop_omni_v5",
            "sequence_len": 1024,
            "loop_omni_v4": None,
            "loop_omni_v5": {
                "variant": "sym_packer_wide_core",
                "dynamic_k": True,
                "dynamic_m": True,
                "k_max": 8,
                "m_max": 8,
                "k_target": 4.0,
                "m_target": 4.0,
                "fixed_k": 4,
                "fixed_m": 4,
                "moe_routed_core": 26,
                "moe_block_cap": 6,
                "boundary_route": "b2",
                "packer_ffn_dim": 512,
                "micro_coda_ffn_dim": 640,
                "raw_local_window": 48,
                "max_raw_tokens": 96,
                "enable_multimodal": True,
                "ckpt_mode": "deep3",
                "grad_checkpoint": True,
            },
        },
        train_overrides=_COMMON_TRAIN,
        data_overrides=_COMMON_DATA,
        eval_overrides=_COMMON_EVAL,
        probe_suites=V050_PROBE_SUITES,
    ),
}


def build_v050_mm_data_bundle(
    cfg: Any,
    *,
    vis_ratio: float = DEFAULT_VIS_RATIO,
    aud_ratio: float = DEFAULT_AUD_RATIO,
    **kwargs: Any,
) -> DataBundle:
    """DataBundle factory enforcing `vis_ratio=0.15, aud_ratio=0.10` on `mm_v3` streams."""
    if str(getattr(getattr(cfg, "data", None), "kind", "")) != "mm_v3":
        return build_data_bundle(cfg, **kwargs)

    from src.tokenizer import load_tokenizer

    root = Path(kwargs.get("root") or _REPO_ROOT)
    dist_ctx = kwargs.get("dist_ctx")
    rank = int(kwargs["rank"]) if kwargs.get("rank") is not None else int(getattr(dist_ctx, "rank", 0))
    world_size = int(kwargs["world_size"]) if kwargs.get("world_size") is not None else int(getattr(dist_ctx, "world_size", 1))
    device = torch.device(kwargs["device"]) if kwargs.get("device") is not None else (
        torch.device(dist_ctx.device) if dist_ctx is not None else torch.device("cpu")
    )
    tokenizer = kwargs.get("tokenizer")
    if tokenizer is None:
        tok_dir = Path(cfg.data.tokenizer_dir)
        if not tok_dir.is_absolute():
            tok_dir = root / tok_dir
        tokenizer = load_tokenizer("bpe", tok_dir)
    if kwargs.get("inject_vocab_size", True) and hasattr(cfg, "model"):
        cfg.model.vocab_size = tokenizer.vocab_size
    token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    corpus_path = Path(cfg.data.corpus)
    if not corpus_path.is_absolute():
        corpus_path = root / corpus_path
    require_gate = bool(kwargs.get("require_gate", True))
    if require_gate:
        check_mix_manifest_gate(corpus_path, run=kwargs.get("run"))
    data_meta = read_mm_manifest_meta(corpus_path, run=kwargs.get("run"))

    seq_len = int(cfg.model.sequence_len)
    micro = int(cfg.train.micro_batch_size)
    seed = int(cfg.train.seed)
    multi_lane = bool(getattr(cfg.train, "multi_lane_batch", True))
    train_stream = train_loader = val_loader = None

    if bool(kwargs.get("include_train", True)):
        train_ds = MMShardedDataset(
            corpus_path,
            sequence_len=seq_len,
            split="train",
            rank=rank,
            world_size=world_size,
            seed=seed,
            device=device,
            require_gate=require_gate,
            multi_lane_text=multi_lane,
            vis_ratio=float(vis_ratio),
            aud_ratio=float(aud_ratio),
        )
        if bool(kwargs.get("prefetch", True)):
            train_stream = MMBatchPrefetcher(
                train_ds,
                batch_size=micro,
                device=device,
                num_buffers=int(kwargs.get("mm_prefetch_buffers", 2)),
            )
        else:
            train_stream = train_ds
        train_loader = train_stream

    if bool(kwargs.get("include_val", True)):
        val_loader = MMShardedDataset(
            corpus_path,
            sequence_len=seq_len,
            split="val",
            rank=0,
            world_size=1,
            seed=seed,
            device=device,
            require_gate=require_gate,
            vis_ratio=float(vis_ratio),
            aud_ratio=float(aud_ratio),
        )

    lb_raw = kwargs.get("long_books_dir") or DEFAULT_LONG_BOOKS_DIR
    lb_dir = Path(lb_raw) if lb_raw else None
    return DataBundle(
        kind="mm_v3",
        tokenizer=tokenizer,
        token_bytes=token_bytes,
        train_stream=train_stream,
        train_loader=train_loader,
        val_loader=val_loader,
        data_meta=data_meta,
        device=device,
        rank=rank,
        world_size=world_size,
        sequence_len=seq_len,
        micro_batch_size=micro,
        multi_lane_batch=multi_lane,
        long_books_dir=(lb_dir if (lb_dir is not None and lb_dir.is_dir()) else None),
    )


def _v050_train_fn(
    *,
    cfg: Any,
    run: Any,
    device: torch.device,
    project_root: Path,
    resume: bool,
    use_cuda_graph: bool,
    dist_ctx: Any,
    arm: ArmSpec,
    **_: Any,
) -> dict[str, Any]:
    """Trainer wrapper injecting `vis_ratio=0.15/aud_ratio=0.10` bundle + every-400-step full probes."""

    def _on_eval(step: int, model: torch.nn.Module, bundle: DataBundle, dist_ctx: Any = None, **__: Any) -> dict[str, Any]:
        if dist_ctx is not None and not getattr(dist_ctx, "is_main", True):
            return {}
        lb_dir = getattr(bundle, "long_books_dir", None)
        if lb_dir is None and DEFAULT_LONG_BOOKS_DIR.is_dir():
            lb_dir = DEFAULT_LONG_BOOKS_DIR
        return run_probe_suite(
            model,
            cfg=cfg,
            bundle=bundle,
            suites=V050_MID_PROBE_SUITES,
            device=device,
            long_books_dir=lb_dir,
            suite_kwargs={
                "mm_r0": {"eval_batches": 4, "rows_per_batch": 4},
            },
            skip_incompatible=True,
            catch_errors=True,
        )

    hooks = TrainHooks(
        project_root=project_root,
        build_data_bundle_fn=build_v050_mm_data_bundle,
        on_eval_fn=_on_eval,
    )
    return core_run_training(
        cfg,
        run,
        device=device,
        project_root=project_root,
        resume=resume,
        use_cuda_graph=use_cuda_graph,
        dist_ctx=dist_ctx,
        hooks=hooks,
        model_spec=get_model_spec(cfg.model.arch),
    )


def _v050_eval_fn(
    *,
    model: torch.nn.Module,
    cfg: Any,
    tokenizer: Any,
    device: torch.device,
    suites: Sequence[str],
    long_books_dir: Path | None,
    eval_long_lens: Sequence[int],
    eval_long_books: int,
    probe_kwargs: dict[str, Any],
    suite_kwargs: dict[str, Any] | None,
    **_: Any,
) -> dict[str, Any]:
    """Post-training Rank-0 evaluation using the exact same `vis_ratio=0.15, aud_ratio=0.10` DataBundle."""
    eff_lb = long_books_dir if (long_books_dir is not None and Path(long_books_dir).is_dir()) else (
        DEFAULT_LONG_BOOKS_DIR if DEFAULT_LONG_BOOKS_DIR.is_dir() else None
    )
    with build_v050_mm_data_bundle(
        cfg,
        tokenizer=tokenizer,
        root=_REPO_ROOT,
        device=device,
        include_train=False,
        include_val=True,
        long_books_dir=eff_lb,
    ) as eval_bundle:
        return run_ablation_probes(
            model,
            cfg,
            suites=suites,
            device=device,
            bundle=eval_bundle,
            tokenizer=tokenizer,
            long_books_dir=eff_lb,
            eval_long_lens=eval_long_lens,
            eval_long_books=eval_long_books,
            probe_kwargs=probe_kwargs,
            suite_kwargs=suite_kwargs,
            v040_compat=False,
        )


def inspect_four_arm_ledger(
    selected_arms: Sequence[str] | None = None,
    *,
    vocab_size: int = 65536,
    base_config: Path | str = DEFAULT_BASE_CONFIG,
    run_stage0_preflight: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build selected arms on CPU, print exact waking trainable parameter ledger, and verify ±0.25% parity."""
    names = list(selected_arms) if selected_arms else list(V050_50M_ARMS.keys())
    ledgers: dict[str, dict[str, Any]] = {}
    ref_waking: int | None = None

    print("\n=== Loop-Omni v0.5.0 50M 4-Arm Exact Waking Parameter Ledger ===", flush=True)
    print(f"{'Arm':<18} {'Arch/Variant':<26} {'Total':>12} {'Waking':>12} {'Wake NonEmb':>12} {'Delta vs Arm0':>14}", flush=True)
    print("-" * 98, flush=True)

    for name in names:
        arm = V050_50M_ARMS[name]
        _, cfg, _ = build_arm_intent_from_spec(arm, base_config=base_config, project_root=_REPO_ROOT)
        cfg.model.vocab_size = int(vocab_size)
        model = build_model(cfg.model, compute_dtype=torch.float32)
        ledger = model.param_ledger()
        waking = int(ledger.get("waking", ledger["total"]))
        waking_non_emb = waking - int(ledger.get("emb", 0))
        if ref_waking is None:
            ref_waking = waking
        rel_pct = 100.0 * (waking - ref_waking) / float(max(1, ref_waking))
        variant_tag = (
            cfg.model.arch
            if cfg.model.arch != "loop_omni_v5"
            else f"v5:{cfg.model.get_arch_config('loop_omni_v5')['variant']}"
        )
        print(
            f"{name:<18} {variant_tag:<26} {int(ledger['total']):>12,} {waking:>12,} "
            f"{waking_non_emb:>12,} {rel_pct:>+13.3f}%",
            flush=True,
        )
        rec: dict[str, Any] = {
            "arch": cfg.model.arch,
            "ledger": {k: int(v) for k, v in ledger.items()},
            "waking_delta_pct": round(rel_pct, 4),
            "init_vocab_stat_prior": bool(cfg.train.init_vocab_stat_prior),
            "init_copy_prior": bool(cfg.train.init_copy_prior),
            "steps": int(cfg.train.num_steps),
            "batch_tokens": int(cfg.train.batch_tokens),
        }
        if run_stage0_preflight:
            rec["preflight_ok"] = bool(
                run_preflight(model, cfg=cfg, check_kernels=False, check_causality=False, check_one_step=False, check_streaming=False)["ok"]
            )
        ledgers[name] = rec
        del model
    print("-" * 98 + "\n", flush=True)
    return ledgers


def _apply_ckpt_mode_override(arms: dict[str, ArmSpec], ckpt_mode: str | None) -> dict[str, ArmSpec]:
    if not ckpt_mode:
        return arms
    mode = str(ckpt_mode).strip().lower()
    use_ckpt = mode != "none"
    out: dict[str, ArmSpec] = {}
    for k, arm in arms.items():
        mo = dict(arm.model_overrides or {})
        arch_key = "loop_omni_v4" if arm.arch == "loop_omni_v4" else "loop_omni_v5"
        if isinstance(mo.get(arch_key), dict):
            sub = dict(mo[arch_key])
            sub["ckpt_mode"] = mode
            sub["grad_checkpoint"] = use_ckpt
            mo[arch_key] = sub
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


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Extract optional `--ckpt-mode <mode>` (e.g. `none` on 32GB RTX 5090 for max throughput)
    ckpt_mode_override: str | None = None
    filtered_argv: list[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--ckpt-mode" and i + 1 < len(raw_argv):
            ckpt_mode_override = raw_argv[i + 1]
            i += 2
            continue
        if tok.startswith("--ckpt-mode="):
            ckpt_mode_override = tok.split("=", 1)[1]
            i += 1
            continue
        filtered_argv.append(tok)
        i += 1
    raw_argv = filtered_argv
    active_arms = _apply_ckpt_mode_override(V050_50M_ARMS, ckpt_mode_override)

    # Default to `--arms all` when neither --arm, --arms, nor --list-arms is supplied
    if not any(tok in ("--arm", "--arms", "--list-arms", "-h", "--help") or tok.startswith("--arm=") or tok.startswith("--arms=") for tok in raw_argv):
        raw_argv = ["--arms", "all", *raw_argv]

    is_dry = "--dry-run" in raw_argv
    if is_dry and "--list-arms" not in raw_argv:
        # Resolve selected arms for ledger printout before dry-run plan output
        sel_arms: list[str] | None = None
        for i, tok in enumerate(raw_argv):
            if tok == "--arm" and i + 1 < len(raw_argv):
                sel_arms = [raw_argv[i + 1]]
            elif tok.startswith("--arm="):
                sel_arms = [tok.split("=", 1)[1]]
            elif tok == "--arms" and i + 1 < len(raw_argv):
                val = raw_argv[i + 1].strip()
                sel_arms = None if val.lower() == "all" else [s.strip() for s in val.split(",") if s.strip()]
            elif tok.startswith("--arms="):
                val = tok.split("=", 1)[1].strip()
                sel_arms = None if val.lower() == "all" else [s.strip() for s in val.split(",") if s.strip()]
        inspect_four_arm_ledger(sel_arms, run_stage0_preflight=True)

    return run_ablation_cli(
        active_arms,
        argv=raw_argv,
        description="Loop-Omni v0.5.0 50M 4-Arm Dynamic-K + Dynamic-M Falsification CLI",
        default_config=DEFAULT_BASE_CONFIG,
        default_long_books_dir=DEFAULT_LONG_BOOKS_DIR,
        default_out_dir=DEFAULT_OUT_DIR,
        default_eval_long_lens="4096,16384",
        default_eval_long_books=2,
        project_root=_REPO_ROOT,
        train_fn=_v050_train_fn,
        eval_fn=_v050_eval_fn,
        suite_kwargs={
            "mm_r0": {"eval_batches": 4, "rows_per_batch": 4},
            "b1_bench": {"prefill_len": 512, "decode_len": 128},
        },
        use_cuda_graph=False,
    )


if __name__ == "__main__":
    main()
