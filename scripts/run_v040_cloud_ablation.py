# -*- coding: utf-8 -*-
r"""AutoDL 单卡或多卡 DDP（1–8×RTX 5090）v0.4.0 统一消融薄壳（Tier-1 长上下文 + Plan A 自适应 L2）。

所有 DDP 编排、显存峰值聚合、安全解散进程组、Rank-0 探针调度与原子落盘逻辑已收口至
``src.loop_omni.engine.ablation`` 与 ``src.loop_omni.probes``；本脚本仅声明全部 v0.4.0 消融臂规格
并调用统一外壳，100% 兼容原有全部 CLI 参数、退出码与冻结 ``summary.json`` schema。

单臂多卡 DDP：
  torchrun --standalone --nproc_per_node=4 scripts/run_v040_cloud_ablation.py \
      --arm tier1_32k_plan_a --out-dir runs/v040_ablation

多臂列表 / 预演 / 顺序执行：
  python scripts/run_v040_cloud_ablation.py --list-arms
  python scripts/run_v040_cloud_ablation.py --arms ctrl_4k,tier1_32k_p341_v2 --dry-run
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config
from src.loop_omni.engine.ablation import (
    V040_L2_DIAG_KEYS,
    args_to_cli_overrides,
    build_arm_intent_from_spec,
    parse_ablation_args,
    run_ablation_cli,
)
from src.loop_omni.probes import (
    CANONICAL_LONG_BUCKETS,
    evaluate_l2_diagnostics,
    evaluate_pareto_4d_sweep,
)
from src.loop_omni.spec import ArmSpec

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json"
DEFAULT_LONG_BOOKS_DIR = PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.4.0-sleep-books"
DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "v040_cloud_ablation"

PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS = 4
PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS = 32
PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB = 0.005

V040_DEFAULT_PROBES: tuple[str, ...] = ("val_bpb", "long_books", "l2_diagnostics", "pareto_4d")

_V040_CLI_DESC = "AutoDL 4×5090 一卡一臂并行消融（Tier-1 长上下文 + 方案 A 自适应 L2）"


def _spec_row(
    *,
    long_seq_len: int = 32768,
    long_book_ratio: float = 0.25,
    enable_adaptive_l2_pages: bool = True,
) -> dict[str, Any]:
    return {
        "long_seq_len": int(long_seq_len),
        "long_book_ratio": float(long_book_ratio),
        "long_ckpt_mode": "all",
        "enable_adaptive_l2_pages": bool(enable_adaptive_l2_pages),
        "l2_page_min_slots": PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS,
        "l2_page_max_slots": PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS,
        "page_rand_open_prob": PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB,
        "multi_lane_batch": True,
        "kda_carry": True,
    }


# 全部 v0.4.0 云端消融臂：(arm_name, arm_spec_dict, description, extra_v4_overrides)
_V040_ARM_TABLE: tuple[tuple[str, dict[str, Any], str, dict[str, Any]], ...] = (
    (
        "ctrl_4k",
        _spec_row(long_seq_len=0, long_book_ratio=0.0, enable_adaptive_l2_pages=False),
        "纯 4k 对照臂（定长 L2，无长书混训）",
        {},
    ),
    (
        "tier1_32k_fixed_l2",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=False),
        "Tier-1 32k 长书混训 + 定长 16 槽 L2 基线",
        {},
    ),
    (
        "tier1_32k_plan_a",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "Tier-1 32k 长书混训 + Plan A 自适应 L2 章页",
        {},
    ),
    (
        "tier1_64k_plan_a",
        _spec_row(long_seq_len=65536, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "Tier-1 64k 长书混训 + Plan A 自适应 L2 章页",
        {},
    ),
    (
        "tier1_32k_plan_a_v2",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "演进臂 v2：2+4+2 架构 + 线性 PI 增益 + Plan A 32k (max_slots=32)",
        {
            "prelude_layers": 2,
            "coda_layers": 2,
            "loop_kp": 0.02,
            "slot_kp": 0.01,
            "page_kp": 0.01,
            "bw_kp": 0.01,
        },
    ),
    (
        "tier1_32k_plan_a_v3",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "演进臂 v3：2+4+2 架构 + 对数 PI + 物理总量预算 + Plan A 32k",
        {"prelude_layers": 2, "coda_layers": 2},
    ),
    (
        "tier1_32k_geo_v4",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "演进臂 geo_v4：2+4+2 全几何三级金字塔 GaussMax + VOI",
        {"prelude_layers": 2, "coda_layers": 2},
    ),
    (
        "tier1_32k_p341",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "演进臂 p341：3+4+1 单金字塔 + 步进方差 + 可学 alpha_loop",
        {"prelude_layers": 3, "coda_layers": 1},
    ),
    (
        "tier1_32k_p341_v2",
        _spec_row(long_seq_len=32768, long_book_ratio=0.25, enable_adaptive_l2_pages=True),
        "v0.4.0 封板终版：3+4+1 单金字塔 + 拆分 r=0/r>=1 球面 LoopGate (211,830,213 参)",
        {"prelude_layers": 3, "coda_layers": 1},
    ),
)

ARM_SPECS: dict[str, dict[str, Any]] = {name: dict(row) for name, row, _, _ in _V040_ARM_TABLE}


def _build_v040_arm_specs() -> dict[str, ArmSpec]:
    specs: dict[str, ArmSpec] = {}
    for name, raw, desc, extra_v4 in _V040_ARM_TABLE:
        specs[name] = ArmSpec(
            name=name,
            description=desc,
            base_config=str(DEFAULT_CONFIG_PATH),
            arch="loop_omni_v4",
            model_overrides={
                "loop_omni_v4": {
                    "enable_adaptive_l2_pages": bool(raw["enable_adaptive_l2_pages"]),
                    "l2_page_min_slots": int(raw["l2_page_min_slots"]),
                    "l2_page_max_slots": int(raw["l2_page_max_slots"]),
                    "page_rand_open_prob": float(raw["page_rand_open_prob"]),
                    **extra_v4,
                }
            },
            train_overrides={
                "init_vocab_stat_prior": True,
                "init_copy_prior": True,
                "multi_lane_batch": bool(raw["multi_lane_batch"]),
                "kda_carry": bool(raw["kda_carry"]),
                "long_seq_len": int(raw["long_seq_len"]),
                "long_book_ratio": float(raw["long_book_ratio"]),
                "long_ckpt_mode": str(raw["long_ckpt_mode"]),
            },
            probe_suites=V040_DEFAULT_PROBES,
            tags=("v040", "cloud-ablation"),
            extra={"arm_spec": dict(raw)},
        )
    return specs


V040_ARM_SPECS: dict[str, ArmSpec] = _build_v040_arm_specs()

# 向后兼容既有单测与脚本导入的探针转发句柄
_eval_pareto_4d_sweep = evaluate_pareto_4d_sweep


def _eval_l2_diagnostics(model, books, device, *, max_diag_len: int = 8192) -> dict[str, Any]:
    res = evaluate_l2_diagnostics(model, books, device=device, max_diag_len=max_diag_len)
    return {k: res[k] for k in V040_L2_DIAG_KEYS if k in res} if res else {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return parse_ablation_args(
        V040_ARM_SPECS,
        argv,
        description=_V040_CLI_DESC,
        default_config=DEFAULT_CONFIG_PATH,
        default_long_books_dir=DEFAULT_LONG_BOOKS_DIR,
        default_out_dir=DEFAULT_OUT_DIR,
        default_eval_long_lens="4096,16384,32768",
        default_eval_long_books=4,
    )


def build_arm_intent(
    args: argparse.Namespace,
    *,
    world_size: int = 1,
) -> tuple[dict[str, Any], Config, Path]:
    """根据基础配置 + 消融臂规格 + CLI 覆写构造严格通过 ``derive()`` 校验的意图与 Config。"""
    spec = V040_ARM_SPECS[str(args.arm)]
    intent, cfg, lb_dir = build_arm_intent_from_spec(
        spec,
        base_config=args.config,
        project_root=PROJECT_ROOT,
        world_size=world_size,
        cli_overrides=args_to_cli_overrides(args),
        default_long_books_dir=DEFAULT_LONG_BOOKS_DIR,
    )
    return intent, cfg, (lb_dir if lb_dir is not None else DEFAULT_LONG_BOOKS_DIR)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    return run_ablation_cli(
        V040_ARM_SPECS,
        argv,
        description=_V040_CLI_DESC,
        default_config=DEFAULT_CONFIG_PATH,
        default_long_books_dir=DEFAULT_LONG_BOOKS_DIR,
        default_out_dir=DEFAULT_OUT_DIR,
        default_eval_long_lens="4096,16384,32768",
        default_eval_long_books=4,
        project_root=PROJECT_ROOT,
        v040_compat=True,
    )


if __name__ == "__main__":
    main()
