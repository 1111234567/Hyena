# -*- coding: utf-8 -*-
r"""AutoDL 单卡或多卡 DDP（1–8×RTX 5090）统一消融启动与深度评测脚本（Tier-1 长上下文 + 方案 A 自适应 L2 章页）。

支持 4 臂严格受控消融（等总 token、等语料配比、等 `A0_stat + A0_copy` 先验、等随机种子）：
  - `ctrl_4k`           : `long_book_ratio=0.0`, `enable_adaptive_l2_pages=False`, `multi_lane_batch=True`, `kda_carry=True`
  - `tier1_32k_fixed_l2`: `long_seq_len=32768`, `long_book_ratio=0.25`, `enable_adaptive_l2_pages=False`
  - `tier1_32k_plan_a`  : `long_seq_len=32768`, `long_book_ratio=0.25`, `enable_adaptive_l2_pages=True`
  - `tier1_64k_plan_a`  : `long_seq_len=65536`, `long_book_ratio=0.25`, `enable_adaptive_l2_pages=True`

单臂多卡 DDP 极速模式（1–8×RTX 5090，训练全卡 DDP、完训后仅 rank 0 做深度评测，零 NCCL 超时风险）：
  torchrun --standalone --nproc_per_node=4 scripts/run_v040_cloud_ablation.py \
      --arm tier1_32k_plan_a --out-dir runs/v040_ablation

4×5090 一卡一臂并行示例：
  CUDA_VISIBLE_DEVICES=0 python scripts/run_v040_cloud_ablation.py --arm ctrl_4k --out-dir runs/v040_ablation &
  CUDA_VISIBLE_DEVICES=1 python scripts/run_v040_cloud_ablation.py --arm tier1_32k_fixed_l2 --out-dir runs/v040_ablation &
  CUDA_VISIBLE_DEVICES=2 python scripts/run_v040_cloud_ablation.py --arm tier1_32k_plan_a --out-dir runs/v040_ablation &
  CUDA_VISIBLE_DEVICES=3 python scripts/run_v040_cloud_ablation.py --arm tier1_64k_plan_a --out-dir runs/v040_ablation &

本地 4060 Ti 50M 冒烟示例：
  python scripts/run_v040_cloud_ablation.py \
      --arm tier1_32k_plan_a \
      --config configs/loop-omni-50m-v0.4.0-local.json \
      --steps 10 --short-seq-len 1024 --long-seq-len 4096 \
      --eval-long-lens 4096,8192 --out-dir /tmp/smoke_v040
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.checkpoint import latest_checkpoint, load_checkpoint
from src.common import pick_compute_dtype, pick_device, seed_all
from src.config import Config, config_to_dict, derive
from src.dataloader import TokenStream, take_eval_batches
from src.dataset import prepare_corpus
from src.ddp_utils import (
    DistContext,
    align_batch_tokens_for_world_size,
    barrier as ddp_barrier,
    cleanup_distributed,
    init_distributed,
)
from src.evaluate import EVAL_BATCH_ROWS, evaluate_bpb
from src.experiment import RunLogger
from src.mm_dataloader import MMShardedDataset
from src.sleep_books import SLEEP_BOOK_INDEX_DTYPE, SLEEP_BOOKS_FORMAT
from src.tokenizer import load_tokenizer
from src.train import (
    PARETO_BETA_HOT_MIN,
    _NoopRunLogger,
    _apply_cuda_memory_fraction,
    _build_model_for_cfg,
    _evaluate_mm_v3_bpb,
    _move_batch_to_device,
    _pareto_beta_hot_bounds,
    run_training,
)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json"
DEFAULT_LONG_BOOKS_DIR = PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.4.0-sleep-books"

PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS = 4
PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS = 32
PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB = 0.005

ARM_SPECS: dict[str, dict[str, Any]] = {
    "ctrl_4k": {
        "long_seq_len": 0,
        "long_book_ratio": 0.0,
        "long_ckpt_mode": "all",
        "enable_adaptive_l2_pages": False,
        "l2_page_min_slots": PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS,
        "l2_page_max_slots": PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS,
        "page_rand_open_prob": PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB,
        "multi_lane_batch": True,
        "kda_carry": True,
    },
    "tier1_32k_fixed_l2": {
        "long_seq_len": 32768,
        "long_book_ratio": 0.25,
        "long_ckpt_mode": "all",
        "enable_adaptive_l2_pages": False,
        "l2_page_min_slots": PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS,
        "l2_page_max_slots": PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS,
        "page_rand_open_prob": PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB,
        "multi_lane_batch": True,
        "kda_carry": True,
    },
    "tier1_32k_plan_a": {
        "long_seq_len": 32768,
        "long_book_ratio": 0.25,
        "long_ckpt_mode": "all",
        "enable_adaptive_l2_pages": True,
        "l2_page_min_slots": PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS,
        "l2_page_max_slots": PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS,
        "page_rand_open_prob": PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB,
        "multi_lane_batch": True,
        "kda_carry": True,
    },
    "tier1_64k_plan_a": {
        "long_seq_len": 65536,
        "long_book_ratio": 0.25,
        "long_ckpt_mode": "all",
        "enable_adaptive_l2_pages": True,
        "l2_page_min_slots": PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS,
        "l2_page_max_slots": PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS,
        "page_rand_open_prob": PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB,
        "multi_lane_batch": True,
        "kda_carry": True,
    },
}

CANONICAL_LONG_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 1024),
    (1024, 4096),
    (4096, 8192),
    (8192, 16384),
    (16384, 32768),
    (32768, 65536),
)


def _resolve_device(spec: str) -> torch.device:
    s = str(spec or "auto").strip()
    if s in ("auto", "cpu", "cuda"):
        return pick_device(s)
    dev = torch.device(s)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"请求设备 {s} 但当前环境 CUDA 不可用")
        if dev.index is not None:
            torch.cuda.set_device(dev.index)
    return dev


def _parse_eval_long_lens(raw: str) -> list[int]:
    if not raw or not str(raw).strip():
        return []
    out: list[int] = []
    for part in str(raw).split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p.endswith("k"):
            val = int(round(float(p[:-1]) * 1024))
        else:
            val = int(p)
        if val < 128:
            raise ValueError(f"--eval-long-lens 包含过短长度: {val}")
        out.append(val)
    return sorted(set(out))


def _probe_scalar(probes: dict[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(probes, dict):
        return None
    for k in keys:
        if k not in probes:
            continue
        v = probes[k]
        if torch.is_tensor(v):
            if v.numel() == 1:
                fv = float(v.detach().float().item())
                return fv if math.isfinite(fv) else None
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
    return None


def _round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def build_arm_intent(
    args: argparse.Namespace,
    *,
    world_size: int = 1,
) -> tuple[dict[str, Any], Config, Path]:
    """根据基础配置 + 消融臂规格 + CLI 覆写构造严格通过 `derive()` 校验的意图与 Config。"""
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    intent = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(intent, dict):
        raise ValueError(f"配置不是合法 JSON 对象: {cfg_path}")

    arm = str(args.arm)
    spec = ARM_SPECS[arm]
    intent["name"] = f"{intent.get('name', 'v040')}-{arm}"

    model_d = intent["model"]
    train_d = intent["train"]
    eval_d = intent["eval"]
    ckpt_d = intent["checkpoint"]
    data_d = intent["data"]

    if model_d.get("arch") != "loop_omni_v4":
        raise ValueError(f"本脚本仅支持 arch=loop_omni_v4，收到 {model_d.get('arch')!r}")
    v4_d = dict(model_d.get("loop_omni_v4") or {})
    v4_d["enable_adaptive_l2_pages"] = bool(spec["enable_adaptive_l2_pages"])
    v4_d["l2_page_min_slots"] = int(
        args.l2_page_min_slots
        if getattr(args, "l2_page_min_slots", None) is not None
        else spec.get("l2_page_min_slots", PLAN_A_DEFAULT_L2_PAGE_MIN_SLOTS)
    )
    v4_d["l2_page_max_slots"] = int(
        args.l2_page_max_slots
        if getattr(args, "l2_page_max_slots", None) is not None
        else spec.get("l2_page_max_slots", PLAN_A_DEFAULT_L2_PAGE_MAX_SLOTS)
    )
    v4_d["page_rand_open_prob"] = float(
        args.page_rand_open_prob
        if getattr(args, "page_rand_open_prob", None) is not None
        else spec.get("page_rand_open_prob", PLAN_A_DEFAULT_PAGE_RAND_OPEN_PROB)
    )
    model_d["loop_omni_v4"] = v4_d

    if args.short_seq_len is not None:
        model_d["sequence_len"] = int(args.short_seq_len)
    seq_len = int(model_d["sequence_len"])

    if args.micro_batch_size is not None:
        train_d["micro_batch_size"] = int(args.micro_batch_size)
    micro = int(train_d["micro_batch_size"])

    if args.batch_tokens is not None:
        train_d["batch_tokens"] = int(args.batch_tokens)
    bt = int(train_d["batch_tokens"])
    unit = seq_len * micro
    ws = max(1, int(world_size))
    if ws > 1 and bool(getattr(args, "auto_align_batch", False)) and args.batch_tokens is None:
        aligned_bt, _ = align_batch_tokens_for_world_size(bt, micro, seq_len, ws)
        bt = int(aligned_bt)
        train_d["batch_tokens"] = bt
    elif bt % unit != 0:
        bt = max(1, int(round(bt / float(unit)))) * unit
        train_d["batch_tokens"] = bt
    if ws > 1:
        accum_total = bt // unit
        if accum_total % ws != 0:
            raise ValueError(
                f"DDP world_size={ws} 必须整除 grad_accum_steps={accum_total} "
                f"(batch_tokens={bt}, micro={micro}, seq_len={seq_len})；"
                "请使用可整除卡数（如 2/4/8 卡）或显式传入 --auto-align-batch"
            )

    if args.data_dir:
        data_d["corpus"] = str(args.data_dir)
    if args.seed is not None:
        train_d["seed"] = int(args.seed)

    # 统一锁定等先验 + 多路去相关 + KDA+ carry
    train_d["init_vocab_stat_prior"] = True
    train_d["init_copy_prior"] = True
    train_d["multi_lane_batch"] = bool(spec["multi_lane_batch"])
    train_d["kda_carry"] = bool(spec["kda_carry"])

    # 长书混训参数
    eff_ratio = (
        float(args.long_book_ratio)
        if args.long_book_ratio is not None
        else float(spec["long_book_ratio"])
    )
    eff_long_seq = (
        int(args.long_seq_len)
        if (args.long_seq_len is not None and eff_ratio > 0.0)
        else (int(spec["long_seq_len"]) if eff_ratio > 0.0 else 0)
    )
    eff_long_ckpt = (
        str(args.long_ckpt_mode)
        if args.long_ckpt_mode is not None
        else str(spec["long_ckpt_mode"])
    )

    lb_dir = Path(args.long_books_dir) if args.long_books_dir else DEFAULT_LONG_BOOKS_DIR
    if not lb_dir.is_absolute():
        lb_dir = PROJECT_ROOT / lb_dir

    train_d["long_book_ratio"] = eff_ratio
    train_d["long_seq_len"] = eff_long_seq if eff_ratio > 0.0 else 0
    train_d["long_books_dir"] = str(lb_dir) if eff_ratio > 0.0 else ""
    train_d["long_ckpt_mode"] = eff_long_ckpt

    # 总 token / 步数覆写（严格等总 token 对比）
    if args.steps is not None and args.target_tokens is not None:
        raise ValueError("--steps 与 --target-tokens 互斥，请仅指定其一")
    if args.steps is not None:
        n_steps = max(1, int(args.steps))
        train_d["total_tokens"] = n_steps * bt
    elif args.target_tokens is not None:
        n_steps = max(1, int(args.target_tokens) // bt)
        train_d["total_tokens"] = n_steps * bt
    else:
        n_steps = max(1, int(train_d["total_tokens"]) // bt)
        train_d["total_tokens"] = n_steps * bt

    # 短步冒烟时自动缩放 warmup / sample_every 防无谓等待
    if n_steps < int(train_d.get("warmup_steps", 0)):
        train_d["warmup_steps"] = max(1, n_steps // 4)
    if args.steps is not None and n_steps <= 50:
        wu_gate = max(1, n_steps // 4)
        for wk in ("loop_warmup_steps", "slot_warmup_steps", "page_warmup_steps", "bw_warmup_steps"):
            if int(v4_d.get(wk, wu_gate)) > n_steps:
                v4_d[wk] = wu_gate
        eval_d["sample_every"] = -1

    if args.eval_every is not None:
        eval_d["eval_every"] = max(1, int(args.eval_every))
    if args.eval_batches is not None:
        eval_d["eval_batches"] = max(1, int(args.eval_batches))
    if args.save_every is not None:
        ckpt_d["save_every"] = int(args.save_every)
    if args.log_every is not None:
        train_d["log_every"] = max(1, int(args.log_every))

    cfg = derive(intent)
    return intent, cfg, lb_dir


def _load_unseen_val_books(
    long_books_dir: Path,
    *,
    min_len: int,
    n_books: int,
    seed: int = 20260410,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """从长书目录加载未见 `split='val'` 整本长书切片 `[(x, y), ...]`，每本 `[1, min_len]` CPU int64。"""
    if not long_books_dir.is_dir():
        return []
    manifest_path = long_books_dir / "manifest.json"
    index_json_path = long_books_dir / "index.json"

    toks = None
    idx_arr = None
    try:
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("format") != SLEEP_BOOKS_FORMAT:
                return []
            toks = np.memmap(
                long_books_dir / "tokens.bin",
                dtype=np.uint16,
                mode="r",
                shape=(int(manifest["total_tokens"]),),
            )
            idx_arr = np.memmap(
                long_books_dir / "books_index.bin",
                dtype=SLEEP_BOOK_INDEX_DTYPE,
                mode="r",
                shape=(int(manifest["total_books"]),),
            )
            val_ids = np.flatnonzero((idx_arr["split"] == 1) & (idx_arr["tok_len"] >= min_len + 1))
            if len(val_ids) == 0:
                return []
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            pick = rng.choice(val_ids, size=min(int(n_books), len(val_ids)), replace=False)
            books: list[tuple[torch.Tensor, torch.Tensor]] = []
            for bi in sorted(int(x) for x in pick):
                rec = idx_arr[bi]
                st = int(rec["tok_start"])
                chunk = np.asarray(toks[st : st + min_len + 1], dtype=np.int64)
                tc = torch.from_numpy(chunk)
                books.append((tc[:-1].unsqueeze(0), tc[1:].unsqueeze(0)))
            return books

        if index_json_path.is_file():
            idx_obj = json.loads(index_json_path.read_text(encoding="utf-8"))
            tok_fname = str(idx_obj.get("tokens_file", "tokens.bin"))
            tok_path = long_books_dir / tok_fname
            tok_dtype = np.dtype(str(idx_obj.get("dtype", "uint16")))
            n_tok = int(idx_obj.get("total_tokens", tok_path.stat().st_size // tok_dtype.itemsize))
            toks = np.memmap(tok_path, dtype=tok_dtype, mode="r", shape=(n_tok,))
            cands = [
                (int(e.get("tok_start", e.get("start", 0))), int(e.get("tok_len", e.get("length", 0))))
                for e in (idx_obj.get("books") or [])
                if isinstance(e, dict)
                and (e.get("split") in ("val", 1))
                and int(e.get("tok_len", e.get("length", 0))) >= min_len + 1
            ]
            if not cands:
                return []
            rng = np.random.Generator(np.random.PCG64(int(seed)))
            pick_idx = rng.choice(len(cands), size=min(int(n_books), len(cands)), replace=False)
            books = []
            for ci in sorted(int(x) for x in pick_idx):
                st, _ = cands[ci]
                chunk = np.asarray(toks[st : st + min_len + 1], dtype=np.int64)
                tc = torch.from_numpy(chunk)
                books.append((tc[:-1].unsqueeze(0), tc[1:].unsqueeze(0)))
            return books
        return []
    finally:
        for arr in (toks, idx_arr):
            if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
                try:
                    arr._mmap.close()
                except Exception:
                    pass


@torch.no_grad()
def _eval_standard_val_bpb(
    model: torch.nn.Module,
    cfg: Config,
    tokenizer,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> tuple[float, Any]:
    """在标准验证集上计算 `val_bpb` 并返回首个验证批次供 Pareto 扫描复用。"""
    was_training = model.training
    model.eval()
    first_batch: Any = None
    try:
        if cfg.data.kind == "mm_v3":
            corpus_path = Path(cfg.data.corpus)
            if not corpus_path.is_absolute():
                corpus_path = PROJECT_ROOT / corpus_path
            with MMShardedDataset(
                corpus_path,
                sequence_len=cfg.model.sequence_len,
                split="val",
                rank=0,
                world_size=1,
                seed=cfg.train.seed,
                device=device,
                require_gate=True,
                multi_lane_text=False,
            ) as val_ds:
                batches = [_move_batch_to_device(val_ds.next_batch(EVAL_BATCH_ROWS), device) for _ in range(cfg.eval.eval_batches)]
            first_batch = batches[0] if batches else None
            bpb = _evaluate_mm_v3_bpb(model, batches, token_bytes)
        else:
            data = prepare_corpus(cfg.data, tokenizer, PROJECT_ROOT)
            if data["kind"] == "encoded":
                val_stream = TokenStream(data["files"], cfg.model.sequence_len, device, start=data["val_start"])
            else:
                val_stream = TokenStream([data["val_path"]], cfg.model.sequence_len, device)
            batches = take_eval_batches(val_stream, cfg.eval.eval_batches, EVAL_BATCH_ROWS)
            first_batch = batches[0] if batches else None
            bpb = evaluate_bpb(model, batches, token_bytes)
        return float(bpb), first_batch
    finally:
        model.train(was_training)


@torch.no_grad()
def _eval_singlepass_long_books(
    model: torch.nn.Module,
    long_books_dir: Path,
    eval_long_lens: list[int],
    n_books: int,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, Any], list[tuple[torch.Tensor, torch.Tensor]]]:
    """未见长书单通评测（支持 4k/16k/32k 等任意长度）：输出整体 bpb + 分段位置桶 + 门控率。"""
    if not eval_long_lens or not long_books_dir.is_dir():
        return {}, []

    max_len = max(eval_long_lens)
    books = _load_unseen_val_books(long_books_dir, min_len=max_len, n_books=n_books)
    if not books:
        # 若没有任何书达到最大长度，回退按各长度单独抽样
        results: dict[str, Any] = {}
        fallback_books: list[tuple[torch.Tensor, torch.Tensor]] = []
        for L in eval_long_lens:
            sub_books = _load_unseen_val_books(long_books_dir, min_len=L, n_books=n_books)
            if sub_books:
                fallback_books = sub_books
                results[f"{L}"] = _eval_one_long_len(model, sub_books, L, token_bytes, device)
        return results, fallback_books

    results = {}
    for L in eval_long_lens:
        results[f"{L}"] = _eval_one_long_len(model, books, L, token_bytes, device)
    return results, books


@torch.no_grad()
def _eval_one_long_len(
    model: torch.nn.Module,
    books: list[tuple[torch.Tensor, torch.Tensor]],
    L: int,
    token_bytes: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """单遍不断窗评测指定长度 L（通过 norm_f forward hook + 分块 lm_head 零 OOM、零重复前向）。"""
    was_training = model.training
    saved_probes = getattr(model, "last_probes", None)
    model.eval()

    bucket_defs = [(lo, min(hi, L)) for lo, hi in CANONICAL_LONG_BUCKETS if lo < L]
    b_loss = [0.0] * len(bucket_defs)
    b_bytes = [0.0] * len(bucket_defs)
    tot_loss = 0.0
    tot_bytes = 0.0
    probe_acc: dict[str, list[float]] = {
        "depth_mean": [],
        "slot_rate": [],
        "slot_min_head_rate": [],
        "slot_max_head_rate": [],
        "page_rate": [],
        "hot_pages_per_tok": [],
        "avg_page_slots": [],
        "fetch_rate": [],
        "bw_slots_per_tok": [],
        "tau_cold": [],
        "tau_hot": [],
        "tau_bw": [],
        "b_ctrl_loop": [],
        "alpha_loop": [],
        "lambda_loop": [],
    }
    captured_h: list[torch.Tensor] = []

    def _hook_norm_f(_mod, _inp, out):
        captured_h.append(out.detach())

    w_lm = model.wte.weight if (getattr(getattr(model, "cfg", None), "tie_embeddings", True) and hasattr(model, "wte")) else model.lm_head.weight
    hook = model.norm_f.register_forward_hook(_hook_norm_f)
    try:
        n_used = 0
        for xb_cpu, yb_cpu in books:
            if xb_cpu.size(1) < L:
                continue
            n_used += 1
            x = xb_cpu[:, :L].to(device)
            y = yb_cpu[:, :L].to(device)
            rst = torch.zeros_like(x, dtype=torch.bool)
            rst[:, 0] = True
            doc = torch.zeros_like(x, dtype=torch.int32)

            captured_h.clear()
            if hasattr(model, "last_probes"):
                model.last_probes = {}
            _, _ = model(x, None, reset_mask=rst, doc_id=doc, record_stats=True, last_token_only=True)
            lp = getattr(model, "last_probes", None)
            for pk in list(probe_acc.keys()):
                pv = _probe_scalar(lp, pk, "loop_depth_mean" if pk == "depth_mean" else pk)
                if pv is not None:
                    probe_acc[pk].append(pv)

            if not captured_h:
                raise RuntimeError("未能从 model.norm_f 捕获隐态以计算分块 CE")
            h_fin = captured_h.pop()  # [1, L, d]
            tok_nll = torch.empty((L,), dtype=torch.float32, device=device)
            chunk = 512
            for s in range(0, L, chunk):
                e = min(L, s + chunk)
                lg = F.linear(h_fin[0, s:e].float(), w_lm.float())
                tok_nll[s:e] = F.cross_entropy(lg, y[0, s:e], reduction="none")
                del lg
            tb = token_bytes[y[0]]
            tot_loss += float(tok_nll.sum().item())
            tot_bytes += float(tb.sum().item())
            for bi, (lo, hi) in enumerate(bucket_defs):
                b_loss[bi] += float(tok_nll[lo:hi].sum().item())
                b_bytes[bi] += float(tb[lo:hi].sum().item())
            del h_fin, tok_nll, x, y, rst, doc
            if device.type == "cuda":
                torch.cuda.empty_cache()

        def _fmt_bucket(lo: int, hi: int) -> str:
            def _k(v: int) -> str:
                return f"{v // 1024}k" if (v % 1024 == 0) else str(v)
            return f"{_k(lo)}..{_k(hi)}"

        res: dict[str, Any] = {
            "seq_len": int(L),
            "n_books": int(n_used),
            "bpb": _round_opt(tot_loss / (math.log(2.0) * max(tot_bytes, 1.0))) if tot_bytes > 0 else None,
            "buckets_bpb": {
                _fmt_bucket(lo, hi): _round_opt(b_loss[i] / (math.log(2.0) * max(b_bytes[i], 1.0)))
                for i, (lo, hi) in enumerate(bucket_defs)
                if b_bytes[i] > 0
            },
        }
        for pk, vals in probe_acc.items():
            if vals:
                nd = 6 if pk == "hot_pages_per_tok" else 5
                res[pk] = _round_opt(sum(vals) / len(vals), nd)
        return res
    finally:
        hook.remove()
        if hasattr(model, "last_probes"):
            model.last_probes = saved_probes
        model.train(was_training)


@torch.no_grad()
def _eval_l2_diagnostics(
    model: torch.nn.Module,
    books: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    max_diag_len: int = 8192,
) -> dict[str, Any]:
    """L2 检索诊断：page_rate、avg_page_slots、GaussMax（兼容旧 AABB）recall@4/8、tightness_gap 与多头活跃度。"""
    if not books or not hasattr(model, "core") or not hasattr(model, "forward_waking_prelude"):
        return {}
    was_training = model.training
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    try:
        l2_sm = model.core[0].attn
        H = int(l2_sm.n_head)
        dh = int(l2_sm.head_dim)
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        try:
            prep_params = set(inspect.signature(l2_sm.prepare_kv_cache).parameters)
        except (TypeError, ValueError):
            prep_params = set()

        rec4_list: list[float] = []
        rec8_list: list[float] = []
        gap_list: list[float] = []
        page_rates: list[float] = []
        avg_slots_list: list[float] = []
        pages_per_head: list[float] = []
        active_heads_list: list[float] = []
        slot_min_head_rates: list[float] = []
        slot_max_head_rates: list[float] = []
        scorer_used: str | None = None

        for xb_cpu, _ in books[:4]:
            L = min(int(max_diag_len), int(xb_cpu.size(1)))
            if L < 256:
                continue
            x = xb_cpu[:, :L].to(device)
            rst = torch.zeros_like(x, dtype=torch.bool)
            rst[:, 0] = True
            doc = torch.zeros_like(x, dtype=torch.int32)

            pre = model.forward_waking_prelude(
                x, doc_id=doc, reset_mask=rst, enable_multimodal=False, record_stats=False
            )
            xn2 = model.core[0].pre_attn_norm(pre["e_anchor"])
            prep_kw: dict[str, Any] = {
                "eta_tilde": pre["eta_l1"],
                "doc_id": doc,
                "modality_id": pre["modality_id"],
                "enable_slot_compression": True,
                "enable_l2_pages": True,
                "record_stats": False,
                "precompress": True,
            }
            if "tau_cold" in prep_params and hasattr(model, "tau_cold"):
                prep_kw["tau_cold"] = model.tau_cold
            if "tau_hot" in prep_params and hasattr(model, "tau_hot"):
                prep_kw["tau_hot"] = (
                    model.tau_hot if getattr(l2_sm, "enable_adaptive_l2_pages", True) else None
                )
            kv_c = l2_sm.prepare_kv_cache(xn2, **prep_kw)
            comp = kv_c.get("compressed")
            l2p = kv_c.get("l2_pages")
            if comp is None or l2p is None:
                continue

            slot_k = comp["K_slot"].float()         # [S_arena, dh]
            s_offs = comp.get("head_offs")          # [H+1]
            use_gaussmax = (
                "page_k_mean" in l2p
                and "page_disp" in l2p
                and torch.is_tensor(l2p["page_k_mean"])
                and torch.is_tensor(l2p["page_disp"])
            )
            if use_gaussmax:
                p_kmean = l2p["page_k_mean"].float()    # [P_tot, dh]
                p_disp = l2p["page_disp"].float()       # [P_tot]
                scorer_used = "gaussmax"
            elif "page_k_min" in l2p and "page_k_max" in l2p:
                p_kmin = l2p["page_k_min"].float()      # [P_tot, dh]
                p_kmax = l2p["page_k_max"].float()      # [P_tot, dh]
                scorer_used = scorer_used or "aabb"
            else:
                continue

            p_st = l2p["page_slot_start"]           # [P_tot]
            p_cnt = l2p["page_slot_cnt"]            # [P_tot]
            p_offs = l2p["page_head_offs"]          # [H+1]
            p_close = l2p.get("page_close_pos")     # [P_tot] int32 or None

            used_s = (
                int(s_offs[-1].item())
                if (torch.is_tensor(s_offs) and s_offs.numel() > 0)
                else int(slot_k.size(0))
            )
            used_p = (
                int(p_offs[-1].item())
                if (torch.is_tensor(p_offs) and p_offs.numel() > 0)
                else int(p_cnt.numel())
            )
            if torch.is_tensor(s_offs) and s_offs.numel() >= H + 1:
                denom_tok = float(max(L - 1, 1))
                head_rates = [
                    float(int(s_offs[h + 1].item()) - int(s_offs[h].item())) / denom_tok
                    for h in range(H)
                ]
                slot_min_head_rates.append(min(head_rates))
                slot_max_head_rates.append(max(head_rates))

            if used_p > 0:
                avg_slots_list.append(float(p_cnt[:used_p].float().mean().item()))
            if "page_hard_open" in l2p and torch.is_tensor(l2p["page_hard_open"]) and used_s > 0:
                pho = l2p["page_hard_open"][:used_s].float()
                page_rates.append(float(pho.mean().item()))
            elif used_s > 0 and used_p > 0:
                page_rates.append(float(used_p) / float(used_s))

            q_pos = torch.linspace(L // 2, L - 1, steps=min(256, max(16, L // 2)), device=device).long()
            q_in = xn2[:, q_pos, :]  # [1, Q, d]
            q_all = l2_sm.q_norm(l2_sm.wq(q_in).view(1, -1, H, dh))[0].float()  # [Q, H, dh]

            book_active_heads = 0
            for h in range(H):
                p0, p1 = int(p_offs[h].item()), int(p_offs[h + 1].item())
                n_p = p1 - p0
                pages_per_head.append(float(n_p))
                if n_p < 2:
                    continue
                book_active_heads += 1
                qh = q_all[:, h, :]                   # [Q, dh]
                if use_gaussmax:
                    kmean_h = p_kmean[p0:p1]          # [P, dh]
                    disp_h = p_disp[p0:p1]            # [P]
                    cnt_h = p_cnt[p0:p1].float().clamp_min(1.0)
                    q_norm = qh.norm(dim=-1, keepdim=True)  # [Q, 1]
                    pred_sc = (qh @ kmean_h.T) + (q_norm * inv_sqrt_dh) * (
                        disp_h * torch.sqrt(2.0 * torch.log(cnt_h))
                    ).unsqueeze(0)                    # [Q, P]
                else:
                    kmin_h = p_kmin[p0:p1]            # [P, dh]
                    kmax_h = p_kmax[p0:p1]            # [P, dh]
                    pred_sc = torch.maximum(
                        qh.unsqueeze(1) * kmin_h.unsqueeze(0),
                        qh.unsqueeze(1) * kmax_h.unsqueeze(0),
                    ).sum(dim=-1)                     # [Q, P]

                true_sc = torch.full((qh.size(0), n_p), -1e9, dtype=torch.float32, device=device)
                for pi in range(n_p):
                    s0_p = int(p_st[p0 + pi].item())
                    sc_p = int(p_cnt[p0 + pi].item())
                    if sc_p > 0:
                        sk_p = slot_k[s0_p : s0_p + sc_p]
                        true_sc[:, pi] = (qh @ sk_p.T).amax(dim=-1)

                if p_close is not None and torch.is_tensor(p_close):
                    pc_h = p_close[p0:p1].to(dtype=torch.int64)  # [P]
                    causal_valid = pc_h.unsqueeze(0) < q_pos.unsqueeze(1)  # [Q, P]
                else:
                    n_hist = max(1, n_p // 2)
                    causal_valid = torch.zeros((qh.size(0), n_p), dtype=torch.bool, device=device)
                    causal_valid[:, :n_hist] = True

                n_valid_q = causal_valid.sum(dim=-1)  # [Q]
                keep_q = n_valid_q >= 2
                if not bool(keep_q.any().item()):
                    continue

                pred_m = pred_sc[keep_q].masked_fill(~causal_valid[keep_q], -1e9)
                true_m = true_sc[keep_q].masked_fill(~causal_valid[keep_q], -1e9)
                oracle_p = true_m.argmax(dim=-1)  # [Q']
                k8 = min(8, n_p)
                k4 = min(4, n_p)
                top8 = pred_m.topk(k8, dim=-1).indices
                top4 = top8[:, :k4]
                rec4_list.append(float((top4 == oracle_p.unsqueeze(-1)).any(dim=-1).float().mean().item()))
                rec8_list.append(float((top8 == oracle_p.unsqueeze(-1)).any(dim=-1).float().mean().item()))
                cv_k = causal_valid[keep_q]
                if use_gaussmax:
                    gap_vals = (pred_sc[keep_q] - true_sc[keep_q]).abs()[cv_k]
                else:
                    gap_vals = (pred_sc[keep_q] - true_sc[keep_q]).clamp_min(0.0)[cv_k]
                if gap_vals.numel() > 0:
                    gap_list.append(float(gap_vals.mean().item()))

            active_heads_list.append(float(book_active_heads))
            del x, rst, doc, pre, xn2, kv_c
            if device.type == "cuda":
                torch.cuda.empty_cache()

        return {
            "scorer": scorer_used,
            "active_heads": _round_opt(sum(active_heads_list) / len(active_heads_list), 2) if active_heads_list else None,
            "slot_min_head_rate": _round_opt(sum(slot_min_head_rates) / len(slot_min_head_rates), 5) if slot_min_head_rates else None,
            "slot_max_head_rate": _round_opt(sum(slot_max_head_rates) / len(slot_max_head_rates), 5) if slot_max_head_rates else None,
            "page_rate": _round_opt(sum(page_rates) / len(page_rates), 5) if page_rates else None,
            "avg_page_slots": _round_opt(sum(avg_slots_list) / len(avg_slots_list), 3) if avg_slots_list else None,
            "pages_per_head_mean": _round_opt(sum(pages_per_head) / len(pages_per_head), 2) if pages_per_head else None,
            "recall_at_4": _round_opt(sum(rec4_list) / len(rec4_list), 5) if rec4_list else None,
            "recall_at_8": _round_opt(sum(rec8_list) / len(rec8_list), 5) if rec8_list else None,
            "tightness_gap": _round_opt(sum(gap_list) / len(gap_list), 5) if gap_list else None,
        }
    finally:
        if hasattr(model, "last_probes"):
            model.last_probes = saved_probes
        model.train(was_training)


@torch.no_grad()
def _eval_pareto_4d_sweep(
    model: torch.nn.Module,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """四维正交 Pareto 预算扫描：分别拨动 beta_compute / beta_cold / beta_hot / beta_bw ∈ {0.5, 1.0, 2.0}。"""
    was_training = model.training
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    try:
        try:
            f_params = set(inspect.signature(model.forward).parameters)
        except (TypeError, ValueError):
            f_params = set()

        x = probe_x[:1].to(device)
        y = probe_y[:1].to(device)
        rst = torch.zeros_like(x, dtype=torch.bool)
        rst[:, 0] = True
        doc = torch.zeros_like(x, dtype=torch.int32)

        cold_key = "beta_cold" if "beta_cold" in f_params else "beta_storage"
        has_hot = "beta_hot" in f_params
        betas = (max(0.5, PARETO_BETA_HOT_MIN), 1.0, 2.0)

        axes_spec = [
            ("beta_compute", "beta_compute", "depth_mean"),
            ("beta_cold", cold_key, "slot_rate"),
            ("beta_hot", "beta_hot", "page_rate"),
            ("beta_bw", "beta_bw", "fetch_rate"),
        ]

        out: dict[str, Any] = {}
        for axis_label, kw_name, primary_metric in axes_spec:
            axis_rows: dict[str, Any] = {}
            if axis_label == "beta_hot" and not has_hot:
                out[axis_label] = {"supported": False, "points": {}}
                continue

            for bv in betas:
                call_kw: dict[str, Any] = {
                    "reset_mask": rst,
                    "doc_id": doc,
                    "beta_compute": 1.0,
                    cold_key: 1.0,
                    "beta_bw": 1.0,
                    "record_stats": True,
                }
                if has_hot:
                    call_kw["beta_hot"] = 1.0
                call_kw[kw_name] = float(bv)

                if hasattr(model, "last_probes"):
                    model.last_probes = {}
                _, loss_t = model(x, y, **call_kw)
                lp = getattr(model, "last_probes", None)
                axis_rows[f"{bv:.1f}"] = {
                    "loss": _round_opt(float(loss_t.detach().float().item())) if loss_t is not None else None,
                    "depth_mean": _round_opt(_probe_scalar(lp, "depth_mean", "loop_depth_mean"), 5),
                    "slot_rate": _round_opt(_probe_scalar(lp, "slot_rate"), 5),
                    "slot_min_head_rate": _round_opt(_probe_scalar(lp, "slot_min_head_rate"), 5),
                    "slot_max_head_rate": _round_opt(_probe_scalar(lp, "slot_max_head_rate"), 5),
                    "page_rate": _round_opt(_probe_scalar(lp, "page_rate"), 5),
                    "hot_pages_per_tok": _round_opt(_probe_scalar(lp, "hot_pages_per_tok"), 6),
                    "avg_page_slots": _round_opt(_probe_scalar(lp, "avg_page_slots"), 3),
                    "fetch_rate": _round_opt(_probe_scalar(lp, "fetch_rate"), 5),
                    "bw_slots_per_tok": _round_opt(_probe_scalar(lp, "bw_slots_per_tok"), 4),
                }

            v05 = axis_rows["0.5"].get(primary_metric)
            v10 = axis_rows["1.0"].get(primary_metric)
            v20 = axis_rows["2.0"].get(primary_metric)
            monotonic = (
                v05 is not None
                and v10 is not None
                and v20 is not None
                and (v05 + 1e-4 >= v10)
                and (v10 + 1e-4 >= v20)
            )
            out[axis_label] = {
                "supported": True,
                "primary_metric": primary_metric,
                "monotonic_non_increasing": bool(monotonic),
                "points": axis_rows,
            }
        return out
    finally:
        if hasattr(model, "last_probes"):
            model.last_probes = saved_probes
        model.train(was_training)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AutoDL 4×5090 一卡一臂并行消融（Tier-1 长上下文 + 方案 A 自适应 L2）"
    )
    parser.add_argument(
        "--arm",
        required=True,
        choices=list(ARM_SPECS.keys()),
        help="消融臂名称（四臂：ctrl_4k / tier1_32k_fixed_l2 / tier1_32k_plan_a / tier1_64k_plan_a）",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="基础意图配置 JSON 路径（默认 configs/loop-omni-200m-v0.4.0-20b.json，亦支持 50m 本地冒烟）",
    )
    parser.add_argument("--data-dir", default=None, help="覆盖 data.corpus 路径")
    parser.add_argument(
        "--long-books-dir",
        default=str(DEFAULT_LONG_BOOKS_DIR),
        help="整本长书目录（loop-omni-v0.4.0-sleep-books）",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "runs" / "v040_cloud_ablation"),
        help="输出根目录（每臂落盘到 <out-dir>/<arm>/，若 out-dir 末级已等于 arm 则直接落盘）",
    )
    parser.add_argument("--target-tokens", type=int, default=None, help="目标总训练 token 数（与 --steps 互斥）")
    parser.add_argument("--steps", type=int, default=None, help="训练步数覆写（与 --target-tokens 互斥）")
    parser.add_argument("--eval-every", type=int, default=None, help="覆盖 eval.eval_every")
    parser.add_argument("--eval-batches", type=int, default=None, help="覆盖 eval.eval_batches")
    parser.add_argument("--batch-tokens", type=int, default=None, help="覆盖 train.batch_tokens")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="覆盖 train.micro_batch_size")
    parser.add_argument("--short-seq-len", type=int, default=None, help="覆盖短流 sequence_len（如本地冒烟 1024）")
    parser.add_argument("--long-seq-len", type=int, default=None, help="覆盖长书流 long_seq_len（如本地冒烟 4096/8192）")
    parser.add_argument("--long-book-ratio", type=float, default=None, help="覆盖长书 token 配比")
    parser.add_argument(
        "--long-ckpt-mode",
        default=None,
        choices=["", "none", "kda", "deep3", "kda+deep3", "all"],
        help="覆盖长书微批激活重算模式",
    )
    parser.add_argument(
        "--l2-page-min-slots",
        type=int,
        default=None,
        help="覆盖 L2 几何凝聚最小页槽数 l2_page_min_slots（默认 4）",
    )
    parser.add_argument(
        "--l2-page-max-slots",
        type=int,
        default=None,
        help="覆盖 Plan A l2_page_max_slots（默认 32）",
    )
    parser.add_argument(
        "--page-rand-open-prob",
        type=float,
        default=None,
        help="覆盖 Plan A page_rand_open_prob（默认 0.005）",
    )
    parser.add_argument(
        "--eval-long-lens",
        default="4096,16384,32768",
        help="完训后单通长书评测长度列表，逗号分隔（本地冒烟可传 4096,8192）",
    )
    parser.add_argument("--eval-long-books", type=int, default=4, help="单通长书评测抽样未见书本数")
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    parser.add_argument("--device", default="auto", help="设备（auto / cpu / cuda / cuda:0..3）")
    parser.add_argument("--save-every", type=int, default=None, help="覆盖 checkpoint.save_every")
    parser.add_argument("--log-every", type=int, default=None, help="覆盖 train.log_every")
    parser.add_argument("--resume", action="store_true", help="从 arm 目录已有检查点续训")
    parser.add_argument("--eval-only", action="store_true", help="跳过训练，直接对最新检查点跑深度评测")
    parser.add_argument(
        "--cuda-mem-fraction",
        type=float,
        default=0.0,
        help="可选 CUDA 显存上限比例（<=0 关闭）",
    )
    parser.add_argument(
        "--auto-align-batch",
        action="store_true",
        help="多卡 DDP 下自动将 batch_tokens 对齐到 world_size * micro_batch_size * sequence_len 的整数倍",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    prefer_dev = args.device if args.device in ("auto", "cpu", "cuda") else "auto"
    dist_ctx = init_distributed(prefer_device=prefer_dev)
    try:
        if dist_ctx.distributed:
            device = dist_ctx.device
        else:
            device = _resolve_device(args.device)
            dist_ctx = DistContext(
                distributed=False,
                rank=0,
                local_rank=0,
                world_size=1,
                backend=None,
                device=device,
            )

        intent, cfg, long_books_dir = build_arm_intent(args, world_size=dist_ctx.world_size)
        eval_long_lens = _parse_eval_long_lens(args.eval_long_lens)

        out_root = Path(args.out_dir)
        arm_dir = out_root if out_root.name == args.arm else (out_root / args.arm)
        if dist_ctx.is_main:
            arm_dir.mkdir(parents=True, exist_ok=True)
        if dist_ctx.distributed:
            ddp_barrier()

        _apply_cuda_memory_fraction(device, args.cuda_mem_fraction)
        compute_dtype = pick_compute_dtype(device)

        t0 = time.perf_counter()
        train_result: dict[str, Any] | None = None
        if not args.eval_only:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            run: Any = RunLogger(arm_dir) if dist_ctx.is_main else _NoopRunLogger(arm_dir)
            try:
                if dist_ctx.is_main:
                    if not args.resume:
                        run.write_intent(intent)
                        (arm_dir / "intent.json").write_text(
                            json.dumps(intent, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                    run.write_job_info()
                    hot_lo, hot_hi = _pareto_beta_hot_bounds(
                        cfg.train.pareto_beta_min, cfg.train.pareto_beta_max
                    )
                    run.log_line(
                        f"[cloud-ablation] arm={args.arm} | device={device} | world_size={dist_ctx.world_size} | "
                        f"steps={cfg.train.num_steps} | batch_tokens={cfg.train.batch_tokens:,} | "
                        f"short_seq={cfg.model.sequence_len} | long_seq={cfg.train.long_seq_len} "
                        f"(ratio={cfg.train.long_book_ratio:.2f}) | "
                        f"adaptive_l2={cfg.model.loop_omni_v4['enable_adaptive_l2_pages']} "
                        f"(g2=[{cfg.model.loop_omni_v4['l2_page_min_slots']},{cfg.model.loop_omni_v4['l2_page_max_slots']}], "
                        f"beta_hot=[{hot_lo},{hot_hi}])"
                    )
                if dist_ctx.distributed:
                    ddp_barrier()
                train_result = run_training(
                    cfg,
                    run,
                    device=device,
                    max_steps=None,
                    project_root=PROJECT_ROOT,
                    resume=args.resume,
                    use_cuda_graph=False,
                    dist_ctx=dist_ctx,
                )
            finally:
                run.close()
        train_wall_s = time.perf_counter() - t0
        peak_alloc_local = (
            float(torch.cuda.max_memory_allocated(device)) / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        peak_res_local = (
            float(torch.cuda.max_memory_reserved(device)) / (1024 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        if dist_ctx.distributed:
            comm_dev = (
                device
                if (dist_ctx.backend == "nccl" and device.type == "cuda")
                else torch.device("cpu")
            )
            v_t = torch.tensor([peak_alloc_local, peak_res_local], dtype=torch.float32, device=comm_dev)
            dist.all_reduce(v_t, op=dist.ReduceOp.MAX)
            peak_alloc_local = float(v_t[0].item())
            peak_res_local = float(v_t[1].item())
            ddp_barrier()
            # 训练与最终 checkpoint 已落盘；先解散进程组再由 rank 0 独立做深度评测，彻底杜绝评测期 NCCL 超时
            cleanup_distributed()

        peak_vram_alloc_gib = round(peak_alloc_local, 3)
        peak_vram_res_gib = round(peak_res_local, 3)

        if not dist_ctx.is_main:
            return {}

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- 加载最新检查点并跑统一 4 项深度评测（仅 rank 0） ----
        ckpt_path = latest_checkpoint(arm_dir)
        if ckpt_path is None:
            raise FileNotFoundError(f"未在 {arm_dir / 'checkpoints'} 下找到 step_*.pt 检查点")

        tok_dir = cfg.data.tokenizer_dir
        if tok_dir is not None and not Path(tok_dir).is_absolute():
            tok_dir = PROJECT_ROOT / tok_dir
        tok_kind = "bpe" if cfg.data.kind == "mm_v3" else cfg.data.kind
        tokenizer = load_tokenizer(tok_kind, tok_dir)
        cfg.model.vocab_size = tokenizer.vocab_size
        token_bytes = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

        seed_all(cfg.train.seed)
        model = _build_model_for_cfg(cfg.model, compute_dtype=compute_dtype).to(device)
        if hasattr(model, "set_bos_id"):
            model.set_bos_id(tokenizer.bos_id)
        payload = load_checkpoint(ckpt_path, device="cpu")
        model.load_state_dict(payload["model"])
        if hasattr(model, "refresh_bf16_shadows"):
            model.refresh_bf16_shadows()
        model.eval()

        t_eval0 = time.perf_counter()
        # 1. 常规验证集 val_bpb
        val_bpb, first_val_batch = _eval_standard_val_bpb(model, cfg, tokenizer, token_bytes, device)

        # 2. 未见长书单通 4k / 16k / 32k 整体 bpb + 分段位置桶
        long_books_eval, eval_books = _eval_singlepass_long_books(
            model,
            long_books_dir,
            eval_long_lens,
            int(args.eval_long_books),
            token_bytes,
            device,
        )

        # 3. L2 检索诊断（page_rate / avg_page_slots / recall@4 / recall@8 / tightness_gap）
        diag_max_len = min(max(eval_long_lens) if eval_long_lens else 4096, 8192)
        if not eval_books and long_books_dir.is_dir():
            eval_books = _load_unseen_val_books(long_books_dir, min_len=min(4096, diag_max_len), n_books=2)
        l2_diagnostics = _eval_l2_diagnostics(model, eval_books, device, max_diag_len=diag_max_len)

        # 4. 四维 Pareto 预算扫描（beta_compute / beta_cold / beta_hot / beta_bw ∈ {0.5, 1.0, 2.0}）
        if eval_books:
            p_len = min(2048, int(eval_books[0][0].size(1)))
            probe_x = eval_books[0][0][:, :p_len]
            probe_y = eval_books[0][1][:, :p_len]
        elif isinstance(first_val_batch, dict):
            probe_x = first_val_batch["tokens"][:1]
            probe_y = first_val_batch["targets"][:1]
        elif isinstance(first_val_batch, tuple) and len(first_val_batch) >= 2:
            probe_x = first_val_batch[0][:1]
            probe_y = first_val_batch[1][:1]
        else:
            probe_x = torch.randint(1, tokenizer.vocab_size, (1, min(512, cfg.model.sequence_len)))
            probe_y = torch.randint(1, tokenizer.vocab_size, (1, min(512, cfg.model.sequence_len)))
        pareto_4d = _eval_pareto_4d_sweep(model, probe_x, probe_y, device)
        eval_wall_s = time.perf_counter() - t_eval0

        summary: dict[str, Any] = {
            "arm": args.arm,
            "arm_spec": ARM_SPECS[args.arm],
            "config_name": cfg.name,
            "checkpoint": ckpt_path.name,
            "step": int(payload.get("step", 0)),
            "device": str(device),
            "gpu_name": (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
            "total_params": int(model.num_params()) if hasattr(model, "num_params") else sum(p.numel() for p in model.parameters()),
            "train": {
                "world_size": int(dist_ctx.world_size),
                "steps_completed": int(train_result["steps"]) if train_result else int(payload.get("step", 0)),
                "total_tokens": int(cfg.train.total_tokens),
                "batch_tokens": int(cfg.train.batch_tokens),
                "short_seq_len": int(cfg.model.sequence_len),
                "long_seq_len": int(cfg.train.long_seq_len),
                "long_book_ratio": float(cfg.train.long_book_ratio),
                "long_ckpt_mode": str(cfg.train.long_ckpt_mode),
                "multi_lane_batch": bool(cfg.train.multi_lane_batch),
                "kda_carry": bool(cfg.train.kda_carry),
                "enable_adaptive_l2_pages": bool(cfg.model.loop_omni_v4["enable_adaptive_l2_pages"]),
                "l2_page_min_slots": int(cfg.model.loop_omni_v4["l2_page_min_slots"]),
                "l2_page_max_slots": int(cfg.model.loop_omni_v4["l2_page_max_slots"]),
                "page_rand_open_prob": float(cfg.model.loop_omni_v4["page_rand_open_prob"]),
                "pareto_beta_hot_bounds": list(
                    _pareto_beta_hot_bounds(cfg.train.pareto_beta_min, cfg.train.pareto_beta_max)
                ),
                "train_wall_s": round(train_wall_s, 2),
                "peak_vram_alloc_gib": peak_vram_alloc_gib,
                "peak_vram_res_gib": peak_vram_res_gib,
                "stopped": bool(train_result["stopped"]) if train_result else False,
            },
            "eval": {
                "eval_wall_s": round(eval_wall_s, 2),
                "val_bpb": _round_opt(val_bpb),
                "long_books": long_books_eval,
                "l2_diagnostics": l2_diagnostics,
                "pareto_4d": pareto_4d,
            },
            "config_snapshot": config_to_dict(cfg),
        }

        summary_path = arm_dir / "summary.json"
        tmp_path = summary_path.with_name(summary_path.name + ".tmp")
        tmp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, summary_path)

        print(
            f"[DONE][{args.arm}] world_size={dist_ctx.world_size} | step={summary['step']} | "
            f"val_bpb={summary['eval']['val_bpb']} | l2={l2_diagnostics} | summary={summary_path}",
            flush=True,
        )
        return summary
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
