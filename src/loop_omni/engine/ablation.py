# -*- coding: utf-8 -*-
"""统一受控消融执行外壳（单卡 / 多卡 ``torchrun`` DDP + 断点续训 + Rank-0 全探针评测 + 原子落盘）。

设计目标：
1. 消费声明式契约 ``src.loop_omni.spec.ArmSpec``、``atomic_write_json`` / ``atomic_write_text`` /
   ``json_sanitize`` / ``call_with_supported_kwargs``，与 ``engine.dist``、``engine.checkpoint``、
   ``data.bundle``、``models.build_model``、``probes``（``PROBE_REGISTRY`` / ``run_probe_suite``）解耦协作；
2. 零导入 ``src.train`` 下划线私有符号、零导入 ``src.legacy``；默认训练器惰性优先解析
   ``src.loop_omni.engine.trainer.run_training``，兼容回退至 ``src.train.run_training``，
   并支持显式注入 ``train_fn`` 供轻量单测与自定义实验复用；
3. 完整支持单卡与 ``1–8`` 卡 ``torchrun`` DDP：训练后全卡 ``all_reduce(MAX)`` 聚合峰值显存，
   可选安全解散进程组后再由 Rank-0 加载 ``final.pt`` / 最新 ``step_*.pt`` 执行指定 ``probe_suites``，
   彻底杜绝长探针期 NCCL 超时；
4. 原子落盘 ``summary.json`` + ``DONE_RC.txt``，支持 ``--resume`` 自动跳过已完成臂或续训未完成臂，
   并提供 ``run_ablation_cli(arms, ...)`` 让 ``v0.4.0`` 云消融、未来 ``v0.5.0`` 4 臂证伪及任何
   新消融只需 ``~120–220`` 行声明即可上线。
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import gc
import importlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist

from ..data.bundle import DataBundle, build_data_bundle
from ..data.long_books import load_unseen_val_books
from ..models import build_model as registry_build_model
from ..probes import (
    EVAL_BATCH_ROWS,
    PROBE_REGISTRY,
    evaluate_bpb,
    evaluate_l2_diagnostics,
    evaluate_mm_bpb,
    evaluate_pareto_4d_sweep,
    evaluate_singlepass_long_books,
    pareto_beta_hot_bounds,
    run_probe_suite,
)
from ..spec import (
    ArmSpec,
    atomic_write_json,
    atomic_write_text,
    call_with_supported_kwargs,
    json_sanitize,
)
from .checkpoint import latest_checkpoint, load_checkpoint
from .dist import (
    DistContext,
    align_batch_tokens_for_world_size,
    barrier as ddp_barrier,
    broadcast_object,
    cleanup_distributed,
    init_distributed,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]

DONE_RC_FILENAME = "DONE_RC.txt"
SUMMARY_FILENAME = "summary.json"
AGGREGATE_SUMMARY_FILENAME = "ablation_summary.json"

V040_L2_DIAG_KEYS: tuple[str, ...] = (
    "scorer",
    "active_heads",
    "slot_min_head_rate",
    "slot_max_head_rate",
    "page_rate",
    "avg_page_slots",
    "pages_per_head_mean",
    "recall_at_4",
    "recall_at_8",
    "tightness_gap",
)


# ---------------------------------------------------------------------------
# 通用轻量工具（彻底取代对 src.train 私有辅助的耦合）
# ---------------------------------------------------------------------------

class NoopRunLogger:
    """DDP 非主进程（``rank != 0``）使用的空日志记录器，防止多进程并发写日志/指标冲突。"""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)

    def stop_requested(self) -> bool:
        return False

    def clear_stale_stop_flag(self, since: float) -> None:
        _ = since

    def write_intent(self, intent: dict[str, Any]) -> None:
        _ = intent

    def write_job_info(self) -> None:
        pass

    def log_line(self, msg: str) -> None:
        _ = msg

    def write_config_snapshot(self, cfg_dict: dict[str, Any]) -> None:
        _ = cfg_dict

    def write_env_info(self, device: Any, compute_dtype: Any) -> None:
        _ = (device, compute_dtype)

    def log_metrics(self, record: dict[str, Any]) -> None:
        _ = record

    def close(self) -> None:
        pass


def apply_cuda_memory_fraction(device: torch.device, fraction: float | None) -> int | None:
    """在 CUDA 设备上启用进程显存比例上限（``<= 0`` 或 CPU 时无操作）。"""
    if device.type != "cuda" or fraction is None or not (0.0 < float(fraction) <= 1.0):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_per_process_memory_fraction(float(fraction), device=dev_idx)
    return int(dev_idx)


def resolve_device(spec: str | torch.device) -> torch.device:
    """解析设备描述字符串（``auto`` / ``cpu`` / ``cuda`` / ``cuda:N``）。"""
    if isinstance(spec, torch.device):
        dev = spec
    else:
        from src.common import pick_device

        s = str(spec or "auto").strip()
        if s in ("auto", "cpu", "cuda"):
            return pick_device(s)
        dev = torch.device(s)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"请求设备 {spec} 但当前环境 CUDA 不可用")
        if dev.index is not None:
            torch.cuda.set_device(dev.index)
    return dev


def parse_eval_long_lens(raw: str | Sequence[int] | None) -> list[int]:
    """解析逗号分隔或整型序列的长上下文评测长度列表（支持 ``4k``/``16k`` 后缀）。"""
    if raw is None:
        return []
    if not isinstance(raw, str):
        out_seq: list[int] = []
        for item in raw:
            val = int(item)
            if val < 128:
                raise ValueError(f"--eval-long-lens 包含过短长度: {val}")
            out_seq.append(val)
        return sorted(set(out_seq))
    if not raw.strip():
        return []
    out: list[int] = []
    for part in raw.split(","):
        p = part.strip().lower()
        if not p:
            continue
        val = int(round(float(p[:-1]) * 1024)) if p.endswith("k") else int(p)
        if val < 128:
            raise ValueError(f"--eval-long-lens 包含过短长度: {val}")
        out.append(val)
    return sorted(set(out))


def round_opt(val: float | None, ndigits: int = 6) -> float | None:
    """对有限浮点数四舍五入；``None`` 或非有限数返回 ``None``。"""
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def deep_merge_dict(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """非破坏性地深度合并两个字典（嵌套 ``Mapping`` 递归合并，其余标量/序列直接覆盖）。"""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in overrides.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(dict(v)) if isinstance(v, Mapping) else copy.deepcopy(v)
    return merged


def normalize_arms_registry(arms: Mapping[str, ArmSpec] | Sequence[ArmSpec]) -> dict[str, ArmSpec]:
    """将 ``Mapping[str, ArmSpec]`` 或 ``Sequence[ArmSpec]`` 规范化为有序 ``dict[str, ArmSpec]``。"""
    out: dict[str, ArmSpec] = {}
    if isinstance(arms, Mapping):
        for k, v in arms.items():
            if not isinstance(v, ArmSpec):
                raise TypeError(f"臂 {k!r} 必须是 ArmSpec，收到 {type(v).__name__}")
            out[str(k)] = v
    else:
        for item in arms:
            if not isinstance(item, ArmSpec):
                raise TypeError(f"arms 序列元素必须是 ArmSpec，收到 {type(item).__name__}")
            if item.name in out:
                raise ValueError(f"重复声明的消融臂名称: {item.name!r}")
            out[item.name] = item
    if not out:
        raise ValueError("arms 不能为空，至少需要声明 1 个 ArmSpec")
    return out


def _invoke_with_kwargs(fn: Callable[..., Any], **kwargs: Any) -> Any:
    """安全调用回调函数：优先按签名反射透传关键字参数，兼容仅位置参数与 ``**kwargs``。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)
    pos_args: list[Any] = []
    used_pos: set[str] = set()
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.POSITIONAL_ONLY and p.name in kwargs:
            pos_args.append(kwargs[p.name])
            used_pos.add(p.name)
    rest = {k: v for k, v in kwargs.items() if k not in used_pos}
    return call_with_supported_kwargs(fn, *pos_args, **rest)


def _resolve_default_train_fn() -> Callable[..., Any]:
    """惰性解析默认训练函数：优先 ``engine.trainer.run_training``，回退 ``src.train.run_training``。"""
    try:
        trainer_mod = importlib.import_module("src.loop_omni.engine.trainer")
        fn = getattr(trainer_mod, "run_training", None)
        if callable(fn):
            return fn
    except ImportError:
        pass
    train_mod = importlib.import_module("src.train")
    fn = getattr(train_mod, "run_training", None)
    if not callable(fn):
        raise RuntimeError("未能解析默认训练入口 run_training（engine.trainer 与 src.train 均不可用）")
    return fn


def _resolve_project_root(project_root: Path | str | None) -> Path:
    return Path(project_root) if project_root is not None else _REPO_ROOT


def _resolve_path(path_like: Path | str, root: Path) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (root / p)


# ---------------------------------------------------------------------------
# ArmSpec -> 意图 / Config 推导（严格通过 derive() 校验与多卡 DDP 对齐）
# ---------------------------------------------------------------------------

def build_arm_intent_from_spec(
    arm: ArmSpec,
    *,
    base_config: Path | str | None = None,
    project_root: Path | str | None = None,
    world_size: int = 1,
    steps: int | None = None,
    target_tokens: int | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    default_long_books_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Any, Path | None]:
    """基于 ``ArmSpec``、基础意图配置与可选 CLI 覆写构造严格通过 ``derive()`` 的 ``(intent, cfg, long_books_dir)``。"""
    from src.config import derive

    root = _resolve_project_root(project_root)
    ov = dict(cli_overrides or {})

    raw_cfg_path = ov.get("config") or base_config or arm.base_config
    if not raw_cfg_path:
        raise ValueError(f"臂 {arm.name!r} 未指定基础配置（请传 base_config 或在 ArmSpec.base_config 声明）")
    cfg_path = _resolve_path(raw_cfg_path, root)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    intent = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(intent, dict):
        raise ValueError(f"配置不是合法 JSON 对象: {cfg_path}")

    intent["name"] = f"{intent.get('name', 'ablation')}-{arm.name}"

    model_d: dict[str, Any] = dict(intent.get("model") or {})
    train_d: dict[str, Any] = dict(intent.get("train") or {})
    eval_d: dict[str, Any] = dict(intent.get("eval") or {})
    ckpt_d: dict[str, Any] = dict(intent.get("checkpoint") or {})
    data_d: dict[str, Any] = dict(intent.get("data") or {})

    # 1. 应用 ArmSpec 声明的四段覆盖（支持嵌套字典深度合并）
    if arm.model_overrides:
        model_d = deep_merge_dict(model_d, arm.model_overrides)
    if arm.train_overrides:
        train_d = deep_merge_dict(train_d, arm.train_overrides)
    if arm.data_overrides:
        data_d = deep_merge_dict(data_d, arm.data_overrides)
    if arm.eval_overrides:
        eval_d = deep_merge_dict(eval_d, arm.eval_overrides)

    if arm.arch is not None and model_d.get("arch") != arm.arch:
        raise ValueError(
            f"臂 {arm.name!r} 要求 arch={arm.arch!r}，但配置中收到 {model_d.get('arch')!r}"
        )

    # 2. 若为 loop_omni_v4，合并可选 CLI 的 L2 页参数覆写
    if model_d.get("arch") == "loop_omni_v4":
        v4_d = dict(model_d.get("loop_omni_v4") or {})
        if ov.get("l2_page_min_slots") is not None:
            v4_d["l2_page_min_slots"] = int(ov["l2_page_min_slots"])
        if ov.get("l2_page_max_slots") is not None:
            v4_d["l2_page_max_slots"] = int(ov["l2_page_max_slots"])
        if ov.get("page_rand_open_prob") is not None:
            v4_d["page_rand_open_prob"] = float(ov["page_rand_open_prob"])
        model_d["loop_omni_v4"] = v4_d

    # 3. 序列长度、微批大小、批 token 数与多卡 DDP 整除对齐
    if ov.get("short_seq_len") is not None:
        model_d["sequence_len"] = int(ov["short_seq_len"])
    seq_len = int(model_d["sequence_len"])

    if ov.get("micro_batch_size") is not None:
        train_d["micro_batch_size"] = int(ov["micro_batch_size"])
    micro = int(train_d["micro_batch_size"])

    explicit_bt = ov.get("batch_tokens")
    if explicit_bt is not None:
        train_d["batch_tokens"] = int(explicit_bt)
    bt = int(train_d["batch_tokens"])
    unit = seq_len * micro
    ws = max(1, int(world_size))
    if ws > 1 and bool(ov.get("auto_align_batch", False)) and explicit_bt is None:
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

    if ov.get("data_dir"):
        data_d["corpus"] = str(ov["data_dir"])
    if ov.get("seed") is not None:
        train_d["seed"] = int(ov["seed"])

    # 4. 长书混训参数
    eff_ratio = (
        float(ov["long_book_ratio"])
        if ov.get("long_book_ratio") is not None
        else float(train_d.get("long_book_ratio", 0.0))
    )
    eff_long_seq = (
        int(ov["long_seq_len"])
        if (ov.get("long_seq_len") is not None and eff_ratio > 0.0)
        else (int(train_d.get("long_seq_len", 0)) if eff_ratio > 0.0 else 0)
    )
    eff_long_ckpt = (
        str(ov["long_ckpt_mode"])
        if ov.get("long_ckpt_mode") is not None
        else str(train_d.get("long_ckpt_mode", "all"))
    )

    raw_lb_dir = (
        ov.get("long_books_dir")
        or train_d.get("long_books_dir")
        or default_long_books_dir
    )
    lb_dir: Path | None = _resolve_path(raw_lb_dir, root) if raw_lb_dir else None

    if (
        "long_book_ratio" in train_d
        or ov.get("long_book_ratio") is not None
        or eff_ratio > 0.0
    ):
        train_d["long_book_ratio"] = eff_ratio
        train_d["long_seq_len"] = eff_long_seq if eff_ratio > 0.0 else 0
        train_d["long_books_dir"] = str(lb_dir) if (eff_ratio > 0.0 and lb_dir is not None) else ""
        train_d["long_ckpt_mode"] = eff_long_ckpt

    # 5. 总步数 / 总 token 覆写（严格互斥）
    eff_steps = steps if steps is not None else ov.get("steps")
    eff_target_tokens = target_tokens if target_tokens is not None else ov.get("target_tokens")
    if eff_steps is not None and eff_target_tokens is not None:
        raise ValueError("--steps 与 --target-tokens 互斥，请仅指定其一")
    if eff_steps is not None:
        n_steps = max(1, int(eff_steps))
        train_d["total_tokens"] = n_steps * bt
    elif eff_target_tokens is not None:
        n_steps = max(1, int(eff_target_tokens) // bt)
        train_d["total_tokens"] = n_steps * bt
    else:
        n_steps = max(1, int(train_d["total_tokens"]) // bt)
        train_d["total_tokens"] = n_steps * bt

    # 6. 短步冒烟时自动缩放 warmup / sample_every 防止无谓等待
    if n_steps < int(train_d.get("warmup_steps", 0)):
        train_d["warmup_steps"] = max(1, n_steps // 4)
    if eff_steps is not None and n_steps <= 50:
        wu_gate = max(1, n_steps // 4)
        if isinstance(model_d.get("loop_omni_v4"), dict):
            v4_d = model_d["loop_omni_v4"]
            for wk in ("loop_warmup_steps", "slot_warmup_steps", "page_warmup_steps", "bw_warmup_steps"):
                if int(v4_d.get(wk, wu_gate)) > n_steps:
                    v4_d[wk] = wu_gate
        eval_d["sample_every"] = -1

    if ov.get("eval_every") is not None:
        eval_d["eval_every"] = max(1, int(ov["eval_every"]))
    if ov.get("eval_batches") is not None:
        eval_d["eval_batches"] = max(1, int(ov["eval_batches"]))
    if ov.get("save_every") is not None:
        ckpt_d["save_every"] = int(ov["save_every"])
    if ov.get("log_every") is not None:
        train_d["log_every"] = max(1, int(ov["log_every"]))

    intent["model"] = model_d
    intent["train"] = train_d
    intent["eval"] = eval_d
    intent["checkpoint"] = ckpt_d
    intent["data"] = data_d

    cfg = derive(intent)
    return intent, cfg, lb_dir


# ---------------------------------------------------------------------------
# 完成状态标记（DONE_RC.txt + summary.json）与检查点发现/加载
# ---------------------------------------------------------------------------

def is_arm_completed(
    arm_dir: Path | str,
    *,
    target_steps: int | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """判定该臂是否已完整落盘（``DONE_RC.txt == "0"`` 且 ``summary.json`` 有效且未早停/欠步）。"""
    ad = Path(arm_dir)
    rc_path = ad / DONE_RC_FILENAME
    summary_path = ad / SUMMARY_FILENAME
    if not rc_path.is_file() or not summary_path.is_file():
        return False, None
    try:
        rc_text = rc_path.read_text(encoding="utf-8").strip()
    except OSError:
        return False, None
    if rc_text != "0":
        return False, None
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, None
    if not isinstance(summary, dict):
        return False, None

    train_meta = summary.get("train")
    if isinstance(train_meta, dict):
        if bool(train_meta.get("stopped", False)):
            return False, summary
        if target_steps is not None and isinstance(train_meta.get("steps_completed"), int):
            if int(train_meta["steps_completed"]) < int(target_steps):
                return False, summary
    return True, summary


def find_arm_checkpoint(arm_dir: Path | str) -> Path | None:
    """按优先级查找臂检查点：``<arm_dir>/final.pt`` > ``<arm_dir>/checkpoints/final.pt`` > 最新 ``step_*.pt``。"""
    ad = Path(arm_dir)
    for candidate in (ad / "final.pt", ad / "checkpoints" / "final.pt"):
        if candidate.is_file():
            return candidate
    return latest_checkpoint(ad)


def _load_arm_checkpoint_payload(ckpt_path: Path) -> dict[str, Any]:
    """安全将检查点加载至 CPU（兼容标准 ``save_checkpoint`` 格式与轻量 ``final.pt`` 格式）。"""
    try:
        return load_checkpoint(ckpt_path, device="cpu")
    except ValueError:
        if ckpt_path.name != "final.pt":
            raise
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"无法解析检查点内容: {ckpt_path}")
    if "model" in raw and isinstance(raw["model"], Mapping):
        return dict(raw)
    return {"model": raw, "step": 0}


# ---------------------------------------------------------------------------
# 统一 Rank-0 探针编排（基于 PROBE_REGISTRY + DataBundle）
# ---------------------------------------------------------------------------

def _resolve_probe_suites(
    arm: ArmSpec,
    probe_suites: Sequence[str] | str | None,
) -> tuple[str, ...]:
    if probe_suites is not None:
        if isinstance(probe_suites, str):
            parsed = tuple(s.strip() for s in probe_suites.split(",") if s.strip())
        else:
            parsed = tuple(str(s).strip() for s in probe_suites if str(s).strip())
        return parsed
    if arm.probe_suites:
        return tuple(arm.probe_suites)
    return ("val_bpb",)


def _normalize_v040_l2_diag(diag: Mapping[str, Any]) -> dict[str, Any]:
    if not diag:
        return {}
    return {k: diag.get(k) for k in V040_L2_DIAG_KEYS if k in diag}


def _extract_probe_xy(
    eval_books: list[tuple[torch.Tensor, torch.Tensor]],
    first_val_batch: Any,
    vocab_size: int,
    seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if eval_books:
        p_len = min(2048, int(eval_books[0][0].size(1)))
        return eval_books[0][0][:, :p_len], eval_books[0][1][:, :p_len]
    if isinstance(first_val_batch, dict) and "tokens" in first_val_batch and "targets" in first_val_batch:
        return first_val_batch["tokens"][:1], first_val_batch["targets"][:1]
    if isinstance(first_val_batch, (tuple, list)) and len(first_val_batch) >= 2:
        return first_val_batch[0][:1], first_val_batch[1][:1]
    t_len = max(16, min(512, int(seq_len) if seq_len > 0 else 512))
    hi = max(2, int(vocab_size))
    return torch.randint(1, hi, (1, t_len)), torch.randint(1, hi, (1, t_len))


def run_ablation_probes(
    model: torch.nn.Module,
    cfg: Any,
    *,
    suites: Sequence[str],
    device: torch.device,
    bundle: DataBundle | None = None,
    tokenizer: Any = None,
    long_books_dir: Path | None = None,
    eval_long_lens: Sequence[int] | None = None,
    eval_long_books: int = 4,
    probe_kwargs: Mapping[str, Any] | None = None,
    suite_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    v040_compat: bool = False,
) -> dict[str, Any]:
    """按声明的 ``suites`` 在 Rank-0 执行统一探针套件并复用共享批次与未见长书。"""
    import time

    t_eval0 = time.perf_counter()
    shared_kw = dict(probe_kwargs or {})
    per_suite_kw = {k: dict(v) for k, v in (suite_kwargs or {}).items()}
    eval_out: dict[str, Any] = {}

    suite_list = [str(s).strip() for s in suites if str(s).strip()]
    suite_set = set(suite_list)

    tb: torch.Tensor | None = shared_kw.get("token_bytes")
    if tb is None and bundle is not None:
        tb = bundle.token_bytes
    if tb is None and tokenizer is not None and hasattr(tokenizer, "token_bytes"):
        tb = torch.tensor(tokenizer.token_bytes(), dtype=torch.float32, device=device)

    val_batches: list[Any] | None = None
    if "batches" in shared_kw and shared_kw["batches"] is not None:
        val_batches = list(shared_kw["batches"])
    elif bundle is not None and bundle.val_loader is not None and (
        suite_set & {"val_bpb", "mm_bpb", "rare_val_bpb", "mm_r0", "pareto_4d"}
    ):
        n_eb = int(getattr(getattr(cfg, "eval", None), "eval_batches", 4))
        val_batches = bundle.take_val_batches(n_eb, EVAL_BATCH_ROWS)
    first_val_batch = val_batches[0] if val_batches else None

    eff_lb_dir = long_books_dir if long_books_dir is not None else getattr(bundle, "long_books_dir", None)
    eff_long_lens = list(eval_long_lens) if eval_long_lens is not None else []
    eval_books: list[tuple[torch.Tensor, torch.Tensor]] = list(shared_kw.get("books") or [])

    # 1. 标准 val_bpb（v040 严格对齐原标量口径；standard 走 PROBE_REGISTRY 保留拆分细节）
    handled: set[str] = set()
    if "val_bpb" in suite_set and v040_compat:
        if val_batches is not None and tb is not None:
            is_mm = bool(getattr(getattr(cfg, "data", None), "kind", "") == "mm_v3")
            if is_mm:
                bpb_val = evaluate_mm_bpb(model, val_batches, tb)
            else:
                bpb_val = evaluate_bpb(model, val_batches, tb)
            eval_out["val_bpb"] = round_opt(float(bpb_val))
        else:
            eval_out["val_bpb"] = None
        handled.add("val_bpb")

    # 2. 单通长书分桶评测（缓存 eval_books 供 l2_diagnostics / pareto_4d 零重复加载复用）
    if "long_books" in suite_set:
        lb_kw = dict(per_suite_kw.get("long_books", {}))
        lens_for_lb = lb_kw.pop("eval_long_lens", eff_long_lens or (4096, 16384, 32768))
        n_b = int(lb_kw.pop("n_books", eval_long_books))
        if tb is not None and (eval_books or (eff_lb_dir is not None and eff_lb_dir.is_dir())):
            lb_res, loaded_books = evaluate_singlepass_long_books(
                model,
                long_books_dir=eff_lb_dir,
                eval_long_lens=lens_for_lb,
                n_books=n_b,
                token_bytes=tb,
                device=device,
                books=eval_books or None,
                return_books=True,
                **lb_kw,
            )
            eval_out["long_books"] = lb_res
            if loaded_books:
                eval_books = loaded_books
        else:
            eval_out["long_books"] = {}
        handled.add("long_books")

    # 3. L2 检索诊断（复用 eval_books；v040 模式下精确对齐冻结 JSON 10 键）
    if "l2_diagnostics" in suite_set:
        l2_kw = dict(per_suite_kw.get("l2_diagnostics", {}))
        diag_max_len = int(
            l2_kw.pop(
                "max_diag_len",
                min(max(eff_long_lens) if eff_long_lens else 4096, 8192),
            )
        )
        diag_books = eval_books
        if not diag_books and eff_lb_dir is not None and eff_lb_dir.is_dir():
            diag_books = load_unseen_val_books(eff_lb_dir, min_len=min(4096, diag_max_len), n_books=2)
            if diag_books:
                eval_books = diag_books
        l2_res = evaluate_l2_diagnostics(
            model,
            diag_books,
            device=device,
            max_diag_len=diag_max_len,
            **l2_kw,
        )
        eval_out["l2_diagnostics"] = _normalize_v040_l2_diag(l2_res) if v040_compat else l2_res
        handled.add("l2_diagnostics")

    # 4. 四维 Pareto 预算扫描（复用 eval_books / first_val_batch）
    if "pareto_4d" in suite_set:
        p4_kw = dict(per_suite_kw.get("pareto_4d", {}))
        px = p4_kw.pop("probe_x", shared_kw.get("probe_x"))
        py = p4_kw.pop("probe_y", shared_kw.get("probe_y"))
        if px is None or py is None:
            vocab_n = int(
                getattr(tokenizer, "vocab_size", None)
                or getattr(getattr(cfg, "model", None), "vocab_size", None)
                or (int(tb.numel()) if tb is not None else 256)
            )
            seq_l = int(getattr(getattr(cfg, "model", None), "sequence_len", 512) or 512)
            px, py = _extract_probe_xy(eval_books, first_val_batch, vocab_n, seq_l)
        eval_out["pareto_4d"] = evaluate_pareto_4d_sweep(model, px, py, device=device, **p4_kw)
        handled.add("pareto_4d")

    # 5. 其余所有注册探针（copy / niah_1hop / niah_2hop / rare_val_bpb / longbook_carry /
    #    kda_profile / mm_bpb / mm_r0 / health / b1_bench / idle_speed / 自定义探针）走 PROBE_REGISTRY
    remaining = [s for s in suite_list if s not in handled]
    if remaining:
        reg_shared = dict(shared_kw)
        reg_shared.setdefault("device", device)
        if tb is not None:
            reg_shared.setdefault("token_bytes", tb)
        if val_batches is not None:
            reg_shared.setdefault("batches", val_batches)
            reg_shared.setdefault("val_batches", val_batches)
        if eval_books:
            reg_shared.setdefault("books", eval_books)
        if eff_lb_dir is not None:
            reg_shared.setdefault("long_books_dir", eff_lb_dir)
        if eff_long_lens:
            reg_shared.setdefault("eval_long_lens", eff_long_lens)
        reg_shared.setdefault("n_books", eval_long_books)

        reg_results = run_probe_suite(
            model,
            cfg=cfg,
            bundle=bundle,
            suites=remaining,
            suite_kwargs=per_suite_kw,
            **reg_shared,
        )
        for s_name, s_res in reg_results.items():
            if s_name == "val_bpb" and isinstance(s_res, dict):
                eval_out["val_bpb"] = round_opt(s_res.get("val_bpb"))
                eval_out["val_bpb_details"] = s_res
            else:
                eval_out[s_name] = s_res

    eval_wall_s = round(time.perf_counter() - t_eval0, 2)
    ordered_eval: dict[str, Any] = {"eval_wall_s": eval_wall_s}
    if "val_bpb" in eval_out:
        ordered_eval["val_bpb"] = eval_out["val_bpb"]
    for k, v in eval_out.items():
        if k not in ordered_eval:
            ordered_eval[k] = v
    return ordered_eval


# ---------------------------------------------------------------------------
# 统一摘要装配（100% 兼容 v0.4.0 冻结 summary.json schema，同时兼容新架构）
# ---------------------------------------------------------------------------

def build_ablation_summary(
    *,
    arm: ArmSpec,
    cfg: Any,
    ckpt_path: Path,
    payload: Mapping[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    dist_ctx: DistContext,
    train_result: Mapping[str, Any] | None,
    train_wall_s: float,
    peak_vram_alloc_gib: float,
    peak_vram_res_gib: float,
    eval_result: Mapping[str, Any],
    arm_spec_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """装配标准化 ``summary.json`` 字典（键结构与 ``v0.4.0`` 冻结终验报告 100% 对齐）。"""
    from src.config import Config, config_to_dict

    total_params = (
        int(model.num_params())
        if hasattr(model, "num_params") and callable(model.num_params)
        else sum(p.numel() for p in model.parameters())
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    step_val = int(payload.get("step", 0))
    steps_completed = (
        int(train_result["steps"])
        if (isinstance(train_result, Mapping) and "steps" in train_result)
        else step_val
    )
    stopped = bool(train_result.get("stopped", False)) if isinstance(train_result, Mapping) else False

    train_cfg = getattr(cfg, "train", None)
    model_cfg = getattr(cfg, "model", None)
    v4_cfg = getattr(model_cfg, "loop_omni_v4", None) if model_cfg is not None else None

    train_section: dict[str, Any] = {
        "world_size": int(dist_ctx.world_size),
        "steps_completed": steps_completed,
        "total_tokens": int(getattr(train_cfg, "total_tokens", 0)),
        "batch_tokens": int(getattr(train_cfg, "batch_tokens", 0)),
        "short_seq_len": int(getattr(model_cfg, "sequence_len", 0)),
        "long_seq_len": int(getattr(train_cfg, "long_seq_len", 0)),
        "long_book_ratio": float(getattr(train_cfg, "long_book_ratio", 0.0)),
        "long_ckpt_mode": str(getattr(train_cfg, "long_ckpt_mode", "all")),
        "multi_lane_batch": bool(getattr(train_cfg, "multi_lane_batch", False)),
        "kda_carry": bool(getattr(train_cfg, "kda_carry", False)),
    }
    if isinstance(v4_cfg, Mapping):
        train_section.update(
            {
                "enable_adaptive_l2_pages": bool(v4_cfg.get("enable_adaptive_l2_pages", False)),
                "l2_page_min_slots": int(v4_cfg.get("l2_page_min_slots", 4)),
                "l2_page_max_slots": int(v4_cfg.get("l2_page_max_slots", 32)),
                "page_rand_open_prob": float(v4_cfg.get("page_rand_open_prob", 0.005)),
                "pareto_beta_hot_bounds": list(
                    pareto_beta_hot_bounds(
                        float(getattr(train_cfg, "pareto_beta_min", 0.2)),
                        float(getattr(train_cfg, "pareto_beta_max", 2.0)),
                    )
                ),
            }
        )
    train_section.update(
        {
            "train_wall_s": round(float(train_wall_s), 2),
            "peak_vram_alloc_gib": round(float(peak_vram_alloc_gib), 3),
            "peak_vram_res_gib": round(float(peak_vram_res_gib), 3),
            "stopped": stopped,
        }
    )

    if arm_spec_snapshot is not None:
        arm_spec_out: Any = dict(arm_spec_snapshot)
    elif isinstance(arm.extra.get("arm_spec"), Mapping):
        arm_spec_out = dict(arm.extra["arm_spec"])
    else:
        arm_spec_out = arm.to_overrides_dict()

    cfg_snapshot = config_to_dict(cfg) if isinstance(cfg, Config) else json_sanitize(cfg)
    return {
        "arm": arm.name,
        "arm_spec": arm_spec_out,
        "config_name": str(getattr(cfg, "name", arm.name)),
        "checkpoint": ckpt_path.name,
        "step": step_val,
        "device": str(device),
        "gpu_name": gpu_name,
        "total_params": total_params,
        "train": train_section,
        "eval": dict(eval_result),
        "config_snapshot": cfg_snapshot,
    }


# ---------------------------------------------------------------------------
# 核心单臂执行外壳：run_ablation_arm
# ---------------------------------------------------------------------------

def run_ablation_arm(
    arm: ArmSpec,
    *,
    out_dir: Path | str,
    base_config: Path | str | None = None,
    project_root: Path | str | None = None,
    device: str | torch.device = "auto",
    dist_ctx: DistContext | None = None,
    manage_dist: bool = True,
    destroy_dist_before_eval: bool = True,
    steps: int | None = None,
    target_tokens: int | None = None,
    resume: bool = False,
    skip_if_done: bool = True,
    eval_only: bool = False,
    dry_run: bool = False,
    probe_suites: Sequence[str] | str | None = None,
    probe_kwargs: Mapping[str, Any] | None = None,
    suite_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    cuda_mem_fraction: float = 0.0,
    cli_overrides: Mapping[str, Any] | None = None,
    intent: dict[str, Any] | None = None,
    cfg: Any | None = None,
    long_books_dir: Path | str | None = None,
    default_long_books_dir: Path | str | None = None,
    eval_long_lens: Sequence[int] | str | None = None,
    eval_long_books: int = 4,
    train_fn: Callable[..., Any] | None = None,
    build_model_fn: Callable[..., Any] | None = None,
    tokenizer_fn: Callable[..., Any] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    summary_builder: Callable[..., dict[str, Any]] | None = None,
    arm_spec_snapshot: Mapping[str, Any] | None = None,
    use_cuda_graph: bool = False,
    write_done_rc: bool = True,
    v040_compat: bool = False,
    build_bundle: bool = True,
    arm_dir_override: Path | str | None = None,
) -> dict[str, Any]:
    """执行单个受控消融臂：DDP/单卡训练 → 峰值显存聚合 → 解散进程组 → Rank-0 探针 → 原子落盘。"""
    import time
    from src.common import pick_compute_dtype, seed_all
    from src.config import Config, config_to_dict
    from src.experiment import RunLogger
    from src.tokenizer import load_tokenizer

    root = _resolve_project_root(project_root)
    resolved_suites = _resolve_probe_suites(arm, probe_suites)
    parsed_long_lens = parse_eval_long_lens(eval_long_lens)

    owns_dist = dist_ctx is None
    if dist_ctx is None:
        dev_str = str(device) if not isinstance(device, torch.device) else str(device)
        prefer_dev = dev_str if dev_str in ("auto", "cpu", "cuda") else "auto"
        dist_ctx = init_distributed(prefer_device=prefer_dev)
        if not dist_ctx.distributed:
            resolved_dev = resolve_device(device)
            dist_ctx = DistContext(
                distributed=False,
                rank=0,
                local_rank=0,
                world_size=1,
                backend=None,
                device=resolved_dev,
            )

    eff_device = dist_ctx.device
    out_root = Path(out_dir)
    if arm_dir_override is not None:
        arm_dir = Path(arm_dir_override)
    else:
        arm_dir = out_root if out_root.name == arm.name else (out_root / arm.name)

    arm_started = False
    try:
        lb_dir_derived: Path | None = None
        if cfg is None:
            intent, cfg, lb_dir_derived = build_arm_intent_from_spec(
                arm,
                base_config=base_config,
                project_root=root,
                world_size=dist_ctx.world_size,
                steps=steps,
                target_tokens=target_tokens,
                cli_overrides=cli_overrides,
                default_long_books_dir=default_long_books_dir,
            )
        else:
            if intent is None:
                intent = config_to_dict(cfg) if isinstance(cfg, Config) else {}
            raw_lb = getattr(getattr(cfg, "train", None), "long_books_dir", "") or default_long_books_dir
            lb_dir_derived = _resolve_path(raw_lb, root) if raw_lb else None

        eff_lb_dir: Path | None = (
            _resolve_path(long_books_dir, root) if long_books_dir else lb_dir_derived
        )

        # ---- Dry-run 模式（不训练、不落盘、不触碰 GPU 权重） ----
        if dry_run:
            plan = {
                "dry_run": True,
                "arm": arm.name,
                "arm_dir": str(arm_dir),
                "device": str(eff_device),
                "world_size": int(dist_ctx.world_size),
                "config_name": str(getattr(cfg, "name", arm.name)),
                "steps": int(getattr(getattr(cfg, "train", None), "num_steps", 0)),
                "batch_tokens": int(getattr(getattr(cfg, "train", None), "batch_tokens", 0)),
                "probe_suites": list(resolved_suites),
                "eval_long_lens": parsed_long_lens,
                "resume": bool(resume),
                "eval_only": bool(eval_only),
                "intent": intent,
                "config_snapshot": config_to_dict(cfg) if isinstance(cfg, Config) else json_sanitize(cfg),
            }
            if dist_ctx.is_main:
                print(
                    f"[DRY-RUN][{arm.name}] steps={plan['steps']} | world_size={dist_ctx.world_size} | "
                    f"probes={list(resolved_suites)} | out={arm_dir}",
                    flush=True,
                )
            return plan if dist_ctx.is_main else {}

        # ---- --resume 跳过已完成臂（DONE_RC.txt == "0" 且 summary.json 完整达步） ----
        target_steps = int(getattr(getattr(cfg, "train", None), "num_steps", 0)) or None
        skip_arm = False
        cached_summary: dict[str, Any] | None = None
        if resume and skip_if_done and not eval_only:
            if dist_ctx.is_main:
                skip_arm, cached_summary = is_arm_completed(arm_dir, target_steps=target_steps)
            if dist_ctx.distributed:
                skip_arm = bool(broadcast_object(skip_arm, src=0))
            if skip_arm:
                if dist_ctx.is_main:
                    assert cached_summary is not None
                    print(
                        f"[SKIP][{arm.name}] 已完成（DONE_RC=0, summary={arm_dir / SUMMARY_FILENAME}）",
                        flush=True,
                    )
                    return cached_summary
                return {}

        if dist_ctx.is_main:
            arm_dir.mkdir(parents=True, exist_ok=True)
        if dist_ctx.distributed:
            ddp_barrier()
        arm_started = True

        apply_cuda_memory_fraction(eff_device, cuda_mem_fraction)
        compute_dtype = pick_compute_dtype(eff_device)

        # ---- 1. 训练阶段（单卡或 DDP） ----
        t0 = time.perf_counter()
        train_result: dict[str, Any] | None = None
        if not eval_only:
            if eff_device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(eff_device)
            run: Any = RunLogger(arm_dir) if dist_ctx.is_main else NoopRunLogger(arm_dir)
            try:
                if dist_ctx.is_main:
                    if not resume:
                        run.write_intent(intent)
                        atomic_write_json(arm_dir / "intent.json", intent)
                    run.write_job_info()
                    _log_arm_start(run, arm, cfg, eff_device, dist_ctx)
                if dist_ctx.distributed:
                    ddp_barrier()
                eff_train_fn = train_fn if train_fn is not None else _resolve_default_train_fn()
                res_raw = _invoke_with_kwargs(
                    eff_train_fn,
                    cfg=cfg,
                    run=run,
                    arm=arm,
                    arm_dir=arm_dir,
                    intent=intent,
                    device=eff_device,
                    max_steps=None,
                    project_root=root,
                    resume=resume,
                    use_cuda_graph=use_cuda_graph,
                    dist_ctx=dist_ctx,
                    compute_dtype=compute_dtype,
                )
                if isinstance(res_raw, Mapping):
                    train_result = dict(res_raw)
            finally:
                run.close()
        train_wall_s = time.perf_counter() - t0

        # ---- 2. DDP 峰值显存 MAX all_reduce + 安全解散进程组防长探针期 NCCL 超时 ----
        peak_alloc_local = (
            float(torch.cuda.max_memory_allocated(eff_device)) / (1024 ** 3)
            if eff_device.type == "cuda"
            else 0.0
        )
        peak_res_local = (
            float(torch.cuda.max_memory_reserved(eff_device)) / (1024 ** 3)
            if eff_device.type == "cuda"
            else 0.0
        )
        if dist_ctx.distributed and dist.is_available() and dist.is_initialized():
            comm_dev = (
                eff_device
                if (dist_ctx.backend == "nccl" and eff_device.type == "cuda")
                else torch.device("cpu")
            )
            v_t = torch.tensor([peak_alloc_local, peak_res_local], dtype=torch.float32, device=comm_dev)
            dist.all_reduce(v_t, op=dist.ReduceOp.MAX)
            peak_alloc_local = float(v_t[0].item())
            peak_res_local = float(v_t[1].item())
            ddp_barrier()
            if destroy_dist_before_eval:
                cleanup_distributed()

        peak_vram_alloc_gib = round(peak_alloc_local, 3)
        peak_vram_res_gib = round(peak_res_local, 3)

        if not dist_ctx.is_main:
            return {}

        gc.collect()
        if eff_device.type == "cuda":
            torch.cuda.empty_cache()

        # ---- 3. Rank-0 加载检查点（final.pt / 最新 step_*.pt）并重建模型 ----
        ckpt_path = find_arm_checkpoint(arm_dir)
        if ckpt_path is None:
            raise FileNotFoundError(
                f"未在 {arm_dir} 或 {arm_dir / 'checkpoints'} 下找到 final.pt 或 step_*.pt 检查点"
            )

        tokenizer: Any = None
        if tokenizer_fn is not None:
            tokenizer = _invoke_with_kwargs(tokenizer_fn, cfg=cfg, project_root=root, arm=arm)
        elif hasattr(cfg, "data") and getattr(cfg.data, "kind", None):
            tok_dir = cfg.data.tokenizer_dir
            if tok_dir is not None and not Path(tok_dir).is_absolute():
                tok_dir = root / tok_dir
            tok_kind = "bpe" if cfg.data.kind == "mm_v3" else cfg.data.kind
            tokenizer = load_tokenizer(tok_kind, tok_dir)

        if tokenizer is not None and hasattr(cfg, "model"):
            cfg.model.vocab_size = tokenizer.vocab_size

        if hasattr(cfg, "train") and hasattr(cfg.train, "seed"):
            seed_all(int(cfg.train.seed))

        eff_build_model = build_model_fn if build_model_fn is not None else registry_build_model
        model = _invoke_with_kwargs(
            eff_build_model,
            model_cfg=getattr(cfg, "model", cfg),
            cfg=cfg,
            compute_dtype=compute_dtype,
            arm=arm,
        )
        model = model.to(eff_device)
        if tokenizer is not None and hasattr(model, "set_bos_id") and hasattr(tokenizer, "bos_id"):
            model.set_bos_id(tokenizer.bos_id)

        payload = _load_arm_checkpoint_payload(ckpt_path)
        model.load_state_dict(payload["model"])
        if hasattr(model, "refresh_bf16_shadows"):
            model.refresh_bf16_shadows()
        model.eval()

        # ---- 4. Rank-0 执行统一探针套件 ----
        shared_probe_kw = dict(probe_kwargs or {})
        injected_bundle = shared_probe_kw.pop("bundle", None)

        def _execute_eval(active_bundle: DataBundle | None) -> dict[str, Any]:
            if eval_fn is not None:
                return dict(
                    _invoke_with_kwargs(
                        eval_fn,
                        model=model,
                        cfg=cfg,
                        bundle=active_bundle,
                        tokenizer=tokenizer,
                        device=eff_device,
                        arm=arm,
                        arm_dir=arm_dir,
                        suites=resolved_suites,
                        long_books_dir=eff_lb_dir,
                        eval_long_lens=parsed_long_lens,
                        eval_long_books=eval_long_books,
                        probe_kwargs=shared_probe_kw,
                        suite_kwargs=suite_kwargs,
                    )
                )
            return run_ablation_probes(
                model,
                cfg,
                suites=resolved_suites,
                device=eff_device,
                bundle=active_bundle,
                tokenizer=tokenizer,
                long_books_dir=eff_lb_dir,
                eval_long_lens=parsed_long_lens,
                eval_long_books=eval_long_books,
                probe_kwargs=shared_probe_kw,
                suite_kwargs=suite_kwargs,
                v040_compat=v040_compat,
            )

        need_bundle = bool(
            build_bundle
            and injected_bundle is None
            and eval_fn is None
            and hasattr(cfg, "data")
            and getattr(cfg.data, "corpus", None)
            and ("batches" not in shared_probe_kw or shared_probe_kw["batches"] is None)
        )
        if need_bundle:
            with build_data_bundle(
                cfg,
                tokenizer=tokenizer,
                root=root,
                device=eff_device,
                include_train=False,
                include_val=True,
                include_long_books=False,
                long_books_dir=eff_lb_dir,
            ) as eval_bundle:
                eval_result = _execute_eval(eval_bundle)
        else:
            eval_result = _execute_eval(injected_bundle)

        # ---- 5. 装配摘要 + 原子写 summary.json 与 DONE_RC.txt ----
        if summary_builder is not None:
            summary = _invoke_with_kwargs(
                summary_builder,
                arm=arm,
                cfg=cfg,
                ckpt_path=ckpt_path,
                payload=payload,
                model=model,
                device=eff_device,
                dist_ctx=dist_ctx,
                train_result=train_result,
                train_wall_s=train_wall_s,
                peak_vram_alloc_gib=peak_vram_alloc_gib,
                peak_vram_res_gib=peak_vram_res_gib,
                eval_result=eval_result,
                arm_spec_snapshot=arm_spec_snapshot,
            )
        else:
            summary = build_ablation_summary(
                arm=arm,
                cfg=cfg,
                ckpt_path=ckpt_path,
                payload=payload,
                model=model,
                device=eff_device,
                dist_ctx=dist_ctx,
                train_result=train_result,
                train_wall_s=train_wall_s,
                peak_vram_alloc_gib=peak_vram_alloc_gib,
                peak_vram_res_gib=peak_vram_res_gib,
                eval_result=eval_result,
                arm_spec_snapshot=arm_spec_snapshot,
            )

        summary_path = arm_dir / SUMMARY_FILENAME
        atomic_write_json(summary_path, summary)
        if write_done_rc:
            atomic_write_text(arm_dir / DONE_RC_FILENAME, "0\n")

        print(
            f"[DONE][{arm.name}] world_size={dist_ctx.world_size} | step={summary.get('step')} | "
            f"val_bpb={summary.get('eval', {}).get('val_bpb')} | "
            f"l2={summary.get('eval', {}).get('l2_diagnostics')} | summary={summary_path}",
            flush=True,
        )
        return summary
    except Exception:
        if write_done_rc and arm_started and dist_ctx.is_main and not dry_run:
            try:
                atomic_write_text(arm_dir / DONE_RC_FILENAME, "1\n")
            except OSError:
                pass
        raise
    finally:
        if manage_dist and owns_dist:
            cleanup_distributed()


def _log_arm_start(
    run: Any,
    arm: ArmSpec,
    cfg: Any,
    device: torch.device,
    dist_ctx: DistContext,
) -> None:
    tr = getattr(cfg, "train", None)
    mc = getattr(cfg, "model", None)
    v4 = getattr(mc, "loop_omni_v4", None) if mc is not None else None
    msg = (
        f"[ablation] arm={arm.name} | device={device} | world_size={dist_ctx.world_size} | "
        f"steps={getattr(tr, 'num_steps', '?')} | batch_tokens={getattr(tr, 'batch_tokens', 0):,} | "
        f"short_seq={getattr(mc, 'sequence_len', '?')} | long_seq={getattr(tr, 'long_seq_len', 0)} "
        f"(ratio={float(getattr(tr, 'long_book_ratio', 0.0)):.2f})"
    )
    if isinstance(v4, Mapping):
        hot_lo, hot_hi = pareto_beta_hot_bounds(
            float(getattr(tr, "pareto_beta_min", 0.2)),
            float(getattr(tr, "pareto_beta_max", 2.0)),
        )
        msg += (
            f" | adaptive_l2={v4.get('enable_adaptive_l2_pages')} "
            f"(g2=[{v4.get('l2_page_min_slots')},{v4.get('l2_page_max_slots')}], "
            f"beta_hot=[{hot_lo},{hot_hi}])"
        )
    run.log_line(msg)


# ---------------------------------------------------------------------------
# 统一多臂 CLI 解析与执行：build_ablation_arg_parser / run_ablation_cli
# ---------------------------------------------------------------------------

def build_ablation_arg_parser(
    arms: Mapping[str, ArmSpec] | Sequence[ArmSpec],
    *,
    description: str = "Loop-Omni 统一受控消融启动与评测 CLI",
    default_config: Path | str | None = None,
    default_long_books_dir: Path | str | None = None,
    default_out_dir: Path | str | None = None,
    default_eval_long_lens: str = "4096,16384,32768",
    default_eval_long_books: int = 4,
    extra_args_fn: Callable[[argparse.ArgumentParser], None] | None = None,
) -> argparse.ArgumentParser:
    """构造统一多臂消融 CLI 参数解析器（100% 兼容 ``run_v040_cloud_ablation.py`` 全量参数）。"""
    arms_map = normalize_arms_registry(arms)
    arm_names = list(arms_map.keys())
    out_default = str(default_out_dir) if default_out_dir is not None else str(_REPO_ROOT / "runs" / "ablation")

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--arm",
        default=None,
        choices=arm_names,
        help=f"单个消融臂名称（可选：{', '.join(arm_names)}）",
    )
    parser.add_argument(
        "--arms",
        default=None,
        help="多臂名称列表（逗号分隔，或传 all 顺序执行全部已注册臂；与 --arm 互斥）",
    )
    parser.add_argument(
        "--list-arms",
        action="store_true",
        help="列出全部已注册消融臂及其说明后退出",
    )
    parser.add_argument(
        "--config",
        default=(str(default_config) if default_config is not None else None),
        help="基础意图配置 JSON 路径",
    )
    parser.add_argument("--data-dir", default=None, help="覆盖 data.corpus 路径")
    parser.add_argument(
        "--long-books-dir",
        default=(str(default_long_books_dir) if default_long_books_dir is not None else None),
        help="整本长书目录（sleep-books）",
    )
    parser.add_argument(
        "--out-dir",
        default=out_default,
        help="输出根目录（每臂落盘到 <out-dir>/<arm>/，若 out-dir 末级已等于 arm 则直接落盘）",
    )
    parser.add_argument("--target-tokens", type=int, default=None, help="目标总训练 token 数（与 --steps 互斥）")
    parser.add_argument("--steps", type=int, default=None, help="训练步数覆写（与 --target-tokens 互斥）")
    parser.add_argument("--eval-every", type=int, default=None, help="覆盖 eval.eval_every")
    parser.add_argument("--eval-batches", type=int, default=None, help="覆盖 eval.eval_batches")
    parser.add_argument("--batch-tokens", type=int, default=None, help="覆盖 train.batch_tokens")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="覆盖 train.micro_batch_size")
    parser.add_argument("--short-seq-len", type=int, default=None, help="覆盖短流 sequence_len")
    parser.add_argument("--long-seq-len", type=int, default=None, help="覆盖长书流 long_seq_len")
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
        help="覆盖 L2 几何凝聚最小页槽数 l2_page_min_slots",
    )
    parser.add_argument(
        "--l2-page-max-slots",
        type=int,
        default=None,
        help="覆盖 Plan A l2_page_max_slots",
    )
    parser.add_argument(
        "--page-rand-open-prob",
        type=float,
        default=None,
        help="覆盖 Plan A page_rand_open_prob",
    )
    parser.add_argument(
        "--eval-long-lens",
        default=default_eval_long_lens,
        help="完训后单通长书评测长度列表，逗号分隔",
    )
    parser.add_argument(
        "--eval-long-books",
        type=int,
        default=int(default_eval_long_books),
        help="单通长书评测抽样未见书本数",
    )
    parser.add_argument(
        "--probes",
        default=None,
        help=f"覆盖执行的探针套件列表（逗号分隔；可用：{', '.join(sorted(PROBE_REGISTRY))}）",
    )
    parser.add_argument("--seed", type=int, default=None, help="覆盖随机种子")
    parser.add_argument("--device", default="auto", help="设备（auto / cpu / cuda / cuda:0..N）")
    parser.add_argument("--save-every", type=int, default=None, help="覆盖 checkpoint.save_every")
    parser.add_argument("--log-every", type=int, default=None, help="覆盖 train.log_every")
    parser.add_argument("--resume", action="store_true", help="跳过已完成臂（DONE_RC=0）或从已有检查点续训")
    parser.add_argument("--eval-only", action="store_true", help="跳过训练，直接对最新检查点跑深度评测")
    parser.add_argument("--dry-run", action="store_true", help="仅解析意图与计划并打印，不执行训练与评测")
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
    if extra_args_fn is not None:
        extra_args_fn(parser)
    return parser


def _resolve_selected_arms(
    args: argparse.Namespace,
    arms_map: dict[str, ArmSpec],
    parser: argparse.ArgumentParser,
) -> tuple[list[str], bool]:
    """解析 ``--arm`` / ``--arms``，返回 ``(selected_names, is_single_arm_mode)``。"""
    if args.arm is not None and args.arms is not None:
        parser.error("--arm 与 --arms 互斥，请仅指定其一")
    if args.arm is not None:
        return [str(args.arm)], True
    if args.arms is not None:
        raw = str(args.arms).strip()
        if not raw:
            parser.error("--arms 不能为空")
        if raw.lower() == "all":
            return list(arms_map.keys()), False
        selected: list[str] = []
        for token in raw.split(","):
            name = token.strip()
            if not name:
                continue
            if name not in arms_map:
                parser.error(f"未知消融臂 {name!r}（可选：{', '.join(arms_map)}）")
            if name not in selected:
                selected.append(name)
        if not selected:
            parser.error("--arms 未包含有效臂名")
        return selected, False
    parser.error("必须指定 --arm 或 --arms（或使用 --list-arms 查看全部可用臂）")


def args_to_cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    keys = (
        "config",
        "data_dir",
        "long_books_dir",
        "target_tokens",
        "steps",
        "eval_every",
        "eval_batches",
        "batch_tokens",
        "micro_batch_size",
        "short_seq_len",
        "long_seq_len",
        "long_book_ratio",
        "long_ckpt_mode",
        "l2_page_min_slots",
        "l2_page_max_slots",
        "page_rand_open_prob",
        "seed",
        "save_every",
        "log_every",
        "auto_align_batch",
    )
    return {k: getattr(args, k, None) for k in keys}


_args_to_cli_overrides = args_to_cli_overrides


def parse_ablation_args(
    arms: Mapping[str, ArmSpec] | Sequence[ArmSpec],
    argv: Sequence[str] | None = None,
    **parser_kwargs: Any,
) -> argparse.Namespace:
    """解析消融 CLI 参数并校验 ``--arm`` / ``--arms`` / ``--list-arms`` 约束。"""
    arms_map = normalize_arms_registry(arms)
    parser = build_ablation_arg_parser(arms_map, **parser_kwargs)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not getattr(args, "list_arms", False):
        _resolve_selected_arms(args, arms_map, parser)
    return args


def run_ablation_cli(
    arms: Mapping[str, ArmSpec] | Sequence[ArmSpec],
    argv: Sequence[str] | None = None,
    *,
    description: str = "Loop-Omni 统一受控消融启动与评测 CLI",
    default_config: Path | str | None = None,
    default_long_books_dir: Path | str | None = None,
    default_out_dir: Path | str | None = None,
    default_eval_long_lens: str = "4096,16384,32768",
    default_eval_long_books: int = 4,
    project_root: Path | str | None = None,
    train_fn: Callable[..., Any] | None = None,
    build_model_fn: Callable[..., Any] | None = None,
    tokenizer_fn: Callable[..., Any] | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
    summary_builder: Callable[..., dict[str, Any]] | None = None,
    probe_kwargs: Mapping[str, Any] | None = None,
    suite_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    extra_args_fn: Callable[[argparse.ArgumentParser], None] | None = None,
    v040_compat: bool = False,
    build_bundle: bool = True,
    use_cuda_graph: bool = False,
    write_done_rc: bool = True,
) -> dict[str, Any]:
    """统一多臂消融 CLI 主入口（支持单臂 ``--arm``、多臂 ``--arms``、``--list-arms``、``--dry-run``、``--resume``）。"""
    arms_map = normalize_arms_registry(arms)
    parser = build_ablation_arg_parser(
        arms_map,
        description=description,
        default_config=default_config,
        default_long_books_dir=default_long_books_dir,
        default_out_dir=default_out_dir,
        default_eval_long_lens=default_eval_long_lens,
        default_eval_long_books=default_eval_long_books,
        extra_args_fn=extra_args_fn,
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if getattr(args, "list_arms", False):
        print("Available ablation arms:")
        for name, spec in arms_map.items():
            desc = f" — {spec.description}" if spec.description else ""
            suites_txt = f" [probes: {', '.join(spec.probe_suites)}]" if spec.probe_suites else ""
            print(f"  - {name}{desc}{suites_txt}")
        return {"arms": list(arms_map.keys())}

    selected_names, is_single_arm = _resolve_selected_arms(args, arms_map, parser)
    cli_ov = _args_to_cli_overrides(args)
    probe_override = args.probes if getattr(args, "probes", None) else None

    if is_single_arm:
        arm = arms_map[selected_names[0]]
        return run_ablation_arm(
            arm,
            out_dir=args.out_dir,
            base_config=args.config or default_config,
            project_root=project_root,
            device=args.device,
            steps=args.steps,
            target_tokens=args.target_tokens,
            resume=bool(args.resume),
            eval_only=bool(args.eval_only),
            dry_run=bool(args.dry_run),
            probe_suites=probe_override,
            probe_kwargs=probe_kwargs,
            suite_kwargs=suite_kwargs,
            cuda_mem_fraction=float(args.cuda_mem_fraction),
            cli_overrides=cli_ov,
            long_books_dir=args.long_books_dir,
            default_long_books_dir=default_long_books_dir,
            eval_long_lens=args.eval_long_lens,
            eval_long_books=int(args.eval_long_books),
            train_fn=train_fn,
            build_model_fn=build_model_fn,
            tokenizer_fn=tokenizer_fn,
            eval_fn=eval_fn,
            summary_builder=summary_builder,
            use_cuda_graph=use_cuda_graph,
            write_done_rc=write_done_rc,
            v040_compat=v040_compat,
            build_bundle=build_bundle,
        )

    # 多臂顺序模式：共享分布式上下文，仅在末臂训练后解散进程组
    dev_str = str(args.device)
    prefer_dev = dev_str if dev_str in ("auto", "cpu", "cuda") else "auto"
    dist_ctx = init_distributed(prefer_device=prefer_dev)
    try:
        if not dist_ctx.distributed:
            resolved_dev = resolve_device(args.device)
            dist_ctx = DistContext(
                distributed=False,
                rank=0,
                local_rank=0,
                world_size=1,
                backend=None,
                device=resolved_dev,
            )

        results: dict[str, Any] = {}
        n_total = len(selected_names)
        for idx, arm_name in enumerate(selected_names):
            arm = arms_map[arm_name]
            is_last = idx == n_total - 1
            res = run_ablation_arm(
                arm,
                out_dir=args.out_dir,
                base_config=args.config or default_config,
                project_root=project_root,
                device=dist_ctx.device,
                dist_ctx=dist_ctx,
                manage_dist=False,
                destroy_dist_before_eval=is_last,
                steps=args.steps,
                target_tokens=args.target_tokens,
                resume=bool(args.resume),
                eval_only=bool(args.eval_only),
                dry_run=bool(args.dry_run),
                probe_suites=probe_override,
                probe_kwargs=probe_kwargs,
                suite_kwargs=suite_kwargs,
                cuda_mem_fraction=float(args.cuda_mem_fraction),
                cli_overrides=cli_ov,
                long_books_dir=args.long_books_dir,
                default_long_books_dir=default_long_books_dir,
                eval_long_lens=args.eval_long_lens,
                eval_long_books=int(args.eval_long_books),
                train_fn=train_fn,
                build_model_fn=build_model_fn,
                tokenizer_fn=tokenizer_fn,
                eval_fn=eval_fn,
                summary_builder=summary_builder,
                use_cuda_graph=use_cuda_graph,
                write_done_rc=write_done_rc,
                v040_compat=v040_compat,
                build_bundle=build_bundle,
            )
            if dist_ctx.is_main:
                results[arm_name] = res
            if dist_ctx.distributed and not is_last:
                ddp_barrier()

        if dist_ctx.is_main and not args.dry_run:
            out_root = Path(args.out_dir)
            out_root.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                out_root / AGGREGATE_SUMMARY_FILENAME,
                {"arms": selected_names, "results": results},
            )
        return results if dist_ctx.is_main else {}
    finally:
        cleanup_distributed()


__all__ = [
    "AGGREGATE_SUMMARY_FILENAME",
    "DONE_RC_FILENAME",
    "NoopRunLogger",
    "SUMMARY_FILENAME",
    "V040_L2_DIAG_KEYS",
    "apply_cuda_memory_fraction",
    "args_to_cli_overrides",
    "build_ablation_arg_parser",
    "build_ablation_summary",
    "build_arm_intent_from_spec",
    "deep_merge_dict",
    "find_arm_checkpoint",
    "is_arm_completed",
    "normalize_arms_registry",
    "parse_ablation_args",
    "parse_eval_long_lens",
    "resolve_device",
    "round_opt",
    "run_ablation_arm",
    "run_ablation_cli",
    "run_ablation_probes",
]
