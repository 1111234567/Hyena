# -*- coding: utf-8 -*-
"""检查点：原子保存 / 加载（含数据位置与随机状态）及配置一致性校验。

一个检查点自包含：模型与优化器状态、已完成步数、数据流位置（TokenStream.state()）、
四源随机状态（python / numpy / torch CPU / torch CUDA）、生效配置快照、分词器指纹。
续训（train.py --resume）与离线检视（sample.py）都从这里加载。

原子性：先写 <文件名>.tmp，再经 os.replace 改名——写入中途崩溃不会留下半成品；
残留 .tmp 由命名规则天然忽略（只认 step_*.pt）。

架构扩展点：
- 既有 `gpt` / `loop_omni` / `loop_omni_v3` / `loop_omni_v4` 的向后兼容默认值与执行等价白名单
  100% 保持原样；
- 未来动态注册的新架构（如 `loop_omni_v5`）可通过 `ModelSpec.checkpoint_defaults`
  （以及可选 `ModelSpec.extra["checkpoint_exec_equiv_fields"]` /
  `ModelSpec.extra["checkpoint_train_defaults"]`）自动接入配置补齐与一致性校验，
  无需侵入修改本模块。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import os
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import torch

from src.config import Config, config_to_dict
from src.loop_omni.spec import ModelSpec

CHECKPOINT_VERSION = 1
CHECKPOINT_KIND = "model-training-checkpoint"


def checkpoint_name(step: int) -> str:
    """检查点文件名（六位零填充；字典序即数字序）。"""
    return f"step_{step:06d}.pt"


# ---------------------------------------------------------------------------
# 随机状态（python / numpy / torch CPU / torch CUDA 四源）
# ---------------------------------------------------------------------------

def _encode_numpy_state(state) -> dict:
    """numpy 状态 → 可安全序列化的形态（ndarray 走 int64 张量中转）。"""
    name, arr, pos, has_gauss, cached = state
    return {
        "name": str(name),
        "array": torch.from_numpy(np.asarray(arr).astype(np.int64)),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached),
    }


def _decode_numpy_state(payload: dict):
    arr = payload["array"].cpu().numpy().astype(np.uint32)
    return (payload["name"], arr, payload["pos"], payload["has_gauss"],
            payload["cached_gaussian"])


def capture_rng() -> dict:
    """采集当前随机状态（CUDA 可用时含全部设备的 torch CUDA 状态）。"""
    state = {
        "python": random.getstate(),
        "numpy": _encode_numpy_state(np.random.get_state()),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict) -> None:
    """把采集的随机状态设回各随机源。"""
    random.setstate(state["python"])
    np.random.set_state(_decode_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


# ---------------------------------------------------------------------------
# 保存 / 加载
# ---------------------------------------------------------------------------

def save_checkpoint(path: str | Path, *, step: int, model, optimizer,
                    data_state: dict, cfg: Config, tokenizer) -> None:
    """原子写出检查点。path 为最终文件路径（如 checkpoints/step_000512.pt）。"""
    if cfg.model.vocab_size != tokenizer.vocab_size:
        raise ValueError("cfg.model.vocab_size 与分词器不一致（装配期注入缺失或串线）")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "kind": CHECKPOINT_KIND,
        "step": int(step),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "data_state": dict(data_state),
        "rng": capture_rng(),
        "config": config_to_dict(cfg),
        "tokenizer": {
            "kind": cfg.data.kind,
            "vocab_size": int(tokenizer.vocab_size),
            "fingerprint": str(tokenizer.fingerprint),
        },
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, *, device: str | torch.device = "cpu") -> dict:
    """加载并校验文件级字段；张量统一先载入 CPU，防止大模型续训直接落 GPU 触发 2× 峰值 OOM。

    保留 device 形参以兼容既有调用方；调用方执行 model/optimizer.load_state_dict() 时，
    PyTorch 会直接把 CPU 张量就地拷贝到目标设备参数上，不再在 GPU 上保留双份副本。
    """
    _ = device
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"检查点不存在: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"无法加载检查点（文件损坏或不是检查点）: {path}") from exc
    if not isinstance(payload, dict) or payload.get("kind") != CHECKPOINT_KIND:
        raise ValueError(f"不是本项目的检查点文件: {path}")
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"不支持的检查点版本 {payload.get('version')}"
            f"（当前支持 {CHECKPOINT_VERSION}）: {path}"
        )
    return payload


_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def latest_checkpoint(run_dir: str | Path) -> Path | None:
    """run_dir/checkpoints 下步数最大的正式检查点路径（仅匹配 step_<数字>.pt，排除 *_abort.pt 等）；不存在时返回 None。"""
    ckpt_dir = Path(run_dir) / "checkpoints"
    if not ckpt_dir.is_dir():
        return None
    best_step = -1
    best_path: Path | None = None
    for p in ckpt_dir.glob("step_*.pt"):
        if not p.is_file():
            continue
        m = _STEP_CKPT_RE.match(p.name)
        if m is None:
            continue
        step_no = int(m.group(1))
        if step_no > best_step or (step_no == best_step and (best_path is None or p.name > best_path.name)):
            best_step = step_no
            best_path = p
    return best_path


# ---------------------------------------------------------------------------
# 一致性校验（续训 / 离线检视共用）与动态 ModelSpec 扩展点
# ---------------------------------------------------------------------------

# 已知「后期新增字段」的默认值：旧检查点的配置快照早于该字段引入时缺失，语义上
# 等于该默认值（compute 引入前即 bf16；arch/optimizer 引入前即 gpt/adamw）。比较前
# 在内存中补齐，不改文件、不掩盖真差异。
_CONFIG_DEFAULTS = {
    "model": {"arch": "gpt", "loop_omni": None, "loop_omni_v3": None, "loop_omni_v4": None},
    "train": {
        "compute": "bf16",
        "optimizer": "adamw",
        "lr_schedule": "linear",
        "wsd_decay_steps": None,
        "wsd_decay_ratio": None,
        "wsd_stable_ratio": None,
        "pareto_beta_prob": 0.20,
        "pareto_beta_min": 0.2,
        "pareto_beta_max": 2.0,
        "ddp_bf16_compress": False,
        "init_vocab_stat_prior": False,
        "init_copy_prior": False,
        "multi_lane_batch": False,
        "kda_carry": False,
        "long_books_dir": "",
        "long_seq_len": 0,
        "long_book_ratio": 0.0,
        "long_ckpt_mode": "all",
    },
}
_LOOP_OMNI_ADDED_DEFAULTS = {
    "loop_train_min": 0,
    "loop_train_max": 0,
    "loop_train_decay": 0.0,
    "loop_train_peak": 0,
    "anchor_orth_decay": 0.0,
    "infi_unit_d1": False,
    "moe_core_shared_dim": 0,
    "moe_core_routed_dim": 0,
    "moe_core_unnorm_gate": False,
    "pkm_grid": 0,
    "pkm_val_dim": 384,
    "pkm_topk": 8,
    "pkm_bias_lr": 0.005,
}


_LOOP_OMNI_V4_ADDED_DEFAULTS = {
    "ckpt_mode": "none",
    "enable_adaptive_l2_pages": True,
    "l2_page_max_slots": 64,
    "page_target_rate": 0.0625,
    "page_warmup_rate": 0.15,
    "page_warmup_steps": 1000,
    "page_rand_open_prob": 0.02,
    "page_dual_lr": 0.03,
    "page_kp": 0.01,
    "page_gate_bias_init": -0.15,
}

# 动态注册的检查点 ModelSpec 表（供实验模型在注册 MODEL_REGISTRY 前/外显式挂接）
_CHECKPOINT_MODEL_SPECS: dict[str, ModelSpec] = {}
_LEGACY_ARCH_SECTIONS: frozenset[str] = frozenset({
    "loop_omni",
    "loop_omni_v3",
    "loop_omni_v4",
})


def register_checkpoint_spec(spec: ModelSpec) -> ModelSpec:
    """为动态架构（如未来 `loop_omni_v5`）注册检查点默认值与执行等价字段扩展。"""
    if not isinstance(spec, ModelSpec):
        raise TypeError(f"spec 必须是 ModelSpec，收到 {type(spec).__name__}")
    _CHECKPOINT_MODEL_SPECS[spec.name] = spec
    return spec


def unregister_checkpoint_spec(name: str) -> ModelSpec | None:
    """移除通过 `register_checkpoint_spec` 注册的动态架构检查点描述符。"""
    return _CHECKPOINT_MODEL_SPECS.pop(str(name), None)


def _iter_model_registry_specs() -> dict[str, ModelSpec]:
    """惰性读取 `src.loop_omni.models.MODEL_REGISTRY`（尚未落盘或不可用时静默返回空）。"""
    try:
        models_mod = importlib.import_module("src.loop_omni.models")
    except ImportError:
        return {}
    registry = getattr(models_mod, "MODEL_REGISTRY", None)
    if not isinstance(registry, Mapping):
        return {}
    found: dict[str, ModelSpec] = {}
    for key, spec in registry.items():
        if isinstance(spec, ModelSpec):
            found[str(key)] = spec
    return found


def get_checkpoint_model_specs(
    extra_specs: Mapping[str, ModelSpec] | Sequence[ModelSpec] | ModelSpec | None = None,
) -> dict[str, ModelSpec]:
    """汇总全部可用的 `ModelSpec`（优先级：调用方显式传入 > 本地注册 > `MODEL_REGISTRY`）。"""
    merged: dict[str, ModelSpec] = _iter_model_registry_specs()
    merged.update(_CHECKPOINT_MODEL_SPECS)
    if extra_specs is None:
        return merged
    if isinstance(extra_specs, ModelSpec):
        merged[extra_specs.name] = extra_specs
    elif isinstance(extra_specs, Mapping):
        for key, spec in extra_specs.items():
            if isinstance(spec, ModelSpec):
                merged[str(key)] = spec
    else:
        for spec in extra_specs:
            if isinstance(spec, ModelSpec):
                merged[spec.name] = spec
    return merged


def resolve_arch_checkpoint_defaults(spec: ModelSpec) -> dict[str, Any]:
    """读取 `ModelSpec.checkpoint_defaults` 作为该架构配置段的向后兼容补齐字段。"""
    raw = spec.checkpoint_defaults
    if isinstance(raw, Mapping) and raw:
        return dict(raw)
    return {}


def resolve_arch_exec_equiv_fields(spec: ModelSpec) -> frozenset[str]:
    """解析动态注册 `ModelSpec` 对应的执行等价白名单字段集合。"""
    section = spec.resolved_config_section
    explicit = spec.extra.get("checkpoint_exec_equiv_fields") if isinstance(spec.extra, Mapping) else None
    if explicit is not None and not isinstance(explicit, (str, bytes)):
        out: set[str] = set()
        for item in explicit:
            field_path = str(item).strip()
            if not field_path:
                continue
            if "." not in field_path and section:
                field_path = f"model.{section}.{field_path}"
            out.add(field_path)
        return frozenset(out)
    if not section or section in _LEGACY_ARCH_SECTIONS:
        return frozenset()
    out = set()
    for knob in ("grad_checkpoint", "ckpt_mode"):
        if knob in spec.default_params or knob in spec.checkpoint_defaults:
            out.add(f"model.{section}.{knob}")
    return frozenset(out)


def _filled_saved_config(
    saved: dict,
    *,
    current_cfg: dict | None = None,
    model_spec: ModelSpec | None = None,
    model_specs: Mapping[str, ModelSpec] | Sequence[ModelSpec] | None = None,
) -> dict:
    """为旧检查点的配置快照补齐已知新增字段的默认值（仅内存，绝不改写原字典）。

    支持从动态注册的 `ModelSpec`（`MODEL_REGISTRY` / `register_checkpoint_spec` / 显式
    `model_spec`）读取 `checkpoint_defaults`，确保未来 `loop_omni_v5` 等新架构零侵入接入，
    同时 100% 保持既有 `gpt` / `loop_omni` / `loop_omni_v3` / `loop_omni_v4` 语义不变。
    """
    out = dict(saved)
    for section, defaults in _CONFIG_DEFAULTS.items():
        sec = out.get(section)
        if isinstance(sec, dict):
            out[section] = {**defaults, **sec}
    if isinstance(out.get("model"), dict) and isinstance(out["model"].get("loop_omni"), dict):
        out["model"]["loop_omni"] = {**_LOOP_OMNI_ADDED_DEFAULTS, **out["model"]["loop_omni"]}
    if isinstance(out.get("model"), dict) and isinstance(out["model"].get("loop_omni_v4"), dict):
        out["model"]["loop_omni_v4"] = {**_LOOP_OMNI_V4_ADDED_DEFAULTS, **out["model"]["loop_omni_v4"]}

    specs = get_checkpoint_model_specs(model_specs)
    if model_spec is not None:
        specs[model_spec.name] = model_spec

    if not specs:
        return out

    model_sec = out.get("model")
    train_sec = out.get("train")
    cur_model = current_cfg.get("model") if isinstance(current_cfg, Mapping) else None
    cur_train = current_cfg.get("train") if isinstance(current_cfg, Mapping) else None

    for spec in specs.values():
        arch_sec = spec.resolved_config_section
        if isinstance(model_sec, dict) and arch_sec:
            # 仅当 current_cfg.model 显式包含该动态段时，为更早期的旧检查点补齐 None 占位
            if (
                arch_sec not in model_sec
                and isinstance(cur_model, Mapping)
                and arch_sec in cur_model
            ):
                model_sec[arch_sec] = None
            # 仅当检查点自身确实拥有该架构子配置字典时，合并其声明的向后兼容默认值
            if isinstance(model_sec.get(arch_sec), dict):
                spec_defaults = resolve_arch_checkpoint_defaults(spec)
                if spec_defaults:
                    model_sec[arch_sec] = {**spec_defaults, **model_sec[arch_sec]}

        extra_train = (
            spec.extra.get("checkpoint_train_defaults")
            if isinstance(spec.extra, Mapping)
            else None
        )
        if isinstance(train_sec, dict) and isinstance(extra_train, Mapping) and extra_train:
            for k, v in extra_train.items():
                if k in train_sec:
                    continue
                if isinstance(cur_train, Mapping):
                    if k in cur_train:
                        train_sec[k] = v
                elif model_spec is not None and spec is model_spec:
                    train_sec[k] = v

    return out


def _diff(saved, current, prefix: str = "") -> list[str]:
    diffs: list[str] = []
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(set(saved) | set(current)):
            path = f"{prefix}{key}"
            if key not in saved:
                diffs.append(f"{path}: 仅当前配置存在")
            elif key not in current:
                diffs.append(f"{path}: 仅检查点存在")
            else:
                diffs.extend(_diff(saved[key], current[key], f"{path}."))
    elif saved != current:
        diffs.append(f"{prefix[:-1]}: 检查点 {saved!r} != 当前 {current!r}")
    return diffs


# 「计划字段」：训练预算相关——延长训练时允许演化（差异不作为不一致拒绝，由调用方
# 记录）；其余任何差异（模型 / 数据 / 优化超参 / 分词器等）仍严格拒绝。
_PLAN_FIELDS = {"train.total_tokens", "train.num_steps"}

# 「监控字段」：只影响评估 / 采样行为（多久跑一次、取多少批次、提示词），
# 不影响权重、数据流或优化器——差异直接忽略（不进 plan 回报，也不报错）。
# 这条白名单让「评估口径」可以独立调整，不必为了改 val 频率而重跑。
_MONITOR_FIELDS = {"eval.eval_every", "eval.eval_batches",
                   "eval.sample_every", "eval.sample_prompts"}

# 「执行等价字段」：微批切分与激活重算开关——仅当 train.batch_tokens、
# train.rows_per_batch 与 model.sequence_len 三者与检查点完全一致时，
# 仅改变显存/算力调度而不改变每步数学梯度与数据流消费顺序，直接放行（不进 plan 回报）。
_EXEC_EQUIV_FIELDS = {
    "train.micro_batch_size",
    "train.grad_accum_steps",
    "train.long_ckpt_mode",
    "model.loop_omni.grad_checkpoint",
    "model.loop_omni.ckpt_mode",
    "model.loop_omni_v3.grad_checkpoint",
    "model.loop_omni_v4.grad_checkpoint",
    "model.loop_omni_v4.ckpt_mode",
}
_EXEC_EQUIV_LOCK_FIELDS = (
    "train.batch_tokens",
    "train.rows_per_batch",
    "model.sequence_len",
)
# 「跨卡数批对齐字段」：仅在显式 allow_batch_change=True（如 1–8 卡自由切换续训）且
# model.sequence_len 一致时作为 plan 差异放行；模型/优化器/LR/分词器仍严格拒绝。
_TOPOLOGY_BATCH_FIELDS = {
    "train.batch_tokens",
    "train.rows_per_batch",
    "train.micro_batch_size",
    "train.grad_accum_steps",
    "train.num_steps",
    "train.total_tokens",
}
_MISSING = object()


def _nested_get(d: dict, path: str):
    """按点路径从嵌套字典取值；缺失任一级时返回 _MISSING。"""
    cur = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return _MISSING
        cur = cur[key]
    return cur


def _exec_equiv_locked(saved_cfg: dict, current_cfg: dict) -> bool:
    """校验 train.batch_tokens / train.rows_per_batch / model.sequence_len 三者是否完全一致。"""
    for path in _EXEC_EQUIV_LOCK_FIELDS:
        sv = _nested_get(saved_cfg, path)
        cv = _nested_get(current_cfg, path)
        if sv is _MISSING or cv is _MISSING:
            return False
        if isinstance(sv, bool) or isinstance(cv, bool):
            return False
        if sv != cv:
            return False
    return True


def _diff_field(line: str) -> str:
    """diff 行 → 字段路径（行格式：<路径>: <说明>）。"""
    return line.split(":", 1)[0].strip()


def assert_matches(
    payload: dict,
    *,
    cfg: Config,
    tokenizer,
    allow_batch_change: bool = False,
    model_spec: ModelSpec | None = None,
) -> list[str]:
    """校验检查点与当前配置 / 分词器一致；返回「计划字段差异」列表（可能为空）。

    结构性差异（非计划字段）仍抛 ValueError 并列出差异字段。
    allow_batch_change=True（用于 1–8 卡拓扑切换续训）时，只要 model.sequence_len 一致，
    允许 batch_tokens / rows_per_batch / micro_batch_size / grad_accum_steps / num_steps / total_tokens
    作为 plan 差异放行，其余模型/优化器/LR/分词器差异仍严格拒绝。
    """
    if cfg.model.vocab_size is None:
        raise ValueError("校验前必须先把 tokenizer.vocab_size 注入 cfg.model.vocab_size")
    current_cfg = config_to_dict(cfg)
    specs = get_checkpoint_model_specs(model_spec)
    saved_cfg = _filled_saved_config(
        payload["config"],
        current_cfg=current_cfg,
        model_spec=model_spec,
        model_specs=specs,
    )
    diffs = _diff(saved_cfg, current_cfg)
    saved_tok = payload["tokenizer"]
    if saved_tok["vocab_size"] != tokenizer.vocab_size:
        diffs.append(f"tokenizer.vocab_size: 检查点 {saved_tok['vocab_size']}"
                     f" != 当前 {tokenizer.vocab_size}")
    if saved_tok["fingerprint"] != str(tokenizer.fingerprint):
        diffs.append(f"tokenizer.fingerprint: 检查点 {saved_tok['fingerprint']!r}"
                     f" != 当前 {str(tokenizer.fingerprint)!r}")
    # 监控字段（评估 / 采样参数）差异不影响续训正确性：直接忽略
    ignored = set(_MONITOR_FIELDS)
    exec_equiv_fields = set(_EXEC_EQUIV_FIELDS)
    for spec in specs.values():
        exec_equiv_fields.update(resolve_arch_exec_equiv_fields(spec))
    # 仅当 batch_tokens / rows_per_batch / sequence_len 三者完全一致时，放行执行等价白名单
    seq_same = (
        _nested_get(saved_cfg, "model.sequence_len") != _MISSING
        and _nested_get(saved_cfg, "model.sequence_len") == _nested_get(current_cfg, "model.sequence_len")
    )
    if _exec_equiv_locked(saved_cfg, current_cfg):
        ignored.update(exec_equiv_fields)
    elif allow_batch_change and seq_same:
        ignored.update(exec_equiv_fields - _TOPOLOGY_BATCH_FIELDS)
    diffs = [d for d in diffs if _diff_field(d) not in ignored]
    allowed_plan = set(_PLAN_FIELDS)
    if allow_batch_change and seq_same:
        allowed_plan.update(_TOPOLOGY_BATCH_FIELDS)
    plan = [d for d in diffs if _diff_field(d) in allowed_plan]
    hard = [d for d in diffs if _diff_field(d) not in allowed_plan]
    if hard:
        raise ValueError("检查点与当前配置不一致（不允许续训/检视）：\n  - "
                         + "\n  - ".join(hard))
    return plan


__all__ = [
    "CHECKPOINT_KIND",
    "CHECKPOINT_VERSION",
    "_CONFIG_DEFAULTS",
    "_EXEC_EQUIV_FIELDS",
    "_EXEC_EQUIV_LOCK_FIELDS",
    "_LOOP_OMNI_ADDED_DEFAULTS",
    "_LOOP_OMNI_V4_ADDED_DEFAULTS",
    "_MONITOR_FIELDS",
    "_PLAN_FIELDS",
    "_TOPOLOGY_BATCH_FIELDS",
    "_filled_saved_config",
    "assert_matches",
    "capture_rng",
    "checkpoint_name",
    "get_checkpoint_model_specs",
    "latest_checkpoint",
    "load_checkpoint",
    "register_checkpoint_spec",
    "resolve_arch_checkpoint_defaults",
    "resolve_arch_exec_equiv_fields",
    "restore_rng",
    "save_checkpoint",
    "unregister_checkpoint_spec",
]
