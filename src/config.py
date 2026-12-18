"""配置系统：意图 → 推导 → 快照。

- 意图层：JSON 文件，只写训练要动的量（depth / 序列长度 / 语料 / 训练预算等）。
- 推导层：由意图算出完整配置（宽度、头数、批结构、步数等）。
- 快照层：生效的完整配置由 experiment 模块原样写进 run 目录。

校验失败立即抛 ConfigError 并指明字段路径；不做任何静默兜底。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


DEFAULT_LOOP_OMNI_PARAMS: dict[str, Any] = {
    "prelude_layers": 4,
    "core_layers": 4,
    "coda_layers": 4,
    "loop_steps": 4,
    "loop_train_min": 0,
    "loop_train_max": 0,
    "loop_train_decay": 0.0,
    "mla_every": 4,
    "mla_dc": 128,
    "mla_rope_dim": 32,
    "moe_shared": 1,
    "moe_shared_dim": 256,
    "moe_routed_pc": 6,
    "moe_routed_core": 24,
    "moe_routed_dim": 256,
    "moe_topk": 2,
    "tie_embeddings": True,
    "grad_checkpoint": False,
    "muon_clip_tau": 0.0,
    "router_bias_lr": 0.002,
    "core_lr_scale": 0.5,
    "infi_beta": 0.9,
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


class ConfigError(Exception):
    """配置校验失败。"""


# ---------------------------------------------------------------------------
# 完整配置（推导产物）。
# 类型为 int | None 的字段：n_kv_heads 的 None 表示与查询头数相同（标准多头
# 注意力）；vocab_size 在装配期由分词器注入。
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    depth: int
    sequence_len: int
    aspect_ratio: int
    head_dim: int
    n_kv_heads: int | None
    vocab_size: int | None       # 装配期注入
    n_embd: int                 # 推导：depth * aspect_ratio，向上对齐到 head_dim 的倍数
    n_head: int                 # 推导：n_embd // head_dim
    n_head_kv: int              # 推导：n_kv_heads 或 n_head
    arch: str = "gpt"           # 架构："gpt"（既有基线）| "loop_omni"
    loop_omni: dict | None = None


@dataclass
class DataConfig:
    kind: str                   # 分词器种类："byte" | "bpe"
    corpus: str                 # 原始语料路径（相对项目根或绝对路径）
    val_fraction: float         # 语料尾部划作验证集的比例
    tokenizer_dir: str | None      # kind="bpe" 时的词表目录（相对项目根或绝对）


@dataclass
class TrainConfig:
    total_tokens: int
    batch_tokens: int           # 全局批大小（token 数）
    micro_batch_size: int       # 单次前向的样本行数
    lr: float
    warmup_steps: int
    warmdown_ratio: float
    final_lr_frac: float
    grad_clip: float
    weight_decay: float         # 矩阵参数组的权重衰减
    log_every: int
    seed: int
    compute: str                # 矩阵乘计算精度（"bf16" | "fp8"——fp8 为实验路径）
    # 推导
    num_steps: int              # = total_tokens // batch_tokens
    rows_per_batch: int         # = batch_tokens // sequence_len
    grad_accum_steps: int       # = rows_per_batch // micro_batch_size
    optimizer: str = "adamw"    # 优化器："adamw" | "normuon"


@dataclass
class EvalConfig:
    eval_every: int
    eval_batches: int
    sample_every: int
    sample_prompts: list[str]


@dataclass
class CheckpointConfig:
    save_every: int             # -1 表示不周期性保存（仅结束时保存）


@dataclass
class Config:
    name: str
    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    eval: EvalConfig
    checkpoint: CheckpointConfig


def config_to_dict(cfg: Config) -> dict:
    """转为可 JSON 序列化的字典（供 run 目录写配置快照）。"""
    return asdict(cfg)


# ---------------------------------------------------------------------------
# 校验小工具（内部）
# ---------------------------------------------------------------------------

def _get(d: dict, key: str, typ: type, where: str):
    if key not in d:
        raise ConfigError(f"{where}: 缺少字段 {key}")
    v = d[key]
    if typ is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)      # JSON 的 1 与 1.0 跨语言往返不可区分：接受 int 并统一为 float
    ok = isinstance(v, typ) and not (typ is int and isinstance(v, bool))
    if not ok:
        raise ConfigError(
            f"{where}: 字段 {key} 类型不正确（期望 {typ.__name__}，得到 {type(v).__name__}）"
        )
    return v


def _get_int_or_none(d: dict, key: str, where: str):
    if key not in d:
        raise ConfigError(f"{where}: 缺少字段 {key}")
    v = d[key]
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{where}: 字段 {key} 类型不正确（期望 int 或 null）")
    return v


def _no_extra(d: dict, allowed: set, where: str) -> None:
    extra = set(d) - set(allowed)
    if extra:
        raise ConfigError(f"{where}: 未知字段 {sorted(extra)}")


def _check(cond: bool, msg: str, where: str) -> None:
    if not cond:
        raise ConfigError(f"{where}: {msg}")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> Config:
    """读取意图配置 JSON，校验并推导出完整配置。"""
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"配置文件不存在: {p}")
    try:
        intent = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"配置文件不是合法 JSON: {e}") from e
    if not isinstance(intent, dict):
        raise ConfigError("配置根节点必须是 JSON 对象")
    return derive(intent)


def _derive_loop_omni(raw: object, depth: int, n_embd: int, head_dim: int) -> dict:
    """校验并补全 model.loop_omni 子配置（严格白名单，绝不静默吞掉未知字段）。"""
    if raw is None:
        raw_dict: dict = {}
    elif isinstance(raw, dict):
        raw_dict = raw
    else:
        raise ConfigError("model.loop_omni 必须是 JSON 对象或 null")

    _no_extra(raw_dict, set(DEFAULT_LOOP_OMNI_PARAMS), "model.loop_omni")
    merged = {**DEFAULT_LOOP_OMNI_PARAMS, **raw_dict}

    for k, default in DEFAULT_LOOP_OMNI_PARAMS.items():
        val = merged[k]
        if isinstance(default, bool):
            if not isinstance(val, bool):
                raise ConfigError(f"model.loop_omni: 字段 {k} 类型不正确（期望 bool）")
        elif isinstance(default, int):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ConfigError(f"model.loop_omni: 字段 {k} 类型不正确（期望 int）")
        elif isinstance(default, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ConfigError(f"model.loop_omni: 字段 {k} 类型不正确（期望 float）")
            fval = float(val)
            if not math.isfinite(fval):
                raise ConfigError(f"model.loop_omni: 字段 {k} 必须是有限浮点数")
            merged[k] = fval

    _check(n_embd % 16 == 0, "loop_omni 要求 n_embd 必须是 16 的倍数", "model")
    _check(head_dim % 16 == 0, "loop_omni 要求 head_dim 必须是 16 的倍数", "model")
    _check(merged["prelude_layers"] >= 1, "prelude_layers 必须 >= 1", "model.loop_omni")
    _check(merged["core_layers"] >= 1, "core_layers 必须 >= 1", "model.loop_omni")
    _check(merged["coda_layers"] >= 1, "coda_layers 必须 >= 1", "model.loop_omni")
    _check(
        merged["prelude_layers"] + merged["core_layers"] + merged["coda_layers"] == depth,
        f"prelude_layers + core_layers + coda_layers 必须等于 model.depth ({depth})",
        "model.loop_omni",
    )
    _check(merged["loop_steps"] >= 1, "loop_steps 必须 >= 1", "model.loop_omni")
    _check(merged["loop_train_min"] >= 0, "loop_train_min 必须 >= 0", "model.loop_omni")
    _check(merged["loop_train_max"] >= 0, "loop_train_max 必须 >= 0", "model.loop_omni")
    _check(0.0 <= merged["loop_train_decay"] < 1.0, "loop_train_decay 必须在 [0, 1) 范围内", "model.loop_omni")
    if merged["loop_train_min"] > 0 or merged["loop_train_max"] > 0:
        _check(
            1 <= merged["loop_train_min"] <= merged["loop_steps"] <= merged["loop_train_max"],
            "启用随机循环深度时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max",
            "model.loop_omni",
        )
    if merged["loop_train_decay"] > 0.0:
        _check(
            merged["loop_train_min"] >= 1
            and merged["loop_train_min"] <= merged["loop_steps"] <= merged["loop_train_max"]
            and merged["loop_train_max"] > merged["loop_train_min"],
            "启用几何衰减分布 (loop_train_decay > 0) 时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max 且 loop_train_max > loop_train_min",
            "model.loop_omni",
        )
    _check(merged["mla_every"] >= 1, "mla_every 必须 >= 1", "model.loop_omni")
    _check(merged["mla_dc"] >= 16 and merged["mla_dc"] % 16 == 0, "mla_dc 必须是 >=16 的 16 倍数", "model.loop_omni")
    _check(merged["mla_rope_dim"] >= 0 and merged["mla_rope_dim"] % 16 == 0, "mla_rope_dim 必须是 >=0 的 16 倍数", "model.loop_omni")
    _check(merged["moe_shared"] >= 0, "moe_shared 必须 >= 0", "model.loop_omni")
    _check(merged["moe_shared_dim"] >= 16 and merged["moe_shared_dim"] % 16 == 0, "moe_shared_dim 必须是 >=16 的 16 倍数", "model.loop_omni")
    _check(merged["moe_routed_dim"] >= 16 and merged["moe_routed_dim"] % 16 == 0, "moe_routed_dim 必须是 >=16 的 16 倍数", "model.loop_omni")
    _check(merged["moe_topk"] >= 1, "moe_topk 必须 >= 1", "model.loop_omni")
    _check(merged["moe_routed_pc"] >= merged["moe_topk"], "moe_routed_pc 不能小于 moe_topk", "model.loop_omni")
    _check(merged["moe_routed_core"] >= merged["moe_topk"], "moe_routed_core 不能小于 moe_topk", "model.loop_omni")
    _check(merged["muon_clip_tau"] >= 0.0, "muon_clip_tau 必须 >= 0", "model.loop_omni")
    _check(merged["router_bias_lr"] >= 0.0, "router_bias_lr 必须 >= 0", "model.loop_omni")
    _check(0.0 < merged["core_lr_scale"] <= 2.0, "core_lr_scale 必须在 (0, 2] 范围内", "model.loop_omni")
    _check(0.0 < merged["infi_beta"] <= 1.0, "infi_beta 必须在 (0, 1] 范围内", "model.loop_omni")
    _check(merged["loop_train_peak"] >= 0, "loop_train_peak 必须 >= 0", "model.loop_omni")
    if merged["loop_train_peak"] > 0:
        _check(
            merged["loop_train_decay"] > 0.0
            and merged["loop_train_min"] <= merged["loop_train_peak"] <= merged["loop_train_max"],
            "启用对称峰值采样 (loop_train_peak > 0) 时必须启用 loop_train_decay > 0 且满足 loop_train_min <= loop_train_peak <= loop_train_max",
            "model.loop_omni",
        )
    _check(0.0 <= merged["anchor_orth_decay"] < 1.0, "anchor_orth_decay 必须在 [0, 1) 范围内", "model.loop_omni")
    _check(
        merged["moe_core_shared_dim"] == 0 or (merged["moe_core_shared_dim"] >= 16 and merged["moe_core_shared_dim"] % 16 == 0),
        "moe_core_shared_dim 必须为 0 或 >=16 的 16 倍数",
        "model.loop_omni",
    )
    _check(
        merged["moe_core_routed_dim"] == 0 or (merged["moe_core_routed_dim"] >= 16 and merged["moe_core_routed_dim"] % 16 == 0),
        "moe_core_routed_dim 必须为 0 或 >=16 的 16 倍数",
        "model.loop_omni",
    )
    _check(merged["pkm_grid"] >= 0, "pkm_grid 必须 >= 0", "model.loop_omni")
    _check(merged["pkm_val_dim"] >= 16 and merged["pkm_val_dim"] % 16 == 0, "pkm_val_dim 必须是 >=16 的 16 倍数", "model.loop_omni")
    _check(merged["pkm_topk"] >= 2 and merged["pkm_topk"] % 2 == 0, "pkm_topk 必须是 >=2 的偶数", "model.loop_omni")
    _check(merged["pkm_bias_lr"] >= 0.0, "pkm_bias_lr 必须 >= 0", "model.loop_omni")
    if merged["pkm_grid"] > 0:
        _check(merged["pkm_grid"] >= 8, "启用 DynPKM 时 pkm_grid 必须 >= 8", "model.loop_omni")
        _check(
            merged["pkm_topk"] <= 2 * merged["pkm_grid"] * merged["pkm_grid"],
            "pkm_topk 不能超过 2 * pkm_grid^2",
            "model.loop_omni",
        )
    return merged


def derive(intent: dict) -> Config:
    """校验意图并推导完整配置。"""
    _no_extra(intent, {"name", "model", "data", "train", "eval", "checkpoint"}, "根")
    name = _get(intent, "name", str, "根")

    # ---- 模型段 ----
    m = _get(intent, "model", dict, "根")
    _no_extra(m, {"depth", "sequence_len", "aspect_ratio", "head_dim", "n_kv_heads", "arch", "loop_omni"}, "model")
    depth = _get(m, "depth", int, "model")
    sequence_len = _get(m, "sequence_len", int, "model")
    aspect_ratio = _get(m, "aspect_ratio", int, "model")
    head_dim = _get(m, "head_dim", int, "model")
    n_kv_heads = _get_int_or_none(m, "n_kv_heads", "model")
    arch = m.get("arch", "gpt")
    if not isinstance(arch, str):
        raise ConfigError(f"model: 字段 arch 类型不正确（期望 str，得到 {type(arch).__name__}）")
    _check(arch in {"gpt", "loop_omni"}, f"arch 仅支持 gpt 或 loop_omni，得到 {arch}", "model")
    _check(depth >= 1, "depth 必须 >= 1", "model")
    _check(sequence_len >= 2, "sequence_len 必须 >= 2", "model")
    _check(aspect_ratio >= 1, "aspect_ratio 必须 >= 1", "model")
    _check(head_dim % 8 == 0, "head_dim 必须是 8 的倍数", "model")
    base_dim = depth * aspect_ratio
    n_embd = ((base_dim + head_dim - 1) // head_dim) * head_dim
    n_head = n_embd // head_dim
    if n_kv_heads is None:
        n_head_kv = n_head
    else:
        _check(1 <= n_kv_heads <= n_head, f"n_kv_heads 必须在 [1, {n_head}] 范围内", "model")
        _check(n_head % n_kv_heads == 0, "n_head 必须是 n_kv_heads 的整数倍", "model")
        n_head_kv = n_kv_heads

    if arch == "gpt":
        _check(m.get("loop_omni") is None, "arch=gpt 时不接受 loop_omni 子配置", "model")
        loop_omni = None
    else:
        loop_omni = _derive_loop_omni(m.get("loop_omni"), depth, n_embd, head_dim)

    # ---- 数据段 ----
    d = _get(intent, "data", dict, "根")
    _no_extra(d, {"kind", "corpus", "val_fraction", "tokenizer_dir"}, "data")
    kind = _get(d, "kind", str, "data")
    _check(kind in {"byte", "bpe"}, f"data.kind 仅支持 byte 或 bpe，得到 {kind}", "data")
    corpus = _get(d, "corpus", str, "data")
    val_fraction = _get(d, "val_fraction", float, "data")
    _check(0.0 < val_fraction < 1.0, "val_fraction 必须在 (0, 1) 范围内", "data")
    tokenizer_dir = d.get("tokenizer_dir")
    if tokenizer_dir is not None and not isinstance(tokenizer_dir, str):
        raise ConfigError("data: 字段 tokenizer_dir 类型不正确（期望 str 或 null）")
    if kind == "bpe":
        _check(bool(tokenizer_dir), "kind=bpe 时必须提供 tokenizer_dir", "data")
    else:
        _check(tokenizer_dir is None, "kind=byte 时不接受 tokenizer_dir", "data")

    # ---- 训练段 ----
    t = _get(intent, "train", dict, "根")
    _no_extra(t, {"total_tokens", "batch_tokens", "micro_batch_size", "lr",
                  "warmup_steps", "warmdown_ratio", "final_lr_frac",
                  "grad_clip", "weight_decay", "log_every", "seed", "compute",
                  "optimizer"}, "train")
    total_tokens = _get(t, "total_tokens", int, "train")
    batch_tokens = _get(t, "batch_tokens", int, "train")
    micro_batch_size = _get(t, "micro_batch_size", int, "train")
    lr = _get(t, "lr", float, "train")
    warmup_steps = _get(t, "warmup_steps", int, "train")
    warmdown_ratio = _get(t, "warmdown_ratio", float, "train")
    final_lr_frac = _get(t, "final_lr_frac", float, "train")
    grad_clip = _get(t, "grad_clip", float, "train")
    weight_decay = _get(t, "weight_decay", float, "train")
    log_every = _get(t, "log_every", int, "train")
    seed = _get(t, "seed", int, "train")
    # compute 为后期新增字段：缺失（旧版本文档）按 bf16 解释——当时不存在 FP8 路径，
    # 语义确定；值非法仍报错（不静默兜底）。
    compute = t.get("compute", "bf16")
    if not isinstance(compute, str):
        raise ConfigError(f"train: 字段 compute 类型不正确（期望 str，得到 {type(compute).__name__}）")
    _check(compute in {"bf16", "fp8"},
           f"compute 仅支持 bf16 或 fp8，得到 {compute}", "train")
    optimizer = t.get("optimizer", "adamw")
    if not isinstance(optimizer, str):
        raise ConfigError(f"train: 字段 optimizer 类型不正确（期望 str，得到 {type(optimizer).__name__}）")
    _check(optimizer in {"adamw", "normuon"},
           f"optimizer 仅支持 adamw 或 normuon，得到 {optimizer}", "train")
    _check(lr > 0.0, "lr 必须 > 0", "train")
    _check(0.0 < warmdown_ratio <= 1.0, "warmdown_ratio 必须在 (0, 1] 范围内", "train")
    _check(0.0 < final_lr_frac <= 1.0, "final_lr_frac 必须在 (0, 1] 范围内", "train")
    _check(grad_clip > 0.0, "grad_clip 必须 > 0", "train")
    _check(weight_decay >= 0.0, "weight_decay 必须 >= 0", "train")
    _check(log_every >= 1, "log_every 必须 >= 1", "train")
    _check(warmup_steps >= 0, "warmup_steps 必须 >= 0", "train")
    _check(batch_tokens % sequence_len == 0, "batch_tokens 必须是 sequence_len 的整数倍", "train")
    _check(total_tokens % batch_tokens == 0, "total_tokens 必须是 batch_tokens 的整数倍", "train")
    rows_per_batch = batch_tokens // sequence_len
    _check(rows_per_batch % micro_batch_size == 0,
           "batch_tokens / sequence_len 必须是 micro_batch_size 的整数倍", "train")
    num_steps = total_tokens // batch_tokens
    grad_accum_steps = rows_per_batch // micro_batch_size

    # ---- 评估段 ----
    e = _get(intent, "eval", dict, "根")
    _no_extra(e, {"eval_every", "eval_batches", "sample_every", "sample_prompts"}, "eval")
    eval_every = _get(e, "eval_every", int, "eval")
    eval_batches = _get(e, "eval_batches", int, "eval")
    sample_every = _get(e, "sample_every", int, "eval")
    sample_prompts = _get(e, "sample_prompts", list, "eval")
    _check(eval_every >= 1, "eval_every 必须 >= 1", "eval")
    _check(eval_batches >= 1, "eval_batches 必须 >= 1", "eval")
    _check(sample_every >= -1, "sample_every 必须 >= -1（-1 表示不采样）", "eval")
    _check(len(sample_prompts) >= 1, "sample_prompts 不能为空", "eval")
    for i, p in enumerate(sample_prompts):
        if not isinstance(p, str):
            raise ConfigError(f"eval: sample_prompts[{i}] 必须是字符串")

    # ---- 检查点段 ----
    c = _get(intent, "checkpoint", dict, "根")
    _no_extra(c, {"save_every"}, "checkpoint")
    save_every = _get(c, "save_every", int, "checkpoint")
    _check(save_every >= -1, "save_every 必须 >= -1（-1 表示只存最后）", "checkpoint")

    return Config(
        name=name,
        model=ModelConfig(
            depth=depth, sequence_len=sequence_len, aspect_ratio=aspect_ratio,
            head_dim=head_dim, n_kv_heads=n_kv_heads, vocab_size=None,
            n_embd=n_embd, n_head=n_head, n_head_kv=n_head_kv,
            arch=arch, loop_omni=loop_omni,
        ),
        data=DataConfig(kind=kind, corpus=corpus, val_fraction=val_fraction,
                        tokenizer_dir=tokenizer_dir),
        train=TrainConfig(
            total_tokens=total_tokens, batch_tokens=batch_tokens,
            micro_batch_size=micro_batch_size, lr=lr, warmup_steps=warmup_steps,
            warmdown_ratio=warmdown_ratio, final_lr_frac=final_lr_frac,
            grad_clip=grad_clip, weight_decay=weight_decay, log_every=log_every,
            seed=seed, compute=compute, num_steps=num_steps,
            rows_per_batch=rows_per_batch, grad_accum_steps=grad_accum_steps,
            optimizer=optimizer,
        ),
        eval=EvalConfig(
            eval_every=eval_every, eval_batches=eval_batches,
            sample_every=sample_every, sample_prompts=sample_prompts,
        ),
        checkpoint=CheckpointConfig(save_every=save_every),
    )
