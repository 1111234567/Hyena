"""配置系统：意图 → 推导 → 快照。

- 意图层：JSON 文件，只写训练要动的量（depth / 序列长度 / 语料 / 训练预算等）。
- 推导层：由意图算出完整配置（宽度、头数、批结构、步数等）。
- 快照层：生效的完整配置由 experiment 模块原样写进 run 目录。

校验失败立即抛 ConfigError 并指明字段路径；不做任何静默兜底。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
import importlib
import json
import math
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


DEFAULT_LOOP_OMNI_V3_PARAMS: dict[str, Any] = {
    "prelude_layers": 2,
    "core_layers": 4,
    "coda_layers": 2,
    "loop_steps": 4,
    "loop_train_min": 1,
    "loop_train_max": 8,
    "loop_train_peak": 4,
    "loop_train_decay": 0.72,
    "anchor_orth_decay": 0.55,
    "infi_unit_d1": True,
    "infi_beta": 0.88,
    "kda_rank": 128,
    "l1_window": 4096,
    "d_raw": 128,
    "m_max": 64,
    "raw_top_slots": 4,
    "max_raw_tokens": 64,
    "raw_group_size": 16,
    "raw_lambda_route": 0.1,
    "moe_shared": 1,
    "moe_shared_dim": 512,
    "moe_routed_pc": 8,
    "moe_routed_dim": 384,
    "moe_pc_topk": 2,
    "moe_core_shared_dim": 1536,
    "moe_routed_core": 64,
    "moe_core_routed_dim": 256,
    "moe_core_topk": 4,
    "moe_core_unnorm_gate": True,
    "pkm_grid": 192,
    "pkm_key_dim": 64,
    "pkm_val_dim": 512,
    "pkm_topk": 8,
    "pkm_bias_lr": 0.005,
    "tie_embeddings": True,
    "grad_checkpoint": False,
    "router_bias_lr": 0.002,
    "core_lr_scale": 0.5,
    "enable_slot_compression": True,
    "enable_core_skip": True,
    "enable_raw_expand": True,
    "enable_multimodal": True,
    "loop_max_steps": 8,
    "loop_target_depth": 2.5,
    "loop_warmup_depth": 4.0,
    "loop_warmup_steps": 1000,
    "loop_min_mod_depth": 0.15,
    "loop_explore_prob": 0.05,
    "loop_dual_lr": 0.08,
    "slot_target_rate": 0.125,
    "slot_warmup_rate": 0.35,
    "slot_warmup_steps": 1000,
    "slot_rand_open_prob": 0.02,
    "slot_min_head_rate": 0.02,
    "slot_dual_lr": 0.08,
    "slot_s_cap_ratio": 4.0,
    "raw_drop_prob": 0.15,
    "fp8_core_moe_and_head": False,
}


DEFAULT_LOOP_OMNI_V4_PARAMS: dict[str, Any] = {
    "prelude_layers": 3,
    "core_layers": 4,
    "coda_layers": 1,
    "loop_steps": 4,
    "anchor_orth_decay": 0.0,
    "kda_rank": 128,
    "d_raw": 128,
    "m_max": 1_000_000,
    "raw_local_window": 32,
    "raw_top_slots": 4,
    "max_raw_tokens": 96,
    "raw_group_size": 10,
    "raw_lambda_route": 0.1,
    "l2_page_size": 16,
    "l2_top_pages": 16,
    "enable_adaptive_l2_pages": True,
    "l2_page_min_slots": 4,
    "l2_page_max_slots": 32,
    "page_target_rate": 0.0625,
    "page_warmup_rate": 0.15,
    "page_warmup_steps": 1000,
    "page_rand_open_prob": 0.005,
    "page_dual_lr": 0.03,
    "page_kp": 1.0,
    "page_gate_bias_init": -0.15,
    "moe_shared": 1,
    "moe_shared_dim": 512,
    "moe_routed_pc": 8,
    "moe_routed_dim": 384,
    "moe_pc_topk": 2,
    "moe_core_shared_dim": 1536,
    "moe_routed_core": 64,
    "moe_core_routed_dim": 256,
    "moe_core_topk": 4,
    "moe_core_unnorm_gate": True,
    "pkm_grid": 192,
    "pkm_key_dim": 64,
    "pkm_val_dim": 512,
    "pkm_topk": 8,
    "pkm_bias_lr": 0.005,
    "vision_rope_base": 100.0,
    "sleep_layers": 2,
    "sleep_mlp_mult": 2,
    "sleep_rope_base": 10000.0,
    "sleep_beta": 0.2,
    "sleep_max_steps": 16,
    "sleep_alpha_max": 20.0,
    "sleep_anchor_weight": 0.7,
    "sleep_ce_chunk": 512,
    "sleep_jvp_eps": 1e-3,
    "tie_embeddings": True,
    "grad_checkpoint": False,
    "ckpt_mode": "none",
    "router_bias_lr": 0.002,
    "core_lr_scale": 0.5,
    "enable_slot_compression": True,
    "enable_core_skip": True,
    "enable_raw_expand": True,
    "enable_l2_fetch_gate": True,
    "enable_multimodal": True,
    "enable_sleep": False,
    "loop_max_steps": 8,
    "loop_target_depth": 2.5,
    "loop_warmup_depth": 4.0,
    "loop_warmup_steps": 1000,
    "loop_explore_prob": 0.05,
    "loop_dual_lr": 0.03,
    "loop_kp": 1.0,
    "slot_target_rate": 0.125,
    "slot_warmup_rate": 0.35,
    "slot_warmup_steps": 1000,
    "slot_rand_open_prob": 0.02,
    "slot_dual_lr": 0.03,
    "slot_kp": 1.0,
    "slot_s_cap_ratio": 4.0,
    "bw_target_rate": 0.15,
    "bw_warmup_rate": 0.35,
    "bw_warmup_steps": 1000,
    "bw_explore_prob": 0.05,
    "bw_dual_lr": 0.03,
    "bw_kp": 1.0,
    "raw_drop_prob": 0.15,
    "fp8_core_moe_and_head": False,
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
    arch: str = "gpt"           # 架构："gpt" | "loop_omni" | "loop_omni_v3" | "loop_omni_v4" | MODEL_REGISTRY 动态注册架构
    loop_omni: dict | None = None
    loop_omni_v3: dict | None = None
    loop_omni_v4: dict | None = None

    def get_arch_config(self, section: str | None = None) -> dict[str, Any] | None:
        """读取当前架构对应的子配置字典（兼容既有 v2/v3/v4 与动态注册架构）。"""
        key = section if section is not None else self.arch
        val = self.__dict__.get(key)
        return val if isinstance(val, dict) else None

    def dynamic_arch_configs(self) -> dict[str, dict[str, Any]]:
        """返回动态注册架构附加在实例上的子配置字典映射（既有内置架构恒为空字典）。"""
        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in _MODEL_BUILTIN_FIELDS and not k.startswith("_") and isinstance(v, dict)
        }


_MODEL_BUILTIN_FIELDS: frozenset[str] = frozenset({
    "depth",
    "sequence_len",
    "aspect_ratio",
    "head_dim",
    "n_kv_heads",
    "vocab_size",
    "n_embd",
    "n_head",
    "n_head_kv",
    "arch",
    "loop_omni",
    "loop_omni_v3",
    "loop_omni_v4",
})


@dataclass
class DataConfig:
    kind: str                   # 分词器种类："byte" | "bpe" | "mm_v3"
    corpus: str                 # 原始语料路径（相对项目根或绝对路径）
    val_fraction: float         # 语料尾部划作验证集的比例
    tokenizer_dir: str | None      # kind="bpe"/"mm_v3" 时的词表目录（相对项目根或绝对）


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
    lr_schedule: str = "linear" # 学习率调度："linear" | "cosine" | "wsd"
    wsd_decay_steps: int | None = None
    wsd_decay_ratio: float | None = None
    wsd_stable_ratio: float | None = None
    pareto_beta_prob: float = 0.20
    pareto_beta_min: float = 0.2
    pareto_beta_max: float = 2.0
    ddp_bf16_compress: bool = False
    init_vocab_stat_prior: bool = False
    init_copy_prior: bool = False
    multi_lane_batch: bool = False
    kda_carry: bool = False
    long_books_dir: str = ""
    long_seq_len: int = 0
    long_book_ratio: float = 0.0
    long_ckpt_mode: str = "all"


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
    """转为可 JSON 序列化的字典（供 run 目录写配置快照）。

    对既有内置架构（gpt / loop_omni / loop_omni_v3 / loop_omni_v4），输出与
    ``ModelConfig.__dict__`` 均与历史版本 100% 逐键一致；对通过 ``MODEL_REGISTRY`` 动态
    注册的新架构（如 ``loop_omni_v5``），自动将附加在 ``cfg.model`` 上的架构子配置同步
    序列化至 ``model.<section>``。
    """
    out = asdict(cfg)
    model_dict = out.get("model")
    if isinstance(model_dict, dict):
        for sec_key, sec_val in cfg.model.dynamic_arch_configs().items():
            if sec_key not in model_dict:
                model_dict[sec_key] = copy.deepcopy(sec_val)
    return out


_BUILTIN_ARCHS: frozenset[str] = frozenset({
    "gpt",
    "loop_omni",
    "loop_omni_v3",
    "loop_omni_v4",
})


def _lookup_dynamic_model_spec(arch: str) -> Any | None:
    """惰性查询 ``src.loop_omni.models.MODEL_REGISTRY``（零 ``torch`` 导入开销）。"""
    try:
        models_mod = importlib.import_module("src.loop_omni.models")
    except ImportError:
        return None
    registry = getattr(models_mod, "MODEL_REGISTRY", None)
    if not isinstance(registry, dict):
        return None
    if arch in registry:
        return registry[arch]
    low = arch.lower()
    if low in registry:
        return registry[low]
    return None


def _derive_dynamic_arch_section(
    spec: Any,
    raw: object,
    *,
    section: str,
    depth: int,
    sequence_len: int,
    aspect_ratio: int,
    n_embd: int,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    model_intent: dict[str, Any],
) -> dict[str, Any]:
    """基于 ``ModelSpec.default_params`` 与 ``ModelSpec.derive_config_fn`` 推导动态架构子配置。"""
    where = f"model.{section}"
    if raw is None:
        raw_dict: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_dict = dict(raw)
    else:
        raise ConfigError(f"{where} 必须是 JSON 对象或 null")

    defaults_map = getattr(spec, "default_params", None) or {}
    defaults = {
        k: (list(v) if isinstance(v, list) else (dict(v) if isinstance(v, dict) else v))
        for k, v in defaults_map.items()
    }

    derive_fn = getattr(spec, "derive_config_fn", None)
    if callable(derive_fn):
        from src.loop_omni.spec import call_with_supported_kwargs
        try:
            derived = call_with_supported_kwargs(
                derive_fn,
                raw=raw_dict,
                raw_dict=raw_dict,
                defaults=defaults,
                depth=depth,
                sequence_len=sequence_len,
                aspect_ratio=aspect_ratio,
                n_embd=n_embd,
                n_head=n_head,
                n_head_kv=n_head_kv,
                head_dim=head_dim,
                model_intent=model_intent,
                spec=spec,
            )
        except ConfigError:
            raise
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from exc
        if not isinstance(derived, dict):
            raise ConfigError(f"{where}: derive_config_fn 必须返回 dict，得到 {type(derived).__name__}")
        return derived

    if defaults:
        _no_extra(raw_dict, set(defaults), where)
        merged = {**defaults, **raw_dict}
        for k, default in defaults.items():
            val = merged[k]
            if isinstance(default, bool):
                if not isinstance(val, bool):
                    raise ConfigError(f"{where}: 字段 {k} 类型不正确（期望 bool）")
            elif isinstance(default, int):
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ConfigError(f"{where}: 字段 {k} 类型不正确（期望 int）")
            elif isinstance(default, float):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ConfigError(f"{where}: 字段 {k} 类型不正确（期望 float）")
                fval = float(val)
                if not math.isfinite(fval):
                    raise ConfigError(f"{where}: 字段 {k} 必须是有限浮点数")
                merged[k] = fval
            elif isinstance(default, str):
                if not isinstance(val, str):
                    raise ConfigError(f"{where}: 字段 {k} 类型不正确（期望 str）")
            elif isinstance(default, list):
                if not isinstance(val, list):
                    raise ConfigError(f"{where}: 字段 {k} 类型不正确（期望 list）")
        return merged

    return raw_dict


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


def _derive_loop_omni_v3(raw: object, depth: int, n_embd: int, head_dim: int) -> dict:
    """校验并补全 model.loop_omni_v3 子配置（严格白名单，绝不静默吞掉未知字段）。"""
    if raw is None:
        raw_dict: dict = {}
    elif isinstance(raw, dict):
        raw_dict = raw
    else:
        raise ConfigError("model.loop_omni_v3 必须是 JSON 对象或 null")

    _no_extra(raw_dict, set(DEFAULT_LOOP_OMNI_V3_PARAMS), "model.loop_omni_v3")
    merged = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V3_PARAMS.items()
    }
    merged.update(raw_dict)

    for k, default in DEFAULT_LOOP_OMNI_V3_PARAMS.items():
        val = merged[k]
        if isinstance(default, bool):
            if not isinstance(val, bool):
                raise ConfigError(f"model.loop_omni_v3: 字段 {k} 类型不正确（期望 bool）")
        elif isinstance(default, int):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ConfigError(f"model.loop_omni_v3: 字段 {k} 类型不正确（期望 int）")
        elif isinstance(default, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ConfigError(f"model.loop_omni_v3: 字段 {k} 类型不正确（期望 float）")
            fval = float(val)
            if not math.isfinite(fval):
                raise ConfigError(f"model.loop_omni_v3: 字段 {k} 必须是有限浮点数")
            merged[k] = fval
        elif isinstance(default, list):
            if not isinstance(val, list) or len(val) != len(default):
                raise ConfigError(f"model.loop_omni_v3: 字段 {k} 必须是长度为 {len(default)} 的列表")
            parsed: list[float] = []
            for item in val:
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise ConfigError(f"model.loop_omni_v3: 字段 {k} 元素必须是浮点数")
                fitem = float(item)
                if not math.isfinite(fitem):
                    raise ConfigError(f"model.loop_omni_v3: 字段 {k} 元素必须是有限浮点数")
                parsed.append(fitem)
            merged[k] = parsed

    _check(n_embd % 16 == 0, "loop_omni_v3 要求 n_embd 必须是 16 的倍数", "model")
    _check(head_dim % 16 == 0, "loop_omni_v3 要求 head_dim 必须是 16 的倍数", "model")
    _check(merged["prelude_layers"] >= 2, "prelude_layers 必须 >= 2", "model.loop_omni_v3")
    _check(merged["core_layers"] >= 2, "core_layers 必须 >= 2", "model.loop_omni_v3")
    _check(merged["coda_layers"] >= 2, "coda_layers 必须 >= 2", "model.loop_omni_v3")
    _check(
        merged["prelude_layers"] + merged["core_layers"] + merged["coda_layers"] == depth,
        f"prelude_layers + core_layers + coda_layers 必须等于 model.depth ({depth})",
        "model.loop_omni_v3",
    )
    _check(merged["loop_steps"] >= 1, "loop_steps 必须 >= 1", "model.loop_omni_v3")
    _check(merged["loop_train_min"] >= 0, "loop_train_min 必须 >= 0", "model.loop_omni_v3")
    _check(merged["loop_train_max"] >= 0, "loop_train_max 必须 >= 0", "model.loop_omni_v3")
    _check(0.0 <= merged["loop_train_decay"] < 1.0, "loop_train_decay 必须在 [0, 1) 范围内", "model.loop_omni_v3")
    if merged["loop_train_min"] > 0 or merged["loop_train_max"] > 0:
        _check(
            1 <= merged["loop_train_min"] <= merged["loop_steps"] <= merged["loop_train_max"],
            "启用随机循环深度时必须满足 1 <= loop_train_min <= loop_steps <= loop_train_max",
            "model.loop_omni_v3",
        )
    if merged["loop_train_peak"] > 0:
        _check(
            merged["loop_train_decay"] > 0.0
            and merged["loop_train_min"] <= merged["loop_train_peak"] <= merged["loop_train_max"],
            "启用对称峰值采样时必须满足 loop_train_decay > 0 且 min <= peak <= max",
            "model.loop_omni_v3",
        )
    _check(0.0 <= merged["anchor_orth_decay"] < 1.0, "anchor_orth_decay 必须在 [0, 1) 范围内", "model.loop_omni_v3")
    _check(0.0 < merged["infi_beta"] <= 1.0, "infi_beta 必须在 (0, 1] 范围内", "model.loop_omni_v3")
    _check(merged["kda_rank"] >= 16 and merged["kda_rank"] % 16 == 0, "kda_rank 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["l1_window"] >= 1, "l1_window 必须 >= 1", "model.loop_omni_v3")
    _check(merged["d_raw"] >= 16 and merged["d_raw"] % 16 == 0, "d_raw 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["m_max"] >= 1, "m_max 必须 >= 1", "model.loop_omni_v3")
    _check(merged["raw_top_slots"] >= 1, "raw_top_slots 必须 >= 1", "model.loop_omni_v3")
    _check(merged["max_raw_tokens"] >= 1, "max_raw_tokens 必须 >= 1", "model.loop_omni_v3")
    _check(merged["raw_group_size"] >= 1, "raw_group_size 必须 >= 1", "model.loop_omni_v3")
    _check(merged["raw_lambda_route"] >= 0.0, "raw_lambda_route 必须 >= 0", "model.loop_omni_v3")
    _check(merged["moe_shared"] >= 0, "moe_shared 必须 >= 0", "model.loop_omni_v3")
    _check(merged["moe_shared_dim"] >= 16 and merged["moe_shared_dim"] % 16 == 0, "moe_shared_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["moe_routed_dim"] >= 16 and merged["moe_routed_dim"] % 16 == 0, "moe_routed_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["moe_pc_topk"] >= 1 and merged["moe_routed_pc"] >= merged["moe_pc_topk"], "moe_routed_pc 不能小于 moe_pc_topk", "model.loop_omni_v3")
    _check(merged["moe_core_shared_dim"] >= 16 and merged["moe_core_shared_dim"] % 16 == 0, "moe_core_shared_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["moe_core_routed_dim"] >= 16 and merged["moe_core_routed_dim"] % 16 == 0, "moe_core_routed_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["moe_core_topk"] >= 1 and merged["moe_routed_core"] >= merged["moe_core_topk"], "moe_routed_core 不能小于 moe_core_topk", "model.loop_omni_v3")
    _check(merged["pkm_grid"] >= 0, "pkm_grid 必须 >= 0", "model.loop_omni_v3")
    _check(merged["pkm_key_dim"] >= 16 and merged["pkm_key_dim"] % 16 == 0, "pkm_key_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["pkm_val_dim"] >= 16 and merged["pkm_val_dim"] % 16 == 0, "pkm_val_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v3")
    _check(merged["pkm_topk"] >= 2 and merged["pkm_topk"] % 2 == 0, "pkm_topk 必须是 >=2 的偶数", "model.loop_omni_v3")
    if merged["pkm_grid"] > 0:
        _check(merged["pkm_grid"] >= 8 and merged["pkm_topk"] <= 2 * merged["pkm_grid"] * merged["pkm_grid"], "pkm_grid 与 pkm_topk 不合法", "model.loop_omni_v3")
    _check(merged["pkm_bias_lr"] >= 0.0 and merged["router_bias_lr"] >= 0.0, "bias_lr 必须 >= 0", "model.loop_omni_v3")
    _check(0.0 < merged["core_lr_scale"] <= 2.0, "core_lr_scale 必须在 (0, 2] 范围内", "model.loop_omni_v3")
    _check(merged["loop_max_steps"] >= 1, "loop_max_steps 必须 >= 1", "model.loop_omni_v3")
    _check(0.0 < merged["loop_target_depth"] <= merged["loop_max_steps"], "loop_target_depth 必须在 (0, loop_max_steps] 范围内", "model.loop_omni_v3")
    _check(0.0 < merged["loop_warmup_depth"] <= merged["loop_max_steps"], "loop_warmup_depth 必须在 (0, loop_max_steps] 范围内", "model.loop_omni_v3")
    _check(merged["loop_warmup_steps"] >= 0, "loop_warmup_steps 必须 >= 0", "model.loop_omni_v3")
    _check(0.0 <= merged["loop_min_mod_depth"] <= merged["loop_target_depth"], "loop_min_mod_depth 必须在 [0, loop_target_depth] 范围内", "model.loop_omni_v3")
    _check(0.0 <= merged["loop_explore_prob"] <= 1.0 and merged["loop_dual_lr"] >= 0.0, "loop_explore_prob / loop_dual_lr 非法", "model.loop_omni_v3")
    _check(0.0 < merged["slot_target_rate"] <= 1.0 and 0.0 < merged["slot_warmup_rate"] <= 1.0, "slot_target_rate / slot_warmup_rate 必须在 (0, 1] 范围内", "model.loop_omni_v3")
    _check(merged["slot_warmup_steps"] >= 0 and merged["slot_dual_lr"] >= 0.0, "slot_warmup_steps / slot_dual_lr 非法", "model.loop_omni_v3")
    _check(0.0 <= merged["slot_rand_open_prob"] <= 1.0 and 0.0 <= merged["slot_min_head_rate"] <= 1.0, "slot_rand_open_prob / slot_min_head_rate 非法", "model.loop_omni_v3")
    _check(merged["slot_s_cap_ratio"] >= 1.0, "slot_s_cap_ratio 必须 >= 1.0", "model.loop_omni_v3")
    _check(0.0 <= merged["raw_drop_prob"] < 1.0, "raw_drop_prob 必须在 [0, 1) 范围内", "model.loop_omni_v3")
    return merged


def _derive_loop_omni_v4(raw: object, depth: int, n_embd: int, head_dim: int) -> dict:
    """校验并补全 model.loop_omni_v4 子配置（严格白名单，绝不静默吞掉未知字段）。"""
    if raw is None:
        raw_dict: dict = {}
    elif isinstance(raw, dict):
        raw_dict = raw
    else:
        raise ConfigError("model.loop_omni_v4 必须是 JSON 对象或 null")

    _no_extra(raw_dict, set(DEFAULT_LOOP_OMNI_V4_PARAMS), "model.loop_omni_v4")
    merged = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V4_PARAMS.items()
    }
    merged.update(raw_dict)

    for k, default in DEFAULT_LOOP_OMNI_V4_PARAMS.items():
        val = merged[k]
        if isinstance(default, bool):
            if not isinstance(val, bool):
                raise ConfigError(f"model.loop_omni_v4: 字段 {k} 类型不正确（期望 bool）")
        elif isinstance(default, int):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ConfigError(f"model.loop_omni_v4: 字段 {k} 类型不正确（期望 int）")
        elif isinstance(default, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ConfigError(f"model.loop_omni_v4: 字段 {k} 类型不正确（期望 float）")
            fval = float(val)
            if not math.isfinite(fval):
                raise ConfigError(f"model.loop_omni_v4: 字段 {k} 必须是有限浮点数")
            merged[k] = fval
        elif isinstance(default, str):
            if not isinstance(val, str):
                raise ConfigError(f"model.loop_omni_v4: 字段 {k} 类型不正确（期望 str）")

    _check(n_embd % 16 == 0, "loop_omni_v4 要求 n_embd 必须是 16 的倍数", "model")
    _check(head_dim % 16 == 0, "loop_omni_v4 要求 head_dim 必须是 16 的倍数", "model")
    _check(merged["prelude_layers"] >= 2, "prelude_layers 必须 >= 2", "model.loop_omni_v4")
    _check(merged["core_layers"] >= 2, "core_layers 必须 >= 2", "model.loop_omni_v4")
    _check(merged["coda_layers"] >= 1, "coda_layers 必须 >= 1", "model.loop_omni_v4")
    _check(
        merged["prelude_layers"] + merged["core_layers"] + merged["coda_layers"] == depth,
        f"prelude_layers + core_layers + coda_layers 必须等于 model.depth ({depth})",
        "model.loop_omni_v4",
    )
    _check(merged["loop_steps"] >= 1, "loop_steps 必须 >= 1", "model.loop_omni_v4")
    _check(
        merged["anchor_orth_decay"] == 0.0,
        "anchor_orth_decay 已永久锁定为 0.0（纯 Pre-Norm 残差）",
        "model.loop_omni_v4",
    )
    _check(
        merged["ckpt_mode"] in {"none", "kda", "all", "deep3", "kda+deep3"},
        f"ckpt_mode 仅支持 none、kda、all、deep3 或 kda+deep3，得到 {merged['ckpt_mode']!r}",
        "model.loop_omni_v4",
    )
    _check(merged["kda_rank"] >= 16 and merged["kda_rank"] % 16 == 0, "kda_rank 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["d_raw"] >= 16 and merged["d_raw"] % 16 == 0 and merged["d_raw"] == 2 * head_dim,
           "d_raw 必须是 >=16 的 16 倍数且等于 2 * head_dim", "model.loop_omni_v4")
    _check(merged["m_max"] >= 1, "m_max 必须 >= 1", "model.loop_omni_v4")
    _check(merged["raw_local_window"] >= 0, "raw_local_window 必须 >= 0", "model.loop_omni_v4")
    _check(merged["raw_top_slots"] >= 1, "raw_top_slots 必须 >= 1", "model.loop_omni_v4")
    _check(merged["max_raw_tokens"] >= 1, "max_raw_tokens 必须 >= 1", "model.loop_omni_v4")
    _check(merged["raw_group_size"] >= 1, "raw_group_size 必须 >= 1", "model.loop_omni_v4")
    _check(merged["raw_lambda_route"] >= 0.0, "raw_lambda_route 必须 >= 0", "model.loop_omni_v4")
    _check(merged["l2_page_size"] >= 1, "l2_page_size 必须 >= 1", "model.loop_omni_v4")
    _check(merged["l2_top_pages"] >= 1, "l2_top_pages 必须 >= 1", "model.loop_omni_v4")
    _check(merged["l2_page_min_slots"] >= 1, "l2_page_min_slots 必须 >= 1", "model.loop_omni_v4")
    _check(merged["l2_page_max_slots"] >= 1, "l2_page_max_slots 必须 >= 1", "model.loop_omni_v4")
    _check(
        merged["l2_page_min_slots"] <= merged["l2_page_max_slots"],
        "l2_page_min_slots 不能大于 l2_page_max_slots",
        "model.loop_omni_v4",
    )
    _check(
        0.0 < merged["page_target_rate"] <= 1.0 and 0.0 < merged["page_warmup_rate"] <= 1.0,
        "page_target_rate / page_warmup_rate 必须在 (0, 1] 范围内",
        "model.loop_omni_v4",
    )
    _check(
        merged["page_warmup_steps"] >= 0
        and merged["page_dual_lr"] >= 0.0
        and merged["page_kp"] >= 0.0,
        "page_warmup_steps / page_dual_lr / page_kp 非法",
        "model.loop_omni_v4",
    )
    _check(
        0.0 <= merged["page_rand_open_prob"] <= 1.0,
        "page_rand_open_prob 必须在 [0, 1] 范围内",
        "model.loop_omni_v4",
    )
    _check(merged["moe_shared"] >= 0, "moe_shared 必须 >= 0", "model.loop_omni_v4")
    _check(merged["moe_shared_dim"] >= 16 and merged["moe_shared_dim"] % 16 == 0, "moe_shared_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["moe_routed_dim"] >= 16 and merged["moe_routed_dim"] % 16 == 0, "moe_routed_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["moe_pc_topk"] >= 1 and merged["moe_routed_pc"] >= merged["moe_pc_topk"], "moe_routed_pc 不能小于 moe_pc_topk", "model.loop_omni_v4")
    _check(merged["moe_core_shared_dim"] >= 16 and merged["moe_core_shared_dim"] % 16 == 0, "moe_core_shared_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["moe_core_routed_dim"] >= 16 and merged["moe_core_routed_dim"] % 16 == 0, "moe_core_routed_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["moe_core_topk"] >= 1 and merged["moe_routed_core"] >= merged["moe_core_topk"], "moe_routed_core 不能小于 moe_core_topk", "model.loop_omni_v4")
    _check(merged["pkm_grid"] >= 0, "pkm_grid 必须 >= 0", "model.loop_omni_v4")
    _check(merged["pkm_key_dim"] >= 16 and merged["pkm_key_dim"] % 16 == 0, "pkm_key_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["pkm_val_dim"] >= 16 and merged["pkm_val_dim"] % 16 == 0, "pkm_val_dim 必须是 >=16 的 16 倍数", "model.loop_omni_v4")
    _check(merged["pkm_topk"] >= 2 and merged["pkm_topk"] % 2 == 0, "pkm_topk 必须是 >=2 的偶数", "model.loop_omni_v4")
    if merged["pkm_grid"] > 0:
        _check(merged["pkm_grid"] >= 8 and merged["pkm_topk"] <= 2 * merged["pkm_grid"] * merged["pkm_grid"], "pkm_grid 与 pkm_topk 不合法", "model.loop_omni_v4")
    _check(merged["vision_rope_base"] > 0.0, "vision_rope_base 必须 > 0", "model.loop_omni_v4")
    _check(merged["sleep_layers"] >= 1, "sleep_layers 必须 >= 1", "model.loop_omni_v4")
    _check(merged["sleep_mlp_mult"] >= 1, "sleep_mlp_mult 必须 >= 1", "model.loop_omni_v4")
    _check(merged["sleep_rope_base"] > 0.0, "sleep_rope_base 必须 > 0", "model.loop_omni_v4")
    _check(merged["sleep_beta"] > 0.0, "sleep_beta 必须 > 0", "model.loop_omni_v4")
    _check(merged["sleep_max_steps"] >= 1, "sleep_max_steps 必须 >= 1", "model.loop_omni_v4")
    _check(merged["sleep_alpha_max"] > 0.0, "sleep_alpha_max 必须 > 0", "model.loop_omni_v4")
    _check(merged["sleep_anchor_weight"] >= 0.0, "sleep_anchor_weight 必须 >= 0", "model.loop_omni_v4")
    _check(merged["sleep_ce_chunk"] >= 1, "sleep_ce_chunk 必须 >= 1", "model.loop_omni_v4")
    _check(merged["sleep_jvp_eps"] > 0.0, "sleep_jvp_eps 必须 > 0", "model.loop_omni_v4")
    _check(merged["pkm_bias_lr"] >= 0.0 and merged["router_bias_lr"] >= 0.0, "bias_lr 必须 >= 0", "model.loop_omni_v4")
    _check(0.0 < merged["core_lr_scale"] <= 2.0, "core_lr_scale 必须在 (0, 2] 范围内", "model.loop_omni_v4")
    _check(merged["loop_max_steps"] >= 1, "loop_max_steps 必须 >= 1", "model.loop_omni_v4")
    _check(0.0 < merged["loop_target_depth"] <= merged["loop_max_steps"], "loop_target_depth 必须在 (0, loop_max_steps] 范围内", "model.loop_omni_v4")
    _check(0.0 < merged["loop_warmup_depth"] <= merged["loop_max_steps"], "loop_warmup_depth 必须在 (0, loop_max_steps] 范围内", "model.loop_omni_v4")
    _check(merged["loop_warmup_steps"] >= 0, "loop_warmup_steps 必须 >= 0", "model.loop_omni_v4")
    _check(0.0 <= merged["loop_explore_prob"] < 0.5 and merged["loop_dual_lr"] >= 0.0 and merged["loop_kp"] >= 0.0,
           "loop_explore_prob 必须在 [0, 0.5) 内且 loop_dual_lr / loop_kp >= 0", "model.loop_omni_v4")
    _check(0.0 < merged["slot_target_rate"] <= 1.0 and 0.0 < merged["slot_warmup_rate"] <= 1.0,
           "slot_target_rate / slot_warmup_rate 必须在 (0, 1] 范围内", "model.loop_omni_v4")
    _check(merged["slot_warmup_steps"] >= 0 and merged["slot_dual_lr"] >= 0.0 and merged["slot_kp"] >= 0.0,
           "slot_warmup_steps / slot_dual_lr / slot_kp 非法", "model.loop_omni_v4")
    _check(0.0 <= merged["slot_rand_open_prob"] <= 1.0, "slot_rand_open_prob 必须在 [0, 1] 范围内", "model.loop_omni_v4")
    _check(merged["slot_s_cap_ratio"] >= 1.0, "slot_s_cap_ratio 必须 >= 1.0", "model.loop_omni_v4")
    _check(0.0 < merged["bw_target_rate"] <= 1.0 and 0.0 < merged["bw_warmup_rate"] <= 1.0,
           "bw_target_rate / bw_warmup_rate 必须在 (0, 1] 范围内", "model.loop_omni_v4")
    _check(merged["bw_warmup_steps"] >= 0 and merged["bw_dual_lr"] >= 0.0 and merged["bw_kp"] >= 0.0,
           "bw_warmup_steps / bw_dual_lr / bw_kp 非法", "model.loop_omni_v4")
    _check(0.0 <= merged["bw_explore_prob"] < 0.5, "bw_explore_prob 必须在 [0, 0.5) 范围内", "model.loop_omni_v4")
    _check(0.0 <= merged["raw_drop_prob"] < 1.0, "raw_drop_prob 必须在 [0, 1) 范围内", "model.loop_omni_v4")
    return merged


def derive(intent: dict) -> Config:
    """校验意图并推导完整配置。"""
    _no_extra(intent, {"name", "model", "data", "train", "eval", "checkpoint"}, "根")
    name = _get(intent, "name", str, "根")

    # ---- 模型段 ----
    m = _get(intent, "model", dict, "根")
    arch = m.get("arch", "gpt")
    if not isinstance(arch, str):
        raise ConfigError(f"model: 字段 arch 类型不正确（期望 str，得到 {type(arch).__name__}）")

    dyn_spec = None if arch in _BUILTIN_ARCHS else _lookup_dynamic_model_spec(arch)
    dyn_section = getattr(dyn_spec, "resolved_config_section", None) if dyn_spec is not None else None

    allowed_model_keys = {
        "depth", "sequence_len", "aspect_ratio", "head_dim", "n_kv_heads",
        "arch", "loop_omni", "loop_omni_v3", "loop_omni_v4",
    }
    if dyn_section:
        allowed_model_keys.add(dyn_section)
    _no_extra(m, allowed_model_keys, "model")

    depth = _get(m, "depth", int, "model")
    sequence_len = _get(m, "sequence_len", int, "model")
    aspect_ratio = _get(m, "aspect_ratio", int, "model")
    head_dim = _get(m, "head_dim", int, "model")
    n_kv_heads = _get_int_or_none(m, "n_kv_heads", "model")
    _check(
        arch in _BUILTIN_ARCHS or dyn_spec is not None,
        f"arch 仅支持 gpt、loop_omni、loop_omni_v3、loop_omni_v4 或 MODEL_REGISTRY 已注册架构，得到 {arch}",
        "model",
    )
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

    arch_configs: dict[str, dict[str, Any]] = {}
    if arch == "gpt":
        _check(m.get("loop_omni") is None, "arch=gpt 时不接受 loop_omni 子配置", "model")
        _check(m.get("loop_omni_v3") is None, "arch=gpt 时不接受 loop_omni_v3 子配置", "model")
        _check(m.get("loop_omni_v4") is None, "arch=gpt 时不接受 loop_omni_v4 子配置", "model")
        loop_omni = None
        loop_omni_v3 = None
        loop_omni_v4 = None
    elif arch == "loop_omni":
        _check(m.get("loop_omni_v3") is None, "arch=loop_omni 时不接受 loop_omni_v3 子配置", "model")
        _check(m.get("loop_omni_v4") is None, "arch=loop_omni 时不接受 loop_omni_v4 子配置", "model")
        loop_omni = _derive_loop_omni(m.get("loop_omni"), depth, n_embd, head_dim)
        loop_omni_v3 = None
        loop_omni_v4 = None
    elif arch == "loop_omni_v3":
        _check(m.get("loop_omni") is None, "arch=loop_omni_v3 时请使用 loop_omni_v3 子配置", "model")
        _check(m.get("loop_omni_v4") is None, "arch=loop_omni_v3 时不接受 loop_omni_v4 子配置", "model")
        loop_omni = None
        loop_omni_v3 = _derive_loop_omni_v3(m.get("loop_omni_v3"), depth, n_embd, head_dim)
        loop_omni_v4 = None
    elif arch == "loop_omni_v4":
        _check(m.get("loop_omni") is None, "arch=loop_omni_v4 时请使用 loop_omni_v4 子配置", "model")
        _check(m.get("loop_omni_v3") is None, "arch=loop_omni_v4 时请使用 loop_omni_v4 子配置", "model")
        loop_omni = None
        loop_omni_v3 = None
        loop_omni_v4 = _derive_loop_omni_v4(m.get("loop_omni_v4"), depth, n_embd, head_dim)
    else:
        assert dyn_spec is not None
        _check(m.get("loop_omni") is None, f"arch={arch} 时不接受 loop_omni 子配置", "model")
        _check(m.get("loop_omni_v3") is None, f"arch={arch} 时不接受 loop_omni_v3 子配置", "model")
        _check(m.get("loop_omni_v4") is None, f"arch={arch} 时不接受 loop_omni_v4 子配置", "model")
        loop_omni = None
        loop_omni_v3 = None
        loop_omni_v4 = None
        if dyn_section:
            arch_configs[dyn_section] = _derive_dynamic_arch_section(
                dyn_spec,
                m.get(dyn_section),
                section=dyn_section,
                depth=depth,
                sequence_len=sequence_len,
                aspect_ratio=aspect_ratio,
                n_embd=n_embd,
                n_head=n_head,
                n_head_kv=n_head_kv,
                head_dim=head_dim,
                model_intent=m,
            )

    # ---- 数据段 ----
    d = _get(intent, "data", dict, "根")
    _no_extra(d, {"kind", "corpus", "val_fraction", "tokenizer_dir"}, "data")
    kind = _get(d, "kind", str, "data")
    _check(kind in {"byte", "bpe", "mm_v3"}, f"data.kind 仅支持 byte、bpe 或 mm_v3，得到 {kind}", "data")
    corpus = _get(d, "corpus", str, "data")
    val_fraction = _get(d, "val_fraction", float, "data")
    _check(0.0 < val_fraction < 1.0, "val_fraction 必须在 (0, 1) 范围内", "data")
    tokenizer_dir = d.get("tokenizer_dir")
    if tokenizer_dir is not None and not isinstance(tokenizer_dir, str):
        raise ConfigError("data: 字段 tokenizer_dir 类型不正确（期望 str 或 null）")
    if kind in {"bpe", "mm_v3"}:
        _check(bool(tokenizer_dir), f"kind={kind} 时必须提供 tokenizer_dir", "data")
    else:
        _check(tokenizer_dir is None, "kind=byte 时不接受 tokenizer_dir", "data")

    # ---- 训练段 ----
    t = _get(intent, "train", dict, "根")
    _no_extra(t, {"total_tokens", "batch_tokens", "micro_batch_size", "lr",
                  "warmup_steps", "warmdown_ratio", "final_lr_frac",
                  "grad_clip", "weight_decay", "log_every", "seed", "compute",
                  "optimizer", "lr_schedule", "wsd_decay_steps",
                  "wsd_decay_ratio", "wsd_stable_ratio",
                  "pareto_beta_prob", "pareto_beta_min", "pareto_beta_max",
                  "ddp_bf16_compress",
                  "init_vocab_stat_prior", "init_copy_prior",
                  "multi_lane_batch", "kda_carry",
                  "long_books_dir", "long_seq_len",
                  "long_book_ratio", "long_ckpt_mode"}, "train")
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
    lr_schedule = t.get("lr_schedule", "linear")
    if not isinstance(lr_schedule, str):
        raise ConfigError(f"train: 字段 lr_schedule 类型不正确（期望 str，得到 {type(lr_schedule).__name__}）")
    _check(lr_schedule in {"linear", "cosine", "wsd"},
           f"lr_schedule 仅支持 linear、cosine 或 wsd，得到 {lr_schedule}", "train")
    wsd_decay_steps = t.get("wsd_decay_steps")
    if wsd_decay_steps is not None:
        if isinstance(wsd_decay_steps, bool) or not isinstance(wsd_decay_steps, int):
            raise ConfigError("train: 字段 wsd_decay_steps 类型不正确（期望 int 或 null）")
        _check(wsd_decay_steps >= 0, "wsd_decay_steps 必须 >= 0", "train")
    wsd_decay_ratio = t.get("wsd_decay_ratio")
    if wsd_decay_ratio is not None:
        if isinstance(wsd_decay_ratio, bool) or not isinstance(wsd_decay_ratio, (int, float)):
            raise ConfigError("train: 字段 wsd_decay_ratio 类型不正确（期望 float 或 null）")
        wsd_decay_ratio = float(wsd_decay_ratio)
        _check(math.isfinite(wsd_decay_ratio) and 0.0 <= wsd_decay_ratio <= 1.0,
               "wsd_decay_ratio 必须在 [0, 1] 范围内", "train")
    wsd_stable_ratio = t.get("wsd_stable_ratio")
    if wsd_stable_ratio is not None:
        if isinstance(wsd_stable_ratio, bool) or not isinstance(wsd_stable_ratio, (int, float)):
            raise ConfigError("train: 字段 wsd_stable_ratio 类型不正确（期望 float 或 null）")
        wsd_stable_ratio = float(wsd_stable_ratio)
        _check(math.isfinite(wsd_stable_ratio) and 0.0 <= wsd_stable_ratio <= 1.0,
               "wsd_stable_ratio 必须在 [0, 1] 范围内", "train")
    raw_pareto_prob = t.get("pareto_beta_prob", 0.20)
    if isinstance(raw_pareto_prob, bool) or not isinstance(raw_pareto_prob, (int, float)):
        raise ConfigError("train: 字段 pareto_beta_prob 类型不正确（期望 float）")
    pareto_beta_prob = float(raw_pareto_prob)
    _check(math.isfinite(pareto_beta_prob) and 0.0 <= pareto_beta_prob <= 1.0,
           "pareto_beta_prob 必须在 [0, 1] 范围内", "train")
    raw_pareto_min = t.get("pareto_beta_min", 0.2)
    if isinstance(raw_pareto_min, bool) or not isinstance(raw_pareto_min, (int, float)):
        raise ConfigError("train: 字段 pareto_beta_min 类型不正确（期望 float）")
    pareto_beta_min = float(raw_pareto_min)
    _check(math.isfinite(pareto_beta_min) and pareto_beta_min > 0.0,
           "pareto_beta_min 必须 > 0", "train")
    raw_pareto_max = t.get("pareto_beta_max", 2.0)
    if isinstance(raw_pareto_max, bool) or not isinstance(raw_pareto_max, (int, float)):
        raise ConfigError("train: 字段 pareto_beta_max 类型不正确（期望 float）")
    pareto_beta_max = float(raw_pareto_max)
    _check(math.isfinite(pareto_beta_max) and pareto_beta_max >= pareto_beta_min,
           "pareto_beta_max 必须 >= pareto_beta_min", "train")
    ddp_bf16_compress = t.get("ddp_bf16_compress", False)
    if not isinstance(ddp_bf16_compress, bool):
        raise ConfigError("train: 字段 ddp_bf16_compress 类型不正确（期望 bool）")
    init_vocab_stat_prior = t.get("init_vocab_stat_prior", False)
    if not isinstance(init_vocab_stat_prior, bool):
        raise ConfigError("train: 字段 init_vocab_stat_prior 类型不正确（期望 bool）")
    init_copy_prior = t.get("init_copy_prior", False)
    if not isinstance(init_copy_prior, bool):
        raise ConfigError("train: 字段 init_copy_prior 类型不正确（期望 bool）")
    if init_copy_prior:
        supports_copy_prior = (arch == "loop_omni_v4") or bool(
            dyn_spec is not None and dyn_spec.extra.get("supports_init_copy_prior", False)
        )
        _check(supports_copy_prior, "train.init_copy_prior 仅支持 model.arch=loop_omni_v4", "train")
    multi_lane_batch = t.get("multi_lane_batch", False)
    if not isinstance(multi_lane_batch, bool):
        raise ConfigError("train: 字段 multi_lane_batch 类型不正确（期望 bool）")
    kda_carry = t.get("kda_carry", False)
    if not isinstance(kda_carry, bool):
        raise ConfigError("train: 字段 kda_carry 类型不正确（期望 bool）")
    long_books_dir = t.get("long_books_dir", "")
    if not isinstance(long_books_dir, str):
        raise ConfigError("train: 字段 long_books_dir 类型不正确（期望 str）")
    long_seq_len = t.get("long_seq_len", 0)
    if isinstance(long_seq_len, bool) or not isinstance(long_seq_len, int):
        raise ConfigError("train: 字段 long_seq_len 类型不正确（期望 int）")
    _check(long_seq_len >= 0, "long_seq_len 必须 >= 0", "train")
    raw_long_book_ratio = t.get("long_book_ratio", 0.0)
    if isinstance(raw_long_book_ratio, bool) or not isinstance(raw_long_book_ratio, (int, float)):
        raise ConfigError("train: 字段 long_book_ratio 类型不正确（期望 float）")
    long_book_ratio = float(raw_long_book_ratio)
    _check(math.isfinite(long_book_ratio) and 0.0 <= long_book_ratio <= 1.0,
           "long_book_ratio 必须在 [0.0, 1.0] 范围内", "train")
    long_ckpt_mode = t.get("long_ckpt_mode", "all")
    if not isinstance(long_ckpt_mode, str):
        raise ConfigError("train: 字段 long_ckpt_mode 类型不正确（期望 str）")
    _check(
        long_ckpt_mode in {"", "none", "kda", "deep3", "kda+deep3", "all"},
        f"long_ckpt_mode 仅支持 ''、none、kda、deep3、kda+deep3 或 all，得到 {long_ckpt_mode!r}",
        "train",
    )
    _check(lr > 0.0, "lr 必须 > 0", "train")
    if lr_schedule == "linear":
        _check(0.0 < warmdown_ratio <= 1.0, "warmdown_ratio 必须在 (0, 1] 范围内", "train")
    else:
        _check(0.0 <= warmdown_ratio <= 1.0, "warmdown_ratio 必须在 [0, 1] 范围内", "train")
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

    model_cfg = ModelConfig(
        depth=depth, sequence_len=sequence_len, aspect_ratio=aspect_ratio,
        head_dim=head_dim, n_kv_heads=n_kv_heads, vocab_size=None,
        n_embd=n_embd, n_head=n_head, n_head_kv=n_head_kv,
        arch=arch, loop_omni=loop_omni, loop_omni_v3=loop_omni_v3,
        loop_omni_v4=loop_omni_v4,
    )
    for sec_key, sec_val in arch_configs.items():
        setattr(model_cfg, sec_key, sec_val)

    return Config(
        name=name,
        model=model_cfg,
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
            lr_schedule=lr_schedule,
            wsd_decay_steps=wsd_decay_steps,
            wsd_decay_ratio=wsd_decay_ratio,
            wsd_stable_ratio=wsd_stable_ratio,
            pareto_beta_prob=pareto_beta_prob,
            pareto_beta_min=pareto_beta_min,
            pareto_beta_max=pareto_beta_max,
            ddp_bf16_compress=ddp_bf16_compress,
            init_vocab_stat_prior=init_vocab_stat_prior,
            init_copy_prior=init_copy_prior,
            multi_lane_batch=multi_lane_batch,
            kda_carry=kda_carry,
            long_books_dir=long_books_dir,
            long_seq_len=long_seq_len,
            long_book_ratio=long_book_ratio,
            long_ckpt_mode=long_ckpt_mode,
        ),
        eval=EvalConfig(
            eval_every=eval_every, eval_batches=eval_batches,
            sample_every=sample_every, sample_prompts=sample_prompts,
        ),
        checkpoint=CheckpointConfig(save_every=save_every),
    )
