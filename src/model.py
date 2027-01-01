# -*- coding: utf-8 -*-
"""Backward-compatible model entrypoint and legacy architecture router (`src.model`).

- Re-exports `GPT`, `GPTConfig`, `chunked_cross_entropy`, `build_rotary`, `apply_rotary`,
  `enable_matmul_fp8` from `src.loop_omni.models.gpt`;
- Routes registered architectures (`gpt`, `loop_omni_v4`, and future `loop_omni_v5+`)
  through `src.loop_omni.models.build_model` / `MODEL_REGISTRY`;
- Lazily routes archived architectures (`loop_omni`, `loop_omni_v3`) to `src.legacy.*`,
  keeping `src/loop_omni/` strictly free of legacy dependencies.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.loop_omni.models import (
    GPT_MODEL_SPEC,
    MODEL_REGISTRY,
    build_model as _registry_build_model,
)
from src.loop_omni.models.gpt import (
    Block,
    CausalSelfAttention,
    GPT,
    GPTConfig,
    LOSS_CHUNK_POSITIONS,
    MLP,
    RMSNorm,
    _ChunkedLinearCrossEntropy,
    _causal_attention,
    apply_rotary,
    build_gpt_model,
    build_rotary,
    chunked_cross_entropy,
    enable_matmul_fp8,
)


def _build_legacy_model(model_cfg, compute_dtype: torch.dtype | None = None) -> nn.Module:
    """惰性路由旧代归档架构（`loop_omni` / `loop_omni_v3`），确保新库零 legacy 依赖。"""
    arch = getattr(model_cfg, "arch", "gpt")
    if arch == "loop_omni":
        from .legacy.loop_omni import build_loop_omni_model
        return build_loop_omni_model(model_cfg, compute_dtype=compute_dtype)
    if arch == "loop_omni_v3":
        from .legacy.loop_omni_v3 import build_loop_omni_v3_model
        return build_loop_omni_v3_model(model_cfg, compute_dtype=compute_dtype)
    raise ValueError(
        f"不支持的模型架构 arch={arch!r}（仅支持 'gpt'、'loop_omni'、'loop_omni_v3' 或 'loop_omni_v4'）"
    )


def build_model(model_cfg, compute_dtype: torch.dtype | None = None) -> nn.Module:
    """由配置构造模型（契约入口：优先分派 MODEL_REGISTRY，旧代惰性路由至 src.legacy）。"""
    if model_cfg.vocab_size is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    arch = getattr(model_cfg, "arch", "gpt")
    if arch in MODEL_REGISTRY:
        return _registry_build_model(model_cfg, compute_dtype=compute_dtype)
    if arch in ("loop_omni", "loop_omni_v3"):
        return _build_legacy_model(model_cfg, compute_dtype=compute_dtype)
    return _registry_build_model(model_cfg, compute_dtype=compute_dtype)


__all__ = [
    "Block",
    "CausalSelfAttention",
    "GPT",
    "GPTConfig",
    "GPT_MODEL_SPEC",
    "LOSS_CHUNK_POSITIONS",
    "MLP",
    "RMSNorm",
    "_ChunkedLinearCrossEntropy",
    "_build_legacy_model",
    "_causal_attention",
    "apply_rotary",
    "build_gpt_model",
    "build_model",
    "build_rotary",
    "chunked_cross_entropy",
    "enable_matmul_fp8",
]
