# -*- coding: utf-8 -*-
"""Backward-compatible re-export shim for `src.loop_omni.nn.init_priors`."""
from __future__ import annotations

from src.loop_omni.nn.init_priors import (
    DEFAULT_CONTROL_TOKEN_START,
    apply_copy_induction_prior,
    apply_vocab_stat_prior,
    compute_vocab_stat_matrix,
    sample_train_tokens_for_stat_prior,
)

__all__ = [
    "DEFAULT_CONTROL_TOKEN_START",
    "sample_train_tokens_for_stat_prior",
    "compute_vocab_stat_matrix",
    "apply_vocab_stat_prior",
    "apply_copy_induction_prior",
]
