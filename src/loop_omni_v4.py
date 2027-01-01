# -*- coding: utf-8 -*-
"""Backward-compatible re-export shim for `src.loop_omni.models.loop_omni_v4` and v4 NN primitives."""
from __future__ import annotations

from src.loop_omni.models.loop_omni_v4 import (
    DEFAULT_LOOP_OMNI_V4_PARAMS,
    LOOP_OMNI_V4_VERSION,
    LoopOmniV4Block,
    LoopOmniV4Config,
    LoopOmniV4Model,
    LoopOmniV4State,
    V4_MODEL_SPEC,
    V4_OPTIM_POLICY,
    build_loop_omni_v4_model,
)
from src.loop_omni.nn.kda import (
    KDAPlusAttentionV4,
    _FusedKDAInProjV4Fn,
    _extract_kda_carry_entry,
    _kda_v4_init_a_log,
    _kda_v4_init_dt_bias,
    _mask_kda_carry_pair,
    _run_kda_v4_dwconv_l2norm,
    _run_kda_v4_wy,
)
from src.loop_omni.nn.loop_gate import (
    SplitLoopGate,
    _resolve_beta_cold,
    _symmetric_trapezoidal_ste,
    _validate_budget_betas,
    _validate_positive_beta,
)
from src.loop_omni.nn.multimodal import (
    AudioConvStem,
    CoordMLP2D,
    Vision2DRoPEAttnBlock,
    VisionConvStem,
    VisionFrontendV4,
    apply_2d_axial_rope,
)
from src.loop_omni.nn.norm import refresh_all_bf16_shadows as _refresh_all_bf16_shadows_v4
from src.loop_omni.nn.sleep import SleepTransformerBlock, _apply_1d_rope
from src.loop_omni.nn.slot_pyramid import (
    SlotPyramidAttentionV4,
    SlotPyramidState,
    _HeadPyramidBuf,
    _run_raw_v4_micro_attn,
    _run_slot_v4_attend_cached,
    _run_slot_v4_compress_and_attn,
    _run_slot_v4_compress_kv,
)

__all__ = [
    "AudioConvStem",
    "CoordMLP2D",
    "DEFAULT_LOOP_OMNI_V4_PARAMS",
    "KDAPlusAttentionV4",
    "LOOP_OMNI_V4_VERSION",
    "LoopOmniV4Block",
    "LoopOmniV4Config",
    "LoopOmniV4Model",
    "LoopOmniV4State",
    "SleepTransformerBlock",
    "SlotPyramidAttentionV4",
    "SlotPyramidState",
    "SplitLoopGate",
    "V4_MODEL_SPEC",
    "V4_OPTIM_POLICY",
    "Vision2DRoPEAttnBlock",
    "VisionConvStem",
    "VisionFrontendV4",
    "_FusedKDAInProjV4Fn",
    "_HeadPyramidBuf",
    "_apply_1d_rope",
    "_extract_kda_carry_entry",
    "_kda_v4_init_a_log",
    "_kda_v4_init_dt_bias",
    "_mask_kda_carry_pair",
    "_refresh_all_bf16_shadows_v4",
    "_resolve_beta_cold",
    "_run_kda_v4_dwconv_l2norm",
    "_run_kda_v4_wy",
    "_run_raw_v4_micro_attn",
    "_run_slot_v4_attend_cached",
    "_run_slot_v4_compress_and_attn",
    "_run_slot_v4_compress_kv",
    "_symmetric_trapezoidal_ste",
    "_validate_budget_betas",
    "_validate_positive_beta",
    "apply_2d_axial_rope",
    "build_loop_omni_v4_model",
]
