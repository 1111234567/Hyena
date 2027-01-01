# -*- coding: utf-8 -*-
"""Orthogonal reusable neural-network primitives (`src.loop_omni.nn`).

Uses PEP 562 lazy ``__getattr__`` exports so importing ``src.loop_omni.nn`` or
pure protocol subpackages like ``src.loop_omni.nn.packer`` never eagerly loads
``torch`` or NVRTC kernels.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodules
    "norm": ("src.loop_omni.nn.norm", None),
    "moe": ("src.loop_omni.nn.moe", None),
    "pkm": ("src.loop_omni.nn.pkm", None),
    "kda": ("src.loop_omni.nn.kda", None),
    "slot_pyramid": ("src.loop_omni.nn.slot_pyramid", None),
    "loop_gate": ("src.loop_omni.nn.loop_gate", None),
    "multimodal": ("src.loop_omni.nn.multimodal", None),
    "packer": ("src.loop_omni.nn.packer", None),
    "sleep": ("src.loop_omni.nn.sleep", None),
    "init_priors": ("src.loop_omni.nn.init_priors", None),
    "sampling": ("src.loop_omni.nn.sampling", None),
    # norm.py
    "Linear": ("src.loop_omni.nn.norm", "Linear"),
    "BF16Linear": ("src.loop_omni.nn.norm", "BF16Linear"),
    "RMSNorm": ("src.loop_omni.nn.norm", "RMSNorm"),
    "AnchorRMSNorm": ("src.loop_omni.nn.norm", "AnchorRMSNorm"),
    "ChannelAnchorRMSNorm": ("src.loop_omni.nn.norm", "ChannelAnchorRMSNorm"),
    "ChannelRMSNorm": ("src.loop_omni.nn.norm", "ChannelRMSNorm"),
    "HeadAnchorRMSNorm": ("src.loop_omni.nn.norm", "HeadAnchorRMSNorm"),
    "BF16Shadow": ("src.loop_omni.nn.norm", "BF16Shadow"),
    "_ScaleGradFn": ("src.loop_omni.nn.norm", "_ScaleGradFn"),
    "_scale_grad": ("src.loop_omni.nn.norm", "_scale_grad"),
    "_ChunkedFP8CrossEntropy": ("src.loop_omni.nn.norm", "_ChunkedFP8CrossEntropy"),
    "_SDPASinkFn": ("src.loop_omni.nn.norm", "_SDPASinkFn"),
    "refresh_all_bf16_shadows": ("src.loop_omni.nn.norm", "refresh_all_bf16_shadows"),
    # moe.py
    "V3IsoExpMoE": ("src.loop_omni.nn.moe", "V3IsoExpMoE"),
    "IsoExpMoE": ("src.loop_omni.nn.moe", "IsoExpMoE"),
    "compute_moe_routing_weights": ("src.loop_omni.nn.moe", "compute_moe_routing_weights"),
    # pkm.py
    "DynPKM": ("src.loop_omni.nn.pkm", "DynPKM"),
    "V3DynPKM": ("src.loop_omni.nn.pkm", "V3DynPKM"),
    # kda.py
    "_FusedKDAInProjV4Fn": ("src.loop_omni.nn.kda", "_FusedKDAInProjV4Fn"),
    "KDAPlusAttentionV4": ("src.loop_omni.nn.kda", "KDAPlusAttentionV4"),
    "KDAPlusAttention": ("src.loop_omni.nn.kda", "KDAPlusAttention"),
    # slot_pyramid.py
    "_HeadPyramidBuf": ("src.loop_omni.nn.slot_pyramid", "_HeadPyramidBuf"),
    "SlotPyramidState": ("src.loop_omni.nn.slot_pyramid", "SlotPyramidState"),
    "SlotPyramidAttentionV4": ("src.loop_omni.nn.slot_pyramid", "SlotPyramidAttentionV4"),
    "SlotPyramidAttention": ("src.loop_omni.nn.slot_pyramid", "SlotPyramidAttention"),
    # loop_gate.py
    "_symmetric_trapezoidal_ste": ("src.loop_omni.nn.loop_gate", "_symmetric_trapezoidal_ste"),
    "symmetric_trapezoidal_ste": ("src.loop_omni.nn.loop_gate", "symmetric_trapezoidal_ste"),
    "ht_survival_weight": ("src.loop_omni.nn.loop_gate", "ht_survival_weight"),
    "compute_budget_targets": ("src.loop_omni.nn.loop_gate", "compute_budget_targets"),
    "compute_split_loop_gate_logits": ("src.loop_omni.nn.loop_gate", "compute_split_loop_gate_logits"),
    "fused_reduce_tensors": ("src.loop_omni.nn.loop_gate", "fused_reduce_tensors"),
    "SplitLoopGate": ("src.loop_omni.nn.loop_gate", "SplitLoopGate"),
    # multimodal.py
    "VisionConvStem": ("src.loop_omni.nn.multimodal", "VisionConvStem"),
    "AudioConvStem": ("src.loop_omni.nn.multimodal", "AudioConvStem"),
    "apply_2d_axial_rope": ("src.loop_omni.nn.multimodal", "apply_2d_axial_rope"),
    "CoordMLP2D": ("src.loop_omni.nn.multimodal", "CoordMLP2D"),
    "Vision2DRoPEAttnBlock": ("src.loop_omni.nn.multimodal", "Vision2DRoPEAttnBlock"),
    "VisionFrontendV4": ("src.loop_omni.nn.multimodal", "VisionFrontendV4"),
    "VisionFrontend": ("src.loop_omni.nn.multimodal", "VisionFrontend"),
    # packer.py (zero torch)
    "BlockPlan": ("src.loop_omni.nn.packer", "BlockPlan"),
    "TokenPackerProtocol": ("src.loop_omni.nn.packer", "TokenPackerProtocol"),
    "MicroCodaProtocol": ("src.loop_omni.nn.packer", "MicroCodaProtocol"),
    # sleep.py
    "SLEEP_FUNC_GROUPS": ("src.loop_omni.nn.sleep", "SLEEP_FUNC_GROUPS"),
    "SLEEP_GROUP_TO_IDX": ("src.loop_omni.nn.sleep", "SLEEP_GROUP_TO_IDX"),
    "SleepTransformerBlock": ("src.loop_omni.nn.sleep", "SleepTransformerBlock"),
    "classify_sleep_param_6grp": ("src.loop_omni.nn.sleep", "classify_sleep_param_6grp"),
    "sleep_waking_group_map": ("src.loop_omni.nn.sleep", "sleep_waking_group_map"),
    "zero_sleep_delta": ("src.loop_omni.nn.sleep", "zero_sleep_delta"),
    "apply_sleep_delta_inplace": ("src.loop_omni.nn.sleep", "apply_sleep_delta_inplace"),
    "merge_sleep_delta_into_weights_": ("src.loop_omni.nn.sleep", "merge_sleep_delta_into_weights_"),
    "forward_waking_hidden_v4": ("src.loop_omni.nn.sleep", "forward_waking_hidden_v4"),
    "run_sleep_wings_hidden": ("src.loop_omni.nn.sleep", "run_sleep_wings_hidden"),
    "sleep_consolidate_step": ("src.loop_omni.nn.sleep", "sleep_consolidate_step"),
    "sleep_meta_backward": ("src.loop_omni.nn.sleep", "sleep_meta_backward"),
    "phase3_meta_sleep_step": ("src.loop_omni.nn.sleep", "phase3_meta_sleep_step"),
    # init_priors.py
    "DEFAULT_CONTROL_TOKEN_START": ("src.loop_omni.nn.init_priors", "DEFAULT_CONTROL_TOKEN_START"),
    "sample_train_tokens_for_stat_prior": ("src.loop_omni.nn.init_priors", "sample_train_tokens_for_stat_prior"),
    "compute_vocab_stat_matrix": ("src.loop_omni.nn.init_priors", "compute_vocab_stat_matrix"),
    "apply_vocab_stat_prior": ("src.loop_omni.nn.init_priors", "apply_vocab_stat_prior"),
    "apply_copy_induction_prior": ("src.loop_omni.nn.init_priors", "apply_copy_induction_prior"),
    # sampling.py
    "_apply_repetition_penalty": ("src.loop_omni.nn.sampling", "_apply_repetition_penalty"),
    "_ban_repeat_ngrams": ("src.loop_omni.nn.sampling", "_ban_repeat_ngrams"),
    "apply_repetition_penalty": ("src.loop_omni.nn.sampling", "apply_repetition_penalty"),
    "ban_repeat_ngrams": ("src.loop_omni.nn.sampling", "ban_repeat_ngrams"),
    "sample_next_token": ("src.loop_omni.nn.sampling", "sample_next_token"),
    "validate_sampling_args": ("src.loop_omni.nn.sampling", "validate_sampling_args"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(k for k in _LAZY_EXPORTS if not k.startswith("_"))
