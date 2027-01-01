# -*- coding: utf-8 -*-
"""Model architecture assembly subpackage and declarative `MODEL_REGISTRY`.

Design notes:
- Strictly zero top-level `torch` import so inspecting `MODEL_REGISTRY`,
  `get_model_spec(...)`, `GPT_MODEL_SPEC`, `V4_MODEL_SPEC`, or
  `DEFAULT_LOOP_OMNI_V4_PARAMS` incurs zero CUDA/PyTorch startup overhead.
- Strictly zero imports of legacy modules (`src.legacy.*`); compatibility routing
  for older generations (`loop_omni`, `loop_omni_v3`) stays isolated in `src/model.py`.
- Supports dynamic registration of next-generation architectures (e.g. `loop_omni_v5`)
  via `register_model(spec)`.
"""
from __future__ import annotations

import importlib
from typing import Any

from ..spec import (
    DEFAULT_CONV_SEGMENTS,
    DEFAULT_CTRL_EXACT_SEGMENTS,
    DEFAULT_MUON_ALLOWED_LEAVES,
    ModelSpec,
    OptimPolicy,
)

# ---------------------------------------------------------------------------
# Single source of truth for Loop-Omni v0.4.0 default parameters (83 keys)
# ---------------------------------------------------------------------------

LOOP_OMNI_V4_VERSION = "0.4.0"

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

_V4_CHECKPOINT_DEFAULTS: dict[str, Any] = {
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

LOOP_OMNI_V5_VERSION = "0.5.0"

DEFAULT_LOOP_OMNI_V5_PARAMS: dict[str, Any] = {
    "variant": "sym_packer_wide_core",
    "dynamic_k": True,
    "dynamic_m": True,
    "k_max": 8,
    "m_max": 8,
    "k_target": 4.0,
    "m_target": 4.0,
    "fixed_k": 4,
    "fixed_m": 4,
    "moe_block_cap": 6,
    "boundary_route": "b2",
    "scanner_dim": 64,
    "scanner_eta_k": 0.05,
    "width_explore_prob": 0.05,
    "mhc_sinkhorn_iters": 12,
    "packer_ffn_dim": 512,
    "micro_coda_layers": 2,
    "micro_coda_ffn_dim": 640,
    "stateless_mixer_ffn_dim": 384,
    "use_1d_compaction": True,
    "prelude_layers": 4,
    "core_layers": 4,
    "coda_layers": 1,
    "loop_steps": 4,
    "anchor_orth_decay": 0.0,
    "kda_rank": 64,
    "d_raw": 128,
    "slot_m_max": 1_000_000,
    "raw_local_window": 48,
    "raw_top_slots": 4,
    "max_raw_tokens": 96,
    "raw_group_size": 10,
    "raw_lambda_route": 0.1,
    "l2_page_size": 16,
    "l2_top_pages": 4,
    "enable_adaptive_l2_pages": True,
    "l2_page_min_slots": 4,
    "l2_page_max_slots": 32,
    "page_target_rate": 0.0625,
    "page_warmup_rate": 0.15,
    "page_warmup_steps": 300,
    "page_rand_open_prob": 0.005,
    "page_dual_lr": 0.03,
    "page_kp": 1.0,
    "page_gate_bias_init": -0.15,
    "moe_shared": 1,
    "moe_shared_dim": 256,
    "moe_routed_pc": 8,
    "moe_routed_dim": 192,
    "moe_pc_topk": 2,
    "moe_core_shared_dim": 768,
    "moe_routed_core": 26,
    "moe_core_routed_dim": 128,
    "moe_core_topk": 4,
    "moe_core_unnorm_gate": True,
    "pkm_grid": 128,
    "pkm_key_dim": 64,
    "pkm_val_dim": 256,
    "pkm_topk": 8,
    "pkm_bias_lr": 0.005,
    "vision_rope_base": 100.0,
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
    "loop_max_steps": 8,
    "loop_target_depth": 2.5,
    "loop_warmup_depth": 4.0,
    "loop_warmup_steps": 300,
    "loop_explore_prob": 0.05,
    "loop_dual_lr": 0.03,
    "loop_kp": 1.0,
    "slot_target_rate": 0.125,
    "slot_warmup_rate": 0.35,
    "slot_warmup_steps": 300,
    "slot_rand_open_prob": 0.02,
    "slot_dual_lr": 0.03,
    "slot_kp": 1.0,
    "slot_s_cap_ratio": 4.0,
    "bw_target_rate": 0.15,
    "bw_warmup_rate": 0.35,
    "bw_warmup_steps": 300,
    "bw_explore_prob": 0.05,
    "bw_dual_lr": 0.03,
    "bw_kp": 1.0,
    "raw_drop_prob": 0.15,
    "fp8_core_moe_and_head": False,
}

_V5_CHECKPOINT_DEFAULTS: dict[str, Any] = {
    "ckpt_mode": "none",
    "boundary_route": "b2",
    "use_1d_compaction": True,
}

LOOP_OMNI_V5_SEQ_VERSION = "0.5.0-r2"

DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS: dict[str, Any] = {
    "variant": "seq_wide_m4_jump4",
    "k_max": 4,
    "m_slots": 4,
    "k_va_bypass": 16,
    "jump_target_k": 2.5,
    "jump_warmup_k": 1.0,
    "jump_warmup_steps": 200,
    "jump_tau_lr": 0.25,
    "init_tau_jump": 0.5,
    "boundary_cal_weight": 0.0,
    "max_hist_tokens": 4096,
    "decouple_r0_ctrl": True,
    "init_b_r0_raw": 0.0,
    "moe_block_cap": 6,
    "mhc_sinkhorn_iters": 12,
    "micro_coda_layers": 2,
    "micro_coda_ffn_dim": 768,
    "stateless_mixer_ffn_dim": 384,
    "prelude_layers": 4,
    "core_layers": 4,
    "coda_layers": 1,
    "loop_steps": 4,
    "anchor_orth_decay": 0.0,
    "kda_rank": 64,
    "d_raw": 128,
    "slot_m_max": 1_000_000,
    "raw_local_window": 48,
    "raw_top_slots": 4,
    "max_raw_tokens": 96,
    "raw_group_size": 10,
    "raw_lambda_route": 0.1,
    "l2_page_size": 16,
    "l2_top_pages": 4,
    "enable_adaptive_l2_pages": True,
    "l2_page_min_slots": 4,
    "l2_page_max_slots": 32,
    "page_target_rate": 0.0625,
    "page_warmup_rate": 0.15,
    "page_warmup_steps": 300,
    "page_rand_open_prob": 0.005,
    "page_dual_lr": 0.03,
    "page_kp": 1.0,
    "page_gate_bias_init": -0.15,
    "moe_shared": 1,
    "moe_shared_dim": 256,
    "moe_routed_pc": 8,
    "moe_routed_dim": 192,
    "moe_pc_topk": 2,
    "moe_core_shared_dim": 768,
    "moe_routed_core": 26,
    "moe_core_routed_dim": 128,
    "moe_core_topk": 4,
    "moe_core_unnorm_gate": True,
    "pkm_grid": 128,
    "pkm_key_dim": 64,
    "pkm_val_dim": 256,
    "pkm_topk": 8,
    "pkm_bias_lr": 0.005,
    "vision_rope_base": 100.0,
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
    "loop_max_steps": 8,
    "loop_target_depth": 2.5,
    "loop_warmup_depth": 4.0,
    "loop_warmup_steps": 300,
    "loop_explore_prob": 0.05,
    "loop_dual_lr": 0.03,
    "loop_kp": 1.0,
    "slot_target_rate": 0.125,
    "slot_warmup_rate": 0.35,
    "slot_warmup_steps": 300,
    "slot_rand_open_prob": 0.02,
    "slot_dual_lr": 0.03,
    "slot_kp": 1.0,
    "slot_s_cap_ratio": 4.0,
    "bw_target_rate": 0.15,
    "bw_warmup_rate": 0.35,
    "bw_warmup_steps": 300,
    "bw_explore_prob": 0.05,
    "bw_dual_lr": 0.03,
    "bw_kp": 1.0,
    "raw_drop_prob": 0.15,
    "fp8_core_moe_and_head": False,
}

_V5_SEQ_CHECKPOINT_DEFAULTS: dict[str, Any] = {
    "ckpt_mode": "none",
    "decouple_r0_ctrl": True,
    "init_b_r0_raw": 0.0,
    "boundary_cal_weight": 0.0,
    "max_hist_tokens": 4096,
}

_V5_SEQ_VARIANT_ALIASES: dict[str, str] = {
    "seq_stateless_k1": "seq_stateless_k1",
    "seq0_stateless_k1": "seq_stateless_k1",
    "seq_wide_m4_k1": "seq_wide_m4_k1",
    "seq1_wide_m4_k1": "seq_wide_m4_k1",
    "seq_wide_m4_jump4": "seq_wide_m4_jump4",
    "seq2_wide_m4_jump4": "seq_wide_m4_jump4",
}

# ---------------------------------------------------------------------------
# Zero-torch OptimPolicy descriptors (exact field parity with optim.param_groups)
# ---------------------------------------------------------------------------

_GPT_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="gpt",
    muon_allowed_leaves=DEFAULT_MUON_ALLOWED_LEAVES,
    ctrl_exact_segments=DEFAULT_CTRL_EXACT_SEGMENTS,
    conv_segments=DEFAULT_CONV_SEGMENTS,
    enforce_muon_whitelist=True,
    strict_muon_isolation=False,
)

V4_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="loop_omni_v4",
    muon_allowed_leaves=DEFAULT_MUON_ALLOWED_LEAVES | frozenset({
        "w_raw_mqa.weight",
        "g_raw.weight",
        "attn.q_raw_proj",
        "proj.weight",
    }),
    ctrl_exact_segments=DEFAULT_CTRL_EXACT_SEGMENTS | frozenset({
        "w_beta_e", "w_beta_w", "w_b", "w_eta0", "w_eta1", "w_w", "w_core", "w_loop",
        "w_beta", "w_fetch", "w_page_k",
        "sleep_w_teach", "sleep_w_obs", "sleep_w_distill", "sleep_w_plast", "sleep_w_decay",
        "coord_mlp",
    }),
    conv_segments=DEFAULT_CONV_SEGMENTS,
    forbidden_muon_segments=frozenset({
        "raw_w_beta_loop", "raw_alpha_loop", "raw_w_beta_slot", "raw_w_beta_page", "raw_w_beta_bw",
        "b_loop", "b_ctrl_loop", "b_slot", "b_page", "b_fetch",
        "w_ent", "w_page_m", "w_page_cos", "w_loop_meta",
        "sink_sigma", "ssmax_gamma", "theta_raw", "beta0", "beta1",
    }),
    enforce_muon_whitelist=True,
    strict_muon_isolation=True,
)

V5_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="loop_omni_v5",
    muon_allowed_leaves=V4_OPTIM_POLICY.muon_allowed_leaves | frozenset({
        "w_mgate.weight",
    }),
    ctrl_exact_segments=V4_OPTIM_POLICY.ctrl_exact_segments | frozenset({
        "boundary_scanner",
        "w_b1",
        "w_b2",
        "w_ent",
        "width_gate",
        "w_width",
    }),
    conv_segments=DEFAULT_CONV_SEGMENTS | frozenset({"dwconv"}),
    embed_substrings=V4_OPTIM_POLICY.embed_substrings + (
        ".q_seed",
        ".p_in",
        ".p_out",
        ".p_pre",
        ".bos_concept",
        ".p_span",
    ),
    nodcy_exact_segments=frozenset({
        "mhc_attn",
        "mhc_moe",
        "mhc_logits",
        "b_mem_slot",
        "q_pool_logits",
    }),
    forbidden_muon_segments=V4_OPTIM_POLICY.forbidden_muon_segments | frozenset({
        "boundary_scanner",
        "w_b1",
        "w_b2",
        "w_ent",
        "dwconv",
        "width_gate",
        "w_width",
        "w_meta",
        "raw_w_slot_slope",
        "raw_alpha_m",
        "mhc_attn",
        "mhc_moe",
        "mhc_logits",
        "b_mem_slot",
        "q_pool_logits",
        "q_seed",
        "p_in",
        "p_out",
        "p_pre",
        "bos_concept",
        "p_span",
    }),
    enforce_muon_whitelist=True,
    strict_muon_isolation=True,
)

V5_SEQ_OPTIM_POLICY: OptimPolicy = OptimPolicy(
    name="loop_omni_v5_seq",
    muon_allowed_leaves=V4_OPTIM_POLICY.muon_allowed_leaves | frozenset({
        "w_mgate.weight",
        "w_exp_up.weight",
        "w_exp_gate.weight",
    }),
    ctrl_exact_segments=V4_OPTIM_POLICY.ctrl_exact_segments,
    conv_segments=DEFAULT_CONV_SEGMENTS,
    embed_substrings=V4_OPTIM_POLICY.embed_substrings + (
        ".slot_embed",
        ".p_out",
    ),
    nodcy_exact_segments=frozenset({
        "mhc_attn",
        "mhc_moe",
        "mhc_logits",
        "b_mem_slot",
        "q_pool_logits",
    }),
    forbidden_muon_segments=V4_OPTIM_POLICY.forbidden_muon_segments | frozenset({
        "mhc_attn",
        "mhc_moe",
        "mhc_logits",
        "b_mem_slot",
        "q_pool_logits",
        "slot_embed",
        "p_out",
    }),
    enforce_muon_whitelist=True,
    strict_muon_isolation=True,
)


def _derive_v5_config(
    raw: Any,
    *,
    depth: int,
    n_embd: int,
    head_dim: int,
    **_: Any,
) -> dict[str, Any]:
    """Validate and merge `model.loop_omni_v5` sub-config with zero top-level torch import."""
    import math as _math

    if raw is None:
        raw_dict: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_dict = raw
    else:
        raise ValueError("model.loop_omni_v5 must be a JSON object or null")

    extra = sorted(set(raw_dict) - set(DEFAULT_LOOP_OMNI_V5_PARAMS))
    if extra:
        raise ValueError(f"model.loop_omni_v5 contains unknown fields: {extra}")

    merged = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V5_PARAMS.items()
    }
    merged.update(raw_dict)

    for k, default in DEFAULT_LOOP_OMNI_V5_PARAMS.items():
        val = merged[k]
        if isinstance(default, bool):
            if not isinstance(val, bool):
                raise ValueError(f"model.loop_omni_v5.{k} expects bool, got {type(val).__name__}")
        elif isinstance(default, int):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"model.loop_omni_v5.{k} expects int, got {type(val).__name__}")
        elif isinstance(default, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"model.loop_omni_v5.{k} expects float, got {type(val).__name__}")
            fval = float(val)
            if not _math.isfinite(fval):
                raise ValueError(f"model.loop_omni_v5.{k} must be finite")
            merged[k] = fval
        elif isinstance(default, str):
            if not isinstance(val, str):
                raise ValueError(f"model.loop_omni_v5.{k} expects str, got {type(val).__name__}")

    if n_embd % 16 != 0 or head_dim % 16 != 0:
        raise ValueError("loop_omni_v5 requires n_embd and head_dim to be multiples of 16")
    if merged["variant"] not in {"stateless_core", "sym_packer_wide_core"}:
        raise ValueError(f"loop_omni_v5.variant invalid: {merged['variant']!r}")
    if merged["boundary_route"] not in {"b2", "a"}:
        raise ValueError(f"loop_omni_v5.boundary_route invalid: {merged['boundary_route']!r}")
    if merged["anchor_orth_decay"] != 0.0:
        raise ValueError("loop_omni_v5.anchor_orth_decay must be 0.0")
    if merged["d_raw"] != 2 * head_dim:
        raise ValueError("loop_omni_v5.d_raw must equal 2 * head_dim")
    if merged["prelude_layers"] < 2 or merged["core_layers"] < 2 or merged["coda_layers"] < 1:
        raise ValueError("loop_omni_v5 requires prelude_layers >= 2, core_layers >= 2, coda_layers >= 1")
    if merged["k_max"] < 1 or merged["m_max"] < 1:
        raise ValueError("loop_omni_v5 requires k_max >= 1 and m_max >= 1")
    if not (1.0 <= merged["k_target"] <= float(merged["k_max"])):
        raise ValueError("loop_omni_v5 requires 1 <= k_target <= k_max")
    if not (1.0 <= merged["m_target"] <= float(merged["m_max"])):
        raise ValueError("loop_omni_v5 requires 1 <= m_target <= m_max")
    if not (1 <= merged["fixed_k"] <= merged["k_max"]):
        raise ValueError("loop_omni_v5 requires 1 <= fixed_k <= k_max")
    if not (1 <= merged["fixed_m"] <= merged["m_max"]):
        raise ValueError("loop_omni_v5 requires 1 <= fixed_m <= m_max")
    if merged["moe_block_cap"] < merged["moe_core_topk"]:
        raise ValueError("loop_omni_v5 requires moe_block_cap >= moe_core_topk")
    if merged["ckpt_mode"] not in {"none", "kda", "all", "deep3", "kda+deep3"}:
        raise ValueError(f"loop_omni_v5.ckpt_mode invalid: {merged['ckpt_mode']!r}")
    if merged["loop_max_steps"] < 1 or not (0.0 < merged["loop_target_depth"] <= merged["loop_max_steps"]):
        raise ValueError("loop_omni_v5 invalid loop_max_steps / loop_target_depth")
    if not (0.0 < merged["loop_warmup_depth"] <= merged["loop_max_steps"]):
        raise ValueError("loop_omni_v5 invalid loop_warmup_depth")
    _ = depth
    return merged


def _derive_v5_seq_config(
    raw: Any,
    *,
    depth: int,
    n_embd: int,
    head_dim: int,
    **_: Any,
) -> dict[str, Any]:
    """Validate and merge `model.loop_omni_v5_seq` sub-config with zero top-level torch import."""
    import math as _math

    if raw is None:
        raw_dict: dict[str, Any] = {}
    elif isinstance(raw, dict):
        raw_dict = raw
    else:
        raise ValueError("model.loop_omni_v5_seq must be a JSON object or null")

    extra = sorted(set(raw_dict) - set(DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS))
    if extra:
        raise ValueError(f"model.loop_omni_v5_seq contains unknown fields: {extra}")

    merged = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS.items()
    }
    raw_var = raw_dict.get("variant", merged["variant"])
    if not isinstance(raw_var, str) or raw_var not in _V5_SEQ_VARIANT_ALIASES:
        raise ValueError(f"loop_omni_v5_seq.variant invalid: {raw_var!r}")
    norm_var = _V5_SEQ_VARIANT_ALIASES[raw_var]
    if norm_var == "seq_stateless_k1":
        merged["k_max"] = 1
        merged["m_slots"] = 1
        merged["jump_target_k"] = 1.0
        merged["moe_routed_core"] = 28
    elif norm_var == "seq_wide_m4_k1":
        merged["k_max"] = 1
        merged["m_slots"] = 4
        merged["jump_target_k"] = 1.0
        merged["moe_routed_core"] = 26
    merged.update(raw_dict)
    merged["variant"] = norm_var

    for k, default in DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS.items():
        val = merged[k]
        if isinstance(default, bool):
            if not isinstance(val, bool):
                raise ValueError(f"model.loop_omni_v5_seq.{k} expects bool, got {type(val).__name__}")
        elif isinstance(default, int):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"model.loop_omni_v5_seq.{k} expects int, got {type(val).__name__}")
        elif isinstance(default, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"model.loop_omni_v5_seq.{k} expects float, got {type(val).__name__}")
            fval = float(val)
            if not _math.isfinite(fval):
                raise ValueError(f"model.loop_omni_v5_seq.{k} must be finite")
            merged[k] = fval
        elif isinstance(default, str):
            if not isinstance(val, str):
                raise ValueError(f"model.loop_omni_v5_seq.{k} expects str, got {type(val).__name__}")

    if n_embd % 16 != 0 or head_dim % 16 != 0:
        raise ValueError("loop_omni_v5_seq requires n_embd and head_dim to be multiples of 16")
    if merged["anchor_orth_decay"] != 0.0:
        raise ValueError("loop_omni_v5_seq.anchor_orth_decay must be 0.0")
    if merged["d_raw"] != 2 * head_dim:
        raise ValueError("loop_omni_v5_seq.d_raw must equal 2 * head_dim")
    if merged["prelude_layers"] < 2 or merged["core_layers"] < 2 or merged["coda_layers"] < 1:
        raise ValueError("loop_omni_v5_seq requires prelude_layers >= 2, core_layers >= 2, coda_layers >= 1")
    if merged["k_max"] < 1 or merged["m_slots"] < 1 or merged["k_va_bypass"] < 1:
        raise ValueError("loop_omni_v5_seq requires k_max >= 1, m_slots >= 1, k_va_bypass >= 1")
    if merged["max_hist_tokens"] < 16:
        raise ValueError("loop_omni_v5_seq requires max_hist_tokens >= 16")
    if merged["moe_block_cap"] < merged["moe_core_topk"]:
        raise ValueError("loop_omni_v5_seq requires moe_block_cap >= moe_core_topk")
    if merged["ckpt_mode"] not in {"none", "kda", "all", "deep3", "kda+deep3"}:
        raise ValueError(f"loop_omni_v5_seq.ckpt_mode invalid: {merged['ckpt_mode']!r}")
    if merged["loop_max_steps"] < 1 or not (0.0 < merged["loop_target_depth"] <= merged["loop_max_steps"]):
        raise ValueError("loop_omni_v5_seq invalid loop_max_steps / loop_target_depth")
    if not (0.0 < merged["loop_warmup_depth"] <= merged["loop_max_steps"]):
        raise ValueError("loop_omni_v5_seq invalid loop_warmup_depth")
    _ = depth
    return merged


# ---------------------------------------------------------------------------
# Lazy builder & ledger callbacks (keep top-level models import zero-torch)
# ---------------------------------------------------------------------------

def _lazy_build_gpt(model_cfg: Any, compute_dtype: Any = None) -> Any:
    from .gpt import build_gpt_model
    return build_gpt_model(model_cfg, compute_dtype=compute_dtype)


def _gpt_param_ledger(model: Any) -> dict[str, int]:
    total = int(model.num_params())
    non_emb = int(model.num_scaling_params())
    return {
        "total": total,
        "non_emb": non_emb,
        "emb": total - non_emb,
    }


def _lazy_build_v4(model_cfg: Any, compute_dtype: Any = None) -> Any:
    from .loop_omni_v4 import build_loop_omni_v4_model
    return build_loop_omni_v4_model(model_cfg, compute_dtype=compute_dtype)


def _v4_param_ledger(model: Any) -> dict[str, int]:
    return {k: int(v) for k, v in model.param_ledger().items()}


def _lazy_build_v5(model_cfg: Any, compute_dtype: Any = None) -> Any:
    from .loop_omni_v5 import build_loop_omni_v5_model
    return build_loop_omni_v5_model(model_cfg, compute_dtype=compute_dtype)


def _v5_param_ledger(model: Any) -> dict[str, int]:
    return {k: int(v) for k, v in model.param_ledger().items()}


def _lazy_build_v5_seq(model_cfg: Any, compute_dtype: Any = None) -> Any:
    from .loop_omni_v5_seq import build_loop_omni_v5_seq_model
    return build_loop_omni_v5_seq_model(model_cfg, compute_dtype=compute_dtype)


def _v5_seq_param_ledger(model: Any) -> dict[str, int]:
    return {k: int(v) for k, v in model.param_ledger().items()}


# ---------------------------------------------------------------------------
# Built-in ModelSpecs & MODEL_REGISTRY
# ---------------------------------------------------------------------------

GPT_MODEL_SPEC: ModelSpec = ModelSpec(
    name="gpt",
    default_params={},
    build_model_fn=_lazy_build_gpt,
    optim_policy=_GPT_OPTIM_POLICY,
    param_ledger_fn=_gpt_param_ledger,
    supports_fp8=True,
    config_section=None,
    display_name="GPT Baseline",
    version_tag="1.0.0",
    description="RoPE + QK-Norm + parameterless RMSNorm + ReLU^2 MLP + GQA baseline GPT.",
)

V4_MODEL_SPEC: ModelSpec = ModelSpec(
    name="loop_omni_v4",
    default_params=DEFAULT_LOOP_OMNI_V4_PARAMS,
    build_model_fn=_lazy_build_v4,
    optim_policy=V4_OPTIM_POLICY,
    param_ledger_fn=_v4_param_ledger,
    supports_multimodal=True,
    supports_kda_carry=True,
    supports_sleep=True,
    supports_dynamic_loop=True,
    supports_streaming=True,
    supports_pareto_beta=True,
    supports_fp8=True,
    config_section="loop_omni_v4",
    display_name="Loop-Omni v0.4.0",
    version_tag=LOOP_OMNI_V4_VERSION,
    description="3+4+1 single-pyramid geometric 3-tier SlotMHA + KDA+ v4 + split LoopGate + Phase-3A sleep.",
    checkpoint_defaults=_V4_CHECKPOINT_DEFAULTS,
)

V5_MODEL_SPEC: ModelSpec = ModelSpec(
    name="loop_omni_v5",
    default_params=DEFAULT_LOOP_OMNI_V5_PARAMS,
    build_model_fn=_lazy_build_v5,
    optim_policy=V5_OPTIM_POLICY,
    derive_config_fn=_derive_v5_config,
    param_ledger_fn=_v5_param_ledger,
    supports_multimodal=True,
    supports_kda_carry=True,
    supports_sleep=False,
    supports_dynamic_loop=True,
    supports_streaming=True,
    supports_pareto_beta=True,
    supports_fp8=True,
    config_section="loop_omni_v5",
    display_name="Loop-Omni v0.5.0 (Dynamic K + Dynamic M)",
    version_tag=LOOP_OMNI_V5_VERSION,
    description="4L Prelude + Stateless Wide Core (or StatelessCore-4P) + Dynamic K BoundaryScanner + Dynamic M WidthGate + SubBirkhoffMHC + MicroCoda 2L.",
    checkpoint_defaults=_V5_CHECKPOINT_DEFAULTS,
)

V5_SEQ_MODEL_SPEC: ModelSpec = ModelSpec(
    name="loop_omni_v5_seq",
    default_params=DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS,
    build_model_fn=_lazy_build_v5_seq,
    optim_policy=V5_SEQ_OPTIM_POLICY,
    derive_config_fn=_derive_v5_seq_config,
    param_ledger_fn=_v5_seq_param_ledger,
    supports_multimodal=True,
    supports_kda_carry=True,
    supports_sleep=False,
    supports_dynamic_loop=True,
    supports_streaming=True,
    supports_pareto_beta=True,
    supports_fp8=True,
    config_section="loop_omni_v5_seq",
    display_name="Loop-Omni v0.5.0-r2 (Sequential-in-Time Jump)",
    version_tag=LOOP_OMNI_V5_SEQ_VERSION,
    description="Sequential-in-Time (B=64, W=256) 4L Prelude + StreamingSlotPyramidV5 + TokenExpander1ToM + Decoupled-r0 SplitLoopGate + 4L Wide Core (M=4, CAP=6) + MicroCoda2L Entropy-Stop Jump.",
    checkpoint_defaults=_V5_SEQ_CHECKPOINT_DEFAULTS,
)

MODEL_REGISTRY: dict[str, ModelSpec] = {
    GPT_MODEL_SPEC.name: GPT_MODEL_SPEC,
    V4_MODEL_SPEC.name: V4_MODEL_SPEC,
    V5_MODEL_SPEC.name: V5_MODEL_SPEC,
    V5_SEQ_MODEL_SPEC.name: V5_SEQ_MODEL_SPEC,
}

_COMPAT_FALLBACK_ARCHS: frozenset[str] = frozenset({"loop_omni", "loop_omni_v3"})


def register_model(
    spec_or_name: ModelSpec | str,
    spec: ModelSpec | None = None,
    *,
    overwrite: bool = False,
) -> ModelSpec:
    """Register a `ModelSpec` in `MODEL_REGISTRY`.

    Accepts either `register_model(spec)` or `register_model("arch_name", spec)`.
    """
    if isinstance(spec_or_name, ModelSpec):
        if spec is not None:
            raise TypeError("register_model(spec) does not accept a second positional spec argument")
        key = spec_or_name.name
        target = spec_or_name
    elif isinstance(spec_or_name, str):
        if not isinstance(spec, ModelSpec):
            raise TypeError(f"register_model(name, spec) requires a ModelSpec, got {type(spec).__name__}")
        key = spec_or_name.strip()
        if not key:
            raise ValueError("Model architecture name must be non-empty")
        target = spec
    else:
        raise TypeError(f"Expected ModelSpec or str, got {type(spec_or_name).__name__}")

    if key in MODEL_REGISTRY and not overwrite and MODEL_REGISTRY[key] is not target:
        raise ValueError(f"Model architecture {key!r} is already registered (pass overwrite=True to replace)")
    MODEL_REGISTRY[key] = target
    return target


def unregister_model(arch: str) -> ModelSpec | None:
    """Remove a registered architecture from `MODEL_REGISTRY`."""
    return MODEL_REGISTRY.pop(str(arch).strip(), None)


def get_model_spec(arch: str) -> ModelSpec:
    """Return the registered `ModelSpec` for `arch`, raising `KeyError` if unregistered."""
    key = str(arch).strip()
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]
    low = key.lower()
    if low in MODEL_REGISTRY:
        return MODEL_REGISTRY[low]
    raise KeyError(f"Unknown model architecture {arch!r}; registered: {sorted(MODEL_REGISTRY)}")


def list_models() -> tuple[str, ...]:
    """Return the sorted tuple of registered architecture keys."""
    return tuple(sorted(MODEL_REGISTRY))


def build_model(model_cfg: Any, compute_dtype: Any = None) -> Any:
    """Build and initialize a model from `model_cfg` via `MODEL_REGISTRY`.

    Routes registered architectures (`gpt`, `loop_omni_v4`, and any dynamically
    registered `loop_omni_v5+`) directly through their `ModelSpec.build_model_fn`.
    Older archived generations (`loop_omni`, `loop_omni_v3`) are delegated lazily
    through the compatibility router `src.model._build_legacy_model` so
    `src/loop_omni/` stays completely decoupled from archived modules.
    """
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    arch = str(getattr(model_cfg, "arch", "gpt"))
    spec = MODEL_REGISTRY.get(arch) or MODEL_REGISTRY.get(arch.lower())
    if spec is not None:
        if spec.build_model_fn is None:
            raise ValueError(f"ModelSpec {spec.name!r} has build_model_fn=None")
        return spec.build_model_fn(model_cfg, compute_dtype=compute_dtype)
    if arch in _COMPAT_FALLBACK_ARCHS:
        compat_mod = importlib.import_module("src.model")
        return compat_mod._build_legacy_model(model_cfg, compute_dtype=compute_dtype)
    supported = ", ".join(repr(k) for k in sorted(set(MODEL_REGISTRY) | _COMPAT_FALLBACK_ARCHS))
    raise ValueError(
        f"不支持的模型架构 arch={arch!r}（仅支持 {supported}）"
    )


# ---------------------------------------------------------------------------
# PEP 562 lazy submodule & symbol exports
# ---------------------------------------------------------------------------

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "gpt": ("src.loop_omni.models.gpt", None),
    "loop_omni_v4": ("src.loop_omni.models.loop_omni_v4", None),
    "GPT": ("src.loop_omni.models.gpt", "GPT"),
    "GPTConfig": ("src.loop_omni.models.gpt", "GPTConfig"),
    "build_gpt_model": ("src.loop_omni.models.gpt", "build_gpt_model"),
    "chunked_cross_entropy": ("src.loop_omni.models.gpt", "chunked_cross_entropy"),
    "enable_matmul_fp8": ("src.loop_omni.models.gpt", "enable_matmul_fp8"),
    "build_rotary": ("src.loop_omni.models.gpt", "build_rotary"),
    "apply_rotary": ("src.loop_omni.models.gpt", "apply_rotary"),
    "LoopOmniV4Config": ("src.loop_omni.models.loop_omni_v4", "LoopOmniV4Config"),
    "LoopOmniV4Block": ("src.loop_omni.models.loop_omni_v4", "LoopOmniV4Block"),
    "LoopOmniV4State": ("src.loop_omni.models.loop_omni_v4", "LoopOmniV4State"),
    "LoopOmniV4Model": ("src.loop_omni.models.loop_omni_v4", "LoopOmniV4Model"),
    "build_loop_omni_v4_model": ("src.loop_omni.models.loop_omni_v4", "build_loop_omni_v4_model"),
    "loop_omni_v5": ("src.loop_omni.models.loop_omni_v5", None),
    "LoopOmniV5Config": ("src.loop_omni.models.loop_omni_v5", "LoopOmniV5Config"),
    "StatelessCoreV5Model": ("src.loop_omni.models.loop_omni_v5", "StatelessCoreV5Model"),
    "StatelessCoreV5State": ("src.loop_omni.models.loop_omni_v5", "StatelessCoreV5State"),
    "SymPackerWideCoreV5Model": ("src.loop_omni.models.loop_omni_v5", "SymPackerWideCoreV5Model"),
    "SymPackerWideCoreV5State": ("src.loop_omni.models.loop_omni_v5", "SymPackerWideCoreV5State"),
    "build_loop_omni_v5_model": ("src.loop_omni.models.loop_omni_v5", "build_loop_omni_v5_model"),
    "loop_omni_v5_seq": ("src.loop_omni.models.loop_omni_v5_seq", None),
    "LoopOmniV5SeqConfig": ("src.loop_omni.models.loop_omni_v5_seq", "LoopOmniV5SeqConfig"),
    "LoopOmniV5SeqModel": ("src.loop_omni.models.loop_omni_v5_seq", "LoopOmniV5SeqModel"),
    "RollingStreamState": ("src.loop_omni.models.loop_omni_v5_seq", "RollingStreamState"),
    "TokenExpander1ToM": ("src.loop_omni.models.loop_omni_v5_seq", "TokenExpander1ToM"),
    "build_loop_omni_v5_seq_model": ("src.loop_omni.models.loop_omni_v5_seq", "build_loop_omni_v5_seq_model"),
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


__all__ = sorted({
    "DEFAULT_LOOP_OMNI_V4_PARAMS",
    "DEFAULT_LOOP_OMNI_V5_PARAMS",
    "DEFAULT_LOOP_OMNI_V5_SEQ_PARAMS",
    "GPT_MODEL_SPEC",
    "LOOP_OMNI_V4_VERSION",
    "LOOP_OMNI_V5_VERSION",
    "LOOP_OMNI_V5_SEQ_VERSION",
    "MODEL_REGISTRY",
    "V4_MODEL_SPEC",
    "V4_OPTIM_POLICY",
    "V5_MODEL_SPEC",
    "V5_OPTIM_POLICY",
    "V5_SEQ_MODEL_SPEC",
    "V5_SEQ_OPTIM_POLICY",
    "build_model",
    "get_model_spec",
    "list_models",
    "register_model",
    "unregister_model",
    *_LAZY_EXPORTS,
})
