# -*- coding: utf-8 -*-
r"""Loop-Omni v0.4.0（`3+4+1` 单金字塔 · 步进方差全几何三级记忆 · 拆分 `r=0/r>=1` 球面 LoopGate · 6 组全网睡眠教师）薄装配主模型。

本文件仅承担拓扑装配、`_run_core`、`forward`、`prefill / step_decode / generate` 与精确 `211,830,213` 账本；
全部底层可复用构件均由 `src.loop_omni.nn` 正交提供，且 `LoopOmniV4Model.state_dict()` 全部 `389` 个键名与顺序
100% 保持原样，确保既有检查点无损加载及 FP32/BF16 前反向/流式/`post_step` 零漂移。
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from src.common import pick_compute_dtype, pick_device

from ..kernels.fused_ops import (
    fused_cross_entropy_linear,
    fused_residual_anchor_rmsnorm,
    fused_soft_floor_norm_nvrtc,
)
from ..nn.kda import (
    KDAPlusAttentionV4,
    _extract_kda_carry_entry,
    _kda_v4_init_a_log,
    _kda_v4_init_dt_bias,
    _mask_kda_carry_pair,
)
from ..nn.loop_gate import (
    _resolve_beta_cold,
    _symmetric_trapezoidal_ste,
    _validate_budget_betas,
    _validate_positive_beta,
    compute_budget_targets,
    compute_split_loop_gate_logits,
    fused_reduce_tensors,
    ht_survival_weight,
    loop_alpha,
    loop_beta_weight,
    loop_depth_slope,
    loop_r0_bias,
    record_split_loop_gate_step_stats,
    resolve_geo_thresholds,
    update_geo_memory_controllers,
    update_split_loop_gate_controller,
)
from ..nn.moe import V3IsoExpMoE
from ..nn.multimodal import (
    AudioConvStem,
    CoordMLP2D,
    Vision2DRoPEAttnBlock,
    VisionConvStem,
    VisionFrontendV4,
    apply_2d_axial_rope,
)
from ..nn.norm import (
    AnchorRMSNorm,
    BF16Linear,
    CTRL_BOS_ID,
    CTRL_PAD_ID,
    Linear,
    _ChunkedFP8CrossEntropy,
    _DELTA_H_SOFT_FLOOR_SQ,
    _VALID_CKPT_MODES,
    _run_bf16_linear,
    _sync_bf16_tensor_shadow,
    refresh_all_bf16_shadows,
)
from ..nn.pkm import DynPKM, V3DynPKM
from ..nn.sampling import (
    _apply_repetition_penalty,
    _ban_repeat_ngrams,
    sample_next_token,
    validate_sampling_args,
)
from ..nn.sleep import SleepTransformerBlock
from ..nn.slot_pyramid import (
    SlotPyramidAttentionV4,
    SlotPyramidState,
)
from . import (
    DEFAULT_LOOP_OMNI_V4_PARAMS,
    LOOP_OMNI_V4_VERSION,
    MODEL_REGISTRY,
    V4_MODEL_SPEC,
    V4_OPTIM_POLICY,
    register_model,
)


# ---------------------------------------------------------------------------
# 1. 配置
# ---------------------------------------------------------------------------

@dataclass
class LoopOmniV4Config:
    sequence_len: int
    vocab_size: int
    n_embd: int
    n_head: int
    head_dim: int
    arch: str = "loop_omni_v4"
    prelude_layers: int = 3
    core_layers: int = 4
    coda_layers: int = 1
    loop_steps: int = 4
    anchor_orth_decay: float = 0.0
    kda_rank: int = 128
    d_raw: int = 128
    m_max: int = 1_000_000
    raw_local_window: int = 32
    raw_top_slots: int = 4
    max_raw_tokens: int = 96
    raw_group_size: int = 10
    raw_lambda_route: float = 0.1
    l2_page_size: int = 16
    l2_top_pages: int = 16
    enable_adaptive_l2_pages: bool = True
    l2_page_min_slots: int = 4
    l2_page_max_slots: int = 32
    page_target_rate: float = 0.0625
    page_warmup_rate: float = 0.15
    page_warmup_steps: int = 1000
    page_rand_open_prob: float = 0.005
    page_dual_lr: float = 0.03
    page_kp: float = 1.0
    page_gate_bias_init: float = -0.15
    moe_shared: int = 1
    moe_shared_dim: int = 512
    moe_routed_pc: int = 8
    moe_routed_dim: int = 384
    moe_pc_topk: int = 2
    moe_core_shared_dim: int = 1536
    moe_routed_core: int = 64
    moe_core_routed_dim: int = 256
    moe_core_topk: int = 4
    moe_core_unnorm_gate: bool = True
    pkm_grid: int = 192
    pkm_key_dim: int = 64
    pkm_val_dim: int = 512
    pkm_topk: int = 8
    pkm_bias_lr: float = 0.005
    vision_rope_base: float = 100.0
    sleep_layers: int = 2
    sleep_mlp_mult: int = 2
    sleep_rope_base: float = 10000.0
    sleep_beta: float = 0.2
    sleep_max_steps: int = 16
    sleep_alpha_max: float = 20.0
    sleep_anchor_weight: float = 0.7
    sleep_ce_chunk: int = 512
    sleep_jvp_eps: float = 1e-3
    tie_embeddings: bool = True
    grad_checkpoint: bool = False
    ckpt_mode: str = "none"
    router_bias_lr: float = 0.002
    core_lr_scale: float = 0.5
    enable_slot_compression: bool = True
    enable_core_skip: bool = True
    enable_raw_expand: bool = True
    enable_l2_fetch_gate: bool = True
    enable_multimodal: bool = True
    enable_sleep: bool = False
    loop_max_steps: int = 8
    loop_target_depth: float = 2.5
    loop_warmup_depth: float = 4.0
    loop_warmup_steps: int = 1000
    loop_explore_prob: float = 0.05
    loop_dual_lr: float = 0.03
    loop_kp: float = 1.0
    slot_target_rate: float = 0.125
    slot_warmup_rate: float = 0.35
    slot_warmup_steps: int = 1000
    slot_rand_open_prob: float = 0.02
    slot_dual_lr: float = 0.03
    slot_kp: float = 1.0
    slot_s_cap_ratio: float = 4.0
    bw_target_rate: float = 0.15
    bw_warmup_rate: float = 0.35
    bw_warmup_steps: int = 1000
    bw_explore_prob: float = 0.05
    bw_dual_lr: float = 0.03
    bw_kp: float = 1.0
    raw_drop_prob: float = 0.15
    fp8_core_moe_and_head: bool = False
    adamw_lr_scale: float = 0.125
    pkm_table_lr_scale: float = 5.0
    pkm_bias_clamp: float = 1.5
    adamw_eps: float = 1e-8
    bias_clamp: float = 2.0
    bos_id: int | None = None

    @property
    def n_eff_layers(self) -> int:
        return self.prelude_layers + self.loop_steps * self.core_layers + self.coda_layers

    def __post_init__(self) -> None:
        self.anchor_orth_decay = float(self.anchor_orth_decay)
        if abs(self.anchor_orth_decay) > 0.0:
            raise ValueError(
                f"LoopOmniV4Config: anchor_orth_decay 已永久锁定为 0.0（纯 Pre-Norm 残差），得到 {self.anchor_orth_decay}"
            )
        self.loop_max_steps = int(self.loop_max_steps)
        if self.loop_max_steps < 1:
            raise ValueError("LoopOmniV4Config: loop_max_steps 必须 >= 1")
        if not (0.0 < self.loop_target_depth <= self.loop_max_steps):
            raise ValueError("LoopOmniV4Config: 必须满足 0 < loop_target_depth <= loop_max_steps")
        if not (0.0 < self.loop_warmup_depth <= self.loop_max_steps):
            raise ValueError("LoopOmniV4Config: 必须满足 0 < loop_warmup_depth <= loop_max_steps")
        if not (0.0 <= self.loop_explore_prob < 0.5):
            raise ValueError("LoopOmniV4Config: loop_explore_prob 必须在 [0, 0.5) 内")
        if not (0.0 <= self.bw_explore_prob < 0.5):
            raise ValueError("LoopOmniV4Config: bw_explore_prob 必须在 [0, 0.5) 内")
        if self.n_embd % self.n_head != 0 or self.n_embd // self.n_head != self.head_dim:
            raise ValueError("LoopOmniV4Config: n_embd / n_head 必须等于 head_dim")
        if self.n_embd % 16 != 0 or self.head_dim % 16 != 0:
            raise ValueError("LoopOmniV4Config: n_embd 与 head_dim 必须是 16 的倍数")
        if self.prelude_layers < 2 or self.core_layers < 2 or self.coda_layers < 1 or self.loop_steps < 1:
            raise ValueError("LoopOmniV4Config: prelude / core 层数须 >= 2、coda 层数须 >= 1 且 loop_steps >= 1")
        if self.d_raw < 16 or self.d_raw % 2 != 0 or self.d_raw // 2 != self.head_dim:
            raise ValueError("LoopOmniV4Config: MQA 原文缓存要求 d_raw == 2 * head_dim")
        if self.l2_page_size < 1 or self.l2_top_pages < 1:
            raise ValueError("LoopOmniV4Config: l2_page_size 与 l2_top_pages 必须 >= 1")
        self.enable_adaptive_l2_pages = bool(self.enable_adaptive_l2_pages)
        self.l2_page_min_slots = int(self.l2_page_min_slots)
        self.l2_page_max_slots = int(self.l2_page_max_slots)
        if self.l2_page_min_slots < 1 or self.l2_page_max_slots < self.l2_page_min_slots:
            raise ValueError("LoopOmniV4Config: 必须满足 1 <= l2_page_min_slots <= l2_page_max_slots")
        if not (0.0 < float(self.page_target_rate) <= 1.0):
            raise ValueError("LoopOmniV4Config: page_target_rate 必须在 (0, 1] 内")
        if not (0.0 < float(self.page_warmup_rate) <= 1.0):
            raise ValueError("LoopOmniV4Config: page_warmup_rate 必须在 (0, 1] 内")
        if int(self.page_warmup_steps) < 0:
            raise ValueError("LoopOmniV4Config: page_warmup_steps 必须 >= 0")
        if not (0.0 <= float(self.page_rand_open_prob) <= 1.0):
            raise ValueError("LoopOmniV4Config: page_rand_open_prob 必须在 [0, 1] 内")
        if float(self.page_dual_lr) < 0.0 or float(self.page_kp) < 0.0:
            raise ValueError("LoopOmniV4Config: page_dual_lr 与 page_kp 必须 >= 0")
        if self.sleep_layers < 1 or self.sleep_mlp_mult < 1:
            raise ValueError("LoopOmniV4Config: sleep_layers 与 sleep_mlp_mult 必须 >= 1")
        self.ckpt_mode = str(self.ckpt_mode)
        if self.ckpt_mode not in ("none", "kda", "all", "deep3", "kda+deep3"):
            raise ValueError(
                f"LoopOmniV4Config: ckpt_mode 必须为 ('none', 'kda', 'all', 'deep3', 'kda+deep3') 之一，得到 {self.ckpt_mode!r}"
            )


# ---------------------------------------------------------------------------
# 2. Transformer 混合块与完备流式状态包
# ---------------------------------------------------------------------------

class LoopOmniV4Block(nn.Module):
    """v0.4.0 混合层块：kda_plus (v4) / slot_mha (v4 + FetchGate) + V3IsoExpMoE。"""

    def __init__(self, cfg: LoopOmniV4Config, *, attn_kind: str, is_core: bool):
        super().__init__()
        self.attn_kind = attn_kind
        self.is_core = is_core
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        self.pre_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        if attn_kind == "kda_plus":
            self.attn: nn.Module = KDAPlusAttentionV4(cfg)
        elif attn_kind == "slot_mha":
            self.attn = SlotPyramidAttentionV4(cfg)
        else:
            raise ValueError(f"v0.4.0 不支持的 attn_kind={attn_kind!r}（仅允许 kda_plus / slot_mha）")

        self.pre_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(cfg.n_embd, init_scale=beta_dl)
        n_routed = cfg.moe_routed_core if is_core else cfg.moe_routed_pc
        d_shared = cfg.moe_core_shared_dim if is_core else cfg.moe_shared_dim
        d_routed = cfg.moe_core_routed_dim if is_core else cfg.moe_routed_dim
        topk = cfg.moe_core_topk if is_core else cfg.moe_pc_topk
        self.moe = V3IsoExpMoE(
            cfg.n_embd,
            n_shared=cfg.moe_shared,
            d_shared=d_shared,
            n_routed=n_routed,
            d_routed=d_routed,
            topk=topk,
            is_core=is_core,
            bias_lr=cfg.router_bias_lr,
            bias_clamp=cfg.bias_clamp,
            unnorm_gate=bool(cfg.moe_core_unnorm_gate) if is_core else False,
        )


@dataclass
class LoopOmniV4State:
    """Loop-Omni v0.4.0 完备流式状态（保证 prefill + T=1 step_decode 与整段前向数值等价）。"""
    batch_size: int
    r_max: int
    kda_states: list[torch.Tensor]          # len = n_prelude + n_coda + n_core_kda * R_max, [B, H, dh, dh] fp32
    dwconv_buf: list[torch.Tensor]          # len = n_prelude + n_coda + n_core_kda * R_max, [B, 3*d, 3]
    last_active_pos: list[torch.Tensor]     # len = R_max, [B] int64 (-1 = never active)
    last_active_t_phys: list[torch.Tensor]  # len = R_max, [B] fp32
    last_active_doc_id: list[torch.Tensor]  # len = R_max, [B] int32
    pyramid: list[SlotPyramidState]         # len = len(model._slot_modules) (1 in 3+4+1)
    k_raw_pool: torch.Tensor | None         # [B, T_so_far, dh]
    v_raw_pool: torch.Tensor | None         # [B, T_so_far, dh]
    doc_id_pool: torch.Tensor | None        # [B, T_so_far] int32
    pos: torch.Tensor                       # [B] int64
    last_doc_id: torch.Tensor               # [B] int32
    last_t_phys: torch.Tensor               # [B] fp32
    doc_start_pos: torch.Tensor             # [B] int64
    n_prelude: int = 3
    n_coda: int = 1
    n_core_kda: int = 3

    @classmethod
    def empty(
        cls,
        cfg: LoopOmniV4Config,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_slot: int = 1,
    ) -> "LoopOmniV4State":
        B = int(batch_size)
        R_max = int(cfg.loop_max_steps)
        H, dh, d = cfg.n_head, cfg.head_dim, cfg.n_embd
        n_pre = int(cfg.prelude_layers)
        n_coda = int(cfg.coda_layers)
        n_core_kda = int(cfg.core_layers) - 1
        n_kda_slots = n_pre + n_coda + n_core_kda * R_max
        return cls(
            batch_size=B,
            r_max=R_max,
            kda_states=[torch.zeros((B, H, dh, dh), dtype=torch.float32, device=device) for _ in range(n_kda_slots)],
            dwconv_buf=[torch.zeros((B, 3 * d, 3), dtype=dtype, device=device) for _ in range(n_kda_slots)],
            last_active_pos=[torch.full((B,), -1, dtype=torch.int64, device=device) for _ in range(R_max)],
            last_active_t_phys=[torch.zeros((B,), dtype=torch.float32, device=device) for _ in range(R_max)],
            last_active_doc_id=[torch.full((B,), -1, dtype=torch.int32, device=device) for _ in range(R_max)],
            pyramid=[
                SlotPyramidState.empty(
                    B, H, dh, cfg.l2_page_size, device,
                    adaptive_pages=cfg.enable_adaptive_l2_pages,
                    page_min_slots=cfg.l2_page_min_slots,
                    page_max_slots=cfg.l2_page_max_slots,
                )
                for _ in range(max(1, int(n_slot)))
            ],
            k_raw_pool=None,
            v_raw_pool=None,
            doc_id_pool=None,
            pos=torch.zeros((B,), dtype=torch.int64, device=device),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_t_phys=torch.zeros((B,), dtype=torch.float32, device=device),
            doc_start_pos=torch.zeros((B,), dtype=torch.int64, device=device),
            n_prelude=n_pre,
            n_coda=n_coda,
            n_core_kda=n_core_kda,
        )

    def ensure_r_max(self, R_max: int, *, cfg: LoopOmniV4Config, device: torch.device, dw_dtype: torch.dtype) -> None:
        if R_max <= self.r_max:
            return
        B, H, dh, d = self.batch_size, cfg.n_head, cfg.head_dim, cfg.n_embd
        for _ in range(R_max - self.r_max):
            for _k in range(self.n_core_kda):
                self.kda_states.append(torch.zeros((B, H, dh, dh), dtype=torch.float32, device=device))
                self.dwconv_buf.append(torch.zeros((B, 3 * d, 3), dtype=dw_dtype, device=device))
            self.last_active_pos.append(torch.full((B,), -1, dtype=torch.int64, device=device))
            self.last_active_t_phys.append(torch.zeros((B,), dtype=torch.float32, device=device))
            self.last_active_doc_id.append(torch.full((B,), -1, dtype=torch.int32, device=device))
        self.r_max = R_max


# ---------------------------------------------------------------------------
# 3. 主模型 LoopOmniV4Model（所有参数与缓冲保留根级原名，389 键名与顺序 100% 不变）
# ---------------------------------------------------------------------------

class LoopOmniV4Model(nn.Module):
    """Loop-Omni v0.4.0 完整主模型（211,830,213 唯一参数 @ 200M 3+4+1 单金字塔；清醒 200.01M + 睡眠双翼 11.82M）。"""

    _is_loop_omni_v4: bool = True
    model_spec = V4_MODEL_SPEC

    def __init__(self, cfg: LoopOmniV4Config, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = (
            compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        )
        self.matmul_fp8 = False
        self.ce_chunk_size: int = 512
        self._ckpt_mode_override: str | None = None
        self.raw_group_size: int = int(cfg.raw_group_size)

        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        d_raw = cfg.d_raw
        beta_dl = 1.0 / math.sqrt(8.0 * cfg.n_eff_layers)

        # 1. 词表 + 原生多模态前端 + 三模态独立 AnchorRMSNorm
        self.wte = nn.Embedding(cfg.vocab_size, d)
        self.vision_stem = VisionFrontendV4(
            d, H, dh, rope_base=cfg.vision_rope_base, init_scale=beta_dl
        )
        self.audio_stem = AudioConvStem(d)
        self.text_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.vis_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.aud_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 2. Waking Prelude: 3L KDA+ (DynPKM #1 挂在 pkm_pre_idx) -> prelude_norm
        self.prelude = nn.ModuleList([
            LoopOmniV4Block(cfg, attn_kind="kda_plus", is_core=False)
            for _ in range(cfg.prelude_layers)
        ])
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 3. 全局共享 L0 原文投影 W_raw_mqa (65,600 参)
        self.w_raw_mqa = BF16Linear(d, d_raw, bias=False)
        self.k_raw_norm = AnchorRMSNorm(d_raw // 2, init_scale=1.0)

        # 4. 全网唯一学习型标量门控 LoopGate（根级原名注册，数学原语委托 nn.loop_gate）
        self.skip_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.w_loop = BF16Linear(2 * d, 1, bias=False)
        self.w_loop_meta = nn.Parameter(torch.tensor([0.0, 0.3, 0.65], dtype=torch.float32))
        init_raw_alpha = math.log(math.exp(0.35) - 1.0)
        self.raw_alpha_loop = nn.Parameter(torch.tensor(init_raw_alpha, dtype=torch.float32))
        init_raw_wb = math.log(math.e - 1.0)
        self.raw_w_beta_loop = nn.Parameter(torch.tensor(init_raw_wb, dtype=torch.float32))

        self.register_buffer("b_ctrl_loop", torch.full((), 1.6, dtype=torch.float32))
        self.register_buffer("tau_cold", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_hot", torch.full((), 1.0, dtype=torch.float32))
        self.register_buffer("tau_bw", torch.full((), -1.5, dtype=torch.float32))
        self.register_buffer("loop_h_mean_ema", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("loop_dh_mean_ema", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("loop_rel_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_z0_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_z0_var_ema", torch.ones((), dtype=torch.float32))
        self.register_buffer("loop_zr_mean_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_zr_var_ema", torch.ones((), dtype=torch.float32))
        self.register_buffer("loop_g_ce_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("loop_g_c_ema", torch.full((), 0.5, dtype=torch.float32))
        self.register_buffer("lambda_loop", torch.full((), 0.002, dtype=torch.float32))

        # 步内临时统计（non-persistent，在 post_step 单次融合 all_reduce 并清零）
        self.register_buffer("_step_loop_depth_sum", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_tok_cnt", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_h_sum", torch.zeros(d, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_h_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_dh_sum", torch.zeros(d, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_rel_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_z0_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_sq_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_zr_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_g_ce_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_w_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_num", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_loop_gc_den", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_depth_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_num", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_core_active_den", torch.zeros(3, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_loop_gate_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)

        # 5. Core: L3 (唯一 SlotMHA v4 + VOI) -> DynPKM #2 -> L4-L6 (3L KDA+ v4 + Core MoE)
        self.core = nn.ModuleList([
            LoopOmniV4Block(
                cfg,
                attn_kind=("slot_mha" if i == 0 else "kda_plus"),
                is_core=True,
            )
            for i in range(cfg.core_layers)
        ])

        # 6. Waking Coda: 纯读出 KDA+ + PC MoE -> norm_f -> tied lm_head
        self.coda = nn.ModuleList([
            LoopOmniV4Block(cfg, attn_kind="kda_plus", is_core=False)
            for _ in range(cfg.coda_layers)
        ])
        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        # 7. 全局共享双层 V3DynPKM
        if cfg.pkm_grid > 0:
            self.dyn_pkm: DynPKM | None = V3DynPKM(
                d,
                k_grid=cfg.pkm_grid,
                key_dim=cfg.pkm_key_dim,
                val_dim=cfg.pkm_val_dim,
                topk=cfg.pkm_topk,
                n_heads=2,
                bias_lr=cfg.pkm_bias_lr,
                bias_clamp=cfg.pkm_bias_clamp,
                init_scale=beta_dl,
            )
        else:
            self.dyn_pkm = None

        with torch.no_grad():
            for blk_list in (self.prelude, self.core, self.coda):
                for blk in blk_list:
                    nn.init.normal_(blk.moe.w_gate, mean=0.0, std=0.02)
                    nn.init.normal_(blk.moe.w_up, mean=0.0, std=0.02)
                    nn.init.normal_(blk.moe.w_down, mean=0.0, std=0.02)
            if self.dyn_pkm is not None:
                nn.init.normal_(self.dyn_pkm.k1, mean=0.0, std=0.02)
                nn.init.normal_(self.dyn_pkm.k2, mean=0.0, std=0.02)

        # 8. 蝶形双翼睡眠（SleepPrelude 2L + SleepCoda 2L + norm_sleep + 5 控制头 = 11,816,462 参）
        sleep_mlp_dim = int(cfg.sleep_mlp_mult) * d
        self.sleep_prelude = nn.ModuleList([
            SleepTransformerBlock(
                d, H, dh, mlp_dim=sleep_mlp_dim, rope_base=cfg.sleep_rope_base,
                zero_init_residual=True, init_scale=0.0,
            )
            for _ in range(cfg.sleep_layers)
        ])
        self.sleep_coda = nn.ModuleList([
            SleepTransformerBlock(
                d, H, dh, mlp_dim=sleep_mlp_dim, rope_base=cfg.sleep_rope_base,
                zero_init_residual=False, init_scale=beta_dl,
            )
            for _ in range(cfg.sleep_layers)
        ])
        self.norm_sleep = AnchorRMSNorm(d, init_scale=1.0)
        self.sleep_w_teach = nn.Linear(d, d, bias=False)
        self.sleep_w_obs = nn.Linear(d, 1, bias=True)
        self.sleep_w_distill = nn.Linear(d, 1, bias=True)
        self.sleep_w_plast = nn.Linear(d, 6, bias=True)
        self.sleep_w_decay = nn.Linear(d, 6, bias=True)

        self.register_buffer("_opt_step", torch.zeros((), dtype=torch.long))
        self.last_probes: dict[str, torch.Tensor] = {}
        self.last_kda_carry: dict[str, Any] | None = None

        self._kda_modules: tuple[KDAPlusAttentionV4, ...] = tuple(
            m for m in self.modules() if isinstance(m, KDAPlusAttentionV4)
        )
        self._slot_modules: tuple[SlotPyramidAttentionV4, ...] = tuple(
            m for m in self.modules() if isinstance(m, SlotPyramidAttentionV4)
        )
        self._moe_modules: tuple[V3IsoExpMoE, ...] = tuple(
            m for m in self.modules() if isinstance(m, V3IsoExpMoE)
        )
        self._pkm_modules: tuple[DynPKM, ...] = tuple(
            m for m in self.modules() if isinstance(m, DynPKM)
        )

        self.sync_stage_trainable_flags()
        if cfg.fp8_core_moe_and_head:
            self.enable_fp8()

    # ----- 辅助属性、阶段控制、初始化与参数账本 -----

    def alpha_loop(self) -> torch.Tensor:
        return loop_alpha(self.raw_alpha_loop)

    def loop_depth_slope(self) -> torch.Tensor:
        return loop_depth_slope(self.w_loop_meta)

    def loop_r0_bias(self) -> torch.Tensor:
        return loop_r0_bias(self.w_loop_meta)

    def w_beta_loop(self) -> torch.Tensor:
        return loop_beta_weight(self.raw_w_beta_loop)

    def _resolve_geo_thresholds(
        self,
        *,
        eff_beta_cold: float,
        beta_hot: float,
        beta_bw: float,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return resolve_geo_thresholds(
            self.tau_cold, self.tau_hot, self.tau_bw,
            eff_beta_cold=eff_beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )

    @property
    def ckpt_mode(self) -> str:
        if self._ckpt_mode_override is not None:
            return self._ckpt_mode_override
        if self.cfg.ckpt_mode != "none":
            return self.cfg.ckpt_mode
        return "all" if self.cfg.grad_checkpoint else "none"

    def set_ckpt_mode(self, mode: str) -> None:
        if mode not in _VALID_CKPT_MODES:
            raise ValueError(f"非法 ckpt_mode={mode!r}，必须为 {_VALID_CKPT_MODES} 之一")
        self._ckpt_mode_override = mode
        if mode in ("none", "kda", "all", "deep3", "kda+deep3"):
            self.cfg.ckpt_mode = mode
        self.cfg.grad_checkpoint = (mode != "none")

    def set_bos_id(self, bos_id: int | None) -> None:
        self.cfg.bos_id = int(bos_id) if bos_id is not None else None

    def enable_fp8(self) -> None:
        """选择性 FP8：仅开启 Core MoE (64×256) 与 lm_head 的 FP8，其余层保 BF16/FP32。"""
        for blk in self.core:
            blk.moe.use_fp8 = True
        self.lm_head.use_fp8 = True
        self.matmul_fp8 = True

    set_selective_fp8 = enable_fp8

    def sync_stage_trainable_flags(self) -> None:
        """按阶段开关冻结当前阶段不执行的子模块，严防 DDP find_unused_parameters=False 报错。"""
        mm_on = bool(self.cfg.enable_multimodal)
        for mod in (self.vision_stem, self.audio_stem, self.vis_norm, self.aud_norm):
            for p in mod.parameters():
                p.requires_grad_(mm_on)

        skip_on = bool(self.cfg.enable_core_skip)
        for mod in (self.skip_norm, self.w_loop):
            for p in mod.parameters():
                p.requires_grad_(skip_on)
        self.w_loop_meta.requires_grad_(skip_on)
        self.raw_alpha_loop.requires_grad_(skip_on)
        self.raw_w_beta_loop.requires_grad_(skip_on)

        raw_on = bool(self.cfg.enable_raw_expand)
        for p in self.w_raw_mqa.parameters():
            p.requires_grad_(raw_on)
        for p in self.k_raw_norm.parameters():
            p.requires_grad_(raw_on)
        for sm in self._slot_modules:
            for p in (sm.q_raw_proj, sm.theta_raw, sm.beta0, sm.beta1):
                p.requires_grad_(raw_on)
            for p in sm.g_raw.parameters():
                p.requires_grad_(raw_on)
            for p in sm.raw_norm.parameters():
                p.requires_grad_(raw_on)

        sleep_on = bool(self.cfg.enable_sleep)
        for mod in (
            self.sleep_prelude,
            self.sleep_coda,
            self.norm_sleep,
            self.sleep_w_teach,
            self.sleep_w_obs,
            self.sleep_w_distill,
            self.sleep_w_plast,
            self.sleep_w_decay,
        ):
            for p in mod.parameters():
                p.requires_grad_(sleep_on)

    def set_stage_flags(
        self,
        *,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        enable_multimodal: bool | None = None,
        enable_sleep: bool | None = None,
    ) -> None:
        if enable_slot_compression is not None:
            self.cfg.enable_slot_compression = bool(enable_slot_compression)
        if enable_core_skip is not None:
            self.cfg.enable_core_skip = bool(enable_core_skip)
        if enable_raw_expand is not None:
            self.cfg.enable_raw_expand = bool(enable_raw_expand)
        if enable_l2_fetch_gate is not None:
            self.cfg.enable_l2_fetch_gate = bool(enable_l2_fetch_gate)
        if enable_adaptive_l2_pages is not None:
            self.cfg.enable_adaptive_l2_pages = bool(enable_adaptive_l2_pages)
            for sm in self._slot_modules:
                sm.enable_adaptive_l2_pages = bool(enable_adaptive_l2_pages)
        if enable_multimodal is not None:
            self.cfg.enable_multimodal = bool(enable_multimodal)
        if enable_sleep is not None:
            self.cfg.enable_sleep = bool(enable_sleep)
        self.sync_stage_trainable_flags()

    def init_weights(self) -> None:
        n_eff = max(1, self.cfg.n_eff_layers)
        res_std = 0.02 / math.sqrt(2.0 * n_eff)
        init_raw_wb = math.log(math.e - 1.0)

        for name, p in self.named_parameters():
            if name == "wte.weight":
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name == "lm_head.weight" and not self.cfg.tie_embeddings:
                nn.init.normal_(p, mean=0.0, std=0.001)
            elif "norm" in name and name.endswith(".weight"):
                nn.init.zeros_(p)
            elif "q_conv" in name or "k_conv" in name or "v_conv" in name:
                continue
            elif name.endswith(".a_log"):
                with torch.no_grad():
                    p.copy_(_kda_v4_init_a_log(self.cfg.n_head, dtype=p.dtype, device=p.device))
            elif name.endswith(".a_bias"):
                with torch.no_grad():
                    p.copy_(_kda_v4_init_dt_bias(self.cfg.n_head, self.cfg.head_dim, dtype=p.dtype, device=p.device))
            elif name.endswith(".w_dt") or name.endswith(".w_n"):
                nn.init.constant_(p, -3.0)
            elif name.endswith(".dt_scale") or name.endswith(".ssmax_gamma"):
                nn.init.zeros_(p)
            elif name.endswith(".sink_sigma") or name.endswith(".theta_raw"):
                nn.init.constant_(p, -2.0)
            elif name.endswith(".beta0") or name.endswith(".beta1"):
                nn.init.ones_(p)
            elif ("conv_stem.conv" in name or "conv_stem.proj" in name or "audio_stem.conv" in name) and name.endswith(".weight"):
                nn.init.kaiming_normal_(p, mode="fan_out", nonlinearity="relu")
            elif (
                name.endswith("wo.weight")
                or name.endswith("w_s_down.weight")
                or name.endswith("w_down")
                or name.endswith("v_out.weight")
            ):
                nn.init.normal_(p, mean=0.0, std=res_std)
            elif name.endswith(".bias"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

        with torch.no_grad():
            init_raw_alpha = math.log(math.exp(0.35) - 1.0)
            nn.init.normal_(self.w_loop.weight, mean=0.0, std=0.5)
            self.w_loop_meta[0] = 0.0
            self.w_loop_meta[1] = 0.3
            self.w_loop_meta[2] = 0.65
            self.raw_alpha_loop.fill_(init_raw_alpha)
            self.raw_w_beta_loop.fill_(init_raw_wb)

            self.b_ctrl_loop.fill_(1.6)
            self.tau_cold.fill_(1.0)
            self.tau_hot.fill_(1.0)
            self.tau_bw.fill_(-1.5)
            self.loop_h_mean_ema.zero_()
            self.loop_dh_mean_ema.zero_()
            self.loop_rel_mean_ema.zero_()
            self.loop_z0_mean_ema.zero_()
            self.loop_z0_var_ema.fill_(1.0)
            self.loop_zr_mean_ema.zero_()
            self.loop_zr_var_ema.fill_(1.0)
            self.loop_g_ce_ema.zero_()
            self.loop_g_c_ema.fill_(0.5)
            self.lambda_loop.fill_(0.002)

            for sm in self._slot_modules:
                sm.k_var_ema.fill_(float(2 * sm.head_dim))
                sm.slot_var_ema.fill_(float(2 * sm.head_dim))

            nn.init.zeros_(self.sleep_w_teach.weight)
            nn.init.normal_(self.sleep_w_obs.weight, mean=0.0, std=0.02)
            assert self.sleep_w_obs.bias is not None
            self.sleep_w_obs.bias.fill_(0.5)
            nn.init.normal_(self.sleep_w_distill.weight, mean=0.0, std=0.02)
            assert self.sleep_w_distill.bias is not None
            self.sleep_w_distill.bias.fill_(-0.3)
            nn.init.normal_(self.sleep_w_plast.weight, mean=0.0, std=0.02)
            assert self.sleep_w_plast.bias is not None
            self.sleep_w_plast.bias.fill_(-0.8)
            nn.init.normal_(self.sleep_w_decay.weight, mean=0.0, std=0.02)
            assert self.sleep_w_decay.bias is not None
            self.sleep_w_decay.bias.fill_(-2.5)

        if self.dyn_pkm is not None:
            with torch.no_grad():
                self.dyn_pkm.log_scale.fill_(math.log(4.0))
                nn.init.zeros_(self.dyn_pkm.read_gate.bias)
                self.dyn_pkm.bias1.zero_()
                self.dyn_pkm.bias2.zero_()
                self.dyn_pkm.slot_bias.zero_()
                self.dyn_pkm.q_mean_pre.zero_()
                self.dyn_pkm.q_mean_core.zero_()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

    def param_ledger(self) -> dict[str, int]:
        """按规格书 §2.1 口径精确汇总各模块唯一参数量（用于自动校验 211,830,213）。"""
        seen: set[int] = set()

        def _cnt(*mods_or_params: nn.Module | nn.Parameter | None) -> int:
            tot = 0
            for item in mods_or_params:
                if item is None:
                    continue
                if isinstance(item, nn.Parameter):
                    if id(item) not in seen:
                        seen.add(id(item))
                        tot += item.numel()
                else:
                    for p in item.parameters():
                        if id(p) not in seen:
                            seen.add(id(p))
                            tot += p.numel()
            return tot

        emb = _cnt(self.wte, self.lm_head)
        vis = _cnt(self.vision_stem)
        aud = _cnt(self.audio_stem)
        kda = _cnt(*self._kda_modules)
        slot_all = _cnt(*self._slot_modules, self.w_raw_mqa, self.k_raw_norm)
        pc_moe = _cnt(*(b.moe for b in self.prelude), *(b.moe for b in self.coda))
        core_moe = _cnt(*(b.moe for b in self.core))
        pkm = _cnt(self.dyn_pkm)
        sleep = _cnt(
            self.sleep_prelude,
            self.sleep_coda,
            self.norm_sleep,
            self.sleep_w_teach,
            self.sleep_w_obs,
            self.sleep_w_distill,
            self.sleep_w_plast,
            self.sleep_w_decay,
        )
        norms_and_loop = _cnt(
            *(b.pre_attn_norm for b in (*self.prelude, *self.core, *self.coda)),
            *(b.post_attn_norm for b in (*self.prelude, *self.core, *self.coda)),
            *(b.pre_mlp_norm for b in (*self.prelude, *self.core, *self.coda)),
            *(b.post_mlp_norm for b in (*self.prelude, *self.core, *self.coda)),
            self.text_norm, self.vis_norm, self.aud_norm, self.prelude_norm, self.skip_norm, self.norm_f,
            self.w_loop, self.w_loop_meta, self.raw_alpha_loop, self.raw_w_beta_loop,
        )
        total = self.num_params()
        return {
            "total": total,
            "non_emb": total - emb,
            "waking": total - sleep,
            "sleep": sleep,
            "emb": emb,
            "vision": vis,
            "audio": aud,
            "kda": kda,
            "slot_and_raw": slot_all,
            "pc_moe": pc_moe,
            "core_moe": core_moe,
            "dyn_pkm": pkm,
            "norms_and_loop": norms_and_loop,
        }

    # ----- 四维预算目标、一阶控制器与单次融合 DDP 归约（委托 nn.loop_gate） -----

    def _budget_targets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_coda_slot = sum(1 for blk in self.coda if isinstance(blk.attn, SlotPyramidAttentionV4))
        return compute_budget_targets(
            self._opt_step,
            self.cfg,
            n_slot=len(self._slot_modules),
            n_coda_slot=n_coda_slot,
        )

    def _post_step_reduction_items(self) -> list[tuple[torch.Tensor, bool]]:
        items: list[tuple[torch.Tensor, bool]] = [
            (self._step_loop_depth_sum, False),
            (self._step_loop_tok_cnt, False),
            (self._step_loop_h_sum, False),
            (self._step_loop_h_cnt, False),
            (self._step_loop_dh_sum, False),
            (self._step_loop_rel_sum, False),
            (self._step_loop_z0_sum, False),
            (self._step_loop_z0_sq_sum, False),
            (self._step_loop_z0_cnt, False),
            (self._step_loop_zr_sum, False),
            (self._step_loop_zr_sq_sum, False),
            (self._step_loop_zr_cnt, False),
            (self._step_loop_g_ce_sum, False),
            (self._step_loop_gc_w_sum, False),
            (self._step_loop_gc_num, False),
            (self._step_loop_gc_den, False),
        ]
        for sm in self._slot_modules:
            items.extend([
                (sm._step_k_step_sq_sum, False),
                (sm._step_k_step_cnt, False),
                (sm._step_slot_step_sq_sum, False),
                (sm._step_slot_step_cnt, False),
                (sm._step_nonforced_cnt, False),
                (sm._step_nonforced_hard, False),
                (sm._step_page_nonforced_cnt, False),
                (sm._step_page_nonforced_hard, False),
                (sm._step_page_tok_cnt, False),
                (sm._step_fetch_cnt, False),
                (sm._step_fetch_hard, False),
                (sm._step_bw_slots_sum, False),
                (sm._step_bw_tok_cnt, False),
            ])
        for m in self._moe_modules:
            items.append((m._step_counts, True))
        for pkm in self._pkm_modules:
            items.extend([
                (pkm._step_k1_counts, False),
                (pkm._step_k2_counts, False),
                (pkm._step_slot_counts, False),
                (pkm._step_q_pre_sum, False),
                (pkm._step_q_pre_cnt, False),
                (pkm._step_q_core_sum, False),
                (pkm._step_q_core_cnt, False),
            ])
        return items

    @torch.no_grad()
    def reset_dual_step_counters(self) -> None:
        """清零全部步内累计缓冲（含拆分 r=0/r>=1 LoopGate 统计与 SlotMHA 步进方差/冷/热/带宽统计）。"""
        for buf in (
            self._step_loop_depth_sum, self._step_loop_tok_cnt, self._step_loop_h_sum, self._step_loop_h_cnt,
            self._step_loop_dh_sum, self._step_loop_rel_sum, self._step_loop_z0_sum, self._step_loop_z0_sq_sum,
            self._step_loop_z0_cnt, self._step_loop_zr_sum, self._step_loop_zr_sq_sum, self._step_loop_zr_cnt,
            self._step_loop_g_ce_sum, self._step_loop_gc_w_sum, self._step_loop_gc_num, self._step_loop_gc_den,
        ):
            buf.zero_()
        for sm in self._slot_modules:
            for buf in (
                sm._step_k_step_sq_sum, sm._step_k_step_cnt, sm._step_slot_step_sq_sum, sm._step_slot_step_cnt,
                sm._step_nonforced_cnt, sm._step_nonforced_hard, sm._step_page_nonforced_cnt,
                sm._step_page_nonforced_hard, sm._step_page_tok_cnt, sm._step_fetch_cnt,
                sm._step_fetch_hard, sm._step_bw_slots_sum, sm._step_bw_tok_cnt,
            ):
                buf.zero_()

    @torch.no_grad()
    def update_dual_lambdas(self, lr_mult: float = 1.0) -> None:
        """零 `.item()` 同步一阶无振荡控制器更新（完全解耦于 `lr_mult`，含拆分 LoopGate + 三轴几何阈值 + 步进方差 EMA）。"""
        _ = lr_mult
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()
        if self.cfg.enable_core_skip:
            update_split_loop_gate_controller(
                t_comp=T_comp,
                b_ctrl_loop=self.b_ctrl_loop,
                loop_h_mean_ema=self.loop_h_mean_ema,
                loop_dh_mean_ema=self.loop_dh_mean_ema,
                loop_rel_mean_ema=self.loop_rel_mean_ema,
                loop_z0_mean_ema=self.loop_z0_mean_ema,
                loop_z0_var_ema=self.loop_z0_var_ema,
                loop_zr_mean_ema=self.loop_zr_mean_ema,
                loop_zr_var_ema=self.loop_zr_var_ema,
                loop_g_ce_ema=self.loop_g_ce_ema,
                loop_g_c_ema=self.loop_g_c_ema,
                lambda_loop=self.lambda_loop,
                step_depth_sum=self._step_loop_depth_sum,
                step_tok_cnt=self._step_loop_tok_cnt,
                step_h_sum=self._step_loop_h_sum,
                step_h_cnt=self._step_loop_h_cnt,
                step_dh_sum=self._step_loop_dh_sum,
                step_rel_sum=self._step_loop_rel_sum,
                step_z0_sum=self._step_loop_z0_sum,
                step_z0_sq_sum=self._step_loop_z0_sq_sum,
                step_z0_cnt=self._step_loop_z0_cnt,
                step_zr_sum=self._step_loop_zr_sum,
                step_zr_sq_sum=self._step_loop_zr_sq_sum,
                step_zr_cnt=self._step_loop_zr_cnt,
                step_g_ce_sum=self._step_loop_g_ce_sum,
                step_gc_w_sum=self._step_loop_gc_w_sum,
                step_gc_num=self._step_loop_gc_num,
                step_gc_den=self._step_loop_gc_den,
            )
        update_geo_memory_controllers(
            self._slot_modules,
            n_head=self.cfg.n_head,
            enable_slot_compression=bool(self.cfg.enable_slot_compression),
            enable_l2_fetch_gate=bool(self.cfg.enable_l2_fetch_gate),
            enable_adaptive_l2_pages=bool(self.cfg.enable_adaptive_l2_pages),
            t_cold=T_cold,
            t_hot=T_hot,
            t_bw=T_bw,
            tau_cold=self.tau_cold,
            tau_hot=self.tau_hot,
            tau_bw=self.tau_bw,
        )

    @torch.no_grad()
    def post_step(
        self,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        """步末零 `.item()` 同步一阶控制器与因果 EMA 更新（DDP 下仅 1 次融合 all_reduce）。"""
        self._opt_step.add_(1)
        lr_m = max(float(lr_mult), 0.0)
        if reduce_fn is not None:
            fused_reduce_tensors(self._post_step_reduction_items(), reduce_fn)
        self.update_dual_lambdas(lr_mult=lr_m)
        for m in self._moe_modules:
            m.update_bias(reduce_fn=None)
        for pkm in self._pkm_modules:
            pkm.update_bias()
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    def refresh_bf16_shadows(self) -> None:
        refresh_all_bf16_shadows(self, dtype=self.compute_dtype)

    @contextmanager
    def eval_bf16_cache(self):
        """推理期临时缓存 BF16Linear / wte 低精度权重副本，退出时彻底释放。"""
        cached_mods: list[BF16Linear] = []
        had_wte = hasattr(self, "_eval_wte_cache")
        dt = self.compute_dtype
        try:
            if dt in (torch.bfloat16, torch.float16) and not torch.is_grad_enabled():
                for m in self.modules():
                    if isinstance(m, BF16Linear):
                        m._eval_w_cache = m.weight.detach().to(dtype=dt)
                        m._eval_b_cache = m.bias.detach().to(dtype=dt) if m.bias is not None else None
                        cached_mods.append(m)
                if self.wte.weight.dtype != dt:
                    self._eval_wte_cache = self.wte.weight.detach().to(dtype=dt)
            yield
        finally:
            for m in cached_mods:
                if hasattr(m, "_eval_w_cache"):
                    delattr(m, "_eval_w_cache")
                if hasattr(m, "_eval_b_cache"):
                    delattr(m, "_eval_b_cache")
            if (not had_wte) and hasattr(self, "_eval_wte_cache"):
                delattr(self, "_eval_wte_cache")

    # ----- 内部子块执行器 -----

    def _dummy_tie(self, ref: torch.Tensor, *mods_or_params: nn.Module | nn.Parameter) -> torch.Tensor:
        if not torch.is_grad_enabled():
            return ref.new_zeros((), dtype=ref.dtype)
        acc = ref.new_zeros((), dtype=torch.float32)
        for item in mods_or_params:
            if isinstance(item, nn.Parameter):
                if item.requires_grad:
                    acc = acc + item.float().sum() * 0.0
            else:
                for p in item.parameters():
                    if p.requires_grad:
                        acc = acc + p.float().sum() * 0.0
        return acc.to(dtype=ref.dtype)

    def _run_kda(
        self,
        blk: LoopOmniV4Block,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        dt_phys: torch.Tensor | None = None,
        dn_skip: torch.Tensor | None = None,
        c_t: torch.Tensor | None = None,
        m_fwd_mask: torch.Tensor | None = None,
        q_zero_mask: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        dwconv_state: torch.Tensor | None = None,
        return_final_state: bool = False,
        return_final_conv_state: bool = False,
        stk_dw_accum: dict[str, Any] | None = None,
        lin_dw_accums: dict[str, dict[str, Any]] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
        valid_lens: torch.Tensor | None = None,
    ):
        assert isinstance(blk.attn, KDAPlusAttentionV4)
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        if mode in ("all", "kda", "kda+deep3"):
            first_call = [True]
            captured: list[torch.Tensor | None] = [None, None]
            want_st = bool(return_final_state or record_stats)
            want_cst = bool(return_final_conv_state)

            def _kda_fn(
                x_in: torch.Tensor,
                init_s_arg: torch.Tensor | None,
                init_dw_arg: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                is_first = first_call[0]
                rec = is_first and record_stats
                first_call[0] = False
                res_k = blk.attn(
                    x_in,
                    reset_mask=reset_mask,
                    dt_phys=dt_phys,
                    dn_skip=dn_skip,
                    c_t=c_t,
                    m_fwd_mask=m_fwd_mask,
                    q_zero_mask=q_zero_mask,
                    initial_state=init_s_arg,
                    dwconv_state=init_dw_arg,
                    return_final_state=want_st,
                    return_final_conv_state=want_cst,
                    detach_final_state=True,
                    record_stats=rec,
                    stk_dw_accum=stk_dw_accum,
                    lin_dw_accums=lin_dw_accums,
                    valid_lens=valid_lens,
                )
                if want_cst:
                    o_t, eta_t, st_t, cst_t = res_k
                else:
                    o_t, eta_t, st_t = res_k
                    cst_t = None
                if is_first:
                    captured[0] = None if st_t is None else st_t.detach()
                    captured[1] = None if cst_t is None else cst_t.detach()
                return o_t, eta_t

            o_out, eta_out = grad_ckpt(_kda_fn, x, initial_state, dwconv_state, use_reentrant=False)
            if return_final_conv_state:
                return o_out, eta_out, captured[0], captured[1]
            if return_final_state:
                return o_out, eta_out, captured[0]
            return o_out, eta_out

        res = blk.attn(
            x,
            reset_mask=reset_mask,
            dt_phys=dt_phys,
            dn_skip=dn_skip,
            c_t=c_t,
            m_fwd_mask=m_fwd_mask,
            q_zero_mask=q_zero_mask,
            initial_state=initial_state,
            dwconv_state=dwconv_state,
            return_final_state=(return_final_state or record_stats),
            return_final_conv_state=return_final_conv_state,
            detach_final_state=True,
            record_stats=record_stats,
            stk_dw_accum=stk_dw_accum,
            lin_dw_accums=lin_dw_accums,
            valid_lens=valid_lens,
        )
        if return_final_conv_state or return_final_state:
            return res
        return res[0], res[1]

    def _run_dynpkm(
        self,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None,
        stage: str,
        core_step_idx: int | None = None,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self.dyn_pkm is not None
        pkm_extra: dict[str, Any] = {}
        if isinstance(self.dyn_pkm, V3DynPKM):
            if dw_accums is not None:
                pkm_extra["dw_accums"] = dw_accums
            if valid_mask is not None:
                pkm_extra["valid_mask"] = valid_mask
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        if (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep):
            first_call = [True]
            if delta_h_feat is None:
                def _fn_no_dh(h_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return self.dyn_pkm(h_in, delta_h_feat=None, stage=stage, record_stats=rec, **pkm_extra)
                return grad_ckpt(_fn_no_dh, x, use_reentrant=False)

            def _fn_dh(h_in: torch.Tensor, dh_in: torch.Tensor) -> torch.Tensor:
                rec = first_call[0] and record_stats
                first_call[0] = False
                return self.dyn_pkm(h_in, delta_h_feat=dh_in, stage=stage, record_stats=rec, **pkm_extra)
            return grad_ckpt(_fn_dh, x, delta_h_feat, use_reentrant=False)
        return self.dyn_pkm(x, delta_h_feat=delta_h_feat, stage=stage, record_stats=record_stats, **pkm_extra)

    def _run_moe(
        self,
        blk: LoopOmniV4Block,
        x: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        core_step_idx: int | None = None,
        dw_accum: dict[str, Any] | None = None,
        shared_dw_accum: dict[str, Any] | None = None,
        allow_ckpt: bool = True,
        record_stats: bool = True,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mn = blk.pre_mlp_norm(x)
        can_ckpt = self.training and torch.is_grad_enabled()
        mode = self.ckpt_mode if (allow_ckpt and can_ckpt) else "none"
        is_deep = core_step_idx is not None and core_step_idx >= 2
        if (mode == "all") or (mode in ("deep3", "kda+deep3") and is_deep):
            first_call = [True]
            if delta_h_feat is None:
                def _fn_no_dh(m_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return blk.moe(
                        m_in, delta_h_feat=None, record_stats=rec,
                        dw_accum=dw_accum, shared_dw_accum=shared_dw_accum,
                        valid_mask=valid_mask,
                    )
                out = grad_ckpt(_fn_no_dh, mn, use_reentrant=False)
            else:
                def _fn_dh(m_in: torch.Tensor, dh_in: torch.Tensor) -> torch.Tensor:
                    rec = first_call[0] and record_stats
                    first_call[0] = False
                    return blk.moe(
                        m_in, delta_h_feat=dh_in, record_stats=rec,
                        dw_accum=dw_accum, shared_dw_accum=shared_dw_accum,
                        valid_mask=valid_mask,
                    )
                out = grad_ckpt(_fn_dh, mn, delta_h_feat, use_reentrant=False)
        else:
            out = blk.moe(
                mn, delta_h_feat=delta_h_feat, record_stats=record_stats,
                dw_accum=dw_accum, shared_dw_accum=shared_dw_accum,
                valid_mask=valid_mask,
            )
        pm = blk.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)

    def _project_logits(self, out_h: torch.Tensor) -> torch.Tensor:
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if self.cfg.tie_embeddings:
            wte_c = (
                wte_cached
                if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                else self.wte.weight.to(dtype=out_h.dtype)
            )
            return F.linear(out_h, wte_c)
        return self.lm_head(out_h)

    # ----- Waking Prelude 独立入口 -----

    def forward_waking_prelude(
        self,
        idx: torch.Tensor,
        *,
        modality_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        enable_multimodal: bool | None = None,
        record_stats: bool = True,
        capture_kda_states: bool = False,
        kda_carry_state: dict[str, Any] | None = None,
        carry_bool: torch.Tensor | None = None,
        collect_kda_carry: bool = False,
    ) -> dict[str, Any]:
        """执行多模态前端 + Waking Prelude (`L0..L2 KDA+`，`DynPKM #1` 挂在 `pkm_pre_idx` → `prelude_norm`)，返回统一语义流 `e_t` 与 `eta_l1`。"""
        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)
        has_carry = bool(kda_carry_state)

        if modality_id is None:
            modality_id = torch.zeros((B, T), dtype=torch.uint8, device=dev)
        if doc_id is None:
            if reset_mask is None and self.cfg.bos_id is not None:
                reset_mask = (idx == self.cfg.bos_id)
            if reset_mask is not None:
                doc_id = reset_mask.to(torch.int32).cumsum(dim=1)
            else:
                doc_id = torch.zeros((B, T), dtype=torch.int32, device=dev)
        if reset_mask is None:
            if T == 0:
                reset_mask = torch.zeros((B, 0), dtype=torch.bool, device=dev)
            else:
                if has_carry:
                    r0 = (
                        (~carry_bool).unsqueeze(1)
                        if carry_bool is not None
                        else torch.zeros((B, 1), dtype=torch.bool, device=dev)
                    )
                else:
                    r0 = torch.ones((B, 1), dtype=torch.bool, device=dev)
                reset_mask = torch.cat([r0, doc_id[:, 1:] != doc_id[:, :-1]], dim=1)
        elif has_carry and carry_bool is not None and T > 0:
            r0 = reset_mask[:, 0].to(torch.bool) | (~carry_bool)
            reset_mask = torch.cat([r0.unsqueeze(1), reset_mask[:, 1:].to(torch.bool)], dim=1)
        if t_phys is None:
            t_phys = torch.zeros((B, T), dtype=torch.float32, device=dev)

        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x = self.text_norm(F.embedding(idx, wte_cached))
        else:
            x = self.text_norm(self.wte(idx).to(dtype=self.compute_dtype))
        ddp_zero = x.new_zeros(())

        vis_rms = x.new_zeros((), dtype=torch.float32)
        aud_rms = x.new_zeros((), dtype=torch.float32)
        has_vis_data = use_mm and (vision_patches is not None) and (vision_patches.numel() > 0)
        has_aud_data = use_mm and (audio_mels is not None) and (audio_mels.numel() > 0)

        if use_mm:
            x_flat = x.reshape(B * T, d)
            mod_flat = modality_id.reshape(B * T)
            if has_vis_data:
                vis_sel = (mod_flat == 1)
                if frame_id is not None:
                    b_ids = torch.arange(B, device=dev, dtype=torch.int64).unsqueeze(1).expand(B, T).reshape(-1)
                    f_flat = frame_id.reshape(-1).to(torch.int64)
                    fg_vis = (b_ids[vis_sel] * 1_000_000_007) + f_flat[vis_sel]
                else:
                    fg_vis = None
                hp_vis = None if h_pos is None else h_pos.reshape(-1)[vis_sel]
                wp_vis = None if w_pos is None else w_pos.reshape(-1)[vis_sel]
                vis_raw = self.vision_stem(
                    vision_patches, h_pos=hp_vis, w_pos=wp_vis, frame_group_id=fg_vis, grid_hw=vision_grid_hw,
                )
                vis_feat = self.vis_norm(vis_raw.to(dtype=self.compute_dtype))
                vis_rms = vis_feat.detach().float().pow(2).mean().sqrt()
                vis_mask = vis_sel.unsqueeze(-1).expand(B * T, d)
                x_flat = x_flat.masked_scatter(vis_mask, vis_feat.reshape(-1, d))
            else:
                ddp_zero = ddp_zero + self._dummy_tie(x, self.vision_stem, self.vis_norm)

            if has_aud_data:
                aud_in = audio_mels.to(dtype=self.compute_dtype) if audio_mels.dtype != self.compute_dtype else audio_mels
                aud_feat = self.aud_norm(self.audio_stem(aud_in, audio_seg_id=audio_seg_id).to(dtype=self.compute_dtype))
                aud_rms = aud_feat.detach().float().pow(2).mean().sqrt()
                aud_mask = (mod_flat == 2).unsqueeze(-1).expand(B * T, d)
                x_flat = x_flat.masked_scatter(aud_mask, aud_feat.reshape(-1, d))
            else:
                ddp_zero = ddp_zero + self._dummy_tie(x, self.audio_stem, self.aud_norm)
            x = x_flat.reshape(B, T, d)

        same_doc_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=dev), doc_id[:, 1:] == doc_id[:, :-1]], dim=1
        )
        dt_full = torch.cat(
            [torch.zeros((B, 1), dtype=torch.float32, device=dev), (t_phys[:, 1:] - t_phys[:, :-1]).clamp_min(0.0)],
            dim=1,
        )
        dt_full = torch.where(same_doc_full, dt_full, torch.zeros_like(dt_full))

        kda_pre_states: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
        kda_pre_carry: dict[str, dict[str, torch.Tensor]] = {}
        eta_l1 = torch.zeros((B, T, self.cfg.n_head), dtype=torch.float32, device=dev)
        want_pre_carry = bool(capture_kda_states or collect_kda_carry)

        pkm_pre_idx = max(0, len(self.prelude) - 2)
        for pi, blk in enumerate(self.prelude):
            xn = blk.pre_attn_norm(x)
            init_s_raw, init_dw_raw = _extract_kda_carry_entry(kda_carry_state, f"prelude.{pi}", pi, loop_r=0)
            init_s_p, init_dw_p = _mask_kda_carry_pair(
                init_s_raw, init_dw_raw, carry_bool, B=B, device=dev, conv_dtype=xn.dtype
            )
            if want_pre_carry:
                a_out, eta_p, st_p, cst_p = self._run_kda(
                    blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_p, dwconv_state=init_dw_p,
                    return_final_state=True, return_final_conv_state=True,
                    allow_ckpt=(not capture_kda_states), record_stats=record_stats,
                )
                if capture_kda_states:
                    kda_pre_states.append((st_p, cst_p))
                if collect_kda_carry and st_p is not None and cst_p is not None:
                    kda_pre_carry[f"prelude.{pi}"] = {"S": st_p.detach(), "dwconv": cst_p.detach()}
            else:
                a_out, eta_p = self._run_kda(
                    blk, xn, reset_mask=reset_mask, dt_phys=dt_full,
                    initial_state=init_s_p, dwconv_state=init_dw_p,
                    record_stats=record_stats,
                )
            pa = blk.post_attn_norm
            x = fused_residual_anchor_rmsnorm(x, a_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            x = self._run_moe(blk, x, delta_h_feat=None, record_stats=record_stats)
            if pi == pkm_pre_idx and self.dyn_pkm is not None:
                x = self._run_dynpkm(x, delta_h_feat=None, stage="prelude", record_stats=record_stats)
            if pi == len(self.prelude) - 1:
                eta_l1 = eta_p

        return {
            "e_anchor": self.prelude_norm(x),
            "eta_l1": eta_l1,
            "doc_id": doc_id,
            "reset_mask": reset_mask,
            "modality_id": modality_id,
            "t_phys": t_phys,
            "dt_full": dt_full,
            "ddp_zero": ddp_zero,
            "vis_rms": vis_rms,
            "aud_rms": aud_rms,
            "has_mm_data": (has_vis_data or has_aud_data),
            "kda_pre_states": kda_pre_states,
            "kda_pre_carry": kda_pre_carry,
        }

    # ----- 共享 Core 循环执行器（清醒前向、睡眠前向、流式 prefill 共用一套数学）-----

    def _run_core(
        self,
        e_anchor: torch.Tensor,
        eta_l1: torch.Tensor,
        *,
        k_raw: torch.Tensor | None,
        v_raw: torch.Tensor | None,
        doc_id: torch.Tensor,
        reset_mask: torch.Tensor,
        modality_id: torch.Tensor,
        t_phys: torch.Tensor,
        dt_full: torch.Tensor,
        use_slot_comp: bool,
        use_core_skip: bool,
        use_raw_exp: bool,
        use_l2_fetch: bool,
        use_adaptive_l2: bool = True,
        raw_group_size: int | None,
        R_max: int,
        beta_compute: float,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        lb_tensor: torch.Tensor,
        tau_cold_tensor: torch.Tensor | float,
        tau_hot_tensor: torch.Tensor | float,
        tau_bw_tensor: torch.Tensor | float,
        b_scale: float = 1.0,
        record_stats: bool,
        capture_state_dict: dict[str, Any] | None = None,
        kda_carry_state: dict[str, Any] | None = None,
        carry_bool: torch.Tensor | None = None,
        collect_kda_carry: bool = False,
    ) -> dict[str, Any]:
        B, T, d = e_anchor.shape
        dev = e_anchor.device
        H = self.cfg.n_head
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        is_capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        has_carry = bool(kda_carry_state)
        cum_rst = reset_mask.to(torch.int32).cumsum(dim=1) if has_carry else None
        n_core_kda = len(self.core) - 1
        core_carry_loops: list[dict[int, tuple[torch.Tensor | None, torch.Tensor | None]]] = [
            {} for _ in range(n_core_kda)
        ]

        l2_blk = self.core[0]
        assert isinstance(l2_blk.attn, SlotPyramidAttentionV4)
        l5_idx = len(self.core) - 1

        kv_scale_ref: list[float] = [1.0]
        core_slot_cache = l2_blk.attn.prepare_kv_cache(
            l2_blk.pre_attn_norm(e_anchor),
            eta_tilde=eta_l1,
            doc_id=doc_id,
            modality_id=modality_id,
            enable_slot_compression=use_slot_comp,
            enable_l2_pages=use_l2_fetch,
            enable_adaptive_l2=use_adaptive_l2,
            record_stats=record_stats,
            tau_cold=tau_cold_tensor,
            tau_hot=tau_hot_tensor,
            precompress=True,
            kv_grad_scale_ref=kv_scale_ref,
        )

        use_core_accum = bool(R_max > 1 and in_train_grad)
        init_rem = 0 if use_core_skip else R_max
        core_moe_accums = [
            {"remaining": init_rem, "g": None, "u": None, "d": None} if use_core_accum else None
            for _ in self.core
        ]
        core_shared_accums = [
            {"remaining": init_rem, "g": None, "u": None, "d": None}
            if (use_core_accum and blk.moe.d_shared > 0)
            else None
            for blk in self.core
        ]
        core_kda_accums = [
            (
                {
                    "stk": {"remaining": init_rem, "dw_qkv": None, "dw_gate": None, "db_beta": None},
                    "w_a2": {"remaining": init_rem, "dw": None, "db": None},
                    "wg2": {"remaining": init_rem, "dw": None, "db": None},
                    "wo": {"remaining": init_rem, "dw": None, "db": None},
                }
                if (use_core_accum and blk.attn_kind == "kda_plus")
                else None
            )
            for blk in self.core
        ]
        core_slot_accums = [
            (
                {
                    "qgg": {"remaining": init_rem, "dw": None, "dbs": None},
                    "wo": {"remaining": init_rem, "dw": None, "db": None},
                    "q_raw": {"remaining": init_rem, "dw": None},
                }
                if (use_core_accum and blk.attn_kind == "slot_mha")
                else None
            )
            for blk in self.core
        ]
        core_pkm_accums = (
            {
                "q_proj": {"remaining": init_rem, "dw": None, "db": None},
                "v_gate": {"remaining": init_rem, "dw": None, "db": None},
                "v_out": {"remaining": init_rem, "dw": None, "db": None},
            }
            if (use_core_accum and isinstance(self.dyn_pkm, V3DynPKM))
            else None
        )

        eps_probe = float(self.cfg.loop_explore_prob)
        ckpt_mode_cur = self.ckpt_mode if (in_train_grad and capture_state_dict is None) else "none"
        T_comp, _, _, _ = self._budget_targets()

        loop_budget_acc = e_anchor.new_zeros((), dtype=torch.float32)
        l2_bw_real_sum = e_anchor.new_zeros((), dtype=torch.float32)
        ddp_zero = e_anchor.new_zeros(())

        eff_lam_l = float(beta_compute) * self.lambda_loop
        tau_bw_t = (
            tau_bw_tensor
            if torch.is_tensor(tau_bw_tensor)
            else self.tau_bw.new_tensor(float(tau_bw_tensor))
        )

        h_post_core = e_anchor
        token_depth_policy = torch.zeros((B, T), dtype=torch.float32, device=dev)
        token_depth_raw = torch.zeros((B, T), dtype=torch.float32, device=dev)
        entered_real_0 = torch.zeros((B, T), dtype=torch.bool, device=dev)
        eta_l5_last = eta_l1.clone()

        alive_orig_pos = torch.arange(T, dtype=torch.int64, device=dev).unsqueeze(0).expand(B, T)
        alive_valid = torch.ones((B, T), dtype=torch.bool, device=dev)
        alive_is_full = True
        h_alive = e_anchor
        dh_alive = torch.zeros_like(e_anchor)
        doc_alive = doc_id
        t_phys_alive = t_phys

        sat_num = e_anchor.new_zeros((), dtype=torch.float32)
        ambig_num = e_anchor.new_zeros((), dtype=torch.float32)
        gate_den = e_anchor.new_zeros((), dtype=torch.float32)

        steps_run = 0
        r0_run_tokens = 0
        total_run_tokens = 0
        h_loop1: torch.Tensor | None = None
        used_loop_meta = False

        sqrt_d = math.sqrt(float(d))
        alpha_l = self.alpha_loop()
        w_depth = self.loop_depth_slope()
        b_r0 = self.loop_r0_bias()
        w_h_unit = F.normalize(self.w_loop.weight[:, :d].float(), dim=-1, eps=1e-6)
        w_dh_unit = F.normalize(self.w_loop.weight[:, d:].float(), dim=-1, eps=1e-6)
        z0_std_inv = torch.rsqrt(self.loop_z0_var_ema.clamp_min(1e-4))
        zr_std_inv = torch.rsqrt(self.loop_zr_var_ema.clamp_min(1e-4))

        for r in range(R_max):
            T_alive = int(h_alive.size(1))
            if use_core_skip:
                if r > 0:
                    used_loop_meta = True
                u_r, s_raw, z_raw, h_n, dh_n, log1p_rel = compute_split_loop_gate_logits(
                    h_alive.detach(),
                    dh_alive.detach(),
                    r=r,
                    skip_norm=self.skip_norm,
                    w_h_unit=w_h_unit,
                    w_dh_unit=w_dh_unit,
                    w_loop_meta=self.w_loop_meta,
                    alpha_l=alpha_l,
                    w_depth=w_depth,
                    b_r0=b_r0,
                    b_ctrl_loop=self.b_ctrl_loop,
                    lb_term=lb_tensor,
                    loop_h_mean_ema=self.loop_h_mean_ema,
                    loop_dh_mean_ema=self.loop_dh_mean_ema,
                    loop_rel_mean_ema=self.loop_rel_mean_ema,
                    loop_z0_mean_ema=self.loop_z0_mean_ema,
                    z0_std_inv=z0_std_inv,
                    loop_zr_mean_ema=self.loop_zr_mean_ema,
                    zr_std_inv=zr_std_inv,
                    sqrt_d=sqrt_d,
                )
                p_r_bud = torch.sigmoid(u_r)
                ht_w = ht_survival_weight(r, eps=eps_probe, training_grad=in_train_grad)
                if in_train_grad:
                    loop_budget_acc = loop_budget_acc + (eff_lam_l * (p_r_bud / T_comp) * alive_valid.float() * ht_w).sum()

                if in_train_grad and record_stats:
                    record_split_loop_gate_step_stats(
                        r=r,
                        h_n=h_n,
                        dh_n=dh_n,
                        log1p_rel=log1p_rel,
                        z_raw=z_raw,
                        p_r_bud=p_r_bud,
                        alive_valid=alive_valid,
                        ht_w=ht_w,
                        t_comp=T_comp,
                        b_scale=b_scale,
                        total_tokens=B * T,
                        step_h_sum=self._step_loop_h_sum,
                        step_h_cnt=self._step_loop_h_cnt,
                        step_dh_sum=self._step_loop_dh_sum,
                        step_rel_sum=self._step_loop_rel_sum,
                        step_z0_sum=self._step_loop_z0_sum,
                        step_z0_sq_sum=self._step_loop_z0_sq_sum,
                        step_z0_cnt=self._step_loop_z0_cnt,
                        step_zr_sum=self._step_loop_zr_sum,
                        step_zr_sq_sum=self._step_loop_zr_sq_sum,
                        step_zr_cnt=self._step_loop_zr_cnt,
                        step_gc_num=self._step_loop_gc_num,
                        step_gc_w_sum=self._step_loop_gc_w_sum,
                    )
                    if u_r.requires_grad:
                        u_r_ce = u_r + 0.0
                        _gce_buf = self._step_loop_g_ce_sum

                        def _accum_loop_g_ce(g: torch.Tensor, _b: torch.Tensor = _gce_buf) -> None:
                            _b.add_((-g.detach().float()).sum())

                        u_r_ce.register_hook(_accum_loop_g_ce)
                        p_r_ce = torch.sigmoid(u_r_ce)
                    else:
                        p_r_ce = p_r_bud
                else:
                    p_r_ce = p_r_bud

                want, run_mask, m_fwd, m_r, next_keep = _symmetric_trapezoidal_ste(
                    p_r_ce, alive_valid, eps=eps_probe, training_grad=in_train_grad
                )
                ddp_zero = ddp_zero + (m_r.sum() * 0.0).to(dtype=e_anchor.dtype)

                with torch.no_grad():
                    sat_num.add_((((s_raw.detach().abs() / 4.0) > 2.0) & alive_valid).float().sum())
                    ambig_num.add_((((p_r_bud.detach() >= 0.4) & (p_r_bud.detach() <= 0.6)) & alive_valid).float().sum())
                    gate_den.add_(alive_valid.float().sum())
                    token_depth_policy.scatter_add_(1, alive_orig_pos, want.float() * ht_w)
                    token_depth_raw.scatter_add_(1, alive_orig_pos, want.float())
                    if r == 0:
                        entered_real_0 = want.clone()
            else:
                ht_w = 1.0
                want = alive_valid
                run_mask = alive_valid
                m_fwd = alive_valid.float()
                m_r = m_fwd
                next_keep = alive_valid
                with torch.no_grad():
                    token_depth_policy.scatter_add_(1, alive_orig_pos, alive_valid.float())
                    token_depth_raw.scatter_add_(1, alive_orig_pos, alive_valid.float())
                    if r == 0:
                        entered_real_0 = alive_valid.clone()

            counts_run = run_mask.sum(dim=1)
            if not is_capturing:
                counts_cpu = counts_run.tolist()
                T_run_raw = max(counts_cpu) if counts_cpu else 0
                n_run_tok = sum(counts_cpu)
                if T_run_raw == 0:
                    break
                if capture_state_dict is None and T_alive >= 256 and T_run_raw < T_alive:
                    T_run = min(T_alive, ((T_run_raw + 255) // 256) * 256)
                else:
                    T_run = T_run_raw
            else:
                T_run = T_alive
                n_run_tok = B * T_alive

            if is_capturing or (n_run_tok < B * T_alive):
                order_run: torch.Tensor | None = torch.argsort(run_mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_run]
                od = order_run.unsqueeze(-1).expand(B, T_run, d)
                h_run = h_alive.gather(1, od)
                dh_run = dh_alive.gather(1, od)
                run_orig_pos = alive_orig_pos.gather(1, order_run)
                doc_run = doc_alive.gather(1, order_run)
                t_phys_run = t_phys_alive.gather(1, order_run)
                next_keep_run = next_keep.gather(1, order_run)
                run_valid = torch.arange(T_run, device=dev).unsqueeze(0) < counts_run.unsqueeze(1)
                m_run = m_r.gather(1, order_run) * run_valid.float()
                m_fwd_run = m_fwd.gather(1, order_run) * run_valid.float()
                is_full = False
            else:
                order_run = None
                h_run, dh_run = h_alive, dh_alive
                run_orig_pos, doc_run, t_phys_run = alive_orig_pos, doc_alive, t_phys_alive
                next_keep_run, run_valid = next_keep, alive_valid
                m_run, m_fwd_run = m_r, m_fwd
                is_full = alive_is_full

            if is_full and not (in_train_grad and use_core_skip):
                run_idx_d: torch.Tensor | None = None
                reset_run = reset_mask
                dn_skip_run: torch.Tensor | None = None
                dt_run = dt_full
                qidx_run: torch.Tensor | None = None
            else:
                run_idx_d = None if is_full else run_orig_pos.unsqueeze(-1).expand(B, T_run, d)
                real_tok = (m_fwd_run > 0.5) & run_valid
                t_arange = torch.arange(T_run, device=dev, dtype=torch.int64).unsqueeze(0).expand(B, T_run)
                real_idx_cur = torch.where(real_tok, t_arange, torch.full_like(t_arange, -1))
                latest_real = torch.cummax(real_idx_cur, dim=1).values
                prev_real_idx = torch.cat(
                    [torch.full((B, 1), -1, dtype=torch.int64, device=dev), latest_real[:, :-1]], dim=1
                )
                has_prev_real = prev_real_idx >= 0
                prev_idx_safe = prev_real_idx.clamp_min(0)
                prev_doc = doc_run.gather(1, prev_idx_safe)
                prev_pos = run_orig_pos.gather(1, prev_idx_safe)
                prev_tp = t_phys_run.gather(1, prev_idx_safe)
                same_doc_real = has_prev_real & (doc_run == prev_doc) & run_valid
                if has_carry:
                    assert cum_rst is not None
                    first_seg_carried = (~has_prev_real) & (cum_rst.gather(1, run_orig_pos) == 0) & run_valid
                    reset_run = (~(same_doc_real | first_seg_carried)) & run_valid
                elif collect_kda_carry:
                    reset_run = (~same_doc_real) & run_valid
                else:
                    reset_run = (~same_doc_real)
                dn_skip_run = torch.where(
                    same_doc_real, (run_orig_pos - prev_pos).clamp_min(1), torch.ones_like(run_orig_pos),
                )
                dt_run = torch.where(
                    same_doc_real, (t_phys_run - prev_tp).clamp_min(0.0), torch.zeros_like(t_phys_run),
                )
                qidx_run = (
                    None
                    if is_full
                    else torch.where(
                        run_valid,
                        run_orig_pos.to(torch.int32),
                        run_orig_pos.new_full((), -1, dtype=torch.int32),
                    )
                )

            core_r_init_s: list[torch.Tensor | None] = []
            core_r_init_dw: list[torch.Tensor | None] = []
            if has_carry:
                for li in range(1, len(self.core)):
                    raw_s, raw_dw = _extract_kda_carry_entry(
                        kda_carry_state, f"core.{li}", len(self.prelude) + (li - 1), loop_r=r
                    )
                    ms, mdw = _mask_kda_carry_pair(
                        raw_s, raw_dw, carry_bool, B=B, device=dev, conv_dtype=h_run.dtype
                    )
                    core_r_init_s.append(ms)
                    core_r_init_dw.append(mdw)
            else:
                core_r_init_s = [None] * n_core_kda
                core_r_init_dw = [None] * n_core_kda
            vlens_run: torch.Tensor | None = None if is_full else counts_run

            valid_run_mask: torch.Tensor | None = None if is_full else run_valid
            do_whole_ckpt = (
                (ckpt_mode_cur == "all" and r >= 1)
                or (ckpt_mode_cur in ("deep3", "kda+deep3") and r >= 2)
            )
            eta_last_r: torch.Tensor | None = None
            need_l2_bw_out = bool(use_l2_fetch and record_stats)

            if do_whole_ckpt:
                l2_open_tok = core_slot_cache["compressed"].get("open_tok") if "compressed" in core_slot_cache else None
                first_it = [True]
                core_r_captured: list[tuple[torch.Tensor | None, torch.Tensor | None]] = [
                    (None, None) for _ in range(n_core_kda)
                ]
                want_core_carry = bool(collect_kda_carry)

                def _core_step_fn(
                    h_arg: torch.Tensor,
                    dh_arg: torch.Tensor,
                    m_arg: torch.Tensor,
                    mf_arg: torch.Tensor,
                    kr_arg: torch.Tensor | None,
                    vr_arg: torch.Tensor | None,
                    ot_arg: torch.Tensor | None,
                    tbw_arg: torch.Tensor,
                    *kda_inits: torch.Tensor | None,
                    _r: int = r,
                    _ht_w: float = ht_w,
                    _reset: torch.Tensor = reset_run,
                    _dt: torch.Tensor = dt_run,
                    _dn: torch.Tensor | None = dn_skip_run,
                    _qidx: torch.Tensor | None = qidx_run,
                    _valid: torch.Tensor | None = valid_run_mask,
                    _vlens: torch.Tensor | None = vlens_run,
                    _first: list[bool] = first_it,
                    _core_cap: list[tuple[torch.Tensor | None, torch.Tensor | None]] = core_r_captured,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    is_first = _first[0]
                    rec = is_first and record_stats
                    _first[0] = False
                    hi = h_arg
                    dhf = fused_soft_floor_norm_nvrtc(dh_arg, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_arg.dtype)
                    zi = hi

                    bw_out_i: dict[str, torch.Tensor] | None = {} if need_l2_bw_out else None
                    a2, _, vf_i = l2_blk.attn(
                        l2_blk.pre_attn_norm(zi),
                        kv_cache=core_slot_cache,
                        doc_id=doc_id,
                        k_raw=kr_arg,
                        v_raw=vr_arg,
                        query_indices=_qidx,
                        enable_slot_compression=use_slot_comp,
                        enable_raw_expand=use_raw_exp,
                        enable_l2_fetch_gate=use_l2_fetch,
                        tau_bw=tbw_arg,
                        raw_group_size=raw_group_size,
                        record_stats=rec,
                        record_slot_stats=(rec and _r == 0),
                        record_fetch_stats=rec,
                        kv_grad_scale=kv_scale_ref,
                        open_tok_override=ot_arg,
                        dw_accums=core_slot_accums[0],
                        bw_out=bw_out_i,
                    )
                    if is_first and rec and bw_out_i is not None and vf_i is not None and "bw_slots_q" in bw_out_i and "want_fetch" in bw_out_i:
                        with torch.no_grad():
                            l2_bw_real_sum.add_(
                                (bw_out_i["want_fetch"].float() * vf_i.float() * _ht_w * bw_out_i["bw_slots_q"]).sum()
                            )
                    pa2 = l2_blk.post_attn_norm
                    zi = fused_residual_anchor_rmsnorm(zi, a2, pa2.weight, eps=pa2.eps, init_scale=pa2.init_scale)
                    zi = self._run_moe(
                        l2_blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                        dw_accum=core_moe_accums[0], shared_dw_accum=core_shared_accums[0],
                        allow_ckpt=False, record_stats=rec, valid_mask=_valid,
                    )
                    if self.dyn_pkm is not None:
                        dz_p = fused_soft_floor_norm_nvrtc(zi, hi, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=zi.dtype)
                        zi = self._run_dynpkm(
                            zi, delta_h_feat=dz_p, stage="core", core_step_idx=_r,
                            dw_accums=core_pkm_accums, allow_ckpt=False, record_stats=rec, valid_mask=_valid,
                        )

                    eta_l5_i = zi.new_zeros((B, zi.size(1), H), dtype=torch.float32)
                    for li in range(1, len(self.core)):
                        blk = self.core[li]
                        kda_acc = core_kda_accums[li]
                        init_s_li = kda_inits[2 * (li - 1)]
                        init_dw_li = kda_inits[2 * (li - 1) + 1]
                        if want_core_carry:
                            a_k, eta_k, st_k, cst_k = self._run_kda(
                                blk, blk.pre_attn_norm(zi),
                                reset_mask=_reset, dt_phys=_dt, dn_skip=_dn,
                                c_t=m_arg, m_fwd_mask=mf_arg,
                                initial_state=init_s_li, dwconv_state=init_dw_li,
                                return_final_state=True, return_final_conv_state=True,
                                stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                lin_dw_accums=kda_acc,
                                allow_ckpt=False, record_stats=rec,
                                valid_lens=_vlens,
                            )
                            if is_first:
                                _core_cap[li - 1] = (
                                    None if st_k is None else st_k.detach(),
                                    None if cst_k is None else cst_k.detach(),
                                )
                        else:
                            a_k, eta_k = self._run_kda(
                                blk, blk.pre_attn_norm(zi),
                                reset_mask=_reset, dt_phys=_dt, dn_skip=_dn,
                                c_t=m_arg, m_fwd_mask=mf_arg,
                                initial_state=init_s_li, dwconv_state=init_dw_li,
                                stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                                lin_dw_accums=kda_acc,
                                allow_ckpt=False, record_stats=rec,
                            )
                        pak = blk.post_attn_norm
                        zi = fused_residual_anchor_rmsnorm(zi, a_k, pak.weight, eps=pak.eps, init_scale=pak.init_scale)
                        zi = self._run_moe(
                            blk, zi, delta_h_feat=dhf, core_step_idx=_r,
                            dw_accum=core_moe_accums[li], shared_dw_accum=core_shared_accums[li],
                            allow_ckpt=False, record_stats=rec, valid_mask=_valid,
                        )
                        if li == l5_idx:
                            eta_l5_i = eta_k
                    return zi, eta_l5_i

                kda_init_args: list[torch.Tensor | None] = []
                for s_i, dw_i in zip(core_r_init_s, core_r_init_dw):
                    kda_init_args.extend((s_i, dw_i))
                z, eta_last_r = grad_ckpt(
                    _core_step_fn,
                    h_run, dh_run, m_run, m_fwd_run, k_raw, v_raw, l2_open_tok, tau_bw_t,
                    *kda_init_args,
                    use_reentrant=False,
                )
                if want_core_carry:
                    for li_off in range(n_core_kda):
                        core_carry_loops[li_off][r] = core_r_captured[li_off]
            else:
                h_in = h_run
                dh_feat = fused_soft_floor_norm_nvrtc(dh_run, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_run.dtype)
                z = h_in

                bw_out_r: dict[str, torch.Tensor] | None = {} if need_l2_bw_out else None
                a2, _, vf_r = l2_blk.attn(
                    l2_blk.pre_attn_norm(z),
                    kv_cache=core_slot_cache,
                    doc_id=doc_id,
                    k_raw=k_raw,
                    v_raw=v_raw,
                    query_indices=qidx_run,
                    enable_slot_compression=use_slot_comp,
                    enable_raw_expand=use_raw_exp,
                    enable_l2_fetch_gate=use_l2_fetch,
                    tau_bw=tau_bw_t,
                    raw_group_size=raw_group_size,
                    record_stats=record_stats,
                    record_slot_stats=(record_stats and r == 0),
                    record_fetch_stats=record_stats,
                    kv_grad_scale=kv_scale_ref,
                    dw_accums=core_slot_accums[0],
                    bw_out=bw_out_r,
                )
                if record_stats and bw_out_r is not None and vf_r is not None and "bw_slots_q" in bw_out_r and "want_fetch" in bw_out_r:
                    with torch.no_grad():
                        l2_bw_real_sum.add_(
                            (bw_out_r["want_fetch"].float() * vf_r.float() * ht_w * bw_out_r["bw_slots_q"]).sum()
                        )
                pa2 = l2_blk.post_attn_norm
                z = fused_residual_anchor_rmsnorm(z, a2, pa2.weight, eps=pa2.eps, init_scale=pa2.init_scale)
                z = self._run_moe(
                    l2_blk, z, delta_h_feat=dh_feat, core_step_idx=r,
                    dw_accum=core_moe_accums[0], shared_dw_accum=core_shared_accums[0],
                    record_stats=record_stats, valid_mask=valid_run_mask,
                )
                if self.dyn_pkm is not None:
                    dz_pkm = fused_soft_floor_norm_nvrtc(z, h_in, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                    z = self._run_dynpkm(
                        z, delta_h_feat=dz_pkm, stage="core", core_step_idx=r,
                        dw_accums=core_pkm_accums, record_stats=record_stats, valid_mask=valid_run_mask,
                    )

                cap_r_states: list[tuple[torch.Tensor, torch.Tensor]] = []
                for li in range(1, len(self.core)):
                    blk = self.core[li]
                    kda_acc = core_kda_accums[li]
                    init_s_li = core_r_init_s[li - 1]
                    init_dw_li = core_r_init_dw[li - 1]
                    if capture_state_dict is not None:
                        if is_full or all(c == T_run for c in counts_cpu):
                            a_k, eta_k, st_k, cst_k = self._run_kda(
                                blk, blk.pre_attn_norm(z),
                                reset_mask=reset_run, dt_phys=dt_run, dn_skip=dn_skip_run,
                                c_t=m_run, m_fwd_mask=m_fwd_run,
                                initial_state=init_s_li, dwconv_state=init_dw_li,
                                return_final_state=True, return_final_conv_state=True,
                                allow_ckpt=False, record_stats=False,
                            )
                        else:
                            xn_k = blk.pre_attn_norm(z)
                            a_k, eta_k = self._run_kda(
                                blk, xn_k,
                                reset_mask=reset_run, dt_phys=dt_run, dn_skip=dn_skip_run,
                                c_t=m_run, m_fwd_mask=m_fwd_run,
                                initial_state=init_s_li, dwconv_state=init_dw_li,
                                allow_ckpt=False, record_stats=False,
                            )
                            st_k = torch.zeros((B, H, self.cfg.head_dim, self.cfg.head_dim), dtype=torch.float32, device=dev)
                            cst_k = torch.zeros((B, 3 * d, 3), dtype=z.dtype, device=dev)
                            for bi, cb in enumerate(counts_cpu):
                                if cb <= 0:
                                    continue
                                _, _, sb, csb = self._run_kda(
                                    blk, xn_k[bi:bi + 1, :cb],
                                    reset_mask=reset_run[bi:bi + 1, :cb],
                                    dt_phys=dt_run[bi:bi + 1, :cb],
                                    dn_skip=(None if dn_skip_run is None else dn_skip_run[bi:bi + 1, :cb]),
                                    c_t=m_run[bi:bi + 1, :cb],
                                    m_fwd_mask=m_fwd_run[bi:bi + 1, :cb],
                                    initial_state=(None if init_s_li is None else init_s_li[bi:bi + 1]),
                                    dwconv_state=(None if init_dw_li is None else init_dw_li[bi:bi + 1]),
                                    return_final_state=True, return_final_conv_state=True,
                                    allow_ckpt=False, record_stats=False,
                                )
                                st_k[bi:bi + 1] = sb
                                cst_k[bi:bi + 1] = csb
                        cap_r_states.append((st_k, cst_k))
                    elif collect_kda_carry:
                        a_k, eta_k, st_k, cst_k = self._run_kda(
                            blk, blk.pre_attn_norm(z),
                            reset_mask=reset_run, dt_phys=dt_run, dn_skip=dn_skip_run,
                            c_t=m_run, m_fwd_mask=m_fwd_run,
                            initial_state=init_s_li, dwconv_state=init_dw_li,
                            return_final_state=True, return_final_conv_state=True,
                            stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                            lin_dw_accums=kda_acc,
                            record_stats=record_stats,
                            valid_lens=vlens_run,
                        )
                        core_carry_loops[li - 1][r] = (
                            None if st_k is None else st_k.detach(),
                            None if cst_k is None else cst_k.detach(),
                        )
                    else:
                        a_k, eta_k = self._run_kda(
                            blk, blk.pre_attn_norm(z),
                            reset_mask=reset_run, dt_phys=dt_run, dn_skip=dn_skip_run,
                            c_t=m_run, m_fwd_mask=m_fwd_run,
                            initial_state=init_s_li, dwconv_state=init_dw_li,
                            stk_dw_accum=(None if kda_acc is None else kda_acc["stk"]),
                            lin_dw_accums=kda_acc,
                            record_stats=record_stats,
                        )
                    pak = blk.post_attn_norm
                    z = fused_residual_anchor_rmsnorm(z, a_k, pak.weight, eps=pak.eps, init_scale=pak.init_scale)
                    z = self._run_moe(
                        blk, z,
                        delta_h_feat=dh_feat,
                        core_step_idx=r,
                        dw_accum=core_moe_accums[li],
                        shared_dw_accum=core_shared_accums[li],
                        record_stats=record_stats,
                        valid_mask=valid_run_mask,
                    )
                    if li == l5_idx:
                        eta_last_r = eta_k

                if capture_state_dict is not None:
                    st_list = capture_state_dict["kda_core"][r]
                    for li_off, (st_k, cst_k) in enumerate(cap_r_states):
                        st_list[li_off] = (st_k, cst_k)
                    last_pos_r = torch.full((B,), -1, dtype=torch.int64, device=dev)
                    last_tp_r = torch.zeros((B,), dtype=torch.float32, device=dev)
                    last_doc_r = torch.full((B,), -1, dtype=torch.int32, device=dev)
                    for bi, cb in enumerate(counts_cpu):
                        if cb > 0:
                            last_pos_r[bi] = run_orig_pos[bi, cb - 1]
                            last_tp_r[bi] = t_phys_run[bi, cb - 1]
                            last_doc_r[bi] = doc_run[bi, cb - 1]
                    capture_state_dict["last_active_pos"][r] = last_pos_r
                    capture_state_dict["last_active_t_phys"][r] = last_tp_r
                    capture_state_dict["last_active_doc_id"][r] = last_doc_r

            if eta_last_r is not None:
                with torch.no_grad():
                    fwd_bool = (m_fwd_run > 0.5)
                    if is_full:
                        eta_l5_last = torch.where(fwd_bool.unsqueeze(-1), eta_last_r.detach(), eta_l5_last)
                    else:
                        idx_h = run_orig_pos.unsqueeze(-1).expand(B, T_run, H)
                        cur_vals = eta_l5_last.gather(1, idx_h)
                        eta_l5_last = eta_l5_last.scatter(
                            1, idx_h, torch.where(fwd_bool.unsqueeze(-1), eta_last_r.detach(), cur_vals)
                        )

            step_delta = m_run.unsqueeze(-1).to(dtype=h_run.dtype) * (z - h_run)
            if is_full:
                h_post_core = h_post_core + step_delta
            else:
                assert run_idx_d is not None
                h_post_core = h_post_core.scatter_add(1, run_idx_d, step_delta)
            h_next = h_run + step_delta
            dh_next = step_delta
            steps_run += 1
            total_run_tokens += n_run_tok
            if r == 0:
                r0_run_tokens = n_run_tok
                h_loop1 = h_post_core.detach()

            if r == R_max - 1:
                break
            counts_next = next_keep_run.sum(dim=1)
            if not is_capturing:
                counts_next_cpu = counts_next.tolist()
                T_next = max(counts_next_cpu) if counts_next_cpu else 0
                n_next_tok = sum(counts_next_cpu)
                if T_next == 0:
                    break
            else:
                T_next = T_run
                n_next_tok = -1

            if is_capturing or (n_next_tok < B * T_run):
                order_next = torch.argsort(next_keep_run.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_next]
                ond = order_next.unsqueeze(-1).expand(B, T_next, d)
                h_alive = h_next.gather(1, ond)
                dh_alive = dh_next.gather(1, ond)
                alive_orig_pos = run_orig_pos.gather(1, order_next)
                doc_alive = doc_run.gather(1, order_next)
                t_phys_alive = t_phys_run.gather(1, order_next)
                alive_valid = torch.arange(T_next, device=dev).unsqueeze(0) < counts_next.unsqueeze(1)
                alive_is_full = False
            else:
                h_alive, dh_alive = h_next, dh_next
                alive_orig_pos, doc_alive, t_phys_alive = run_orig_pos, doc_run, t_phys_run
                alive_valid, alive_is_full = run_valid, is_full

        if in_train_grad and record_stats and use_core_skip:
            with torch.no_grad():
                self._step_loop_gc_den.add_(float(B * T))

        if record_stats and use_l2_fetch:
            with torch.no_grad():
                bth_f = float(B * T * H)
                l2_blk.attn._last_bw_slots_per_tok.copy_(l2_bw_real_sum / max(bth_f, 1.0))
                if in_train_grad:
                    l2_blk.attn._step_bw_slots_sum.add_(l2_bw_real_sum)
                    l2_blk.attn._step_bw_tok_cnt.add_(bth_f)

        if in_train_grad and use_core_skip and (not used_loop_meta):
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, self.w_loop_meta)

        if steps_run == 0:
            tie_items: list[nn.Module | nn.Parameter] = [*self.core, self.w_raw_mqa, self.k_raw_norm]
            if self.dyn_pkm is not None:
                tie_items.append(self.dyn_pkm)
            ddp_zero = ddp_zero + self._dummy_tie(e_anchor, *tie_items)

        core_kda_carry: dict[str, dict[str, Any]] = {}
        if collect_kda_carry:
            for li in range(1, len(self.core)):
                lkey = f"core.{li}"
                lidx = len(self.prelude) + (li - 1)
                loops_map: dict[int, dict[str, torch.Tensor]] = {}
                if has_carry and kda_carry_state is not None:
                    old_entry = kda_carry_state.get(lkey)
                    if isinstance(old_entry, dict) and isinstance(old_entry.get("loops"), dict):
                        for old_r_k in old_entry["loops"]:
                            r_int = int(old_r_k)
                            if r_int not in core_carry_loops[li - 1]:
                                os_raw, odw_raw = _extract_kda_carry_entry(kda_carry_state, lkey, lidx, loop_r=r_int)
                                ms, mdw = _mask_kda_carry_pair(
                                    os_raw, odw_raw, carry_bool, B=B, device=dev, conv_dtype=e_anchor.dtype
                                )
                                if ms is not None and mdw is not None:
                                    loops_map[r_int] = {"S": ms, "dwconv": mdw}
                for r_k, (st_k, cst_k) in core_carry_loops[li - 1].items():
                    if st_k is not None and cst_k is not None:
                        loops_map[r_k] = {"S": st_k, "dwconv": cst_k}
                if 0 not in loops_map:
                    os0, odw0 = _extract_kda_carry_entry(kda_carry_state, lkey, lidx, loop_r=0)
                    ms0, mdw0 = _mask_kda_carry_pair(
                        os0, odw0, carry_bool, B=B, device=dev, conv_dtype=e_anchor.dtype
                    )
                    loops_map[0] = {
                        "S": (
                            ms0
                            if ms0 is not None
                            else torch.zeros((B, H, self.cfg.head_dim, self.cfg.head_dim), dtype=torch.float32, device=dev)
                        ),
                        "dwconv": (
                            mdw0
                            if mdw0 is not None
                            else torch.zeros((B, 3 * d, 3), dtype=e_anchor.dtype, device=dev)
                        ),
                    }
                core_kda_carry[lkey] = {
                    "S": loops_map[0]["S"],
                    "dwconv": loops_map[0]["dwconv"],
                    "loops": loops_map,
                }

        if r0_run_tokens > 0:
            kv_scale_ref[0] = float(r0_run_tokens) / float(max(r0_run_tokens, total_run_tokens))

        if use_core_accum and steps_run >= 1:
            for d_item in (*core_moe_accums, *core_shared_accums):
                if d_item is not None:
                    d_item["remaining"] = steps_run
            for m_map in (*core_kda_accums, *core_slot_accums):
                if m_map is not None:
                    for d_item in m_map.values():
                        d_item["remaining"] = steps_run
            if core_pkm_accums is not None:
                for d_item in core_pkm_accums.values():
                    d_item["remaining"] = steps_run

        h_post_core = h_post_core + ddp_zero
        return {
            "h_post_core": h_post_core,
            "eta_l5_last": eta_l5_last,
            "core_slot_cache": core_slot_cache,
            "token_depth_policy": token_depth_policy,
            "token_depth_raw": token_depth_raw,
            "entered_real_0": entered_real_0,
            "loop_budget_acc": loop_budget_acc,
            "steps_run": steps_run,
            "h_loop1": h_loop1,
            "sat_num": sat_num,
            "ambig_num": ambig_num,
            "gate_den": gate_den,
            "core_kda_carry": core_kda_carry,
        }

    # ----- 主清醒前向 forward -----

    def forward(
        self,
        idx: torch.Tensor | dict[str, Any],
        targets: torch.Tensor | None = None,
        *,
        loop_steps: int | None = None,
        reset_mask: torch.Tensor | None = None,
        grad_scale: float | None = None,
        last_token_only: bool = False,
        query_last_idx: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        frame_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        vision_patches: torch.Tensor | None = None,
        vision_grid_hw: list[tuple[int, int]] | torch.Tensor | None = None,
        audio_mels: torch.Tensor | None = None,
        audio_seg_id: torch.Tensor | None = None,
        raw_group_size: int | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        enable_multimodal: bool | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        record_stats: bool = True,
        sleep_delta: dict[str, torch.Tensor] | None = None,
        mm_batch: dict[str, Any] | None = None,
        kda_carry_state: dict[str, Any] | None = None,
        kda_carry_mask: torch.Tensor | None = None,
        return_kda_carry: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None] | tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any] | None]:
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if sleep_delta is not None:
            if torch.is_grad_enabled():
                raise RuntimeError(
                    "训练/求导态施加 sleep_delta 时请将 forward() 与 backward() 一同包在 "
                    "`with model.apply_sleep_delta(sleep_delta):` 上下文中（推理/no_grad 态可直接传 sleep_delta=...）。"
                )
            with self.apply_sleep_delta(sleep_delta, scale=1.0):
                return self.forward(
                    idx, targets=targets, grad_scale=grad_scale, modality_id=modality_id,
                    doc_id=doc_id, reset_mask=reset_mask, frame_id=frame_id, t_phys=t_phys,
                    h_pos=h_pos, w_pos=w_pos, vision_patches=vision_patches,
                    vision_grid_hw=vision_grid_hw, audio_mels=audio_mels, audio_seg_id=audio_seg_id,
                    loop_steps=loop_steps, last_token_only=last_token_only,
                    query_last_idx=query_last_idx, raw_group_size=raw_group_size,
                    enable_slot_compression=enable_slot_compression,
                    enable_core_skip=enable_core_skip, enable_raw_expand=enable_raw_expand,
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                    enable_adaptive_l2_pages=enable_adaptive_l2_pages,
                    enable_multimodal=enable_multimodal,
                    beta_compute=beta_compute, beta_cold=beta_cold, beta_storage=beta_storage,
                    beta_hot=beta_hot, beta_bw=beta_bw, loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset, record_stats=record_stats,
                    sleep_delta=None, mm_batch=mm_batch, kda_carry_state=kda_carry_state,
                    kda_carry_mask=kda_carry_mask, return_kda_carry=return_kda_carry,
                )
        if isinstance(idx, dict):
            mm_batch = idx
            idx = mm_batch["tokens"]
        if mm_batch is not None:
            if targets is None and "targets" in mm_batch:
                targets = mm_batch["targets"]
            if modality_id is None:
                modality_id = mm_batch.get("modality_id")
            if doc_id is None:
                doc_id = mm_batch.get("doc_id")
            if frame_id is None:
                frame_id = mm_batch.get("frame_id")
            if t_phys is None:
                t_phys = mm_batch.get("t_phys")
            if h_pos is None:
                h_pos = mm_batch.get("h_pos")
            if w_pos is None:
                w_pos = mm_batch.get("w_pos")
            if vision_patches is None:
                vision_patches = mm_batch.get("vision_patches")
            if vision_grid_hw is None:
                vision_grid_hw = mm_batch.get("vision_grid_hw")
            if audio_mels is None:
                audio_mels = mm_batch.get("audio_mels")
            if audio_seg_id is None:
                audio_seg_id = mm_batch.get("audio_seg_id")

        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        modality_id_given = modality_id is not None

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)

        log_bc = math.log(max(beta_compute, 1e-6))
        wb_l = self.w_beta_loop()
        if loop_bias_offset is None:
            lb_tensor = -wb_l * log_bc
        else:
            lb_tensor = wb_l.new_tensor(float(loop_bias_offset))
            if in_train_grad:
                lb_tensor = lb_tensor + 0.0 * wb_l
        tau_cold_eff, tau_hot_eff, tau_bw_eff = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )
        b_scale = 1.0 if grad_scale is None else float(grad_scale)

        carry_bool: torch.Tensor | None = None
        if kda_carry_mask is not None:
            if int(kda_carry_mask.numel()) != B:
                raise ValueError(f"kda_carry_mask 元素数 {int(kda_carry_mask.numel())} != 输入 batch {B}")
            cm = kda_carry_mask.reshape(B).to(device=dev)
            carry_bool = (cm > 0.5) if cm.is_floating_point() else cm.to(torch.bool)
        collect_kda_carry = bool(return_kda_carry or (kda_carry_state is not None) or (kda_carry_mask is not None))

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        if R_max < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R_max}")

        # 1. Waking Prelude
        pre = self.forward_waking_prelude(
            idx, modality_id=modality_id, doc_id=doc_id, reset_mask=reset_mask,
            frame_id=frame_id, t_phys=t_phys, h_pos=h_pos, w_pos=w_pos,
            vision_patches=vision_patches, vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels, audio_seg_id=audio_seg_id,
            enable_multimodal=use_mm, record_stats=record_stats,
            kda_carry_state=kda_carry_state, carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        e_anchor = pre["e_anchor"]
        eta_l1 = pre["eta_l1"]
        doc_id = pre["doc_id"]
        reset_mask = pre["reset_mask"]
        modality_id = pre["modality_id"]
        t_phys = pre["t_phys"]
        dt_full = pre["dt_full"]
        ddp_zero = pre["ddp_zero"]
        vis_rms = pre["vis_rms"]
        aud_rms = pre["aud_rms"]

        # 2. 全局共享 L0 原文投影 W_raw_mqa(e_t)
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
        else:
            k_raw, v_raw = None, None

        # 3. Core
        core_out = self._run_core(
            e_anchor, eta_l1, k_raw=k_raw, v_raw=v_raw,
            doc_id=doc_id, reset_mask=reset_mask, modality_id=modality_id,
            t_phys=t_phys, dt_full=dt_full,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
            use_adaptive_l2=use_adaptive_l2, raw_group_size=raw_group_size,
            R_max=R_max, beta_compute=beta_compute, beta_cold=eff_beta_cold,
            beta_hot=beta_hot, beta_bw=beta_bw, lb_tensor=lb_tensor,
            tau_cold_tensor=tau_cold_eff, tau_hot_tensor=tau_hot_eff,
            tau_bw_tensor=tau_bw_eff, b_scale=b_scale, record_stats=record_stats,
            kda_carry_state=kda_carry_state, carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        h_post_core = core_out["h_post_core"] + ddp_zero
        token_depth = core_out["token_depth_policy"]
        token_depth_raw = core_out["token_depth_raw"]
        entered_real_0 = core_out["entered_real_0"]
        loop_budget_acc = core_out["loop_budget_acc"]
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()

        # 4. Waking Coda（纯读出 KDA+ + PC MoE，保留极简 skip_mm）
        skip_mm = (modality_id != 0) & (~entered_real_0)
        is_capturing = dev.type == "cuda" and torch.cuda.is_current_stream_capturing()
        check_skip_mm = pre["has_mm_data"] or (modality_id_given and ((not use_mm) or (not in_train_grad)))
        has_skip_mm = bool((not is_capturing) and check_skip_mm and bool(skip_mm.any().item()))
        T_act = 0
        oa_d: torch.Tensor | None = None
        act_valid: torch.Tensor | None = None
        if has_skip_mm:
            act_mask = ~skip_mm
            act_counts = act_mask.sum(dim=1)
            T_act = int(act_counts.max().item())
            if T_act > 0:
                order_a = torch.argsort(act_mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_act]
                oa_d = order_a.unsqueeze(-1).expand(B, T_act, d)
                act_valid = torch.arange(T_act, device=dev).unsqueeze(0) < act_counts.unsqueeze(1)

        h_coda = h_post_core
        coda_kda_carry: dict[str, dict[str, torch.Tensor]] = {}
        coda_base_idx = len(self.prelude) + (len(self.core) - 1)
        for ci, c_blk in enumerate(self.coda):
            assert isinstance(c_blk.attn, KDAPlusAttentionV4)
            xn_c = c_blk.pre_attn_norm(h_coda)
            c_key = f"coda.{ci}"
            init_s_c_raw, init_dw_c_raw = _extract_kda_carry_entry(
                kda_carry_state, c_key, coda_base_idx + ci, loop_r=0
            )
            init_s_c, init_dw_c = _mask_kda_carry_pair(
                init_s_c_raw, init_dw_c_raw, carry_bool, B=B, device=dev, conv_dtype=xn_c.dtype
            )
            if collect_kda_carry:
                a_c, _, st_c, cst_c = self._run_kda(
                    c_blk, xn_c, reset_mask=reset_mask, dt_phys=dt_full,
                    q_zero_mask=(skip_mm if has_skip_mm else None),
                    initial_state=init_s_c, dwconv_state=init_dw_c,
                    return_final_state=True, return_final_conv_state=True,
                    record_stats=record_stats,
                )
                if st_c is not None and cst_c is not None:
                    coda_kda_carry[c_key] = {"S": st_c.detach(), "dwconv": cst_c.detach()}
            else:
                a_c, _ = self._run_kda(
                    c_blk, xn_c, reset_mask=reset_mask, dt_phys=dt_full,
                    q_zero_mask=(skip_mm if has_skip_mm else None),
                    initial_state=init_s_c, dwconv_state=init_dw_c,
                    record_stats=record_stats,
                )
            pa_c = c_blk.post_attn_norm
            if has_skip_mm:
                keep_c = (~skip_mm).unsqueeze(-1).to(dtype=h_coda.dtype)
                h_coda = h_coda + keep_c * pa_c(a_c)
                if T_act > 0:
                    assert oa_d is not None and act_valid is not None
                    hc_act = h_coda.gather(1, oa_d)
                    hc_out = self._run_moe(
                        c_blk, hc_act, delta_h_feat=None, record_stats=record_stats, valid_mask=act_valid
                    )
                    delta_c = (hc_out - hc_act) * act_valid.unsqueeze(-1).to(dtype=h_coda.dtype)
                    h_coda = h_coda.scatter_add(1, oa_d, delta_c)
                else:
                    h_coda = h_coda + self._dummy_tie(h_coda, c_blk)
            else:
                h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
                h_coda = self._run_moe(c_blk, h_coda, delta_h_feat=None, record_stats=record_stats)

        if collect_kda_carry:
            carry_out: dict[str, Any] = {}
            carry_out.update(pre["kda_pre_carry"])
            carry_out.update(core_out["core_kda_carry"])
            carry_out.update(coda_kda_carry)
            self.last_kda_carry = carry_out
        else:
            self.last_kda_carry = None

        out_h = self.norm_f(h_coda)

        # 5. 记录全量生死探针（纯张量，零 .item() 同步）
        if record_stats or (not self.last_probes):
            self._record_forward_probes(
                out_h=out_h,
                e_anchor=e_anchor,
                h_post_core=h_post_core,
                core_out=core_out,
                modality_id=modality_id,
                entered_real_0=entered_real_0,
                token_depth=token_depth,
                token_depth_raw=token_depth_raw,
                vis_rms=vis_rms,
                aud_rms=aud_rms,
                targets_4d=(T_comp, T_cold, T_hot, T_bw),
                in_train_grad=in_train_grad,
                use_core_skip=use_core_skip,
                record_stats=record_stats,
            )

        # 6. 输出头与损失
        lm_weight = self.wte.weight if self.cfg.tie_embeddings else self.lm_head.weight
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if targets is not None:
            can_fp8_ce = (
                self.matmul_fp8
                and out_h.is_cuda
                and out_h.dtype in (torch.bfloat16, torch.float16)
                and (int(lm_weight.size(0)) & 15) == 0
                and (int(lm_weight.size(1)) & 15) == 0
            )
            if can_fp8_ce:
                ce_loss = _ChunkedFP8CrossEntropy.apply(
                    out_h.reshape(-1, d), lm_weight, targets.reshape(-1), int(self.ce_chunk_size), grad_scale,
                )
            else:
                wte_bf16 = (
                    wte_cached
                    if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                    else (
                        _sync_bf16_tensor_shadow(
                            self, "_wte_bf16_shadow", "_wte_bf16_ver", lm_weight, out_h.dtype, only_if_stale=True
                        )
                        if self.cfg.tie_embeddings
                        else None
                    )
                )
                ce_loss = fused_cross_entropy_linear(
                    out_h.reshape(-1, d), lm_weight, targets.reshape(-1),
                    chunk_size=self.ce_chunk_size, ignore_index=-100,
                    grad_scale=grad_scale, weight_bf16=wte_bf16,
                )
            if in_train_grad:
                budget_loss = out_h.new_zeros((), dtype=torch.float32)
                if use_core_skip:
                    budget_loss = budget_loss + loop_budget_acc / float(max(1, B * T))
                loss = ce_loss + b_scale * (budget_loss - budget_loss.detach())
            else:
                loss = ce_loss
            return (None, loss, self.last_kda_carry) if return_kda_carry else (None, loss)

        if query_last_idx is not None:
            b_idx = torch.arange(B, device=out_h.device)
            out_h = out_h[b_idx, query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        logits = self._project_logits(out_h)
        return (logits, None, self.last_kda_carry) if return_kda_carry else (logits, None)

    @torch.no_grad()
    def _record_forward_probes(
        self,
        *,
        out_h: torch.Tensor,
        e_anchor: torch.Tensor,
        h_post_core: torch.Tensor,
        core_out: dict[str, Any],
        modality_id: torch.Tensor,
        entered_real_0: torch.Tensor,
        token_depth: torch.Tensor,
        token_depth_raw: torch.Tensor,
        vis_rms: torch.Tensor,
        aud_rms: torch.Tensor,
        targets_4d: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        in_train_grad: bool,
        use_core_skip: bool,
        record_stats: bool,
    ) -> None:
        dev = out_h.device
        T_comp, T_cold, T_hot, T_bw = targets_4d
        act_f = entered_real_0.float()
        core_rate_all = act_f.mean() if act_f.numel() > 0 else act_f.new_zeros(())
        depth_mean_all = token_depth.mean() if token_depth.numel() > 0 else token_depth.new_zeros(())
        rate_per_mod: list[torch.Tensor] = []
        depth_per_mod: list[torch.Tensor] = []
        for m_idx in range(3):
            m_sel = (modality_id == m_idx).float()
            denom = m_sel.sum()
            num_a = (act_f * m_sel).sum()
            num_d = (token_depth * m_sel).sum()
            if record_stats:
                if in_train_grad and use_core_skip:
                    self._step_loop_tok_cnt[m_idx].add_(denom)
                    self._step_loop_depth_sum[m_idx].add_(num_d)
                self._last_core_active_num[m_idx].copy_(num_a)
                self._last_core_active_den[m_idx].copy_(denom)
                self._last_loop_depth_num[m_idx].copy_(num_d)
                self._last_loop_depth_den[m_idx].copy_(denom)
            has_m = denom > 0.0
            rate_per_mod.append(torch.where(has_m, num_a / denom.clamp_min(1.0), act_f.new_full((), -1.0)))
            depth_per_mod.append(torch.where(has_m, num_d / denom.clamp_min(1.0), token_depth.new_full((), -1.0)))

        sat_frac_cur = core_out["sat_num"] / core_out["gate_den"].clamp_min(1.0)
        ambig_frac_cur = core_out["ambig_num"] / core_out["gate_den"].clamp_min(1.0)
        if record_stats:
            self._last_loop_gate_sat_frac.copy_(sat_frac_cur)
            self._last_loop_gate_ambig_frac.copy_(ambig_frac_cur)
        depth_int = token_depth_raw.clamp(0.0, 8.0).round().to(torch.int64).reshape(-1)
        loop_depth_hist = torch.zeros(9, dtype=torch.float32, device=dev)
        if depth_int.numel() > 0:
            loop_depth_hist.scatter_add_(
                0, depth_int, torch.ones(depth_int.numel(), dtype=torch.float32, device=dev)
            )
            loop_depth_hist.div_(float(depth_int.numel()))

        h_loop1 = core_out["h_loop1"]
        if core_out["steps_run"] >= 2 and h_loop1 is not None and h_loop1.numel() > 0:
            h1f = h_loop1.float()
            hff = h_post_core.detach().float()
            loop_rel_diff = (hff - h1f).norm() / (h1f.norm() + 1e-6)
        else:
            loop_rel_diff = e_anchor.new_zeros((), dtype=torch.float32)

        mm_sel = (modality_id != 0)
        mm_skip_cnt = (mm_sel & (~entered_real_0)).sum()
        mm_act_cnt = (mm_sel & entered_real_0).sum()

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        coda_sm = (
            self.coda[0].attn
            if (len(self.coda) > 0 and isinstance(self.coda[0].attn, SlotPyramidAttentionV4))
            else None
        )
        head_rates = torch.stack([sm._last_head_hard_rates for sm in self._slot_modules])
        zero_f = out_h.new_zeros((), dtype=torch.float32)

        probes: dict[str, torch.Tensor] = {
            "depth_mean": depth_mean_all,
            "loop_depth_mean": depth_mean_all,
            "loop_depth_mean_text": depth_per_mod[0],
            "loop_depth_mean_vis": depth_per_mod[1],
            "loop_depth_mean_aud": depth_per_mod[2],
            "loop_depth_hist": loop_depth_hist,
            "core_active_rate": core_rate_all,
            "core_active_rate_text": rate_per_mod[0],
            "core_active_rate_vis": rate_per_mod[1],
            "core_active_rate_aud": rate_per_mod[2],
            "slot_rate": torch.stack([sm._last_hard_rate for sm in self._slot_modules]).mean(),
            "slot_hard_rate_l2": core_sm._last_hard_rate.clone(),
            "slot_min_head_rate": head_rates.amin(),
            "slot_max_head_rate": head_rates.amax(),
            "slot_gate_tanh_saturation_frac": zero_f.clone(),
            "slot_gate_ambiguous_frac": zero_f.clone(),
            "page_rate": torch.stack([sm._last_page_rate for sm in self._slot_modules]).mean(),
            "page_rate_l2": core_sm._last_page_rate.clone(),
            "hot_pages_per_tok": torch.stack([sm._last_hot_pages_per_tok for sm in self._slot_modules]).mean(),
            "hot_pages_per_tok_l2": core_sm._last_hot_pages_per_tok.clone(),
            "avg_page_slots": torch.stack([sm._last_avg_page_slots for sm in self._slot_modules]).mean(),
            "avg_page_slots_l2": core_sm._last_avg_page_slots.clone(),
            "page_gate_tanh_saturation_frac": zero_f.clone(),
            "fetch_rate": torch.stack([sm._last_fetch_rate for sm in self._slot_modules]).mean(),
            "fetch_rate_l2": core_sm._last_fetch_rate.clone(),
            "bw_slots_per_tok": torch.stack([sm._last_bw_slots_per_tok for sm in self._slot_modules]).mean(),
            "bw_slots_per_tok_l2": core_sm._last_bw_slots_per_tok.clone(),
            "fetch_gate_tanh_saturation_frac": zero_f.clone(),
            "target_comp": T_comp.detach().clone(),
            "target_cold": T_cold.detach().clone(),
            "target_hot": T_hot.detach().clone(),
            "target_bw": T_bw.detach().clone(),
            "lambda_loop": self.lambda_loop.detach().clone(),
            "lambda_loop_kkt": self.lambda_loop.detach().clone(),
            "alpha_loop": self.alpha_loop().detach().clone(),
            "loop_w_depth": self.loop_depth_slope().detach().clone(),
            "loop_b_r0": self.loop_r0_bias().detach().clone(),
            "w_beta_loop": self.w_beta_loop().detach().clone(),
            "b_ctrl_loop": self.b_ctrl_loop.detach().clone(),
            "b_loop": self.b_ctrl_loop.detach().clone(),
            "tau_cold": self.tau_cold.detach().clone(),
            "tau_hot": self.tau_hot.detach().clone(),
            "tau_bw": self.tau_bw.detach().clone(),
            "raw_expand_ratio": torch.stack([sm._last_raw_expand_ratio for sm in self._slot_modules]).mean(),
            "g_raw_mean": torch.stack([sm._last_g_raw_mean for sm in self._slot_modules]).mean(),
            "kda_beta_e_max": torch.stack([km._last_beta_e_max for km in self._kda_modules]).amax(),
            "kda_beta_e_gt1_frac": torch.stack([km._last_beta_e_gt1_frac for km in self._kda_modules]).mean(),
            "kda_state_norm_max": torch.stack([km._last_state_norm_max for km in self._kda_modules]).amax(),
            "loop_rel_diff": loop_rel_diff,
            "loop_attn_qk_std": core_sm._last_qk_std.clone(),
            "slot_len_1_frac": torch.stack([sm._last_slot_len1_frac for sm in self._slot_modules]).mean(),
            "slot_len_ge2_frac": torch.stack([sm._last_slot_len_ge2_frac for sm in self._slot_modules]).mean(),
            "slot_overflow_count": torch.stack([sm._last_overflow_count for sm in self._slot_modules]).sum(),
            "mm_skip_count": mm_skip_cnt,
            "mm_active_count": mm_act_cnt,
            "vis_stem_rms": vis_rms,
            "aud_stem_rms": aud_rms,
            "loop_gate_tanh_saturation_frac": sat_frac_cur.clone(),
            "loop_gate_ambiguous_frac": ambig_frac_cur.clone(),
        }
        if coda_sm is not None:
            probes["slot_hard_rate_l6"] = coda_sm._last_hard_rate.clone()
            probes["page_rate_l6"] = coda_sm._last_page_rate.clone()
            probes["hot_pages_per_tok_l6"] = coda_sm._last_hot_pages_per_tok.clone()
            probes["avg_page_slots_l6"] = coda_sm._last_avg_page_slots.clone()
            probes["fetch_rate_l6"] = coda_sm._last_fetch_rate.clone()
            probes["bw_slots_per_tok_l6"] = coda_sm._last_bw_slots_per_tok.clone()
        self.last_probes = probes

    # ----- Phase 3A：6 功能组全网睡眠教师代理（委托 src.loop_omni.nn.sleep） -----

    def zero_sleep_delta(
        self, *, device: torch.device | None = None, dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        from ..nn.sleep import zero_sleep_delta as _zero_sd
        return _zero_sd(self, device=device, dtype=dtype)

    def apply_sleep_delta(
        self, sleep_delta: dict[str, torch.Tensor] | None, *, scale: float = 1.0,
    ):
        from ..nn.sleep import apply_sleep_delta_inplace as _apply_sd
        return _apply_sd(self, sleep_delta, scale=scale)

    @torch.no_grad()
    def merge_sleep_delta_(
        self, sleep_delta: dict[str, torch.Tensor] | None, *, scale: float = 1.0,
    ) -> None:
        from ..nn.sleep import merge_sleep_delta_into_weights_ as _merge_sd
        _merge_sd(self, sleep_delta, scale=scale)

    def sleep_consolidate_step(
        self, x1: torch.Tensor, y1: torch.Tensor, sleep_delta: dict[str, torch.Tensor] | None = None,
        *, x_anchor: torch.Tensor | None = None, beta_sleep: float | None = None,
        max_sleep_steps: int | None = None, n_inner_steps: int = 1,
        anchor_weight: float | None = None, ce_chunk: int | None = None,
        record_jvp_masks: bool = False, x1_full_for_teacher: torch.Tensor | None = None,
        delta_dtype: torch.dtype | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        from ..nn.sleep import sleep_consolidate_step as _consolidate
        return _consolidate(
            self, x1, y1, sleep_delta, x_anchor=x_anchor, beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps, n_inner_steps=n_inner_steps,
            anchor_weight=anchor_weight, ce_chunk=ce_chunk,
            record_jvp_masks=record_jvp_masks, x1_full_for_teacher=x1_full_for_teacher,
            delta_dtype=delta_dtype,
        )

    def sleep_meta_backward(
        self, x1: torch.Tensor, y1: torch.Tensor, u_map: dict[str, torch.Tensor], cache: dict[str, Any],
        *, beta_sleep: float | None = None, max_sleep_steps: int | None = None,
        jvp_eps: float | None = None, include_sleep_budget: bool = True,
        budget_grad_scale: float = 1.0,
    ) -> dict[str, Any]:
        from ..nn.sleep import sleep_meta_backward as _meta_bwd
        return _meta_bwd(
            self, x1, y1, u_map, cache, beta_sleep=beta_sleep, max_sleep_steps=max_sleep_steps,
            jvp_eps=jvp_eps, include_sleep_budget=include_sleep_budget,
            budget_grad_scale=budget_grad_scale,
        )

    def phase3_meta_sleep_step(
        self, x1: torch.Tensor, y1: torch.Tensor, x2: torch.Tensor, y2: torch.Tensor,
        *, sleep_delta: dict[str, torch.Tensor] | None = None, x_anchor: torch.Tensor | None = None,
        x_old: torch.Tensor | None = None, y_old: torch.Tensor | None = None,
        old_weight: float = 0.8, backward_seg1: bool = True, backward_seg2_waking: bool = True,
        grad_scale: float | None = None, beta_sleep: float | None = None,
        max_sleep_steps: int | None = None, n_inner_steps: int = 1,
        anchor_weight: float | None = None, ce_chunk: int | None = None,
        jvp_eps: float | None = None, include_sleep_budget: bool = True,
        record_stats_seg1: bool = True, record_stats_seg2: bool = False,
        x1_full_for_teacher: torch.Tensor | None = None, **fwd_kwargs: Any,
    ) -> dict[str, Any]:
        from ..nn.sleep import phase3_meta_sleep_step as _p3_step
        return _p3_step(
            self, x1, y1, x2, y2, sleep_delta=sleep_delta, x_anchor=x_anchor,
            x_old=x_old, y_old=y_old, old_weight=old_weight, backward_seg1=backward_seg1,
            backward_seg2_waking=backward_seg2_waking, grad_scale=grad_scale,
            beta_sleep=beta_sleep, max_sleep_steps=max_sleep_steps, n_inner_steps=n_inner_steps,
            anchor_weight=anchor_weight, ce_chunk=ce_chunk, jvp_eps=jvp_eps,
            include_sleep_budget=include_sleep_budget, record_stats_seg1=record_stats_seg1,
            record_stats_seg2=record_stats_seg2, x1_full_for_teacher=x1_full_for_teacher,
            **fwd_kwargs,
        )

    # ----- 完备流式推理：prefill + step_decode + generate / generate_iter / generate_batch -----

    @torch.no_grad()
    def prefill(
        self,
        idx: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        loop_steps: int | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
        sleep_delta: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, LoopOmniV4State]:
        """流式预填充：整段运行前向并构建与后续 `step_decode` 严格数值等价的 `LoopOmniV4State`。"""
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if sleep_delta is not None:
            with self.apply_sleep_delta(sleep_delta, scale=1.0):
                return self.prefill(
                    idx, doc_id=doc_id, modality_id=modality_id, t_phys=t_phys,
                    loop_steps=loop_steps, beta_compute=beta_compute, beta_cold=beta_cold,
                    beta_storage=beta_storage, beta_hot=beta_hot, beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset, slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
                    enable_slot_compression=enable_slot_compression,
                    enable_core_skip=enable_core_skip, enable_raw_expand=enable_raw_expand,
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                    enable_adaptive_l2_pages=enable_adaptive_l2_pages, sleep_delta=None,
                )
        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        modality_id_given = modality_id is not None

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)

        log_bc = math.log(max(beta_compute, 1e-6))
        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * log_bc).item())
        lb_t = self.b_ctrl_loop.new_tensor(lb_f)
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )
        tau_hot_f = float(tau_hot_t.item())

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        n_pre, n_coda, n_core_kda = len(self.prelude), len(self.coda), len(self.core) - 1
        state = LoopOmniV4State.empty(self.cfg, B, device=dev, dtype=self.compute_dtype, n_slot=len(self._slot_modules))
        for pyr in state.pyramid:
            pyr.adaptive_pages = bool(use_l2_fetch and use_adaptive_l2)
        state.ensure_r_max(R_max, cfg=self.cfg, device=dev, dw_dtype=self.compute_dtype)

        if T == 0:
            return torch.empty((B, 0, self.cfg.vocab_size), dtype=self.compute_dtype, device=dev), state

        pre = self.forward_waking_prelude(
            idx, modality_id=modality_id, doc_id=doc_id, t_phys=t_phys,
            enable_multimodal=False, record_stats=False, capture_kda_states=True,
        )
        e_anchor, eta_l1 = pre["e_anchor"], pre["eta_l1"]
        doc_id, reset_mask = pre["doc_id"], pre["reset_mask"]
        modality_id, t_phys, dt_full = pre["modality_id"], pre["t_phys"], pre["dt_full"]

        for pi, (st_p, cst_p) in enumerate(pre["kda_pre_states"][:n_pre]):
            if st_p is not None:
                state.kda_states[pi].copy_(st_p)
            if cst_p is not None:
                state.dwconv_buf[pi].copy_(cst_p)

        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
            state.k_raw_pool = k_raw.clone()
            state.v_raw_pool = v_raw.clone()
        else:
            k_raw, v_raw = None, None
        state.doc_id_pool = doc_id.clone()

        cap_dict: dict[str, Any] = {
            "kda_core": [[(None, None) for _ in range(n_core_kda)] for _ in range(R_max)],
            "last_active_pos": [torch.full((B,), -1, dtype=torch.int64, device=dev) for _ in range(R_max)],
            "last_active_t_phys": [torch.zeros((B,), dtype=torch.float32, device=dev) for _ in range(R_max)],
            "last_active_doc_id": [torch.full((B,), -1, dtype=torch.int32, device=dev) for _ in range(R_max)],
        }
        core_out = self._run_core(
            e_anchor, eta_l1, k_raw=k_raw, v_raw=v_raw,
            doc_id=doc_id, reset_mask=reset_mask, modality_id=modality_id,
            t_phys=t_phys, dt_full=dt_full,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
            use_adaptive_l2=use_adaptive_l2, raw_group_size=self.raw_group_size,
            R_max=R_max, beta_compute=beta_compute, beta_cold=eff_beta_cold,
            beta_hot=beta_hot, beta_bw=beta_bw, lb_tensor=lb_t,
            tau_cold_tensor=tau_cold_t, tau_hot_tensor=tau_hot_t, tau_bw_tensor=tau_bw_t,
            record_stats=False, capture_state_dict=cap_dict,
        )
        core_slot_base = n_pre + n_coda
        for r in range(R_max):
            for li_off in range(n_core_kda):
                st_k, cst_k = cap_dict["kda_core"][r][li_off]
                if st_k is not None:
                    state.kda_states[core_slot_base + n_core_kda * r + li_off].copy_(st_k)
                if cst_k is not None:
                    state.dwconv_buf[core_slot_base + n_core_kda * r + li_off].copy_(cst_k)
            state.last_active_pos[r].copy_(cap_dict["last_active_pos"][r])
            state.last_active_t_phys[r].copy_(cap_dict["last_active_t_phys"][r])
            state.last_active_doc_id[r].copy_(cap_dict["last_active_doc_id"][r])

        core_sm = self.core[0].attn
        assert isinstance(core_sm, SlotPyramidAttentionV4)
        c_core = core_out["core_slot_cache"]
        state.pyramid[0].ingest_tokens(
            c_core["k"], c_core["v"], c_core["b_open"], c_core["w_eff"], doc_id,
            torch.zeros((B,), dtype=torch.int64, device=dev),
            sigma_slot=core_sm.sigma_slot(),
            tau_hot=(tau_hot_f if state.pyramid[0].adaptive_pages else None),
        )
        state.pyramid[0].last_doc_id.copy_(doc_id[:, -1])
        state.pyramid[0].last_mod_id.copy_(modality_id[:, -1].to(torch.int32))
        state.pyramid[0].has_any_token.fill_(True)

        h_coda = core_out["h_post_core"]
        entered_real_0 = core_out["entered_real_0"]
        skip_mm = (modality_id != 0) & (~entered_real_0)
        has_skip_mm = bool(modality_id_given and bool(skip_mm.any().item()))
        T_act = 0
        oa_d: torch.Tensor | None = None
        act_valid: torch.Tensor | None = None
        if has_skip_mm:
            act_mask = ~skip_mm
            act_counts = act_mask.sum(dim=1)
            T_act = int(act_counts.max().item())
            if T_act > 0:
                order_a = torch.argsort(act_mask.to(torch.int8), dim=1, descending=True, stable=True)[:, :T_act]
                oa_d = order_a.unsqueeze(-1).expand(B, T_act, d)
                act_valid = torch.arange(T_act, device=dev).unsqueeze(0) < act_counts.unsqueeze(1)

        for ci, c_blk in enumerate(self.coda):
            assert isinstance(c_blk.attn, KDAPlusAttentionV4)
            a_c, _, st_c, cst_c = self._run_kda(
                c_blk, c_blk.pre_attn_norm(h_coda),
                reset_mask=reset_mask, dt_phys=dt_full,
                q_zero_mask=(skip_mm if has_skip_mm else None),
                return_final_state=True, return_final_conv_state=True,
                allow_ckpt=False, record_stats=False,
            )
            if st_c is not None:
                state.kda_states[n_pre + ci].copy_(st_c)
            if cst_c is not None:
                state.dwconv_buf[n_pre + ci].copy_(cst_c)
            pa_c = c_blk.post_attn_norm
            if has_skip_mm:
                keep_c = (~skip_mm).unsqueeze(-1).to(dtype=h_coda.dtype)
                h_coda = h_coda + keep_c * pa_c(a_c)
                if T_act > 0:
                    assert oa_d is not None and act_valid is not None
                    hc_act = h_coda.gather(1, oa_d)
                    hc_out = self._run_moe(c_blk, hc_act, delta_h_feat=None, record_stats=False, valid_mask=act_valid)
                    delta_c = (hc_out - hc_act) * act_valid.unsqueeze(-1).to(dtype=h_coda.dtype)
                    h_coda = h_coda.scatter_add(1, oa_d, delta_c)
            else:
                h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
                h_coda = self._run_moe(c_blk, h_coda, delta_h_feat=None, record_stats=False)
        out_h = self.norm_f(h_coda)

        state.pos.fill_(T)
        state.last_doc_id.copy_(doc_id[:, -1])
        state.last_t_phys.copy_(t_phys[:, -1])
        for bi in range(B):
            cur_d = int(doc_id[bi, -1].item())
            same_end = (doc_id[bi] == cur_d).nonzero(as_tuple=False)
            state.doc_start_pos[bi] = int(same_end[0].item()) if same_end.numel() > 0 else (T - 1)

        return self._project_logits(out_h), state

    @torch.no_grad()
    def step_decode(
        self,
        next_tok: torch.Tensor,
        state: LoopOmniV4State,
        *,
        doc_id: torch.Tensor | None = None,
        modality_id: torch.Tensor | None = None,
        t_phys: torch.Tensor | None = None,
        loop_steps: int | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        enable_slot_compression: bool | None = None,
        enable_core_skip: bool | None = None,
        enable_raw_expand: bool | None = None,
        enable_l2_fetch_gate: bool | None = None,
        enable_adaptive_l2_pages: bool | None = None,
    ) -> tuple[torch.Tensor, LoopOmniV4State]:
        """T=1 增量单步解码（原地推进 `LoopOmniV4State`，与整段前向严格数值等价，覆盖 `R=0` 与 `skip_mm`）。"""
        beta_compute, eff_beta_cold, beta_hot, beta_bw = _validate_budget_betas(
            beta_compute, beta_cold, beta_storage, beta_hot, beta_bw
        )
        if next_tok.ndim == 1:
            next_tok = next_tok.unsqueeze(1)
        B, T1 = next_tok.shape
        if T1 != 1:
            raise ValueError(f"step_decode 期望 T=1，得到 {next_tok.shape}")
        dev = next_tok.device
        d = self.cfg.n_embd
        n_pre, n_coda, n_core_kda = len(self.prelude), len(self.coda), len(self.core) - 1
        core_slot_base = n_pre + n_coda

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        if enable_adaptive_l2_pages is not None:
            for pyr in state.pyramid:
                pyr.adaptive_pages = bool(use_l2_fetch and enable_adaptive_l2_pages)

        log_bc = math.log(max(beta_compute, 1e-6))
        lb_f = float(loop_bias_offset) if loop_bias_offset is not None else float((-self.w_beta_loop() * log_bc).item())
        tau_cold_t, tau_hot_t, tau_bw_t = self._resolve_geo_thresholds(
            eff_beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )
        tau_cold_f, tau_hot_f, tau_bw_f = float(tau_cold_t.item()), float(tau_hot_t.item()), float(tau_bw_t.item())

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        if R_max < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R_max}")
        dw_dt = state.dwconv_buf[0].dtype if state.dwconv_buf else self.compute_dtype
        state.ensure_r_max(R_max, cfg=self.cfg, device=dev, dw_dtype=dw_dt)

        pos_cur = state.pos.clone()
        has_prev = (pos_cur > 0)
        if doc_id is None:
            is_bos = (
                (next_tok[:, 0] == self.cfg.bos_id)
                if self.cfg.bos_id is not None
                else torch.zeros((B,), dtype=torch.bool, device=dev)
            )
            doc_cur = torch.where(has_prev, state.last_doc_id + is_bos.to(torch.int32), is_bos.to(torch.int32))
        else:
            doc_cur = doc_id.reshape(B).to(device=dev, dtype=torch.int32)
        doc_step = doc_cur.unsqueeze(1)
        mod_step = (
            torch.zeros((B, 1), dtype=torch.int32, device=dev)
            if modality_id is None
            else modality_id.reshape(B, 1).to(device=dev, dtype=torch.int32)
        )

        is_new_doc = (~has_prev) | (doc_cur != state.last_doc_id)
        reset_step = is_new_doc.unsqueeze(1)
        state.doc_start_pos.copy_(torch.where(is_new_doc, pos_cur, state.doc_start_pos))
        tp_cur = (
            torch.zeros((B,), dtype=torch.float32, device=dev)
            if t_phys is None
            else t_phys.reshape(B).to(device=dev, dtype=torch.float32)
        )
        dt_step = torch.where(is_new_doc, torch.zeros_like(tp_cur), (tp_cur - state.last_t_phys).clamp_min(0.0)).unsqueeze(1)

        # 1. Prelude
        wte_cached = getattr(self, "_eval_wte_cache", None)
        if wte_cached is not None and wte_cached.dtype == self.compute_dtype:
            x = self.text_norm(F.embedding(next_tok, wte_cached))
        else:
            x = self.text_norm(self.wte(next_tok).to(dtype=self.compute_dtype))

        pkm_pre_idx = max(0, n_pre - 2)
        eta_l1 = torch.zeros((B, 1, self.cfg.n_head), dtype=torch.float32, device=dev)
        for pi, blk in enumerate(self.prelude):
            a_p, eta_p, st_p, cst_p = self._run_kda(
                blk, blk.pre_attn_norm(x),
                reset_mask=reset_step, dt_phys=dt_step,
                initial_state=state.kda_states[pi], dwconv_state=state.dwconv_buf[pi],
                return_final_state=True, return_final_conv_state=True,
                allow_ckpt=False, record_stats=False,
            )
            state.kda_states[pi].copy_(st_p)
            state.dwconv_buf[pi].copy_(cst_p)
            pa = blk.post_attn_norm
            x = fused_residual_anchor_rmsnorm(x, a_p, pa.weight, eps=pa.eps, init_scale=pa.init_scale)
            x = self._run_moe(blk, x, delta_h_feat=None, record_stats=False)
            if pi == pkm_pre_idx and self.dyn_pkm is not None:
                x = self._run_dynpkm(x, delta_h_feat=None, stage="prelude", record_stats=False)
            if pi == n_pre - 1:
                eta_l1 = eta_p

        e_t = self.prelude_norm(x)

        # 2. 追加进共享 L0 原文池
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_t)
            d_half = self.cfg.d_raw // 2
            kr_t = self.k_raw_norm(raw_kv[..., :d_half])
            vr_t = raw_kv[..., d_half:]
            state.k_raw_pool = kr_t if state.k_raw_pool is None else torch.cat([state.k_raw_pool, kr_t], dim=1)
            state.v_raw_pool = vr_t if state.v_raw_pool is None else torch.cat([state.v_raw_pool, vr_t], dim=1)
        state.doc_id_pool = doc_step if state.doc_id_pool is None else torch.cat([state.doc_id_pool, doc_step], dim=1)

        # 3. Core
        core_slot_blk = self.core[0]
        assert isinstance(core_slot_blk.attn, SlotPyramidAttentionV4)
        l5_idx = len(self.core) - 1
        core_slot_blk.attn.ingest_step(
            state.pyramid[0], core_slot_blk.pre_attn_norm(e_t), eta_l1, doc_step, mod_step, pos_cur,
            enable_slot_compression=use_slot_comp, tau_cold=tau_cold_f,
            tau_hot=(tau_hot_f if state.pyramid[0].adaptive_pages else None),
        )

        h_cur = e_t
        dh_cur = torch.zeros_like(e_t)
        alive = torch.ones((B,), dtype=torch.bool, device=dev)
        entered_real_0 = torch.zeros((B,), dtype=torch.bool, device=dev)
        eta_l5_last = eta_l1.clone()
        sqrt_d = math.sqrt(float(d))
        alpha_l = self.alpha_loop()
        w_depth = self.loop_depth_slope()
        b_r0 = self.loop_r0_bias()
        w_h_unit = F.normalize(self.w_loop.weight[:, :d].float(), dim=-1, eps=1e-6)
        w_dh_unit = F.normalize(self.w_loop.weight[:, d:].float(), dim=-1, eps=1e-6)
        z0_std_inv = torch.rsqrt(self.loop_z0_var_ema.clamp_min(1e-4))
        zr_std_inv = torch.rsqrt(self.loop_zr_var_ema.clamp_min(1e-4))

        for r in range(R_max):
            if not bool(alive.any().item()):
                break
            if use_core_skip:
                u_r, _, _, _, _, _ = compute_split_loop_gate_logits(
                    h_cur, dh_cur, r=r, skip_norm=self.skip_norm,
                    w_h_unit=w_h_unit, w_dh_unit=w_dh_unit, w_loop_meta=self.w_loop_meta,
                    alpha_l=alpha_l, w_depth=w_depth, b_r0=b_r0, b_ctrl_loop=self.b_ctrl_loop,
                    lb_term=lb_f, loop_h_mean_ema=self.loop_h_mean_ema,
                    loop_dh_mean_ema=self.loop_dh_mean_ema, loop_rel_mean_ema=self.loop_rel_mean_ema,
                    loop_z0_mean_ema=self.loop_z0_mean_ema, z0_std_inv=z0_std_inv,
                    loop_zr_mean_ema=self.loop_zr_mean_ema, zr_std_inv=zr_std_inv, sqrt_d=sqrt_d,
                )
                want = (torch.sigmoid(u_r[:, 0]) >= 0.5) & alive
            else:
                want = alive

            if r == 0:
                entered_real_0 = want.clone()
            if not bool(want.any().item()):
                break

            dh_feat = fused_soft_floor_norm_nvrtc(dh_cur, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_cur.dtype)
            z = h_cur
            a2 = core_slot_blk.attn.attend_step(
                state.pyramid[0], core_slot_blk.pre_attn_norm(z),
                doc_cur, pos_cur, state.doc_start_pos,
                state.k_raw_pool, state.v_raw_pool, state.doc_id_pool,
                enable_raw_expand=use_raw_exp, enable_l2_fetch_gate=use_l2_fetch, tau_bw=tau_bw_f,
            )
            pa2 = core_slot_blk.post_attn_norm
            z = fused_residual_anchor_rmsnorm(z, a2, pa2.weight, eps=pa2.eps, init_scale=pa2.init_scale)
            z = self._run_moe(core_slot_blk, z, delta_h_feat=dh_feat, record_stats=False)
            if self.dyn_pkm is not None:
                dz_p = fused_soft_floor_norm_nvrtc(z, h_cur, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                z = self._run_dynpkm(z, delta_h_feat=dz_p, stage="core", record_stats=False)

            lap_r = state.last_active_pos[r]
            lad_r = state.last_active_doc_id[r]
            lat_r = state.last_active_t_phys[r]
            rst_r = ((lap_r < 0) | (doc_cur != lad_r)).unsqueeze(1)
            dn_r = torch.where(lap_r < 0, torch.ones_like(pos_cur), (pos_cur - lap_r).clamp_min(1)).unsqueeze(1)
            dt_r = torch.where(rst_r[:, 0], torch.zeros_like(tp_cur), (tp_cur - lat_r).clamp_min(0.0)).unsqueeze(1)

            w_b4 = want[:, None, None, None]
            w_b3 = want[:, None, None]
            eta_r_l5 = eta_l5_last

            for li in range(1, len(self.core)):
                blk = self.core[li]
                slot_idx = core_slot_base + n_core_kda * r + (li - 1)
                a_k, eta_k, st_k, cst_k = self._run_kda(
                    blk, blk.pre_attn_norm(z),
                    reset_mask=rst_r, dt_phys=dt_r, dn_skip=dn_r,
                    initial_state=state.kda_states[slot_idx], dwconv_state=state.dwconv_buf[slot_idx],
                    return_final_state=True, return_final_conv_state=True,
                    allow_ckpt=False, record_stats=False,
                )
                state.kda_states[slot_idx].copy_(torch.where(w_b4, st_k, state.kda_states[slot_idx]))
                state.dwconv_buf[slot_idx].copy_(torch.where(w_b3, cst_k, state.dwconv_buf[slot_idx]))
                pak = blk.post_attn_norm
                z = fused_residual_anchor_rmsnorm(z, a_k, pak.weight, eps=pak.eps, init_scale=pak.init_scale)
                z = self._run_moe(blk, z, delta_h_feat=dh_feat, record_stats=False)
                if li == l5_idx:
                    eta_r_l5 = eta_k

            state.last_active_pos[r].copy_(torch.where(want, pos_cur, lap_r))
            state.last_active_doc_id[r].copy_(torch.where(want, doc_cur, lad_r))
            state.last_active_t_phys[r].copy_(torch.where(want, tp_cur, lat_r))

            eta_l5_last = torch.where(w_b3, eta_r_l5, eta_l5_last)
            step_delta = w_b3.to(dtype=h_cur.dtype) * (z - h_cur)
            h_cur = h_cur + step_delta
            dh_cur = step_delta
            alive = want

        # 4. Coda
        h_coda = h_cur
        skip_mm = (mod_step[:, 0] != 0) & (~entered_real_0)
        has_skip_mm = bool((modality_id is not None) and bool(skip_mm.any().item()))
        skip_mm_2d = skip_mm.unsqueeze(1)
        act_rows = (~skip_mm).nonzero(as_tuple=False).squeeze(-1) if has_skip_mm else None

        for ci, c_blk in enumerate(self.coda):
            assert isinstance(c_blk.attn, KDAPlusAttentionV4)
            c_slot_idx = n_pre + ci
            a_c, _, st_c, cst_c = self._run_kda(
                c_blk, c_blk.pre_attn_norm(h_coda),
                reset_mask=reset_step, dt_phys=dt_step,
                q_zero_mask=(skip_mm_2d if has_skip_mm else None),
                initial_state=state.kda_states[c_slot_idx], dwconv_state=state.dwconv_buf[c_slot_idx],
                return_final_state=True, return_final_conv_state=True,
                allow_ckpt=False, record_stats=False,
            )
            state.kda_states[c_slot_idx].copy_(st_c)
            state.dwconv_buf[c_slot_idx].copy_(cst_c)
            pa_c = c_blk.post_attn_norm
            if has_skip_mm:
                keep_c = (~skip_mm_2d).unsqueeze(-1).to(dtype=h_coda.dtype)
                h_coda = h_coda + keep_c * pa_c(a_c)
                if act_rows is not None and act_rows.numel() > 0:
                    hc_act = h_coda.index_select(0, act_rows)
                    hc_out = self._run_moe(c_blk, hc_act, delta_h_feat=None, record_stats=False)
                    h_coda = h_coda.index_copy(0, act_rows, hc_out)
            else:
                h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
                h_coda = self._run_moe(c_blk, h_coda, delta_h_feat=None, record_stats=False)

        out_h = self.norm_f(h_coda)
        state.pos.add_(1)
        state.last_doc_id.copy_(doc_cur)
        state.last_t_phys.copy_(tp_cur)
        return self._project_logits(out_h), state

    @torch.no_grad()
    def generate_iter(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        last_token_only: bool = True,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        use_streaming: bool = True,
        sleep_delta: dict[str, torch.Tensor] | None = None,
    ):
        if idx.ndim != 2 or idx.size(0) != 1:
            raise ValueError(
                f"generate_iter 仅支持单条序列输入 [1, T]，得到 {tuple(idx.shape)}；批量生成 (B > 1) 请使用 generate_batch()。"
            )
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if max_new_tokens <= 0:
            return

        budget_kw = dict(
            loop_steps=loop_steps, beta_compute=beta_compute, beta_cold=beta_cold,
            beta_storage=beta_storage, beta_hot=beta_hot, beta_bw=beta_bw,
            loop_bias_offset=loop_bias_offset, slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset, bw_bias_offset=bw_bias_offset,
        )
        with self.apply_sleep_delta(sleep_delta, scale=1.0), self.eval_bf16_cache():
            if use_streaming:
                logits_pre, state = self.prefill(idx[:, -self.cfg.sequence_len:], **budget_kw)
                logits_last = logits_pre[:, -1, :]
                for step_i in range(max_new_tokens):
                    if step_i > 0:
                        logits_step, state = self.step_decode(next_id, state, **budget_kw)
                        logits_last = logits_step[:, -1, :]
                    next_id = sample_next_token(
                        logits_last, idx,
                        temperature=temperature, top_k=top_k,
                        repetition_penalty=repetition_penalty,
                        no_repeat_ngram_size=no_repeat_ngram_size,
                    )
                    idx = torch.cat([idx, next_id], dim=1)
                    yield int(next_id.item())
                return

            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.sequence_len:]
                logits, _ = self(idx_cond, last_token_only=last_token_only, record_stats=False, **budget_kw)
                assert logits is not None
                next_id = sample_next_token(
                    logits[:, -1, :], idx_cond,
                    temperature=temperature, top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )
                idx = torch.cat([idx, next_id], dim=1)
                yield int(next_id.item())

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        last_token_only: bool = True,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        use_streaming: bool = True,
        sleep_delta: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if idx.ndim != 2 or idx.size(0) != 1:
            raise ValueError(
                f"generate 仅支持单条序列输入 [1, T]，得到 {tuple(idx.shape)}；批量生成 (B > 1) 请使用 generate_batch()。"
            )
        new_ids = list(self.generate_iter(
            idx, max_new_tokens, temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
            loop_steps=loop_steps, last_token_only=last_token_only,
            beta_compute=beta_compute, beta_cold=beta_cold, beta_storage=beta_storage,
            beta_hot=beta_hot, beta_bw=beta_bw, loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset, use_streaming=use_streaming, sleep_delta=sleep_delta,
        ))
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)

    @torch.no_grad()
    def generate_batch(
        self,
        prompts_ids: list[list[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        loop_steps: int | None = None,
        device: torch.device | None = None,
        beta_compute: float = 1.0,
        beta_cold: float | None = None,
        beta_storage: float | None = None,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        loop_bias_offset: float | None = None,
        slot_bias_offset: float | None = None,
        page_bias_offset: float | None = None,
        bw_bias_offset: float | None = None,
        sleep_delta: dict[str, torch.Tensor] | None = None,
    ) -> list[list[int]]:
        """右填充锁步批量解码（兼容任意不同长度提示词）。"""
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        B = len(prompts_ids)
        if B == 0:
            return []
        dev = device if device is not None else next(self.parameters()).device
        seq_cap = int(self.cfg.sequence_len)
        pad_id = CTRL_PAD_ID if self.cfg.vocab_size > CTRL_PAD_ID else 0
        bos_id = CTRL_BOS_ID if self.cfg.vocab_size > CTRL_BOS_ID else 0
        seqs = [list(p[-seq_cap:]) if p else [bos_id] for p in prompts_ids]
        if max_new_tokens <= 0:
            return seqs

        max_init = max(len(s) for s in seqs)
        total_cap = min(seq_cap, max_init + max_new_tokens)
        buf = torch.full((B, total_cap), pad_id, dtype=torch.long, device=dev)
        doc_buf = torch.ones((B, total_cap), dtype=torch.int32, device=dev)
        cur_lens = [len(s) for s in seqs]
        for i, s in enumerate(seqs):
            buf[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            doc_buf[i, :len(s)] = 0

        with self.apply_sleep_delta(sleep_delta, scale=1.0), self.eval_bf16_cache():
            for _ in range(max_new_tokens):
                for i in range(B):
                    if cur_lens[i] >= seq_cap:
                        buf[i, :-1] = buf[i, 1:].clone()
                        doc_buf[i, :-1] = doc_buf[i, 1:].clone()
                        cur_lens[i] = seq_cap - 1
                win_len = max(cur_lens)
                if win_len >= buf.size(1):
                    buf = torch.cat([buf, torch.full((B, 1), pad_id, dtype=torch.long, device=dev)], dim=1)
                    doc_buf = torch.cat([doc_buf, torch.ones((B, 1), dtype=torch.int32, device=dev)], dim=1)
                idx_cond = buf[:, :win_len]
                doc_cond = doc_buf[:, :win_len]
                q_last = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=dev)

                logits, _ = self(
                    idx_cond, doc_id=doc_cond, loop_steps=loop_steps, query_last_idx=q_last,
                    beta_compute=beta_compute, beta_cold=beta_cold, beta_storage=beta_storage,
                    beta_hot=beta_hot, beta_bw=beta_bw, loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset, page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset, record_stats=False,
                )
                assert logits is not None
                logits_f = logits[:, -1, :].float()

                for i in range(B):
                    cl = cur_lens[i]
                    seq_row = idx_cond[i, :cl]
                    if repetition_penalty != 1.0:
                        _apply_repetition_penalty(logits_f[i], seq_row, repetition_penalty)
                    if no_repeat_ngram_size > 0:
                        _ban_repeat_ngrams(seq_row, logits_f[i], no_repeat_ngram_size)

                logits_f = logits_f / max(temperature, 1e-6)
                if top_k is not None:
                    v, _ = torch.topk(logits_f, min(top_k, logits_f.size(-1)))
                    logits_f[logits_f < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits_f, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
                next_list = next_ids.tolist()
                for i in range(B):
                    pos = cur_lens[i]
                    buf[i, pos] = next_ids[i]
                    doc_buf[i, pos] = 0
                    cur_lens[i] = pos + 1
                    seqs[i].append(int(next_list[i]))
        return seqs


def build_loop_omni_v4_model(model_cfg, compute_dtype: torch.dtype | None = None) -> LoopOmniV4Model:
    """由统一配置装配并初始化 LoopOmniV4Model。"""
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    raw = {
        k: (list(v) if isinstance(v, list) else v)
        for k, v in DEFAULT_LOOP_OMNI_V4_PARAMS.items()
    }
    extra = getattr(model_cfg, "loop_omni_v4", None) or {}
    raw.update(extra)
    valid_names = {f.name for f in fields(LoopOmniV4Config)}
    filtered = {k: v for k, v in raw.items() if k in valid_names}
    cfg = LoopOmniV4Config(
        sequence_len=model_cfg.sequence_len,
        vocab_size=model_cfg.vocab_size,
        n_embd=model_cfg.n_embd,
        n_head=model_cfg.n_head,
        head_dim=model_cfg.head_dim,
        **filtered,
    )
    model = LoopOmniV4Model(cfg, compute_dtype=compute_dtype)
    model.init_weights()
    return model


if V4_MODEL_SPEC.name not in MODEL_REGISTRY:
    register_model(V4_MODEL_SPEC)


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
    "V4_MODEL_SPEC",
    "V4_OPTIM_POLICY",
    "Vision2DRoPEAttnBlock",
    "VisionConvStem",
    "VisionFrontendV4",
    "_resolve_beta_cold",
    "_symmetric_trapezoidal_ste",
    "_validate_budget_betas",
    "_validate_positive_beta",
    "apply_2d_axial_rope",
    "build_loop_omni_v4_model",
]
