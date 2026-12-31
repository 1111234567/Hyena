# -*- coding: utf-8 -*-
r"""Loop-Omni v0.4.0（`3+4+1` 单金字塔 · 步进方差全几何三级记忆 · 拆分 `r=0/r>=1` 球面 LoopGate + 可学 `alpha_loop` · 6 组全网睡眠教师）主模型实现。

严格对齐 `docs/loop_omni_v0.4.0_spec.md` 与 `211,830,213` 精确唯一参数账本（`3+4+1` 单金字塔 `7 KDA+ : 1 SlotMHA` + 可学 `raw_alpha_loop` + `w_loop_meta[3]` 外置有界线性深度项与独立 `r=0` 截距）：
- 总唯一参数：`211,830,213`（非嵌入 `178,275,781` + 绑定词表 `wte/lm_head` `33,554,432`）
- 清醒路径：`200,013,751`（`VisionFrontendV4` `2,416,424` + `AudioConvStem` `980,224` +
  `7L KDA+` `9,254,168` + `1L SlotMHA(步进方差几何L1/L2+VOI)+W_raw` `1,677,424` + `4L PC MoE` `22,036,480` +
  `4L Core MoE` `110,362,624` + `DynPKM` `19,711,490` + `Norms+LoopGate+alpha_loop+w_beta_loop` `20,485` + `wte`）
- 睡眠双翼：`11,816,462`（`SleepPrelude 2L` `5,773,312` + `SleepCoda 2L` `5,773,312` + `norm_sleep` `512` +
  5 个全网睡眠教师控制头 `sleep_w_teach/obs/distill/plast/decay` `269,326`），清醒期 **0 FLOPs**。

核心设计锁定：
1. **纯 Pre-Norm 残差（`anchor_orth_decay = 0.0` 锁定）**：
   彻底删除 `c_r = 2p - 1`、`InfiLoop`、`mu_loop_mod`、`mu_slot_head`、`L1` 独立滑窗层与主干 `frame_id` 双向分支。
2. **单金字塔步进方差全几何三级记忆（0 学习型记忆门控参、0 记忆 STE、0 PI）**：
   - **L1 冷存几何凝聚**：同段相邻词步进方差因果 EMA `k_var_ema [H]`（初值 `2*dh`）产出 `σ_{k,h}`，归一化 `||k_t - k̄_open||_2 / σ_{k,h} > τ_cold`（初值 `1.0`，平滑无 STE `w_eff = sigmoid(w_w(x_norm))`），推理 `β_cold` 直接 `τ_cold * β_cold^0.5`；
   - **L2 热存几何凝聚 + `GaussMax`**：同头同文档相邻闭合槽步进方差因果 EMA `slot_var_ema [H]`（初值 `2*dh`）产出 `σ_{slot,h}`，归一化 `||k_s - k̄_page||_2 / σ_{slot,h} > τ_hot`（初值 `1.0`，`c ∈ [4, 32]`）；每页单标量 `page_disp`（`σ_p`），`score_GM = q·k̄_p + (||q||/√dh)·σ_p·√(2 ln c_p)`，推理 `β_hot` 直接 `τ_hot * β_hot^0.5`；
   - **冷→热带宽精确 `VOI`**：`VOI = lse_needle - lse_hot > τ_bw`（训练与推理统一按需跳过冷核），单金字塔目标 `T_bw = T_comp · T_fetch · slots_per_fetch_ref`（200M 稳态 `25.5`），推理 `β_bw` 直接 `τ_bw + log(β_bw)`。
3. **全网唯一学习型标量门控 `LoopGate`（保留 `R ∈ [0, 8]`，严格拆分 `r=0/r>=1` 因果 EMA + 可学 `alpha_loop` + `tanh` 外有界线性深度斜率与独立 `b_r0` + 一阶牛顿 + 包络 KKT）**：
   - `r == 0` 仅用 `h_c`、独立 `(loop_z0_mean_ema, loop_z0_var_ema)` 与 `tanh` 外有界独立截距 `b_r0 = 2·tanh(w_loop_meta[2]/2) ∈ (-2, +2)`；`r >= 1` 独立统计 `(loop_dh_mean_ema, loop_rel_mean_ema, loop_zr_mean_ema, loop_zr_var_ema)` 与 `tanh` 外有界非正线性深度斜率 `w_depth = -1.2·sigmoid(w_loop_meta[0]) ∈ (-1.2, 0)`（按 `w_depth·(r - 1)` 施加于 `4·tanh(α·z_std/4)` 之外，永不推偏 `tanh` 工作点、外推 `R→16` 必然停机）；初值 `alpha_loop = 0.35`, `w_loop_meta = [0.0, 0.3, 0.65]`（`w_depth=-0.60, b_r0=+0.628`）, `b_ctrl_loop = +1.6`（步 1 期望深度 `~4.1`、零开局黑屏、零 U 型双峰、稳态 `b_ctrl_loop` 恒低稳）；
   - `ε = 0.05` 对称梯形探针 STE + Horvitz-Thompson `(1-ε)^(-r)` 生存加权；
   - 一阶灵敏度归一化牛顿阈值 `b_ctrl_loop`（完全解耦于 `lr_mult`）+ 名义微批纯 CE hook 包络 KKT 影子价 `lambda_loop` + 单自校准 `w_beta_loop`；
   - `post_step()` 合并全部步内统计为单次融合 DDP `all_reduce`。
4. **`3+4+1` 单金字塔清醒主干（`7 KDA+ v4 : 1 三级 SlotMHA v4`）与 Tier-1 无同步跨微批 KDA+ Carry**：
   - Prelude `3L KDA+`（`DynPKM #1` 挂在 `pkm_pre_idx = max(0, len(prelude) - 2)`，即 `L1` 后经 `L2` 消化写入 `e_anchor`）；Core `4L`（`L3 SlotMHA` + `DynPKM #2` + `L4-L6 KDA+`）；Coda `1L` 纯读出 `L7 KDA+ + PC MoE`（保留极简 `skip_mm`）；
   - 解除 `sequence_len` 硬长度锁，原生 `kda_carry_state` 按 `prelude.{pi} / core.{li} / coda.{ci}` 通用遍历。
5. **视觉前端 `VisionFrontendV4`**：
   `VisionConvStem` + 2D 归一化坐标 MLP (`4→64→d`，`H_p=1` 安全) + `1L` 单帧双向 `2D Axial RoPE (base=100.0)` MHA（无 SwiGLU）。
6. **Phase 3A 蝶形双翼 6 组全网睡眠教师（`src/sleep_v4.py`）**：
   `SleepPrelude (2L 双向 1D-RoPE)` → 共享 `Core (doc_id=0, record_stats=False, beta=0.2)` → `SleepCoda (2L)` → `norm_sleep`
   → 5 头产出 `(h_teach, eta_obs, eta_distill, alpha_m[6], gamma_m[6])`；仅对 6 组 `>=2D` 清醒权重矩阵（`196,543,488`，`136` 张矩阵）
   做 `C=512` 分块解析 Softmax + `uint16` 锚定 KL + 路由加权稀疏命中质量 `M_u/(1+M_u)` + `1/fan_in` μP 更新，并以冻结掩码隐态 Clairaut-JVP 端到端反传。
7. **完备流式状态 `LoopOmniV4State`**：
   `prefill` + `step_decode`（`n_pre + n_coda + (len(core)-1)*R_max` 份 `KDA+` 态与 `DWConv` 尾缓冲 + 每圈 `last_active` 指针 + 仅 `1` 份增量几何凝聚 L1/L2 金字塔，覆盖 `R=0` 与 `skip_mm`）与整段前向严格数值等价。
"""
from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .common import pick_compute_dtype, pick_device
from .fused_ops_nvrtc import (
    fused_cross_entropy_linear,
    fused_head_anchor_rmsnorm,
    fused_kda_gate_prep_v4,
    fused_residual_anchor_rmsnorm,
    fused_soft_floor_norm_nvrtc,
)
from .layers_common import (
    AnchorRMSNorm,
    AudioConvStem,
    BF16Linear,
    CTRL_BOS_ID,
    CTRL_PAD_ID,
    DynPKM,
    HeadAnchorRMSNorm,
    Linear,
    V3DynPKM,
    V3IsoExpMoE,
    VisionConvStem,
    _BF16ShadowBMMFn,
    _ChunkedFP8CrossEntropy,
    _DELTA_H_SOFT_FLOOR_SQ,
    _SDPASinkFn,
    _VALID_CKPT_MODES,
    _apply_repetition_penalty,
    _ban_repeat_ngrams,
    _run_bf16_linear,
    _run_stacked_linear_split,
    _scale_grad,
    _sync_bf16_tensor_shadow,
    _sync_stacked_bf16_shadow,
    refresh_all_bf16_shadows,
)

LOOP_OMNI_V4_VERSION = "0.4.0"

# 默认 200M 参考档参数字典（总唯一参数严格 = 211,830,213；清醒 200,013,751 + 睡眠双翼 11,816,462）
DEFAULT_LOOP_OMNI_V4_PARAMS: dict[str, Any] = {
    "prelude_layers": 3,
    "core_layers": 4,
    "coda_layers": 1,
    "loop_steps": 4,
    "anchor_orth_decay": 0.0,
    "kda_rank": 128,
    "d_raw": 128,
    "m_max": 1_000_000,  # M_1=inf 哨兵（与 src/config.py、slot_mha_v4_nvrtc.py 对齐；T >= m_max 时自动抬高避免硬切槽）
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


# ---------------------------------------------------------------------------
# 配置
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
    m_max: int = 1_000_000  # M_1=inf 哨兵；SlotPyramidAttentionV4 对 >=1_000_000 自动保 m_max > T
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
    # 内部常量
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
# NVRTC v4 内核桥接与干净回退
# ---------------------------------------------------------------------------

_FN_SUPPORTS_ACTIVE_MASK: dict[Any, bool] = {}


def _supports_active_mask(fn: Any) -> bool:
    res = _FN_SUPPORTS_ACTIVE_MASK.get(fn)
    if res is None:
        res = "active_mask" in inspect.signature(fn).parameters
        _FN_SUPPORTS_ACTIVE_MASK[fn] = res
    return res


def _run_kda_v4_dwconv_l2norm(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor,
    *,
    q_zero_mask: torch.Tensor | None = None,
    m_fwd_mask: torch.Tensor | None = None,
    H: int = 8,
    dh: int = 64,
    dwconv_state: torch.Tensor | None = None,
    return_final_conv_state: bool = False,
):
    from . import kda_plus_v4_nvrtc as kda4

    if qkv_proj.is_cuda and kda4.kda_plus_v4_available():
        fn = kda4.fused_kda_qkv_dwconv_l2norm_v4
    else:
        fn = kda4.fused_kda_qkv_dwconv_l2norm_v4_eager
    return fn(
        qkv_proj, q_conv, k_conv, v_conv, reset_mask,
        q_zero_mask=q_zero_mask,
        m_fwd_mask=m_fwd_mask,
        H=H,
        dh=dh,
        dwconv_state=dwconv_state,
        return_final_conv_state=return_final_conv_state,
    )


def _run_kda_v4_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    return_final_state: bool = False,
    detach_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from . import kda_plus_v4_nvrtc as kda4

    if q.is_cuda and kda4.kda_plus_v4_available():
        fn = kda4.kda_plus_chunk_wy_v4_nvrtc
    else:
        fn = kda4.kda_plus_chunk_wy_v4_eager
    kwargs: dict[str, Any] = {
        "reset_mask": reset_mask,
        "initial_state": initial_state,
        "return_final_state": return_final_state,
        "detach_final_state": detach_final_state,
    }
    if "chunk_size" in inspect.signature(fn).parameters:
        kwargs["chunk_size"] = chunk_size
    return fn(q, k, v, log_alpha, beta_e, beta_w, **kwargs)


def _run_slot_v4_compress_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    *,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 4.0,
) -> dict[str, Any]:
    from . import slot_mha_v4_nvrtc as slot4

    return slot4.slot_compress_kv_v4(
        k, v, u_b, w_raw, forced_open, rand_open, doc_id,
        frame_id=None, m_max=m_max, s_cap_ratio=s_cap_ratio,
    )


def _run_slot_v4_attend_cached(
    q: torch.Tensor,
    compressed: dict[str, Any],
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    from . import slot_mha_v4_nvrtc as slot4

    return slot4.slot_attend_cached_v4(
        q, compressed, doc_id, sink_sigma, ssmax_gamma,
        frame_id=None,
        query_indices=query_indices,
        expand_beta0=expand_beta0,
        expand_beta1=expand_beta1,
        top_k=top_k,
    )


def _run_slot_v4_compress_and_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u_b: torch.Tensor,
    w_raw: torch.Tensor,
    forced_open: torch.Tensor,
    rand_open: torch.Tensor,
    doc_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    ssmax_gamma: torch.Tensor,
    *,
    query_indices: torch.Tensor | None = None,
    m_max: int = 1_000_000,
    s_cap_ratio: float = 4.0,
    expand_beta0: torch.Tensor | None = None,
    expand_beta1: torch.Tensor | None = None,
    top_k: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    from . import slot_mha_v4_nvrtc as slot4

    return slot4.slot_compress_and_attn_v4(
        q, k, v, u_b, w_raw, forced_open, rand_open,
        doc_id, sink_sigma, ssmax_gamma,
        frame_id=None,
        query_indices=query_indices,
        m_max=m_max,
        s_cap_ratio=s_cap_ratio,
        expand_beta0=expand_beta0,
        expand_beta1=expand_beta1,
        top_k=top_k,
    )


def _run_raw_v4_micro_attn(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    top_slot_starts: torch.Tensor,
    top_slot_lens: torch.Tensor,
    top_slot_alpha: torch.Tensor,
    query_pos: torch.Tensor,
    doc_id: torch.Tensor,
    theta_raw: torch.Tensor,
    *,
    lambda_route: float = 0.1,
    max_raw_tokens: int = 96,
    group_size: int = 10,
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    from . import slot_mha_v4_nvrtc as slot4

    use_cuda = bool(q_raw.is_cuda and slot4.slot_mha_v4_available())
    fn = slot4.raw_mqa_micro_attn_v4 if use_cuda else slot4.raw_mqa_micro_attn_v4_eager
    if active_mask is not None:
        if _supports_active_mask(fn):
            return fn(
                q_raw, k_raw, v_raw,
                top_slot_starts, top_slot_lens, top_slot_alpha,
                query_pos, doc_id, theta_raw,
                frame_id=None,
                lambda_route=lambda_route,
                max_raw_tokens=max_raw_tokens,
                group_size=group_size,
                active_mask=active_mask,
            )
        base_fn = slot4.raw_mqa_micro_attn if use_cuda else slot4.raw_mqa_micro_attn_eager
        if _supports_active_mask(base_fn):
            frm = torch.full_like(doc_id, -1, dtype=torch.int32)
            return base_fn(
                q_raw, k_raw, v_raw,
                top_slot_starts, top_slot_lens, top_slot_alpha,
                query_pos, doc_id, frm, theta_raw,
                lambda_route=float(lambda_route),
                max_raw_tokens=int(max_raw_tokens),
                group_size=int(group_size),
                active_mask=active_mask,
            )
    return fn(
        q_raw, k_raw, v_raw,
        top_slot_starts, top_slot_lens, top_slot_alpha,
        query_pos, doc_id, theta_raw,
        frame_id=None,
        lambda_route=lambda_route,
        max_raw_tokens=max_raw_tokens,
        group_size=group_size,
    )


def _resolve_beta_cold(beta_cold: float | None, beta_storage: float | None) -> float:
    """四维预算轴向后兼容解析：优先 beta_cold，其次旧别名 beta_storage，缺省 1.0。"""
    if beta_cold is not None:
        return float(beta_cold)
    if beta_storage is not None:
        return float(beta_storage)
    return 1.0


def _validate_positive_beta(name: str, val: float) -> float:
    fval = float(val)
    if not (math.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} 必须为有限正数 (> 0)，得到 {val!r}")
    return fval


def _validate_budget_betas(
    beta_compute: float,
    beta_cold: float | None,
    beta_storage: float | None,
    beta_hot: float,
    beta_bw: float,
) -> tuple[float, float, float, float]:
    """统一校验四门控预算倍率均为有限正数，返回 `(beta_compute, eff_beta_cold, beta_hot, beta_bw)`。"""
    bc = _validate_positive_beta("beta_compute", beta_compute)
    if beta_cold is not None:
        _validate_positive_beta("beta_cold", beta_cold)
    if beta_storage is not None:
        _validate_positive_beta("beta_storage", beta_storage)
    eff_cold = _resolve_beta_cold(beta_cold, beta_storage)
    bh = _validate_positive_beta("beta_hot", beta_hot)
    bb = _validate_positive_beta("beta_bw", beta_bw)
    return bc, eff_cold, bh, bb


def _extract_kda_carry_entry(
    carry_state: dict[str, Any] | None,
    layer_key: str,
    layer_idx: int,
    loop_r: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """从 kda_carry_state 按层名（含 `core.{li}.r{r}` 或 `loops`）或层下标读取 `(S, dwconv_state)`。"""
    if not carry_state:
        return None, None
    flat_r_key = f"{layer_key}.r{loop_r}"
    if flat_r_key in carry_state:
        entry_r = carry_state[flat_r_key]
        if isinstance(entry_r, dict):
            return entry_r.get("S"), entry_r.get("dwconv", entry_r.get("dwconv_state"))
        if isinstance(entry_r, (tuple, list)) and len(entry_r) >= 2:
            return entry_r[0], entry_r[1]
    entry = carry_state.get(layer_key)
    if entry is None and layer_idx in carry_state:
        entry = carry_state[layer_idx]
    if entry is None:
        return None, None
    if isinstance(entry, dict):
        if "loops" in entry and isinstance(entry["loops"], dict):
            loop_entry = entry["loops"].get(loop_r)
            if loop_entry is not None:
                if isinstance(loop_entry, dict):
                    return loop_entry.get("S"), loop_entry.get("dwconv", loop_entry.get("dwconv_state"))
                if isinstance(loop_entry, (tuple, list)) and len(loop_entry) >= 2:
                    return loop_entry[0], loop_entry[1]
            if loop_r > 0:
                return None, None
        return entry.get("S"), entry.get("dwconv", entry.get("dwconv_state"))
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        if loop_r > 0:
            return None, None
        return entry[0], entry[1]
    return None, None


def _mask_kda_carry_pair(
    init_s: torch.Tensor | None,
    init_dw: torch.Tensor | None,
    carry_bool: torch.Tensor | None,
    *,
    B: int,
    device: torch.device,
    conv_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """按 `[B]` bool 掩码零同步清零非延续行的 KDA+ 状态（严禁 `.item()` 触发 CPU-GPU 同步）。"""
    s_out: torch.Tensor | None = None
    dw_out: torch.Tensor | None = None
    if init_s is not None:
        if int(init_s.size(0)) != B:
            raise ValueError(f"kda_carry_state S batch 维 {int(init_s.size(0))} != 输入 batch {B}")
        s_t = init_s.detach().to(device=device, dtype=torch.float32)
        if carry_bool is not None:
            s_out = torch.where(carry_bool.view(B, 1, 1, 1), s_t, s_t.new_zeros(()))
        else:
            s_out = s_t
    if init_dw is not None:
        if int(init_dw.size(0)) != B:
            raise ValueError(f"kda_carry_state dwconv batch 维 {int(init_dw.size(0))} != 输入 batch {B}")
        dw_t = init_dw.detach().to(device=device, dtype=conv_dtype)
        if carry_bool is not None:
            dw_out = torch.where(carry_bool.view(B, 1, 1), dw_t, dw_t.new_zeros(()))
        else:
            dw_out = dw_t
    return s_out, dw_out


def _refresh_all_bf16_shadows_v4(module: nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    """刷新全部 persistent=False BF16 权重影子（统一委托 `layers_common.refresh_all_bf16_shadows`）。"""
    refresh_all_bf16_shadows(module, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. 视觉前端 VisionFrontendV4（2,416,424 参 @ d=512, H=8, dh=64）
# ---------------------------------------------------------------------------

def apply_2d_axial_rope(
    x: torch.Tensor,
    y_coord: torch.Tensor,
    x_coord: torch.Tensor,
    inv_freq: torch.Tensor,
) -> torch.Tensor:
    """对 [..., H, dh] 或 [..., dh] 应用横向/竖向分半 2D Axial RoPE（base=100.0）。

    前半 dh//2 按竖向 y 旋转，后半 dh//2 按横向 x 旋转；点积严格仅依赖相对位移 (dy, dx)。
    """
    dh = x.size(-1)
    half = dh // 2
    n_pairs = half // 2
    # y_coord / x_coord shape matches x.shape[:-2] (if x is [..., H, dh]) or x.shape[:-1]
    if x.ndim == y_coord.ndim + 2:
        # x: [..., H, dh], coord: [...]
        yc = y_coord.float().unsqueeze(-1).unsqueeze(-1)  # [..., 1, 1]
        xc = x_coord.float().unsqueeze(-1).unsqueeze(-1)
    else:
        yc = y_coord.float().unsqueeze(-1)
        xc = x_coord.float().unsqueeze(-1)

    omega = inv_freq.to(device=x.device, dtype=torch.float32)  # [n_pairs]

    def _rot(xh: torch.Tensor, coord: torch.Tensor) -> torch.Tensor:
        ang = coord * omega  # [..., n_pairs]
        c = ang.cos().to(dtype=xh.dtype)
        s = ang.sin().to(dtype=xh.dtype)
        p = xh.reshape(*xh.shape[:-1], n_pairs, 2)
        return torch.stack([p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c], dim=-1).flatten(-2)

    return torch.cat([_rot(x[..., :half], yc), _rot(x[..., half:], xc)], dim=-1)


class CoordMLP2D(nn.Module):
    """2D 归一化坐标 MLP：4 -> 64 -> d（含 bias，d=512 时精确 33,600 参，H_p=1 单行 OCR 安全）。"""

    def __init__(self, d_model: int = 512, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = BF16Linear(4, hidden_dim, bias=True)
        self.fc2 = BF16Linear(hidden_dim, d_model, bias=True)

    @staticmethod
    def build_coord_features(
        y_pos: torch.Tensor,
        x_pos: torch.Tensor,
        h_p: torch.Tensor | int,
        w_p: torch.Tensor | int,
    ) -> torch.Tensor:
        """构造 `[y/max(H_p-1,1), x/max(W_p-1,1), log(H_p/16), log(W_p/16)]`，杜绝 H_p=1 除零 NaN。"""
        yf = y_pos.float()
        xf = x_pos.float()
        if isinstance(h_p, int):
            h_denom = float(max(h_p - 1, 1))
            h_log = torch.full_like(yf, math.log(max(h_p, 1) / 16.0))
        else:
            hf = h_p.float().clamp_min(1.0)
            h_denom = (hf - 1.0).clamp_min(1.0)
            h_log = torch.log(hf / 16.0)
        if isinstance(w_p, int):
            w_denom = float(max(w_p - 1, 1))
            w_log = torch.full_like(xf, math.log(max(w_p, 1) / 16.0))
        else:
            wf = w_p.float().clamp_min(1.0)
            w_denom = (wf - 1.0).clamp_min(1.0)
            w_log = torch.log(wf / 16.0)
        return torch.stack([yf / h_denom, xf / w_denom, h_log, w_log], dim=-1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(coords)))


class Vision2DRoPEAttnBlock(nn.Module):
    """单帧双向 2D Axial RoPE (base=100.0) Pre-Norm MHA（无 SwiGLU，d=512 时精确 1,312,776 参）。"""

    def __init__(self, d_model: int, n_head: int, head_dim: int, *, rope_base: float = 100.0, init_scale: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.rope_base = float(rope_base)
        self.attn_scale = 1.0 / math.sqrt(float(head_dim))

        self.pre_attn_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(d_model, init_scale=float(init_scale))
        self.wq = BF16Linear(d_model, d_model, bias=False)
        self.wk = BF16Linear(d_model, d_model, bias=False)
        self.wv = BF16Linear(d_model, d_model, bias=False)
        self.wo = BF16Linear(d_model, d_model, bias=False)
        self.w_gate = BF16Linear(d_model, d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((n_head,), -2.0, dtype=torch.float32))

        half = head_dim // 2
        n_pairs = half // 2
        omega = float(rope_base) ** (-2.0 * torch.arange(n_pairs, dtype=torch.float32) / float(half))
        self.register_buffer("inv_freq", omega, persistent=False)

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def _bidir_sdpa_sink(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q, k, v: [B, H, L, dh]; attn_mask: [B, 1, L, L] bool (True=visible) or None (all visible)."""
        B, H, L, dh = q.shape
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            try:
                if attn_mask is None:
                    bias_e = None
                else:
                    neg_inf = q.new_full((), float("-inf"))
                    zero = q.new_zeros(())
                    bias_e = torch.where(attn_mask, zero, neg_inf).expand(B, H, L, L)
                return _SDPASinkFn.apply(q, k, v, bias_e, self.sink_sigma, False, self.attn_scale)
            except RuntimeError:
                pass
        k_sink = torch.cat([k.new_zeros((B, H, 1, dh)), k], dim=2)
        v_sink = torch.cat([v.new_zeros((B, H, 1, dh)), v], dim=2)
        bias = q.new_full((B, H, L, L + 1), float("-inf"))
        bias[:, :, :, 0] = self.sink_sigma.to(dtype=q.dtype).view(1, H, 1)
        if attn_mask is None:
            bias[:, :, :, 1:] = 0.0
        else:
            zero_fill = bias.new_zeros((1, 1, 1, 1)).expand(B, H, L, L)
            bias[:, :, :, 1:] = torch.where(attn_mask.expand(B, H, L, L), zero_fill, bias[:, :, :, 1:])
        return F.scaled_dot_product_attention(q, k_sink, v_sink, attn_mask=bias, scale=self.attn_scale)

    def forward(
        self,
        x: torch.Tensor,
        y_coord: torch.Tensor,
        x_coord: torch.Tensor,
        frame_group_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [B, L, d], y_coord/x_coord: [B, L], frame_group_id: [B, L] int64 (同值互看，异值严隔)。"""
        B, L, d = x.shape
        if L == 0:
            return x
        H, dh = self.n_head, self.head_dim
        xn = self.pre_attn_norm(x)
        q_r, k_r, v_r, g_l = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, xn, (d, d, d, d)
        )
        q = apply_2d_axial_rope(self.q_norm(q_r.view(B, L, H, dh)), y_coord, x_coord, self.inv_freq).transpose(1, 2)
        k = apply_2d_axial_rope(self.k_norm(k_r.view(B, L, H, dh)), y_coord, x_coord, self.inv_freq).transpose(1, 2)
        v = v_r.view(B, L, H, dh).transpose(1, 2)

        if frame_group_id is None:
            o = self._bidir_sdpa_sink(q, k, v, attn_mask=None)
        else:
            vis = (frame_group_id[:, :, None] == frame_group_id[:, None, :]).unsqueeze(1)  # [B, 1, L, L]
            o = self._bidir_sdpa_sink(q, k, v, attn_mask=vis)

        o_flat = o.transpose(1, 2).contiguous().view(B, L, d) * torch.sigmoid(g_l)
        out = self.wo(o_flat)
        pa = self.post_attn_norm
        return fused_residual_anchor_rmsnorm(x, out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)


class VisionFrontendV4(nn.Module):
    """Loop-Omni v0.4.0 视觉前端：ConvStem + 2D 坐标 MLP + 1L 单帧双向 2D Axial RoPE (base=100.0)。"""

    def __init__(self, d_model: int = 512, n_head: int = 8, head_dim: int = 64, *, rope_base: float = 100.0, init_scale: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.conv_stem = VisionConvStem(d_model)
        self.coord_mlp = CoordMLP2D(d_model, hidden_dim=64)
        self.attn_block = Vision2DRoPEAttnBlock(d_model, n_head, head_dim, rope_base=rope_base, init_scale=init_scale)

    def forward_images(self, images: torch.Tensor) -> torch.Tensor:
        """整图输入 `[N_img, 3, H, W]`（自动右/底最小补齐至 16 倍数）→ `[N_img, H_p * W_p, d]`。"""
        N, _, H, W = images.shape
        pad_h = (16 - (H % 16)) % 16
        pad_w = (16 - (W % 16)) % 16
        if pad_h > 0 or pad_w > 0:
            images = F.pad(images, (0, pad_w, 0, pad_h))
        feat_map = self.conv_stem(images)  # [N, d, H_p, W_p]
        if feat_map.ndim == 2:
            # 16x16 单 patch 图像特例
            H_p, W_p = 1, 1
            tokens = feat_map.unsqueeze(1)
        else:
            _, d, H_p, W_p = feat_map.shape
            tokens = feat_map.flatten(2).transpose(1, 2).contiguous()  # [N, H_p*W_p, d]

        dev = tokens.device
        yy = torch.arange(H_p, device=dev, dtype=torch.int64).repeat_interleave(W_p)
        xx = torch.arange(W_p, device=dev, dtype=torch.int64).repeat(H_p)
        coords = CoordMLP2D.build_coord_features(yy, xx, H_p, W_p).to(dtype=tokens.dtype)
        tokens = tokens + self.coord_mlp(coords).unsqueeze(0)
        y_b = yy.unsqueeze(0).expand(N, -1)
        x_b = xx.unsqueeze(0).expand(N, -1)
        return self.attn_block(tokens, y_b, x_b, frame_group_id=None)

    def forward(
        self,
        vision_patches: torch.Tensor,
        *,
        h_pos: torch.Tensor | None = None,
        w_pos: torch.Tensor | None = None,
        frame_group_id: torch.Tensor | None = None,
        grid_hw: torch.Tensor | list[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """支持 `[N_vis, 3, 16, 16]` 打包视觉块或 `[N_img, 3, H, W]` 整图，严格单帧双向隔离。"""
        if vision_patches.ndim == 4 and (vision_patches.shape[-2] != 16 or vision_patches.shape[-1] != 16):
            return self.forward_images(vision_patches)

        feat = self.conv_stem(vision_patches)  # [N_vis, d]
        N_vis = feat.size(0)
        if N_vis == 0:
            return feat
        dev = feat.device
        dt = feat.dtype

        if h_pos is None:
            y_v = torch.zeros(N_vis, dtype=torch.int64, device=dev)
        else:
            y_v = h_pos.reshape(-1).to(device=dev, dtype=torch.int64)
        if w_pos is None:
            x_v = torch.arange(N_vis, dtype=torch.int64, device=dev)
        else:
            x_v = w_pos.reshape(-1).to(device=dev, dtype=torch.int64)
        if frame_group_id is None:
            fg = torch.zeros(N_vis, dtype=torch.int64, device=dev)
        else:
            fg = frame_group_id.reshape(-1).to(device=dev, dtype=torch.int64)

        # 按帧组逐组推算 (H_p, W_p) 并在组内跑严格单帧双向 2D Axial RoPE 注意力
        uniq_fgs, inv_idx = torch.unique(fg, sorted=True, return_inverse=True)
        n_frames = int(uniq_fgs.numel())
        if grid_hw is not None:
            if isinstance(grid_hw, torch.Tensor):
                ghw_t = grid_hw.to(device=dev, dtype=torch.int64)
            else:
                ghw_t = torch.tensor(grid_hw, device=dev, dtype=torch.int64)
            if ghw_t.ndim == 2 and ghw_t.size(0) == N_vis:
                hp_tok = ghw_t[:, 0].clamp_min(1)
                wp_tok = ghw_t[:, 1].clamp_min(1)
            elif ghw_t.ndim == 2 and ghw_t.size(0) == n_frames:
                hp_tok = ghw_t[inv_idx, 0].clamp_min(1)
                wp_tok = ghw_t[inv_idx, 1].clamp_min(1)
            else:
                hp_tok = torch.ones(N_vis, dtype=torch.int64, device=dev)
                wp_tok = torch.ones(N_vis, dtype=torch.int64, device=dev)
        else:
            hp_per = torch.ones(n_frames, dtype=torch.int64, device=dev)
            wp_per = torch.ones(n_frames, dtype=torch.int64, device=dev)
            hp_per.scatter_reduce_(0, inv_idx, y_v + 1, reduce="amax", include_self=True)
            wp_per.scatter_reduce_(0, inv_idx, x_v + 1, reduce="amax", include_self=True)
            hp_tok = hp_per[inv_idx]
            wp_tok = wp_per[inv_idx]

        coords = CoordMLP2D.build_coord_features(y_v, x_v, hp_tok, wp_tok).to(dtype=dt)
        feat = feat + self.coord_mlp(coords)

        if n_frames == 1 or N_vis <= 1024:
            out = self.attn_block(
                feat.unsqueeze(0),
                y_v.unsqueeze(0),
                x_v.unsqueeze(0),
                frame_group_id=(None if n_frames == 1 else fg.unsqueeze(0)),
            )
            return out.squeeze(0)

        # 多帧大序列按帧分片跑，保持 O(sum L_f^2) 显存与严格 frame_id_i == frame_id_j 隔离
        out_buf = torch.empty_like(feat)
        for fi in range(n_frames):
            sel = (inv_idx == fi).nonzero(as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            sub_out = self.attn_block(
                feat[sel].unsqueeze(0),
                y_v[sel].unsqueeze(0),
                x_v[sel].unsqueeze(0),
                frame_group_id=None,
            ).squeeze(0)
            out_buf = out_buf.index_copy(0, sel, sub_out)
        return out_buf


# ---------------------------------------------------------------------------
# 2. 序列混合器 1：KDAPlusAttentionV4（1,322,024 参/层 × 6 层，对齐正版 Kimi Linear KDA）
# ---------------------------------------------------------------------------

def _kda_v4_init_a_log(n_head: int, *, dtype: torch.dtype = torch.float32, device: torch.device | None = None) -> torch.Tensor:
    """正版 Kimi Linear KDA 的 head 级时间尺度倍乘因子 a_log：exp(a_log) 均匀覆盖 [1, 16]。"""
    return torch.linspace(0.0, math.log(16.0), int(n_head), dtype=dtype, device=device)


def _kda_v4_init_dt_bias(
    n_head: int,
    head_dim: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """正版 Kimi Linear KDA / FLA 的通道 dt_bias：inv_softplus(LogSpace(0.001, 0.1, dh))。

    与 exp(a_log) ∈ [1, 16] 组合后第 0 步半衰期平滑覆盖 0.43 ~ 693 词，且无跨度硬上限。
    """
    dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), int(head_dim), dtype=torch.float32, device=device))
    inv_sp = dt + torch.log(-torch.expm1(-dt))
    return inv_sp.repeat(int(n_head)).to(dtype=dtype)


class _FusedKDAInProjV4Fn(torch.autograd.Function):
    """KDA+ v4 零拷贝输入投影：qkv (3d 连续) + gate (w_a1, w_beta, wg1 -> 2*r_g + H)。"""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv_bf16: torch.Tensor,
        w_gate_bf16: torch.Tensor,
        b_beta_bf16: torch.Tensor | None,
        r_g: int,
        H: int,
        d: int,
        dw_accum: dict[str, Any] | None,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        w_a1: torch.Tensor,
        w_beta: torch.Tensor,
        wg1: torch.Tensor,
        b_beta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        qkv_2d = F.linear(x_2d, w_qkv_bf16)
        g_2d = F.linear(x_2d, w_gate_bf16)
        if b_beta_bf16 is not None:
            g_2d[:, r_g:r_g + H].add_(b_beta_bf16)
        ctx.save_for_backward(x_2d, w_qkv_bf16, w_gate_bf16)
        ctx.meta = (
            orig_shape, int(r_g), int(H), int(d),
            tuple(t.dtype for t in (wq, wk, wv, w_a1, w_beta, wg1)),
            (None if b_beta is None else b_beta.dtype),
        )
        ctx.dw_accum = dw_accum
        qkv = qkv_2d.view(*orig_shape[:-1], 3 * d)
        a1, beta_l, g1 = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split((r_g, H, r_g), dim=-1)
        return qkv, a1, beta_l, g1

    @staticmethod
    def backward(ctx, dqkv, da1, dbeta, dg1):
        x_2d, w_qkv_bf16, w_gate_bf16 = ctx.saved_tensors
        orig_shape, r_g, H, d, w_dtypes, b_beta_dt = ctx.meta
        dw_accum = ctx.dw_accum
        N = x_2d.size(0)
        g_out = 2 * r_g + H
        g_splits = (r_g, H, r_g)
        g_grads = (da1, dbeta, dg1)

        if dqkv is None and all(g is None for g in g_grads):
            return (None,) * 15

        dqkv_2d = None if dqkv is None else dqkv.reshape(N, 3 * d)
        has_g = any(g is not None for g in g_grads)
        if not has_g:
            dg_2d = None
        elif N == 0:
            dg_2d = x_2d.new_empty((0, g_out))
        elif all((g is not None and g.dtype == x_2d.dtype) for g in g_grads):
            dg_2d = torch.cat([g.reshape(N, w) for g, w in zip(g_grads, g_splits)], dim=-1)
        else:
            dg_2d = torch.empty((N, g_out), dtype=x_2d.dtype, device=x_2d.device)
            off = 0
            for gi, w_sz in zip(g_grads, g_splits):
                if gi is None:
                    dg_2d[:, off:off + w_sz].zero_()
                else:
                    dg_2d[:, off:off + w_sz].copy_(gi.reshape(N, w_sz))
                off += w_sz

        dx = None
        if ctx.needs_input_grad[0]:
            if dqkv_2d is not None and dg_2d is not None:
                if N == 0:
                    dx = x_2d.new_empty(orig_shape)
                else:
                    dx_2d = dqkv_2d @ w_qkv_bf16
                    dx_2d.addmm_(dg_2d, w_gate_bf16)
                    dx = dx_2d.view(*orig_shape)
            elif dqkv_2d is not None:
                dx = (dqkv_2d @ w_qkv_bf16).view(*orig_shape)
            elif dg_2d is not None:
                dx = (dg_2d @ w_gate_bf16).view(*orig_shape)

        w_needs = ctx.needs_input_grad[8:14]
        need_any_qkv = any(w_needs[:3]) and dqkv_2d is not None
        need_any_gate = any(w_needs[3:]) and dg_2d is not None
        need_all_w = all(w_needs)
        need_bb = (b_beta_dt is not None and ctx.needs_input_grad[14] and dg_2d is not None)

        use_accum = (dw_accum is not None and need_all_w and dqkv_2d is not None and dg_2d is not None)
        if use_accum:
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            dw_q_bf = dqkv_2d.t() @ x_2d
            dw_g_bf = dg_2d.t() @ x_2d
            if dw_accum.get("dw_qkv") is None:
                dw_q_f32 = dw_q_bf.float()
                dw_g_f32 = dw_g_bf.float()
            else:
                dw_q_f32 = dw_accum["dw_qkv"]
                dw_g_f32 = dw_accum["dw_gate"]
                dw_q_f32.add_(dw_q_bf)
                dw_g_f32.add_(dw_g_bf)
            db_b = dw_accum.get("db_beta")
            if need_bb:
                bi = dg_2d[:, r_g:r_g + H].float().sum(dim=0)
                if db_b is None:
                    db_b = bi
                else:
                    db_b.add_(bi)
            if rem > 0:
                dw_accum["dw_qkv"] = dw_q_f32
                dw_accum["dw_gate"] = dw_g_f32
                dw_accum["db_beta"] = db_b
                return (dx, *([None] * 14))
            dw_accum["dw_qkv"] = None
            dw_accum["dw_gate"] = None
            dw_accum["db_beta"] = None
            dw_accum["dw"] = None
            g_q = [dw_q_f32[i * d:(i + 1) * d] for i in range(3)]
            g_g = [dw_g_f32[:r_g], dw_g_f32[r_g:r_g + H], dw_g_f32[r_g + H:]]
            all_gw = [
                (gw if gw.dtype == dt else gw.to(dtype=dt))
                for gw, dt in zip(g_q + g_g, w_dtypes)
            ]
            g_bb = (db_b if db_b.dtype == b_beta_dt else db_b.to(dtype=b_beta_dt)) if (need_bb and db_b is not None) else None
            return (dx, None, None, None, None, None, None, None, *all_gw, g_bb)

        g_q_out: list[torch.Tensor | None] = [None, None, None]
        if need_any_qkv:
            dw_q = dqkv_2d.t() @ x_2d
            for i in range(3):
                if w_needs[i]:
                    sl = dw_q[i * d:(i + 1) * d]
                    g_q_out[i] = sl if sl.dtype == w_dtypes[i] else sl.to(dtype=w_dtypes[i])

        g_g_out: list[torch.Tensor | None] = [None, None, None]
        if need_any_gate:
            dw_g = dg_2d.t() @ x_2d
            offs = ((0, r_g), (r_g, r_g + H), (r_g + H, 2 * r_g + H))
            for i, (s0, s1) in enumerate(offs):
                if w_needs[3 + i]:
                    sl = dw_g[s0:s1]
                    g_g_out[i] = sl if sl.dtype == w_dtypes[3 + i] else sl.to(dtype=w_dtypes[3 + i])

        g_bb = None
        if need_bb:
            db_b = dg_2d[:, r_g:r_g + H].float().sum(dim=0)
            g_bb = db_b if db_b.dtype == b_beta_dt else db_b.to(dtype=b_beta_dt)

        return (dx, None, None, None, None, None, None, None, *g_q_out, *g_g_out, g_bb)


class KDAPlusAttentionV4(nn.Module):
    """KDA+ v0.4.0（对齐正版 Kimi Linear KDA）：
    - 正版 `-exp(a_log) * softplus(w_a2(w_a1 x) + a_bias)` 衰减门控（无中间 SiLU，无跨度上限）；
    - `dn_extra = (dn_skip - 1).clamp_min(0)` 仅在 Core 跳核真跳步时扣额外衰减（连续词 строго 0 扣血）；
    - `c_t` 全门控隔离 `explore_0 / probe_skip` 幽灵探针词，保证 `c_t == 0 => S_t == S_{t-1}`；
    - 耦合 `beta = sigmoid(w_beta(x)) ∈ (0, 1)` 保持 Delta-Rule 不动点 `(1-β)v_hat + βv = v`。
    """

    def __init__(self, cfg: LoopOmniV4Config):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim
        r_g = cfg.kda_rank

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.kda_rank = r_g

        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)

        self.w_a1 = BF16Linear(d, r_g, bias=False)
        self.w_a2 = BF16Linear(r_g, d, bias=False)
        self.a_log = nn.Parameter(_kda_v4_init_a_log(H, dtype=torch.float32))
        self.a_bias = nn.Parameter(_kda_v4_init_dt_bias(H, dh, dtype=torch.float32))

        self.wg1 = BF16Linear(d, r_g, bias=False)
        self.wg2 = BF16Linear(r_g, d, bias=False)

        self.w_beta = BF16Linear(d, H, bias=True)

        self.q_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.k_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        self.v_conv = nn.Parameter(torch.zeros(d, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.q_conv[:, 0, -1] = 1.0
            self.k_conv[:, 0, -1] = 1.0
            self.v_conv[:, 0, -1] = 1.0

        self.head_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.w_dt = nn.Parameter(torch.full((H,), -3.0, dtype=torch.float32))
        self.w_n = nn.Parameter(torch.full((H,), -3.0, dtype=torch.float32))
        self.dt_scale = nn.Parameter(torch.zeros(H, dtype=torch.float32))

        self.register_buffer("_last_beta_e_max", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_beta_e_gt1_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_state_norm_max", torch.zeros((), dtype=torch.float32), persistent=False)

        self._stk_qkv_linears = (self.wq, self.wk, self.wv)
        self._stk_gate_linears = (self.w_a1, self.w_beta, self.wg1)
        self._stk_in_linears = (self.wq, self.wk, self.wv, self.w_a1, self.w_beta, self.wg1)
        self._stacked_linear_specs = (
            ("_stk_in_bf16", self._stk_qkv_linears),
            ("_stk_gate_bf16", self._stk_gate_linears),
        )

    def _in_proj(
        self,
        x: torch.Tensor,
        stk_dw_accum: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d, H, r_g = self.d_model, self.n_head, self.kda_rank
        if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            w_qkv = _sync_stacked_bf16_shadow(self, "_stk_in_bf16", self._stk_qkv_linears, x.dtype, only_if_stale=True)
            w_gate = _sync_stacked_bf16_shadow(self, "_stk_gate_bf16", self._stk_gate_linears, x.dtype, only_if_stale=True)
            if w_qkv is not None and w_gate is not None:
                b_beta = (
                    self.w_beta.bias
                    if (self.w_beta.bias is None or self.w_beta.bias.dtype == x.dtype)
                    else _sync_bf16_tensor_shadow(
                        self.w_beta, "_b_bf16_shadow", "_b_bf16_ver", self.w_beta.bias, x.dtype, only_if_stale=True
                    )
                )
                if not torch.is_grad_enabled():
                    orig_shape = x.shape
                    x_2d = x.reshape(-1, orig_shape[-1])
                    qkv_proj = F.linear(x_2d, w_qkv).view(*orig_shape[:-1], 3 * d)
                    g_2d = F.linear(x_2d, w_gate)
                    if b_beta is not None:
                        g_2d[:, r_g:r_g + H].add_(b_beta)
                    a1_out, beta_logits, g1_out = g_2d.view(*orig_shape[:-1], g_2d.size(1)).split(
                        (r_g, H, r_g), dim=-1
                    )
                    return qkv_proj, a1_out, beta_logits, g1_out
                return _FusedKDAInProjV4Fn.apply(
                    x, w_qkv, w_gate, b_beta, r_g, H, d, stk_dw_accum,
                    self.wq.weight, self.wk.weight, self.wv.weight,
                    self.w_a1.weight, self.w_beta.weight, self.wg1.weight,
                    self.w_beta.bias,
                )
        return _run_stacked_linear_split(
            self, "_stk_in_bf16_fb", self._stk_in_linears, x, (3 * d, r_g, H, r_g), dw_accum=stk_dw_accum
        )

    @staticmethod
    @torch.no_grad()
    def _extract_valid_dwconv_state(
        qkv_proj: torch.Tensor,
        dwconv_state: torch.Tensor | None,
        reset_mask: torch.Tensor,
        m_fwd_mask: torch.Tensor | None,
        valid_lens: torch.Tensor,
    ) -> torch.Tensor:
        """零 `.item()` 同步从变长压实序列 `[B, T, 3D]` 精准提取各行末尾 `valid_lens[b]` 处的 3-tap 卷积尾态。"""
        B, T, three_d = qkv_proj.shape
        dev = qkv_proj.device
        io_dt = qkv_proj.dtype
        L = valid_lens.to(device=dev, dtype=torch.int64).clamp(0, T)  # [B]
        qkv_d = qkv_proj.detach()
        if m_fwd_mask is not None:
            mf = (m_fwd_mask.detach() > 0.5) if m_fwd_mask.is_floating_point() else m_fwd_mask.detach().to(torch.bool)
        else:
            mf = None
        init_st = (
            dwconv_state.detach().to(device=dev, dtype=io_dt)
            if dwconv_state is not None
            else torch.zeros((B, three_d, 3), dtype=io_dt, device=dev)
        )
        r_b = reset_mask.detach().to(device=dev, dtype=torch.bool)
        b_idx = torch.arange(B, device=dev, dtype=torch.int64)

        taps: list[torch.Tensor] = []
        for offset in (-3, -2, -1):
            pos = L + offset  # [B] in [-3 .. T-1]
            from_seq = pos >= 0
            if T > 0:
                p_safe = pos.clamp(0, T - 1)
                seq_val = qkv_d[b_idx, p_safe]  # [B, 3D]
                if mf is not None:
                    seq_val = torch.where(mf[b_idx, p_safe].unsqueeze(-1), seq_val, seq_val.new_zeros(()))
            else:
                seq_val = torch.zeros((B, three_d), dtype=io_dt, device=dev)
            init_idx = (pos + 3).clamp(0, 2)
            init_val = init_st[b_idx, :, init_idx]  # [B, 3D]
            taps.append(torch.where(from_seq.unsqueeze(-1), seq_val, init_val))

        if T > 0:
            r_last1 = torch.where(L >= 1, r_b[b_idx, (L - 1).clamp(0, T - 1)], torch.zeros((B,), dtype=torch.bool, device=dev))
            r_last2 = torch.where(L >= 2, r_b[b_idx, (L - 2).clamp(0, T - 1)], torch.zeros((B,), dtype=torch.bool, device=dev))
        else:
            r_last1 = torch.zeros((B,), dtype=torch.bool, device=dev)
            r_last2 = torch.zeros((B,), dtype=torch.bool, device=dev)
        s0 = torch.where(((~r_last1) & (~r_last2)).unsqueeze(-1), taps[0], taps[0].new_zeros(()))
        s1 = torch.where((~r_last1).unsqueeze(-1), taps[1], taps[1].new_zeros(()))
        s2 = taps[2]
        return torch.stack([s0, s1, s2], dim=-1).to(dtype=io_dt).contiguous()

    def forward(
        self,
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
        detach_final_state: bool = False,
        record_stats: bool = True,
        stk_dw_accum: dict[str, Any] | None = None,
        lin_dw_accums: dict[str, dict[str, Any]] | None = None,
        valid_lens: torch.Tensor | None = None,
    ):
        B, T, _ = x.shape
        H, dh = self.n_head, self.head_dim

        qkv_proj, a1_out, beta_logits, g1_out = self._in_proj(x, stk_dw_accum=stk_dw_accum)
        want_kernel_conv_state = bool(return_final_conv_state and (valid_lens is None))
        dw_res = _run_kda_v4_dwconv_l2norm(
            qkv_proj, self.q_conv, self.k_conv, self.v_conv, reset_mask,
            q_zero_mask=q_zero_mask,
            m_fwd_mask=m_fwd_mask,
            H=H,
            dh=dh,
            dwconv_state=dwconv_state,
            return_final_conv_state=want_kernel_conv_state,
        )
        if want_kernel_conv_state:
            q_normed, k_normed, v_4d, final_conv_state = dw_res
            if detach_final_state and final_conv_state is not None:
                final_conv_state = final_conv_state.detach()
        else:
            q_normed, k_normed, v_4d = dw_res
            if return_final_conv_state and valid_lens is not None:
                final_conv_state = self._extract_valid_dwconv_state(
                    qkv_proj, dwconv_state, reset_mask, m_fwd_mask, valid_lens
                )
            else:
                final_conv_state = None

        # 正版 Kimi Linear KDA：纯线性低秩投影 w_a2(w_a1(x))（无中间 SiLU）
        a_logits = _run_bf16_linear(
            self.w_a2, a1_out,
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("w_a2")),
        )
        log_alpha, beta = fused_kda_gate_prep_v4(
            a_logits, beta_logits,
            self.a_log, self.a_bias, self.w_dt, self.dt_scale, self.w_n,
            dt_phys, dn_skip, c_t, H, dh,
        )

        # T=1 无梯度流式极速递推（代数严格逐位等价于 kda_plus_chunk_wy_v4_eager(L=1)）
        if T == 1 and (not torch.is_grad_enabled()):
            S = (
                initial_state.float()
                if initial_state is not None
                else torch.zeros((B, H, dh, dh), dtype=torch.float32, device=x.device)
            )
            rst = reset_mask[:, 0].to(torch.bool)
            keep = (~rst).to(torch.float32)[:, None, None, None]
            la0 = log_alpha[:, 0].float()  # [B, H, dh]
            alpha_dec = torch.where(rst[:, None, None], torch.ones_like(la0), torch.exp(la0))
            S_dec = keep * alpha_dec.unsqueeze(-1) * S
            qf = q_normed[:, 0].float()
            kf = k_normed[:, 0].float()
            vf = v_4d[:, 0].float()
            bf = beta[:, 0].float()
            v_hat = torch.einsum("bhd,bhdf->bhf", kf, S_dec)
            u = bf.unsqueeze(-1) * (vf - v_hat)
            S_new = S_dec + torch.einsum("bhd,bhf->bhdf", kf, u)
            y0 = torch.einsum("bhd,bhdf->bhf", qf, S_new)
            rec_out = y0.unsqueeze(1).to(dtype=v_4d.dtype)
            num = torch.linalg.vector_norm(vf - v_hat, dim=-1)
            den = torch.linalg.vector_norm(vf, dim=-1) + torch.linalg.vector_norm(v_hat, dim=-1) + 1e-6
            eta_tilde = (num / den).clamp(0.0, 1.0).unsqueeze(1)
            final_state = S_new.detach() if return_final_state else None
        else:
            rec_out, eta_tilde, final_state = _run_kda_v4_wy(
                q_normed, k_normed, v_4d,
                log_alpha, beta, beta,
                reset_mask,
                initial_state=initial_state,
                return_final_state=return_final_state,
                detach_final_state=detach_final_state,
            )

        if record_stats:
            with torch.no_grad():
                self._last_beta_e_max.copy_(
                    beta.detach().amax() if beta.numel() > 0 else self._last_beta_e_max.new_zeros(())
                )
                self._last_beta_e_gt1_frac.copy_(
                    (beta.detach() > 1.0).float().mean()
                    if beta.numel() > 0
                    else self._last_beta_e_gt1_frac.new_zeros(())
                )
                if final_state is not None and final_state.numel() > 0:
                    s_norms = final_state.detach().float().norm(dim=(-2, -1))
                    self._last_state_norm_max.copy_(s_norms.amax())

        g_logits = _run_bf16_linear(
            self.wg2, F.silu(g1_out),
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("wg2")),
        ).view(B, T, H, dh)
        y_head = fused_head_anchor_rmsnorm(
            rec_out,
            self.head_norm.weight,
            eps=self.head_norm.eps,
            init_scale=self.head_norm.init_scale,
            gate_logits=g_logits,
        )
        out = _run_bf16_linear(
            self.wo, y_head.reshape(B, T, self.d_model),
            dw_accum=(None if lin_dw_accums is None else lin_dw_accums.get("wo")),
        )
        if return_final_conv_state:
            return out, eta_tilde, final_state, final_conv_state
        return out, eta_tilde, final_state


# ---------------------------------------------------------------------------
# 3. 序列混合器 2：三级 SlotPyramidAttentionV4 + PageGate + FetchGate（1,620,712 参/层）
# ---------------------------------------------------------------------------

def _symmetric_trapezoidal_ste(
    p: torch.Tensor,
    valid: torch.Tensor,
    *,
    eps: float,
    training_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """对称梯形探针 STE 原语（LoopGate 与 FetchGate 统一共用）。

    返回 `(want, run_mask, m_fwd, m_ste, next_keep)`:
      - `want = (p >= 0.5) & valid`
      - 训练态：`want=1` 中 `1-ε` 走 `m_fwd=1` (STE 缩放 `0.5/(1-ε)`)、`ε` 走 `probe_skip m_fwd=0` (缩放 `0.5/ε`)；
                `want=0` 中 `ε` 走 `explore_0 m_fwd=0`、`ε` 走 `explore_1 m_fwd=1` 单步不晋级，缩放均为 `0.5/ε`；
                `run_mask = want | explore_0 | explore_1`；
                期望梯度 `E[dL_CE/dp] = 0.5*(f'(0) + f'(1)) = f(1) - f(0)` 精确等于离散边际收益！
      - 推理/无梯度态：严格二元 `run_mask = want`, `m_fwd = m_ste = want.float()`, `next_keep = want`。
    """
    want = (p >= 0.5) & valid
    if (not training_grad) or eps <= 0.0:
        mf = want.float()
        return want, want, mf, mf, want
    u_rand = torch.rand_like(p)
    probe_skip = want & (u_rand < eps)
    keep_normal = want & (~probe_skip)
    explore_0 = (~want) & valid & (u_rand < eps)
    explore_1 = (~want) & valid & (u_rand >= eps) & (u_rand < 2.0 * eps)
    run_mask = want | explore_0 | explore_1
    m_fwd = (keep_normal | explore_1).float()
    s_keep = 0.5 / max(1.0 - eps, 1e-6)
    s_probe = 0.5 / max(eps, 1e-6)
    s_ste = torch.where(
        keep_normal,
        p.new_full((), s_keep),
        torch.where(probe_skip | explore_0 | explore_1, p.new_full((), s_probe), p.new_zeros(())),
    )
    m_ste = (m_fwd.detach() + s_ste * (p - p.detach())) * valid.float()
    return want, run_mask, m_fwd, m_ste, keep_normal


@dataclass
class _HeadPyramidBuf:
    """单 (batch, head) 的增量 L1/L2 几何凝聚金字塔流式缓冲（用于严格等价的 T=1 增量解码）。"""
    # L1 闭合槽列表
    slot_k: list[torch.Tensor] = field(default_factory=list)
    slot_v: list[torch.Tensor] = field(default_factory=list)
    slot_m: list[float] = field(default_factory=list)
    slot_start: list[int] = field(default_factory=list)
    slot_len: list[int] = field(default_factory=list)
    slot_doc: list[int] = field(default_factory=list)
    slot_disp: list[float] = field(default_factory=list)
    # 当前文档内尚未打成闭合 L2 页的起始 L1 槽下标及运行未闭合页几何凝聚累加器
    unclosed_page_start: int = 0
    pending_k_sum: torch.Tensor | None = None
    pending_m_sum: float = 0.0
    # L2 闭合章页（单标量 page_disp 替代 [k_min, k_max]）
    page_k_mean: list[torch.Tensor] = field(default_factory=list)
    page_v_mean: list[torch.Tensor] = field(default_factory=list)
    page_m: list[float] = field(default_factory=list)
    page_disp: list[float] = field(default_factory=list)
    page_doc: list[int] = field(default_factory=list)
    page_slot_start: list[int] = field(default_factory=list)
    page_slot_cnt: list[int] = field(default_factory=list)
    # 开放尾槽（FP32 精确累计）
    has_open: bool = False
    open_k_sum: torch.Tensor | None = None
    open_v_sum: torch.Tensor | None = None
    open_m: float = 0.0
    open_q_sum: float = 0.0
    open_start: int = 0
    open_len: int = 0
    open_doc: int = -1


@dataclass
class SlotPyramidState:
    """单层 SlotMHA（L2 或 L6）的增量流式状态（同时支持固定 page_size 与在线几何凝聚 L2 切页状态机）。"""
    n_batch: int
    n_head: int
    head_dim: int
    page_size: int
    last_doc_id: torch.Tensor      # [B] int32
    last_mod_id: torch.Tensor      # [B] int32
    has_any_token: torch.Tensor    # [B] bool
    heads: list[list[_HeadPyramidBuf]]  # [B][H]
    adaptive_pages: bool = False
    page_min_slots: int = 4
    page_max_slots: int = 32

    @classmethod
    def empty(
        cls,
        B: int,
        H: int,
        dh: int,
        page_size: int,
        device: torch.device,
        *,
        adaptive_pages: bool = False,
        page_min_slots: int = 4,
        page_max_slots: int = 32,
    ) -> "SlotPyramidState":
        return cls(
            n_batch=B,
            n_head=H,
            head_dim=dh,
            page_size=int(page_size),
            last_doc_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            last_mod_id=torch.full((B,), -1, dtype=torch.int32, device=device),
            has_any_token=torch.zeros((B,), dtype=torch.bool, device=device),
            heads=[[_HeadPyramidBuf() for _ in range(H)] for _ in range(B)],
            adaptive_pages=bool(adaptive_pages),
            page_min_slots=int(page_min_slots),
            page_max_slots=int(page_max_slots),
        )

    @staticmethod
    def _seal_page_range(hb: _HeadPyramidBuf, s0: int, s1: int) -> None:
        """将闭合 L1 槽区间 `[s0, s1)` 打包封入热 L2 页表（精确质量守恒 + 单标量键散布 σ_p）。"""
        if s1 <= s0:
            return
        ks = torch.stack(hb.slot_k[s0:s1], dim=0)  # [cnt, dh]
        vs = torch.stack(hb.slot_v[s0:s1], dim=0)
        ms = torch.tensor(hb.slot_m[s0:s1], dtype=torch.float32, device=ks.device).clamp_min(1e-6)
        M2 = float(ms.sum().item())
        inv_M2 = 1.0 / max(M2, 1e-12)
        w_norm = (ms * inv_M2).unsqueeze(-1)
        k_mean = (w_norm * ks).sum(dim=0)
        v_mean = (w_norm * vs).sum(dim=0)
        diff_k = ks - k_mean.unsqueeze(0)
        var_p = float((ms * (diff_k * diff_k).sum(dim=-1)).sum().item()) * inv_M2
        disp = math.sqrt(max(0.0, var_p))
        hb.page_k_mean.append(k_mean)
        hb.page_v_mean.append(v_mean)
        hb.page_m.append(M2)
        hb.page_disp.append(disp)
        hb.page_doc.append(hb.slot_doc[s0])
        hb.page_slot_start.append(s0)
        hb.page_slot_cnt.append(s1 - s0)
        hb.unclosed_page_start = s1
        hb.pending_k_sum = None
        hb.pending_m_sum = 0.0

    def _close_open_slot(
        self,
        b: int,
        h: int,
        *,
        sigma_slot_h: float = 1.0,
        tau_hot: float | None = None,
    ) -> None:
        hb = self.heads[b][h]
        if not hb.has_open:
            return
        m = max(hb.open_m, 1e-6)
        assert hb.open_k_sum is not None and hb.open_v_sum is not None
        k_bar = hb.open_k_sum / m
        v_bar = hb.open_v_sum / m
        kb2 = float((k_bar * k_bar).sum().item())
        disp = math.sqrt(max(0.0, hb.open_q_sum / m - kb2))
        s_idx = len(hb.slot_k)
        slot_m_val = hb.open_m
        slot_doc_val = hb.open_doc
        hb.slot_k.append(k_bar)
        hb.slot_v.append(v_bar)
        hb.slot_m.append(slot_m_val)
        hb.slot_start.append(hb.open_start)
        hb.slot_len.append(hb.open_len)
        hb.slot_doc.append(slot_doc_val)
        hb.slot_disp.append(disp)
        hb.has_open = False
        hb.open_k_sum = None
        hb.open_v_sum = None
        hb.open_m = 0.0
        hb.open_q_sum = 0.0
        hb.open_len = 0

        n_closed = len(hb.slot_k)
        if self.adaptive_pages and tau_hot is not None:
            # 在线几何凝聚 L2 严因果状态机（与 l2_cohesion_seal_kernel + page_close_pos 逐词 100% 等价）：
            # - 若当前有异文档残留页先封存；
            # - 若同文档待定页槽数 >= page_min_slots 且 ||k_s - k̄_page||^2 > (tau_hot * sigma_slot[h])^2，立即封存前一待定页；
            # - 将 s_idx 累入当前待定页，若槽数达到 page_max_slots，立即封存该页！
            pending_before = s_idx - hb.unclosed_page_start
            if pending_before > 0:
                if hb.slot_doc[s_idx - 1] != slot_doc_val:
                    self._seal_page_range(hb, hb.unclosed_page_start, s_idx)
                elif pending_before >= self.page_min_slots:
                    assert hb.pending_k_sum is not None
                    inv_pm = 1.0 / max(hb.pending_m_sum, 1e-12)
                    k_p_bar = hb.pending_k_sum * inv_pm
                    diff = k_bar - k_p_bar
                    dist2 = float((diff * diff).sum().item())
                    th2 = (float(tau_hot) * max(float(sigma_slot_h), 1e-4)) ** 2
                    if dist2 > th2:
                        self._seal_page_range(hb, hb.unclosed_page_start, s_idx)
            ms = max(slot_m_val, 1e-6)
            if hb.pending_k_sum is None:
                hb.pending_k_sum = ms * k_bar
                hb.pending_m_sum = ms
            else:
                hb.pending_k_sum = hb.pending_k_sum + ms * k_bar
                hb.pending_m_sum += ms
            if (n_closed - hb.unclosed_page_start) >= self.page_max_slots:
                self._seal_page_range(hb, hb.unclosed_page_start, n_closed)
        else:
            # 固定 page_size 模式：凑满同文档闭合 L1 槽时立即封存 1 页 L2
            if (n_closed - hb.unclosed_page_start) >= self.page_size:
                self._seal_page_range(hb, hb.unclosed_page_start, hb.unclosed_page_start + self.page_size)

    def _flush_doc_boundary(
        self,
        b: int,
        h: int,
        *,
        sigma_slot_h: float = 1.0,
        tau_hot: float | None = None,
    ) -> None:
        """文档边界强制闭合开放槽与残留待定 L2 页（确保 L2 页永不跨文档）。"""
        self._close_open_slot(b, h, sigma_slot_h=sigma_slot_h, tau_hot=tau_hot)
        hb = self.heads[b][h]
        n_closed = len(hb.slot_k)
        if n_closed > hb.unclosed_page_start:
            self._seal_page_range(hb, hb.unclosed_page_start, n_closed)

    def ingest_tokens(
        self,
        k: torch.Tensor,          # [B, T, H, dh]
        v: torch.Tensor,          # [B, T, H, dh]
        b_open: torch.Tensor,     # [B, T, H] bool
        w_eff: torch.Tensor,      # [B, T, H] fp32
        doc_id: torch.Tensor,     # [B, T] int32
        pos_start: torch.Tensor,  # [B] int64
        *,
        sigma_slot: torch.Tensor | None = None,
        sigma_k: torch.Tensor | None = None,
        tau_hot: float | None = None,
    ) -> None:
        """将 T 个新词逐词精确压入增量 L1/L2 几何凝聚金字塔（prefill 与 T=1 decode 共用）。"""
        B, T, H, _ = k.shape
        kf = k.detach().float()
        vf = v.detach().float()
        wf = w_eff.detach().float()
        bo_cpu = b_open.detach().cpu().tolist()
        doc_cpu = doc_id.detach().cpu().tolist()
        pos0_cpu = pos_start.detach().cpu().tolist()
        w_cpu = wf.detach().cpu().tolist()
        kn2_cpu = (kf * kf).sum(dim=-1).cpu().tolist()
        sig_l2 = sigma_slot if sigma_slot is not None else sigma_k
        ss_cpu = sig_l2.detach().float().cpu().tolist() if sig_l2 is not None else [1.0] * H

        for b in range(B):
            p0 = int(pos0_cpu[b])
            for t in range(T):
                pos_t = p0 + t
                d_t = int(doc_cpu[b][t])
                for h in range(H):
                    hb = self.heads[b][h]
                    ss_h = float(ss_cpu[h])
                    is_doc_change = hb.has_open and (hb.open_doc != d_t)
                    if is_doc_change:
                        self._flush_doc_boundary(b, h, sigma_slot_h=ss_h, tau_hot=tau_hot)
                    elif hb.has_open and bo_cpu[b][t][h]:
                        self._close_open_slot(b, h, sigma_slot_h=ss_h, tau_hot=tau_hot)

                    wt = max(float(w_cpu[b][t][h]), 1e-6)
                    kt = kf[b, t, h]
                    vt = vf[b, t, h]
                    q_add = wt * float(kn2_cpu[b][t][h])
                    if not hb.has_open:
                        hb.has_open = True
                        hb.open_k_sum = wt * kt
                        hb.open_v_sum = wt * vt
                        hb.open_m = wt
                        hb.open_q_sum = q_add
                        hb.open_start = pos_t
                        hb.open_len = 1
                        hb.open_doc = d_t
                    else:
                        assert hb.open_k_sum is not None and hb.open_v_sum is not None
                        hb.open_k_sum = hb.open_k_sum + wt * kt
                        hb.open_v_sum = hb.open_v_sum + wt * vt
                        hb.open_m += wt
                        hb.open_q_sum += q_add
                        hb.open_len += 1


class SlotPyramidAttentionV4(nn.Module):
    """L3 单金字塔纯因果无滑窗全几何三级 SlotMHA（L1/L2 局域相邻步进方差几何凝聚 + GaussMax + VOI，d=512, H=8 精确 1,611,824 参/层）。"""

    def __init__(self, cfg: LoopOmniV4Config):
        super().__init__()
        d = cfg.n_embd
        H = cfg.n_head
        dh = cfg.head_dim

        self.d_model = d
        self.n_head = H
        self.head_dim = dh
        self.d_raw = int(cfg.d_raw)
        self.m_max = int(cfg.m_max)
        self.raw_local_window = int(cfg.raw_local_window)
        self.raw_top_slots = int(cfg.raw_top_slots)
        self.max_raw_tokens = int(cfg.max_raw_tokens)
        self.raw_group_size = int(cfg.raw_group_size)
        self.raw_lambda_route = float(cfg.raw_lambda_route)
        self.l2_page_size = int(cfg.l2_page_size)
        self.l2_top_pages = int(cfg.l2_top_pages)
        self.enable_adaptive_l2_pages = bool(cfg.enable_adaptive_l2_pages)
        self.l2_page_min_slots = int(cfg.l2_page_min_slots)
        self.l2_page_max_slots = int(cfg.l2_page_max_slots)
        self.slot_s_cap_ratio = float(cfg.slot_s_cap_ratio)
        self.raw_drop_prob = float(cfg.raw_drop_prob)

        # 1. 主干 MHA-8 + Post-SDPA Gate (1,311,752)
        self.wq = BF16Linear(d, d, bias=False)
        self.wk = BF16Linear(d, d, bias=False)
        self.wv = BF16Linear(d, d, bias=False)
        self.wo = BF16Linear(d, d, bias=False)
        self.w_gate = BF16Linear(d, d, bias=False)
        self.q_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(H, dh, init_scale=1.0)
        self.sink_sigma = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))

        # 2. 平滑无 STE 词质量权重 + 纯因果 SSMax (4,112)
        self.w_w = BF16Linear(d, H, bias=True)
        self.ssmax_gamma = nn.Parameter(torch.zeros(H, dtype=torch.float32))

        # 3. L0 共享原文微注意适配器 (295,960)
        self.q_raw_proj = nn.Parameter(torch.empty(H, dh, dh, dtype=torch.float32))
        nn.init.normal_(self.q_raw_proj, mean=0.0, std=0.02)
        self.g_raw = BF16Linear(d, d, bias=True)
        self.raw_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.theta_raw = nn.Parameter(torch.full((H,), -2.0, dtype=torch.float32))
        self.beta0 = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.beta1 = nn.Parameter(torch.ones(H, dtype=torch.float32))

        # 每头局域相邻步进方差因果 EMA 持久缓冲（零可训练参，初值 2*dh 与独立 k_norm 后 E[||k_t - k_{t-1}||^2]=2*dh 对齐）
        self.register_buffer("k_var_ema", torch.full((H,), float(2 * dh), dtype=torch.float32))
        self.register_buffer("slot_var_ema", torch.full((H,), float(2 * dh), dtype=torch.float32))

        # 步内临时累计与探针缓冲（零 .item()，全部 non-persistent）
        self.register_buffer("_step_k_step_sq_sum", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_k_step_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_step_sq_sum", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_step_cnt", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_nonforced_hard", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_nonforced_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_nonforced_hard", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_page_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_fetch_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_fetch_hard", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_bw_slots_sum", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_step_bw_tok_cnt", torch.zeros((), dtype=torch.float32), persistent=False)

        self.register_buffer("_last_hard_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_head_hard_rates", torch.zeros(H, dtype=torch.float32), persistent=False)
        self.register_buffer("_last_page_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_hot_pages_per_tok", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_avg_page_slots", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_page_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_fetch_rate", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_bw_slots_per_tok", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_fetch_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_fwd_fetch_cnt", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_fwd_fetch_hard", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_tanh_sat_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_ambig_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_g_raw_mean", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_raw_expand_ratio", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_slot_len1_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_slot_len_ge2_frac", torch.zeros((), dtype=torch.float32), persistent=False)
        self.register_buffer("_last_overflow_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_last_qk_std", torch.zeros((), dtype=torch.float32), persistent=False)

        self._stk_kv_linears = (self.wk, self.wv)
        self._stk_qgg_linears = (self.wq, self.w_gate, self.g_raw)
        self._stacked_linear_specs = (
            ("_stk_kv_bf16", self._stk_kv_linears),
            ("_stk_qgg_bf16", self._stk_qgg_linears),
        )

    def sigma_k(self) -> torch.Tensor:
        """每头同段相邻词键步进散布 RMS `[H]` fp32（L1 几何凝聚专用）。"""
        return self.k_var_ema.clamp_min(1e-4).sqrt()

    def sigma_slot(self) -> torch.Tensor:
        """每头同文档相邻闭合 L1 槽步进散布 RMS `[H]` fp32（L2 几何凝聚专用）。"""
        return self.slot_var_ema.clamp_min(1e-4).sqrt()

    def _effective_m_max(self, seq_len: int) -> int:
        # m_max >= 1_000_000 作为 M_1 = inf 哨兵：若单次流长超过哨兵则自动抬高至 T+1（保 int32 age+len 安全）
        if self.m_max >= 1_000_000 and seq_len >= self.m_max:
            return min(int(seq_len) + 1, (1 << 30) - 1)
        return self.m_max

    def _project_q_raw(self, q: torch.Tensor, *, dw_accum: dict[str, Any] | None = None) -> torch.Tensor:
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and self.q_raw_proj.dtype != q.dtype:
            ws = _sync_bf16_tensor_shadow(
                self, "_q_raw_proj_bf16", "_q_raw_proj_bf16_ver", self.q_raw_proj, q.dtype, only_if_stale=True
            )
            if ws is not None:
                if not torch.is_grad_enabled():
                    B, T_q, H, dh = q.shape
                    M = B * T_q
                    out_mhd = torch.empty((M, H, dh), dtype=q.dtype, device=q.device)
                    torch.bmm(q.reshape(M, H, dh).transpose(0, 1), ws, out=out_mhd.transpose(0, 1))
                    return out_mhd.view(B, T_q, H, dh)
                return _BF16ShadowBMMFn.apply(q, self.q_raw_proj, ws, dw_accum)
        return torch.einsum("bqhd,hde->bqhe", q, self.q_raw_proj.to(dtype=q.dtype))

    def prepare_kv_cache(
        self,
        x_kv: torch.Tensor,
        *,
        eta_tilde: torch.Tensor | None = None,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        enable_slot_compression: bool = True,
        enable_l2_pages: bool = False,
        enable_adaptive_l2: bool | None = None,
        record_stats: bool = True,
        tau_cold: float | torch.Tensor | None = None,
        tau_hot: float | torch.Tensor | None = None,
        slot_bias_tensor: torch.Tensor | float | None = None,
        page_bias_tensor: torch.Tensor | float | None = None,
        precompress: bool = False,
        kv_grad_scale_ref: float | list[float] | None = None,
    ) -> dict[str, Any]:
        """在全序列 [B, T, d] 上构造纯因果 K/V、无参几何凝聚 L1 槽与可选 L2 几何凝聚章页（含单标量 page_disp）。"""
        B, T, d = x_kv.shape
        H, dh = self.n_head, self.head_dim

        k_raw_lin, v_raw_lin = _run_stacked_linear_split(
            self, "_stk_kv_bf16", self._stk_kv_linears, x_kv, (d, d)
        )
        k = self.k_norm(k_raw_lin.view(B, T, H, dh))
        v = v_raw_lin.view(B, T, H, dh)

        in_train_grad = bool(self.training and torch.is_grad_enabled())
        do_nf_stats = bool(record_stats and in_train_grad and enable_slot_compression)

        if T > 0:
            same_doc = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (doc_id[:, 1:] == doc_id[:, :-1])],
                dim=1,
            )
            same_mod = torch.cat(
                [torch.zeros((B, 1), dtype=torch.bool, device=x_kv.device), (modality_id[:, 1:] == modality_id[:, :-1])],
                dim=1,
            )
            boundary = (~same_doc) | (~same_mod)
        else:
            same_doc = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)
            same_mod = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)
            boundary = torch.zeros((B, 0), dtype=torch.bool, device=x_kv.device)

        if record_stats and in_train_grad and B > 0 and T > 1:
            with torch.no_grad():
                same_seg = same_doc[:, 1:] & same_mod[:, 1:]
                kf = k.detach().float()
                dk = kf[:, 1:] - kf[:, :-1]
                dk_sq = (dk * dk).sum(dim=-1)
                seg_f = same_seg.float()
                self._step_k_step_sq_sum.add_((dk_sq * seg_f.unsqueeze(-1)).sum(dim=(0, 1)))
                self._step_k_step_cnt.add_(seg_f.sum())

        if not enable_slot_compression:
            forced_open = torch.ones((B, T, H), dtype=torch.bool, device=x_kv.device)
        else:
            forced_open = boundary.unsqueeze(-1).expand(B, T, H)

        x_norm = F.rms_norm(x_kv.float(), (d,), eps=1e-6)
        w_raw = F.linear(x_norm, self.w_w.weight.float(), self.w_w.bias.float())
        w_eff = torch.sigmoid(w_raw)

        sigma_k = self.sigma_k()
        sigma_slot = self.sigma_slot()
        if tau_cold is not None:
            tau_cold_val: float | torch.Tensor = tau_cold
        elif slot_bias_tensor is not None:
            if torch.is_tensor(slot_bias_tensor):
                tau_cold_val = 1.0 * torch.exp((-0.5 * slot_bias_tensor.float()).clamp(-20.0, 20.0))
            else:
                tau_cold_val = 1.0 * math.exp(max(-20.0, min(20.0, -0.5 * float(slot_bias_tensor))))
        else:
            tau_cold_val = 1.0

        if tau_hot is not None:
            tau_hot_val: float | torch.Tensor = tau_hot
        elif page_bias_tensor is not None:
            if torch.is_tensor(page_bias_tensor):
                tau_hot_val = 1.0 * torch.exp((-0.5 * page_bias_tensor.float()).clamp(-20.0, 20.0))
            else:
                tau_hot_val = 1.0 * math.exp(max(-20.0, min(20.0, -0.5 * float(page_bias_tensor))))
        else:
            tau_hot_val = 1.0

        from . import slot_mha_v4_nvrtc as slot4

        if T > 0:
            b_open = slot4.slot_cohesion_seal_v4(
                k.detach(), w_eff.detach(), doc_id, modality_id.to(dtype=torch.int32),
                sigma_k, tau_cold_val, enable_compression=enable_slot_compression,
            )
        else:
            b_open = torch.zeros((B, 0, H), dtype=torch.bool, device=x_kv.device)

        # 零 grad、零 STE：仅将无参几何封槽二值结果透传给 slot_compress_kv_v4
        u_b = torch.where(
            b_open,
            k.new_full((), 1.0, dtype=torch.float32),
            k.new_full((), -1.0, dtype=torch.float32),
        )
        rand_open = torch.zeros((B, T, H), dtype=torch.bool, device=x_kv.device)

        if record_stats:
            with torch.no_grad():
                nonforced = ~forced_open
                nf_cnt = nonforced[:, :, 0].sum().float()
                hard_nf = (b_open & nonforced).sum(dim=(0, 1)).float()
                if do_nf_stats:
                    self._step_nonforced_cnt.add_(nf_cnt)
                    self._step_nonforced_hard.add_(hard_nf)
                self._last_hard_rate.copy_(hard_nf.sum() / (float(H) * nf_cnt).clamp_min(1.0))
                self._last_head_hard_rates.copy_(hard_nf / nf_cnt.clamp_min(1.0))
                self._last_tanh_sat_frac.zero_()
                self._last_ambig_frac.zero_()

        cache: dict[str, Any] = {
            "k": k,
            "v": v,
            "u_b": u_b,
            "b_open": b_open,
            "w_raw": w_raw,
            "w_eff": w_eff,
            "forced_open": forced_open,
            "rand_open": rand_open,
        }

        need_compress = precompress or enable_l2_pages
        if need_compress:
            k_sc = _scale_grad(k, kv_grad_scale_ref) if kv_grad_scale_ref is not None else k
            v_sc = _scale_grad(v, kv_grad_scale_ref) if kv_grad_scale_ref is not None else v
            w_sc = _scale_grad(w_raw, kv_grad_scale_ref) if kv_grad_scale_ref is not None else w_raw
            s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
            comp = _run_slot_v4_compress_kv(
                k_sc, v_sc, u_b, w_sc, forced_open, rand_open,
                doc_id, m_max=self._effective_m_max(T), s_cap_ratio=s_cap_ratio,
            )
            cache["compressed"] = comp
            head_offs = comp.get("head_offs", comp.get("slot_head_offs"))
            slot_k = comp.get("K_slot", comp.get("slot_k"))
            slot_v = comp.get("V_slot", comp.get("slot_v"))
            slot_m = comp.get("M_slot", comp.get("slot_m"))
            slot_docs = comp["slot_docs"]
            slot_ends = comp.get("slot_ends")

            # L2 局域相邻闭合槽步进方差统计（纯 GPU 零 .item()，兼容 CUDA Graph 捕获态 valid_eff）
            S_arena = int(slot_k.size(0))
            BH = B * H
            dev_s = slot_k.device
            if record_stats and in_train_grad and S_arena >= 2 and BH > 0:
                with torch.no_grad():
                    s_idx_all = torch.arange(S_arena, device=dev_s, dtype=torch.int32)
                    valid_all = s_idx_all < head_offs[-1]
                    bh_all = torch.searchsorted(head_offs[1:], s_idx_all, right=True).clamp(0, max(0, BH - 1))
                    is_bh_start_all = valid_all & (s_idx_all == head_offs[bh_all.to(torch.long)])
                    pair_valid = valid_all[1:] & (~is_bh_start_all[1:]) & (slot_docs[1:] == slot_docs[:-1])
                    sk_f = slot_k.detach().float()
                    dsk = sk_f[1:] - sk_f[:-1]
                    dsk_sq = (dsk * dsk).sum(dim=-1)
                    dsk_sq_safe = torch.where(pair_valid, dsk_sq, dsk_sq.new_zeros(()))
                    h_of_pair = (bh_all[1:] % H).to(torch.long)
                    self._step_slot_step_sq_sum.scatter_add_(0, h_of_pair, dsk_sq_safe)
                    self._step_slot_step_cnt.scatter_add_(0, h_of_pair, pair_valid.float())

            if enable_l2_pages:
                use_adaptive = self.enable_adaptive_l2_pages if enable_adaptive_l2 is None else bool(enable_adaptive_l2)

                l2_pages = slot4.l2_pack_pages_v4(
                    slot_k, slot_v, slot_m,
                    slot_docs, head_offs,
                    page_size=self.l2_page_size,
                    slot_ends=slot_ends,
                    sigma_k=sigma_slot,
                    tau_hot=(tau_hot_val if use_adaptive else None),
                    page_min_slots=self.l2_page_min_slots,
                    page_max_slots=self.l2_page_max_slots,
                )
                cache["l2_pages"] = l2_pages

                if record_stats:
                    with torch.no_grad():
                        pcnt = l2_pages["page_slot_cnt"]
                        zero_z = head_offs.new_zeros((), dtype=torch.float32)
                        tok_h_f = float(B * T * H)
                        self._last_avg_page_slots.copy_(
                            pcnt.detach().float().mean() if pcnt.numel() > 0 else zero_z
                        )
                        self._last_page_tanh_sat_frac.zero_()
                        if use_adaptive:
                            pho_raw = l2_pages["page_hard_open"]
                            S_eff = min(S_arena, int(pho_raw.size(0)))
                            if S_eff > 0:
                                s_idx = torch.arange(S_eff, device=dev_s, dtype=torch.int32)
                                valid_eff = s_idx < head_offs[-1]
                                sdoc_eff = slot_docs[:S_eff]
                                bh_of_s = torch.searchsorted(head_offs[1:], s_idx, right=True).clamp(0, max(0, BH - 1))
                                is_bh_start = valid_eff & (s_idx == head_offs[bh_of_s.to(torch.long)])
                                prev_doc_eq = torch.cat(
                                    [torch.zeros((1,), dtype=torch.bool, device=dev_s), sdoc_eff[1:] == sdoc_eff[:-1]],
                                    dim=0,
                                )
                                same_prev_eff = valid_eff & (~is_bh_start) & prev_doc_eq
                                page_hard_open = pho_raw[:S_eff].to(torch.bool)
                                nf_cnt_p = same_prev_eff.float().sum()
                                hard_nf_p = (page_hard_open & same_prev_eff).float().sum()
                            else:
                                nf_cnt_p = zero_z
                                hard_nf_p = zero_z

                            rate_cur = torch.where(nf_cnt_p > 0.0, hard_nf_p / nf_cnt_p.clamp_min(1.0), zero_z)
                            self._last_page_rate.copy_(rate_cur)
                            self._last_hot_pages_per_tok.copy_(hard_nf_p / max(tok_h_f, 1.0))
                            if in_train_grad:
                                self._step_page_nonforced_cnt.add_(nf_cnt_p)
                                self._step_page_nonforced_hard.add_(hard_nf_p)
                                self._step_page_tok_cnt.add_(tok_h_f)
                        else:
                            used_s = head_offs[-1].float()
                            if pcnt.numel() > 0:
                                self._last_page_rate.copy_(
                                    torch.where(used_s > 0.0, float(pcnt.numel()) / used_s.clamp_min(1.0), zero_z)
                                )
                                self._last_hot_pages_per_tok.fill_(float(pcnt.numel()) / max(tok_h_f, 1.0))
                            else:
                                self._last_page_rate.zero_()
                                self._last_hot_pages_per_tok.zero_()
        return cache

    def _run_l0_raw_micro(
        self,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        q_pos: torch.Tensor,
        doc_id: torch.Tensor,
        *,
        top_starts: torch.Tensor | None = None,
        top_lens: torch.Tensor | None = None,
        top_alpha_eff: torch.Tensor | None = None,
        local_only: bool = False,
        raw_group_size: int | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T_q, H, _ = q_raw.shape
        W_loc = self.raw_local_window
        qp_safe = q_pos.clamp_min(0)
        loc_st = (qp_safe - W_loc).clamp_min(0).unsqueeze(-1).unsqueeze(-1).expand(B, T_q, H, 1).contiguous()
        loc_ln = (qp_safe - (qp_safe - W_loc).clamp_min(0)).unsqueeze(-1).unsqueeze(-1).expand(B, T_q, H, 1).contiguous()
        loc_al = torch.ones((B, T_q, H, 1), dtype=torch.float32, device=q_raw.device)
        gsz = self.raw_group_size if raw_group_size is None else int(raw_group_size)

        if local_only or top_starts is None or top_lens is None or top_alpha_eff is None:
            return _run_raw_v4_micro_attn(
                q_raw, k_raw, v_raw,
                loc_st, loc_ln, loc_al,
                q_pos, doc_id, self.theta_raw,
                lambda_route=0.0,
                max_raw_tokens=W_loc,
                group_size=min(gsz, 16),
            )

        # 严格互斥裁剪历史槽：仅保留 pos < loc_st，杜绝与近距 32 词重复计权
        hist_end = (top_starts + top_lens).clamp_max(loc_st)
        hist_lens = (hist_end - top_starts).clamp_min(0)
        hist_starts = torch.where(hist_lens > 0, top_starts, torch.full_like(top_starts, -1))
        hist_al = torch.where(hist_lens > 0, top_alpha_eff, torch.zeros_like(top_alpha_eff))

        st_all = torch.cat([loc_st, hist_starts], dim=-1).contiguous()
        ln_all = torch.cat([loc_ln, hist_lens], dim=-1).contiguous()
        al_all = torch.cat([loc_al, hist_al], dim=-1).contiguous()
        return _run_raw_v4_micro_attn(
            q_raw, k_raw, v_raw,
            st_all, ln_all, al_all,
            q_pos, doc_id, self.theta_raw,
            lambda_route=self.raw_lambda_route,
            max_raw_tokens=self.max_raw_tokens,
            group_size=gsz,
            active_mask=active_mask,
        )

    def forward(
        self,
        x_q: torch.Tensor,
        *,
        kv_cache: dict[str, Any],
        doc_id: torch.Tensor,
        k_raw: torch.Tensor | None = None,
        v_raw: torch.Tensor | None = None,
        query_indices: torch.Tensor | None = None,
        enable_slot_compression: bool = True,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        tau_bw: float | torch.Tensor | None = None,
        bw_bias_tensor: torch.Tensor | float | None = None,
        raw_group_size: int | None = None,
        record_stats: bool = True,
        record_slot_stats: bool | None = None,
        record_fetch_stats: bool | None = None,
        kv_grad_scale: float | list[float] = 1.0,
        open_tok_override: torch.Tensor | None = None,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        bw_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """返回 `(out [B, T_q, d], want_fetch.float() [B, T_q, H] | None, valid_q_mask [B, T_q, H] | None)`。"""
        B, T_q, d = x_q.shape
        H, dh = self.n_head, self.head_dim
        in_train_grad = bool(self.training and torch.is_grad_enabled())
        rec_slot = bool(record_stats) if record_slot_stats is None else bool(record_slot_stats)
        rec_fetch = bool(record_stats) if record_fetch_stats is None else bool(record_fetch_stats)

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            self, "_stk_qgg_bf16", self._stk_qgg_linears, x_q, (d, d, d),
            dw_accum=(None if dw_accums is None else dw_accums.get("qgg")),
        )
        q = self.q_norm(q_in.view(B, T_q, H, dh))
        k_ref = kv_cache["k"]

        if rec_slot:
            with torch.no_grad():
                if T_q > 0 and k_ref.size(1) > 0:
                    k_samp = k_ref[:, :min(T_q, k_ref.size(1)), :, :]
                    qk = (q[:, :k_samp.size(1)].float() * k_samp.float()).sum(dim=-1) / math.sqrt(dh)
                    self._last_qk_std.copy_(qk.std(unbiased=False))

        q_pos = (
            torch.arange(T_q, dtype=torch.int32, device=x_q.device).unsqueeze(0).expand(B, T_q)
            if query_indices is None
            else query_indices.to(dtype=torch.int32)
        )
        valid_q = (q_pos >= 0).unsqueeze(-1).expand(B, T_q, H)

        use_fetch = bool(enable_l2_fetch_gate and ("l2_pages" in kv_cache) and ("compressed" in kv_cache) and T_q > 0)
        want_fetch: torch.Tensor | None = None

        if use_fetch:
            from . import slot_mha_v4_nvrtc as slot4

            comp_kv = kv_cache["compressed"]
            if open_tok_override is not None:
                comp_kv = {**comp_kv, "open_tok": open_tok_override}
            l2_pages = kv_cache["l2_pages"]

            if tau_bw is not None:
                tau_bw_val: float | torch.Tensor = tau_bw
            elif bw_bias_tensor is not None:
                tau_bw_val = -1.5 - (bw_bias_tensor.float() if torch.is_tensor(bw_bias_tensor) else float(bw_bias_tensor))
            else:
                tau_bw_val = -1.5

            # 1. 热显存快路：闭合 L2 粗页 (GaussMax) + 未闭合 L1 细槽 + 开放尾槽 + Sink → 精确 VOI
            o_hot, voi_score, top_page_idx = slot4.l2_hot_read_v4(
                q, comp_kv, l2_pages, doc_id,
                self.sink_sigma, self.ssmax_gamma,
                query_indices=query_indices,
                top_k2=self.l2_top_pages,
            )

            # 2. 无参精确 VOI 拉取判定（零 STE、零探索浪涌！）
            want_fetch = (voi_score > tau_bw_val) & valid_q

            if bw_out is not None:
                with torch.no_grad():
                    p_slot_cnt = l2_pages["page_slot_cnt"]
                    P_tot = int(p_slot_cnt.numel())
                    if P_tot > 0:
                        valid_tp = (top_page_idx >= 0) & (top_page_idx < P_tot)
                        tp_safe = top_page_idx.clamp(0, P_tot - 1).long()
                        l1_slots_q = (p_slot_cnt[tp_safe].float() * valid_tp.float()).sum(dim=-1)
                    else:
                        l1_slots_q = torch.zeros((B, T_q, H), dtype=torch.float32, device=x_q.device)
                    if enable_raw_expand and k_raw is not None and v_raw is not None:
                        w_l0 = float(self.d_raw) / float(2 * H * dh)
                        raw_hist_cap = max(0, min(32, self.max_raw_tokens - self.raw_local_window))
                        hist_est_q = (
                            (q_pos - self.raw_local_window)
                            .clamp(0, raw_hist_cap)
                            .float()
                            .unsqueeze(-1)
                            .expand(B, T_q, H)
                        )
                        bw_slots_q = l1_slots_q + w_l0 * hist_est_q
                    else:
                        bw_slots_q = l1_slots_q
                    bw_out["bw_slots_q"] = bw_slots_q.detach()
                    bw_out["top_page_idx"] = top_page_idx.detach()
                    bw_out["want_fetch"] = want_fetch.detach()

            if rec_fetch:
                with torch.no_grad():
                    v_f = valid_q.float()
                    v_sum = v_f.sum()
                    w_sum = want_fetch.float().sum()
                    if rec_slot:
                        self._fwd_fetch_cnt.copy_(v_sum)
                        self._fwd_fetch_hard.copy_(w_sum)
                    else:
                        self._fwd_fetch_cnt.add_(v_sum)
                        self._fwd_fetch_hard.add_(w_sum)
                    self._last_fetch_rate.copy_(self._fwd_fetch_hard / self._fwd_fetch_cnt.clamp_min(1.0))
                    self._last_fetch_tanh_sat_frac.zero_()
                    if in_train_grad:
                        self._step_fetch_cnt.add_(v_sum)
                        self._step_fetch_hard.add_(w_sum)

            # 3. 冷回查展开（训练与推理统一按需跳过！若全 False 100% 跳过冷 L1/L0 核，训练期直接提速）
            is_cap_eval = x_q.is_cuda and torch.cuda.is_current_stream_capturing()
            need_cold_run = is_cap_eval or bool(want_fetch.any().item())
            if need_cold_run:
                exp_kwargs: dict[str, Any] = {
                    "query_indices": query_indices,
                    "expand_beta0": self.beta0,
                    "expand_beta1": self.beta1,
                    "top_k": self.raw_top_slots,
                }
                if _supports_active_mask(slot4.l2_twohop_expand_attn_v4):
                    exp_kwargs["active_mask"] = want_fetch
                o_full, aux = slot4.l2_twohop_expand_attn_v4(
                    q, comp_kv, l2_pages, top_page_idx, doc_id,
                    self.sink_sigma, self.ssmax_gamma,
                    **exp_kwargs,
                )
                o_coarse = torch.where(want_fetch.unsqueeze(-1), o_full, o_hot)
            else:
                o_coarse = o_hot
                if in_train_grad and (self.beta0.requires_grad or self.beta1.requires_grad):
                    o_coarse = o_coarse + ((self.beta0.sum() + self.beta1.sum()) * 0.0).to(dtype=o_coarse.dtype)
                aux = {}
        else:
            if "compressed" in kv_cache:
                comp_kv = kv_cache["compressed"]
                if open_tok_override is not None:
                    comp_kv = {**comp_kv, "open_tok": open_tok_override}
                o_coarse, aux = _run_slot_v4_attend_cached(
                    q, comp_kv, doc_id,
                    self.sink_sigma, self.ssmax_gamma,
                    query_indices=query_indices,
                    expand_beta0=self.beta0,
                    expand_beta1=self.beta1,
                    top_k=self.raw_top_slots,
                )
            else:
                k_sc = _scale_grad(k_ref, kv_grad_scale)
                v_sc = _scale_grad(kv_cache["v"], kv_grad_scale)
                u_b = kv_cache["u_b"]
                w_sc = _scale_grad(kv_cache["w_raw"], kv_grad_scale)
                s_cap_ratio = self.slot_s_cap_ratio if enable_slot_compression else max(4.0, self.slot_s_cap_ratio)
                o_coarse, aux = _run_slot_v4_compress_and_attn(
                    q, k_sc, v_sc, u_b, w_sc,
                    kv_cache["forced_open"], kv_cache["rand_open"],
                    doc_id, self.sink_sigma, self.ssmax_gamma,
                    query_indices=query_indices,
                    m_max=self._effective_m_max(k_ref.size(1)),
                    s_cap_ratio=s_cap_ratio,
                    expand_beta0=self.beta0,
                    expand_beta1=self.beta1,
                    top_k=self.raw_top_slots,
                )

        with torch.no_grad():
            if rec_slot and aux:
                if "hard_rate_layer" in aux:
                    self._last_hard_rate.copy_(aux["hard_rate_layer"].detach().float())
                if "hard_rate_per_head" in aux:
                    self._last_head_hard_rates.copy_(aux["hard_rate_per_head"].detach().float())
                if "overflow_count" in aux:
                    self._last_overflow_count.copy_(aux["overflow_count"].detach().to(torch.long))
                if "slot_lens" in aux and aux["slot_lens"].numel() > 0:
                    sl = aux["slot_lens"].detach()
                    self._last_slot_len1_frac.copy_((sl == 1).float().mean())
                    self._last_slot_len_ge2_frac.copy_((sl >= 2).float().mean())
            elif rec_slot and not aux:
                nonforced = ~kv_cache["forced_open"]
                hard_nf = (kv_cache["b_open"] & nonforced).float()
                nf_f = nonforced.float()
                self._last_hard_rate.copy_(hard_nf.sum() / nf_f.sum().clamp_min(1.0))
                self._last_head_hard_rates.copy_(hard_nf.sum(dim=(0, 1)) / nf_f.sum(dim=(0, 1)).clamp_min(1.0))

        o_coarse_flat = o_coarse.reshape(B, T_q, d) * torch.sigmoid(w_gate_logits)

        if enable_raw_expand and k_raw is not None and v_raw is not None and T_q > 0:
            q_raw = self._project_q_raw(q, dw_accum=(None if dw_accums is None else dw_accums.get("q_raw")))
            if use_fetch:
                o_local32, _ = self._run_l0_raw_micro(
                    q_raw, k_raw, v_raw, q_pos, doc_id, local_only=True, raw_group_size=raw_group_size
                )
                if "top_slot_starts" in aux and want_fetch is not None:
                    top_starts = aux["top_slot_starts"]
                    top_lens = aux["top_slot_lens"]
                    top_alpha = aux["top_slot_alpha"]
                    if "top_slot_disp" in aux:
                        score_mult = F.softplus(
                            self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * aux["top_slot_disp"].float()
                        )
                    else:
                        score_mult = F.softplus(self.beta0.view(1, 1, H, 1))
                    top_alpha_eff = (top_alpha * score_mult) / top_lens.clamp_min(1).float()
                    o_raw_full, raw_aux = self._run_l0_raw_micro(
                        q_raw, k_raw, v_raw, q_pos, doc_id,
                        top_starts=top_starts, top_lens=top_lens, top_alpha_eff=top_alpha_eff,
                        local_only=False, raw_group_size=raw_group_size,
                        active_mask=want_fetch,
                    )
                    o_raw = torch.where(want_fetch.unsqueeze(-1), o_raw_full, o_local32)
                else:
                    o_raw = o_local32
                    raw_aux = {}
            else:
                top_starts = aux["top_slot_starts"]
                top_lens = aux["top_slot_lens"]
                top_alpha = aux["top_slot_alpha"]
                if "top_slot_disp" in aux:
                    score_mult = F.softplus(
                        self.beta0.view(1, 1, H, 1) + self.beta1.view(1, 1, H, 1) * aux["top_slot_disp"].float()
                    )
                else:
                    score_mult = F.softplus(self.beta0.view(1, 1, H, 1))
                top_alpha_eff = (top_alpha * score_mult) / top_lens.clamp_min(1).float()
                o_raw, raw_aux = self._run_l0_raw_micro(
                    q_raw, k_raw, v_raw, q_pos, doc_id,
                    top_starts=top_starts, top_lens=top_lens, top_alpha_eff=top_alpha_eff,
                    local_only=False, raw_group_size=raw_group_size,
                )

            o_raw_normed = self.raw_norm(o_raw.reshape(B, T_q, d).to(dtype=x_q.dtype))
            g_raw_val = torch.sigmoid(g_raw_logits)
            if self.training and self.raw_drop_prob > 0.0:
                keep_raw = (torch.rand((B, T_q, 1), device=x_q.device) >= self.raw_drop_prob).to(dtype=o_raw_normed.dtype)
                o_raw_gated = g_raw_val * o_raw_normed * keep_raw
            else:
                o_raw_gated = g_raw_val * o_raw_normed

            with torch.no_grad():
                if rec_slot:
                    self._last_g_raw_mean.copy_(g_raw_val.detach().float().mean())
                    if "expand_ratio" in raw_aux:
                        self._last_raw_expand_ratio.copy_(raw_aux["expand_ratio"].detach().float())
                    elif "top_slot_lens" in aux:
                        self._last_raw_expand_ratio.copy_((aux["top_slot_lens"].detach() >= 2).float().mean())

            o_total = o_coarse_flat + o_raw_gated
        else:
            o_total = o_coarse_flat

        out = _run_bf16_linear(
            self.wo, o_total,
            dw_accum=(None if dw_accums is None else dw_accums.get("wo")),
        )
        return out, (want_fetch.float() if (use_fetch and want_fetch is not None) else None), (valid_q if use_fetch else None)

    @torch.no_grad()
    def ingest_step(
        self,
        pyr: SlotPyramidState,
        x_kv_step: torch.Tensor,     # [B, 1, d]
        eta_step: torch.Tensor | None,
        doc_id_step: torch.Tensor,   # [B, 1] int32
        mod_id_step: torch.Tensor,   # [B, 1] int32
        pos_step: torch.Tensor,      # [B] int64
        *,
        enable_slot_compression: bool = True,
        tau_cold: float = 1.0,
        tau_hot: float | None = 1.0,
    ) -> None:
        """T=1 流式解码：将新词增量压入 SlotPyramidState（逐位等价于批前向 L1/L2 几何凝聚）。"""
        B, _, d = x_kv_step.shape
        H, dh = self.n_head, self.head_dim
        dev = x_kv_step.device
        k_r, v_r = _run_stacked_linear_split(self, "_stk_kv_bf16", self._stk_kv_linears, x_kv_step, (d, d))
        k = self.k_norm(k_r.view(B, 1, H, dh))
        v = v_r.view(B, 1, H, dh)

        doc0 = doc_id_step[:, 0]
        mod0 = mod_id_step[:, 0]
        same_seg = pyr.has_any_token & (doc0 == pyr.last_doc_id) & (mod0 == pyr.last_mod_id)
        same_seg_cpu = same_seg.cpu().tolist()

        x_norm = F.rms_norm(x_kv_step[:, 0].float(), (d,), eps=1e-6)
        w_raw = F.linear(x_norm, self.w_w.weight.float(), self.w_w.bias.float())
        w_eff = torch.sigmoid(w_raw)

        sigma_k = self.sigma_k()
        sigma_slot = self.sigma_slot()
        sk_cpu = sigma_k.detach().float().cpu().tolist()
        kf = k[:, 0].detach().float()
        b_open_list = [[True] * H for _ in range(B)]
        if enable_slot_compression:
            tc_f = float(tau_cold)
            for b in range(B):
                if not same_seg_cpu[b]:
                    continue
                for h in range(H):
                    hb = pyr.heads[b][h]
                    if not hb.has_open:
                        b_open_list[b][h] = True
                    else:
                        assert hb.open_k_sum is not None
                        inv_m = 1.0 / max(hb.open_m, 1e-12)
                        diff = kf[b, h] - hb.open_k_sum * inv_m
                        dist2 = float((diff * diff).sum().item())
                        th2 = (tc_f * max(float(sk_cpu[h]), 1e-4)) ** 2
                        b_open_list[b][h] = dist2 > th2

        b_open = torch.tensor(b_open_list, dtype=torch.bool, device=dev)
        pyr.ingest_tokens(
            k, v, b_open.unsqueeze(1), w_eff.unsqueeze(1), doc_id_step, pos_step,
            sigma_slot=sigma_slot,
            tau_hot=(float(tau_hot) if (pyr.adaptive_pages and tau_hot is not None) else None),
        )
        pyr.last_doc_id.copy_(doc0)
        pyr.last_mod_id.copy_(mod0)
        pyr.has_any_token.fill_(True)

    @torch.no_grad()
    def attend_step(
        self,
        pyr: SlotPyramidState,
        x_q_step: torch.Tensor,        # [B, 1, d]
        doc_id_step: torch.Tensor,     # [B] int32
        pos_step: torch.Tensor,        # [B] int64
        doc_start_step: torch.Tensor,  # [B] int64
        k_raw_pool: torch.Tensor | None,   # [B, T_so_far, dh]
        v_raw_pool: torch.Tensor | None,   # [B, T_so_far, dh]
        doc_id_pool: torch.Tensor | None,  # [B, T_so_far] int32
        *,
        enable_raw_expand: bool = True,
        enable_l2_fetch_gate: bool = True,
        tau_bw: float = -1.5,
    ) -> torch.Tensor:
        """T=1 流式解码读侧：严格精确匹配批前向（单 Softmax 质量守恒 + SSMax(N_vis) + GaussMax + VOI + L0）。"""
        B, _, d = x_q_step.shape
        H, dh = self.n_head, self.head_dim
        dev = x_q_step.device
        dt = x_q_step.dtype

        q_in, w_gate_logits, g_raw_logits = _run_stacked_linear_split(
            self, "_stk_qgg_bf16", self._stk_qgg_linears, x_q_step, (d, d, d)
        )
        q = self.q_norm(q_in.view(B, 1, H, dh))  # [B, 1, H, dh]
        qf = q[:, 0].float()                     # [B, H, dh]

        q_raw_f = None
        if enable_raw_expand and k_raw_pool is not None and v_raw_pool is not None:
            q_raw_f = self._project_q_raw(q)[:, 0].float()  # [B, H, dh]

        o_coarse_out = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
        o_raw_out = torch.zeros((B, H, dh), dtype=torch.float32, device=dev)
        inv_sqrt_dh = 1.0 / math.sqrt(float(dh))
        sink_f = self.sink_sigma.float()
        ss_f = self.ssmax_gamma.float()
        theta_f = self.theta_raw.float()
        b0_f = self.beta0.float()
        b1_f = self.beta1.float()
        W_loc = self.raw_local_window
        tau_bw_f = float(tau_bw)

        doc_cpu = doc_id_step.cpu().tolist()
        pos_cpu = pos_step.cpu().tolist()
        dstart_cpu = doc_start_step.cpu().tolist()

        for b in range(B):
            cur_doc = int(doc_cpu[b])
            cur_pos = int(pos_cpu[b])
            n_vis = max(1, cur_pos - int(dstart_cpu[b]) + 1)
            log_nvis = math.log(float(n_vis))

            for h in range(H):
                hb = pyr.heads[b][h]
                qh = qf[b, h]  # [dh]
                scale_h = (1.0 + float(ss_f[h].item()) * log_nvis) * inv_sqrt_dh

                p_idxs = [pi for pi, pd in enumerate(hb.page_doc) if pd == cur_doc]
                unclosed_s0 = hb.unclosed_page_start
                unclosed_idxs = [si for si in range(unclosed_s0, len(hb.slot_k)) if hb.slot_doc[si] == cur_doc]

                k_open = None
                v_open = None
                m_open = 0.0
                if hb.has_open and hb.open_doc == cur_doc:
                    assert hb.open_k_sum is not None and hb.open_v_sum is not None
                    m_open = max(hb.open_m, 1e-6)
                    k_open = hb.open_k_sum / m_open
                    v_open = hb.open_v_sum / m_open

                top_hist_slots: list[tuple[int, int, float]] = []
                do_fetch_cold = True

                if enable_l2_fetch_gate:
                    hot_ks: list[torch.Tensor] = []
                    hot_vs: list[torch.Tensor] = []
                    hot_ms: list[float] = []
                    if p_idxs:
                        hot_ks.extend(hb.page_k_mean[pi] for pi in p_idxs)
                        hot_vs.extend(hb.page_v_mean[pi] for pi in p_idxs)
                        hot_ms.extend(hb.page_m[pi] for pi in p_idxs)
                    if unclosed_idxs:
                        hot_ks.extend(hb.slot_k[si] for si in unclosed_idxs)
                        hot_vs.extend(hb.slot_v[si] for si in unclosed_idxs)
                        hot_ms.extend(hb.slot_m[si] for si in unclosed_idxs)
                    if k_open is not None and v_open is not None:
                        hot_ks.append(k_open)
                        hot_vs.append(v_open)
                        hot_ms.append(m_open)

                    if hot_ks:
                        hk = torch.stack(hot_ks, dim=0)
                        hv = torch.stack(hot_vs, dim=0)
                        hm = torch.tensor(hot_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                        lgt_hot = scale_h * (hk @ qh) + torch.log(hm)
                        lgt_all = torch.cat([sink_f[h:h + 1], lgt_hot], dim=0)
                        lse_hot = float(torch.logsumexp(lgt_all, dim=0).item())
                        prob_all = F.softmax(lgt_all, dim=0)
                        o_hot_h = (prob_all[1:].unsqueeze(-1) * hv).sum(dim=0)
                    else:
                        lse_hot = float(sink_f[h].item())
                        o_hot_h = torch.zeros((dh,), dtype=torch.float32, device=dev)

                    # GaussMax 选 top-K_2 闭合 L2 页 + 精确 VOI 判定（与 l2_hot_fwd_kernel 逐位等价）
                    q_norm = float(torch.linalg.vector_norm(qh).item())
                    q_scale = q_norm * inv_sqrt_dh
                    gm_cands: list[tuple[float, int, float]] = []
                    for pi in p_idxs:
                        dot_p = float(torch.dot(qh, hb.page_k_mean[pi]).item())
                        p_cnt = max(1, hb.page_slot_cnt[pi])
                        p_m = max(hb.page_m[pi], 1e-12)
                        gm_sc = dot_p + q_scale * hb.page_disp[pi] * math.sqrt(2.0 * math.log(float(p_cnt)))
                        lgt_nd = (math.log(p_m) - math.log(float(p_cnt))) + scale_h * gm_sc
                        gm_cands.append((gm_sc, pi, lgt_nd))
                    gm_cands.sort(key=lambda x: (-x[0], x[1]))
                    top_gm = gm_cands[:self.l2_top_pages]

                    needle_lgts: list[float] = [x[2] for x in top_gm]
                    max_unclosed_needle = -1e30
                    for si in unclosed_idxs:
                        sl = hb.slot_len[si]
                        if sl >= 2:
                            dot_s = float(torch.dot(qh, hb.slot_k[si]).item())
                            s_m = max(hb.slot_m[si], 1e-12)
                            lgt_ns = (
                                (math.log(s_m) - math.log(float(sl)))
                                + scale_h * (dot_s + q_scale * hb.slot_disp[si] * math.sqrt(2.0 * math.log(float(sl))))
                            )
                            if lgt_ns > max_unclosed_needle:
                                max_unclosed_needle = lgt_ns
                    if max_unclosed_needle > -1e20:
                        needle_lgts.append(max_unclosed_needle)

                    if not needle_lgts:
                        voi_h = -20.0
                    else:
                        m_nd = max(needle_lgts)
                        lse_needle = m_nd + math.log(sum(math.exp(v - m_nd) for v in needle_lgts))
                        voi_h = lse_needle - lse_hot

                    do_fetch_cold = voi_h > tau_bw_f

                    if not do_fetch_cold:
                        o_coarse_out[b, h] = o_hot_h
                    else:
                        exp_p_set = set(pi for _, pi, _ in top_gm)
                        full_ks: list[torch.Tensor] = []
                        full_vs: list[torch.Tensor] = []
                        full_ms: list[float] = []
                        l1_meta: list[tuple[int, int, int, float]] = []

                        for pi in p_idxs:
                            if pi in exp_p_set:
                                s0 = hb.page_slot_start[pi]
                                sc = hb.page_slot_cnt[pi]
                                for si in range(s0, s0 + sc):
                                    if hb.slot_len[si] >= 2:
                                        l1_meta.append((len(full_ks), hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si]))
                                    full_ks.append(hb.slot_k[si])
                                    full_vs.append(hb.slot_v[si])
                                    full_ms.append(hb.slot_m[si])
                            else:
                                full_ks.append(hb.page_k_mean[pi])
                                full_vs.append(hb.page_v_mean[pi])
                                full_ms.append(hb.page_m[pi])

                        for si in unclosed_idxs:
                            if hb.slot_len[si] >= 2:
                                l1_meta.append((len(full_ks), hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si]))
                            full_ks.append(hb.slot_k[si])
                            full_vs.append(hb.slot_v[si])
                            full_ms.append(hb.slot_m[si])

                        if k_open is not None and v_open is not None:
                            if hb.open_len >= 2:
                                kb2_o = float((k_open * k_open).sum().item())
                                disp_o = math.sqrt(max(0.0, hb.open_q_sum / m_open - kb2_o))
                                l1_meta.append((len(full_ks), hb.open_start, hb.open_len, disp_o))
                            full_ks.append(k_open)
                            full_vs.append(v_open)
                            full_ms.append(m_open)

                        if full_ks:
                            fk = torch.stack(full_ks, dim=0)
                            fv = torch.stack(full_vs, dim=0)
                            fm = torch.tensor(full_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                            lgt_f = scale_h * (fk @ qh) + torch.log(fm)
                            prob_f = F.softmax(torch.cat([sink_f[h:h + 1], lgt_f], dim=0), dim=0)
                            o_coarse_out[b, h] = (prob_f[1:].unsqueeze(-1) * fv).sum(dim=0)
                            if l1_meta:
                                p_slots = prob_f[1:].cpu().tolist()
                                b0h = float(b0_f[h].item())
                                b1h = float(b1_f[h].item())
                                scored = []
                                for fidx, st_s, ln_s, dp_s in l1_meta:
                                    z_eb = b0h + b1h * dp_s
                                    sp_eb = z_eb if z_eb > 20.0 else math.log1p(math.exp(z_eb))
                                    sc = (p_slots[fidx] * sp_eb) / float(max(ln_s, 1))
                                    scored.append((sc, st_s, ln_s))
                                scored.sort(key=lambda x: (-x[0], x[1]))
                                top_hist_slots = [(st_s, ln_s, sc) for sc, st_s, ln_s in scored[:self.raw_top_slots]]
                else:
                    # 无 L2/VOI：直接全量 L1 细槽 + 开放尾槽 + Sink
                    all_s_idxs = [si for si in range(len(hb.slot_k)) if hb.slot_doc[si] == cur_doc]
                    full_ks = [hb.slot_k[si] for si in all_s_idxs]
                    full_vs = [hb.slot_v[si] for si in all_s_idxs]
                    full_ms = [hb.slot_m[si] for si in all_s_idxs]
                    l1_meta_nf: list[tuple[int, int, int, float]] = [
                        (idx_i, hb.slot_start[si], hb.slot_len[si], hb.slot_disp[si])
                        for idx_i, si in enumerate(all_s_idxs)
                        if hb.slot_len[si] >= 2
                    ]
                    if k_open is not None and v_open is not None:
                        if hb.open_len >= 2:
                            kb2_o = float((k_open * k_open).sum().item())
                            disp_o = math.sqrt(max(0.0, hb.open_q_sum / m_open - kb2_o))
                            l1_meta_nf.append((len(full_ks), hb.open_start, hb.open_len, disp_o))
                        full_ks.append(k_open)
                        full_vs.append(v_open)
                        full_ms.append(m_open)
                    if full_ks:
                        fk = torch.stack(full_ks, dim=0)
                        fv = torch.stack(full_vs, dim=0)
                        fm = torch.tensor(full_ms, dtype=torch.float32, device=dev).clamp_min(1e-12)
                        lgt_f = scale_h * (fk @ qh) + torch.log(fm)
                        prob_f = F.softmax(torch.cat([sink_f[h:h + 1], lgt_f], dim=0), dim=0)
                        o_coarse_out[b, h] = (prob_f[1:].unsqueeze(-1) * fv).sum(dim=0)
                        if l1_meta_nf:
                            p_slots = prob_f[1:].cpu().tolist()
                            b0h = float(b0_f[h].item())
                            b1h = float(b1_f[h].item())
                            scored = []
                            for fidx, st_s, ln_s, dp_s in l1_meta_nf:
                                z_eb = b0h + b1h * dp_s
                                sp_eb = z_eb if z_eb > 20.0 else math.log1p(math.exp(z_eb))
                                sc = (p_slots[fidx] * sp_eb) / float(max(ln_s, 1))
                                scored.append((sc, st_s, ln_s))
                            scored.sort(key=lambda x: (-x[0], x[1]))
                            top_hist_slots = [(st_s, ln_s, sc) for sc, st_s, ln_s in scored[:self.raw_top_slots]]

                # --- L0 原文微注意（固定 32 近距 + 按需 64 互斥历史）---
                if q_raw_f is not None and k_raw_pool is not None and v_raw_pool is not None and doc_id_pool is not None:
                    loc_s = max(0, cur_pos - W_loc)
                    cand_pos: list[int] = []
                    seen: set[int] = set()
                    doc_row = doc_id_pool[b]
                    for j in range(loc_s, cur_pos):
                        if len(cand_pos) >= self.max_raw_tokens:
                            break
                        if int(doc_row[j].item()) == cur_doc:
                            cand_pos.append(j)
                            seen.add(j)
                    if do_fetch_cold and top_hist_slots:
                        for st_s, ln_s, _ in top_hist_slots:
                            if len(cand_pos) >= self.max_raw_tokens:
                                break
                            end_s = min(st_s + ln_s, loc_s)
                            for j in range(st_s, end_s):
                                if len(cand_pos) >= self.max_raw_tokens:
                                    break
                                if j not in seen and int(doc_row[j].item()) == cur_doc:
                                    cand_pos.append(j)
                                    seen.add(j)
                    if cand_pos:
                        idx_t = torch.tensor(cand_pos, dtype=torch.long, device=dev)
                        kr_c = k_raw_pool[b, idx_t].float()
                        vr_c = v_raw_pool[b, idx_t].float()
                        lgt_r = inv_sqrt_dh * (kr_c @ q_raw_f[b, h])
                        pr = F.softmax(torch.cat([theta_f[h:h + 1], lgt_r], dim=0), dim=0)
                        o_raw_out[b, h] = (pr[1:].unsqueeze(-1) * vr_c).sum(dim=0)

        o_coarse_flat = o_coarse_out.to(dtype=dt).reshape(B, 1, d) * torch.sigmoid(w_gate_logits)
        if enable_raw_expand and k_raw_pool is not None and v_raw_pool is not None:
            o_raw_normed = self.raw_norm(o_raw_out.to(dtype=dt).reshape(B, 1, d))
            o_total = o_coarse_flat + torch.sigmoid(g_raw_logits) * o_raw_normed
        else:
            o_total = o_coarse_flat
        return _run_bf16_linear(self.wo, o_total)


# ---------------------------------------------------------------------------
# 4. Transformer 混合块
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


# ---------------------------------------------------------------------------
# 5. 蝶形睡眠双翼：SleepTransformerBlock（2,886,656 参/层 @ d=512, mlp=1024）
# ---------------------------------------------------------------------------

def _apply_1d_rope(x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """对 [B, H, T, dh] 应用标准 1D RoPE（动态长度，兼容任意 4k–16k 睡眠块）。"""
    T = x.size(2)
    t = torch.arange(T, device=x.device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq.to(device=x.device, dtype=torch.float32))  # [T, dh/2]
    cos = freqs.cos()[None, None].to(dtype=x.dtype)
    sin = freqs.sin()[None, None].to(dtype=x.dtype)
    xv = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = xv[..., 0], xv[..., 1]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class SleepTransformerBlock(nn.Module):
    """双向 1D-RoPE 睡眠翼块（清醒 0 FLOPs；SleepPrelude 采用残差零初始化实现第 0 步恒等映射）。"""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        head_dim: int,
        *,
        mlp_dim: int,
        rope_base: float = 10000.0,
        zero_init_residual: bool = False,
        init_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.mlp_dim = int(mlp_dim)
        res_scale = 0.0 if zero_init_residual else float(init_scale)

        self.pre_attn_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_attn_norm = AnchorRMSNorm(d_model, init_scale=res_scale)
        self.wq = BF16Linear(d_model, d_model, bias=False)
        self.wk = BF16Linear(d_model, d_model, bias=False)
        self.wv = BF16Linear(d_model, d_model, bias=False)
        self.wo = BF16Linear(d_model, d_model, bias=False)
        self.w_gate = BF16Linear(d_model, d_model, bias=False)
        self.q_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)
        self.k_norm = HeadAnchorRMSNorm(n_head, head_dim, init_scale=1.0)

        self.pre_mlp_norm = AnchorRMSNorm(d_model, init_scale=1.0)
        self.post_mlp_norm = AnchorRMSNorm(d_model, init_scale=res_scale)
        self.w_s_gate = BF16Linear(d_model, mlp_dim, bias=False)
        self.w_s_up = BF16Linear(d_model, mlp_dim, bias=False)
        self.w_s_down = BF16Linear(mlp_dim, d_model, bias=False)

        inv_freq = 1.0 / (float(rope_base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._stk_qkvg_linears = (self.wq, self.wk, self.wv, self.w_gate)
        self._stacked_linear_specs = (("_stk_qkvg_bf16", self._stk_qkvg_linears),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        H, dh = self.n_head, self.head_dim

        xn = self.pre_attn_norm(x)
        q_r, k_r, v_r, g_l = _run_stacked_linear_split(
            self, "_stk_qkvg_bf16", self._stk_qkvg_linears, xn, (d, d, d, d)
        )
        q = _apply_1d_rope(self.q_norm(q_r.view(B, T, H, dh)).transpose(1, 2), self.inv_freq)
        k = _apply_1d_rope(self.k_norm(k_r.view(B, T, H, dh)).transpose(1, 2), self.inv_freq)
        v = v_r.view(B, T, H, dh).transpose(1, 2)

        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        a_flat = a.transpose(1, 2).contiguous().view(B, T, d) * torch.sigmoid(g_l)
        attn_out = self.wo(a_flat)
        pa = self.post_attn_norm
        x = fused_residual_anchor_rmsnorm(x, attn_out, pa.weight, eps=pa.eps, init_scale=pa.init_scale)

        mn = self.pre_mlp_norm(x)
        mlp_out = self.w_s_down(F.silu(self.w_s_gate(mn)) * self.w_s_up(mn))
        pm = self.post_mlp_norm
        return fused_residual_anchor_rmsnorm(x, mlp_out, pm.weight, eps=pm.eps, init_scale=pm.init_scale)


# ---------------------------------------------------------------------------
# 6. 完备流式状态包 LoopOmniV4State
# ---------------------------------------------------------------------------

@dataclass
class LoopOmniV4State:
    """Loop-Omni v0.4.0 完备流式状态（保证 prefill + T=1 step_decode 与整段前向数值等价）。

    - `kda_states`: 长度 `n_prelude + n_coda + n_core_kda * R_max`（`3+4+1, R_max=8` 下 `4 + 3*8 = 28` 份：
      索引 `0..n_pre-1` Prelude、`n_pre..n_pre+n_coda-1` Coda、`n_pre+n_coda + n_core_kda*r + j` Core），各 `[B, H, dh, dh]` FP32
    - `dwconv_buf`: 同长度，各 `[B, 3*d, 3]` 因果深度卷积历史尾缓冲
    - `last_active_pos / last_active_t_phys / last_active_doc_id`: 长度 `R_max`，各 `[B]`，记录每圈上次真活跃词元数据
    - `pyramid`: 长度 `len(model._slot_modules)`（`3+4+1` 单金字塔下为 **`1` 份**：`pyramid[0] = L3 Core SlotMHA`）
    - `k_raw_pool / v_raw_pool / doc_id_pool`: 共享 L0 原文池 `[B, T_so_far, dh]` 与文档 ID 历史
    """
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
    pos: torch.Tensor                       # [B] int64 (next token position == T_so_far)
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


# ---------------------------------------------------------------------------
# 7. 主模型 LoopOmniV4Model
# ---------------------------------------------------------------------------

class LoopOmniV4Model(nn.Module):
    """Loop-Omni v0.4.0 完整主模型（211,830,213 唯一参数 @ 200M 3+4+1 单金字塔；清醒 200.01M + 睡眠双翼 11.82M）。"""

    _is_loop_omni_v4: bool = True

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

        # 2. Waking Prelude: L0 (KDA+ v4) -> DynPKM #1 -> L1 (KDA+ v4) -> prelude_norm
        self.prelude = nn.ModuleList([
            LoopOmniV4Block(cfg, attn_kind="kda_plus", is_core=False)
            for _ in range(cfg.prelude_layers)
        ])
        self.prelude_norm = AnchorRMSNorm(d, init_scale=1.0)

        # 3. 全局共享 L0 原文投影 W_raw_mqa (65,600 参)
        self.w_raw_mqa = BF16Linear(d, d_raw, bias=False)
        self.k_raw_norm = AnchorRMSNorm(d_raw // 2, init_scale=1.0)

        # 4. 全网唯一学习型标量门控 LoopGate（拆分 r=0/r>=1 因果 EMA 球面标准化 + 可学 alpha_loop + tanh 外有界线性深度项/独立 b_r0 + 一阶牛顿 + 包络 KKT）
        self.skip_norm = AnchorRMSNorm(d, init_scale=1.0)
        self.w_loop = BF16Linear(2 * d, 1, bias=False)
        # w_loop_meta = [raw_w_depth, w_rel_dh, raw_b_r0]:
        #   w_depth = -1.2 * sigmoid(w_loop_meta[0]) in (-1.2, 0.0), init -0.60/step (outside tanh -> zero saturation & guaranteed sleep halt)
        #   w_rel_dh = w_loop_meta[1], init +0.30
        #   b_r0 = 2.0 * tanh(w_loop_meta[2] / 2.0) in (-2.0, +2.0), init +0.628 (decoupled r=0 intercept outside tanh)
        self.w_loop_meta = nn.Parameter(torch.tensor([0.0, 0.3, 0.65], dtype=torch.float32))
        init_raw_alpha = math.log(math.exp(0.35) - 1.0)  # softplus(init_raw_alpha) == 0.35
        self.raw_alpha_loop = nn.Parameter(torch.tensor(init_raw_alpha, dtype=torch.float32))

        init_raw_wb = math.log(math.e - 1.0)  # softplus(init_raw_wb) == 1.0
        self.raw_w_beta_loop = nn.Parameter(torch.tensor(init_raw_wb, dtype=torch.float32))

        # 一阶无振荡持久化控制器与因果 EMA 缓冲（全随 checkpoint 保存/恢复，零 PI、完全解耦于 lr_mult）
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

        # 6. Waking Coda: 全层纯读出 KDA+（默认 1L 即 L7 KDA+ + PC MoE -> norm_f -> tied lm_head，零 SlotMHA）
        self.coda = nn.ModuleList([
            LoopOmniV4Block(
                cfg,
                attn_kind="kda_plus",
                is_core=False,
            )
            for _ in range(cfg.coda_layers)
        ])
        self.norm_f = AnchorRMSNorm(d, init_scale=1.0)
        self.lm_head = Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight

        # 7. 全局共享双层 V3DynPKM（挂载于 L0 后与 L2 后，先查后想）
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

        # 安全初始化 torch.empty 参数（直接 LoopOmniV4Model(cfg) 未调 .init_weights() 时绝不遗留 inf/NaN 脏内存）
        with torch.no_grad():
            for blk_list in (self.prelude, self.core, self.coda):
                for blk in blk_list:
                    nn.init.normal_(blk.moe.w_gate, mean=0.0, std=0.02)
                    nn.init.normal_(blk.moe.w_up, mean=0.0, std=0.02)
                    nn.init.normal_(blk.moe.w_down, mean=0.0, std=0.02)
            if self.dyn_pkm is not None:
                nn.init.normal_(self.dyn_pkm.k1, mean=0.0, std=0.02)
                nn.init.normal_(self.dyn_pkm.k2, mean=0.0, std=0.02)

        # 8. 蝶形双翼睡眠（SleepPrelude 2L + SleepCoda 2L + norm_sleep + 控制头 = 11,816,462 参，清醒 0 FLOPs）
        sleep_mlp_dim = int(cfg.sleep_mlp_mult) * d
        self.sleep_prelude = nn.ModuleList([
            SleepTransformerBlock(
                d, H, dh,
                mlp_dim=sleep_mlp_dim,
                rope_base=cfg.sleep_rope_base,
                zero_init_residual=True,
                init_scale=0.0,
            )
            for _ in range(cfg.sleep_layers)
        ])
        self.sleep_coda = nn.ModuleList([
            SleepTransformerBlock(
                d, H, dh,
                mlp_dim=sleep_mlp_dim,
                rope_base=cfg.sleep_rope_base,
                zero_init_residual=False,
                init_scale=beta_dl,
            )
            for _ in range(cfg.sleep_layers)
        ])
        self.norm_sleep = AnchorRMSNorm(d, init_scale=1.0)
        # Phase 3A 6 功能组全网睡眠教师控制头（269,326 参 @ d=512，比旧 L5 头再省 255k 参）
        self.sleep_w_teach = nn.Linear(d, d, bias=False)
        self.sleep_w_obs = nn.Linear(d, 1, bias=True)
        self.sleep_w_distill = nn.Linear(d, 1, bias=True)
        self.sleep_w_plast = nn.Linear(d, 6, bias=True)
        self.sleep_w_decay = nn.Linear(d, 6, bias=True)

        self.register_buffer("_opt_step", torch.zeros((), dtype=torch.long))
        self.last_probes: dict[str, torch.Tensor] = {}
        self.last_kda_carry: dict[str, Any] | None = None

        # 子模块索引缓存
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

    # ----- 辅助属性与阶段控制 -----

    def alpha_loop(self) -> torch.Tensor:
        return F.softplus(self.raw_alpha_loop)

    def loop_depth_slope(self) -> torch.Tensor:
        """有界非正线性深度衰减斜率 w_depth ∈ (-1.2, 0.0)（置于 4·tanh(·/4) 之外，确保外推 R→16 必然停机且永不推偏 tanh）。"""
        return -1.2 * torch.sigmoid(self.w_loop_meta[0])

    def loop_r0_bias(self) -> torch.Tensor:
        """有界独立 r=0 首次入核截距 b_r0 ∈ (-2.0, +2.0)（解耦 r=0 与 r>=1，避免高 b_ctrl_loop 绑死模态入核）。"""
        return 2.0 * torch.tanh(self.w_loop_meta[2] / 2.0)

    def w_beta_loop(self) -> torch.Tensor:
        return F.softplus(self.raw_w_beta_loop)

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
        """无 `.item()` 同步解析全几何三轴有效阈值 `(tau_cold_eff, tau_hot_eff, tau_bw_eff)`（显式 offset 严格覆写 beta）。"""
        if slot_bias_offset is not None:
            exp_c = max(-20.0, min(20.0, -0.5 * float(slot_bias_offset)))
            tau_cold_eff = self.tau_cold * math.exp(exp_c)
        else:
            tau_cold_eff = self.tau_cold * (max(eff_beta_cold, 1e-6) ** 0.5)

        if page_bias_offset is not None:
            exp_h = max(-20.0, min(20.0, -0.5 * float(page_bias_offset)))
            tau_hot_eff = self.tau_hot * math.exp(exp_h)
        else:
            tau_hot_eff = self.tau_hot * (max(beta_hot, 1e-6) ** 0.5)

        if bw_bias_offset is not None:
            tau_bw_eff = self.tau_bw - float(bw_bias_offset)
        else:
            tau_bw_eff = self.tau_bw + math.log(max(beta_bw, 1e-6))

        return tau_cold_eff, tau_hot_eff, tau_bw_eff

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

            # Phase 3A 6 组全网睡眠教师头初始化：
            # sleep_w_teach 严格零初始化 -> step 0 时 h_teach == h_wake 且 KL(q_teach || p_wake) == 0.0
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
        waking = total - sleep
        non_emb = total - emb
        return {
            "total": total,
            "non_emb": non_emb,
            "waking": waking,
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

    # ----- 四维统一物理硬件总量预算目标 + 纯对数空间乘性 PI + 单次融合 DDP all_reduce -----

    def _budget_targets(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """无 `.item()` 纯张量四维物理硬件总量目标 `(T_comp, T_cold, T_hot, T_bw)`（`forward` 与 `update_dual_lambdas` 严格共用）。"""
        cfg = self.cfg
        step_f = self._opt_step.float()

        if cfg.enable_core_skip:
            prog_l = (step_f / float(max(1, cfg.loop_warmup_steps))).clamp(0.0, 1.0)
            t_comp = float(cfg.loop_warmup_depth) + prog_l * float(cfg.loop_target_depth - cfg.loop_warmup_depth)
        else:
            t_comp = step_f.new_full((), float(cfg.loop_steps))
        t_comp = t_comp.clamp_min(1e-4)

        if cfg.enable_slot_compression:
            prog_s = (step_f / float(max(1, cfg.slot_warmup_steps))).clamp(0.0, 1.0)
            t_cold = float(cfg.slot_warmup_rate) + prog_s * float(cfg.slot_target_rate - cfg.slot_warmup_rate)
        else:
            t_cold = step_f.new_full((), 1.0)
        t_cold = t_cold.clamp_min(1e-4)

        prog_p = (step_f / float(max(1, cfg.page_warmup_steps))).clamp(0.0, 1.0)
        t_page_rate = float(cfg.page_warmup_rate) + prog_p * float(cfg.page_target_rate - cfg.page_warmup_rate)
        t_hot = (t_cold * t_page_rate).clamp_min(1e-6)

        w_l0 = (float(cfg.d_raw) / float(2 * cfg.n_head * cfg.head_dim)) if cfg.enable_raw_expand else 0.0
        raw_hist_cap = max(0, min(32, int(cfg.max_raw_tokens) - int(cfg.raw_local_window)))
        slots_per_fetch_ref = float(cfg.l2_top_pages * cfg.l2_page_size) + w_l0 * float(raw_hist_cap)
        prog_b = (step_f / float(max(1, cfg.bw_warmup_steps))).clamp(0.0, 1.0)
        t_fetch_rate = float(cfg.bw_warmup_rate) + prog_b * float(cfg.bw_target_rate - cfg.bw_warmup_rate)
        n_slot = len(self._slot_modules)
        n_coda_slot = sum(1 for blk in self.coda if isinstance(blk.attn, SlotPyramidAttentionV4))
        t_bw = (
            ((t_comp + float(n_coda_slot)) / float(max(1, n_slot))) * t_fetch_rate * slots_per_fetch_ref
        ).clamp_min(1e-4)

        return t_comp, t_cold, t_hot, t_bw

    @torch.no_grad()
    def reset_dual_step_counters(self) -> None:
        """清零全部步内累计缓冲（含拆分 r=0/r>=1 LoopGate 统计与 SlotMHA 步进方差/冷/热/带宽统计）。"""
        self._step_loop_depth_sum.zero_()
        self._step_loop_tok_cnt.zero_()
        self._step_loop_h_sum.zero_()
        self._step_loop_h_cnt.zero_()
        self._step_loop_dh_sum.zero_()
        self._step_loop_rel_sum.zero_()
        self._step_loop_z0_sum.zero_()
        self._step_loop_z0_sq_sum.zero_()
        self._step_loop_z0_cnt.zero_()
        self._step_loop_zr_sum.zero_()
        self._step_loop_zr_sq_sum.zero_()
        self._step_loop_zr_cnt.zero_()
        self._step_loop_g_ce_sum.zero_()
        self._step_loop_gc_w_sum.zero_()
        self._step_loop_gc_num.zero_()
        self._step_loop_gc_den.zero_()
        for sm in self._slot_modules:
            sm._step_k_step_sq_sum.zero_()
            sm._step_k_step_cnt.zero_()
            sm._step_slot_step_sq_sum.zero_()
            sm._step_slot_step_cnt.zero_()
            sm._step_nonforced_cnt.zero_()
            sm._step_nonforced_hard.zero_()
            sm._step_page_nonforced_cnt.zero_()
            sm._step_page_nonforced_hard.zero_()
            sm._step_page_tok_cnt.zero_()
            sm._step_fetch_cnt.zero_()
            sm._step_fetch_hard.zero_()
            sm._step_bw_slots_sum.zero_()
            sm._step_bw_tok_cnt.zero_()

    @torch.no_grad()
    def update_dual_lambdas(self, lr_mult: float = 1.0) -> None:
        """零 `.item()` 同步一阶无振荡控制器更新（完全解耦于 `lr_mult`，含拆分 LoopGate + 三轴几何阈值 + 步进方差 EMA）。"""
        _ = lr_mult  # 一阶无振荡阈值控制器完全解耦于学习率退火，退火至 0.01 绝不飘移！
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()

        # 轴 1：算力 LoopGate（严格拆分 r=0/r>=1 因果 EMA + 包络 KKT Ratio-of-EMAs + 一阶牛顿阈值 b_ctrl_loop）
        if self.cfg.enable_core_skip:
            has_h = self._step_loop_h_cnt > 0.5
            cnt_h = self._step_loop_h_cnt.clamp_min(1.0)
            bh = self._step_loop_h_sum / cnt_h
            self.loop_h_mean_ema.copy_(torch.where(has_h, 0.95 * self.loop_h_mean_ema + 0.05 * bh, self.loop_h_mean_ema))

            has_z0 = self._step_loop_z0_cnt > 0.5
            cnt_z0 = self._step_loop_z0_cnt.clamp_min(1.0)
            bz0 = self._step_loop_z0_sum / cnt_z0
            bz0_var = (self._step_loop_z0_sq_sum / cnt_z0 - bz0.pow(2)).clamp_min(1e-4)
            self.loop_z0_mean_ema.copy_(torch.where(has_z0, 0.95 * self.loop_z0_mean_ema + 0.05 * bz0, self.loop_z0_mean_ema))
            self.loop_z0_var_ema.copy_(torch.where(has_z0, 0.95 * self.loop_z0_var_ema + 0.05 * bz0_var, self.loop_z0_var_ema))

            has_zr = self._step_loop_zr_cnt > 0.5
            cnt_zr = self._step_loop_zr_cnt.clamp_min(1.0)
            bdh = self._step_loop_dh_sum / cnt_zr
            brel = self._step_loop_rel_sum / cnt_zr
            bzr = self._step_loop_zr_sum / cnt_zr
            bzr_var = (self._step_loop_zr_sq_sum / cnt_zr - bzr.pow(2)).clamp_min(1e-4)
            self.loop_dh_mean_ema.copy_(torch.where(has_zr, 0.95 * self.loop_dh_mean_ema + 0.05 * bdh, self.loop_dh_mean_ema))
            self.loop_rel_mean_ema.copy_(torch.where(has_zr, 0.95 * self.loop_rel_mean_ema + 0.05 * brel, self.loop_rel_mean_ema))
            self.loop_zr_mean_ema.copy_(torch.where(has_zr, 0.95 * self.loop_zr_mean_ema + 0.05 * bzr, self.loop_zr_mean_ema))
            self.loop_zr_var_ema.copy_(torch.where(has_zr, 0.95 * self.loop_zr_var_ema + 0.05 * bzr_var, self.loop_zr_var_ema))

            has_kkt = self._step_loop_gc_w_sum > 1e-8
            new_g_ce = 0.85 * self.loop_g_ce_ema + 0.15 * self._step_loop_g_ce_sum
            new_g_c = 0.85 * self.loop_g_c_ema + 0.15 * self._step_loop_gc_w_sum
            self.loop_g_ce_ema.copy_(torch.where(has_kkt, new_g_ce, self.loop_g_ce_ema))
            self.loop_g_c_ema.copy_(torch.where(has_kkt, new_g_c, self.loop_g_c_ema))
            new_lam_l = (self.loop_g_ce_ema / (self.loop_g_c_ema + 1e-4)).clamp(0.0, 2.0)
            self.lambda_loop.copy_(torch.where(has_kkt, new_lam_l, self.lambda_loop))

            tot_cnt_l = self._step_loop_tok_cnt.sum()
            has_l = tot_cnt_l > 1e-6
            global_d = self._step_loop_depth_sum.sum() / tot_cnt_l.clamp_min(1e-6)
            err_l = (global_d - T_comp) / T_comp.clamp_min(1e-4)
            gc_unweighted = (self._step_loop_gc_num / self._step_loop_gc_den.clamp_min(1.0)).clamp_min(0.15)
            delta_b = (0.06 * err_l / gc_unweighted).clamp(-0.15, 0.15)
            new_b_ctrl = (self.b_ctrl_loop - delta_b).clamp(-6.0, 6.0)
            self.b_ctrl_loop.copy_(torch.where(has_l, new_b_ctrl, self.b_ctrl_loop))

            self._step_loop_depth_sum.zero_()
            self._step_loop_tok_cnt.zero_()
            self._step_loop_h_sum.zero_()
            self._step_loop_h_cnt.zero_()
            self._step_loop_dh_sum.zero_()
            self._step_loop_rel_sum.zero_()
            self._step_loop_z0_sum.zero_()
            self._step_loop_z0_sq_sum.zero_()
            self._step_loop_z0_cnt.zero_()
            self._step_loop_zr_sum.zero_()
            self._step_loop_zr_sq_sum.zero_()
            self._step_loop_zr_cnt.zero_()
            self._step_loop_g_ce_sum.zero_()
            self._step_loop_gc_w_sum.zero_()
            self._step_loop_gc_num.zero_()
            self._step_loop_gc_den.zero_()

        # 轴 2：冷存 L1 几何凝聚半径阈值 tau_cold（单金字塔全局统一，不乘 lr_mult）
        if self.cfg.enable_slot_compression and self._slot_modules:
            tot_cnt_s = torch.stack([sm._step_nonforced_cnt for sm in self._slot_modules]).sum()
            tot_h_s = torch.stack([sm._step_nonforced_hard.sum() for sm in self._slot_modules]).sum()
            has_s = tot_cnt_s > 1e-6
            global_r = tot_h_s / (float(self.cfg.n_head) * tot_cnt_s).clamp_min(1e-6)
            err_cold = ((global_r - T_cold) / T_cold.clamp_min(1e-4)).clamp(-1.0, 2.0)
            new_tau_cold = (self.tau_cold * torch.exp(0.05 * err_cold)).clamp(0.05, 4.0)
            self.tau_cold.copy_(torch.where(has_s, new_tau_cold, self.tau_cold))
            for sm in self._slot_modules:
                sm._step_nonforced_cnt.zero_()
                sm._step_nonforced_hard.zero_()

        # 轴 3：热存 L2 几何凝聚半径阈值 tau_hot（物理总量 P_nonforced / (n_slot·B·T·H) vs T_hot；关闭自适应页时不更新）
        if self.cfg.enable_l2_fetch_gate and self.cfg.enable_adaptive_l2_pages and self._slot_modules:
            tot_tok_p = torch.stack([sm._step_page_tok_cnt for sm in self._slot_modules]).sum()
            tot_h_p = torch.stack([sm._step_page_nonforced_hard for sm in self._slot_modules]).sum()
            has_p = tot_tok_p > 1e-6
            global_hot = tot_h_p / tot_tok_p.clamp_min(1e-6)
            err_hot = ((global_hot - T_hot) / T_hot.clamp_min(1e-6)).clamp(-1.0, 2.0)
            new_tau_hot = (self.tau_hot * torch.exp(0.05 * err_hot)).clamp(0.05, 4.0)
            self.tau_hot.copy_(torch.where(has_p, new_tau_hot, self.tau_hot))
            for sm in self._slot_modules:
                sm._step_page_nonforced_cnt.zero_()
                sm._step_page_nonforced_hard.zero_()
                sm._step_page_tok_cnt.zero_()

        # 轴 4：冷→热带宽精确 VOI 阈值 tau_bw（物理搬运冷槽当量 / (n_slot·B·T·H) vs T_bw）
        if self.cfg.enable_l2_fetch_gate and self._slot_modules:
            tot_bw_tok = torch.stack([sm._step_bw_tok_cnt for sm in self._slot_modules]).sum()
            tot_bw_slots = torch.stack([sm._step_bw_slots_sum for sm in self._slot_modules]).sum()
            has_b = tot_bw_tok > 1e-6
            global_bw = tot_bw_slots / tot_bw_tok.clamp_min(1e-6)
            err_bw = ((global_bw - T_bw) / T_bw.clamp_min(1e-4)).clamp(-1.0, 2.0)
            new_tau_bw = (self.tau_bw + 0.15 * err_bw).clamp(-10.0, 10.0)
            self.tau_bw.copy_(torch.where(has_b, new_tau_bw, self.tau_bw))
            for sm in self._slot_modules:
                sm._step_fetch_cnt.zero_()
                sm._step_fetch_hard.zero_()
                sm._step_bw_slots_sum.zero_()
                sm._step_bw_tok_cnt.zero_()

        # L1 同段相邻词步进方差 & L2 同文档相邻闭合槽步进方差因果 EMA 更新（rate = 0.05）
        for sm in self._slot_modules:
            has_k = sm._step_k_step_cnt > 0.5
            k_cnt_safe = sm._step_k_step_cnt.clamp_min(1.0)
            batch_k_var = (sm._step_k_step_sq_sum / k_cnt_safe).clamp_min(1e-4)
            sm.k_var_ema.copy_(torch.where(has_k, 0.95 * sm.k_var_ema + 0.05 * batch_k_var, sm.k_var_ema))
            sm._step_k_step_sq_sum.zero_()
            sm._step_k_step_cnt.zero_()

            has_sl = sm._step_slot_step_cnt > 0.5
            sl_cnt_safe = sm._step_slot_step_cnt.clamp_min(1.0)
            batch_sl_var = (sm._step_slot_step_sq_sum / sl_cnt_safe).clamp_min(1e-4)
            sm.slot_var_ema.copy_(torch.where(has_sl, 0.95 * sm.slot_var_ema + 0.05 * batch_sl_var, sm.slot_var_ema))
            sm._step_slot_step_sq_sum.zero_()
            sm._step_slot_step_cnt.zero_()

    @torch.no_grad()
    def post_step(
        self,
        reduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        lr_mult: float = 1.0,
    ) -> None:
        """步末零 `.item()` 同步一阶控制器与因果 EMA 更新（DDP 下仅 1 次融合 all_reduce）。"""
        self._opt_step.add_(1)
        lr_m = max(float(lr_mult), 0.0)

        # 1. 单次融合 DDP 归约全部步内标量/EMA/计数统计
        if reduce_fn is not None:
            chunks: list[torch.Tensor] = [
                self._step_loop_depth_sum.float().reshape(-1),
                self._step_loop_tok_cnt.float().reshape(-1),
                self._step_loop_h_sum.float().reshape(-1),
                self._step_loop_h_cnt.float().reshape(1),
                self._step_loop_dh_sum.float().reshape(-1),
                self._step_loop_rel_sum.float().reshape(1),
                self._step_loop_z0_sum.float().reshape(1),
                self._step_loop_z0_sq_sum.float().reshape(1),
                self._step_loop_z0_cnt.float().reshape(1),
                self._step_loop_zr_sum.float().reshape(1),
                self._step_loop_zr_sq_sum.float().reshape(1),
                self._step_loop_zr_cnt.float().reshape(1),
                self._step_loop_g_ce_sum.float().reshape(1),
                self._step_loop_gc_w_sum.float().reshape(1),
                self._step_loop_gc_num.float().reshape(1),
                self._step_loop_gc_den.float().reshape(1),
            ]
            for sm in self._slot_modules:
                chunks.append(sm._step_k_step_sq_sum.float().reshape(-1))
                chunks.append(sm._step_k_step_cnt.float().reshape(1))
                chunks.append(sm._step_slot_step_sq_sum.float().reshape(-1))
                chunks.append(sm._step_slot_step_cnt.float().reshape(-1))
                chunks.append(sm._step_nonforced_cnt.float().reshape(1))
                chunks.append(sm._step_nonforced_hard.float().reshape(-1))
                chunks.append(sm._step_page_nonforced_cnt.float().reshape(1))
                chunks.append(sm._step_page_nonforced_hard.float().reshape(1))
                chunks.append(sm._step_page_tok_cnt.float().reshape(1))
                chunks.append(sm._step_fetch_cnt.float().reshape(1))
                chunks.append(sm._step_fetch_hard.float().reshape(1))
                chunks.append(sm._step_bw_slots_sum.float().reshape(1))
                chunks.append(sm._step_bw_tok_cnt.float().reshape(1))
            for m in self._moe_modules:
                chunks.append(m._step_counts.float().reshape(-1))
            for pkm in self._pkm_modules:
                chunks.append(pkm._step_k1_counts.float().reshape(-1))
                chunks.append(pkm._step_k2_counts.float().reshape(-1))
                chunks.append(pkm._step_slot_counts.float().reshape(-1))
                chunks.append(pkm._step_q_pre_sum.float().reshape(-1))
                chunks.append(pkm._step_q_pre_cnt.float().reshape(1))
                chunks.append(pkm._step_q_core_sum.float().reshape(-1))
                chunks.append(pkm._step_q_core_cnt.float().reshape(1))

            packed = torch.cat(chunks, dim=0)
            reduced = reduce_fn(packed)
            if reduced is None:
                reduced = packed
            off = 0

            def _take(dst: torch.Tensor, *, to_long: bool = False) -> None:
                nonlocal off
                n = dst.numel()
                sl = reduced[off:off + n].view_as(dst)
                dst.copy_(sl.round().to(torch.long) if to_long else sl.to(dtype=dst.dtype))
                off += n

            _take(self._step_loop_depth_sum)
            _take(self._step_loop_tok_cnt)
            _take(self._step_loop_h_sum)
            _take(self._step_loop_h_cnt)
            _take(self._step_loop_dh_sum)
            _take(self._step_loop_rel_sum)
            _take(self._step_loop_z0_sum)
            _take(self._step_loop_z0_sq_sum)
            _take(self._step_loop_z0_cnt)
            _take(self._step_loop_zr_sum)
            _take(self._step_loop_zr_sq_sum)
            _take(self._step_loop_zr_cnt)
            _take(self._step_loop_g_ce_sum)
            _take(self._step_loop_gc_w_sum)
            _take(self._step_loop_gc_num)
            _take(self._step_loop_gc_den)
            for sm in self._slot_modules:
                _take(sm._step_k_step_sq_sum)
                _take(sm._step_k_step_cnt)
                _take(sm._step_slot_step_sq_sum)
                _take(sm._step_slot_step_cnt)
                _take(sm._step_nonforced_cnt)
                _take(sm._step_nonforced_hard)
                _take(sm._step_page_nonforced_cnt)
                _take(sm._step_page_nonforced_hard)
                _take(sm._step_page_tok_cnt)
                _take(sm._step_fetch_cnt)
                _take(sm._step_fetch_hard)
                _take(sm._step_bw_slots_sum)
                _take(sm._step_bw_tok_cnt)
            for m in self._moe_modules:
                _take(m._step_counts, to_long=True)
            for pkm in self._pkm_modules:
                _take(pkm._step_k1_counts)
                _take(pkm._step_k2_counts)
                _take(pkm._step_slot_counts)
                _take(pkm._step_q_pre_sum)
                _take(pkm._step_q_pre_cnt)
                _take(pkm._step_q_core_sum)
                _take(pkm._step_q_core_cnt)

        # 2. 一阶无振荡控制器与因果 EMA 统一更新
        self.update_dual_lambdas(lr_mult=lr_m)

        # 3. MoE & DynPKM 本地确定性更新（各卡统计已融合归约一致，无需重复 all_reduce）
        for m in self._moe_modules:
            m.update_bias(reduce_fn=None)
        for pkm in self._pkm_modules:
            pkm.update_bias()

        _refresh_all_bf16_shadows_v4(self, dtype=self.compute_dtype)

    def refresh_bf16_shadows(self) -> None:
        _refresh_all_bf16_shadows_v4(self, dtype=self.compute_dtype)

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
        if return_final_conv_state:
            return res  # (out, eta, final_state, final_conv_state)
        if return_final_state:
            return res  # (out, eta, final_state)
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

    # ----- Waking Prelude 独立入口（供正常前向与 Phase 3 grad_checkpoint(WakingPrelude) 共用）-----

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
                    # 用 (batch_idx << 32) | frame_id 确保不同样本同 frame_id 严格隔离
                    fg_vis = (b_ids[vis_sel] * 1_000_000_007) + f_flat[vis_sel]
                else:
                    fg_vis = None
                hp_vis = None if h_pos is None else h_pos.reshape(-1)[vis_sel]
                wp_vis = None if w_pos is None else w_pos.reshape(-1)[vis_sel]
                vis_raw = self.vision_stem(
                    vision_patches,
                    h_pos=hp_vis,
                    w_pos=wp_vis,
                    frame_group_id=fg_vis,
                    grid_hw=vision_grid_hw,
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

        # Prelude: 3L KDA+ (L0 -> L1 -> DynPKM #1 -> L2 -> prelude_norm；2L 时自动兼容 L0 后挂 DynPKM #1)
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

        e_anchor = self.prelude_norm(x)
        return {
            "e_anchor": e_anchor,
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
        grad_enabled = torch.is_grad_enabled()
        in_train_grad = bool(self.training and grad_enabled)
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

        # L2 KV 仅在 Core 入口从统一 e_t 单次几何凝聚压槽！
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

        # Core R 轮原地 dW 累加器
        use_core_accum = bool(R_max > 1 and in_train_grad)
        core_moe_accums = [
            {"remaining": (0 if use_core_skip else R_max), "g": None, "u": None, "d": None} if use_core_accum else None
            for _ in self.core
        ]
        core_shared_accums = [
            {"remaining": (0 if use_core_skip else R_max), "g": None, "u": None, "d": None}
            if (use_core_accum and blk.moe.d_shared > 0)
            else None
            for blk in self.core
        ]
        core_kda_accums = [
            (
                {
                    "stk": {"remaining": (0 if use_core_skip else R_max), "dw_qkv": None, "dw_gate": None, "db_beta": None},
                    "w_a2": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "wg2": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "wo": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                }
                if (use_core_accum and blk.attn_kind == "kda_plus")
                else None
            )
            for blk in self.core
        ]
        core_slot_accums = [
            (
                {
                    "qgg": {"remaining": (0 if use_core_skip else R_max), "dw": None, "dbs": None},
                    "wo": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                    "q_raw": {"remaining": (0 if use_core_skip else R_max), "dw": None},
                }
                if (use_core_accum and blk.attn_kind == "slot_mha")
                else None
            )
            for blk in self.core
        ]
        core_pkm_accums = (
            {
                "q_proj": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                "v_gate": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
                "v_out": {"remaining": (0 if use_core_skip else R_max), "dw": None, "db": None},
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
                h_n = self.skip_norm(h_alive.detach())
                h_c = h_n.float() - self.loop_h_mean_ema
                proj_h = sqrt_d * F.linear(F.normalize(h_c, dim=-1, eps=1e-6), w_h_unit).squeeze(-1)

                if r == 0:
                    z_raw = proj_h
                    z_std = (z_raw - self.loop_z0_mean_ema) * z0_std_inv
                    s_raw = alpha_l * z_std
                    u_r = 4.0 * torch.tanh(s_raw / 4.0) + b_r0 + self.b_ctrl_loop + lb_tensor
                else:
                    used_loop_meta = True
                    dh_n = fused_soft_floor_norm_nvrtc(dh_alive.detach(), None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
                    dh_c = dh_n.float() - self.loop_dh_mean_ema
                    rms_h = h_alive.detach().float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                    rms_dh = dh_alive.detach().float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                    rel_dh = rms_dh / (rms_h + 1e-6)
                    log1p_rel = torch.log1p(rel_dh)
                    rel_c = log1p_rel - self.loop_rel_mean_ema
                    proj_dh = sqrt_d * F.linear(F.normalize(dh_c, dim=-1, eps=1e-6), w_dh_unit).squeeze(-1)
                    z_raw = proj_h + proj_dh + self.w_loop_meta[1] * rel_c
                    z_std = (z_raw - self.loop_zr_mean_ema) * zr_std_inv
                    s_raw = alpha_l * z_std
                    u_r = 4.0 * torch.tanh(s_raw / 4.0) + w_depth * float(r - 1) + self.b_ctrl_loop + lb_tensor

                p_r_bud = torch.sigmoid(u_r)

                ht_w = (1.0 / ((1.0 - eps_probe) ** r)) if (in_train_grad and eps_probe > 0.0) else 1.0
                if in_train_grad:
                    loop_budget_acc = loop_budget_acc + (eff_lam_l * (p_r_bud / T_comp) * alive_valid.float() * ht_w).sum()

                if in_train_grad and record_stats:
                    with torch.no_grad():
                        av_f = alive_valid.float()
                        av_cnt = av_f.sum()
                        self._step_loop_h_sum.add_((h_n.detach().float() * av_f.unsqueeze(-1)).sum(dim=(0, 1)))
                        self._step_loop_h_cnt.add_(av_cnt)
                        zr_det = z_raw.detach()
                        if r == 0:
                            self._step_loop_z0_sum.add_((zr_det * av_f).sum())
                            self._step_loop_z0_sq_sum.add_((zr_det.pow(2) * av_f).sum())
                            self._step_loop_z0_cnt.add_(av_cnt)
                        else:
                            self._step_loop_dh_sum.add_((dh_n.detach().float() * av_f.unsqueeze(-1)).sum(dim=(0, 1)))
                            self._step_loop_rel_sum.add_((log1p_rel.detach() * av_f).sum())
                            self._step_loop_zr_sum.add_((zr_det * av_f).sum())
                            self._step_loop_zr_sq_sum.add_((zr_det.pow(2) * av_f).sum())
                            self._step_loop_zr_cnt.add_(av_cnt)
                        gc_r = (p_r_bud.detach() * (1.0 - p_r_bud.detach()) * av_f * ht_w).sum() / T_comp
                        self._step_loop_gc_num.add_(gc_r)
                        self._step_loop_gc_w_sum.add_(float(b_scale) * gc_r / float(max(1, B * T)))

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
                    same_doc_real,
                    (run_orig_pos - prev_pos).clamp_min(1),
                    torch.ones_like(run_orig_pos),
                )
                dt_run = torch.where(
                    same_doc_real,
                    (t_phys_run - prev_tp).clamp_min(0.0),
                    torch.zeros_like(t_phys_run),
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
                    kda_init_args.append(s_i)
                    kda_init_args.append(dw_i)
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
            tie_items: list[nn.Module | nn.Parameter] = [
                *self.core,
                self.w_raw_mqa,
                self.k_raw_norm,
            ]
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
            for d_item in core_moe_accums:
                if d_item is not None:
                    d_item["remaining"] = steps_run
            for d_item in core_shared_accums:
                if d_item is not None:
                    d_item["remaining"] = steps_run
            for k_map in core_kda_accums:
                if k_map is not None:
                    for d_item in k_map.values():
                        d_item["remaining"] = steps_run
            for s_map in core_slot_accums:
                if s_map is not None:
                    for d_item in s_map.values():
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
                    idx,
                    targets=targets,
                    grad_scale=grad_scale,
                    modality_id=modality_id,
                    doc_id=doc_id,
                    reset_mask=reset_mask,
                    frame_id=frame_id,
                    t_phys=t_phys,
                    h_pos=h_pos,
                    w_pos=w_pos,
                    vision_patches=vision_patches,
                    vision_grid_hw=vision_grid_hw,
                    audio_mels=audio_mels,
                    audio_seg_id=audio_seg_id,
                    loop_steps=loop_steps,
                    last_token_only=last_token_only,
                    query_last_idx=query_last_idx,
                    raw_group_size=raw_group_size,
                    enable_slot_compression=enable_slot_compression,
                    enable_core_skip=enable_core_skip,
                    enable_raw_expand=enable_raw_expand,
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                    enable_adaptive_l2_pages=enable_adaptive_l2_pages,
                    enable_multimodal=enable_multimodal,
                    beta_compute=beta_compute,
                    beta_cold=beta_cold,
                    beta_storage=beta_storage,
                    beta_hot=beta_hot,
                    beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset,
                    record_stats=record_stats,
                    sleep_delta=None,
                    mm_batch=mm_batch,
                    kda_carry_state=kda_carry_state,
                    kda_carry_mask=kda_carry_mask,
                    return_kda_carry=return_kda_carry,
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
        grad_enabled = torch.is_grad_enabled()
        in_train_grad = bool(self.training and grad_enabled)
        modality_id_given = modality_id is not None

        use_slot_comp = self.cfg.enable_slot_compression if enable_slot_compression is None else bool(enable_slot_compression)
        use_core_skip = self.cfg.enable_core_skip if enable_core_skip is None else bool(enable_core_skip)
        use_raw_exp = self.cfg.enable_raw_expand if enable_raw_expand is None else bool(enable_raw_expand)
        use_l2_fetch = self.cfg.enable_l2_fetch_gate if enable_l2_fetch_gate is None else bool(enable_l2_fetch_gate)
        use_adaptive_l2 = self.cfg.enable_adaptive_l2_pages if enable_adaptive_l2_pages is None else bool(enable_adaptive_l2_pages)
        use_mm = self.cfg.enable_multimodal if enable_multimodal is None else bool(enable_multimodal)

        # 算力轴自校准 w_beta_loop + 全几何三轴有效阈值（显式 *_bias_offset 严格覆写 beta）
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

        # 1. Waking Prelude (VisionFrontendV4/AudioConvStem -> L0..L2 KDA+ with DynPKM #1 at pkm_pre_idx -> prelude_norm)
        pre = self.forward_waking_prelude(
            idx,
            modality_id=modality_id,
            doc_id=doc_id,
            reset_mask=reset_mask,
            frame_id=frame_id,
            t_phys=t_phys,
            h_pos=h_pos,
            w_pos=w_pos,
            vision_patches=vision_patches,
            vision_grid_hw=vision_grid_hw,
            audio_mels=audio_mels,
            audio_seg_id=audio_seg_id,
            enable_multimodal=use_mm,
            record_stats=record_stats,
            kda_carry_state=kda_carry_state,
            carry_bool=carry_bool,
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
            k_raw = None
            v_raw = None

        # 3. Core (L2 全几何 SlotMHA + VOI + MoE -> DynPKM #2 -> L3-L5 KDA+ + Core MoE) × R_t
        core_out = self._run_core(
            e_anchor, eta_l1,
            k_raw=k_raw, v_raw=v_raw,
            doc_id=doc_id, reset_mask=reset_mask, modality_id=modality_id,
            t_phys=t_phys, dt_full=dt_full,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
            use_adaptive_l2=use_adaptive_l2,
            raw_group_size=raw_group_size,
            R_max=R_max,
            beta_compute=beta_compute, beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            lb_tensor=lb_tensor,
            tau_cold_tensor=tau_cold_eff,
            tau_hot_tensor=tau_hot_eff,
            tau_bw_tensor=tau_bw_eff,
            b_scale=b_scale,
            record_stats=record_stats,
            kda_carry_state=kda_carry_state,
            carry_bool=carry_bool,
            collect_kda_carry=collect_kda_carry,
        )
        h_post_core = core_out["h_post_core"] + ddp_zero
        eta_l5_last = core_out["eta_l5_last"]
        token_depth = core_out["token_depth_policy"]
        token_depth_raw = core_out["token_depth_raw"]
        entered_real_0 = core_out["entered_real_0"]
        loop_budget_acc = core_out["loop_budget_acc"]
        H = self.cfg.n_head
        T_comp, T_cold, T_hot, T_bw = self._budget_targets()

        skip_mm = (modality_id != 0) & (~entered_real_0)

        # 4. Waking Coda: 全层纯读出 KDA+ + PC MoE（默认 1L 即 L7，零 SlotMHA，极简 skip_mm）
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
                    c_blk, xn_c,
                    reset_mask=reset_mask, dt_phys=dt_full,
                    q_zero_mask=(skip_mm if has_skip_mm else None),
                    initial_state=init_s_c, dwconv_state=init_dw_c,
                    return_final_state=True, return_final_conv_state=True,
                    record_stats=record_stats,
                )
                if st_c is not None and cst_c is not None:
                    coda_kda_carry[c_key] = {"S": st_c.detach(), "dwconv": cst_c.detach()}
            else:
                a_c, _ = self._run_kda(
                    c_blk, xn_c,
                    reset_mask=reset_mask, dt_phys=dt_full,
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

        # 5. 记录统计与全量生死探针（纯张量，零 .item() 同步；严格守卫防 Pareto beta!=1 覆盖基线探针）
        if record_stats or (not self.last_probes):
            with torch.no_grad():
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
                slot_rate_all = torch.stack([sm._last_hard_rate for sm in self._slot_modules]).mean()
                page_rate_all = torch.stack([sm._last_page_rate for sm in self._slot_modules]).mean()
                hot_pages_all = torch.stack([sm._last_hot_pages_per_tok for sm in self._slot_modules]).mean()
                avg_page_slots_all = torch.stack([sm._last_avg_page_slots for sm in self._slot_modules]).mean()
                fetch_rate_all = torch.stack([sm._last_fetch_rate for sm in self._slot_modules]).mean()
                bw_slots_all = torch.stack([sm._last_bw_slots_per_tok for sm in self._slot_modules]).mean()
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
                    "slot_rate": slot_rate_all,
                    "slot_hard_rate_l2": core_sm._last_hard_rate.clone(),
                    "slot_min_head_rate": head_rates.amin(),
                    "slot_max_head_rate": head_rates.amax(),
                    "slot_gate_tanh_saturation_frac": zero_f.clone(),
                    "slot_gate_ambiguous_frac": zero_f.clone(),
                    "page_rate": page_rate_all,
                    "page_rate_l2": core_sm._last_page_rate.clone(),
                    "hot_pages_per_tok": hot_pages_all,
                    "hot_pages_per_tok_l2": core_sm._last_hot_pages_per_tok.clone(),
                    "avg_page_slots": avg_page_slots_all,
                    "avg_page_slots_l2": core_sm._last_avg_page_slots.clone(),
                    "page_gate_tanh_saturation_frac": zero_f.clone(),
                    "fetch_rate": fetch_rate_all,
                    "fetch_rate_l2": core_sm._last_fetch_rate.clone(),
                    "bw_slots_per_tok": bw_slots_all,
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

        # 6. 输出头与损失（全网仅 LoopGate 带可微预算正则，记忆三层为纯几何/VOI 无参规则）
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
                    out_h.reshape(-1, d),
                    lm_weight,
                    targets.reshape(-1),
                    int(self.ce_chunk_size),
                    grad_scale,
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
                    out_h.reshape(-1, d),
                    lm_weight,
                    targets.reshape(-1),
                    chunk_size=self.ce_chunk_size,
                    ignore_index=-100,
                    grad_scale=grad_scale,
                    weight_bf16=wte_bf16,
                )
            if in_train_grad:
                budget_loss = out_h.new_zeros((), dtype=torch.float32)
                if use_core_skip:
                    budget_loss = budget_loss + loop_budget_acc / float(max(1, B * T))
                # (budget_loss - budget_loss.detach()) 仅作用于梯度，不扭曲上报的 CE 数值
                loss = ce_loss + b_scale * (budget_loss - budget_loss.detach())
            else:
                loss = ce_loss
            return (None, loss, self.last_kda_carry) if return_kda_carry else (None, loss)

        if query_last_idx is not None:
            b_idx = torch.arange(B, device=out_h.device)
            out_h = out_h[b_idx, query_last_idx].unsqueeze(1)
        elif last_token_only:
            out_h = out_h[:, -1:, :]
        if self.cfg.tie_embeddings:
            wte_c = (
                wte_cached
                if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                else self.wte.weight.to(dtype=out_h.dtype)
            )
            logits = F.linear(out_h, wte_c)
        else:
            logits = self.lm_head(out_h)
        return (logits, None, self.last_kda_carry) if return_kda_carry else (logits, None)

    # ----- Phase 3A：6 功能组全网睡眠教师与零 OOM 隐态 JVP 元训练（委托 src/sleep_v4.py） -----

    def zero_sleep_delta(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        """构造全零 6 功能组全网睡眠增量字典 `sleep_delta`（仅含 >=2D 矩阵，不含 1D 标量与 STE 门控）。"""
        from .sleep_v4 import zero_sleep_delta as _zero_sd
        return _zero_sd(self, device=device, dtype=dtype)

    def apply_sleep_delta(
        self,
        sleep_delta: dict[str, torch.Tensor] | None,
        *,
        scale: float = 1.0,
    ):
        """原位可逆施加 `phi_0 + scale * sleep_delta` 的上下文管理器（零整网备份拷贝）。"""
        from .sleep_v4 import apply_sleep_delta_inplace as _apply_sd
        return _apply_sd(self, sleep_delta, scale=scale)

    @torch.no_grad()
    def merge_sleep_delta_(
        self,
        sleep_delta: dict[str, torch.Tensor] | None,
        *,
        scale: float = 1.0,
    ) -> None:
        """部署态睡醒后将全网睡眠增量原位合并进权重并刷新 BF16 影子（清醒期零额外推理开销）。"""
        from .sleep_v4 import merge_sleep_delta_into_weights_ as _merge_sd
        _merge_sd(self, sleep_delta, scale=scale)

    def sleep_consolidate_step(
        self,
        x1: torch.Tensor,
        y1: torch.Tensor,
        sleep_delta: dict[str, torch.Tensor] | None = None,
        *,
        x_anchor: torch.Tensor | None = None,
        beta_sleep: float | None = None,
        max_sleep_steps: int | None = None,
        n_inner_steps: int = 1,
        anchor_weight: float | None = None,
        ce_chunk: int | None = None,
        record_jvp_masks: bool = False,
        x1_full_for_teacher: torch.Tensor | None = None,
        delta_dtype: torch.dtype | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """零 OOM 6 功能组全网睡眠巩固一步（分块 C=512 解析 Softmax + 锚定 KL + 路由加权命中质量）。"""
        from .sleep_v4 import sleep_consolidate_step as _consolidate
        return _consolidate(
            self, x1, y1, sleep_delta,
            x_anchor=x_anchor,
            beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps,
            n_inner_steps=n_inner_steps,
            anchor_weight=anchor_weight,
            ce_chunk=ce_chunk,
            record_jvp_masks=record_jvp_masks,
            x1_full_for_teacher=x1_full_for_teacher,
            delta_dtype=delta_dtype,
        )

    def sleep_meta_backward(
        self,
        x1: torch.Tensor,
        y1: torch.Tensor,
        u_map: dict[str, torch.Tensor],
        cache: dict[str, Any],
        *,
        beta_sleep: float | None = None,
        max_sleep_steps: int | None = None,
        jvp_eps: float | None = None,
        include_sleep_budget: bool = True,
        budget_grad_scale: float = 1.0,
    ) -> dict[str, Any]:
        """零 OOM 冻结掩码隐态 Clairaut-Swap JVP 元反向（精确写入睡眠双翼与 5 头 + 可选睡眠预算损失）。"""
        from .sleep_v4 import sleep_meta_backward as _meta_bwd
        return _meta_bwd(
            self, x1, y1, u_map, cache,
            beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps,
            jvp_eps=jvp_eps,
            include_sleep_budget=include_sleep_budget,
            budget_grad_scale=budget_grad_scale,
        )

    def phase3_meta_sleep_step(
        self,
        x1: torch.Tensor,
        y1: torch.Tensor,
        x2: torch.Tensor,
        y2: torch.Tensor,
        *,
        sleep_delta: dict[str, torch.Tensor] | None = None,
        x_anchor: torch.Tensor | None = None,
        x_old: torch.Tensor | None = None,
        y_old: torch.Tensor | None = None,
        old_weight: float = 0.8,
        backward_seg1: bool = True,
        backward_seg2_waking: bool = True,
        grad_scale: float | None = None,
        beta_sleep: float | None = None,
        max_sleep_steps: int | None = None,
        n_inner_steps: int = 1,
        anchor_weight: float | None = None,
        ce_chunk: int | None = None,
        jvp_eps: float | None = None,
        include_sleep_budget: bool = True,
        record_stats_seg1: bool = True,
        record_stats_seg2: bool = False,
        x1_full_for_teacher: torch.Tensor | None = None,
        **fwd_kwargs: Any,
    ) -> dict[str, Any]:
        """Phase 3A 零 OOM 全网睡眠端到端元训练一步（不清空、不破坏梯度累积与 DDP 梯度）。"""
        from .sleep_v4 import phase3_meta_sleep_step as _p3_step
        return _p3_step(
            self, x1, y1, x2, y2,
            sleep_delta=sleep_delta,
            x_anchor=x_anchor,
            x_old=x_old,
            y_old=y_old,
            old_weight=old_weight,
            backward_seg1=backward_seg1,
            backward_seg2_waking=backward_seg2_waking,
            grad_scale=grad_scale,
            beta_sleep=beta_sleep,
            max_sleep_steps=max_sleep_steps,
            n_inner_steps=n_inner_steps,
            anchor_weight=anchor_weight,
            ce_chunk=ce_chunk,
            jvp_eps=jvp_eps,
            include_sleep_budget=include_sleep_budget,
            record_stats_seg1=record_stats_seg1,
            record_stats_seg2=record_stats_seg2,
            x1_full_for_teacher=x1_full_for_teacher,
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
                    idx,
                    doc_id=doc_id,
                    modality_id=modality_id,
                    t_phys=t_phys,
                    loop_steps=loop_steps,
                    beta_compute=beta_compute,
                    beta_cold=beta_cold,
                    beta_storage=beta_storage,
                    beta_hot=beta_hot,
                    beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset,
                    enable_slot_compression=enable_slot_compression,
                    enable_core_skip=enable_core_skip,
                    enable_raw_expand=enable_raw_expand,
                    enable_l2_fetch_gate=enable_l2_fetch_gate,
                    enable_adaptive_l2_pages=enable_adaptive_l2_pages,
                    sleep_delta=None,
                )
        B, T = idx.shape
        dev = idx.device
        d = self.cfg.n_embd
        H = self.cfg.n_head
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
            eff_beta_cold=eff_beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )
        tau_hot_f = float(tau_hot_t.item())

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )

        n_pre = len(self.prelude)
        n_coda = len(self.coda)
        n_core_kda = len(self.core) - 1
        n_slot = len(self._slot_modules)
        state = LoopOmniV4State.empty(self.cfg, B, device=dev, dtype=self.compute_dtype, n_slot=n_slot)
        for pyr in state.pyramid:
            pyr.adaptive_pages = bool(use_l2_fetch and use_adaptive_l2)
        if R_max > state.r_max:
            # 动态扩展 r_max 状态槽以支持任意显式 loop_steps
            for _ in range(R_max - state.r_max):
                for _k in range(n_core_kda):
                    state.kda_states.append(torch.zeros((B, H, self.cfg.head_dim, self.cfg.head_dim), dtype=torch.float32, device=dev))
                    state.dwconv_buf.append(torch.zeros((B, 3 * d, 3), dtype=self.compute_dtype, device=dev))
                state.last_active_pos.append(torch.full((B,), -1, dtype=torch.int64, device=dev))
                state.last_active_t_phys.append(torch.zeros((B,), dtype=torch.float32, device=dev))
                state.last_active_doc_id.append(torch.full((B,), -1, dtype=torch.int32, device=dev))
            state.r_max = R_max

        if T == 0:
            return torch.empty((B, 0, self.cfg.vocab_size), dtype=self.compute_dtype, device=dev), state

        # 1. Prelude + 捕获全部 Prelude KDA+ & DWConv 状态（索引 0..n_pre-1）
        pre = self.forward_waking_prelude(
            idx,
            modality_id=modality_id,
            doc_id=doc_id,
            t_phys=t_phys,
            enable_multimodal=False,
            record_stats=False,
            capture_kda_states=True,
        )
        e_anchor = pre["e_anchor"]
        eta_l1 = pre["eta_l1"]
        doc_id = pre["doc_id"]
        reset_mask = pre["reset_mask"]
        modality_id = pre["modality_id"]
        t_phys = pre["t_phys"]
        dt_full = pre["dt_full"]

        for pi, (st_p, cst_p) in enumerate(pre["kda_pre_states"][:n_pre]):
            if st_p is not None:
                state.kda_states[pi].copy_(st_p)
            if cst_p is not None:
                state.dwconv_buf[pi].copy_(cst_p)

        # 2. L0 共享原文池
        if use_raw_exp:
            raw_kv = _run_bf16_linear(self.w_raw_mqa, e_anchor)
            d_half = self.cfg.d_raw // 2
            k_raw = self.k_raw_norm(raw_kv[..., :d_half])
            v_raw = raw_kv[..., d_half:]
            state.k_raw_pool = k_raw.clone()
            state.v_raw_pool = v_raw.clone()
        else:
            k_raw = None
            v_raw = None
        state.doc_id_pool = doc_id.clone()

        # 3. Core + 捕获每圈 Core KDA+ & DWConv 态和 last_active 指针（索引 n_pre+n_coda + n_core_kda*r + j）
        cap_dict: dict[str, Any] = {
            "kda_core": [[(None, None) for _ in range(n_core_kda)] for _ in range(R_max)],
            "last_active_pos": [torch.full((B,), -1, dtype=torch.int64, device=dev) for _ in range(R_max)],
            "last_active_t_phys": [torch.zeros((B,), dtype=torch.float32, device=dev) for _ in range(R_max)],
            "last_active_doc_id": [torch.full((B,), -1, dtype=torch.int32, device=dev) for _ in range(R_max)],
        }
        core_out = self._run_core(
            e_anchor, eta_l1,
            k_raw=k_raw, v_raw=v_raw,
            doc_id=doc_id, reset_mask=reset_mask, modality_id=modality_id,
            t_phys=t_phys, dt_full=dt_full,
            use_slot_comp=use_slot_comp, use_core_skip=use_core_skip,
            use_raw_exp=use_raw_exp, use_l2_fetch=use_l2_fetch,
            use_adaptive_l2=use_adaptive_l2,
            raw_group_size=self.raw_group_size,
            R_max=R_max,
            beta_compute=beta_compute, beta_cold=eff_beta_cold, beta_hot=beta_hot, beta_bw=beta_bw,
            lb_tensor=lb_t,
            tau_cold_tensor=tau_cold_t,
            tau_hot_tensor=tau_hot_t,
            tau_bw_tensor=tau_bw_t,
            record_stats=False,
            capture_state_dict=cap_dict,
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

        # 灌入唯一 Core SlotMHA 增量几何凝聚金字塔 state.pyramid[0]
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

        # 4. Coda: 纯读出 KDA+（索引 n_pre..n_pre+n_coda-1，支持极简 skip_mm）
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
                    hc_out = self._run_moe(
                        c_blk, hc_act, delta_h_feat=None, record_stats=False, valid_mask=act_valid
                    )
                    delta_c = (hc_out - hc_act) * act_valid.unsqueeze(-1).to(dtype=h_coda.dtype)
                    h_coda = h_coda.scatter_add(1, oa_d, delta_c)
            else:
                h_coda = fused_residual_anchor_rmsnorm(h_coda, a_c, pa_c.weight, eps=pa_c.eps, init_scale=pa_c.init_scale)
                h_coda = self._run_moe(c_blk, h_coda, delta_h_feat=None, record_stats=False)
        out_h = self.norm_f(h_coda)

        # 更新全局位置与文档起始位置
        state.pos.fill_(T)
        state.last_doc_id.copy_(doc_id[:, -1])
        state.last_t_phys.copy_(t_phys[:, -1])
        for bi in range(B):
            cur_d = int(doc_id[bi, -1].item())
            same_end = (doc_id[bi] == cur_d).nonzero(as_tuple=False)
            state.doc_start_pos[bi] = int(same_end[0].item()) if same_end.numel() > 0 else (T - 1)

        wte_cached = getattr(self, "_eval_wte_cache", None)
        if self.cfg.tie_embeddings:
            wte_c = (
                wte_cached
                if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                else self.wte.weight.to(dtype=out_h.dtype)
            )
            logits = F.linear(out_h, wte_c)
        else:
            logits = self.lm_head(out_h)
        return logits, state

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
        n_pre = len(self.prelude)
        n_coda = len(self.coda)
        n_core_kda = len(self.core) - 1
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
            eff_beta_cold=eff_beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
        )
        tau_cold_f = float(tau_cold_t.item())
        tau_hot_f = float(tau_hot_t.item())
        tau_bw_f = float(tau_bw_t.item())

        R_max = (
            (int(self.cfg.loop_max_steps) if loop_steps is None else int(loop_steps))
            if use_core_skip
            else (self.cfg.loop_steps if loop_steps is None else int(loop_steps))
        )
        if R_max < 1:
            raise ValueError(f"loop_steps 必须 >= 1，得到 {R_max}")
        if R_max > state.r_max:
            # 动态扩展 r_max 状态槽以支持任意显式 loop_steps（对齐 prefill，防止 IndexError）
            H = self.cfg.n_head
            dw_dt = state.dwconv_buf[0].dtype if state.dwconv_buf else self.compute_dtype
            for _ in range(R_max - state.r_max):
                for _k in range(n_core_kda):
                    state.kda_states.append(
                        torch.zeros((B, H, self.cfg.head_dim, self.cfg.head_dim), dtype=torch.float32, device=dev)
                    )
                    state.dwconv_buf.append(torch.zeros((B, 3 * d, 3), dtype=dw_dt, device=dev))
                state.last_active_pos.append(torch.full((B,), -1, dtype=torch.int64, device=dev))
                state.last_active_t_phys.append(torch.zeros((B,), dtype=torch.float32, device=dev))
                state.last_active_doc_id.append(torch.full((B,), -1, dtype=torch.int32, device=dev))
            state.r_max = R_max

        pos_cur = state.pos.clone()  # [B] int64
        has_prev = (pos_cur > 0)
        if doc_id is None:
            is_bos = (
                (next_tok[:, 0] == self.cfg.bos_id)
                if self.cfg.bos_id is not None
                else torch.zeros((B,), dtype=torch.bool, device=dev)
            )
            doc_cur = torch.where(
                has_prev,
                state.last_doc_id + is_bos.to(torch.int32),
                is_bos.to(torch.int32),
            )
        else:
            doc_cur = doc_id.reshape(B).to(device=dev, dtype=torch.int32)
        doc_step = doc_cur.unsqueeze(1)  # [B, 1]
        if modality_id is None:
            mod_step = torch.zeros((B, 1), dtype=torch.int32, device=dev)
        else:
            mod_step = modality_id.reshape(B, 1).to(device=dev, dtype=torch.int32)

        is_new_doc = (~has_prev) | (doc_cur != state.last_doc_id)
        reset_step = is_new_doc.unsqueeze(1)
        state.doc_start_pos.copy_(torch.where(is_new_doc, pos_cur, state.doc_start_pos))

        if t_phys is None:
            tp_cur = torch.zeros((B,), dtype=torch.float32, device=dev)
        else:
            tp_cur = t_phys.reshape(B).to(device=dev, dtype=torch.float32)
        dt_step = torch.where(is_new_doc, torch.zeros_like(tp_cur), (tp_cur - state.last_t_phys).clamp_min(0.0)).unsqueeze(1)

        # 1. Prelude: TextNorm -> n_pre 层 KDA+ (DynPKM #1 挂在 pkm_pre_idx) -> prelude_norm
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
                initial_state=state.kda_states[pi],
                dwconv_state=state.dwconv_buf[pi],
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

        # 3. Core: 唯一 SlotMHA 单次几何压槽入 pyramid[0] -> 逐圈拆分 r=0/r>=1 因果 EMA 球面 LoopGate(r=0..R_max-1)
        core_slot_blk = self.core[0]
        assert isinstance(core_slot_blk.attn, SlotPyramidAttentionV4)
        l5_idx = len(self.core) - 1
        core_slot_blk.attn.ingest_step(
            state.pyramid[0], core_slot_blk.pre_attn_norm(e_t), eta_l1, doc_step, mod_step, pos_cur,
            enable_slot_compression=use_slot_comp,
            tau_cold=tau_cold_f,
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
                h_n = self.skip_norm(h_cur)
                h_c = h_n.float() - self.loop_h_mean_ema
                proj_h = sqrt_d * F.linear(F.normalize(h_c, dim=-1, eps=1e-6), w_h_unit).squeeze(-1)
                if r == 0:
                    z_raw = proj_h
                    z_std = (z_raw - self.loop_z0_mean_ema) * z0_std_inv
                    s_raw = alpha_l * z_std
                    u_r = 4.0 * torch.tanh(s_raw / 4.0) + b_r0 + self.b_ctrl_loop + lb_f
                else:
                    dh_n = fused_soft_floor_norm_nvrtc(dh_cur, None, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=h_n.dtype)
                    dh_c = dh_n.float() - self.loop_dh_mean_ema
                    rms_h = h_cur.float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                    rms_dh = dh_cur.float().pow(2).mean(dim=-1).add(1e-12).sqrt()
                    rel_dh = rms_dh / (rms_h + 1e-6)
                    log1p_rel = torch.log1p(rel_dh)
                    rel_c = log1p_rel - self.loop_rel_mean_ema
                    proj_dh = sqrt_d * F.linear(F.normalize(dh_c, dim=-1, eps=1e-6), w_dh_unit).squeeze(-1)
                    z_raw = proj_h + proj_dh + self.w_loop_meta[1] * rel_c
                    z_std = (z_raw - self.loop_zr_mean_ema) * zr_std_inv
                    s_raw = alpha_l * z_std
                    u_r = 4.0 * torch.tanh(s_raw / 4.0) + w_depth * float(r - 1) + self.b_ctrl_loop + lb_f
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
                enable_raw_expand=use_raw_exp,
                enable_l2_fetch_gate=use_l2_fetch,
                tau_bw=tau_bw_f,
            )
            pa2 = core_slot_blk.post_attn_norm
            z = fused_residual_anchor_rmsnorm(z, a2, pa2.weight, eps=pa2.eps, init_scale=pa2.init_scale)
            z = self._run_moe(core_slot_blk, z, delta_h_feat=dh_feat, record_stats=False)
            if self.dyn_pkm is not None:
                dz_p = fused_soft_floor_norm_nvrtc(z, h_cur, floor=_DELTA_H_SOFT_FLOOR_SQ).to(dtype=z.dtype)
                z = self._run_dynpkm(z, delta_h_feat=dz_p, stage="core", record_stats=False)

            # Core KDA+ 按圈 r 的精确 last_active 间隔与跨文档重置更新（仅更新 want=True 样本！）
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
                    initial_state=state.kda_states[slot_idx],
                    dwconv_state=state.dwconv_buf[slot_idx],
                    return_final_state=True, return_final_conv_state=True,
                    allow_ckpt=False, record_stats=False,
                )
                state.kda_states[slot_idx].copy_(torch.where(w_b4, st_k, state.kda_states[slot_idx]))
                state.dwconv_buf[slot_idx].copy_(torch.where(w_b3, cst_k, state.dwconv_buf[slot_idx]))
                pak = blk.post_attn_norm
                z = fused_residual_anchor_rmsnorm(z, a_k, pak.weight, eps=pak.eps, init_scale=pak.init_scale)
                z = self._run_moe(
                    blk, z,
                    delta_h_feat=dh_feat,
                    record_stats=False,
                )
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

        h_coda = h_cur

        # 4. Coda: 纯读出 KDA+ + PC MoE（默认 1L，极简 skip_mm 与整段前向精确等价）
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
                initial_state=state.kda_states[c_slot_idx],
                dwconv_state=state.dwconv_buf[c_slot_idx],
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

        if self.cfg.tie_embeddings:
            wte_c = (
                wte_cached
                if (wte_cached is not None and wte_cached.dtype == out_h.dtype)
                else self.wte.weight.to(dtype=out_h.dtype)
            )
            logits = F.linear(out_h, wte_c)
        else:
            logits = self.lm_head(out_h)
        return logits, state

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
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        if max_new_tokens <= 0:
            return

        with self.apply_sleep_delta(sleep_delta, scale=1.0), self.eval_bf16_cache():
            if use_streaming:
                logits_pre, state = self.prefill(
                    idx[:, -self.cfg.sequence_len:],
                    loop_steps=loop_steps,
                    beta_compute=beta_compute,
                    beta_cold=beta_cold,
                    beta_storage=beta_storage,
                    beta_hot=beta_hot,
                    beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset,
                )
                logits = logits_pre[:, -1, :].float()
                for step_i in range(max_new_tokens):
                    if step_i > 0:
                        logits_step, state = self.step_decode(
                            next_id, state,
                            loop_steps=loop_steps,
                            beta_compute=beta_compute,
                            beta_cold=beta_cold,
                            beta_storage=beta_storage,
                            beta_hot=beta_hot,
                            beta_bw=beta_bw,
                            loop_bias_offset=loop_bias_offset,
                            slot_bias_offset=slot_bias_offset,
                            page_bias_offset=page_bias_offset,
                            bw_bias_offset=bw_bias_offset,
                        )
                        logits = logits_step[:, -1, :].float()
                    if repetition_penalty != 1.0:
                        _apply_repetition_penalty(logits[0], idx[0], repetition_penalty)
                    if no_repeat_ngram_size > 0:
                        _ban_repeat_ngrams(idx[0], logits[0], no_repeat_ngram_size)
                    logits = logits / max(temperature, 1e-6)
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = float("-inf")
                    probs = F.softmax(logits, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                    idx = torch.cat([idx, next_id], dim=1)
                    yield int(next_id.item())
                return

            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.cfg.sequence_len:]
                logits, _ = self(
                    idx_cond,
                    loop_steps=loop_steps,
                    last_token_only=last_token_only,
                    beta_compute=beta_compute,
                    beta_cold=beta_cold,
                    beta_storage=beta_storage,
                    beta_hot=beta_hot,
                    beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset,
                    record_stats=False,
                )
                assert logits is not None
                logits = logits[:, -1, :].float()
                if repetition_penalty != 1.0:
                    _apply_repetition_penalty(logits[0], idx_cond[0], repetition_penalty)
                if no_repeat_ngram_size > 0:
                    _ban_repeat_ngrams(idx_cond[0], logits[0], no_repeat_ngram_size)
                logits = logits / max(temperature, 1e-6)
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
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
            idx, max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            loop_steps=loop_steps,
            last_token_only=last_token_only,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_storage=beta_storage,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            loop_bias_offset=loop_bias_offset,
            slot_bias_offset=slot_bias_offset,
            page_bias_offset=page_bias_offset,
            bw_bias_offset=bw_bias_offset,
            use_streaming=use_streaming,
            sleep_delta=sleep_delta,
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
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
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
                    pad_add = torch.full((B, 1), pad_id, dtype=torch.long, device=dev)
                    doc_add = torch.ones((B, 1), dtype=torch.int32, device=dev)
                    buf = torch.cat([buf, pad_add], dim=1)
                    doc_buf = torch.cat([doc_buf, doc_add], dim=1)
                idx_cond = buf[:, :win_len]
                doc_cond = doc_buf[:, :win_len]
                q_last = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=dev)

                logits, _ = self(
                    idx_cond,
                    doc_id=doc_cond,
                    loop_steps=loop_steps,
                    query_last_idx=q_last,
                    beta_compute=beta_compute,
                    beta_cold=beta_cold,
                    beta_storage=beta_storage,
                    beta_hot=beta_hot,
                    beta_bw=beta_bw,
                    loop_bias_offset=loop_bias_offset,
                    slot_bias_offset=slot_bias_offset,
                    page_bias_offset=page_bias_offset,
                    bw_bias_offset=bw_bias_offset,
                    record_stats=False,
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
