# -*- coding: utf-8 -*-
"""Stage 2 · WP-2B 统一评测探针与推理基准库全量单测。

严格使用轻量自包含玩具模型（零导入 ``src.loop_omni_v4``），全覆盖：
1. ``probes/__init__.py``（PEP 562 零 ``torch`` 惰性导入、`PROBE_REGISTRY`、`run_probe_suite` 与 ``call_with_supported_kwargs``）；
2. ``probes/val_bpb.py``（``evaluate_bpb`` / ``evaluate_bpb_split`` ``full/body`` 掩码恒等 / ``evaluate_mm_bpb`` / ``evaluate_rare_val_bpb`` / ``sample_and_save``）与 ``src/evaluate.py`` 同对象 shim；
3. ``probes/copy_niah.py``（``copy_real32/gap24/gap120`` 严格 4 相位均衡；3-shot ``2-hop NIAH`` 全锚点间距 ``> 64`` 与 ``R=1→4`` 深度增益；``1-hop NIAH``）；
4. ``probes/longbook.py``（``evaluate_singlepass_long_books`` 分桶 bpb + ``evaluate_longbook_carry`` reset vs carry 增益）；
5. ``probes/memory_l2.py``（``evaluate_l2_diagnostics`` GaussMax/AABB + ``evaluate_kda_profile`` 半衰期分位数）；
6. ``probes/pareto_and_mm.py``（``pareto_beta_hot_bounds`` / ``evaluate_pareto_4d_sweep`` / ``evaluate_mm_r0_probe`` 含 v5 动态 K·M 与 ``va_to_text_boundary_active_rate`` / ``evaluate_raw_and_vis_checks``）；
7. ``probes/health.py``（``HealthVerdict`` / ``HealthAbortError`` / v2·v3·v4·v5 自适应判定 / DDP token 加权归约）；
8. ``probes/b1_bench.py``（纯 CPU + 可选 CUDA ``benchmark_batch1_streaming``、活跃权重读 ``MB/tok`` 与 ``idle_speed_bench``）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loop_omni.data.long_books import SLEEP_BOOK_INDEX_DTYPE, SLEEP_BOOKS_FORMAT
from src.loop_omni.engine.dist import DistContext
from src.loop_omni.probes import (
    PROBE_REGISTRY,
    ProbeSpec,
    get_probe,
    list_probes,
    register_probe,
    run_probe_suite,
    unregister_probe,
)
from src.loop_omni.probes.b1_bench import (
    benchmark_batch1_streaming,
    estimate_active_weight_bytes_per_tok,
    idle_speed_bench,
)
from src.loop_omni.probes.copy_niah import (
    build_niah_2hop_dataset,
    evaluate_copy_probe,
    evaluate_niah_1hop,
    evaluate_niah_2hop,
)
from src.loop_omni.probes.health import (
    HealthAbortError,
    HealthVerdict,
    evaluate_adaptive_health_probe,
    evaluate_health_probe,
    evaluate_v3_health_probe,
    evaluate_v4_health_probe,
    extract_probes_ddp,
    format_v4_probe_summary,
    preserve_model_probes,
)
from src.loop_omni.probes.longbook import (
    evaluate_longbook_carry,
    evaluate_singlepass_long_books,
)
from src.loop_omni.probes.memory_l2 import (
    evaluate_kda_profile,
    evaluate_l2_diagnostics,
)
from src.loop_omni.probes.pareto_and_mm import (
    PARETO_BETA_HOT_MIN,
    _pareto_beta_hot_bounds,
    evaluate_mm_r0_probe,
    evaluate_pareto_4d_sweep,
    evaluate_raw_and_vis_checks,
    pareto_beta_hot_bounds,
)
from src.loop_omni.probes.val_bpb import (
    evaluate_bpb,
    evaluate_bpb_split,
    evaluate_mm_bpb,
    evaluate_rare_val_bpb,
    sample_and_save,
)
from src.loop_omni.spec import ModelSpec


# ---------------------------------------------------------------------------
# 轻量自包含玩具模型（零依赖 src.loop_omni_v4）
# ---------------------------------------------------------------------------

class _ToyFixedLogitsModel(nn.Module):
    """按位置返回预置 logits 的确定性玩具模型（支持可选 fused CE 模式）。"""

    def __init__(self, logits: torch.Tensor, *, fused_ce: bool = False) -> None:
        super().__init__()
        self.register_buffer("_logits", logits.clone())
        self.ce_chunk_size = 64 if fused_ce else None

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, loop_steps: int | None = None):
        _ = loop_steps
        B, T = idx.shape
        # 用每行第 0 个 token 作为行索引（支持逐行前向与整批 fused_ce 精确匹配同一行 logits）
        row_ids = idx[:, 0].clamp(0, int(self._logits.size(0)) - 1)
        lg = self._logits[row_ids, :T].to(device=idx.device)
        if targets is not None and self.ce_chunk_size is not None:
            loss = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), targets.reshape(-1), ignore_index=-100)
            return None, loss
        return lg, None


class _ToyCopyOracleModel(nn.Module):
    """精确复现前文 4-gram 后续词的玩具诱导头模型（验证 Copy 探针无 bug）。"""

    def __init__(self, vocab_size: int = 128) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, idx: torch.Tensor, reset_mask=None, doc_id=None, record_stats: bool = False):
        _ = (reset_mask, doc_id, record_stats)
        B, T = idx.shape
        logits = torch.zeros((B, T, self.vocab_size), dtype=torch.float32, device=idx.device)
        seq_cpu = idx.detach().cpu().tolist()
        for b in range(B):
            row = seq_cpu[b]
            seen_next: dict[tuple[int, int, int, int], int] = {}
            for t in range(3, T - 1):
                key = (row[t - 3], row[t - 2], row[t - 1], row[t])
                if key in seen_next:
                    logits[b, t, seen_next[key]] = 12.0
                else:
                    seen_next[key] = row[t + 1]
        return logits, None


class _ToyDepthAware2HopModel(nn.Module):
    """模拟循环深度对 2-hop NIAH 的推理增益：R=1 仅解决 1-hop，R>=4 解决 2-hop (A->B->C)。"""

    def __init__(self, vocab_size: int = 128) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, idx: torch.Tensor, *, loop_steps: int | None = None, reset_mask=None, doc_id=None, record_stats: bool = False):
        _ = (reset_mask, doc_id, record_stats)
        eff_r = 2 if loop_steps is None else int(loop_steps)
        B, T = idx.shape
        logits = torch.zeros((B, T, self.vocab_size), dtype=torch.float32, device=idx.device)
        sep_pair, sep_arrow, sep_query = 4, 5, 6
        rows = idx.detach().cpu().tolist()

        for b in range(B):
            seq = rows[b]
            mapping: dict[int, int] = {}
            for t in range(T - 4):
                if seq[t] == sep_pair and seq[t + 2] == sep_arrow and seq[t + 4] == sep_pair:
                    mapping[seq[t + 1]] = seq[t + 3]
            for t in range(2, T):
                if seq[t - 2] == sep_query and seq[t] == sep_arrow:
                    a = seq[t - 1]
                    b_ent = mapping.get(a)
                    if b_ent is None:
                        continue
                    c_ent = mapping.get(b_ent)
                    if c_ent is None:
                        # 1-hop query: R >= 1 即可命中 B
                        logits[b, t, b_ent] = 10.0
                    else:
                        # 2-hop query: 随深度 R 从 1 -> 2 -> 4 提升目标 C 的置信度
                        if eff_r >= 4:
                            logits[b, t, c_ent] = 10.0
                        elif eff_r >= 2:
                            logits[b, t, c_ent] = 3.0
                        else:
                            # R=1 仅停在第一跳 B，无法准确输出 C
                            logits[b, t, b_ent] = 2.0
        return logits, None


class _ToyLongBookCarryModel(nn.Module):
    """支持 norm_f hook + kda_carry_state 的轻量长书玩具模型。"""

    def __init__(self, vocab_size: int = 64, d_model: int = 16) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(vocab_size=vocab_size, tie_embeddings=True)
        self.wte = nn.Embedding(vocab_size, d_model)
        self.norm_f = nn.LayerNorm(d_model)
        self.last_probes: dict[str, torch.Tensor] = {}
        self.last_kda_carry: dict[str, Any] | None = None

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        reset_mask: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        record_stats: bool = False,
        last_token_only: bool = False,
        kda_carry_state: dict[str, Any] | None = None,
        kda_carry_mask: torch.Tensor | None = None,
        return_kda_carry: bool = False,
    ):
        _ = (reset_mask, doc_id)
        B, T = idx.shape
        h = self.norm_f(self.wte(idx))
        if record_stats:
            self.last_probes = {
                "depth_mean": torch.tensor(2.5, device=idx.device),
                "slot_rate": torch.tensor(0.15, device=idx.device),
                "page_rate": torch.tensor(0.06, device=idx.device),
                "fetch_rate": torch.tensor(0.20, device=idx.device),
            }
        # 若携带跨段 carry，对每本长书内的高频目标 token 给明确置信度加成（验证 carry_gain > 0）
        has_carry = (
            kda_carry_state is not None
            and isinstance(kda_carry_state, dict)
            and "fav_tok" in kda_carry_state
            and (kda_carry_mask is None or bool(kda_carry_mask.any().item()))
        )
        if last_token_only:
            logits = 0.05 * F.linear(h[:, -1:, :], self.wte.weight)
        else:
            logits = 0.05 * F.linear(h, self.wte.weight)
            if has_carry:
                fav = int(kda_carry_state["fav_tok"])
                logits = logits.clone()
                logits[:, :, fav] += 3.0

        # 记录本段出现最多的 token 作为下一段 carry 状态
        vals, cnts = idx[0].unique(return_counts=True)
        top_tok = int(vals[cnts.argmax()].item())
        next_carry = {"fav_tok": top_tok}
        self.last_kda_carry = next_carry

        loss = None
        if targets is not None and not last_token_only:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        if return_kda_carry:
            return logits, loss, next_carry
        return logits, loss


class _ToyKdaLayer(nn.Module):
    """对齐 Kimi Linear KDA 参数命名的轻量玩具层。"""

    def __init__(self, n_head: int = 4, head_dim: int = 16) -> None:
        super().__init__()
        self.a_log = nn.Parameter(torch.linspace(0.0, math.log(16.0), n_head, dtype=torch.float32))
        dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), head_dim, dtype=torch.float32))
        inv_sp = dt + torch.log(-torch.expm1(-dt))
        self.a_bias = nn.Parameter(inv_sp.repeat(n_head))
        self.w_beta = nn.Linear(n_head * head_dim, n_head, bias=True)
        nn.init.zeros_(self.w_beta.bias)
        self.register_buffer("_last_beta_e_max", torch.tensor(0.95))
        self.register_buffer("_last_beta_e_gt1_frac", torch.tensor(0.0))
        self.register_buffer("_last_state_norm_max", torch.tensor(12.3))


class _ToyL2SlotAttn(nn.Module):
    """暴露 ``prepare_kv_cache`` 契约的轻量 L2 诊断玩具模块（支持 GaussMax 与 AABB 双模式）。"""

    def __init__(self, d_model: int = 32, n_head: int = 4, head_dim: int = 8, *, scorer: str = "gaussmax") -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.scorer = scorer
        self.enable_adaptive_l2_pages = True
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.Identity()

    def prepare_kv_cache(self, xn2: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        dev = xn2.device
        L = int(xn2.size(1))
        H, dh = self.n_head, self.head_dim
        slots_per_page = 4
        pages_per_h = max(4, min(12, L // 32))
        slots_per_h = pages_per_h * slots_per_page

        gen = torch.Generator(device="cpu").manual_seed(123)
        # 构造局部聚集的 slot keys，使 GaussMax / AABB 均有高召回与有限 tightness_gap
        centers = F.normalize(torch.randn(H, pages_per_h, dh, generator=gen), dim=-1).to(dev)
        noise = 0.08 * torch.randn(H, pages_per_h, slots_per_page, dh, generator=gen).to(dev)
        k_slots = (centers.unsqueeze(2) + noise).reshape(H * slots_per_h, dh)
        head_offs = torch.arange(0, H + 1, dtype=torch.int32, device=dev) * slots_per_h

        p_st = torch.arange(0, H * pages_per_h, dtype=torch.int32, device=dev) * slots_per_page
        p_cnt = torch.full((H * pages_per_h,), slots_per_page, dtype=torch.int32, device=dev)
        p_offs = torch.arange(0, H + 1, dtype=torch.int32, device=dev) * pages_per_h
        # 均匀闭合位置分布在 [0, L) 上以便满足因果过滤 p_close < q_pos
        close_1h = torch.linspace(16, L - 16, steps=pages_per_h, device=dev).to(torch.int32)
        p_close = close_1h.repeat(H)

        l2_pages: dict[str, Any] = {
            "page_slot_start": p_st,
            "page_slot_cnt": p_cnt,
            "page_head_offs": p_offs,
            "page_close_pos": p_close,
            "page_hard_open": torch.full((H * slots_per_h,), 1.0 / slots_per_page, device=dev),
        }
        k_grouped = k_slots.view(H * pages_per_h, slots_per_page, dh)
        if self.scorer == "gaussmax":
            k_mean = k_grouped.mean(dim=1)
            k_disp = (k_grouped - k_mean.unsqueeze(1)).norm(dim=-1).mean(dim=1)
            l2_pages["page_k_mean"] = k_mean
            l2_pages["page_disp"] = k_disp
        else:
            l2_pages["page_k_min"] = k_grouped.amin(dim=1)
            l2_pages["page_k_max"] = k_grouped.amax(dim=1)

        return {
            "compressed": {"K_slot": k_slots, "head_offs": head_offs},
            "l2_pages": l2_pages,
        }


class _ToyL2Model(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 32, *, scorer: str = "gaussmax") -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d_model)
        blk = nn.Module()
        blk.pre_attn_norm = nn.Identity()
        blk.attn = _ToyL2SlotAttn(d_model=d_model, n_head=4, head_dim=8, scorer=scorer)
        self.core = nn.ModuleList([blk])
        self.register_buffer("tau_cold", torch.tensor(1.0))
        self.register_buffer("tau_hot", torch.tensor(1.0))
        self.last_probes: dict[str, Any] = {}

    def forward_waking_prelude(self, x: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        B, T = x.shape
        return {
            "e_anchor": self.wte(x),
            "eta_l1": torch.zeros((B, T, 4), device=x.device),
            "modality_id": torch.zeros((B, T), dtype=torch.int32, device=x.device),
        }


class _ToyParetoAndMMModel(nn.Module):
    """同时支持 4D Pareto 预算扫描、多模态 v4/v5 动态 K·M 探针与 Raw-Drop 的玩具模型。"""

    def __init__(
        self,
        vocab_size: int = 32,
        *,
        support_beta_hot: bool = True,
        emit_dynamic_km: bool = False,
        use_buffer_mode: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.wte = nn.Embedding(vocab_size, 8)
        self.lm_head = nn.Linear(8, vocab_size, bias=False)
        self.emit_dynamic_km = emit_dynamic_km
        self.use_buffer_mode = use_buffer_mode
        self.last_probes: dict[str, Any] = {}
        self.register_buffer("_last_core_active_num", torch.zeros(3))
        self.register_buffer("_last_core_active_den", torch.zeros(3))
        self.register_buffer("_last_loop_depth_num", torch.zeros(3))
        self.register_buffer("_last_loop_depth_den", torch.zeros(3))

        if not support_beta_hot:
            # 动态替换 forward 以去除 beta_hot 参数，验证 supported=False 路径
            self.forward = self._forward_no_hot  # type: ignore[method-assign]

    def _run_impl(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        modality_id: torch.Tensor | None = None,
        reset_mask=None,
        doc_id=None,
        beta_compute: float = 1.0,
        beta_cold: float = 1.0,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        enable_raw_expand: bool = True,
        enable_multimodal: bool = True,
        record_stats: bool = True,
    ):
        _ = (reset_mask, doc_id)
        B, T = idx.shape
        dev = idx.device
        h = self.wte(idx)
        logits = self.lm_head(h)
        if not enable_raw_expand:
            logits = logits * 0.5
        if not enable_multimodal:
            logits = logits * 0.7

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100)

        if record_stats or (not self.last_probes):
            probes: dict[str, Any] = {
                "depth_mean": torch.tensor(3.0 / max(beta_compute, 0.2), device=dev),
                "slot_rate": torch.tensor(0.25 / max(beta_cold, 0.2), device=dev),
                "slot_min_head_rate": torch.tensor(0.20 / max(beta_cold, 0.2), device=dev),
                "slot_max_head_rate": torch.tensor(0.30 / max(beta_cold, 0.2), device=dev),
                "page_rate": torch.tensor(0.10 / max(beta_hot, 0.2), device=dev),
                "hot_pages_per_tok": torch.tensor(0.02 / max(beta_hot, 0.2), device=dev),
                "avg_page_slots": torch.tensor(10.0 * beta_hot, device=dev),
                "fetch_rate": torch.tensor(0.40 / max(beta_bw, 0.2), device=dev),
                "bw_slots_per_tok": torch.tensor(50.0 / max(beta_bw, 0.2), device=dev),
            }
            if modality_id is not None:
                mod = modality_id.to(dev)
                # text(0): active=1, depth=3.0; vis(1): active=0 (r0=1), depth=0.0; aud(2): active=0.5, depth=1.0
                act_mask = torch.zeros((B, T), dtype=torch.float32, device=dev)
                depth_tok = torch.zeros((B, T), dtype=torch.float32, device=dev)
                act_mask[mod == 0] = 1.0
                depth_tok[mod == 0] = 3.0
                # vis 仅第 1 个（若有）进核，其余 R=0
                vis_pos = mod == 1
                aud_pos = mod == 2
                # aud 偶数位活跃、奇数位跳核
                pos_idx = torch.arange(T, device=dev).unsqueeze(0).expand(B, T)
                aud_act = aud_pos & ((pos_idx % 2) == 0)
                act_mask[aud_act] = 1.0
                depth_tok[aud_act] = 2.0

                if self.use_buffer_mode:
                    # 仅写 _last_* 分子分母缓冲（模拟 LoopOmniV4Model）
                    for mi in range(3):
                        sel = mod == mi
                        cnt = float(sel.sum().item())
                        self._last_core_active_den[mi] = cnt
                        self._last_loop_depth_den[mi] = cnt
                        if cnt > 0:
                            self._last_core_active_num[mi] = float(act_mask[sel].sum().item())
                            self._last_loop_depth_num[mi] = float(depth_tok[sel].sum().item())
                        else:
                            self._last_core_active_num[mi] = 0.0
                            self._last_loop_depth_num[mi] = 0.0
                else:
                    probes["core_active_mask"] = act_mask
                    probes["loop_depth_per_tok"] = depth_tok

                if self.emit_dynamic_km:
                    # v5 动态 K / M：text 在 {2, 6} 交替 (mean=4, std=2)，M 在 {3, 5} 交替 (mean=4, std=1)
                    # vis/aud 塌缩到 K=8, M=1
                    k_tok = torch.full((B, T), 8.0, dtype=torch.float32, device=dev)
                    m_tok = torch.full((B, T), 1.0, dtype=torch.float32, device=dev)
                    text_even = (mod == 0) & ((pos_idx % 2) == 0)
                    text_odd = (mod == 0) & ((pos_idx % 2) == 1)
                    k_tok[text_even] = 2.0
                    k_tok[text_odd] = 6.0
                    m_tok[text_even] = 3.0
                    m_tok[text_odd] = 5.0
                    probes["k_per_tok"] = k_tok
                    probes["m_per_tok"] = m_tok

            self.last_probes = probes
        return logits, loss

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        modality_id: torch.Tensor | None = None,
        reset_mask=None,
        doc_id=None,
        beta_compute: float = 1.0,
        beta_cold: float = 1.0,
        beta_hot: float = 1.0,
        beta_bw: float = 1.0,
        enable_raw_expand: bool = True,
        enable_multimodal: bool = True,
        record_stats: bool = True,
    ):
        return self._run_impl(
            idx,
            targets,
            modality_id=modality_id,
            reset_mask=reset_mask,
            doc_id=doc_id,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_hot=beta_hot,
            beta_bw=beta_bw,
            enable_raw_expand=enable_raw_expand,
            enable_multimodal=enable_multimodal,
            record_stats=record_stats,
        )

    def _forward_no_hot(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        reset_mask=None,
        doc_id=None,
        beta_compute: float = 1.0,
        beta_cold: float = 1.0,
        beta_bw: float = 1.0,
        record_stats: bool = True,
    ):
        return self._run_impl(
            idx,
            targets,
            reset_mask=reset_mask,
            doc_id=doc_id,
            beta_compute=beta_compute,
            beta_cold=beta_cold,
            beta_hot=1.0,
            beta_bw=beta_bw,
            record_stats=record_stats,
        )


class _ToyStreamingModel(nn.Module):
    """带 prefill + step_decode + MoE 结构的极轻流式玩具模型（纯 CPU 与 CUDA 均可极速跑通）。"""

    def __init__(self, vocab_size: int = 128, d_model: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.wte = nn.Embedding(vocab_size, d_model)
        # 模拟一个 Core MoE 3D 权重（E=8, top_k=2）验证稀疏权重估算
        core_blk = nn.Module()
        moe = nn.Module()
        moe.n_routed = 8
        moe.top_k = 2
        moe.w_up = nn.Parameter(torch.randn(8, d_model, d_model) * 0.02)
        core_blk.moe = moe
        self.core = nn.ModuleList([core_blk])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.last_probes = {"depth_mean": torch.tensor(2.0), "mean_k_text": torch.tensor(4.0)}

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        h = self.wte(idx)
        logits = self.lm_head(h)
        loss = (
            F.cross_entropy(logits.float().reshape(-1, self.vocab_size), targets.reshape(-1), ignore_index=-100)
            if targets is not None
            else None
        )
        return logits, loss

    @torch.no_grad()
    def prefill(self, idx: torch.Tensor):
        h = self.wte(idx)
        state = {"pos": int(idx.size(1)), "h_last": h[:, -1:, :]}
        logits = self.lm_head(h[:, -1:, :])
        return logits, state

    @torch.no_grad()
    def step_decode(self, next_tok: torch.Tensor, state: dict[str, Any]):
        h = self.wte(next_tok) + 0.1 * state["h_last"]
        new_state = {"pos": state["pos"] + 1, "h_last": h}
        return self.lm_head(h), new_state


# ---------------------------------------------------------------------------
# 1. PEP 562 惰性导入、PROBE_REGISTRY 与 src/evaluate.py 同对象 shim
# ---------------------------------------------------------------------------

def test_probes_pkg_lazy_import_zero_torch():
    """导入 src.loop_omni.probes 并检查 PROBE_REGISTRY 不得提前加载 torch。"""
    code = (
        "import sys; "
        "import src.loop_omni.probes as p; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "names = p.list_probes(); "
        "assert 'val_bpb' in names and 'copy' in names and 'niah_2hop' in names; "
        "assert 'long_books' in names and 'longbook_carry' in names; "
        "assert 'l2_diagnostics' in names and 'kda_profile' in names; "
        "assert 'pareto_4d' in names and 'mm_r0' in names and 'health' in names and 'b1_bench' in names; "
        "assert 'torch' not in sys.modules; "
        "print('LAZY_OK', len(names))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_probe_registry_and_run_probe_suite_kwargs_safety():
    """校验 PROBE_REGISTRY 注册/查表/覆盖保护、call_with_supported_kwargs 透传与兼容性检查。"""
    expected = {
        "val_bpb", "rare_val_bpb", "mm_bpb", "copy", "niah_2hop", "niah_1hop",
        "long_books", "longbook_carry", "l2_diagnostics", "kda_profile",
        "pareto_4d", "mm_r0", "health", "b1_bench", "idle_speed",
    }
    assert expected.issubset(set(PROBE_REGISTRY.keys()))
    assert isinstance(get_probe("val_bpb"), ProbeSpec)
    with pytest.raises(KeyError, match="未注册的探针"):
        get_probe("nonexistent_probe_xyz")

    seen_calls: list[dict[str, Any]] = []

    def _custom_probe(model, custom_alpha: float = 1.0):
        seen_calls.append({"model": model, "custom_alpha": custom_alpha})
        return {"alpha": custom_alpha}

    try:
        register_probe("unit_test_custom", _custom_probe, category="custom", default_kwargs={"custom_alpha": 2.5})
        with pytest.raises(ValueError, match="已注册"):
            register_probe("unit_test_custom", _custom_probe)
        register_probe("unit_test_custom", _custom_probe, overwrite=True, category="custom", default_kwargs={"custom_alpha": 3.0})
        assert "unit_test_custom" in list_probes("custom")

        m = _ToyStreamingModel()
        # 传入多余关键字 unused_kwarg 必须经 call_with_supported_kwargs 安全过滤而非报 TypeError
        out = run_probe_suite(
            m,
            cfg=None,
            bundle=None,
            suites=["unit_test_custom"],
            unused_kwarg=999,
            suite_kwargs={"unit_test_custom": {"custom_alpha": 7.5}},
        )
        assert out["unit_test_custom"] == {"alpha": 7.5}
        assert seen_calls[-1]["custom_alpha"] == 7.5

        # ModelSpec 静态能力校验：不支持 multimodal 时，mm_r0 报错或被 skip_incompatible 跳过
        plain_spec = ModelSpec(name="plain_gpt", supports_multimodal=False, supports_streaming=False)
        with pytest.raises(ValueError, match="Incompatible"):
            run_probe_suite(m, suites=["mm_r0"], model_spec=plain_spec)
        skipped = run_probe_suite(m, suites=["mm_r0", "unit_test_custom"], model_spec=plain_spec, skip_incompatible=True)
        assert skipped["mm_r0"]["skipped"] is True
        assert skipped["unit_test_custom"] == {"alpha": 3.0}
    finally:
        unregister_probe("unit_test_custom")


def test_evaluate_shim_same_module_identity_and_sample(tmp_path: Path, monkeypatch):
    """src.evaluate 与 src.loop_omni.probes.val_bpb 必须为同一 ModuleType 对象且 sample_and_save 正常落盘。"""
    import src.evaluate as eval_shim
    import src.loop_omni.probes.val_bpb as val_mod

    assert eval_shim is val_mod
    assert eval_shim.EVAL_BATCH_ROWS == 8

    # monkeypatch 校验同对象传播
    monkeypatch.setattr(eval_shim, "SAMPLE_TOP_K", 77)
    assert val_mod.SAMPLE_TOP_K == 77

    class _FakeTok:
        bos_id = 1
        def encode(self, s: str) -> list[int]:
            return [1, 2, 3]
        def decode(self, ids: list[int]) -> str:
            return f"decoded:{len(ids)}"

    class _FakeGenModel(nn.Module):
        def generate(self, idx, **kw):
            return torch.cat([idx, torch.full((1, 2), 4, dtype=torch.long)], dim=1)

    p = sample_and_save(_FakeGenModel(), _FakeTok(), ["hello"], torch.device("cpu"), tmp_path, step=12, max_new_tokens=2)
    assert p.is_file()
    assert "decoded:5" in p.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. val_bpb: full/body 掩码恒等、mm_bpb、rare_val_bpb
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fused_ce", [False, True])
def test_val_bpb_full_and_body_mask_identity(fused_ce: bool):
    """val_bpb_full 与 val_bpb_body (t >= 4) 必须与独立 evaluate_bpb 逐位恒等且严格忽略 t < 4。"""
    vocab = 8
    T = 10
    x = torch.zeros((2, T), dtype=torch.long)
    x[1, 0] = 1  # 第 1 行标识，使逐行前向精确索引第 1 行预置 logits
    y = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7, 4, 5],
            [1, 2, 3, 0, 5, 6, 7, 4, 6, 7],
        ],
        dtype=torch.long,
    )
    # 构造 logits：t < 4 为均匀分布（每 token 损失 ln 8 = 3*ln2），t >= 4 对正确目标给极高 logit（损失 ≈ 0）
    logits = torch.zeros((2, T, vocab), dtype=torch.float32)
    for b in range(2):
        for t in range(4, T):
            logits[b, t, int(y[b, t].item())] = 20.0

    model = _ToyFixedLogitsModel(logits, fused_ce=fused_ce)
    token_bytes = torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0])

    bpb_full_direct = evaluate_bpb(model, [(x, y)], token_bytes)
    bpb_body_direct = evaluate_bpb(model, [(x, y)], token_bytes, body_start_idx=4)
    split = evaluate_bpb_split(model, [(x, y)], token_bytes, body_start_idx=4)

    assert abs(split["val_bpb_full"] - bpb_full_direct) < 1e-6
    assert abs(split["val_bpb_body"] - bpb_body_direct) < 1e-6
    assert split["full_tokens"] == 20
    assert split["body_tokens"] == 12
    assert split["val_bpb_body"] < 1e-4  # t >= 4 损失近 0
    assert split["val_bpb_full"] > 0.5   # t < 4 拉高整体 bpb

    with pytest.raises(ValueError, match="body_start_idx"):
        evaluate_bpb(model, [(x, y)], token_bytes, body_start_idx=-1)


def test_mm_bpb_skips_placeholder_targets_and_rare_val_bpb():
    """验证 evaluate_mm_bpb 严格跳过 -100 占位槽，且 evaluate_rare_val_bpb 精确计算长尾词 bpb。"""
    vocab = 8
    T = 8
    tokens = torch.zeros((1, T), dtype=torch.long)
    # 前 4 位为文本目标，后 4 位为视觉/音频占位槽 (-100)
    targets = torch.tensor([[0, 1, 6, 7, -100, -100, -100, -100]], dtype=torch.long)
    logits = torch.zeros((1, T, vocab), dtype=torch.float32)
    # 常见词 0,1 给高置信度（损失 ~0），稀有词 6,7 保持均匀分布（损失 ln 8 = 3*ln2）
    logits[0, 0, 0] = 30.0
    logits[0, 1, 1] = 30.0
    model = _ToyFixedLogitsModel(logits, fused_ce=False)
    token_bytes = torch.ones(vocab)

    mm_batch = {"tokens": tokens, "targets": targets}
    mm_bpb = evaluate_mm_bpb(model, [mm_batch], token_bytes)
    # 4 个有效词：2 个损失 0 + 2 个损失 3*ln2 -> bpb = (6*ln2) / (4*ln2) = 1.5
    assert abs(mm_bpb - 1.5) < 1e-4

    # rare_val_bpb 按 rare_id_min=6 掩码：仅评估 {6, 7} -> bpb = 3.0
    rare_id = evaluate_rare_val_bpb(model, [mm_batch], token_bytes, rare_id_min=6)
    assert abs(rare_id["rare_val_bpb"] - 3.0) < 1e-4
    assert rare_id["rare_tokens"] == 2
    assert rare_id["total_tokens"] == 4
    assert rare_id["rare_criterion"] == "id_min"

    # rare_val_bpb 按 token_freqs 尾部（6, 7 频次最低）
    freqs = torch.tensor([1000.0, 900.0, 800.0, 700.0, 600.0, 500.0, 5.0, 2.0])
    rare_f = evaluate_rare_val_bpb(model, [mm_batch], token_bytes, token_freqs=freqs, rare_quantile=0.25)
    assert abs(rare_f["rare_val_bpb"] - 3.0) < 1e-4
    assert rare_f["rare_criterion"] == "token_freqs"

    # 显式 rare_mask
    rm = torch.tensor([False, False, False, False, False, False, True, True])
    rare_m = evaluate_rare_val_bpb(model, [mm_batch], token_bytes, rare_mask=rm)
    assert abs(rare_m["rare_val_bpb"] - 3.0) < 1e-4
    assert rare_m["rare_criterion"] == "mask"


# ---------------------------------------------------------------------------
# 3. copy_niah: 4 相位均衡 + 3-shot 2-hop NIAH (全锚点间距 > 64 + R=1->4 增益)
# ---------------------------------------------------------------------------

def test_copy_probe_strict_four_phase_balance_and_accuracy():
    """copy_real32 / copy_gap24 / copy_gap120 必须严格 4 相位均衡，且诱导头玩具模型可近满分复现。"""
    model = _ToyCopyOracleModel(vocab_size=128)
    real_toks = torch.randint(5, 120, (512,), dtype=torch.long)

    res = evaluate_copy_probe(
        model,
        vocab_size=128,
        val_tokens=real_toks,
        n_samples_per_phase=2,
        seed=7,
    )
    assert res["phase_balanced"] is True
    for task in ("copy_real32", "copy_gap24", "copy_gap120"):
        assert f"{task}_nll" in res and f"{task}_acc" in res
        det = res["details"][task]
        assert det["phase_balanced"] is True
        # 起始相位与全体目标位相位必须严格 4 槽相等（25% × 4）
        assert len(set(det["start_phase_counts"])) == 1
        assert len(set(det["target_phase_counts"])) == 1
        assert sum(det["start_phase_counts"]) == 8
        assert res[f"{task}_acc"] > 0.90
        assert res[f"{task}_nll"] < 0.5
    assert res["details"]["copy_real32"]["used_real_source"] is True


def test_niah_2hop_anchors_gt_64_and_depth_gain():
    """3-shot 2-hop NIAH 全部锚点间距严格 > 64，且 R=1->4 深度扫描精确捕获增益。"""
    ds = build_niah_2hop_dataset(vocab_size=128, seq_len=1024, pos_ab=120, pos_bc=420, pos_query=780, n_samples=8)
    assert ds["all_anchors_gt_local_window"] is True
    assert ds["min_hop_distance"] > 64
    assert all(p > 64 for p in ds["pos_ab_list"])
    assert all((b - a) > 64 for a, b in zip(ds["pos_ab_list"], ds["pos_bc_list"]))
    assert all((q - b) > 64 for b, q in zip(ds["pos_bc_list"], ds["pos_query_list"]))

    # 企图构造距近窗 <= 64 的作弊配置必须直接报错
    with pytest.raises(ValueError, match="local_window"):
        build_niah_2hop_dataset(vocab_size=128, seq_len=1024, pos_ab=120, pos_bc=160, pos_query=780)
    with pytest.raises(ValueError, match="local_window"):
        build_niah_2hop_dataset(vocab_size=128, seq_len=1024, pos_ab=40, pos_bc=420, pos_query=780)

    model = _ToyDepthAware2HopModel(vocab_size=128)
    res = evaluate_niah_2hop(
        model,
        vocab_size=128,
        seq_len=1024,
        pos_ab=120,
        pos_bc=420,
        pos_query=780,
        n_samples=8,
        depth_sweep=(1, 2, 4),
        include_1hop=True,
    )
    assert res["all_anchors_gt_local_window"] is True
    assert res["depth_sweep_supported"] is True
    assert set(res["depth_sweep"].keys()) == {"1", "2", "4"}
    assert res["niah_2hop_nll_r4"] < res["niah_2hop_nll_r1"]
    assert res["niah_2hop_nll_gain_r1_to_r4"] > 1.0
    assert res["niah_2hop_top5_r4"] == 1.0
    assert res["niah_2hop_top5_gain_r1_to_r4"] > 0.5
    # 1-hop 同步产出且高准确率
    assert res["niah_1hop_top1_acc"] == 1.0

    # 独立 1-hop NIAH 测试
    r1 = evaluate_niah_1hop(model, vocab_size=128, seq_len=552, n_samples=4)
    assert r1["all_anchors_gt_local_window"] is True
    assert r1["niah_1hop_top1_acc"] == 1.0


# ---------------------------------------------------------------------------
# 4. longbook: 单通分桶 bpb + longbook_carry (reset vs carry gain)
# ---------------------------------------------------------------------------

def _write_fake_sleep_books_dir(root: Path, *, vocab_size: int = 64, n_val_books: int = 3, book_len: int = 4200) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(99))
    chunks = []
    recs = []
    cursor = 0
    for bi in range(n_val_books):
        # 每本书 75% 偏置到专属主题高频词（便于验证 carry 记忆主题带来明确正增益）
        fav = 5 + (bi * 7) % (vocab_size - 6)
        seq = rng.integers(1, vocab_size, size=(book_len,), dtype=np.uint16)
        seq[np.arange(book_len) % 4 != 3] = fav
        chunks.append(seq)
        recs.append((cursor, book_len, 0, 1, 2024, bi + 1))  # split=1 (val)
        cursor += book_len

    all_toks = np.concatenate(chunks, axis=0)
    all_toks.tofile(root / "tokens.bin")
    idx_arr = np.array(recs, dtype=SLEEP_BOOK_INDEX_DTYPE)
    idx_arr.tofile(root / "books_index.bin")
    manifest = {
        "format": SLEEP_BOOKS_FORMAT,
        "gate_passed": True,
        "total_tokens": int(all_toks.size),
        "total_books": int(len(recs)),
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_longbook_singlepass_and_carry_gain(tmp_path: Path):
    """验证单通长书分桶 bpb（经 load_unseen_val_books）及 reset vs kda_carry 正增益。"""
    lb_dir = _write_fake_sleep_books_dir(tmp_path / "books", vocab_size=64, n_val_books=3, book_len=4200)
    model = _ToyLongBookCarryModel(vocab_size=64, d_model=16)
    token_bytes = torch.ones(64)

    res_sp, loaded_books = evaluate_singlepass_long_books(
        model,
        long_books_dir=lb_dir,
        eval_long_lens=(1024, 4096),
        n_books=2,
        token_bytes=token_bytes,
        device="cpu",
        return_books=True,
    )
    assert len(loaded_books) == 2
    assert "1024" in res_sp and "4096" in res_sp
    assert res_sp["4096"]["bpb"] is not None and math.isfinite(res_sp["4096"]["bpb"])
    assert set(res_sp["4096"]["buckets_bpb"].keys()) == {"0k..1k", "1k..4k"}
    assert res_sp["4096"]["depth_mean"] == 2.5

    # Carry vs Reset 对比
    res_carry = evaluate_longbook_carry(
        model,
        long_books_dir=lb_dir,
        token_bytes=token_bytes,
        device="cpu",
        seg_len=512,
        n_segments=3,
        n_books=2,
    )
    assert res_carry["carry_supported"] is True
    assert res_carry["longbook_reset_bpb"] is not None
    assert res_carry["longbook_carry_bpb"] < res_carry["longbook_reset_bpb"]
    assert res_carry["longbook_carry_gain"] > 0.5
    assert abs(res_carry["per_segment"][0]["gain"]) < 1e-6  # 段 0 无前序状态，reset == carry
    assert res_carry["per_segment"][1]["gain"] > 0.5


# ---------------------------------------------------------------------------
# 5. memory_l2: L2 GaussMax / AABB 诊断 + KDA+ 半衰期画像
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scorer", ["gaussmax", "aabb"])
def test_l2_diagnostics_gaussmax_and_aabb(scorer: str):
    """覆盖 GaussMax 与旧 AABB 两条 L2 检索诊断路径，校验 recall@4/8、tightness_gap、active_heads 与 aps。"""
    model = _ToyL2Model(vocab_size=64, d_model=32, scorer=scorer)
    x = torch.randint(0, 64, (1, 512), dtype=torch.long)
    y = torch.randint(0, 64, (1, 512), dtype=torch.long)
    diag = evaluate_l2_diagnostics(model, books=[(x, y)], device="cpu", max_diag_len=512)

    assert diag["scorer"] == scorer
    assert diag["active_heads"] == 4.0
    assert diag["avg_page_slots"] == 4.0
    assert diag["aps"] == diag["avg_page_slots"]
    assert 0.0 <= diag["recall_at_4"] <= diag["recall_at_8"] <= 1.0
    assert diag["recall_at_8"] > 0.5
    assert diag["tightness_gap"] >= 0.0
    assert diag["slot_min_head_rate"] <= diag["slot_max_head_rate"]


def test_kda_profile_half_life_quantiles():
    """验证 KDA+ 半衰期分位数精确匹配 Kimi Linear KDA 初始化范围 [0.43, 693.15]。"""
    class _ToyKdaContainer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prelude = nn.ModuleList([_ToyKdaLayer(4, 16), _ToyKdaLayer(4, 16)])
            self.coda = nn.ModuleList([_ToyKdaLayer(4, 16)])

    model = _ToyKdaContainer()
    prof = evaluate_kda_profile(model)
    assert prof["num_layers"] == 3
    assert len(prof["per_layer"]) == 3
    assert 0.40 <= prof["global_hl_min"] <= 0.47
    assert 685.0 <= prof["global_hl_max"] <= 700.0
    assert (
        prof["global_hl_min"]
        <= prof["global_hl_p10"]
        <= prof["global_hl_p25"]
        <= prof["global_hl_p50"]
        <= prof["global_hl_p75"]
        <= prof["global_hl_p90"]
        <= prof["global_hl_max"]
    )
    assert abs(prof["per_layer"][0]["beta0_mean"] - 0.5) < 1e-4
    assert prof["per_layer"][0]["last_beta_e_max"] == 0.95


# ---------------------------------------------------------------------------
# 6. pareto_and_mm: 4D Pareto 扫描 + 多模态 R=0 + v5 动态 K/M 与边界活跃率
# ---------------------------------------------------------------------------

def test_pareto_bounds_and_4d_sweep():
    assert PARETO_BETA_HOT_MIN == 0.5
    assert pareto_beta_hot_bounds(0.2, 2.0) == (0.5, 2.0)
    assert _pareto_beta_hot_bounds(0.8, 2.0) == (0.8, 2.0)
    assert pareto_beta_hot_bounds(0.2, 0.4) == (0.5, 0.5)

    x = torch.randint(0, 32, (2, 16), dtype=torch.long)
    y = torch.randint(0, 32, (2, 16), dtype=torch.long)

    m4 = _ToyParetoAndMMModel(vocab_size=32, support_beta_hot=True)
    res4 = evaluate_pareto_4d_sweep(m4, x, y, device="cpu")
    for ax in ("beta_compute", "beta_cold", "beta_hot", "beta_bw"):
        assert res4[ax]["supported"] is True
        assert res4[ax]["monotonic_non_increasing"] is True
        assert set(res4[ax]["points"].keys()) == {"0.5", "1.0", "2.0"}

    m3 = _ToyParetoAndMMModel(vocab_size=32, support_beta_hot=False)
    res3 = evaluate_pareto_4d_sweep(m3, x, y, device="cpu")
    assert res3["beta_hot"]["supported"] is False
    assert res3["beta_compute"]["monotonic_non_increasing"] is True

    # Raw-Drop + 视觉可达性 + beta_compute 轻量抽检
    mm_sample = {
        "tokens": x[:1],
        "targets": y[:1],
        "modality_id": torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0]]),
    }
    chk = evaluate_raw_and_vis_checks(m4, mm_sample)
    assert "raw_drop_eval_loss_diff" in chk
    assert "vis_reachability_loss_diff" in chk
    assert chk["beta_sweep_finite"] is True


def test_mm_r0_probe_v4_buffers_and_v5_dynamic_km():
    """验证分模态精确 token 加权统计 + v5 动态 K/M 全部字段 + V/A->Text 边界活跃率。"""
    # Batch 1: [text(4), vis(4), text(4), aud(4)] -> 2 个 V/A->Text 边界（pos=8: vis->text）
    b1 = {
        "tokens": torch.randint(0, 32, (1, 16)),
        "targets": torch.randint(0, 32, (1, 16)),
        "modality_id": torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2]]),
    }
    # Batch 2: [vis(2), text(6), aud(2), text(6)] -> 2 个 V/A->Text 边界（pos=2, pos=10）
    b2 = {
        "tokens": torch.randint(0, 32, (1, 16)),
        "targets": torch.randint(0, 32, (1, 16)),
        "modality_id": torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0]]),
    }

    # A. v5 动态 K/M 模式（逐 token 张量）
    m_v5 = _ToyParetoAndMMModel(vocab_size=32, emit_dynamic_km=True, use_buffer_mode=False)
    res_v5 = evaluate_mm_r0_probe(m_v5, [b1, b2], device="cpu", token_bytes=torch.ones(32))

    assert res_v5["has_dynamic_km"] is True
    assert res_v5["mod_token_counts"] == {"text": 20, "vis": 6, "aud": 6}
    assert res_v5["r0_frac_text"] == 0.0
    assert res_v5["core_active_rate_text"] == 1.0
    assert res_v5["loop_depth_mean_text"] == 3.0
    assert res_v5["r0_frac_vis"] == 1.0
    assert res_v5["core_active_rate_vis"] == 0.0
    assert res_v5["loop_depth_mean_vis"] == 0.0
    assert abs(res_v5["r0_frac_aud"] - 0.5) < 1e-5
    assert abs(res_v5["core_active_rate_aud"] - 0.5) < 1e-5
    assert abs(res_v5["loop_depth_mean_aud"] - 1.0) < 1e-5

    # v5 动态 K / M 精确值：text 上偶位 K=2/M=3、奇位 K=6/M=5（数量 10 vs 10）-> mean=4, std_k=2, std_m=1
    assert abs(res_v5["mean_k_text"] - 4.0) < 1e-5
    assert abs(res_v5["std_k_text"] - 2.0) < 1e-5
    assert abs(res_v5["mean_k_vis"] - 8.0) < 1e-5
    assert abs(res_v5["mean_k_aud"] - 8.0) < 1e-5
    assert abs(res_v5["mean_m_text"] - 4.0) < 1e-5
    assert abs(res_v5["std_m_text"] - 1.0) < 1e-5
    assert abs(res_v5["mean_m_vis"] - 1.0) < 1e-5
    assert abs(res_v5["mean_m_aud"] - 1.0) < 1e-5
    assert res_v5["va_to_text_boundary_tokens"] == 3
    assert res_v5["va_to_text_boundary_active_rate"] == 1.0
    assert res_v5["val_bpb_mm"] is not None

    # B. v4 缓冲模式（_last_core_active_{num,den} + _last_loop_depth_{num,den}）
    m_v4 = _ToyParetoAndMMModel(vocab_size=32, emit_dynamic_km=False, use_buffer_mode=True)
    res_v4 = evaluate_mm_r0_probe(m_v4, [b1, b2], device="cpu")
    assert res_v4["has_dynamic_km"] is False
    assert res_v4["r0_frac_text"] == 0.0
    assert res_v4["r0_frac_vis"] == 1.0
    assert abs(res_v4["r0_frac_aud"] - 0.5) < 1e-5

    # C. v5 标量矩聚合模式（全方差定律：批 1 10 词 mean=2,std=0；批 2 10 词 mean=6,std=0 -> 合并 mean=4,std=2）
    class _ScalarV5Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.step = 0
            self.last_probes: dict[str, Any] = {}
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, idx, targets=None, modality_id=None, record_stats=True):
            _ = (targets, modality_id, record_stats)
            self.step += 1
            k_val = 2.0 if self.step == 1 else 6.0
            m_val = 3.0 if self.step == 1 else 5.0
            self.last_probes = {
                "core_active_rate_text": torch.tensor(0.8),
                "core_active_rate_vis": torch.tensor(0.1),
                "core_active_rate_aud": torch.tensor(0.2),
                "loop_depth_mean_text": torch.tensor(2.5),
                "loop_depth_mean_vis": torch.tensor(0.2),
                "loop_depth_mean_aud": torch.tensor(0.4),
                "mean_k_text": torch.tensor(k_val),
                "std_k_text": torch.tensor(0.0),
                "mean_k_vis": torch.tensor(8.0),
                "mean_k_aud": torch.tensor(8.0),
                "mean_m_text": torch.tensor(m_val),
                "std_m_text": torch.tensor(0.0),
                "mean_m_vis": torch.tensor(1.0),
                "mean_m_aud": torch.tensor(1.0),
                "va_to_text_boundary_active_rate": torch.tensor(0.9),
            }
            return torch.zeros((*idx.shape, 32)), None

    b_eq1 = {
        "tokens": torch.zeros((1, 10), dtype=torch.long),
        "targets": torch.zeros((1, 10), dtype=torch.long),
        "modality_id": torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 2]]),
    }
    b_eq2 = {
        "tokens": torch.zeros((1, 10), dtype=torch.long),
        "targets": torch.zeros((1, 10), dtype=torch.long),
        "modality_id": torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0, 0, 2]]),
    }
    res_sc = evaluate_mm_r0_probe(_ScalarV5Model(), [b_eq1, b_eq2], device="cpu")
    assert res_sc["has_dynamic_km"] is True
    assert abs(res_sc["mean_k_text"] - 4.0) < 1e-5
    assert abs(res_sc["std_k_text"] - 2.0) < 1e-5
    assert abs(res_sc["mean_m_text"] - 4.0) < 1e-5
    assert abs(res_sc["std_m_text"] - 1.0) < 1e-5
    assert abs(res_sc["va_to_text_boundary_active_rate"] - 0.9) < 1e-5


# ---------------------------------------------------------------------------
# 7. health: HealthVerdict + 自适应判定 + DDP 精确 token 加权归约
# ---------------------------------------------------------------------------

def test_health_verdict_adaptive_and_ddp_weighted_reduction():
    """验证 HealthVerdict 映射兼容、v2/v3/v4/v5 自适应规则及 DDP token 加权防 -1 哨兵污染。"""
    # v4 正常 -> ok
    v_ok = evaluate_adaptive_health_probe(
        {"depth_mean": 2.5, "slot_rate": 0.15, "kda_state_norm_max": 10.0},
        arch="loop_omni_v4",
        step_done=500,
        warmup_steps=200,
        loss_val=3.2,
        grad_norm_val=1.1,
    )
    assert isinstance(v_ok, HealthVerdict)
    assert v_ok.is_ok and not v_ok.should_abort
    assert v_ok["status"] == "ok"
    assert v_ok.to_dict()["criticals"] == []

    # v5 动态 K/M 出现 NaN -> critical; WidthGate 饱和 > 0.90 -> redline
    v5_crit = evaluate_adaptive_health_probe(
        {"mean_k_text": float("nan")},
        arch="loop_omni_v5",
        step_done=500,
        warmup_steps=100,
        loss_val=3.0,
        grad_norm_val=1.0,
    )
    assert v5_crit.is_critical and v5_crit.should_abort
    v5_red = evaluate_adaptive_health_probe(
        {"width_gate_tanh_saturation_frac": 0.95},
        arch="loop_omni_v5",
        step_done=500,
        warmup_steps=100,
        loss_val=3.0,
        grad_norm_val=1.0,
    )
    assert v5_red.is_redline

    # v2 / v3 / v4 直接兼容接口
    assert evaluate_health_probe({"loss": 2.0, "grad_norm": 1.0}, step_done=10, warmup_steps=5)["status"] == "ok"
    assert evaluate_v3_health_probe({"raw_leak_check_passed": False}, step_done=10, warmup_steps=5, v3_cfg={}, loss_val=2.0, grad_norm_val=1.0)["status"] == "critical"
    assert evaluate_v4_health_probe({"kda_state_norm_max": 2e4}, step_done=10, warmup_steps=5, v4_cfg={}, loss_val=2.0, grad_norm_val=1.0)["status"] == "critical"

    err = HealthAbortError(42, ["loss=nan"], stats={"loss": float("nan")})
    assert err.step == 42 and "step 42" in str(err)

    summary_line = format_v4_probe_summary({"depth_mean": 2.5, "slot_rate": 0.125, "tau_cold": 1.2})
    assert "depth=2.5" in summary_line and "slot=0.125" in summary_line

    # DDP 精确 token 加权归约（模拟 rank0: 2 vis tokens active=0; rank1: 8 vis tokens active=8 -> 全局应为 0.8，而非均值 0.5）
    class _ProbeStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.last_probes = {
                "core_active_rate_text": torch.tensor(1.0),
                "core_active_rate_vis": torch.tensor(0.0),
                "core_active_rate_aud": torch.tensor(-1.0),
                "slot_overflow_count": torch.tensor(2.0),
                "depth_mean": torch.tensor(2.5),
            }
            self._last_core_active_num = torch.tensor([10.0, 0.0, 0.0])
            self._last_core_active_den = torch.tensor([10.0, 2.0, 0.0])
            self._last_loop_depth_num = torch.tensor([25.0, 0.0, 0.0])
            self._last_loop_depth_den = torch.tensor([10.0, 2.0, 0.0])

    stub = _ProbeStub()
    fake_dist = DistContext(distributed=True, rank=0, local_rank=0, world_size=2, backend="gloo", device=torch.device("cpu"))

    def _fake_sum(t: torch.Tensor) -> torch.Tensor:
        if t.numel() == 6:
            # 加上 rank1 的 num=[10, 8, 0], den=[10, 8, 0]
            t.add_(torch.tensor([10.0, 8.0, 0.0, 10.0, 8.0, 0.0]))
        else:
            t.mul_(2.0)
        return t

    extracted = extract_probes_ddp(
        stub,
        dist_ctx=fake_dist,
        reduce_sum_fn=_fake_sum,
        reduce_mean_fn=lambda t: t,
        all_reduce_min_int64_fn=lambda v, _ctx: int(v),
    )
    assert abs(extracted["core_active_rate_vis"] - 0.8) < 1e-6
    assert extracted["core_active_rate_aud"] == -1.0  # 全局 0 audio tokens 保留 -1.0 哨兵
    assert extracted["slot_overflow_count"] == 4.0

    # preserve_model_probes 保护原值不被内部修改污染
    with preserve_model_probes(stub):
        stub.last_probes = {"depth_mean": torch.tensor(99.0)}
        stub._last_core_active_num.fill_(999.0)
    assert float(stub.last_probes["depth_mean"].item()) == 2.5
    assert float(stub._last_core_active_num[0].item()) == 10.0


# ---------------------------------------------------------------------------
# 8. b1_bench: 纯 CPU + 可选 CUDA 流式基准 & idle_speed_bench
# ---------------------------------------------------------------------------

def test_b1_bench_cpu_streaming_and_fallbacks():
    """纯 CPU 覆盖 prefill+step_decode（含 512/128）、forward 回退、活跃权重读与 idle_speed_bench。"""
    model = _ToyStreamingModel(vocab_size=128, d_model=16)

    # 1. 原生 prefill=512, decode=128 流式测速
    res = benchmark_batch1_streaming(
        model,
        prefill_len=512,
        decode_len=128,
        device="cpu",
        warmup_iters=1,
        measure_iters=2,
    )
    assert res["mode"] == "prefill_step_decode"
    assert res["prefill_len"] == 512 and res["decode_len"] == 128
    assert res["ttft_ms"] > 0.0
    assert res["prefill_tok_per_sec"] > 0.0
    assert res["decode_tok_per_sec"] > 0.0
    assert res["peak_vram_alloc_gib"] == 0.0
    assert res["est_active_weight_mb_per_tok"] > 0.0
    assert res["est_active_weight_mb_per_tok_w4"] < res["est_active_weight_mb_per_tok_bf16"]
    # 验证 MoE 稀疏 (2/8) + K=4 均摊后活跃参严格小于总参
    est = estimate_active_weight_bytes_per_tok(model)
    assert est["active_params_per_tok"] < est["total_params"]

    # 2. 纯 forward 回退模式
    class _PlainFwd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(64, 8)
            self.lm_head = nn.Linear(8, 64, bias=False)
        def forward(self, idx):
            return self.lm_head(self.wte(idx)), None

    res_fb = benchmark_batch1_streaming(_PlainFwd(), prefill_len=16, decode_len=4, device="cpu", warmup_iters=0, measure_iters=1)
    assert res_fb["mode"] == "forward_fallback"
    assert res_fb["decode_tok_per_sec"] > 0.0

    # 2b. generate-only 回退模式
    class _GenOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wte = nn.Embedding(64, 8)
        def generate(self, idx, max_new_tokens=1):
            extra = torch.zeros((idx.size(0), max_new_tokens), dtype=torch.long, device=idx.device)
            return torch.cat([idx, extra], dim=1)

    res_gen = benchmark_batch1_streaming(_GenOnly(), prefill_len=16, decode_len=4, device="cpu", warmup_iters=0, measure_iters=1)
    assert res_gen["mode"] == "generate"
    assert res_gen["decode_tok_per_sec"] > 0.0

    # 3. idle_speed_bench（自定义 step_fn + B0 对比折算）
    counter = {"n": 0}
    def _step():
        counter["n"] += 1
        return {"depth_mean": 2.4, "slot_rate": 0.12}

    sp_res = idle_speed_bench(
        _step,
        tokens_per_step=1024,
        warmup_steps=2,
        measure_steps=5,
        b0_mean_ms=10.0,
        b0_median_ms=10.0,
    )
    assert counter["n"] == 7
    assert sp_res["measure_steps"] == 5
    assert sp_res["mean_ms_per_step"] > 0.0
    assert sp_res["mean_tok_per_sec"] > 0.0
    assert sp_res["mean_depth"] == 2.4
    assert "t_eq_200m_ratio_vs_b0_mean" in sp_res


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA 不可用")
def test_b1_bench_cuda_streaming():
    """可选 CUDA 端到端 b1_bench 实测：校验 TTFT、tok/s 与峰值 VRAM 采集。"""
    dev = torch.device("cuda:0")
    model = _ToyStreamingModel(vocab_size=128, d_model=16).to(dev)
    res = benchmark_batch1_streaming(
        model,
        prefill_len=512,
        decode_len=128,
        device=dev,
        warmup_iters=1,
        measure_iters=2,
    )
    assert res["mode"] == "prefill_step_decode"
    assert res["device"].startswith("cuda")
    assert res["ttft_ms"] > 0.0
    assert res["decode_tok_per_sec"] > 0.0
    assert res["peak_vram_alloc_gib"] >= 0.0
    assert math.isfinite(res["effective_bandwidth_gb_per_sec"])


# ---------------------------------------------------------------------------
# 9. run_probe_suite 端到端多探针编排集成验收
# ---------------------------------------------------------------------------

def test_run_probe_suite_end_to_end_orchestration():
    """通过 run_probe_suite 一次串联运行多个核心探针，校验零报错且结构完整。"""
    model = _ToyStreamingModel(vocab_size=128, d_model=16)
    x = torch.randint(0, 128, (2, 12), dtype=torch.long)
    y = torch.randint(0, 128, (2, 12), dtype=torch.long)
    tb = torch.ones(128)

    out = run_probe_suite(
        model,
        suites=["val_bpb", "copy", "niah_2hop", "kda_profile", "health", "b1_bench"],
        batches=[(x, y)],
        token_bytes=tb,
        vocab_size=128,
        suite_kwargs={
            "copy": {"n_samples_per_phase": 1},
            "niah_2hop": {"n_samples": 4, "include_1hop": False},
            "b1_bench": {"prefill_len": 32, "decode_len": 8, "warmup_iters": 0, "measure_iters": 1},
        },
    )
    assert set(out.keys()) == {"val_bpb", "copy", "niah_2hop", "kda_profile", "health", "b1_bench"}
    assert math.isfinite(out["val_bpb"]["val_bpb_full"])
    assert math.isfinite(out["val_bpb"]["val_bpb_body"])
    assert out["copy"]["phase_balanced"] is True
    assert out["niah_2hop"]["all_anchors_gt_local_window"] is True
    assert out["kda_profile"]["num_layers"] == 0
    assert out["health"]["status"] == "ok"
    assert out["b1_bench"]["decode_tok_per_sec"] > 0.0


def test_all_probes_exports_resolve_cleanly_and_no_legacy_deps():
    """校验 probes/__init__.py 全部 __all__ 导出均可解析，且 probes 子包零依赖 src.legacy / src.train / src.loop_omni_v4。"""
    import ast
    import src.loop_omni.probes as probes_pkg

    for name in probes_pkg.__all__:
        obj = getattr(probes_pkg, name)
        assert obj is not None, f"probes.{name} resolved to None"

    probes_dir = Path("src/loop_omni/probes")
    forbidden_prefixes = ("src.legacy", "src.train", "src.loop_omni_v4")
    for py_file in sorted(probes_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (py_file, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (py_file, node.module)

