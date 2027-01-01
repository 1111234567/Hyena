# -*- coding: utf-8 -*-
"""Global shared Dynamic Product-Key Memory (`DynPKM`, `V3DynPKM`).

Note: `pkm_score_route_2level_nvrtc` is bound at module scope here so
`src.loop_omni.nn.sleep.forward_waking_hidden_v4` can freeze/record 2-level PKM
routing masks in-place during Clairaut-JVP probes.
"""
from __future__ import annotations

import inspect
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..kernels.pkm import (
    pkm_center_l2norm_nvrtc,
    pkm_gather_swiglu_nvrtc,
    pkm_outnorm_gate_res_nvrtc,
    pkm_prep_input_nvrtc,
    pkm_route_2level_nvrtc,
)
from .norm import (
    AnchorRMSNorm,
    Linear,
    _BF16ShadowLinearFn,
    _V3_PKM_SHADOW_SPECS,
    _sync_bf16_tensor_shadow,
)

_PKM_PREP_HAS_RETURN_H_NORM = "return_h_norm" in inspect.signature(pkm_prep_input_nvrtc).parameters
try:
    from ..kernels.pkm import pkm_score_route_2level_nvrtc
except ImportError:
    pkm_score_route_2level_nvrtc = None  # type: ignore[assignment]


class DynPKM(nn.Module):
    """全局共享动态 Product-Key 记忆库（双头 MoE 式双层无辅损均衡 + delta_h 跨轮感知 + 门控融合）。"""

    def __init__(
        self,
        d_model: int,
        *,
        k_grid: int,
        key_dim: int,
        val_dim: int,
        topk: int,
        n_heads: int = 2,
        bias_lr: float = 0.005,
        bias_clamp: float = 1.5,
        init_scale: float = 0.1,
    ):
        super().__init__()
        if topk % n_heads != 0:
            raise ValueError(f"DynPKM: topk ({topk}) 必须整除 n_heads ({n_heads})")
        self.d_model = d_model
        self.k_grid = k_grid
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.topk = topk
        self.n_heads = n_heads
        self.k_per_head = topk // n_heads
        self.cand_m = min(k_grid, max(4, self.k_per_head))
        self.n_slots = k_grid * k_grid
        self.bias_lr = float(bias_lr)
        self.bias_clamp = float(bias_clamp)

        self.k1 = nn.Parameter(torch.empty(n_heads, k_grid, key_dim, dtype=torch.float32))
        self.k2 = nn.Parameter(torch.empty(n_heads, k_grid, key_dim, dtype=torch.float32))
        self.values = nn.Embedding(self.n_slots, val_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float32))

        self.q_proj = Linear(2 * d_model, n_heads * 2 * key_dim, bias=False)
        self.v_gate = Linear(d_model, val_dim, bias=False)
        self.v_out = Linear(val_dim, d_model, bias=False)
        self.read_gate = nn.Linear(2 * d_model, 1, bias=True)
        self.out_norm = AnchorRMSNorm(d_model, init_scale=init_scale)

        self.register_buffer("bias1", torch.zeros(n_heads, k_grid, dtype=torch.float32))
        self.register_buffer("bias2", torch.zeros(n_heads, k_grid, dtype=torch.float32))
        self.register_buffer("slot_bias", torch.zeros(self.n_slots, dtype=torch.float32))
        self.register_buffer("q_mean_pre", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32))
        self.register_buffer("q_mean_core", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32))

        self.register_buffer(
            "_head_off",
            torch.arange(n_heads, dtype=torch.long).view(1, n_heads, 1) * k_grid,
            persistent=False,
        )
        self.register_buffer("_step_k1_counts", torch.zeros(n_heads * k_grid, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_k2_counts", torch.zeros(n_heads * k_grid, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_slot_counts", torch.zeros(self.n_slots, dtype=torch.float32), persistent=False)
        self.register_buffer("_window_slot_counts", torch.zeros(self.n_slots, dtype=torch.long), persistent=False)
        self.register_buffer("_step_q_pre_sum", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_pre_cnt", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_core_sum", torch.zeros(n_heads, 2, key_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_step_q_core_cnt", torch.zeros(1, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    def update_bias(self) -> None:
        """因果查询 EMA 去锥 + 两级零 `.item()` 平滑 tanh 无辅损偏置更新（兼容 CUDAGraph 复放）。"""
        has_pre = (self._step_q_pre_cnt > 0.5).view(1, 1, 1)
        mean_pre = self._step_q_pre_sum / self._step_q_pre_cnt.clamp_min(1.0).view(1, 1, 1)
        self.q_mean_pre.copy_(torch.where(has_pre, self.q_mean_pre.lerp(mean_pre, 0.1), self.q_mean_pre))
        self._step_q_pre_sum.zero_()
        self._step_q_pre_cnt.zero_()

        has_core = (self._step_q_core_cnt > 0.5).view(1, 1, 1)
        mean_core = self._step_q_core_sum / self._step_q_core_cnt.clamp_min(1.0).view(1, 1, 1)
        self.q_mean_core.copy_(torch.where(has_core, self.q_mean_core.lerp(mean_core, 0.1), self.q_mean_core))
        self._step_q_core_sum.zero_()
        self._step_q_core_cnt.zero_()

        if self.bias_lr <= 0.0:
            self._step_k1_counts.zero_()
            self._step_k2_counts.zero_()
            self._step_slot_counts.zero_()
            return
        H, K, M = self.n_heads, self.k_grid, self.n_slots

        c1 = self._step_k1_counts.view(H, K)
        tot1 = c1.sum()
        avg1 = tot1 / float(H * K)
        upd1 = self.bias1 + self.bias_lr * torch.tanh((avg1 - c1) / (0.25 * avg1 + 1.0))
        upd1 = (upd1 - upd1.mean(dim=-1, keepdim=True)).clamp(-self.bias_clamp, self.bias_clamp)
        self.bias1.copy_(torch.where(tot1 >= float(4 * K), upd1, self.bias1))

        c2 = self._step_k2_counts.view(H, K)
        tot2 = c2.sum()
        avg2 = tot2 / float(H * K)
        upd2 = self.bias2 + self.bias_lr * torch.tanh((avg2 - c2) / (0.25 * avg2 + 1.0))
        upd2 = (upd2 - upd2.mean(dim=-1, keepdim=True)).clamp(-self.bias_clamp, self.bias_clamp)
        self.bias2.copy_(torch.where(tot2 >= float(4 * K), upd2, self.bias2))

        cs = self._step_slot_counts
        tots = cs.sum()
        avgs = tots / float(M)
        upds = self.slot_bias + 0.5 * self.bias_lr * torch.tanh((avgs - cs) / (0.5 * avgs + 1.0))
        upds = (upds - upds.mean()).clamp(-0.8, 0.8)
        self.slot_bias.copy_(torch.where(tots >= float(4 * M), upds, self.slot_bias))

        self._step_k1_counts.zero_()
        self._step_k2_counts.zero_()
        self._step_slot_counts.zero_()

    def forward(
        self,
        h: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        stage: str = "prelude",
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
    ) -> torch.Tensor:
        B, T, d = h.shape
        N = B * T
        H = self.n_heads
        h_flat = h.reshape(N, d)
        dh_flat = None if delta_h_feat is None else delta_h_feat.reshape(N, d)
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())

        # 1. 融合 RMSNorm(h) + r_in[N, 2*d] 拼接（Prelude 传 dh_flat=None 省 zeros_like）+ FP32 read_gate sigmoid
        r_in, g = pkm_prep_input_nvrtc(
            h_flat,
            dh_flat,
            self.read_gate.weight,
            self.read_gate.bias,
        )
        h_norm = r_in[:, :d]

        # 2. Q 投影 + 融合去中心/L2-norm/转置输出 (q1, q2) 形状 [H, N, key_dim] + 因果 EMA 统计
        q_raw = self.q_proj(r_in)
        if stage == "prelude":
            q_mean = self.q_mean_pre
            step_q_sum = self._step_q_pre_sum
            step_q_cnt = self._step_q_pre_cnt
        else:
            q_mean = self.q_mean_core
            step_q_sum = self._step_q_core_sum
            step_q_cnt = self._step_q_core_cnt

        q1, q2 = pkm_center_l2norm_nvrtc(
            q_raw,
            q_mean,
            step_q_sum=step_q_sum,
            step_q_cnt=step_q_cnt,
            record_stats=do_stats,
            eps=1e-6,
        )
        k1 = F.normalize(self.k1.float(), dim=-1, eps=1e-6)
        k2 = F.normalize(self.k2.float(), dim=-1, eps=1e-6)

        # 3. 批量子键点积 [H, N, K] + 融合两级无辅损均衡路由 + SMEM 统计 + 稀疏反向
        s1_raw = torch.bmm(q1, k1.transpose(1, 2))
        s2_raw = torch.bmm(q2, k2.transpose(1, 2))
        top_idx, attn_w = pkm_route_2level_nvrtc(
            s1_raw,
            s2_raw,
            self.log_scale,
            self.bias1,
            self.bias2,
            self.slot_bias,
            step_k1=self._step_k1_counts,
            step_k2=self._step_k2_counts,
            step_slot=self._step_slot_counts,
            win_slot=self._window_slot_counts,
            record_stats=do_stats,
            cand_m=self.cand_m,
            topk=self.topk,
            eps=1e-6,
        )

        if (not do_stats) and diag_out is not None:
            flat_slot = top_idx.reshape(-1)
            sc = diag_out.get("pkm_eval_slot_counts")
            if sc is None:
                sc = torch.zeros(self.n_slots, dtype=torch.long, device=h.device)
                diag_out["pkm_eval_slot_counts"] = sc
            sc.scatter_add_(0, flat_slot.detach(), torch.ones_like(flat_slot, dtype=torch.long))

        # 4. 无 [N, topk, V] 物化 L2 常驻加权 Gather + SwiGLU
        mem_act = pkm_gather_swiglu_nvrtc(
            self.values.weight,
            top_idx,
            attn_w,
            self.v_gate(h_norm),
        )

        # 5. out_norm 严格置于门控 g 之内，防缩放抵消 + 残差写回
        out_flat = pkm_outnorm_gate_res_nvrtc(
            self.v_out(mem_act),
            self.out_norm.weight,
            h_flat,
            g,
            init_scale=self.out_norm.init_scale,
            eps=self.out_norm.eps,
        )

        if diag_out is not None:
            g_mean = float(g.mean().item())
            if stage == "prelude":
                diag_out["pkm_gate_prelude"] = g_mean
            else:
                diag_out.setdefault("pkm_gate_core", []).append(g_mean)
                q_cat = torch.cat(
                    [
                        q1.transpose(0, 1).reshape(N, H * self.key_dim),
                        q2.transpose(0, 1).reshape(N, H * self.key_dim),
                    ],
                    dim=-1,
                ).detach()
                diag_out.setdefault("pkm_core_queries", []).append(q_cat)

        return out_flat.reshape(B, T, d)


class V3DynPKM(DynPKM):
    """v0.3.0 / v0.4.0 极速 DynPKM 子类：BF16 影子权重 + dw_accum + return_h_norm + BF16 TC 两级路由。"""

    _pkm_shadow_specs = _V3_PKM_SHADOW_SPECS

    def _shadow_linear(
        self,
        lin: nn.Linear,
        buf_name: str,
        ver_attr: str,
        x: torch.Tensor,
        *,
        dw_accum: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if (
            (not getattr(lin, "use_fp8", False))
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and lin.weight.dtype != x.dtype
        ):
            ws = _sync_bf16_tensor_shadow(self, buf_name, ver_attr, lin.weight, x.dtype, only_if_stale=True)
            if ws is not None:
                bs = None
                if lin.bias is not None:
                    bs = lin.bias if lin.bias.dtype == x.dtype else lin.bias.to(dtype=x.dtype)
                if not torch.is_grad_enabled():
                    return F.linear(x, ws, bs)
                return _BF16ShadowLinearFn.apply(x, lin.weight, lin.bias, ws, bs, dw_accum)
        return lin(x)

    def forward(
        self,
        h: torch.Tensor,
        *,
        delta_h_feat: torch.Tensor | None = None,
        stage: str = "prelude",
        diag_out: dict[str, Any] | None = None,
        record_stats: bool = True,
        dw_accums: dict[str, dict[str, Any]] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, d = h.shape
        N = B * T
        H = self.n_heads
        h_flat = h.reshape(N, d)
        dh_flat = None if delta_h_feat is None else delta_h_feat.reshape(N, d)
        do_stats = bool(record_stats and self.training and torch.is_grad_enabled())
        use_masked_stats = bool(do_stats and valid_mask is not None)
        kernel_record_stats = bool(do_stats and valid_mask is None)

        # 1. 融合 RMSNorm(h) + 独立 h_norm（免 SliceBackward0）+ r_in[N, 2*d] + FP32 read_gate sigmoid
        if _PKM_PREP_HAS_RETURN_H_NORM:
            r_in, h_norm, g = pkm_prep_input_nvrtc(
                h_flat, dh_flat, self.read_gate.weight, self.read_gate.bias, return_h_norm=True
            )
        else:
            r_in, g = pkm_prep_input_nvrtc(
                h_flat, dh_flat, self.read_gate.weight, self.read_gate.bias
            )
            h_norm = r_in[:, :d]

        # 2. BF16 影子 Q 投影 + 融合去中心/L2-norm/转置输出 (q1, q2) [H, N, key_dim]
        q_raw = self._shadow_linear(
            self.q_proj, "_q_proj_w_bf16", "_q_proj_w_bf16_ver", r_in,
            dw_accum=(None if dw_accums is None else dw_accums.get("q_proj")),
        )
        if stage == "prelude":
            q_mean = self.q_mean_pre
            step_q_sum = self._step_q_pre_sum
            step_q_cnt = self._step_q_pre_cnt
        else:
            q_mean = self.q_mean_core
            step_q_sum = self._step_q_core_sum
            step_q_cnt = self._step_q_core_cnt

        q1, q2 = pkm_center_l2norm_nvrtc(
            q_raw,
            q_mean,
            step_q_sum=(None if use_masked_stats else step_q_sum),
            step_q_cnt=(None if use_masked_stats else step_q_cnt),
            record_stats=kernel_record_stats,
            eps=1e-6,
        )
        if use_masked_stats and N > 0:
            with torch.no_grad():
                assert valid_mask is not None
                vm_b = valid_mask.detach().to(device=h.device, dtype=torch.bool).reshape(N)
                n_val = vm_b.float().sum()
                q_f = q_raw.detach().float().reshape(N, H, 2, self.key_dim)
                q_masked = torch.where(vm_b.view(N, 1, 1, 1), q_f, q_f.new_zeros(()))
                step_q_sum.add_(q_masked.sum(dim=0) / n_val.clamp_min(1.0))
                step_q_cnt.add_((n_val > 0.5).float())

        # 3. 融合 BF16 TC 两级无辅损均衡路由 + 稀疏反向（Stage-1 回退至 bmm + pkm_route_2level_nvrtc）
        if pkm_score_route_2level_nvrtc is not None:
            top_idx, attn_w = pkm_score_route_2level_nvrtc(
                q1,
                q2,
                self.k1,
                self.k2,
                self.log_scale,
                self.bias1,
                self.bias2,
                self.slot_bias,
                cand_m=self.cand_m,
                k_per_head=self.k_per_head,
                step_k1_counts=(None if use_masked_stats else self._step_k1_counts),
                step_k2_counts=(None if use_masked_stats else self._step_k2_counts),
                step_slot_counts=(None if use_masked_stats else self._step_slot_counts),
                window_slot_counts=(None if use_masked_stats else self._window_slot_counts),
                record_stats=kernel_record_stats,
                force_eager=False,
            )
        else:
            k1 = F.normalize(self.k1.float(), dim=-1, eps=1e-6)
            k2 = F.normalize(self.k2.float(), dim=-1, eps=1e-6)
            s1_raw = torch.bmm(q1, k1.transpose(1, 2))
            s2_raw = torch.bmm(q2, k2.transpose(1, 2))
            top_idx, attn_w = pkm_route_2level_nvrtc(
                s1_raw,
                s2_raw,
                self.log_scale,
                self.bias1,
                self.bias2,
                self.slot_bias,
                step_k1=(None if use_masked_stats else self._step_k1_counts),
                step_k2=(None if use_masked_stats else self._step_k2_counts),
                step_slot=(None if use_masked_stats else self._step_slot_counts),
                win_slot=(None if use_masked_stats else self._window_slot_counts),
                record_stats=kernel_record_stats,
                cand_m=self.cand_m,
                topk=self.topk,
                eps=1e-6,
            )

        if use_masked_stats and N > 0:
            with torch.no_grad():
                assert valid_mask is not None
                vm_b = valid_mask.detach().to(device=h.device, dtype=torch.bool).reshape(N)
                vm_tok = vm_b.unsqueeze(1).expand(N, self.topk).reshape(-1)
                vm_f = vm_tok.to(dtype=torch.float32)
                vm_l = vm_tok.to(dtype=torch.long)
                top_idx_d = top_idx.detach()
                flat_slot = top_idx_d.reshape(-1)
                top_idx_h = top_idx_d.view(N, H, self.k_per_head)
                K = self.k_grid
                top_k1 = torch.div(top_idx_h, K, rounding_mode="floor")
                top_k2 = top_idx_h - top_k1 * K
                flat_k1 = (top_k1 + self._head_off).reshape(-1)
                flat_k2 = (top_k2 + self._head_off).reshape(-1)
                self._step_k1_counts.scatter_add_(0, flat_k1, vm_f)
                self._step_k2_counts.scatter_add_(0, flat_k2, vm_f)
                self._step_slot_counts.scatter_add_(0, flat_slot, vm_f)
                self._window_slot_counts.scatter_add_(0, flat_slot, vm_l)

        if (not do_stats) and diag_out is not None:
            flat_slot = top_idx.reshape(-1)
            sc = diag_out.get("pkm_eval_slot_counts")
            if sc is None:
                sc = torch.zeros(self.n_slots, dtype=torch.long, device=h.device)
                diag_out["pkm_eval_slot_counts"] = sc
            if valid_mask is None:
                sc.scatter_add_(0, flat_slot.detach(), torch.ones_like(flat_slot, dtype=torch.long))
            elif N > 0:
                vm_l = (
                    valid_mask.detach()
                    .to(device=h.device, dtype=torch.bool)
                    .reshape(N, 1)
                    .expand(N, self.topk)
                    .reshape(-1)
                    .to(dtype=torch.long)
                )
                sc.scatter_add_(0, flat_slot.detach(), vm_l)

        # 4. BF16 影子 v_gate + L2 常驻加权 Gather + SwiGLU
        vg = self._shadow_linear(
            self.v_gate, "_v_gate_w_bf16", "_v_gate_w_bf16_ver", h_norm,
            dw_accum=(None if dw_accums is None else dw_accums.get("v_gate")),
        )
        mem_act = pkm_gather_swiglu_nvrtc(
            self.values.weight,
            top_idx,
            attn_w,
            vg,
        )

        # 5. BF16 影子 v_out + out_norm 门控残差
        vo = self._shadow_linear(
            self.v_out, "_v_out_w_bf16", "_v_out_w_bf16_ver", mem_act,
            dw_accum=(None if dw_accums is None else dw_accums.get("v_out")),
        )
        out_flat = pkm_outnorm_gate_res_nvrtc(
            vo,
            self.out_norm.weight,
            h_flat,
            g,
            init_scale=self.out_norm.init_scale,
            eps=self.out_norm.eps,
        )

        if diag_out is not None:
            g_mean = float(g.mean().item())
            if stage == "prelude":
                diag_out["pkm_gate_prelude"] = g_mean
            else:
                diag_out.setdefault("pkm_gate_core", []).append(g_mean)
                q_cat = torch.cat(
                    [
                        q1.transpose(0, 1).reshape(N, H * self.key_dim),
                        q2.transpose(0, 1).reshape(N, H * self.key_dim),
                    ],
                    dim=-1,
                ).detach()
                diag_out.setdefault("pkm_core_queries", []).append(q_cat)

        return out_flat.reshape(B, T, d)


__all__ = [
    "DynPKM",
    "V3DynPKM",
    "_PKM_PREP_HAS_RETURN_H_NORM",
    "pkm_score_route_2level_nvrtc",
]
