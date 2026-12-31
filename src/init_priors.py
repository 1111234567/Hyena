# -*- coding: utf-8 -*-
"""Loop-Omni v0.4.0 冷启动手写结构先验（零外部 LLM、零验证泄漏、零额外参数/FLOPs）。

提供两项经 RTX 4060 Ti 1,500 步受控消融实证的冷启动初始化先验：
1. `apply_vocab_stat_prior` (`A0_stat`):
   纯训练集闭式词频 + Shifted-PPMI SVD 词表几何初始化。
   - 仅读训练分区 token（`.npy` 严守 `< val_start`，`mm_v3` 严守 `split="train"` 文档范围），零验证泄漏；
   - 严格跳过 SuperBPE-64k 控制/多模态槽位（`>= 65280`），原样保留其 `N(0, 0.02)` 初始化；
   - 在随机正交基中将前 `r <= min(128, d // 2)` 维以 `sqrt(0.5)*stat + sqrt(0.5)*noise` 混合，
     后半维度保留独立满秩高斯噪声，并精确对齐 `std = 0.02`；
   - DDP 下仅 `rank 0` 计算并写入，随后 `broadcast` 至全卡，杜绝 SVD 特征向量翻号分歧。

2. `apply_copy_induction_prior` (`A0_copy`):
   旋转不变双通道归纳/复制头先验（严格适配正版 Kimi Linear KDA `a_log + w_beta` 与 `3+4+1` 单金字塔）。
   - `prelude[-1]:h0`（`L2:h0`）与 `coda[-1]:h0`（`L7:h0`）：单层 KDA+ Delta-Rule 归纳头（`a_log=0, a_bias=-6.9 -> hl≈693 tok`, `beta≈0.88`）；
   - `prelude[0]:h1`（`L0:h1`）→ `model._slot_modules`（`L3:h1`）：跨层 SlotMHA 任意距离归纳链（需 `n_head >= 3`，`L0:h1` 快遗忘 1 步移位）；
   - lag-1 深度卷积核采用 `[0, 0, 0.99, 0.05]`（避免 `[0, 0, 1, 0]` 在 `t=0` 处 `||k_0|| = 0`
     触发 post-conv L2-norm `1/eps` 梯度尖峰，实测将 step-1 梯度范数从 `503` 压回 `~1.9`）；
   - 仅在冷启动（`not resume`）调用，0 额外参数、0 额外 FLOPs、与 Phase 3A 全网睡眠完全兼容。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from .mm_dataloader import (
    BOS_ID,
    DOC_INDEX_DTYPE,
    MOD_GROUP_TEXT,
    _normalize_mod_group,
    load_mm_shards_index,
)


DEFAULT_CONTROL_TOKEN_START = BOS_ID  # 65280: SuperBPE-64k [65280..65535] 为 256 个原生控制/多模态槽


def sample_train_tokens_for_stat_prior(
    data: dict[str, Any],
    *,
    sample_tokens: int = 16_000_000,
) -> np.ndarray:
    """严格仅从训练集分区采样至多 `sample_tokens` 个 token（支持 `.npy` 分片与 `mm_v3`）。"""
    target = max(1, int(sample_tokens))
    chunks: list[np.ndarray] = []
    collected = 0

    # 1) 编码后的多文件 .npy 流（严格止于 val_start）
    if data.get("kind") == "encoded" and data.get("files"):
        files = [Path(f) for f in data["files"]]
        val_start = data.get("val_start")
        val_fi = int(val_start[0]) if val_start is not None else len(files)
        val_off = int(val_start[1]) if val_start is not None else 0
        for fi, fp in enumerate(files):
            if fi > val_fi or collected >= target:
                break
            arr = np.load(fp, mmap_mode="r")
            limit = min(len(arr), val_off) if fi == val_fi else len(arr)
            if limit <= 0:
                continue
            take = min(limit, target - collected)
            chunks.append(np.asarray(arr[:take], dtype=np.int64))
            collected += take
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.int64)

    # 2) 旧式单文件 train_path (.npy)
    if data.get("train_path"):
        arr = np.load(Path(data["train_path"]), mmap_mode="r")
        take = min(len(arr), target)
        return np.asarray(arr[:take], dtype=np.int64) if take > 0 else np.zeros((0,), dtype=np.int64)

    # 3) 多模态二进制分片 mm_v3（严格沿用 MMShardedDataset split="train" 文档切分）
    derived_dir = data.get("derived_dir")
    if derived_dir is not None:
        root = Path(derived_dir)
        shards_json = root / "shards.json"
        if shards_json.is_file():
            index = load_mm_shards_index(root, require_gate=False)
            shard_metas = sorted(index["shards"], key=lambda m: int(m["shard"]))
            val_cut = index.get("val_cut") or {}
            val_start_doc = int(val_cut.get("val_start_doc", 0)) if val_cut else 0

            # 计算与 MMShardedDataset(split="train") 严格逐位一致的各分片训练文档区间 [0, hi)
            train_ranges: list[tuple[int, dict[str, Any]]] = []
            g_cursor = 0
            for sm in shard_metas:
                nd = int(sm["docs"])
                g_lo = g_cursor
                g_cursor += nd
                if "val_start_doc_local" in sm:
                    hi = max(0, min(nd, int(sm["val_start_doc_local"])))
                elif val_cut:
                    hi = max(0, min(nd, val_start_doc - g_lo))
                else:
                    hi = nd
                if hi > 0:
                    train_ranges.append((hi, sm))

            # 优先读纯文本池分片（无视觉/音频占位符），不足再补混合分片
            def _shard_prio(item: tuple[int, dict[str, Any]]) -> tuple[int, int]:
                mg = _normalize_mod_group(item[1].get("mod_group"))
                prio = 0 if mg == MOD_GROUP_TEXT else (1 if mg is None else 2)
                return (prio, int(item[1]["shard"]))

            train_ranges.sort(key=_shard_prio)
            for hi, sm in train_ranges:
                if collected >= target:
                    break
                s_dir = root / str(sm["dir"])
                files_meta = sm.get("files") or {}

                def _resolve(key: str, default_name: str) -> Path:
                    ent = files_meta.get(key)
                    if isinstance(ent, dict) and ent.get("path"):
                        return root / str(ent["path"])
                    return s_dir / default_name

                tok_path = _resolve("tokens", "tokens.bin")
                doc_path = _resolve("doc_index", "doc_index.bin")
                n_tok = int(sm["tokens"])
                n_doc = int(sm["docs"])
                if n_tok <= 0 or n_doc <= 0 or (not tok_path.is_file()) or (not doc_path.is_file()):
                    continue
                di_mm = np.memmap(doc_path, dtype=DOC_INDEX_DTYPE, mode="r", shape=(n_doc,))
                try:
                    last_rec = di_mm[hi - 1]
                    tok_end = min(n_tok, int(last_rec["tok_start"]) + int(last_rec["tok_len"]))
                finally:
                    if getattr(di_mm, "_mmap", None) is not None:
                        di_mm._mmap.close()
                if tok_end <= 0:
                    continue
                take = min(tok_end, target - collected)
                tok_mm = np.memmap(tok_path, dtype=np.uint16, mode="r", shape=(n_tok,))
                try:
                    chunks.append(np.asarray(tok_mm[:take], dtype=np.int64))
                finally:
                    if getattr(tok_mm, "_mmap", None) is not None:
                        tok_mm._mmap.close()
                collected += take
            return np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.int64)

    return np.zeros((0,), dtype=np.int64)


def compute_vocab_stat_matrix(
    tokens_np: np.ndarray,
    vocab_size: int,
    device: torch.device,
    *,
    control_start: int = DEFAULT_CONTROL_TOKEN_START,
    k_ctx: int = 1024,
    svd_rank: int = 127,
) -> tuple[torch.Tensor, int]:
    """从训练集 token 序列计算 `[n_active, 1 + eff_rank]` 词频 + Shifted-PPMI SVD 几何特征。

    仅统计 `[0, n_active)` 活跃普通词位（对 SuperBPE-64k 自动跳过 `>= 65280` 的 256 个控制槽）。
    返回 `(stat_mat_cpu_fp32, n_active)`。
    """
    V = int(vocab_size)
    n_active = min(V, int(control_start)) if V >= 65536 else V
    if n_active <= 2 or tokens_np.size < 16:
        return torch.empty((n_active, 0), dtype=torch.float32), n_active

    valid_toks = tokens_np[(tokens_np >= 0) & (tokens_np < n_active)]
    if valid_toks.size < 16:
        return torch.empty((n_active, 0), dtype=torch.float32), n_active

    counts = np.bincount(valid_toks, minlength=n_active).astype(np.float64)
    total = float(counts.sum())
    p_w_np = (counts + 1.0) / (total + float(n_active))

    eff_k_ctx = min(int(k_ctx), n_active)
    eff_svd_rank = min(int(svd_rank), max(1, eff_k_ctx - 1), max(1, n_active - 1))

    top_ctx = np.argsort(-counts)[:eff_k_ctx]
    ctx_map = np.full(n_active, -1, dtype=np.int32)
    ctx_map[top_ctx] = np.arange(eff_k_ctx, dtype=np.int32)

    tok_t = torch.from_numpy(tokens_np).to(device=device, dtype=torch.int64)
    ctx_map_t = torch.from_numpy(ctx_map).to(device=device)
    cooc = torch.zeros((n_active, eff_k_ctx), dtype=torch.float32, device=device)

    for offset in (-2, -1, 1, 2):
        if offset > 0:
            src = tok_t[:-offset]
            dst_raw = tok_t[offset:]
        else:
            src = tok_t[-offset:]
            dst_raw = tok_t[:offset]
        in_range = (src >= 0) & (src < n_active) & (dst_raw >= 0) & (dst_raw < n_active)
        if not bool(in_range.any().item()):
            continue
        src_v = src[in_range]
        dst_c = ctx_map_t[dst_raw[in_range]]
        hit = dst_c >= 0
        if not bool(hit.any().item()):
            continue
        lin = src_v[hit] * eff_k_ctx + dst_c[hit].long()
        ones = torch.ones(1, dtype=torch.float32, device=device).expand_as(lin)
        cooc.view(-1).scatter_add_(0, lin, ones)

    p_w = torch.from_numpy(p_w_np).to(device=device, dtype=torch.float32)
    p_c = p_w[torch.from_numpy(top_ctx).to(device=device)]
    denom = float(max(1, 4 * int(tokens_np.size)))
    p_wc = cooc / denom
    pmi = torch.log((p_wc + 1e-12) / (p_w[:, None] * p_c[None, :] + 1e-12))
    ppmi = (pmi - math.log(2.0)).clamp_min(0.0)

    log_freq = torch.log(p_w).unsqueeze(1)
    lf_std = float(log_freq.std().item())
    log_freq = (log_freq - log_freq.mean()) / (lf_std if lf_std > 1e-6 else 1.0)

    if float(ppmi.abs().max().item()) > 1e-7 and eff_svd_rank >= 1:
        U_s, S_s, _ = torch.svd_lowrank(ppmi, q=eff_svd_rank, niter=4)
        emb_svd = U_s * S_s.clamp_min(0.0).sqrt().unsqueeze(0)
        col_std = emb_svd.std(dim=0, keepdim=True)
        emb_svd = torch.where(
            col_std > 1e-6,
            (emb_svd - emb_svd.mean(dim=0, keepdim=True)) / col_std.clamp_min(1e-6),
            torch.zeros_like(emb_svd),
        )
        stat_mat = torch.cat([log_freq, emb_svd], dim=1).detach().cpu()
        del U_s, S_s, emb_svd
    else:
        stat_mat = log_freq.detach().cpu()

    del tok_t, ctx_map_t, cooc, p_w, p_c, p_wc, pmi, ppmi, log_freq
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stat_mat, n_active


def apply_vocab_stat_prior(
    model: torch.nn.Module,
    data: dict[str, Any],
    *,
    device: torch.device,
    dist_ctx: Any = None,
    stat_energy_frac: float = 0.5,
    sample_tokens: int = 16_000_000,
    control_start: int = DEFAULT_CONTROL_TOKEN_START,
    seed: int = 20260402,
) -> dict[str, Any]:
    """对 `model.wte.weight` 应用 `A0_stat`（纯训练集词频 + Shifted-PPMI SVD 词表几何先验）。

    - DDP 下仅 rank 0 计算并写入 `wte.weight`，然后 `broadcast` 同步至全卡（防 SVD 翻号）；
    - 严格保留 `[n_active : V]` 的 256 个 SuperBPE-64k 控制/多模态槽原值不变。
    """
    wte = getattr(model, "wte", None)
    if wte is None or not hasattr(wte, "weight"):
        return {"kind": "a0_stat_skipped", "reason": "no_wte"}

    is_dist = bool(dist_ctx is not None and getattr(dist_ctx, "distributed", False))
    is_main = True if (dist_ctx is None) else bool(getattr(dist_ctx, "is_main", True))

    V, d = int(wte.weight.shape[0]), int(wte.weight.shape[1])
    n_active = min(V, int(control_start)) if V >= 65536 else V
    max_stat_dims = max(1, min(128, d // 2))

    info: dict[str, Any] = {
        "kind": "a0_stat_ppmi_svd",
        "vocab_size": V,
        "active_vocab": n_active,
        "protected_control_slots": V - n_active,
        "stat_energy_frac": float(stat_energy_frac),
        "applied": False,
    }

    if is_main:
        toks_np = sample_train_tokens_for_stat_prior(data, sample_tokens=sample_tokens)
        info["sampled_tokens"] = int(toks_np.size)
        stat_mat, n_active = compute_vocab_stat_matrix(
            toks_np,
            V,
            device,
            control_start=control_start,
            k_ctx=1024,
            svd_rank=max(1, max_stat_dims - 1),
        )
        r = min(int(stat_mat.size(1)), max_stat_dims)
        info["stat_dims"] = r
        if r > 0 and n_active > 0:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            U, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float32))
            U = U.to(device=wte.weight.device)
            with torch.no_grad():
                w0 = wte.weight.detach()[:n_active].float()
                w0_std = max(float(w0.std().item()), 1e-6)
                w0_u = (w0 / w0_std) @ U
                s_gpu = stat_mat[:, :r].to(device=wte.weight.device, dtype=torch.float32)
                a = math.sqrt(float(stat_energy_frac))
                b = math.sqrt(max(0.0, 1.0 - float(stat_energy_frac)))
                blended_u = w0_u.clone()
                blended_u[:, :r] = a * s_gpu + b * w0_u[:, :r]
                w_new = (blended_u @ U.T) * 0.02
                w_new_std = max(float(w_new.std().item()), 1e-6)
                w_new = w_new * (0.02 / w_new_std)
                wte.weight.data[:n_active].copy_(w_new.to(dtype=wte.weight.dtype))
                info["wte_active_std"] = round(float(wte.weight.data[:n_active].float().std().item()), 6)
                info["applied"] = True

    if is_dist and dist.is_available() and dist.is_initialized():
        dist.broadcast(wte.weight.data, src=0)
        obj_list = [info]
        dist.broadcast_object_list(obj_list, src=0)
        info = obj_list[0]

    if hasattr(model, "refresh_bf16_shadows"):
        model.refresh_bf16_shadows()
    return info


def apply_copy_induction_prior(
    model: torch.nn.Module,
    *,
    dist_ctx: Any = None,
    seed: int = 20260401,
) -> dict[str, Any]:
    """对 `LoopOmniV4Model` 应用 `A0_copy`（旋转不变双通道 KDA+ / SlotMHA 归纳复制先验）。

    关键稳定性修复：lag-1 深度卷积核采用 `[0, 0, 0.99, 0.05]`（留 `0.05` 当前词地板），
    彻底消除文档首词 `t=0` 时 `||k_0|| = 0` 导致的 post-conv L2-norm `1/eps` 梯度尖峰。
    """
    from .loop_omni_v4 import KDAPlusAttentionV4, LoopOmniV4Model, SlotPyramidAttentionV4

    if not isinstance(model, LoopOmniV4Model):
        raise TypeError(f"apply_copy_induction_prior 仅支持 LoopOmniV4Model，得到 {type(model).__name__}")

    d = int(model.cfg.n_embd)
    H = int(model.cfg.n_head)
    dh = int(model.cfg.head_dim)
    n_eff = max(1, int(model.cfg.n_eff_layers))
    res_std = 0.02 / math.sqrt(2.0 * n_eff)
    dev = model.wte.weight.device

    is_dist = bool(dist_ctx is not None and getattr(dist_ctx, "distributed", False))
    is_main = True if (dist_ctx is None) else bool(getattr(dist_ctx, "is_main", True))

    c_q = 0.02 * math.sqrt(float(d))
    c_o = res_std * math.sqrt(float(d))
    has_slot_chain = (H >= 3 and d >= 3 * dh)

    # 收集会被写入的参数以便 DDP 下由 rank 0 广播，确保全卡逐位一致
    kda_targets = [model.prelude[-1].attn, model.coda[-1].attn]
    slot_targets = list(model._slot_modules)
    touched_params: list[torch.nn.Parameter] = []
    for kda in kda_targets:
        if isinstance(kda, KDAPlusAttentionV4):
            touched_params.extend([
                kda.wq.weight, kda.wk.weight, kda.wv.weight, kda.wo.weight,
                kda.q_conv, kda.k_conv, kda.v_conv,
                kda.a_log, kda.a_bias, kda.w_n,
            ])
            if kda.w_beta.bias is not None:
                touched_params.append(kda.w_beta.bias)
    if has_slot_chain:
        l0 = model.prelude[0].attn
        if isinstance(l0, KDAPlusAttentionV4):
            touched_params.extend([
                l0.wq.weight, l0.wk.weight, l0.wv.weight, l0.wo.weight,
                l0.q_conv, l0.k_conv, l0.v_conv,
                l0.a_log, l0.a_bias,
            ])
            if l0.w_beta.bias is not None:
                touched_params.append(l0.w_beta.bias)
        for sm in slot_targets:
            if isinstance(sm, SlotPyramidAttentionV4):
                touched_params.extend([sm.wq.weight, sm.wk.weight, sm.wv.weight, sm.wo.weight])

    if is_main:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        U, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float32))
        U = U.to(device=dev)
        P0 = U[0:dh, :]  # [dh, d]

        lag0 = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
        # 留 0.05 当前词地板打破 t=0 零向量 L2-norm 1/eps 奇点，同时保留 99.75% lag-1 能量
        lag1_safe = torch.tensor([0.0, 0.0, 0.99, 0.05], device=dev, dtype=torch.float32)

        with torch.no_grad():
            # 1) 单层 KDA+ Delta-Rule 归纳头：prelude[-1]:h0 (L2:h0) & coda[-1]:h0 (L7:h0)
            s0 = slice(0, dh)
            for kda in kda_targets:
                assert isinstance(kda, KDAPlusAttentionV4)
                kda.wq.weight[s0, :].copy_((c_q * P0).to(dtype=kda.wq.weight.dtype))
                kda.wk.weight[s0, :].copy_((c_q * P0).to(dtype=kda.wk.weight.dtype))
                kda.wv.weight[s0, :].copy_((c_q * P0).to(dtype=kda.wv.weight.dtype))
                kda.wo.weight[:, s0].copy_((c_o * P0.T).to(dtype=kda.wo.weight.dtype))
                kda.q_conv[s0, 0, :].copy_(lag0.to(dtype=kda.q_conv.dtype))
                kda.k_conv[s0, 0, :].copy_(lag1_safe.to(dtype=kda.k_conv.dtype))
                kda.v_conv[s0, 0, :].copy_(lag0.to(dtype=kda.v_conv.dtype))
                kda.a_log[0] = 0.0
                kda.a_bias[s0] = -6.9  # softplus(-6.9) ≈ 0.001 -> hl ≈ 693 tok
                kda.w_n[0] = -6.0
                if kda.w_beta.bias is not None:
                    kda.w_beta.bias[0] = 2.0  # beta ≈ 0.8808（耦合 Delta-Rule 精确不动点）

            # 2) 跨层 SlotMHA 任意距离归纳链：prelude[0]:h1 (L0:h1 前移) -> model._slot_modules (L3:h1 复制)
            if has_slot_chain:
                P1 = U[dh : 2 * dh, :]
                Q1 = U[2 * dh : 3 * dh, :]
                s1 = slice(dh, 2 * dh)
                l0 = model.prelude[0].attn
                assert isinstance(l0, KDAPlusAttentionV4)
                l0.wq.weight[s1, :].copy_((c_q * P1).to(dtype=l0.wq.weight.dtype))
                l0.wk.weight[s1, :].copy_((c_q * P1).to(dtype=l0.wk.weight.dtype))
                l0.wv.weight[s1, :].copy_((c_q * P1).to(dtype=l0.wv.weight.dtype))
                l0.wo.weight[:, s1].copy_((c_o * Q1.T).to(dtype=l0.wo.weight.dtype))
                l0.q_conv[s1, 0, :].copy_(lag0.to(dtype=l0.q_conv.dtype))
                l0.k_conv[s1, 0, :].copy_(lag0.to(dtype=l0.k_conv.dtype))
                l0.v_conv[s1, 0, :].copy_(lag1_safe.to(dtype=l0.v_conv.dtype))
                l0.a_log[1] = math.log(16.0)
                l0.a_bias[s1] = 0.0  # -16 * softplus(0) ≈ -11.09 -> 纯 1 步移位
                if l0.w_beta.bias is not None:
                    l0.w_beta.bias[1] = 2.0

                for sm in slot_targets:
                    assert isinstance(sm, SlotPyramidAttentionV4)
                    sm.wq.weight[s1, :].copy_((c_q * P1).to(dtype=sm.wq.weight.dtype))
                    sm.wk.weight[s1, :].copy_((c_q * Q1).to(dtype=sm.wk.weight.dtype))
                    sm.wv.weight[s1, :].copy_((c_q * P1).to(dtype=sm.wv.weight.dtype))
                    sm.wo.weight[:, s1].copy_((c_o * P1.T).to(dtype=sm.wo.weight.dtype))

    if is_dist and dist.is_available() and dist.is_initialized():
        for p in touched_params:
            dist.broadcast(p.data, src=0)

    model.refresh_bf16_shadows()
    slot_ids = {id(sm) for sm in slot_targets}
    slot_labels = [
        f"{(n[:-5] if n.endswith('.attn') else n)}:h1"
        for n, m in model.named_modules()
        if id(m) in slot_ids
    ]
    return {
        "kind": "a0_copy_rotation_invariant",
        "kda_induction_layers": [f"prelude.{len(model.prelude) - 1}:h0", f"coda.{len(model.coda) - 1}:h0"],
        "slot_induction_chain": (f"prelude.0:h1 -> {' + '.join(slot_labels)}" if (has_slot_chain and slot_labels) else None),
        "lag1_conv_kernel": [0.0, 0.0, 0.99, 0.05],
        "c_q": round(c_q, 6),
        "c_o": round(c_o, 6),
    }


__all__ = [
    "DEFAULT_CONTROL_TOKEN_START",
    "sample_train_tokens_for_stat_prior",
    "compute_vocab_stat_matrix",
    "apply_vocab_stat_prior",
    "apply_copy_induction_prior",
]
