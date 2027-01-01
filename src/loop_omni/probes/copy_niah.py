# -*- coding: utf-8 -*-
"""统一复制（Copy）与多跳针检索（1-hop / 2-hop NIAH）探针库。

核心工程防偏置设计：
1. **严格 4 相位均衡（``copy_real32`` / ``copy_gap24`` / ``copy_gap120``）**：
   每个任务严格按 ``phase ∈ {0, 1, 2, 3}`` 等量构造起点偏移，使待评估目标位在
   ``pos % 4 ∈ {0, 1, 2, 3}`` 上精确 25%/25%/25%/25% 均衡，彻底杜绝固定 4 词网格偏置
   （保障 v0.4.0 逐词流与 v0.5.0 ``K=4`` 块打包范式的严格公平对比）。
2. **3-shot 上下文 ``2-hop NIAH (A→B→C)`` 与 ``1-hop NIAH``**：
   默认 ``T = 1024``，目标事实 ``pos(A→B) ≈ 120``、``pos(B→C) ≈ 420``、``query ≈ 780``，
   全部目标锚点间距严格 ``> W_local = 64`` 杜绝近窗作弊；内置 3 组同格式上下文演示消除
   基座模型零样本格式漂移；原生支持 ``R = 1 → 4`` 深度增益扫描，返回 2-hop NLL、
   Top-1 / Top-5 Acc 与深度净增益。
"""
from __future__ import annotations

from collections.abc import Sequence
import inspect
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..spec import call_with_supported_kwargs
from .val_bpb import _unpack_forward_output

DEFAULT_LOCAL_WINDOW = 64


def _infer_model_device(model: torch.nn.Module, device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _infer_vocab_size(
    model: torch.nn.Module,
    *,
    vocab_size: int | None = None,
    cfg: Any = None,
    bundle: Any = None,
) -> int:
    if vocab_size is not None and int(vocab_size) > 0:
        return int(vocab_size)
    if bundle is not None:
        tb = getattr(bundle, "token_bytes", None)
        if torch.is_tensor(tb) and tb.numel() > 0:
            return int(tb.numel())
        tok = getattr(bundle, "tokenizer", None)
        if tok is not None and getattr(tok, "vocab_size", None):
            return int(tok.vocab_size)
    if cfg is not None:
        m_cfg = getattr(cfg, "model", cfg)
        vs = getattr(m_cfg, "vocab_size", None)
        if vs:
            return int(vs)
    for attr in ("vocab_size",):
        vs = getattr(model, attr, None)
        if isinstance(vs, int) and vs > 0:
            return vs
    m_cfg = getattr(model, "cfg", None)
    if m_cfg is not None and getattr(m_cfg, "vocab_size", None):
        return int(m_cfg.vocab_size)
    for emb_name in ("wte", "embed", "tok_embeddings", "lm_head"):
        sub = getattr(model, emb_name, None)
        w = getattr(sub, "weight", None)
        if torch.is_tensor(w) and w.ndim >= 2:
            return int(w.size(0))
    raise ValueError("无法自动推断 vocab_size，请显式传入 vocab_size 或 cfg / bundle")


def _forward_logits_compat(
    model: torch.nn.Module,
    x: torch.Tensor,
    *,
    loop_steps: int | None = None,
    forward_params: set[str] | None = None,
) -> torch.Tensor:
    """统一前向调用获取 ``logits [B, T, V]``（自动透传 ``reset_mask/doc_id/loop_steps``）。"""
    if forward_params is None:
        try:
            forward_params = set(inspect.signature(model.forward).parameters)
        except (TypeError, ValueError):
            forward_params = set()
    kw: dict[str, Any] = {}
    if loop_steps is not None and "loop_steps" in forward_params:
        kw["loop_steps"] = int(loop_steps)
    if "reset_mask" in forward_params:
        rst = torch.zeros_like(x, dtype=torch.bool)
        rst[:, 0] = True
        kw["reset_mask"] = rst
    if "doc_id" in forward_params:
        kw["doc_id"] = torch.zeros_like(x, dtype=torch.int32)
    if "record_stats" in forward_params:
        kw["record_stats"] = False
    if "enable_multimodal" in forward_params:
        kw["enable_multimodal"] = False
    logits, _ = _unpack_forward_output(model(x, **kw))
    if logits is None:
        raise RuntimeError("模型前向返回 logits=None，无法计算 Copy / NIAH 逐位 logits")
    return logits


def _extract_real_token_pool(
    val_tokens: torch.Tensor | Sequence[int] | None = None,
    val_batches: Any = None,
    bundle: Any = None,
) -> np.ndarray | None:
    """从显式 ``val_tokens`` / ``val_batches`` / ``bundle`` 提取真实文本 token 序列供 ``copy_real32`` 使用。"""
    if val_tokens is not None:
        if torch.is_tensor(val_tokens):
            arr = val_tokens.detach().cpu().reshape(-1).numpy().astype(np.int64)
        else:
            arr = np.asarray(list(val_tokens), dtype=np.int64).reshape(-1)
        arr = arr[arr >= 0]
        return arr if arr.size >= 64 else None

    chunks: list[np.ndarray] = []
    if val_batches is None and bundle is not None and getattr(bundle, "val_loader", None) is not None:
        try:
            val_batches = bundle.take_val_batches(2, 4)
        except Exception:
            val_batches = None

    if val_batches is not None:
        for b in val_batches:
            if isinstance(b, dict):
                t = b.get("tokens")
                mod = b.get("modality_id")
                if torch.is_tensor(t):
                    if torch.is_tensor(mod):
                        valid = (mod == 0) & (t >= 0)
                        vals = t[valid].detach().cpu().numpy().astype(np.int64)
                    else:
                        vals = t.detach().cpu().reshape(-1).numpy().astype(np.int64)
                    if vals.size > 0:
                        chunks.append(vals)
            elif isinstance(b, (tuple, list)) and len(b) >= 1 and torch.is_tensor(b[0]):
                vals = b[0].detach().cpu().reshape(-1).numpy().astype(np.int64)
                if vals.size > 0:
                    chunks.append(vals)

    if not chunks:
        return None
    merged = np.concatenate(chunks, axis=0)
    merged = merged[merged >= 0]
    return merged if merged.size >= 64 else None


def _build_copy_samples(
    *,
    task_name: str,
    vocab_size: int,
    span_len: int,
    gap: int,
    cue_len: int,
    n_samples_per_phase: int,
    seed: int,
    bos_id: int = 0,
    real_pool: np.ndarray | None = None,
) -> dict[str, Any]:
    """构造严格 4 相位均衡的复制任务数据集（每个 phase ∈ {0, 1, 2, 3} 精确等量）。

    序列布局（预测位置 ``y[t] = seq[t + 1]``）：
        ``[BOS] + prefix(base_prefix + phase) + span + gap_distractors + span``
    记第二遍 ``span`` 起点为 ``s2 = 1 + base_prefix + phase + span_len + gap``，
    评估目标为第二遍 ``span[cue_len:]`` 对应的预测位 ``t ∈ [s2 + cue_len - 1, s2 + span_len - 2]``。
    因 ``phase`` 在 ``{0, 1, 2, 3}`` 上严格等量，起始相位与全体目标位相位均严格 25% 均衡。
    """
    if vocab_size < 16:
        raise ValueError(f"copy 探针要求 vocab_size >= 16，得到 {vocab_size}")
    if span_len <= cue_len or cue_len < 1:
        raise ValueError(f"非法 span_len={span_len}, cue_len={cue_len}")
    if n_samples_per_phase < 1:
        raise ValueError(f"n_samples_per_phase 必须 >= 1，得到 {n_samples_per_phase}")

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    lo_tok = min(4, vocab_size - 8)
    hi_tok = vocab_size
    base_prefix = 8
    max_phase = 3
    # 统一补齐长度以便批处理（每个样本有效评估位严格由 eval_positions 定位）
    seq_total = 1 + base_prefix + max_phase + span_len + gap + span_len + 1  # +1 供 (x, y) 移位
    n_total = 4 * int(n_samples_per_phase)

    x_np = np.empty((n_total, seq_total - 1), dtype=np.int64)
    y_np = np.empty((n_total, seq_total - 1), dtype=np.int64)
    eval_mask = np.zeros((n_total, seq_total - 1), dtype=np.bool_)
    start_phase_counts = [0, 0, 0, 0]
    target_phase_counts = [0, 0, 0, 0]
    used_real = False

    for idx in range(n_total):
        phase = idx % 4
        prefix_len = base_prefix + phase
        full_seq = rng.integers(lo_tok, hi_tok, size=(seq_total,), dtype=np.int64)
        full_seq[0] = int(bos_id) % vocab_size

        if task_name == "copy_real32" and real_pool is not None and real_pool.size >= span_len + gap + 4:
            used_real = True
            max_off = int(real_pool.size) - span_len
            off_s = int(rng.integers(0, max_off + 1))
            span = real_pool[off_s : off_s + span_len] % vocab_size
            # 从另一处截取真实干扰段，避免干扰段恰好等于 span
            off_g = int(rng.integers(0, max(1, int(real_pool.size) - gap)))
            distractor = real_pool[off_g : off_g + gap] % vocab_size
        else:
            if task_name == "copy_real32":
                # 无真实文本时采用确定性 Zipf 风格低熵频谱模拟真实语料分布
                pool_hi = min(hi_tok, max(lo_tok + 16, lo_tok + (hi_tok - lo_tok) // 4))
                span = rng.integers(lo_tok, pool_hi, size=(span_len,), dtype=np.int64)
                distractor = rng.integers(lo_tok, hi_tok, size=(gap,), dtype=np.int64)
            else:
                span = rng.integers(lo_tok, hi_tok, size=(span_len,), dtype=np.int64)
                distractor = rng.integers(lo_tok, hi_tok, size=(gap,), dtype=np.int64)

        s1 = 1 + prefix_len
        g_start = s1 + span_len
        s2 = g_start + gap
        full_seq[s1 : s1 + span_len] = span
        full_seq[g_start : g_start + gap] = distractor
        full_seq[s2 : s2 + span_len] = span

        x_np[idx] = full_seq[:-1]
        y_np[idx] = full_seq[1:]

        # 位置 t 的 logits 预测 full_seq[t + 1]，故预测 span[cue_len:] 对应 t ∈ [s2 + cue_len - 1, s2 + span_len - 1)
        eval_lo = s2 + cue_len - 1
        eval_hi = s2 + span_len - 1
        eval_mask[idx, eval_lo:eval_hi] = True
        start_phase_counts[eval_lo % 4] += 1
        for pos in range(eval_lo, eval_hi):
            target_phase_counts[pos % 4] += 1

    return {
        "x": torch.from_numpy(x_np),
        "y": torch.from_numpy(y_np),
        "eval_mask": torch.from_numpy(eval_mask),
        "start_phase_counts": start_phase_counts,
        "target_phase_counts": target_phase_counts,
        "n_samples": n_total,
        "n_targets": int(eval_mask.sum()),
        "span_len": int(span_len),
        "gap": int(gap),
        "cue_len": int(cue_len),
        "used_real_source": bool(used_real),
    }


@torch.no_grad()
def evaluate_copy_probe(
    model: torch.nn.Module,
    *,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    val_batches: Any = None,
    val_tokens: torch.Tensor | Sequence[int] | None = None,
    bundle: Any = None,
    cfg: Any = None,
    n_samples_per_phase: int = 4,
    seed: int = 20260410,
    tasks: Sequence[str] = ("copy_real32", "copy_gap24", "copy_gap120"),
    loop_steps: int | None = None,
    eval_batch_size: int = 4,
) -> dict[str, Any]:
    """评估 ``copy_real32``、``copy_gap24``、``copy_gap120``（严格 4 相位均衡），返回 NLL 与 Top-1 Acc。"""
    dev = _infer_model_device(model, device)
    V = _infer_vocab_size(model, vocab_size=vocab_size, cfg=cfg, bundle=bundle)
    real_pool = _extract_real_token_pool(val_tokens=val_tokens, val_batches=val_batches, bundle=bundle)
    bos_id = int(getattr(getattr(bundle, "tokenizer", None), "bos_id", 0)) if bundle is not None else 0

    task_specs: dict[str, dict[str, int]] = {
        "copy_real32": {"span_len": 32, "gap": 32, "cue_len": 4, "seed_off": 11},
        "copy_gap24": {"span_len": 16, "gap": 24, "cue_len": 4, "seed_off": 23},
        "copy_gap120": {"span_len": 16, "gap": 120, "cue_len": 4, "seed_off": 37},
    }

    was_training = bool(model.training)
    model.eval()
    f_params: set[str] | None = None
    try:
        f_params = set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        f_params = set()

    out: dict[str, Any] = {}
    details: dict[str, Any] = {}
    all_balanced = True

    try:
        for tname in tasks:
            if tname not in task_specs:
                raise ValueError(f"未知 copy 子任务 {tname!r}，可选: {sorted(task_specs)}")
            sp = task_specs[tname]
            ds = _build_copy_samples(
                task_name=tname,
                vocab_size=V,
                span_len=sp["span_len"],
                gap=sp["gap"],
                cue_len=sp["cue_len"],
                n_samples_per_phase=n_samples_per_phase,
                seed=int(seed) + sp["seed_off"],
                bos_id=bos_id,
                real_pool=real_pool,
            )
            x_all: torch.Tensor = ds["x"]
            y_all: torch.Tensor = ds["y"]
            m_all: torch.Tensor = ds["eval_mask"]

            tot_nll = 0.0
            tot_correct = 0
            tot_cnt = 0
            bs = max(1, int(eval_batch_size))
            for s in range(0, int(x_all.size(0)), bs):
                xb = x_all[s : s + bs].to(dev)
                yb = y_all[s : s + bs].to(dev)
                mb = m_all[s : s + bs].to(dev)
                logits = _forward_logits_compat(model, xb, loop_steps=loop_steps, forward_params=f_params)
                sel_logits = logits[mb].float()  # [N_eval, V]
                sel_targets = yb[mb]             # [N_eval]
                nll = F.cross_entropy(sel_logits, sel_targets, reduction="sum")
                preds = sel_logits.argmax(dim=-1)
                tot_nll += float(nll.item())
                tot_correct += int((preds == sel_targets).sum().item())
                tot_cnt += int(sel_targets.numel())

            mean_nll = tot_nll / float(max(1, tot_cnt))
            acc = float(tot_correct) / float(max(1, tot_cnt))
            start_bal = len(set(ds["start_phase_counts"])) == 1
            target_bal = len(set(ds["target_phase_counts"])) == 1
            task_bal = bool(start_bal and target_bal)
            all_balanced = all_balanced and task_bal

            out[f"{tname}_nll"] = round(mean_nll, 5)
            out[f"{tname}_acc"] = round(acc, 5)
            details[tname] = {
                "nll": round(mean_nll, 5),
                "acc": round(acc, 5),
                "n_samples": ds["n_samples"],
                "n_targets": tot_cnt,
                "span_len": ds["span_len"],
                "gap": ds["gap"],
                "cue_len": ds["cue_len"],
                "start_phase_counts": ds["start_phase_counts"],
                "target_phase_counts": ds["target_phase_counts"],
                "phase_balanced": task_bal,
                "used_real_source": ds["used_real_source"],
            }
    finally:
        model.train(was_training)

    out["phase_balanced"] = bool(all_balanced)
    out["details"] = details
    return out


# ---------------------------------------------------------------------------
# 2-hop NIAH (A → B → C, 3-shot) & 1-hop NIAH
# ---------------------------------------------------------------------------

def build_niah_2hop_dataset(
    *,
    vocab_size: int,
    seq_len: int = 1024,
    pos_ab: int = 120,
    pos_bc: int = 420,
    pos_query: int = 780,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    n_shots: int = 3,
    n_samples: int = 16,
    seed: int = 20260411,
    bos_id: int = 0,
    haystack_tokens: np.ndarray | None = None,
) -> dict[str, Any]:
    """构造 3-shot 上下文 ``2-hop NIAH (A→B→C)`` 评测集。

    刚性防近窗作弊约束（构造期硬断言）：
    - ``pos_ab > local_window``（默认 ``120 > 64``）
    - ``pos_bc - pos_ab > local_window``（默认 ``300 > 64``）
    - ``pos_query - pos_bc > local_window``（默认 ``360 > 64``）
    - 全部 3-shot 演示片段与目标事实/查询互不重叠，且 ``phase ∈ {0, 1, 2, 3}`` 均衡偏移。
    """
    V = int(vocab_size)
    T = int(seq_len)
    W = int(local_window)
    shots = int(n_shots)
    N = int(n_samples)

    if V < 64:
        raise ValueError(f"2-hop NIAH 要求 vocab_size >= 64，得到 {V}")
    if N < 1:
        raise ValueError(f"n_samples 必须 >= 1，得到 {N}")
    if shots < 0 or shots > 5:
        raise ValueError(f"n_shots 须在 [0, 5] 内，得到 {shots}")
    if pos_ab <= W:
        raise ValueError(f"pos_ab={pos_ab} 必须严格 > local_window={W}")
    if (pos_bc - pos_ab) <= W:
        raise ValueError(f"pos_bc - pos_ab = {pos_bc - pos_ab} 必须严格 > local_window={W}")
    if (pos_query - pos_bc) <= W:
        raise ValueError(f"pos_query - pos_bc = {pos_query - pos_bc} 必须严格 > local_window={W}")
    if pos_query + 12 >= T:
        raise ValueError(f"pos_query={pos_query} 距序列尾 seq_len={T} 过近")

    # 预留结构符（避开 0..3 特殊控制槽）
    sep_pair = 4
    sep_arrow = 5
    sep_query = 6
    sep_ex = 7
    reserved = {int(bos_id) % V, sep_pair, sep_arrow, sep_query, sep_ex}

    # 实体池与背景干扰池完全物理隔离，确保 haystack 中绝不出现当前题目的 A/B/C 实体
    entity_lo = 8
    entity_hi = min(V - 16, entity_lo + max(48, (V - 8) // 2))
    entity_pool = np.array([t for t in range(entity_lo, entity_hi) if t not in reserved], dtype=np.int64)
    needed_entities = 3 * (shots + 1)
    if entity_pool.size < needed_entities:
        raise ValueError(f"vocab_size={V} 过小，可用实体数 {entity_pool.size} < 需求 {needed_entities}")

    filler_pool = np.array([t for t in range(entity_hi, V) if t not in reserved], dtype=np.int64)
    if filler_pool.size < 8:
        filler_pool = entity_pool

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    x_np = np.empty((N, T), dtype=np.int64)
    query_pred_pos = np.empty((N,), dtype=np.int64)
    target_c = np.empty((N,), dtype=np.int64)
    pos_ab_list: list[int] = []
    pos_bc_list: list[int] = []
    pos_query_list: list[int] = []

    # 规划 3-shot 演示槽位：确保不覆盖 pos_ab / pos_bc / pos_query，且距目标 query 保持安全余量
    # 每条 demo 格式: [sep_pair, Ak, sep_arrow, Bk, sep_pair, sep_pair, Bk, sep_arrow, Ck, sep_pair, sep_query, Ak, sep_arrow, Ck, sep_ex] (15 tok)
    demo_len = 15
    # 选取三个安全非重叠区间存放 3-shot 演示（自动适应不同 T）
    slot_candidates = [
        max(16, pos_ab + 40),
        max(pos_ab + 90, pos_bc + 40),
        max(pos_bc + 90, pos_query - W - demo_len - 12),
    ]

    for i in range(N):
        phase = i % 4
        p_ab = int(pos_ab) + phase
        p_bc = int(pos_bc) + phase
        p_q = int(pos_query) + phase
        if p_q + 4 >= T:
            p_q = T - 5

        # 填充背景干草堆（严格屏蔽结构符与当前题目实体）
        if haystack_tokens is not None and haystack_tokens.size >= T:
            off = int(rng.integers(0, int(haystack_tokens.size) - T + 1))
            seq = (haystack_tokens[off : off + T] % V).copy()
        else:
            seq = filler_pool[rng.integers(0, filler_pool.size, size=(T,))]
        seq[0] = int(bos_id) % V

        ents = rng.choice(entity_pool, size=needed_entities, replace=False)
        # 确保背景中不含本轮实体与结构符
        ban_set = set(int(e) for e in ents) | {sep_pair, sep_arrow, sep_query, sep_ex}
        if haystack_tokens is not None:
            bad_mask = np.isin(seq, list(ban_set))
            if bad_mask.any():
                seq[bad_mask] = filler_pool[rng.integers(0, filler_pool.size, size=int(bad_mask.sum()))]
                seq[0] = int(bos_id) % V

        # 目标 2-hop 实体 (A*, B*, C*)
        a_star, b_star, c_star = int(ents[0]), int(ents[1]), int(ents[2])

        # 写入 3-shot 演示（避开 [p_ab-2, p_ab+8], [p_bc-2, p_bc+8], [p_q-2, p_q+6]）
        for s_idx in range(shots):
            base_e = 3 + 3 * s_idx
            ak, bk, ck = int(ents[base_e]), int(ents[base_e + 1]), int(ents[base_e + 2])
            demo_seq = np.array(
                [
                    sep_pair, ak, sep_arrow, bk, sep_pair,
                    sep_pair, bk, sep_arrow, ck, sep_pair,
                    sep_query, ak, sep_arrow, ck, sep_ex,
                ],
                dtype=np.int64,
            )
            d_pos = slot_candidates[s_idx % len(slot_candidates)] + phase
            # 防止与目标锚点碰撞：若冲突则微调到目标段外侧安全区
            if d_pos + demo_len >= p_q - 4:
                d_pos = max(12, p_bc + 16 + s_idx * (demo_len + 4))
            if d_pos < p_bc < d_pos + demo_len + 2:
                d_pos = p_bc + 12 + s_idx * (demo_len + 4)
            if d_pos + demo_len < p_q - 2:
                seq[d_pos : d_pos + demo_len] = demo_seq

        # 写入目标 Hop-1: [sep_pair, A*, sep_arrow, B*, sep_pair] @ p_ab
        seq[p_ab : p_ab + 5] = [sep_pair, a_star, sep_arrow, b_star, sep_pair]
        # 写入目标 Hop-2: [sep_pair, B*, sep_arrow, C*, sep_pair] @ p_bc
        seq[p_bc : p_bc + 5] = [sep_pair, b_star, sep_arrow, c_star, sep_pair]
        # 写入目标 Query: [sep_query, A*, sep_arrow] @ p_q → 在位置 p_q + 2 处预测 C*
        seq[p_q : p_q + 3] = [sep_query, a_star, sep_arrow]
        seq[p_q + 3] = c_star

        x_np[i] = seq
        query_pred_pos[i] = p_q + 2
        target_c[i] = c_star
        pos_ab_list.append(p_ab)
        pos_bc_list.append(p_bc)
        pos_query_list.append(p_q)

    # 校验全部样本锚点间距严格 > local_window
    min_ab = min(pos_ab_list)
    min_ab_bc = min(b - a for a, b in zip(pos_ab_list, pos_bc_list))
    min_bc_q = min(q - b for b, q in zip(pos_bc_list, pos_query_list))
    min_hop_dist = min(min_ab, min_ab_bc, min_bc_q)
    assert min_hop_dist > W, f"2-hop 锚点最小间距 {min_hop_dist} <= local_window {W}"

    return {
        "x": torch.from_numpy(x_np),
        "query_pred_pos": torch.from_numpy(query_pred_pos),
        "target_c": torch.from_numpy(target_c),
        "seq_len": T,
        "local_window": W,
        "n_shots": shots,
        "n_samples": N,
        "pos_ab_list": pos_ab_list,
        "pos_bc_list": pos_bc_list,
        "pos_query_list": pos_query_list,
        "min_hop_distance": int(min_hop_dist),
        "all_anchors_gt_local_window": bool(min_hop_dist > W),
    }


def build_niah_1hop_dataset(
    *,
    vocab_size: int,
    seq_len: int = 1024,
    needle_pos: int | None = None,
    query_pos: int | None = None,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    n_shots: int = 3,
    n_samples: int = 16,
    seed: int = 20260412,
    bos_id: int = 0,
    haystack_tokens: np.ndarray | None = None,
) -> dict[str, Any]:
    """构造 3-shot 上下文 ``1-hop NIAH (A→B)`` 评测集（确保 ``query_pos - needle_pos > local_window``）。"""
    V = int(vocab_size)
    T = int(seq_len)
    W = int(local_window)
    shots = int(n_shots)
    N = int(n_samples)

    if V < 48:
        raise ValueError(f"1-hop NIAH 要求 vocab_size >= 48，得到 {V}")
    p_needle_base = int(needle_pos) if needle_pos is not None else max(W + 16, int(round(0.20 * T)))
    p_query_base = int(query_pos) if query_pos is not None else min(T - 16, max(p_needle_base + W + 32, int(round(0.85 * T))))
    if p_needle_base <= W:
        raise ValueError(f"1-hop needle_pos={p_needle_base} 必须 > local_window={W}")
    if (p_query_base - p_needle_base) <= W:
        raise ValueError(f"1-hop query_pos - needle_pos = {p_query_base - p_needle_base} 必须 > local_window={W}")
    if p_query_base + 8 >= T:
        raise ValueError(f"1-hop query_pos={p_query_base} 距序列尾 seq_len={T} 过近")

    sep_pair, sep_arrow, sep_query, sep_ex = 4, 5, 6, 7
    reserved = {int(bos_id) % V, sep_pair, sep_arrow, sep_query, sep_ex}
    entity_lo = 8
    entity_hi = min(V - 12, entity_lo + max(32, (V - 8) // 2))
    entity_pool = np.array([t for t in range(entity_lo, entity_hi) if t not in reserved], dtype=np.int64)
    needed_entities = 2 * (shots + 1)
    if entity_pool.size < needed_entities:
        raise ValueError(f"vocab_size={V} 过小，可用实体数 {entity_pool.size} < 需求 {needed_entities}")
    filler_pool = np.array([t for t in range(entity_hi, V) if t not in reserved], dtype=np.int64)
    if filler_pool.size < 8:
        filler_pool = entity_pool

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    x_np = np.empty((N, T), dtype=np.int64)
    query_pred_pos = np.empty((N,), dtype=np.int64)
    target_b = np.empty((N,), dtype=np.int64)
    needle_pos_list: list[int] = []
    query_pos_list: list[int] = []

    demo_len = 10
    for i in range(N):
        phase = i % 4
        pn = p_needle_base + phase
        pq = min(T - 5, p_query_base + phase)
        if haystack_tokens is not None and haystack_tokens.size >= T:
            off = int(rng.integers(0, int(haystack_tokens.size) - T + 1))
            seq = (haystack_tokens[off : off + T] % V).copy()
        else:
            seq = filler_pool[rng.integers(0, filler_pool.size, size=(T,))]
        seq[0] = int(bos_id) % V

        ents = rng.choice(entity_pool, size=needed_entities, replace=False)
        a_star, b_star = int(ents[0]), int(ents[1])

        for s_idx in range(shots):
            ak, bk = int(ents[2 + 2 * s_idx]), int(ents[3 + 2 * s_idx])
            demo_seq = np.array(
                [sep_pair, ak, sep_arrow, bk, sep_pair, sep_query, ak, sep_arrow, bk, sep_ex],
                dtype=np.int64,
            )
            d_pos = pn + 16 + s_idx * (demo_len + 8)
            if d_pos + demo_len < pq - 4:
                seq[d_pos : d_pos + demo_len] = demo_seq

        seq[pn : pn + 5] = [sep_pair, a_star, sep_arrow, b_star, sep_pair]
        seq[pq : pq + 3] = [sep_query, a_star, sep_arrow]
        seq[pq + 3] = b_star

        x_np[i] = seq
        query_pred_pos[i] = pq + 2
        target_b[i] = b_star
        needle_pos_list.append(pn)
        query_pos_list.append(pq)

    min_dist = min(q - n for n, q in zip(needle_pos_list, query_pos_list))
    return {
        "x": torch.from_numpy(x_np),
        "query_pred_pos": torch.from_numpy(query_pred_pos),
        "target_b": torch.from_numpy(target_b),
        "seq_len": T,
        "local_window": W,
        "n_shots": shots,
        "n_samples": N,
        "needle_pos_list": needle_pos_list,
        "query_pos_list": query_pos_list,
        "min_distance": int(min_dist),
        "all_anchors_gt_local_window": bool(min(needle_pos_list) > W and min_dist > W),
    }


@torch.no_grad()
def _score_niah_predictions(
    model: torch.nn.Module,
    x_all: torch.Tensor,
    pred_pos: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    *,
    loop_steps: int | None = None,
    forward_params: set[str] | None = None,
    eval_batch_size: int = 4,
) -> dict[str, float]:
    """计算指定查询预测位的 NLL、Top-1 Acc 与 Top-5 Acc。"""
    N = int(x_all.size(0))
    bs = max(1, int(eval_batch_size))
    tot_nll = 0.0
    tot_top1 = 0
    tot_top5 = 0
    tot_cnt = 0
    for s in range(0, N, bs):
        xb = x_all[s : s + bs].to(device)
        pb = pred_pos[s : s + bs].to(device)
        tb = targets[s : s + bs].to(device)
        logits = _forward_logits_compat(model, xb, loop_steps=loop_steps, forward_params=forward_params)
        row_idx = torch.arange(xb.size(0), device=device)
        q_logits = logits[row_idx, pb].float()  # [b, V]
        tot_nll += float(F.cross_entropy(q_logits, tb, reduction="sum").item())
        k5 = min(5, int(q_logits.size(-1)))
        top5_idx = q_logits.topk(k5, dim=-1).indices
        tot_top1 += int((top5_idx[:, 0] == tb).sum().item())
        tot_top5 += int((top5_idx == tb.unsqueeze(-1)).any(dim=-1).sum().item())
        tot_cnt += int(tb.numel())

    return {
        "nll": round(tot_nll / float(max(1, tot_cnt)), 5),
        "top1_acc": round(float(tot_top1) / float(max(1, tot_cnt)), 5),
        "top5_acc": round(float(tot_top5) / float(max(1, tot_cnt)), 5),
    }


@torch.no_grad()
def evaluate_niah_1hop(
    model: torch.nn.Module,
    *,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    cfg: Any = None,
    bundle: Any = None,
    seq_len: int = 1024,
    needle_pos: int | None = None,
    query_pos: int | None = None,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    n_shots: int = 3,
    n_samples: int = 16,
    depth_sweep: Sequence[int] | None = None,
    seed: int = 20260412,
    eval_batch_size: int = 4,
    val_batches: Any = None,
) -> dict[str, Any]:
    """评估 3-shot 上下文 ``1-hop NIAH (A→B)``（支持可选深度扫描）。"""
    dev = _infer_model_device(model, device)
    V = _infer_vocab_size(model, vocab_size=vocab_size, cfg=cfg, bundle=bundle)
    bos_id = int(getattr(getattr(bundle, "tokenizer", None), "bos_id", 0)) if bundle is not None else 0
    haystack = _extract_real_token_pool(val_batches=val_batches, bundle=bundle)

    ds = build_niah_1hop_dataset(
        vocab_size=V,
        seq_len=seq_len,
        needle_pos=needle_pos,
        query_pos=query_pos,
        local_window=local_window,
        n_shots=n_shots,
        n_samples=n_samples,
        seed=seed,
        bos_id=bos_id,
        haystack_tokens=haystack,
    )

    was_training = bool(model.training)
    model.eval()
    try:
        f_params = set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        f_params = set()

    try:
        base = _score_niah_predictions(
            model,
            ds["x"],
            ds["query_pred_pos"],
            ds["target_b"],
            dev,
            loop_steps=None,
            forward_params=f_params,
            eval_batch_size=eval_batch_size,
        )
        sweep_out: dict[str, dict[str, float]] = {}
        supports_loop = "loop_steps" in f_params
        if depth_sweep and supports_loop:
            for r in depth_sweep:
                sweep_out[str(int(r))] = _score_niah_predictions(
                    model,
                    ds["x"],
                    ds["query_pred_pos"],
                    ds["target_b"],
                    dev,
                    loop_steps=int(r),
                    forward_params=f_params,
                    eval_batch_size=eval_batch_size,
                )
    finally:
        model.train(was_training)

    return {
        "niah_1hop_nll": base["nll"],
        "niah_1hop_top1_acc": base["top1_acc"],
        "niah_1hop_top5_acc": base["top5_acc"],
        "seq_len": ds["seq_len"],
        "local_window": ds["local_window"],
        "n_shots": ds["n_shots"],
        "n_samples": ds["n_samples"],
        "min_distance": ds["min_distance"],
        "all_anchors_gt_local_window": ds["all_anchors_gt_local_window"],
        "depth_sweep_supported": bool(supports_loop),
        "depth_sweep": sweep_out,
    }


@torch.no_grad()
def evaluate_niah_2hop(
    model: torch.nn.Module,
    *,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    cfg: Any = None,
    bundle: Any = None,
    seq_len: int = 1024,
    pos_ab: int = 120,
    pos_bc: int = 420,
    pos_query: int = 780,
    local_window: int = DEFAULT_LOCAL_WINDOW,
    n_shots: int = 3,
    n_samples: int = 16,
    depth_sweep: Sequence[int] = (1, 2, 4),
    seed: int = 20260411,
    include_1hop: bool = True,
    eval_batch_size: int = 4,
    val_batches: Any = None,
) -> dict[str, Any]:
    """评估 **3-shot 上下文 ``2-hop NIAH (A→B→C)``** + ``R=1→4`` 深度增益扫描（附带 1-hop NIAH）。

    所有目标锚点默认 ``pos(A→B)≈120``、``pos(B→C)≈420``、``query≈780``，严格 ``> W_local=64``。
    """
    dev = _infer_model_device(model, device)
    V = _infer_vocab_size(model, vocab_size=vocab_size, cfg=cfg, bundle=bundle)
    bos_id = int(getattr(getattr(bundle, "tokenizer", None), "bos_id", 0)) if bundle is not None else 0
    haystack = _extract_real_token_pool(val_batches=val_batches, bundle=bundle)

    ds = build_niah_2hop_dataset(
        vocab_size=V,
        seq_len=seq_len,
        pos_ab=pos_ab,
        pos_bc=pos_bc,
        pos_query=pos_query,
        local_window=local_window,
        n_shots=n_shots,
        n_samples=n_samples,
        seed=seed,
        bos_id=bos_id,
        haystack_tokens=haystack,
    )

    was_training = bool(model.training)
    model.eval()
    try:
        f_params = set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        f_params = set()

    supports_loop = "loop_steps" in f_params
    sweep_out: dict[str, dict[str, float]] = {}

    try:
        base = _score_niah_predictions(
            model,
            ds["x"],
            ds["query_pred_pos"],
            ds["target_c"],
            dev,
            loop_steps=None,
            forward_params=f_params,
            eval_batch_size=eval_batch_size,
        )
        if supports_loop and depth_sweep:
            for r in depth_sweep:
                r_int = int(r)
                if r_int < 1:
                    raise ValueError(f"depth_sweep 中的深度必须 >= 1，收到 {r}")
                sweep_out[str(r_int)] = _score_niah_predictions(
                    model,
                    ds["x"],
                    ds["query_pred_pos"],
                    ds["target_c"],
                    dev,
                    loop_steps=r_int,
                    forward_params=f_params,
                    eval_batch_size=eval_batch_size,
                )
    finally:
        model.train(was_training)

    r1 = sweep_out.get("1")
    r4 = sweep_out.get("4")
    if r1 is None and sweep_out:
        r_min_k = str(min(int(k) for k in sweep_out))
        r1 = sweep_out[r_min_k]
    if r4 is None and sweep_out:
        r_max_k = str(max(int(k) for k in sweep_out))
        r4 = sweep_out[r_max_k]

    nll_gain = round(r1["nll"] - r4["nll"], 5) if (r1 is not None and r4 is not None) else None
    top5_gain = round(r4["top5_acc"] - r1["top5_acc"], 5) if (r1 is not None and r4 is not None) else None
    top1_gain = round(r4["top1_acc"] - r1["top1_acc"], 5) if (r1 is not None and r4 is not None) else None

    result: dict[str, Any] = {
        "niah_2hop_nll": base["nll"],
        "niah_2hop_top1_acc": base["top1_acc"],
        "niah_2hop_top5_acc": base["top5_acc"],
        "depth_sweep_supported": bool(supports_loop),
        "depth_sweep": sweep_out,
        "niah_2hop_nll_r1": r1["nll"] if r1 is not None else None,
        "niah_2hop_nll_r4": r4["nll"] if r4 is not None else None,
        "niah_2hop_top5_r1": r1["top5_acc"] if r1 is not None else None,
        "niah_2hop_top5_r4": r4["top5_acc"] if r4 is not None else None,
        "niah_2hop_nll_gain_r1_to_r4": nll_gain,
        "niah_2hop_top5_gain_r1_to_r4": top5_gain,
        "niah_2hop_top1_gain_r1_to_r4": top1_gain,
        "seq_len": ds["seq_len"],
        "local_window": ds["local_window"],
        "n_shots": ds["n_shots"],
        "n_samples": ds["n_samples"],
        "pos_ab_list": ds["pos_ab_list"],
        "pos_bc_list": ds["pos_bc_list"],
        "pos_query_list": ds["pos_query_list"],
        "min_hop_distance": ds["min_hop_distance"],
        "all_anchors_gt_local_window": ds["all_anchors_gt_local_window"],
    }

    if include_1hop:
        res_1hop = evaluate_niah_1hop(
            model,
            vocab_size=V,
            device=dev,
            cfg=cfg,
            bundle=bundle,
            seq_len=seq_len,
            needle_pos=pos_ab,
            query_pos=pos_query,
            local_window=local_window,
            n_shots=n_shots,
            n_samples=n_samples,
            depth_sweep=depth_sweep if supports_loop else None,
            seed=int(seed) + 1,
            eval_batch_size=eval_batch_size,
            val_batches=val_batches,
        )
        result["niah_1hop_nll"] = res_1hop["niah_1hop_nll"]
        result["niah_1hop_top1_acc"] = res_1hop["niah_1hop_top1_acc"]
        result["niah_1hop_top5_acc"] = res_1hop["niah_1hop_top5_acc"]
        result["niah_1hop"] = res_1hop

    return result


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_copy_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    fwd = dict(kwargs)
    if "val_batches" not in fwd and "batches" in fwd:
        fwd["val_batches"] = fwd["batches"]
    return call_with_supported_kwargs(evaluate_copy_probe, model, cfg=cfg, bundle=bundle, **fwd)


def run_niah_2hop_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    fwd = dict(kwargs)
    if "val_batches" not in fwd and "batches" in fwd:
        fwd["val_batches"] = fwd["batches"]
    return call_with_supported_kwargs(evaluate_niah_2hop, model, cfg=cfg, bundle=bundle, **fwd)


def run_niah_1hop_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    fwd = dict(kwargs)
    if "val_batches" not in fwd and "batches" in fwd:
        fwd["val_batches"] = fwd["batches"]
    return call_with_supported_kwargs(evaluate_niah_1hop, model, cfg=cfg, bundle=bundle, **fwd)


__all__ = [
    "DEFAULT_LOCAL_WINDOW",
    "build_niah_1hop_dataset",
    "build_niah_2hop_dataset",
    "evaluate_copy_probe",
    "evaluate_niah_1hop",
    "evaluate_niah_2hop",
    "run_copy_probe",
    "run_niah_1hop_probe",
    "run_niah_2hop_probe",
]
