# -*- coding: utf-8 -*-
"""长书单通分桶评测（4k/16k/32k/64k）与 KDA+ 跨段状态续传增益探针。

核心能力：
1. ``evaluate_singlepass_long_books``：只读提炼自 ``scripts/run_v040_cloud_ablation.py``，
   调用 ``src.loop_omni.data.long_books.load_unseen_val_books``，在单遍不断窗上下文上按
   ``CANONICAL_LONG_BUCKETS``（``0k..1k``, ``1k..4k``, ``4k..8k``, ``8k..16k``, ``16k..32k``, ``32k..64k``）
   分桶输出精确字节加权 bpb 与门控率，并在支持 ``norm_f`` 的模型上通过 forward hook +
   分块 ``lm_head`` 实现零 OOM 单通 64k 评测；
2. ``evaluate_longbook_carry``：在长书连续段落上严格对照 ``reset_state`` vs ``kda_carry_state``，
   计算 ``longbook_carry_gain = longbook_reset_bpb - longbook_carry_bpb`` 及逐段分解曲线。
"""
from __future__ import annotations

from collections.abc import Sequence
import inspect
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..data.long_books import load_unseen_val_books
from .val_bpb import _unpack_forward_output

CANONICAL_LONG_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 1024),
    (1024, 4096),
    (4096, 8192),
    (8192, 16384),
    (16384, 32768),
    (32768, 65536),
)

_LONG_PROBE_KEYS: tuple[str, ...] = (
    "depth_mean",
    "slot_rate",
    "slot_min_head_rate",
    "slot_max_head_rate",
    "page_rate",
    "hot_pages_per_tok",
    "avg_page_slots",
    "fetch_rate",
    "bw_slots_per_tok",
    "tau_cold",
    "tau_hot",
    "tau_bw",
    "b_ctrl_loop",
    "alpha_loop",
    "lambda_loop",
)


def _probe_scalar(probes: dict[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(probes, dict):
        return None
    for k in keys:
        if k not in probes:
            continue
        v = probes[k]
        if torch.is_tensor(v):
            if v.numel() == 1:
                fv = float(v.detach().float().item())
                return fv if math.isfinite(fv) else None
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
    return None


def _round_opt(val: float | None, ndigits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _infer_device(model: torch.nn.Module, device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _fmt_bucket(lo: int, hi: int) -> str:
    def _k(v: int) -> str:
        return f"{v // 1024}k" if (v % 1024 == 0) else str(v)

    return f"{_k(lo)}..{_k(hi)}"


def _resolve_lm_head_weight(model: torch.nn.Module) -> torch.Tensor | None:
    tie = bool(getattr(getattr(model, "cfg", None), "tie_embeddings", True))
    if tie and hasattr(model, "wte") and hasattr(model.wte, "weight"):
        return model.wte.weight
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        return model.lm_head.weight
    if hasattr(model, "wte") and hasattr(model.wte, "weight"):
        return model.wte.weight
    return None


@torch.no_grad()
def _eval_one_long_len(
    model: torch.nn.Module,
    books: list[tuple[torch.Tensor, torch.Tensor]],
    L: int,
    token_bytes: torch.Tensor,
    device: torch.device,
    *,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """单遍不断窗评测指定长度 ``L``（有 ``norm_f`` + ``last_token_only`` 时零 OOM 分块 CE，否则通用回退）。"""
    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()

    try:
        f_params = set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        f_params = set()

    bucket_defs = [(lo, min(hi, L)) for lo, hi in CANONICAL_LONG_BUCKETS if lo < L]
    if not bucket_defs:
        bucket_defs = [(0, L)]
    elif bucket_defs[-1][1] < L:
        bucket_defs.append((bucket_defs[-1][1], L))

    b_loss = [0.0] * len(bucket_defs)
    b_bytes = [0.0] * len(bucket_defs)
    tot_loss = 0.0
    tot_bytes = 0.0
    probe_acc: dict[str, list[float]] = {k: [] for k in _LONG_PROBE_KEYS}

    w_lm = _resolve_lm_head_weight(model)
    use_norm_hook = bool(
        hasattr(model, "norm_f")
        and isinstance(getattr(model, "norm_f"), torch.nn.Module)
        and w_lm is not None
        and "last_token_only" in f_params
    )
    captured_h: list[torch.Tensor] = []

    def _hook_norm_f(_mod, _inp, out):
        if torch.is_tensor(out):
            captured_h.append(out.detach())

    hook = model.norm_f.register_forward_hook(_hook_norm_f) if use_norm_hook else None
    tb_dev = token_bytes.to(device=device)

    try:
        n_used = 0
        for xb_cpu, yb_cpu in books:
            if int(xb_cpu.size(1)) < L:
                continue
            n_used += 1
            x = xb_cpu[:, :L].to(device)
            y = yb_cpu[:, :L].to(device)
            rst = torch.zeros_like(x, dtype=torch.bool)
            rst[:, 0] = True
            doc = torch.zeros_like(x, dtype=torch.int32)

            captured_h.clear()
            if has_lp:
                model.last_probes = {}

            call_kw: dict[str, Any] = {}
            if "reset_mask" in f_params:
                call_kw["reset_mask"] = rst
            if "doc_id" in f_params:
                call_kw["doc_id"] = doc
            if "record_stats" in f_params:
                call_kw["record_stats"] = True
            if use_norm_hook and "last_token_only" in f_params:
                call_kw["last_token_only"] = True

            if "targets" in f_params or len(f_params) >= 2:
                out = model(x, None, **call_kw)
            else:
                out = model(x, **call_kw)
            logits_out, _ = _unpack_forward_output(out)

            lp = getattr(model, "last_probes", None)
            for pk in _LONG_PROBE_KEYS:
                pv = _probe_scalar(lp, pk, "loop_depth_mean" if pk == "depth_mean" else pk)
                if pv is not None:
                    probe_acc[pk].append(pv)

            tok_nll = torch.empty((L,), dtype=torch.float32, device=device)
            chunk = max(1, int(chunk_size))
            if use_norm_hook and captured_h and w_lm is not None:
                h_fin = captured_h.pop()  # [1, L, d]
                for s in range(0, L, chunk):
                    e = min(L, s + chunk)
                    lg = F.linear(h_fin[0, s:e].float(), w_lm.float())
                    tok_nll[s:e] = F.cross_entropy(lg, y[0, s:e], reduction="none")
                    del lg
                del h_fin
            elif logits_out is not None:
                for s in range(0, L, chunk):
                    e = min(L, s + chunk)
                    tok_nll[s:e] = F.cross_entropy(logits_out[0, s:e].float(), y[0, s:e], reduction="none")
            else:
                raise RuntimeError("未能获取长书逐位 logits 或 norm_f 隐态以计算分块 CE")

            y0 = y[0]
            valid = (y0 >= 0) & (y0 < tb_dev.numel())
            tb = torch.where(valid, tb_dev[y0.clamp(0, max(int(tb_dev.numel()) - 1, 0))], tb_dev.new_zeros(y0.shape))
            tok_nll = torch.where(valid, tok_nll, tok_nll.new_zeros(tok_nll.shape))

            tot_loss += float(tok_nll.sum().item())
            tot_bytes += float(tb.sum().item())
            for bi, (lo, hi) in enumerate(bucket_defs):
                b_loss[bi] += float(tok_nll[lo:hi].sum().item())
                b_bytes[bi] += float(tb[lo:hi].sum().item())

            del tok_nll, x, y, rst, doc
            if device.type == "cuda":
                torch.cuda.empty_cache()

        res: dict[str, Any] = {
            "seq_len": int(L),
            "n_books": int(n_used),
            "bpb": _round_opt(tot_loss / (math.log(2.0) * max(tot_bytes, 1.0))) if tot_bytes > 0 else None,
            "buckets_bpb": {
                _fmt_bucket(lo, hi): _round_opt(b_loss[i] / (math.log(2.0) * max(b_bytes[i], 1.0)))
                for i, (lo, hi) in enumerate(bucket_defs)
                if b_bytes[i] > 0
            },
        }
        for pk, vals in probe_acc.items():
            if vals:
                nd = 6 if pk == "hot_pages_per_tok" else 5
                res[pk] = _round_opt(sum(vals) / len(vals), nd)
        return res
    finally:
        if hook is not None:
            hook.remove()
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)


@torch.no_grad()
def evaluate_singlepass_long_books(
    model: torch.nn.Module,
    long_books_dir: Path | str | None = None,
    eval_long_lens: Sequence[int] = (4096, 16384, 32768, 65536),
    n_books: int = 4,
    token_bytes: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    *,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    chunk_size: int = 512,
    seed: int = 20260410,
    return_books: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[tuple[torch.Tensor, torch.Tensor]]]:
    """未见长书单通评测（支持 4k/16k/32k/64k 任意分桶长度）。

    调用 ``src.loop_omni.data.long_books.load_unseen_val_books`` 抽样未见 ``split='val'`` 整本长书；
    亦可直接传入 ``books=[(x, y), ...]`` 以便离线测试或跨探针复用。
    """
    lens = sorted({int(x) for x in eval_long_lens if int(x) > 0})
    if not lens:
        return ({}, []) if return_books else {}

    dev = _infer_device(model, device)
    if token_bytes is None:
        raise ValueError("evaluate_singlepass_long_books 需要提供 token_bytes")

    loaded_books: list[tuple[torch.Tensor, torch.Tensor]] = list(books) if books is not None else []
    lb_dir = Path(long_books_dir) if long_books_dir is not None else None

    if not loaded_books:
        if lb_dir is None or not lb_dir.is_dir():
            return ({}, []) if return_books else {}
        max_len = max(lens)
        loaded_books = load_unseen_val_books(lb_dir, min_len=max_len, n_books=int(n_books), seed=int(seed))
        if not loaded_books:
            results: dict[str, Any] = {}
            fallback_books: list[tuple[torch.Tensor, torch.Tensor]] = []
            for L in lens:
                sub_books = load_unseen_val_books(lb_dir, min_len=L, n_books=int(n_books), seed=int(seed))
                if sub_books:
                    fallback_books = sub_books
                    results[f"{L}"] = _eval_one_long_len(
                        model, sub_books, L, token_bytes, dev, chunk_size=chunk_size
                    )
            return (results, fallback_books) if return_books else results

    results = {}
    for L in lens:
        sub = [b for b in loaded_books if int(b[0].size(1)) >= L]
        if sub:
            results[f"{L}"] = _eval_one_long_len(model, sub, L, token_bytes, dev, chunk_size=chunk_size)
    return (results, loaded_books) if return_books else results


@torch.no_grad()
def _compute_segment_loss_and_bytes(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    token_bytes_dev: torch.Tensor,
    *,
    reset_first: bool,
    carry_state: Any,
    use_carry: bool,
    f_params: set[str],
    chunk_size: int = 512,
) -> tuple[float, float, Any]:
    """在单段 ``[1, seg_len]`` 上计算总损失(nats)、总字节数，并按需返回新 ``kda_carry_state``。"""
    B, T = x.shape
    rst = torch.zeros_like(x, dtype=torch.bool)
    if reset_first:
        rst[:, 0] = True
    doc = torch.zeros_like(x, dtype=torch.int32)

    call_kw: dict[str, Any] = {}
    if "reset_mask" in f_params:
        call_kw["reset_mask"] = rst
    if "doc_id" in f_params:
        call_kw["doc_id"] = doc
    if "record_stats" in f_params:
        call_kw["record_stats"] = False
    if "enable_multimodal" in f_params:
        call_kw["enable_multimodal"] = False

    if use_carry:
        if "kda_carry_state" in f_params:
            call_kw["kda_carry_state"] = carry_state
        if "kda_carry_mask" in f_params and carry_state is not None:
            call_kw["kda_carry_mask"] = torch.ones((B,), dtype=torch.bool, device=x.device)
        if "return_kda_carry" in f_params:
            call_kw["return_kda_carry"] = True

    use_fused_ce = getattr(model, "ce_chunk_size", None) is not None
    if use_fused_ce and ("targets" in f_params or len(f_params) >= 2):
        out = model(x, y, **call_kw)
    elif "targets" in f_params or len(f_params) >= 2:
        out = model(x, None, **call_kw)
    else:
        out = model(x, **call_kw)

    next_carry: Any = None
    if isinstance(out, tuple) and len(out) >= 3:
        logits_out, loss_out, next_carry = out[0], out[1], out[2]
    else:
        logits_out, loss_out = _unpack_forward_output(out)
        if use_carry:
            next_carry = getattr(model, "last_kda_carry", None)

    y_flat = y.reshape(-1)
    vocab_n = int(token_bytes_dev.numel())
    valid = (y_flat >= 0) & (y_flat < vocab_n)
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return 0.0, 0.0, next_carry

    y_safe = y_flat.clamp(0, max(vocab_n - 1, 0))
    seg_bytes = float(
        torch.where(valid, token_bytes_dev[y_safe].double(), token_bytes_dev.new_zeros(y_safe.shape, dtype=torch.float64))
        .sum()
        .item()
    )

    if loss_out is not None:
        seg_loss = float(loss_out.detach().double().item()) * float(n_valid)
    elif logits_out is not None:
        seg_loss = 0.0
        chunk = max(1, int(chunk_size))
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            y_c = y[:, s:e].reshape(-1)
            v_c = (y_c >= 0) & (y_c < vocab_n)
            if not bool(v_c.any().item()):
                continue
            y_ce = torch.where(v_c, y_c, y_c.new_full(y_c.shape, -100))
            lg = logits_out[:, s:e].float().reshape(-1, logits_out.size(-1))
            seg_loss += float(F.cross_entropy(lg, y_ce, reduction="sum", ignore_index=-100).item())
    else:
        raise RuntimeError("长书 carry 评测中模型既未返回 logits 也未返回 loss")

    return seg_loss, seg_bytes, next_carry


@torch.no_grad()
def evaluate_longbook_carry(
    model: torch.nn.Module,
    *,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    long_books_dir: Path | str | None = None,
    token_bytes: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    seg_len: int = 1024,
    n_segments: int = 4,
    n_books: int = 4,
    skip_first_segment: bool = True,
    seed: int = 20260410,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """在长书连续段落上严格对照 ``reset_state`` vs ``kda_carry_state``，计算 ``longbook_carry_gain = bpb_reset - bpb_carry``。"""
    if int(seg_len) < 2:
        raise ValueError(f"seg_len 必须 >= 2，收到 {seg_len}")
    if int(n_segments) < 2:
        raise ValueError(f"n_segments 必须 >= 2 才能衡量跨段 carry 增益，收到 {n_segments}")
    if token_bytes is None:
        raise ValueError("evaluate_longbook_carry 需要提供 token_bytes")

    dev = _infer_device(model, device)
    total_need = int(seg_len) * int(n_segments)
    loaded_books = list(books) if books is not None else []
    if not loaded_books and long_books_dir is not None:
        loaded_books = load_unseen_val_books(long_books_dir, min_len=total_need, n_books=int(n_books), seed=int(seed))

    eligible = [b for b in loaded_books if int(b[0].size(1)) >= total_need]
    if not eligible:
        return {
            "longbook_reset_bpb": None,
            "longbook_carry_bpb": None,
            "longbook_carry_gain": None,
            "n_books": 0,
            "seg_len": int(seg_len),
            "n_segments": int(n_segments),
            "carry_supported": False,
            "per_segment": [],
        }

    try:
        f_params = set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        f_params = set()
    carry_supported = "kda_carry_state" in f_params

    was_training = bool(model.training)
    has_lp = hasattr(model, "last_probes")
    saved_probes = getattr(model, "last_probes", None)
    model.eval()
    tb_dev = token_bytes.to(device=dev)

    seg_reset_loss = [0.0] * int(n_segments)
    seg_reset_bytes = [0.0] * int(n_segments)
    seg_carry_loss = [0.0] * int(n_segments)
    seg_carry_bytes = [0.0] * int(n_segments)

    try:
        for xb_cpu, yb_cpu in eligible[: int(n_books)]:
            carry_state: Any = None
            for seg_i in range(int(n_segments)):
                s0 = seg_i * int(seg_len)
                s1 = s0 + int(seg_len)
                xs = xb_cpu[:, s0:s1].to(dev)
                ys = yb_cpu[:, s0:s1].to(dev)

                # Arm A: 每段独立清态（reset_state）
                r_loss, r_bytes, _ = _compute_segment_loss_and_bytes(
                    model,
                    xs,
                    ys,
                    tb_dev,
                    reset_first=True,
                    carry_state=None,
                    use_carry=False,
                    f_params=f_params,
                    chunk_size=chunk_size,
                )
                seg_reset_loss[seg_i] += r_loss
                seg_reset_bytes[seg_i] += r_bytes

                # Arm B: 跨段续传 KDA+ 状态（kda_carry_state）
                c_loss, c_bytes, carry_state = _compute_segment_loss_and_bytes(
                    model,
                    xs,
                    ys,
                    tb_dev,
                    reset_first=(seg_i == 0),
                    carry_state=carry_state,
                    use_carry=carry_supported,
                    f_params=f_params,
                    chunk_size=chunk_size,
                )
                seg_carry_loss[seg_i] += c_loss
                seg_carry_bytes[seg_i] += c_bytes
    finally:
        if has_lp:
            model.last_probes = saved_probes
        model.train(was_training)

    ln2 = math.log(2.0)
    per_segment: list[dict[str, Any]] = []
    for seg_i in range(int(n_segments)):
        rb = seg_reset_loss[seg_i] / (ln2 * seg_reset_bytes[seg_i]) if seg_reset_bytes[seg_i] > 0 else None
        cb = seg_carry_loss[seg_i] / (ln2 * seg_carry_bytes[seg_i]) if seg_carry_bytes[seg_i] > 0 else None
        per_segment.append(
            {
                "segment_idx": seg_i,
                "reset_bpb": _round_opt(rb),
                "carry_bpb": _round_opt(cb),
                "gain": _round_opt((rb - cb) if (rb is not None and cb is not None) else None),
            }
        )

    start_i = 1 if skip_first_segment else 0
    tot_r_loss = sum(seg_reset_loss[start_i:])
    tot_r_bytes = sum(seg_reset_bytes[start_i:])
    tot_c_loss = sum(seg_carry_loss[start_i:])
    tot_c_bytes = sum(seg_carry_bytes[start_i:])

    bpb_reset = (tot_r_loss / (ln2 * tot_r_bytes)) if tot_r_bytes > 0 else None
    bpb_carry = (tot_c_loss / (ln2 * tot_c_bytes)) if tot_c_bytes > 0 else None
    gain = (bpb_reset - bpb_carry) if (bpb_reset is not None and bpb_carry is not None) else None

    return {
        "longbook_reset_bpb": _round_opt(bpb_reset),
        "longbook_carry_bpb": _round_opt(bpb_carry),
        "longbook_carry_gain": _round_opt(gain),
        "n_books": min(len(eligible), int(n_books)),
        "seg_len": int(seg_len),
        "n_segments": int(n_segments),
        "skip_first_segment": bool(skip_first_segment),
        "carry_supported": bool(carry_supported),
        "per_segment": per_segment,
    }


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_singlepass_long_books_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    long_books_dir: Path | str | None = None,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    eval_long_lens: Sequence[int] = (4096, 16384, 32768, 65536),
    n_books: int = 4,
    token_bytes: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    chunk_size: int = 512,
    seed: int = 20260410,
) -> dict[str, Any]:
    lb_dir = long_books_dir if long_books_dir is not None else getattr(bundle, "long_books_dir", None)
    tb = token_bytes if token_bytes is not None else getattr(bundle, "token_bytes", None)
    dev = device if device is not None else getattr(bundle, "device", None)
    res = evaluate_singlepass_long_books(
        model,
        long_books_dir=lb_dir,
        eval_long_lens=eval_long_lens,
        n_books=n_books,
        token_bytes=tb,
        device=dev,
        books=books,
        chunk_size=chunk_size,
        seed=seed,
        return_books=False,
    )
    assert isinstance(res, dict)
    return res


def run_longbook_carry_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    books: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    long_books_dir: Path | str | None = None,
    token_bytes: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    seg_len: int = 1024,
    n_segments: int = 4,
    n_books: int = 4,
    skip_first_segment: bool = True,
    seed: int = 20260410,
) -> dict[str, Any]:
    lb_dir = long_books_dir if long_books_dir is not None else getattr(bundle, "long_books_dir", None)
    tb = token_bytes if token_bytes is not None else getattr(bundle, "token_bytes", None)
    dev = device if device is not None else getattr(bundle, "device", None)
    return evaluate_longbook_carry(
        model,
        books=books,
        long_books_dir=lb_dir,
        token_bytes=tb,
        device=dev,
        seg_len=seg_len,
        n_segments=n_segments,
        n_books=n_books,
        skip_first_segment=skip_first_segment,
        seed=seed,
    )


__all__ = [
    "CANONICAL_LONG_BUCKETS",
    "evaluate_longbook_carry",
    "evaluate_singlepass_long_books",
    "run_longbook_carry_probe",
    "run_singlepass_long_books_probe",
]
