# -*- coding: utf-8 -*-
"""Batch=1 流式推理基准（``benchmark_batch1_streaming``）与空载步速基准（``idle_speed_bench``）。

核心能力：
1. ``benchmark_batch1_streaming``：
   - 默认 ``prefill=512, decode=128``，纯 CPU 与 CUDA 均无缝运行；
   - 自动适配 ``prefill + step_decode``（Loop-Omni v4/v5 原生流式）> ``generate`` > ``forward`` 回退；
   - 精确测量 **TTFT（首字延迟 ms）**、**Prefill / Decode 吞吐（tok/s）**、**峰值 VRAM（GiB）**
     与 **估算每词活跃权重读取量（``est_active_weight_mb_per_tok``，含 BF16 与 W4 外推）**；
2. ``idle_speed_bench``：
   - 复现历史 ``idle_speed_bench.json`` 口径（``warmup_steps + measure_steps``，输出
     ``mean/median/std/p10/p90 ms/step``、``tok/s``、峰值 VRAM 与相对 B0 的 ``t_eq_200m`` 折算比）。
"""
from __future__ import annotations

import inspect
import math
import statistics
import time
from typing import Any, Callable

import torch

from ..spec import call_with_supported_kwargs
from .val_bpb import _unpack_forward_output


def _infer_device(model: torch.nn.Module, device: torch.device | str | None = None) -> torch.device:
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
    if cfg is not None:
        vs = getattr(getattr(cfg, "model", cfg), "vocab_size", None)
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
    return 1024


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _peak_vram_gib(device: torch.device) -> tuple[float, float]:
    if device.type == "cuda" and torch.cuda.is_available():
        alloc = float(torch.cuda.max_memory_allocated(device)) / float(1024 ** 3)
        res = float(torch.cuda.max_memory_reserved(device)) / float(1024 ** 3)
        return round(alloc, 4), round(res, 4)
    return 0.0, 0.0


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = float(q) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _infer_bytes_per_param(model: torch.nn.Module) -> float:
    total_elems = 0
    total_bytes = 0
    seen: set[int] = set()
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = int(p.numel())
        total_elems += n
        total_bytes += n * int(p.element_size())
    if total_elems <= 0:
        return 2.0
    return float(total_bytes) / float(total_elems)


def estimate_active_weight_bytes_per_tok(
    model: torch.nn.Module,
    *,
    bytes_per_param: float | None = None,
    depth_mean: float | None = None,
    mean_k: float | None = None,
) -> dict[str, Any]:
    """估算 ``batch=1`` 增量解码每词活跃读取权重字节数（支持 MoE 稀疏、Core 循环倍率与块均摊 K）。

    若模型自带 ``estimate_active_weight_bytes_per_tok(...)`` 方法，则优先委托其精确账本。
    """
    custom_fn = getattr(model, "estimate_active_weight_bytes_per_tok", None)
    if callable(custom_fn):
        custom_val = custom_fn()
        if isinstance(custom_val, dict):
            return custom_val
        if isinstance(custom_val, (int, float)):
            bpt = float(custom_val)
            bpp = float(bytes_per_param) if bytes_per_param is not None else _infer_bytes_per_param(model)
            return {
                "total_params": sum(p.numel() for p in set(model.parameters())),
                "active_params_per_tok": bpt / max(bpp, 1e-6),
                "bytes_per_param": round(bpp, 3),
                "est_active_weight_mb_per_tok": round(bpt / float(1024 ** 2), 4),
                "est_active_weight_mb_per_tok_bf16": round((bpt / max(bpp, 1e-6)) * 2.0 / float(1024 ** 2), 4),
                "est_active_weight_mb_per_tok_w4": round((bpt / max(bpp, 1e-6)) * 0.5 / float(1024 ** 2), 4),
            }

    bpp = float(bytes_per_param) if bytes_per_param is not None else _infer_bytes_per_param(model)

    # 推断运行期 depth_mean 与动态块长 K（若有）
    lp = getattr(model, "last_probes", None)
    eff_depth = float(depth_mean) if (depth_mean is not None and math.isfinite(depth_mean)) else None
    if eff_depth is None and isinstance(lp, dict):
        d_raw = lp.get("depth_mean", lp.get("loop_depth_mean"))
        if torch.is_tensor(d_raw) and d_raw.numel() == 1:
            eff_depth = float(d_raw.detach().float().item())
        elif isinstance(d_raw, (int, float)) and not isinstance(d_raw, bool):
            eff_depth = float(d_raw)
    if eff_depth is None or not math.isfinite(eff_depth) or eff_depth < 0.0:
        eff_depth = float(getattr(getattr(model, "cfg", None), "loop_target_depth", 1.0))

    eff_k = float(mean_k) if (mean_k is not None and math.isfinite(mean_k) and mean_k >= 1.0) else None
    if eff_k is None and isinstance(lp, dict):
        k_raw = lp.get("mean_k_text", lp.get("mean_k"))
        if torch.is_tensor(k_raw) and k_raw.numel() == 1:
            eff_k = max(1.0, float(k_raw.detach().float().item()))
        elif isinstance(k_raw, (int, float)) and not isinstance(k_raw, bool):
            eff_k = max(1.0, float(k_raw))
    if eff_k is None:
        eff_k = 1.0

    # 查找各 MoE 模块的活跃比例 (top_k / num_experts)
    moe_active_frac_by_prefix: dict[str, float] = {}
    for m_name, mod in model.named_modules():
        n_exp = getattr(mod, "n_routed", getattr(mod, "num_experts", getattr(mod, "n_experts", None)))
        top_k = getattr(mod, "top_k", getattr(mod, "topk", None))
        if isinstance(n_exp, int) and n_exp > 0 and isinstance(top_k, int) and top_k > 0:
            moe_active_frac_by_prefix[m_name] = min(1.0, float(top_k) / float(n_exp))

    total_params = 0
    waking_params = 0
    active_params = 0.0
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = int(p.numel())
        total_params += n
        low = name.lower()
        # 睡眠双翼推理期不参与唤醒前向
        if "sleep_" in low or low.startswith("sleep."):
            continue
        waking_params += n

        # 词表查表仅读单行，lm_head 全词表读 1 次
        if "wte" in low or "lm_head" in low or "embed" in low:
            active_params += float(n)
            continue

        # 判断是否属于 routed MoE 3D 专家张量
        frac = 1.0
        if p.ndim == 3:
            for pfx, mf in moe_active_frac_by_prefix.items():
                if name.startswith(pfx + "."):
                    frac = mf
                    break

        # Core 层按 depth_mean / eff_k 计活跃权重读取
        is_core = low.startswith("core.") or ".core." in low
        mult = (eff_depth / eff_k) if is_core else 1.0
        active_params += float(n) * frac * mult

    active_bytes = active_params * bpp
    return {
        "total_params": int(total_params),
        "waking_params": int(waking_params),
        "active_params_per_tok": round(active_params, 1),
        "bytes_per_param": round(bpp, 3),
        "assumed_depth_mean": round(eff_depth, 4),
        "assumed_mean_k": round(eff_k, 4),
        "total_weight_mb": round(float(total_params) * bpp / float(1024 ** 2), 4),
        "est_active_weight_mb_per_tok": round(active_bytes / float(1024 ** 2), 4),
        "est_active_weight_mb_per_tok_bf16": round(active_params * 2.0 / float(1024 ** 2), 4),
        "est_active_weight_mb_per_tok_w4": round(active_params * 0.5 / float(1024 ** 2), 4),
    }


def _filter_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    if not kwargs:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


@torch.no_grad()
def benchmark_batch1_streaming(
    model: torch.nn.Module,
    *,
    prefill_len: int = 512,
    decode_len: int = 128,
    vocab_size: int | None = None,
    device: torch.device | str | None = None,
    cfg: Any = None,
    bundle: Any = None,
    warmup_iters: int = 1,
    measure_iters: int = 3,
    seed: int = 42,
    bytes_per_param: float | None = None,
    prompt_ids: torch.Tensor | None = None,
    **decode_kwargs: Any,
) -> dict[str, Any]:
    """实测 ``batch=1`` 流式推理性能：TTFT、Prefill/Decode ``tok/s``、峰值 VRAM 与活跃权重读 ``MB/tok``。

    支持纯 CPU 与 CUDA；优先使用 ``model.prefill + model.step_decode``，无原生流式接口时
    自动回退 ``model.generate`` 或增量 ``model.forward``。
    """
    p_len = int(prefill_len)
    d_len = int(decode_len)
    if p_len < 1 or d_len < 1:
        raise ValueError(f"prefill_len={p_len} 与 decode_len={d_len} 均必须 >= 1")
    n_warm = max(0, int(warmup_iters))
    n_meas = max(1, int(measure_iters))

    dev = _infer_device(model, device)
    V = _infer_vocab_size(model, vocab_size=vocab_size, cfg=cfg, bundle=bundle)

    if prompt_ids is not None:
        prompt = prompt_ids.to(device=dev, dtype=torch.long)
        if prompt.ndim == 1:
            prompt = prompt.unsqueeze(0)
        prompt = prompt[:1, :p_len]
        p_len = int(prompt.size(1))
    else:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        lo = 1 if V > 2 else 0
        prompt = torch.randint(lo, V, (1, p_len), dtype=torch.long, generator=gen).to(dev)

    has_streaming = callable(getattr(model, "prefill", None)) and callable(getattr(model, "step_decode", None))
    has_generate = callable(getattr(model, "generate", None))

    was_training = bool(model.training)
    model.eval()

    ttft_list_s: list[float] = []
    decode_list_s: list[float] = []
    total_list_s: list[float] = []

    if has_streaming:
        mode = "prefill_step_decode"
        pf_kw = _filter_kwargs(model.prefill, decode_kwargs)
        sd_kw = _filter_kwargs(model.step_decode, decode_kwargs)
    elif has_generate:
        mode = "generate"
        pf_kw = {}
        sd_kw = _filter_kwargs(model.generate, decode_kwargs)
    else:
        mode = "forward_fallback"
        pf_kw = _filter_kwargs(model.forward, decode_kwargs)
        sd_kw = pf_kw

    def _run_once() -> tuple[float, float]:
        if mode == "prefill_step_decode":
            _sync_device(dev)
            t0 = time.perf_counter()
            logits, state = model.prefill(prompt, **pf_kw)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            _sync_device(dev)
            t1 = time.perf_counter()
            for _ in range(d_len):
                logits_step, state = model.step_decode(next_tok, state, **sd_kw)
                next_tok = logits_step[:, -1:, :].argmax(dim=-1)
            _sync_device(dev)
            t2 = time.perf_counter()
            return (t1 - t0), (t2 - t1)

        if mode == "generate":
            _sync_device(dev)
            t0 = time.perf_counter()
            _ = model.generate(prompt, max_new_tokens=1, **sd_kw)
            _sync_device(dev)
            t1 = time.perf_counter()
            _ = model.generate(prompt, max_new_tokens=d_len, **sd_kw)
            _sync_device(dev)
            t2 = time.perf_counter()
            ttft_s = t1 - t0
            # decode 净耗时按全段减 TTFT（下限保护）
            dec_s = max(1e-6, (t2 - t1) - ttft_s) if d_len > 1 else max(1e-6, ttft_s)
            return ttft_s, dec_s

        # forward_fallback: 纯 forward 模型
        _sync_device(dev)
        t0 = time.perf_counter()
        logits0, _ = _unpack_forward_output(model(prompt, **pf_kw))
        if logits0 is None:
            raise RuntimeError("benchmark_batch1_streaming: model.forward 未返回 logits")
        cur_tok = logits0[:, -1:, :].argmax(dim=-1)
        _sync_device(dev)
        t1 = time.perf_counter()
        seq = prompt
        for _ in range(d_len):
            seq = torch.cat([seq, cur_tok], dim=1)
            # 防止极简模型受限于位置编码长度，保留末 p_len 窗口
            seq_in = seq[:, -p_len:]
            lg, _ = _unpack_forward_output(model(seq_in, **sd_kw))
            assert lg is not None
            cur_tok = lg[:, -1:, :].argmax(dim=-1)
        _sync_device(dev)
        t2 = time.perf_counter()
        return (t1 - t0), (t2 - t1)

    try:
        for _ in range(n_warm):
            _run_once()

        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)

        for _ in range(n_meas):
            ttft_s, dec_s = _run_once()
            ttft_list_s.append(max(1e-7, ttft_s))
            decode_list_s.append(max(1e-7, dec_s))
            total_list_s.append(max(1e-7, ttft_s + dec_s))
    finally:
        model.train(was_training)

    peak_alloc_gib, peak_res_gib = _peak_vram_gib(dev)
    weight_est = estimate_active_weight_bytes_per_tok(model, bytes_per_param=bytes_per_param)

    ttft_ms_vals = sorted(x * 1000.0 for x in ttft_list_s)
    dec_tps_vals = sorted(float(d_len) / x for x in decode_list_s)

    mean_ttft_s = sum(ttft_list_s) / len(ttft_list_s)
    mean_dec_s = sum(decode_list_s) / len(decode_list_s)
    mean_tot_s = sum(total_list_s) / len(total_list_s)

    decode_tps = float(d_len) / mean_dec_s
    prefill_tps = float(p_len) / mean_ttft_s
    total_tps = float(p_len + d_len) / mean_tot_s
    mb_per_tok = float(weight_est["est_active_weight_mb_per_tok"])
    eff_bw_gbs = (decode_tps * mb_per_tok) / 1024.0

    return {
        "mode": mode,
        "device": str(dev),
        "prefill_len": int(p_len),
        "decode_len": int(d_len),
        "warmup_iters": int(n_warm),
        "measure_iters": int(n_meas),
        "ttft_ms": round(mean_ttft_s * 1000.0, 3),
        "ttft_p50_ms": round(_percentile(ttft_ms_vals, 0.50), 3),
        "prefill_tok_per_sec": round(prefill_tps, 2),
        "decode_tok_per_sec": round(decode_tps, 2),
        "decode_p50_tok_per_sec": round(_percentile(dec_tps_vals, 0.50), 2),
        "ms_per_decode_tok": round((mean_dec_s * 1000.0) / float(d_len), 4),
        "total_tok_per_sec": round(total_tps, 2),
        "peak_vram_alloc_gib": peak_alloc_gib,
        "peak_vram_res_gib": peak_res_gib,
        "peak_vram_alloc_mb": round(peak_alloc_gib * 1024.0, 2),
        "peak_vram_res_mb": round(peak_res_gib * 1024.0, 2),
        **weight_est,
        "effective_bandwidth_gb_per_sec": round(eff_bw_gbs, 4),
    }


def idle_speed_bench(
    step_fn: Callable[[], Any] | None = None,
    *,
    model: torch.nn.Module | None = None,
    batch_fn: Callable[[], Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    tokens_per_step: int | None = None,
    warmup_steps: int = 5,
    measure_steps: int = 30,
    device: torch.device | str | None = None,
    b0_mean_ms: float | None = None,
    b0_median_ms: float | None = None,
    t_eq_scale: float = 1.35,
) -> dict[str, Any]:
    """空载步速基准测试（对齐历史 ``idle_speed_bench.json`` 口径）。

    可直接传入自定义 ``step_fn()``，或传入 ``(model, batch_fn[, optimizer])`` 执行标准前/反向测速。
    """
    n_warm = max(0, int(warmup_steps))
    n_meas = max(1, int(measure_steps))

    if step_fn is None:
        if model is None or batch_fn is None:
            raise ValueError("idle_speed_bench 必须提供 step_fn 或 (model, batch_fn)")
        dev = _infer_device(model, device)
        inferred_tps = [int(tokens_per_step) if tokens_per_step is not None else 0]

        def _default_step() -> dict[str, Any]:
            batch = batch_fn()
            if isinstance(batch, dict):
                x = batch["tokens"].to(dev)
                y = batch["targets"].to(dev)
            else:
                x, y = batch[0].to(dev), batch[1].to(dev)
            if inferred_tps[0] <= 0:
                inferred_tps[0] = int(x.numel())
            if optimizer is not None:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                _, loss = _unpack_forward_output(model(x, y))
                if loss is not None:
                    loss.backward()
                optimizer.step()
            else:
                model.eval()
                with torch.no_grad():
                    model(x, y)
            return {}

        eff_step_fn = _default_step
    else:
        dev = torch.device(device) if device is not None else (
            _infer_device(model, None) if model is not None else torch.device("cpu")
        )
        eff_step_fn = step_fn
        inferred_tps = [int(tokens_per_step) if tokens_per_step is not None else 0]

    for _ in range(n_warm):
        eff_step_fn()

    _sync_device(dev)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    step_ms: list[float] = []
    extra_depths: list[float] = []
    extra_slots: list[float] = []

    t_all0 = time.perf_counter()
    for _ in range(n_meas):
        _sync_device(dev)
        ts0 = time.perf_counter()
        info = eff_step_fn()
        _sync_device(dev)
        ts1 = time.perf_counter()
        step_ms.append(max(1e-4, (ts1 - ts0) * 1000.0))
        if isinstance(info, dict):
            if isinstance(info.get("depth_mean"), (int, float)):
                extra_depths.append(float(info["depth_mean"]))
            if isinstance(info.get("slot_rate"), (int, float)):
                extra_slots.append(float(info["slot_rate"]))
    total_measure_s = time.perf_counter() - t_all0

    peak_alloc_gib, peak_res_gib = _peak_vram_gib(dev)
    sorted_ms = sorted(step_ms)
    mean_ms = sum(step_ms) / len(step_ms)
    median_ms = _percentile(sorted_ms, 0.50)
    std_ms = statistics.pstdev(step_ms) if len(step_ms) > 1 else 0.0
    p10_ms = _percentile(sorted_ms, 0.10)
    p90_ms = _percentile(sorted_ms, 0.90)

    tps_eff = inferred_tps[0]
    mean_tps = (float(tps_eff) / (mean_ms / 1000.0)) if tps_eff > 0 else None
    median_tps = (float(tps_eff) / (median_ms / 1000.0)) if tps_eff > 0 else None

    out: dict[str, Any] = {
        "device": str(dev),
        "warmup_steps": int(n_warm),
        "measure_steps": int(n_meas),
        "tokens_per_step": int(tps_eff),
        "total_measure_s": round(total_measure_s, 4),
        "mean_ms_per_step": round(mean_ms, 3),
        "median_ms_per_step": round(median_ms, 3),
        "std_ms_per_step": round(std_ms, 3),
        "p10_ms_per_step": round(p10_ms, 3),
        "p90_ms_per_step": round(p90_ms, 3),
        "mean_tok_per_sec": round(mean_tps, 2) if mean_tps is not None else None,
        "median_tok_per_sec": round(median_tps, 2) if median_tps is not None else None,
        "peak_vram_alloc_gib": peak_alloc_gib,
        "peak_vram_res_gib": peak_res_gib,
    }
    if extra_depths:
        out["mean_depth"] = round(sum(extra_depths) / len(extra_depths), 4)
    if extra_slots:
        out["mean_slot_rate"] = round(sum(extra_slots) / len(extra_slots), 5)

    if b0_mean_ms is not None and float(b0_mean_ms) > 0.0:
        ratio_mean = mean_ms / float(b0_mean_ms)
        out["step_time_ratio_vs_b0_mean"] = round(ratio_mean, 4)
        out["speedup_vs_b0_mean"] = round(1.0 / max(ratio_mean, 1e-9), 4)
        out["t_eq_200m_ratio_vs_b0_mean"] = round(1.0 + float(t_eq_scale) * (ratio_mean - 1.0), 4)
    if b0_median_ms is not None and float(b0_median_ms) > 0.0:
        ratio_med = median_ms / float(b0_median_ms)
        out["step_time_ratio_vs_b0_median"] = round(ratio_med, 4)
        out["t_eq_200m_ratio_vs_b0_median"] = round(1.0 + float(t_eq_scale) * (ratio_med - 1.0), 4)
    return out


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口
# ---------------------------------------------------------------------------

def run_b1_bench_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    return call_with_supported_kwargs(
        benchmark_batch1_streaming,
        model,
        cfg=cfg,
        bundle=bundle,
        **kwargs,
    )


def run_idle_speed_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    _ = cfg
    fwd = dict(kwargs)
    if "step_fn" not in fwd and "batch_fn" not in fwd and bundle is not None:
        if getattr(bundle, "val_loader", None) is not None:
            cached = bundle.take_val_batches(1, 1)
            if cached:
                b0 = cached[0]
                fwd["batch_fn"] = lambda: b0
    return call_with_supported_kwargs(idle_speed_bench, model=model, **fwd)


__all__ = [
    "benchmark_batch1_streaming",
    "estimate_active_weight_bytes_per_tok",
    "idle_speed_bench",
    "run_b1_bench_probe",
    "run_idle_speed_probe",
]
