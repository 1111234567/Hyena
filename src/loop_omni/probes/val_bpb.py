# -*- coding: utf-8 -*-
"""统一 BPB（bits per byte）评测与采样模块。

职责：
1. 完整迁移原 ``src/evaluate.py`` 的 ``evaluate_bpb`` 与 ``sample_and_save``
   （100% 向后兼容签名、语义与返回类型，供 ``src/evaluate.py`` 单对象别名 shim 透出）；
2. 升级支持可选 ``body_start_idx``（如 ``t >= 4``），并提供 ``evaluate_bpb_split``
   同时返回 ``val_bpb_full`` 与 ``val_bpb_body``（保障 v4 / v5 同 token 集严格公平对照）；
3. 提供 ``evaluate_mm_bpb``（多模态验证流，严格跳过 ``targets < 0`` 视觉/音频占位槽）；
4. 提供 ``evaluate_rare_val_bpb``（按词频尾部 / 高 rank token 掩码评估长尾建模精度）。
"""
from __future__ import annotations

from collections.abc import Sequence
import inspect
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# 评估装载的每批行数（固定值，**不随训练的 micro_batch_size 变**）。
# 评估是逐行前向（行间独立），批行数只决定取数粒度；固定它才能保证评估口径
# 不随显存参数（micro batch）漂移——否则改 micro 就会改变评估集大小，历史 bpb 不可比。
# 评估集总量 = eval_batches × EVAL_BATCH_ROWS 行。
EVAL_BATCH_ROWS = 8

SAMPLE_MAX_NEW_TOKENS = 120
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_K = 50
# 解码约束（抑制小模型的重复倾向）：实测基线 distinct-2 仅 0.70~0.92，
# 加这两个后 0.975、最长重复片段 11 → 2。参数扫描结果见 CHANGELOG.md v0.19.2。
SAMPLE_REPETITION_PENALTY = 1.15
SAMPLE_NO_REPEAT_NGRAM_SIZE = 3


def _get_forward_params(model: torch.nn.Module) -> set[str]:
    try:
        return set(inspect.signature(model.forward).parameters)
    except (TypeError, ValueError):
        return set()


def _has_var_keyword(model: torch.nn.Module) -> bool:
    try:
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in inspect.signature(model.forward).parameters.values()
        )
    except (TypeError, ValueError):
        return False


def invoke_model_forward(
    model: torch.nn.Module,
    batch: Any,
    *,
    loop_steps: int | None = None,
    grad_scale: float | None = None,
    supports_grad_scale: bool = False,
    forward_params: set[str] | None = None,
    extra_kw: dict[str, Any] | None = None,
    omit_targets: bool = False,
) -> Any:
    """统一前向分派：兼容 ``(x, y)`` 文本元组与 ``mm_v3`` 多模态字典批次。"""
    params = forward_params if forward_params is not None else _get_forward_params(model)
    accepts_var_kw = _has_var_keyword(model)

    if isinstance(batch, dict):
        kw: dict[str, Any] = {}
        if "batch" in params:
            if omit_targets and "targets" in batch:
                kw["batch"] = {k: v for k, v in batch.items() if k != "targets"}
            else:
                kw["batch"] = batch
        else:
            for k, v in batch.items():
                if omit_targets and k == "targets":
                    continue
                if accepts_var_kw or k in params:
                    kw[k] = v
            if "idx" in params and "idx" not in kw and "tokens" in batch:
                kw["idx"] = batch["tokens"]
            if not omit_targets and "targets" in params and "targets" not in kw and "targets" in batch:
                kw["targets"] = batch["targets"]
        if loop_steps is not None and (accepts_var_kw or "loop_steps" in params):
            kw["loop_steps"] = int(loop_steps)
        if grad_scale is not None and supports_grad_scale:
            kw["grad_scale"] = grad_scale
        if extra_kw:
            for k, v in extra_kw.items():
                if accepts_var_kw or not params or k in params:
                    kw[k] = v
        return model(**kw)

    x, y = batch
    call_kw: dict[str, Any] = {}
    if loop_steps is not None and (accepts_var_kw or not params or "loop_steps" in params):
        call_kw["loop_steps"] = int(loop_steps)
    if grad_scale is not None and supports_grad_scale:
        call_kw["grad_scale"] = grad_scale
    if extra_kw:
        for k, v in extra_kw.items():
            if accepts_var_kw or not params or k in params:
                call_kw[k] = v
    if omit_targets:
        return model(x, **call_kw)
    return model(x, y, **call_kw)


def _unpack_forward_output(out: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """兼容模型前向返回 ``(logits, loss)`` / ``(logits, loss, carry)`` / 单张量 ``logits``。"""
    if isinstance(out, tuple):
        if len(out) >= 2:
            return out[0], out[1]
        if len(out) == 1:
            return out[0], None
        return None, None
    if torch.is_tensor(out):
        return out, None
    return None, None


def _slice_batch_row(batch: Any, row_idx: int) -> Any:
    """从元组或 ``mm_v3`` 字典批次切出单行 ``[1, ...]``（同步前缀切片 ``vision_patches`` / ``audio_mels``）。"""
    if isinstance(batch, dict):
        if "tokens" not in batch:
            return batch
        b_size = int(batch["tokens"].size(0))
        if b_size <= 1 and row_idx == 0:
            return batch
        sub: dict[str, Any] = {}
        mod = batch.get("modality_id")
        if torch.is_tensor(mod) and mod.ndim >= 2:
            vis_start = int((mod[:row_idx] == 1).sum().item())
            vis_end = vis_start + int((mod[row_idx : row_idx + 1] == 1).sum().item())
            aud_start = int((mod[:row_idx] == 2).sum().item())
            aud_end = aud_start + int((mod[row_idx : row_idx + 1] == 2).sum().item())
        else:
            vis_start = vis_end = aud_start = aud_end = None
        for k, v in batch.items():
            if not torch.is_tensor(v) or v.ndim == 0:
                sub[k] = v
            elif k == "vision_patches" and vis_start is not None:
                sub[k] = v[vis_start:vis_end]
            elif k in ("audio_mels", "audio_seg_id") and aud_start is not None:
                sub[k] = v[aud_start:aud_end]
            elif v.size(0) == b_size:
                sub[k] = v[row_idx : row_idx + 1]
            else:
                sub[k] = v
        return sub
    x, y = batch
    return x[row_idx : row_idx + 1], y[row_idx : row_idx + 1]


def _apply_body_mask(targets: torch.Tensor, body_start_idx: int | None) -> torch.Tensor:
    """将位置 ``t < body_start_idx`` 的目标掩蔽为 ``-100``（不修改原张量）。"""
    if body_start_idx is None or body_start_idx <= 0:
        return targets
    masked = targets.clone()
    if masked.ndim >= 2:
        masked[:, : min(int(body_start_idx), int(masked.size(1)))] = -100
    elif masked.ndim == 1:
        masked[: min(int(body_start_idx), int(masked.size(0)))] = -100
    return masked


def _validate_eval_args(
    loop_steps: int | None,
    body_start_idx: int | None,
    fn_name: str,
) -> tuple[int | None, int | None]:
    eff_loop: int | None = None
    if loop_steps is not None:
        eff_loop = int(loop_steps)
        if eff_loop < 1:
            raise ValueError(f"{fn_name}: loop_steps 必须 >= 1，得到 {eff_loop}")
    eff_body: int | None = None
    if body_start_idx is not None:
        eff_body = int(body_start_idx)
        if eff_body < 0:
            raise ValueError(f"{fn_name}: body_start_idx 必须 >= 0，得到 {eff_body}")
    return eff_loop, eff_body


@torch.no_grad()
def evaluate_bpb(
    model: torch.nn.Module,
    batches,
    token_bytes: torch.Tensor,
    loop_steps: int | None = None,
    *,
    body_start_idx: int | None = None,
) -> float:
    """在给定批次上计算 bpb。``token_bytes`` 为每个 token id 的字节数张量（已就位）。

    前向按「行」分块（行间相互独立）：单行前向的输出分数矩阵（[序列长, 词表]）
    远小于整批，评估的显存峰值随之从「整批」降到「单行」。bpb 是全部位置的
    总量之比，与分块方式无关——评估结果不变，但不再为一次评估把显存池撑大。
    - ``loop_steps`` 非 None 时透传给模型前向（供 Loop-Omni 多深度评估；GPT 传 None 兼容）。
    - ``body_start_idx`` 非 None（如 ``4``）时仅统计 ``t >= body_start_idx`` 的有效位置，
      用于 v4 / v5 同 token 集严格公平对照。
    """
    eff_loop, eff_body = _validate_eval_args(loop_steps, body_start_idx, "evaluate_bpb")
    was_training = bool(model.training)
    model.eval()
    total_loss = torch.zeros((), dtype=torch.float64, device=token_bytes.device)
    total_bytes = torch.zeros((), dtype=torch.float64, device=token_bytes.device)
    use_fused_ce = getattr(model, "ce_chunk_size", None) is not None
    vocab_n = int(token_bytes.numel())
    f_params = _get_forward_params(model)

    try:
        for batch in batches:
            is_dict = isinstance(batch, dict)
            if is_dict:
                x = batch.get("tokens")
                y = batch.get("targets")
                if x is None or y is None or y.numel() == 0:
                    continue
            else:
                x, y = batch
                if y.numel() == 0:
                    continue

            y_eff = _apply_body_mask(y, eff_body)

            if use_fused_ce:
                y_flat = y_eff.reshape(-1)
                valid = (y_flat >= 0) & (y_flat < vocab_n)
                n_valid = int(valid.sum().item())
                if n_valid == 0:
                    continue
                if is_dict:
                    call_batch = {**batch, "targets": y_eff}
                    _, mean_loss = _unpack_forward_output(
                        invoke_model_forward(model, call_batch, loop_steps=eff_loop, forward_params=f_params)
                    )
                else:
                    if eff_loop is not None:
                        _, mean_loss = _unpack_forward_output(model(x, y_eff, loop_steps=eff_loop))
                    else:
                        _, mean_loss = _unpack_forward_output(model(x, y_eff))
                if mean_loss is not None:
                    total_loss += mean_loss.detach().double().to(device=token_bytes.device) * float(n_valid)
                    valid_tb = valid.to(device=token_bytes.device)
                    y_safe_tb = y_flat.clamp(0, max(vocab_n - 1, 0)).to(device=token_bytes.device)
                    total_bytes += torch.where(
                        valid_tb,
                        token_bytes[y_safe_tb].double(),
                        total_bytes.new_zeros(y_safe_tb.shape),
                    ).sum()
                    continue

            for i in range(int(x.size(0))):
                y_row = y_eff[i : i + 1].reshape(-1)
                valid_row = (y_row >= 0) & (y_row < vocab_n)
                if not bool(valid_row.any().item()):
                    continue
                if is_dict:
                    row_batch = _slice_batch_row(batch, i)
                    logits, _ = _unpack_forward_output(
                        invoke_model_forward(
                            model, row_batch, loop_steps=eff_loop, forward_params=f_params, omit_targets=True
                        )
                    )
                else:
                    if eff_loop is not None:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1], loop_steps=eff_loop))
                    else:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1]))
                if logits is None:
                    continue
                y_ce = torch.where(valid_row, y_row, y_row.new_full(y_row.shape, -100))
                loss_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y_ce,
                    reduction="none",
                    ignore_index=-100,
                )
                total_loss += loss_tok.double().sum().to(device=token_bytes.device)
                valid_tb = valid_row.to(device=token_bytes.device)
                y_safe_tb = y_row.clamp(0, max(vocab_n - 1, 0)).to(device=token_bytes.device)
                total_bytes += torch.where(
                    valid_tb,
                    token_bytes[y_safe_tb].double(),
                    total_bytes.new_zeros(y_safe_tb.shape),
                ).sum()
    finally:
        model.train(was_training)

    denom = float(total_bytes.item())
    if denom <= 0.0:
        return float("nan")
    return float(total_loss.item() / (math.log(2.0) * denom))


@torch.no_grad()
def evaluate_bpb_split(
    model: torch.nn.Module,
    batches,
    token_bytes: torch.Tensor,
    *,
    body_start_idx: int = 4,
    loop_steps: int | None = None,
) -> dict[str, Any]:
    """同一前向（或同批次零漂移掩码）同时计算 ``val_bpb_full`` 与 ``val_bpb_body``（``t >= body_start_idx``）。

    保证 v4 与 v5 在完全相同的 token 集合上做严格公平对照，且数学恒等于分别调用
    ``evaluate_bpb(..., body_start_idx=None)`` 与 ``evaluate_bpb(..., body_start_idx=body_start_idx)``。
    """
    eff_loop, eff_body = _validate_eval_args(loop_steps, body_start_idx, "evaluate_bpb_split")
    assert eff_body is not None

    was_training = bool(model.training)
    model.eval()
    dev_tb = token_bytes.device
    vocab_n = int(token_bytes.numel())
    use_fused_ce = getattr(model, "ce_chunk_size", None) is not None
    f_params = _get_forward_params(model)

    full_loss = torch.zeros((), dtype=torch.float64, device=dev_tb)
    full_bytes = torch.zeros((), dtype=torch.float64, device=dev_tb)
    full_tokens = 0

    body_loss = torch.zeros((), dtype=torch.float64, device=dev_tb)
    body_bytes = torch.zeros((), dtype=torch.float64, device=dev_tb)
    body_tokens = 0

    try:
        for batch in batches:
            is_dict = isinstance(batch, dict)
            if is_dict:
                x = batch.get("tokens")
                y = batch.get("targets")
                if x is None or y is None or y.numel() == 0:
                    continue
            else:
                x, y = batch
                if y.numel() == 0:
                    continue

            if use_fused_ce:
                # Full pass (OOM-safe fused CE)
                y_full_flat = y.reshape(-1)
                valid_full = (y_full_flat >= 0) & (y_full_flat < vocab_n)
                n_full = int(valid_full.sum().item())
                if n_full > 0:
                    if is_dict:
                        _, loss_f = _unpack_forward_output(
                            invoke_model_forward(model, batch, loop_steps=eff_loop, forward_params=f_params)
                        )
                    elif eff_loop is not None:
                        _, loss_f = _unpack_forward_output(model(x, y, loop_steps=eff_loop))
                    else:
                        _, loss_f = _unpack_forward_output(model(x, y))
                    if loss_f is not None:
                        full_loss += loss_f.detach().double().to(device=dev_tb) * float(n_full)
                        full_tokens += n_full
                        vf_tb = valid_full.to(device=dev_tb)
                        ys_tb = y_full_flat.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                        full_bytes += torch.where(
                            vf_tb, token_bytes[ys_tb].double(), full_bytes.new_zeros(ys_tb.shape)
                        ).sum()

                # Body pass (t >= body_start_idx)
                if eff_body == 0:
                    body_loss = full_loss.clone()
                    body_bytes = full_bytes.clone()
                    body_tokens = full_tokens
                else:
                    y_body = _apply_body_mask(y, eff_body)
                    y_body_flat = y_body.reshape(-1)
                    valid_body = (y_body_flat >= 0) & (y_body_flat < vocab_n)
                    n_body = int(valid_body.sum().item())
                    if n_body > 0:
                        if is_dict:
                            _, loss_b = _unpack_forward_output(
                                invoke_model_forward(
                                    model, {**batch, "targets": y_body}, loop_steps=eff_loop, forward_params=f_params
                                )
                            )
                        elif eff_loop is not None:
                            _, loss_b = _unpack_forward_output(model(x, y_body, loop_steps=eff_loop))
                        else:
                            _, loss_b = _unpack_forward_output(model(x, y_body))
                        if loss_b is not None:
                            body_loss += loss_b.detach().double().to(device=dev_tb) * float(n_body)
                            body_tokens += n_body
                            vb_tb = valid_body.to(device=dev_tb)
                            ysb_tb = y_body_flat.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                            body_bytes += torch.where(
                                vb_tb, token_bytes[ysb_tb].double(), body_bytes.new_zeros(ysb_tb.shape)
                            ).sum()
                continue

            # 非 fused CE 路径：单次逐行前向同时精确结算 full 与 body
            seq_t = int(y.size(-1))
            pos_idx = torch.arange(seq_t, device=y.device)
            body_pos_mask = pos_idx >= eff_body

            for i in range(int(x.size(0))):
                y_row = y[i : i + 1].reshape(-1)
                valid_full_row = (y_row >= 0) & (y_row < vocab_n)
                if not bool(valid_full_row.any().item()):
                    continue
                if is_dict:
                    row_batch = _slice_batch_row(batch, i)
                    logits, _ = _unpack_forward_output(
                        invoke_model_forward(
                            model, row_batch, loop_steps=eff_loop, forward_params=f_params, omit_targets=True
                        )
                    )
                else:
                    if eff_loop is not None:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1], loop_steps=eff_loop))
                    else:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1]))
                if logits is None:
                    continue

                y_ce = torch.where(valid_full_row, y_row, y_row.new_full(y_row.shape, -100))
                loss_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y_ce,
                    reduction="none",
                    ignore_index=-100,
                ).double()

                vf_tb = valid_full_row.to(device=dev_tb)
                ys_tb = y_row.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                tok_b = token_bytes[ys_tb].double()

                full_loss += loss_tok.sum().to(device=dev_tb)
                full_bytes += torch.where(vf_tb, tok_b, full_bytes.new_zeros(ys_tb.shape)).sum()
                full_tokens += int(valid_full_row.sum().item())

                valid_body_row = valid_full_row & body_pos_mask
                if bool(valid_body_row.any().item()):
                    vb_tb = valid_body_row.to(device=dev_tb)
                    body_loss += torch.where(valid_body_row, loss_tok, loss_tok.new_zeros(loss_tok.shape)).sum().to(
                        device=dev_tb
                    )
                    body_bytes += torch.where(vb_tb, tok_b, body_bytes.new_zeros(ys_tb.shape)).sum()
                    body_tokens += int(valid_body_row.sum().item())
    finally:
        model.train(was_training)

    ln2 = math.log(2.0)
    fb = float(full_bytes.item())
    bb = float(body_bytes.item())
    val_full = float(full_loss.item() / (ln2 * fb)) if fb > 0.0 else float("nan")
    val_body = float(body_loss.item() / (ln2 * bb)) if bb > 0.0 else float("nan")
    delta = (
        float(val_body - val_full)
        if (math.isfinite(val_full) and math.isfinite(val_body))
        else float("nan")
    )
    return {
        "val_bpb_full": val_full,
        "val_bpb_body": val_body,
        "delta_body_minus_full": delta,
        "body_start_idx": int(eff_body),
        "full_tokens": int(full_tokens),
        "body_tokens": int(body_tokens),
        "full_bytes": fb,
        "body_bytes": bb,
    }


@torch.no_grad()
def evaluate_mm_bpb(
    model: torch.nn.Module,
    val_batches,
    token_bytes: torch.Tensor,
    *,
    body_start_idx: int | None = None,
    loop_steps: int | None = None,
    return_details: bool = False,
) -> float | dict[str, Any]:
    """多模态验证集 BPB（只读提炼自 ``src/train.py::_evaluate_mm_v3_bpb``）。

    严格跳过 ``targets < 0``（如 ``-100`` 视觉/音频占位槽）与越界 ID；
    支持可选 ``body_start_idx`` 与 ``loop_steps``。
    """
    eff_loop, eff_body = _validate_eval_args(loop_steps, body_start_idx, "evaluate_mm_bpb")
    was_training = bool(model.training)
    model.eval()
    dev_tb = token_bytes.device
    vocab_n = int(token_bytes.numel())
    total_loss = torch.zeros((), dtype=torch.float64, device=dev_tb)
    total_bytes = torch.zeros((), dtype=torch.float64, device=dev_tb)
    n_valid_total = 0

    try:
        f_params = _get_forward_params(model)
        for batch in val_batches:
            if isinstance(batch, dict):
                raw_targets = batch.get("targets")
                if raw_targets is None:
                    continue
                targets = _apply_body_mask(raw_targets, eff_body)
                call_batch = batch if (eff_body is None or eff_body == 0) else {**batch, "targets": targets}
                logits, loss = _unpack_forward_output(
                    invoke_model_forward(model, call_batch, loop_steps=eff_loop, forward_params=f_params)
                )
            else:
                x, raw_targets = batch
                targets = _apply_body_mask(raw_targets, eff_body)
                logits, loss = _unpack_forward_output(
                    invoke_model_forward(model, (x, targets), loop_steps=eff_loop, forward_params=f_params)
                )

            flat_t = targets.reshape(-1)
            valid = (flat_t >= 0) & (flat_t < vocab_n)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            if loss is not None:
                total_loss += float(loss.detach().float().item()) * float(n_valid)
            elif logits is not None:
                y_ce = torch.where(valid, flat_t, flat_t.new_full(flat_t.shape, -100))
                loss_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y_ce,
                    reduction="none",
                    ignore_index=-100,
                )
                total_loss += loss_tok.double().sum().to(device=dev_tb)
            else:
                continue

            n_valid_total += n_valid
            valid_tb = valid.to(device=dev_tb)
            y_safe = flat_t.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
            total_bytes += torch.where(
                valid_tb, token_bytes[y_safe].double(), total_bytes.new_zeros(y_safe.shape)
            ).sum()
    finally:
        model.train(was_training)

    denom = float(total_bytes.item())
    bpb = float(total_loss.item() / (math.log(2.0) * denom)) if denom > 0.0 else float("nan")
    if not return_details:
        return bpb
    return {
        "val_bpb_mm": bpb,
        "body_start_idx": eff_body,
        "n_valid_tokens": int(n_valid_total),
        "total_bytes": denom,
    }


def _build_rare_token_mask(
    batches,
    vocab_size: int,
    *,
    token_freqs: torch.Tensor | Sequence[float] | None = None,
    rare_mask: torch.Tensor | None = None,
    rare_id_min: int | None = None,
    rare_quantile: float = 0.20,
    device: torch.device,
) -> tuple[torch.Tensor, str]:
    """构造长度 ``vocab_size`` 的布尔掩码（True = 长尾稀有词）。"""
    if not (0.0 < float(rare_quantile) < 1.0):
        raise ValueError(f"rare_quantile 必须在 (0, 1) 内，得到 {rare_quantile}")

    if rare_mask is not None:
        m = rare_mask.to(device=device, dtype=torch.bool).reshape(-1)
        if int(m.numel()) != vocab_size:
            raise ValueError(f"rare_mask 长度 {m.numel()} != vocab_size {vocab_size}")
        return m, "mask"

    if token_freqs is not None:
        freqs = (
            token_freqs.detach().float().to(device=device).reshape(-1)
            if torch.is_tensor(token_freqs)
            else torch.tensor(list(token_freqs), dtype=torch.float32, device=device)
        )
        if int(freqs.numel()) != vocab_size:
            raise ValueError(f"token_freqs 长度 {freqs.numel()} != vocab_size {vocab_size}")
        pos_freqs = freqs[freqs > 0]
        if pos_freqs.numel() > 0:
            thresh = torch.quantile(pos_freqs, float(rare_quantile))
            return (freqs <= thresh), "token_freqs"
        thresh = torch.quantile(freqs, float(rare_quantile))
        return (freqs <= thresh), "token_freqs"

    if rare_id_min is not None:
        ids = torch.arange(vocab_size, device=device)
        return (ids >= int(rare_id_min)), "id_min"

    # 默认 BPE 合并 rank 尾部（高 token_id = 长尾低频词）；若样本中未命中则回退按批次词频尾部统计
    rank_cut = min(vocab_size - 1, max(1, int(round((1.0 - float(rare_quantile)) * vocab_size))))
    ids = torch.arange(vocab_size, device=device)
    rank_mask = ids >= rank_cut

    emp_counts = torch.zeros((vocab_size,), dtype=torch.long, device=device)
    hits_rank = 0
    for batch in batches:
        y = batch.get("targets") if isinstance(batch, dict) else batch[1]
        if y is None:
            continue
        yf = y.reshape(-1)
        valid = (yf >= 0) & (yf < vocab_size)
        if bool(valid.any().item()):
            yv = yf[valid].to(device=device)
            emp_counts.index_add_(0, yv, torch.ones_like(yv, dtype=torch.long))
            hits_rank += int(rank_mask[yv].sum().item())

    if hits_rank > 0:
        return rank_mask, "rank_tail"

    seen_counts = emp_counts[emp_counts > 0].float()
    if seen_counts.numel() == 0:
        return rank_mask, "rank_tail"
    thresh = torch.quantile(seen_counts, float(rare_quantile))
    return (emp_counts > 0) & (emp_counts.float() <= thresh), "empirical_tail"


@torch.no_grad()
def evaluate_rare_val_bpb(
    model: torch.nn.Module,
    batches,
    token_bytes: torch.Tensor,
    *,
    token_freqs: torch.Tensor | Sequence[float] | None = None,
    rare_mask: torch.Tensor | None = None,
    rare_id_min: int | None = None,
    rare_quantile: float = 0.20,
    body_start_idx: int | None = None,
    loop_steps: int | None = None,
) -> dict[str, Any]:
    """按词频尾部 / 高 rank token 掩码评估长尾建模精度（``rare_val_bpb``）。"""
    eff_loop, eff_body = _validate_eval_args(loop_steps, body_start_idx, "evaluate_rare_val_bpb")
    batch_list = list(batches)
    dev_tb = token_bytes.device
    vocab_n = int(token_bytes.numel())

    r_mask, criterion = _build_rare_token_mask(
        batch_list,
        vocab_n,
        token_freqs=token_freqs,
        rare_mask=rare_mask,
        rare_id_min=rare_id_min,
        rare_quantile=rare_quantile,
        device=dev_tb,
    )

    was_training = bool(model.training)
    model.eval()
    f_params = _get_forward_params(model)
    use_fused_ce = getattr(model, "ce_chunk_size", None) is not None

    all_loss = torch.zeros((), dtype=torch.float64, device=dev_tb)
    all_bytes = torch.zeros((), dtype=torch.float64, device=dev_tb)
    all_tokens = 0

    rare_loss = torch.zeros((), dtype=torch.float64, device=dev_tb)
    rare_bytes = torch.zeros((), dtype=torch.float64, device=dev_tb)
    rare_tokens = 0

    try:
        for batch in batch_list:
            is_dict = isinstance(batch, dict)
            if is_dict:
                x = batch.get("tokens")
                y = batch.get("targets")
                if x is None or y is None or y.numel() == 0:
                    continue
            else:
                x, y = batch
                if y.numel() == 0:
                    continue

            y_eff = _apply_body_mask(y, eff_body)

            if use_fused_ce:
                # Full
                yf = y_eff.reshape(-1)
                vf = (yf >= 0) & (yf < vocab_n)
                n_all = int(vf.sum().item())
                if n_all > 0:
                    call_b = ({**batch, "targets": y_eff} if is_dict else (x, y_eff))
                    _, loss_a = _unpack_forward_output(
                        invoke_model_forward(model, call_b, loop_steps=eff_loop, forward_params=f_params)
                    )
                    if loss_a is not None:
                        all_loss += loss_a.detach().double().to(device=dev_tb) * float(n_all)
                        all_tokens += n_all
                        vf_tb = vf.to(device=dev_tb)
                        ys_tb = yf.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                        all_bytes += torch.where(
                            vf_tb, token_bytes[ys_tb].double(), all_bytes.new_zeros(ys_tb.shape)
                        ).sum()

                # Rare masked targets
                r_mask_y = r_mask.to(device=y_eff.device)
                is_rare = vf & r_mask_y[yf.clamp(0, max(vocab_n - 1, 0))]
                n_rare = int(is_rare.sum().item())
                if n_rare > 0:
                    y_rare = torch.where(
                        is_rare.view_as(y_eff), y_eff, y_eff.new_full(y_eff.shape, -100)
                    )
                    call_r = ({**batch, "targets": y_rare} if is_dict else (x, y_rare))
                    _, loss_r = _unpack_forward_output(
                        invoke_model_forward(model, call_r, loop_steps=eff_loop, forward_params=f_params)
                    )
                    if loss_r is not None:
                        rare_loss += loss_r.detach().double().to(device=dev_tb) * float(n_rare)
                        rare_tokens += n_rare
                        vr_tb = is_rare.to(device=dev_tb)
                        ys_tb = yf.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                        rare_bytes += torch.where(
                            vr_tb, token_bytes[ys_tb].double(), rare_bytes.new_zeros(ys_tb.shape)
                        ).sum()
                continue

            r_mask_y = r_mask.to(device=y_eff.device)
            for i in range(int(x.size(0))):
                y_row = y_eff[i : i + 1].reshape(-1)
                valid_row = (y_row >= 0) & (y_row < vocab_n)
                if not bool(valid_row.any().item()):
                    continue
                if is_dict:
                    row_b = _slice_batch_row(batch, i)
                    logits, _ = _unpack_forward_output(
                        invoke_model_forward(
                            model, row_b, loop_steps=eff_loop, forward_params=f_params, omit_targets=True
                        )
                    )
                else:
                    if eff_loop is not None:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1], loop_steps=eff_loop))
                    else:
                        logits, _ = _unpack_forward_output(model(x[i : i + 1]))
                if logits is None:
                    continue

                y_ce = torch.where(valid_row, y_row, y_row.new_full(y_row.shape, -100))
                loss_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    y_ce,
                    reduction="none",
                    ignore_index=-100,
                ).double()

                vf_tb = valid_row.to(device=dev_tb)
                ys_tb = y_row.clamp(0, max(vocab_n - 1, 0)).to(device=dev_tb)
                tok_b = token_bytes[ys_tb].double()

                all_loss += loss_tok.sum().to(device=dev_tb)
                all_bytes += torch.where(vf_tb, tok_b, all_bytes.new_zeros(ys_tb.shape)).sum()
                all_tokens += int(valid_row.sum().item())

                rare_row = valid_row & r_mask_y[y_row.clamp(0, max(vocab_n - 1, 0))]
                if bool(rare_row.any().item()):
                    vr_tb = rare_row.to(device=dev_tb)
                    rare_loss += torch.where(rare_row, loss_tok, loss_tok.new_zeros(loss_tok.shape)).sum().to(
                        device=dev_tb
                    )
                    rare_bytes += torch.where(vr_tb, tok_b, rare_bytes.new_zeros(ys_tb.shape)).sum()
                    rare_tokens += int(rare_row.sum().item())
    finally:
        model.train(was_training)

    ln2 = math.log(2.0)
    ab = float(all_bytes.item())
    rb = float(rare_bytes.item())
    val_bpb = float(all_loss.item() / (ln2 * ab)) if ab > 0.0 else float("nan")
    rare_bpb = float(rare_loss.item() / (ln2 * rb)) if rb > 0.0 else float("nan")
    return {
        "rare_val_bpb": rare_bpb,
        "val_bpb": val_bpb,
        "rare_tokens": int(rare_tokens),
        "total_tokens": int(all_tokens),
        "rare_frac": (float(rare_tokens) / float(all_tokens)) if all_tokens > 0 else 0.0,
        "rare_bytes": rb,
        "rare_criterion": criterion,
    }


@torch.no_grad()
def sample_and_save(
    model,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    samples_dir: Path,
    step: int,
    max_new_tokens: int = SAMPLE_MAX_NEW_TOKENS,
    suffix: str = "",
) -> Path:
    """用固定提示集合采样并把结果写入 samples 目录（suffix 用于区分手动检视）。"""
    was_training = bool(model.training)
    model.eval()
    try:
        gen_kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "temperature": SAMPLE_TEMPERATURE,
            "top_k": SAMPLE_TOP_K,
            "repetition_penalty": SAMPLE_REPETITION_PENALTY,
            "no_repeat_ngram_size": SAMPLE_NO_REPEAT_NGRAM_SIZE,
        }
        try:
            if "last_token_only" in inspect.signature(model.generate).parameters:
                gen_kwargs["last_token_only"] = True
        except (TypeError, ValueError):
            pass
        lines = []
        for i, prompt in enumerate(prompts):
            ids = tokenizer.encode(prompt) or [tokenizer.bos_id]
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            out = model.generate(idx, **gen_kwargs)
            text = tokenizer.decode(out[0].tolist())
            lines.append(f"### prompt {i}: {prompt!r}\n{text}\n")
        samples_dir = Path(samples_dir)
        samples_dir.mkdir(parents=True, exist_ok=True)
        path = samples_dir / f"step_{step:06d}{suffix}.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------
# PROBE_REGISTRY 适配入口（支持 DataBundle 自动取批或显式传 batches）
# ---------------------------------------------------------------------------

def _resolve_eval_inputs(
    cfg: Any = None,
    bundle: Any = None,
    batches: Any = None,
    token_bytes: torch.Tensor | None = None,
    eval_batches: int | None = None,
    rows_per_batch: int = EVAL_BATCH_ROWS,
) -> tuple[list[Any], torch.Tensor]:
    if token_bytes is None:
        if bundle is not None and getattr(bundle, "token_bytes", None) is not None:
            token_bytes = bundle.token_bytes
        else:
            raise ValueError("val_bpb 探针需要提供 token_bytes 或含 token_bytes 的 DataBundle")

    if batches is None:
        if bundle is None or not hasattr(bundle, "take_val_batches"):
            raise ValueError("val_bpb 探针需要提供 batches 或含 val_loader 的 DataBundle")
        n_b = (
            int(eval_batches)
            if eval_batches is not None
            else int(getattr(getattr(cfg, "eval", None), "eval_batches", 4))
        )
        batches = bundle.take_val_batches(n_b, rows_per_batch)
    return list(batches), token_bytes


def run_val_bpb_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    batches: Any = None,
    token_bytes: torch.Tensor | None = None,
    body_start_idx: int = 4,
    loop_steps: int | None = None,
    include_rare: bool = True,
    token_freqs: torch.Tensor | Sequence[float] | None = None,
    rare_mask: torch.Tensor | None = None,
    rare_id_min: int | None = None,
    rare_quantile: float = 0.20,
    eval_batches: int | None = None,
    rows_per_batch: int = EVAL_BATCH_ROWS,
) -> dict[str, Any]:
    """统一 ``val_bpb`` 探针入口：一次产出 ``val_bpb`` / ``val_bpb_full`` / ``val_bpb_body`` 及可选 ``rare_val_bpb``。"""
    batch_list, tb = _resolve_eval_inputs(
        cfg, bundle, batches, token_bytes, eval_batches=eval_batches, rows_per_batch=rows_per_batch
    )
    split_res = evaluate_bpb_split(
        model, batch_list, tb, body_start_idx=body_start_idx, loop_steps=loop_steps
    )
    out: dict[str, Any] = {
        "val_bpb": split_res["val_bpb_full"],
        **split_res,
    }
    if include_rare:
        rare_res = evaluate_rare_val_bpb(
            model,
            batch_list,
            tb,
            token_freqs=token_freqs,
            rare_mask=rare_mask,
            rare_id_min=rare_id_min,
            rare_quantile=rare_quantile,
            body_start_idx=body_start_idx,
            loop_steps=loop_steps,
        )
        out["rare_val_bpb"] = rare_res["rare_val_bpb"]
        out["rare_tokens"] = rare_res["rare_tokens"]
        out["rare_frac"] = rare_res["rare_frac"]
        out["rare_criterion"] = rare_res["rare_criterion"]
    return out


def run_rare_val_bpb_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    batches: Any = None,
    token_bytes: torch.Tensor | None = None,
    token_freqs: torch.Tensor | Sequence[float] | None = None,
    rare_mask: torch.Tensor | None = None,
    rare_id_min: int | None = None,
    rare_quantile: float = 0.20,
    body_start_idx: int | None = None,
    loop_steps: int | None = None,
    eval_batches: int | None = None,
    rows_per_batch: int = EVAL_BATCH_ROWS,
) -> dict[str, Any]:
    batch_list, tb = _resolve_eval_inputs(
        cfg, bundle, batches, token_bytes, eval_batches=eval_batches, rows_per_batch=rows_per_batch
    )
    return evaluate_rare_val_bpb(
        model,
        batch_list,
        tb,
        token_freqs=token_freqs,
        rare_mask=rare_mask,
        rare_id_min=rare_id_min,
        rare_quantile=rare_quantile,
        body_start_idx=body_start_idx,
        loop_steps=loop_steps,
    )


def run_mm_bpb_probe(
    model: torch.nn.Module,
    cfg: Any = None,
    bundle: Any = None,
    *,
    val_batches: Any = None,
    batches: Any = None,
    token_bytes: torch.Tensor | None = None,
    body_start_idx: int | None = None,
    loop_steps: int | None = None,
    eval_batches: int | None = None,
    rows_per_batch: int = EVAL_BATCH_ROWS,
) -> dict[str, Any]:
    src_batches = val_batches if val_batches is not None else batches
    batch_list, tb = _resolve_eval_inputs(
        cfg, bundle, src_batches, token_bytes, eval_batches=eval_batches, rows_per_batch=rows_per_batch
    )
    res = evaluate_mm_bpb(
        model,
        batch_list,
        tb,
        body_start_idx=body_start_idx,
        loop_steps=loop_steps,
        return_details=True,
    )
    assert isinstance(res, dict)
    return res


__all__ = [
    "EVAL_BATCH_ROWS",
    "SAMPLE_MAX_NEW_TOKENS",
    "SAMPLE_NO_REPEAT_NGRAM_SIZE",
    "SAMPLE_REPETITION_PENALTY",
    "SAMPLE_TEMPERATURE",
    "SAMPLE_TOP_K",
    "evaluate_bpb",
    "evaluate_bpb_split",
    "evaluate_mm_bpb",
    "evaluate_rare_val_bpb",
    "invoke_model_forward",
    "run_mm_bpb_probe",
    "run_rare_val_bpb_probe",
    "run_val_bpb_probe",
    "sample_and_save",
]
