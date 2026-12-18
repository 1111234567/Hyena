"""评估：验证集 bpb（bits per byte）与采样输出。

bpb 按预测 token 的 UTF-8 字节数加权计算：
    bpb = 总损失(nats) / (ln2 * 总字节数)
该指标与词表大小无关，跨分词器、跨配置可比。
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path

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


@torch.no_grad()
def evaluate_bpb(
    model,
    batches,
    token_bytes: torch.Tensor,
    loop_steps: int | None = None,
) -> float:
    """在给定批次上计算 bpb。token_bytes 为每个 token id 的字节数张量（已就位）。

    前向按「行」分块（行间相互独立）：单行前向的输出分数矩阵（[序列长, 词表]）
    远小于整批，评估的显存峰值随之从「整批」降到「单行」。bpb 是全部位置的
    总量之比，与分块方式无关——评估结果不变，但不再为一次评估把显存池撑大
    （2026-10-03 实测：整批前向的峰值会把训练显存池从约 3.7GB 扩到约 7.3GB）。
    loop_steps 非 None 时透传给模型前向（供 Loop-Omni 多深度评估；GPT 传 None 兼容）。
    """
    if loop_steps is not None:
        loop_steps = int(loop_steps)
        if loop_steps < 1:
            raise ValueError(f"evaluate_bpb: loop_steps 必须 >= 1，得到 {loop_steps}")
    model.eval()
    total_loss = torch.zeros((), device=token_bytes.device)
    total_bytes = torch.zeros((), device=token_bytes.device)
    use_fused_ce = getattr(model, "ce_chunk_size", None) is not None
    for x, y in batches:
        if use_fused_ce:
            if y.numel() == 0:
                continue
            if loop_steps is not None:
                _, mean_loss = model(x, y, loop_steps=loop_steps)
            else:
                _, mean_loss = model(x, y)
            if mean_loss is not None:
                total_loss += mean_loss.float() * float(y.numel())
                total_bytes += token_bytes[y.reshape(-1)].sum()
                continue
        for i in range(x.size(0)):
            if loop_steps is not None:
                logits, _ = model(x[i:i + 1], loop_steps=loop_steps)   # 行级多深度前向
            else:
                logits, _ = model(x[i:i + 1])                          # 行级前向
            loss_tok = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y[i:i + 1].reshape(-1), reduction="none",
            )
            total_loss += loss_tok.sum()
            total_bytes += token_bytes[y[i:i + 1].reshape(-1)].sum()
    model.train()
    return float(total_loss / (math.log(2.0) * total_bytes))


@torch.no_grad()
def sample_and_save(model, tokenizer, prompts: list[str], device: torch.device,
                    samples_dir: Path, step: int,
                    max_new_tokens: int = SAMPLE_MAX_NEW_TOKENS,
                    suffix: str = "") -> Path:
    """用固定提示集合采样并把结果写入 samples 目录（suffix 用于区分手动检视）。"""
    model.eval()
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
    model.train()
    return path
