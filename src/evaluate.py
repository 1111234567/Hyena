"""评估：验证集 bpb（bits per byte）与采样输出。

bpb 按预测 token 的 UTF-8 字节数加权计算：
    bpb = 总损失(nats) / (ln2 * 总字节数)
该指标与词表大小无关，跨分词器、跨配置可比。
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

SAMPLE_MAX_NEW_TOKENS = 120
SAMPLE_TEMPERATURE = 0.8
SAMPLE_TOP_K = 50


@torch.no_grad()
def evaluate_bpb(model, batches, token_bytes: torch.Tensor) -> float:
    """在给定批次上计算 bpb。token_bytes 为每个 token id 的字节数张量（已就位）。"""
    model.eval()
    total_loss = torch.zeros((), device=token_bytes.device)
    total_bytes = torch.zeros((), device=token_bytes.device)
    for x, y in batches:
        logits, _ = model(x)
        loss_tok = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
        )
        total_loss += loss_tok.sum()
        total_bytes += token_bytes[y.reshape(-1)].sum()
    model.train()
    return float(total_loss / (math.log(2.0) * total_bytes))


@torch.no_grad()
def sample_and_save(model, tokenizer, prompts: list[str], device: torch.device,
                    samples_dir: Path, step: int,
                    max_new_tokens: int = SAMPLE_MAX_NEW_TOKENS,
                    suffix: str = "") -> Path:
    """用固定提示集合采样并把结果写入 samples 目录（suffix 用于区分手动检视）。"""
    model.eval()
    lines = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt) or [tokenizer.bos_id]
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            idx, max_new_tokens=max_new_tokens,
            temperature=SAMPLE_TEMPERATURE, top_k=SAMPLE_TOP_K,
        )
        text = tokenizer.decode(out[0].tolist())
        lines.append(f"### prompt {i}: {prompt!r}\n{text}\n")
    samples_dir = Path(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    path = samples_dir / f"step_{step:06d}{suffix}.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    model.train()
    return path
