# -*- coding: utf-8 -*-
"""基线 GPT 模型（RoPE、QK-Norm、无参数 RMSNorm、ReLU² MLP、GQA、分块交叉熵）。

满足基座契约：
    build_gpt_model(model_cfg) / build_model(model_cfg) 构造并初始化；
    forward(idx, targets) -> (logits, loss)；loss 为 fp32 标量；
    generate(...) / generate_iter(...) 采样；
    权重以 fp32 存储，前向内部转为计算精度（默认 bf16）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.common import pick_compute_dtype, pick_device
from src.fp8 import fp8_linear

from ..nn.norm import Linear, RMSNorm
from ..nn.sampling import (
    _apply_repetition_penalty,
    _ban_repeat_ngrams,
    sample_next_token,
    validate_sampling_args,
)
from . import GPT_MODEL_SPEC, MODEL_REGISTRY, register_model


@dataclass
class GPTConfig:
    sequence_len: int
    vocab_size: int
    n_layer: int
    n_head: int
    n_head_kv: int
    n_embd: int
    head_dim: int

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd 必须能被 n_head 整除")
        if self.n_head % self.n_head_kv != 0:
            raise ValueError("n_head 必须是 n_head_kv 的整数倍")
        if self.n_embd // self.n_head != self.head_dim:
            raise ValueError("n_embd / n_head 必须等于 head_dim")


def build_rotary(seq_len: int, head_dim: int, base: float = 10000.0):
    """预计算 RoPE 的 cos/sin，形状 [seq_len, head_dim/2]（fp32）。"""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 [B, H, T, D] 的最后一维做相邻两分量的旋转（按序列长度截取预计算的 cos/sin）。"""
    T = x.size(2)
    cos = cos[:T][None, None].to(x.dtype)
    sin = sin[:T][None, None].to(x.dtype)
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x[..., 0], x[..., 1]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


def _causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """因果注意力：CUDA 上固定使用内存高效内核（mem_efficient）。"""
    if q.is_cuda:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_head_kv = cfg.n_head_kv
        self.head_dim = cfg.head_dim
        self.wq = Linear(cfg.n_embd, cfg.n_head * cfg.head_dim, bias=False)
        self.wk = Linear(cfg.n_embd, cfg.n_head_kv * cfg.head_dim, bias=False)
        self.wv = Linear(cfg.n_embd, cfg.n_head_kv * cfg.head_dim, bias=False)
        self.wo = Linear(cfg.n_head * cfg.head_dim, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _C = x.shape
        q = self.wq(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_head_kv, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_head_kv, self.head_dim).transpose(1, 2)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        if self.n_head_kv != self.n_head:
            rep = self.n_head // self.n_head_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = _causal_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(y)


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = 4 * cfg.n_embd
        self.fc = Linear(cfg.n_embd, hidden, bias=False)
        self.proj = Linear(hidden, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm()
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm()
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# 输出层损失（分块实现）
# ---------------------------------------------------------------------------

LOSS_CHUNK_POSITIONS = 2048


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """「线性输出层 + 交叉熵损失」的分块实现（训练路径）。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                chunk_size: int, use_fp8: bool):
        N = x.shape[0]
        w = weight if use_fp8 else weight.to(dtype=x.dtype)
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for start in range(0, N, chunk_size):
            xc = x[start:start + chunk_size]
            tc = targets[start:start + chunk_size]
            logits_c = fp8_linear(xc, w) if use_fp8 else F.linear(xc, w)
            total = total + F.cross_entropy(logits_c.float(), tc, reduction="sum")
        ctx.save_for_backward(x, weight, targets)
        ctx.chunk_size = int(chunk_size)
        ctx.use_fp8 = bool(use_fp8)
        return total / N

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, targets = ctx.saved_tensors
        N = x.shape[0]
        w16 = weight.to(dtype=x.dtype)
        grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight)
        scale = grad_out / N
        for start in range(0, N, ctx.chunk_size):
            xc = x[start:start + ctx.chunk_size]
            tc = targets[start:start + ctx.chunk_size]
            logits_c = (fp8_linear(xc, weight) if ctx.use_fp8
                        else F.linear(xc, w16)).float()
            probs = torch.softmax(logits_c, dim=-1)
            probs[torch.arange(tc.shape[0], device=x.device), tc] -= 1.0
            dlogits = (probs * scale).to(w16.dtype)
            grad_x[start:start + ctx.chunk_size] = dlogits @ w16
            grad_weight += (dlogits.t() @ xc).float()
        return grad_x, grad_weight, None, None, None


def chunked_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = LOSS_CHUNK_POSITIONS,
    use_fp8: bool = False,
) -> torch.Tensor:
    """分块的「线性 + 交叉熵」损失。"""
    return _ChunkedLinearCrossEntropy.apply(
        x, weight, targets, int(chunk_size), bool(use_fp8)
    )


class GPT(nn.Module):
    model_spec = GPT_MODEL_SPEC

    def __init__(self, cfg: GPTConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        self.matmul_fp8 = False
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm()
        self.lm_head = Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        cos, sin = build_rotary(cfg.sequence_len, cfg.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def init_weights(self) -> None:
        """GPT-2 风格初始化：常规参数 N(0, 0.02)；残差输出投影额外按 1/sqrt(2L) 缩放。"""
        for name, p in self.named_parameters():
            if name == "wte.weight":
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif name == "lm_head.weight":
                nn.init.normal_(p, mean=0.0, std=0.001)
            elif name.endswith("wo.weight") or name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * self.cfg.n_layer))
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_scaling_params(self) -> int:
        """用于训练预算推导的参数计数：变换矩阵 + 输出头（不含词嵌入表）。"""
        scale = [p for n, p in self.named_parameters() if n != "wte.weight"]
        return sum(p.numel() for p in scale)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.wte(idx)
        if x.dtype != self.compute_dtype:
            x = x.to(self.compute_dtype)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        x = self.norm_f(x)
        if targets is not None:
            loss = chunked_cross_entropy(
                x.reshape(-1, x.size(-1)), self.lm_head.weight, targets.reshape(-1),
                use_fp8=self.matmul_fp8,
            )
            return None, loss
        logits = self.lm_head(x)
        return logits, None

    _apply_repetition_penalty = staticmethod(_apply_repetition_penalty)
    _ban_repeat_ngrams = staticmethod(_ban_repeat_ngrams)

    @torch.no_grad()
    def generate_iter(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
    ):
        """自回归采样的流式版本：每个新 token yield 一次（int，单个 id）。"""
        validate_sampling_args(
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.sequence_len:]
            logits, _ = self(idx_cond)
            next_id = sample_next_token(
                logits[:, -1, :],
                idx_cond,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
            )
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
    ) -> torch.Tensor:
        """自回归采样（无 KV 缓存）。"""
        new_ids = list(self.generate_iter(
            idx, max_new_tokens,
            temperature=temperature, top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        ))
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)


def build_gpt_model(model_cfg, compute_dtype: torch.dtype | None = None) -> GPT:
    """由统一配置构造并初始化 GPT 基线模型。"""
    if getattr(model_cfg, "vocab_size", None) is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    cfg = GPTConfig(
        sequence_len=model_cfg.sequence_len,
        vocab_size=model_cfg.vocab_size,
        n_layer=model_cfg.depth,
        n_head=model_cfg.n_head,
        n_head_kv=model_cfg.n_head_kv,
        n_embd=model_cfg.n_embd,
        head_dim=model_cfg.head_dim,
    )
    model = GPT(cfg, compute_dtype=compute_dtype)
    model.init_weights()
    return model


def enable_matmul_fp8(model: nn.Module) -> None:
    """把模型内的线性层与输出损失切换为 8 位矩阵乘（训练实验开关）。"""
    bad = [
        name for name, m in model.named_modules()
        if isinstance(m, Linear)
        and (m.in_features % 16 != 0 or m.out_features % 16 != 0)
    ]
    if bad:
        raise ValueError(
            f"FP8 矩阵乘要求线性层维度为 16 的倍数；不合规层：{bad}"
        )
    for m in model.modules():
        if isinstance(m, Linear):
            m.use_fp8 = True
    model.matmul_fp8 = True


if GPT_MODEL_SPEC.name not in MODEL_REGISTRY:
    register_model(GPT_MODEL_SPEC)


__all__ = [
    "Block",
    "CausalSelfAttention",
    "GPT",
    "GPTConfig",
    "GPT_MODEL_SPEC",
    "LOSS_CHUNK_POSITIONS",
    "MLP",
    "RMSNorm",
    "_ChunkedLinearCrossEntropy",
    "_causal_attention",
    "apply_rotary",
    "build_gpt_model",
    "build_rotary",
    "chunked_cross_entropy",
    "enable_matmul_fp8",
]
