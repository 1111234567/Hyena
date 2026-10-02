"""基线 GPT 模型（实验对象的样板）。

架构要点：RoPE（无位置嵌入）、QK-Norm、RMSNorm（无参数）、ReLU² 的 MLP、
无 bias、GQA 可选（n_head_kv <= n_head）。

满足基座契约（见主文档）：
    build_model(config) 构造并初始化；
    forward(idx, targets) -> (logits, loss)；loss 为 fp32 标量；
    generate(...) 采样；
    权重以 fp32 存储，前向内部转为计算精度（默认 bf16）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import pick_compute_dtype, pick_device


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


class RMSNorm(nn.Module):
    """无参数的 RMS 归一化。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=1e-6)


class Linear(nn.Linear):
    """前向时把权重转到输入 dtype（权重保持 fp32 供优化器使用）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype))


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
        # QK-Norm
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        # RoPE
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)
        # GQA：把 KV 头复制到查询头数
        if self.n_head_kv != self.n_head:
            rep = self.n_head // self.n_head_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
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


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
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
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None) -> torch.Tensor:
        """自回归采样（无 KV 缓存；小模型与采样检查足够用）。"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.sequence_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits.float(), dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def build_model(model_cfg, compute_dtype: torch.dtype | None = None) -> GPT:
    """由配置构造模型（契约入口）。"""
    if model_cfg.vocab_size is None:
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
