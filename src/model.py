"""基线 GPT 模型（模型层样板）。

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
from torch.nn.attention import SDPBackend, sdpa_kernel

from .common import pick_compute_dtype, pick_device
from .fp8 import fp8_linear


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
    """前向时把权重转到输入 dtype（权重保持 fp32 供优化器使用）。

    use_fp8 为实验开关（默认关）：开时矩阵乘走 8 位精度（见 fp8 模块），
    由 enable_matmul_fp8() 在装配期设置。
    """

    use_fp8 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            return fp8_linear(x, self.weight)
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


def _causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """因果注意力：CUDA 上固定使用内存高效内核（mem_efficient）。

    Windows 版 PyTorch（官方轮子）未编译 flash attention，默认内核选择在此
    环境下落到费显存的路径（2048 序列、单批 8 行时峰值 10GB，超出 8GB 显存
    红线、触发系统换页——2026-10-03 实测）。显式绑定 mem_efficient：同场景
    峰值 5.4GB、速度快一倍以上。CPU 没有该内核，走默认路径（供测试使用）。
    """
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

LOSS_CHUNK_POSITIONS = 2048   # 分块损失的单块位置数（峰值显存 ≈ 块级；可调）


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    """「线性输出层 + 交叉熵损失」的分块实现（训练路径）。

    动机：直接做法是一次物化全量「输出分数」（[位置数, 词表] 的矩阵——例如
    8192 个位置 × 32768 个词，bf16 约 512 MB，再做 fp32 精度转换合计约
    1.5 GB），且整个矩阵要保留到反向传播。这部分显存只与批大小有关、与模型
    大小无关，是训练显存的主要占用之一（实测：4 层与 8 层模型总占用几乎相同）。

    本实现把「位置」维切成小块，逐块做线性层 → 交叉熵 → 求和；反向时逐块
    重算输出分数（线性层计算便宜——用重算换掉大矩阵的保存）。峰值显存从
    「全量」降到「单块」。

    数学上与直接做法等价：交叉熵的 softmax 在每个位置对词表独立计算，分块
    只改变位置的遍历与求和顺序，不改变任何位置的数值。
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                chunk_size: int, use_fp8: bool):
        # x: [N, C]（计算精度）；weight: [V, C]（fp32 参数）；targets: [N]（int64）
        N = x.shape[0]
        w = weight if use_fp8 else weight.to(dtype=x.dtype)
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for start in range(0, N, chunk_size):
            xc = x[start:start + chunk_size]
            tc = targets[start:start + chunk_size]
            # 块级输出分数（use_fp8 时走 FP8 矩阵乘）
            logits_c = fp8_linear(xc, w) if use_fp8 else F.linear(xc, w)
            total = total + F.cross_entropy(logits_c.float(), tc, reduction="sum")
        ctx.save_for_backward(x, weight, targets)
        ctx.chunk_size = int(chunk_size)
        ctx.use_fp8 = bool(use_fp8)
        return total / N                                        # 全部位置平均

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, targets = ctx.saved_tensors
        N = x.shape[0]
        # 梯度矩阵乘固定用计算精度（bf16）；重算输出分数保持与前向相同的路径
        w16 = weight.to(dtype=x.dtype)
        grad_x = torch.empty_like(x)
        grad_weight = torch.zeros_like(weight)
        scale = grad_out / N
        for start in range(0, N, ctx.chunk_size):
            xc = x[start:start + ctx.chunk_size]
            tc = targets[start:start + ctx.chunk_size]
            logits_c = (fp8_linear(xc, weight) if ctx.use_fp8
                        else F.linear(xc, w16)).float()         # 逐块重算
            probs = torch.softmax(logits_c, dim=-1)
            probs[torch.arange(tc.shape[0], device=x.device), tc] -= 1.0
            dlogits = (probs * scale).to(w16.dtype)
            grad_x[start:start + ctx.chunk_size] = dlogits @ w16
            grad_weight += (dlogits.t() @ xc).float()
        return grad_x, grad_weight, None, None, None


def chunked_cross_entropy(x: torch.Tensor, weight: torch.Tensor,
                          targets: torch.Tensor,
                          chunk_size: int = LOSS_CHUNK_POSITIONS,
                          use_fp8: bool = False) -> torch.Tensor:
    """分块的「线性 + 交叉熵」损失。

    等价于 F.cross_entropy(F.linear(x, weight).float(), targets)，
    但输出分数按块计算、不物化全量（峰值显存降为块级）。
    use_fp8=True 时输出分数的矩阵乘走 8 位精度（梯度矩阵乘仍用计算精度）。
    """
    return _ChunkedLinearCrossEntropy.apply(
        x, weight, targets, int(chunk_size), bool(use_fp8)
    )


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, compute_dtype: torch.dtype | None = None):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype if compute_dtype is not None else pick_compute_dtype(pick_device("auto"))
        self.matmul_fp8 = False        # 由 enable_matmul_fp8() 在装配期打开（实验开关）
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
            # 训练路径：分块损失（输出分数不物化全量——见 _ChunkedLinearCrossEntropy）
            loss = chunked_cross_entropy(
                x.reshape(-1, x.size(-1)), self.lm_head.weight, targets.reshape(-1),
                use_fp8=self.matmul_fp8,
            )
            return None, loss
        # 推理 / 评估路径：返回全量输出分数
        logits = self.lm_head(x)
        return logits, None

    @staticmethod
    def _apply_repetition_penalty(logits_row: torch.Tensor, seq_row: torch.Tensor,
                                  penalty: float) -> None:
        """对已出现的 token 施加重复惩罚（HF 语义：正 logit 除以 penalty，负 logit 乘以 penalty）。

        原地修改 logits_row。penalty=1.0 时不调用（无变化）。
        """
        seen = torch.unique(seq_row)
        vals = logits_row[seen]
        logits_row[seen] = torch.where(vals > 0, vals / penalty, vals * penalty)

    @staticmethod
    def _ban_repeat_ngrams(seq_row: torch.Tensor, logits_row: torch.Tensor,
                           n: int) -> None:
        """禁止生成会造成长度 n 的 n-gram 重复的 token（原地改 logits）。

        n=1 即禁止任何重复 token（很激进，只用于诊断）；n>=2 时只禁「当前末尾
        (n-1)-gram 曾经出现过」对应的下一个 token。
        """
        seq = seq_row.tolist()
        if n <= 1:
            for t in set(seq):
                logits_row[t] = float("-inf")
            return
        if len(seq) < n:
            return
        prefix = tuple(seq[-(n - 1):])
        for i in range(len(seq) - n + 1):
            if tuple(seq[i:i + n - 1]) == prefix:
                logits_row[seq[i + n - 1]] = float("-inf")

    @torch.no_grad()
    def generate_iter(self, idx: torch.Tensor, max_new_tokens: int,
                      temperature: float = 1.0, top_k: int | None = None,
                      repetition_penalty: float = 1.0,
                      no_repeat_ngram_size: int = 0):
        """自回归采样的流式版本：每个新 token yield 一次（int，单个 id）。

        与 generate 是同一条采样过程（相同参数下产出相同序列）；供需要逐 token
        展示的调用方（如控制台试跑的流式输出）使用。

        repetition_penalty：>1 时抑制已出现过的 token（1.0 = 关闭）。
        no_repeat_ngram_size：>0 时禁止产生重复的该长度 n-gram（0 = 关闭）。

        为什么需要后两个参数：小模型（~135M）存在「重复倾向」——不加约束时
        distinct-2 只有 0.70~0.92，greedy 解码会直接锁进循环（实测最长重复
        片段达上限）；重复惩罚 1.15 + 禁 3-gram 后 distinct-2 升到 0.975、
        最长重复片段降到 2。这是解码层的问题，不是权重需要重训。
        """
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty 必须 >= 1.0")
        if no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size 必须 >= 0")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.sequence_len:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                self._apply_repetition_penalty(logits[0], idx_cond[0],
                                               repetition_penalty)
            if no_repeat_ngram_size > 0:
                self._ban_repeat_ngrams(idx_cond[0], logits[0],
                                        no_repeat_ngram_size)
            logits = logits / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            yield int(next_id.item())

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0, top_k: int | None = None,
                 repetition_penalty: float = 1.0,
                 no_repeat_ngram_size: int = 0) -> torch.Tensor:
        """自回归采样（无 KV 缓存；小模型与采样检查足够用）。

        流式版本见 generate_iter（同一采样过程逐 token 产出）。
        """
        new_ids = list(self.generate_iter(idx, max_new_tokens,
                                          temperature=temperature, top_k=top_k,
                                          repetition_penalty=repetition_penalty,
                                          no_repeat_ngram_size=no_repeat_ngram_size))
        if not new_ids:
            return idx
        add = torch.tensor([new_ids], dtype=idx.dtype, device=idx.device)
        return torch.cat([idx, add], dim=1)


def build_model(model_cfg, compute_dtype: torch.dtype | None = None) -> nn.Module:
    """由配置构造模型（契约入口：按 arch 分派 GPT 基线或 Loop-Omni-∞）。"""
    if model_cfg.vocab_size is None:
        raise ValueError("model config 的 vocab_size 尚未注入（应由分词器提供）")
    arch = getattr(model_cfg, "arch", "gpt")
    if arch == "loop_omni":
        from .loop_omni import build_loop_omni_model
        return build_loop_omni_model(model_cfg, compute_dtype=compute_dtype)
    if arch == "loop_omni_v3":
        from .loop_omni_v3 import build_loop_omni_v3_model
        return build_loop_omni_v3_model(model_cfg, compute_dtype=compute_dtype)
    if arch == "loop_omni_v4":
        from .loop_omni_v4 import build_loop_omni_v4_model
        return build_loop_omni_v4_model(model_cfg, compute_dtype=compute_dtype)
    if arch != "gpt":
        raise ValueError(
            f"不支持的模型架构 arch={arch!r}（仅支持 'gpt'、'loop_omni'、'loop_omni_v3' 或 'loop_omni_v4'）"
        )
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
    """把模型内的线性层与输出损失切换为 8 位矩阵乘（训练实验开关）。

    切换后：线性层的矩阵乘（含输出层的分块损失）以 FP8 计算；嵌入、归一化、
    旋转位置编码、注意力分数、softmax、损失归约等保持计算精度。权重与优化器
    状态保持 fp32（检查点与断点续训不受影响）。

    FP8 硬件要求线性层的输入/输出维度为 16 的倍数；不合规时立即报错
    （装配期校验，不把问题留到矩阵乘时刻）。
    """
    bad = [name for name, m in model.named_modules()
           if isinstance(m, Linear)
           and (m.in_features % 16 != 0 or m.out_features % 16 != 0)]
    if bad:
        raise ValueError(
            f"FP8 矩阵乘要求线性层维度为 16 的倍数；不合规层：{bad}"
        )
    for m in model.modules():
        if isinstance(m, Linear):
            m.use_fp8 = True
    model.matmul_fp8 = True
