"""fp8 模块测试：量化缩放与边界、矩阵乘数值与梯度、端到端训练路径。

量化函数部分在 CPU 上运行；矩阵乘与模型路径需要 CUDA 且算力 >= 8.9
（Ada 代，硬件 FP8 张量核心）——不满足的设备自动跳过。
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.fp8 import _to_fp8, fp8_linear

HAS_FP8_GPU = (torch.cuda.is_available()
               and torch.cuda.get_device_capability(0) >= (8, 9))
requires_fp8 = pytest.mark.skipif(
    not HAS_FP8_GPU, reason="需要 CUDA 算力 >= 8.9（FP8 张量核心）")


# ---------------------------------------------------------------------------
# 量化函数（CPU 可跑）
# ---------------------------------------------------------------------------

def test_to_fp8_zeros_safe():
    """全零张量：除零保护生效，不产生 NaN/Inf。"""
    x = torch.zeros(16)
    data, inv = _to_fp8(x, torch.float8_e4m3fn)
    assert torch.isfinite(inv).all()
    assert (data.float() == 0).all()


def test_to_fp8_roundtrip_scale():
    """缩放/反缩放语义：反缩放系数能把 fp8 数据还原回原量级。"""
    x = torch.tensor([0.5, -1.0, 2.0, 3.0])
    data, inv = _to_fp8(x, torch.float8_e4m3fn)
    restored = data.float() * inv
    assert torch.allclose(restored, x, atol=0.2)     # e4m3 尾数 3 位：容差 ~6%


def test_to_fp8_large_values_no_inf():
    """大数值：先缩放后饱和，输出均为有限值。"""
    x = torch.tensor([1e6, -1e6, 1e-6])
    data, inv = _to_fp8(x, torch.float8_e4m3fn)
    assert torch.isfinite(inv).all()
    assert not torch.isinf(data.float()).any()
    assert not torch.isnan(data.float()).any()


def test_enable_matmul_fp8_rejects_bad_dims():
    """维度不合 16 倍数：装配期明确报错（不把问题留到矩阵乘时刻）。"""
    from src.config import ModelConfig
    from src.model import build_model, enable_matmul_fp8

    cfg = ModelConfig(depth=2, sequence_len=32, aspect_ratio=64, head_dim=64,
                      n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2, n_head_kv=2)
    m = build_model(cfg, compute_dtype=torch.float32)
    with pytest.raises(ValueError, match="16 的倍数"):
        enable_matmul_fp8(m)


# ---------------------------------------------------------------------------
# 矩阵乘与梯度（需要 FP8 硬件）
# ---------------------------------------------------------------------------

@requires_fp8
def test_fp8_linear_close_to_bf16():
    """前向数值：与 bf16 全精度路径的误差在量化噪声量级。"""
    torch.manual_seed(0)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(256, 128, device="cuda") * 0.02
    ref = F.linear(x, w.to(dtype=x.dtype))
    out = fp8_linear(x, w)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.1, f"相对误差过大：{rel.item():.4f}"


@requires_fp8
def test_fp8_linear_gradients():
    """反向梯度：形状正确、数值接近 bf16 路径；权重梯度回到 fp32。"""
    torch.manual_seed(1)
    x0 = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
    w0 = torch.randn(128, 64, device="cuda") * 0.02

    x1 = x0.clone().requires_grad_(True)
    w1 = w0.clone().requires_grad_(True)
    fp8_linear(x1, w1).sum().backward()

    x2 = x0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(True)
    F.linear(x2, w2.to(dtype=x2.dtype)).sum().backward()

    assert x1.grad.shape == x2.grad.shape
    assert w1.grad.shape == w2.grad.shape
    assert w1.grad.dtype == torch.float32              # 权重梯度回到参数精度
    for got, ref in ((x1.grad, x2.grad), (w1.grad, w2.grad)):
        rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
        assert rel < 0.25, f"梯度相对误差过大：{rel.item():.4f}"


@requires_fp8
def test_fp8_model_end_to_end():
    """端到端：开 FP8 开关的小模型：前向损失有限、反向覆盖全部参数。"""
    from src.config import ModelConfig
    from src.model import build_model, enable_matmul_fp8

    cfg = ModelConfig(depth=2, sequence_len=32, aspect_ratio=64, head_dim=64,
                      n_kv_heads=None, vocab_size=256, n_embd=128, n_head=2, n_head_kv=2)
    m = build_model(cfg, compute_dtype=torch.bfloat16).cuda()
    enable_matmul_fp8(m)
    x = torch.randint(0, 256, (2, 32), device="cuda")
    _, loss = m(x, x)
    assert torch.isfinite(loss)
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None]
    assert not missing, f"以下参数没有梯度：{missing}"


@requires_fp8
def test_fp8_chunked_loss_branch():
    """分块损失的 FP8 分支：损失有限、梯度有限且回传。"""
    from src.model import chunked_cross_entropy

    torch.manual_seed(2)
    x = torch.randn(64, 32, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    w = (torch.randn(256, 32, device="cuda") * 0.02).requires_grad_(True)
    t = torch.randint(0, 256, (64,), device="cuda")
    loss = chunked_cross_entropy(x, w, t, chunk_size=16, use_fp8=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w.grad is not None and torch.isfinite(w.grad).all()
