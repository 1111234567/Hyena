"""FP8 矩阵乘（实验）：线性层的矩阵乘用 8 位精度计算。

目的与定位：
- 训练的实验路径——把线性层的矩阵乘（前向 1 个 + 反向 2 个）从 16 位
  （bf16）压到 8 位，换取更快的矩阵计算与更少的显存带宽占用。
- 只压「矩阵乘」：嵌入、归一化、旋转位置编码、注意力分数、softmax、
  损失的归约等都保持计算精度；权重存储与优化器状态保持 fp32（优化器、
  检查点、断点续训等设施无需任何改动）。

实现（与 nanochat 的精简实现同源）：
- tensorwise 动态缩放：每个矩阵乘之前，用整个操作数的最大绝对值算一个
  缩放系数，把操作数压进 FP8 的表示范围；还原由 torch._scaled_mm 内部完成。
- 两种 8 位格式搭配：e4m3（精度高、范围小）用于前向的输入与权重；
  e5m2（范围大）用于反向传播中的梯度。
- 反向的梯度矩阵乘同样走 8 位（见 _Float8Matmul.backward）。

硬件与数值边界：
- 需要 CUDA 且算力 >= 8.9（Ada 代起具备 FP8 张量核心；本机 RTX 4060 Ti
  为 sm_89，torch._scaled_mm 实测可用）。
- 矩阵维度须为 16 的倍数（硬件要求；本项目模型结构均满足）。
- 量化训练与 bf16 相比损失有微小差异——属预期（实验路径）。
"""
from __future__ import annotations

import torch

# 全零张量求缩放系数时的除数保护
EPS = 1e-12


def _to_fp8(x: torch.Tensor, fp8_dtype: torch.dtype):
    """动态量化到 FP8（tensorwise：整个张量共用一个缩放系数）。

    返回（fp8 数据, 反缩放系数）——反缩放系数供 torch._scaled_mm 还原量级。
    """
    fp8_max = torch.finfo(fp8_dtype).max
    amax = x.float().abs().max()
    # 用 float64 做除法，保证 eager / 编译路径数值一致（nanochat 同款处理）
    scale = fp8_max / amax.double().clamp(min=EPS)
    scale = scale.float()
    # 先缩放再饱和（clamp）——PyTorch 的 cast 默认是回绕不是饱和
    x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return x_fp8, scale.reciprocal()


def _to_col_major(x: torch.Tensor) -> torch.Tensor:
    """把二维张量重排为列优先内存布局（torch._scaled_mm 对第二操作数的要求）。"""
    return x.t().contiguous().t()


class _Float8Matmul(torch.autograd.Function):
    """线性层的三个矩阵乘的 FP8 实现（前向 1 个 + 反向 2 个）。

    前向：量化输入与权重后调 torch._scaled_mm（cuBLAS 的 FP8 内核），
    输出保持输入的计算精度（bf16）；
    反向：grad_input 与 grad_weight 两个矩阵乘同样以 FP8 计算——梯度用
    e5m2 量化（数值范围大、适合梯度），权重用前向保存的 e4m3 副本。
    """

    @staticmethod
    def forward(ctx, input_2d: torch.Tensor, weight: torch.Tensor):
        # input_2d: [N, C]（计算精度，通常 bf16）；weight: [V, C]（fp32 参数）
        input_fp8, input_inv = _to_fp8(input_2d, torch.float8_e4m3fn)
        weight_fp8, weight_inv = _to_fp8(weight, torch.float8_e4m3fn)
        ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)
        ctx.input_dtype = input_2d.dtype
        ctx.weight_dtype = weight.dtype
        # weight_fp8 [V, C] 连续存储 → .t() 即 [C, V] 列优先（免拷贝）
        return torch._scaled_mm(
            input_fp8, weight_fp8.t(), scale_a=input_inv, scale_b=weight_inv,
            out_dtype=input_2d.dtype, use_fast_accum=True,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        in_fp8, in_inv, w_fp8, w_inv = ctx.saved_tensors
        # grad_input = grad_output @ weight：[N, V] @ [V, C] → [N, C]
        go_fp8, go_inv = _to_fp8(grad_output, torch.float8_e5m2)
        grad_input = torch._scaled_mm(
            go_fp8, _to_col_major(w_fp8), scale_a=go_inv, scale_b=w_inv,
            out_dtype=ctx.input_dtype, use_fast_accum=False,
        )
        # grad_weight = grad_output.T @ input：[V, N] @ [N, C] → [V, C]
        go_t = go_fp8.t().contiguous()
        grad_weight = torch._scaled_mm(
            go_t, _to_col_major(in_fp8), scale_a=go_inv, scale_b=in_inv,
            out_dtype=ctx.weight_dtype, use_fast_accum=False,
        )
        return grad_input.to(ctx.input_dtype), grad_weight.to(ctx.weight_dtype)


def fp8_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """线性层前向的 FP8 实现：out = x @ weight.t()（保留前导维度）。

    x 的最后一维与 weight 的第二维一致；除最后一维外的形状原样保留。
    weight 为原精度（fp32）参数，量化在内部完成。仅支持无偏置的线性层
    （本项目全部线性层无偏置）。
    """
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    out = _Float8Matmul.apply(x2d, weight)
    return out.reshape(*orig_shape[:-1], out.shape[-1])
