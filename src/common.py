"""通用工具：设备、计算精度、随机种子、计时。

设计约定：这里的探测每次都真实执行（不做模块级缓存）；由装配方在启动时
调用一次，并把结果显式传递给需要它的组件。
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch


def pick_device(prefer: str = "auto") -> torch.device:
    """选择计算设备。prefer 可取 auto / cpu / cuda。"""
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求了 cuda 设备，但 torch.cuda.is_available() 为 False")
        return torch.device("cuda")
    raise ValueError(f"未知设备选项: {prefer}")


def pick_compute_dtype(device: torch.device) -> torch.dtype:
    """计算精度：CUDA 且算力 >= 8.0 用 bfloat16，其余用 float32。"""
    if device.type == "cuda":
        major, _minor = torch.cuda.get_device_capability(device)
        if major >= 8:
            return torch.bfloat16
    return torch.float32


def supports_fp8(device: torch.device) -> bool:
    """设备是否支持硬件 FP8 矩阵乘（CUDA 且算力 >= 8.9——Ada 代起）。"""
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9)


def seed_all(seed: int) -> None:
    """设置全部随机源（python / numpy / torch）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cuda_sync(device: torch.device) -> None:
    """CUDA 上等待队列排空，用于获得真实墙钟时间。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    """墙钟计时（CUDA 上带同步）。

    用法：t = Timer(device); t.start(); ...; dt = t.stop()
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._start: float | None = None

    def start(self) -> None:
        cuda_sync(self.device)
        self._start = time.perf_counter()

    def stop(self) -> float:
        cuda_sync(self.device)
        if self._start is None:
            raise RuntimeError("Timer.stop() 在 start() 之前被调用")
        return time.perf_counter() - self._start
