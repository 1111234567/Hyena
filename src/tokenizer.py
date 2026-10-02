"""分词器。

一期为字节级（每个 token 是一个字节，词表 0..255，另加 BOS=256），
用于把「数据 → 模型 → loss → 采样」链路先跑通；自写 BPE 作为后续接入项，
接入时替换本模块实现，对外接口不变。
"""
from __future__ import annotations

import numpy as np


class ByteTokenizer:
    """字节级分词器。"""

    BOS_ID = 256
    fingerprint = "byte-v1"      # 数据缓存目录名使用（换分词器 → 自动重建）

    def __init__(self) -> None:
        self.vocab_size = 257
        self.bos_id = self.BOS_ID

    def encode(self, text: str) -> list[int]:
        """文本 → token id 序列（不含 BOS）。"""
        return list(text.encode("utf-8"))

    def decode(self, ids) -> str:
        """token id 序列 → 文本（跳过特殊 token；非法字节以替换符展现）。"""
        bs = bytes(int(i) for i in ids if 0 <= int(i) < 256)
        return bs.decode("utf-8", errors="replace")

    def token_bytes(self) -> np.ndarray:
        """每个 token id 对应的 UTF-8 字节数（评估 bpb 使用；BOS 计 0）。"""
        arr = np.ones(self.vocab_size, dtype=np.float64)
        arr[self.BOS_ID] = 0.0
        return arr


def load_tokenizer(kind: str):
    """按种类构建分词器。一期仅支持 byte。"""
    if kind == "byte":
        return ByteTokenizer()
    raise ValueError(f"未知分词器种类: {kind}")
