# -*- coding: utf-8 -*-
"""验证 npy「占位 header + 回填」写入方案：与 np.save 产物读取等价。

用途：tok_encode 输出流式化（段级追加写 + 文件尾回填 header）前的技术验证。
"""
from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np

HDR_ROOM = 512  # 头部区总长（10 字节固定 + header_len 字节 header）


def build_header_chunk(shape: tuple[int, ...], header_len: int) -> bytes:
    """构造 header_len 字节的头部（含结尾换行）。"""
    s = "{'descr': '<u2', 'fortran_order': False, 'shape': %s, }" % str(shape)
    raw = s.encode("latin1")
    pad = header_len - len(raw) - 1
    if pad < 0:
        raise ValueError("占位 header 区太小")
    return raw + b" " * pad + b"\n"


def write_like_numpy(path: Path, arr: np.ndarray) -> None:
    """占位 + 段级追加 + 回填 header。"""
    header_len = HDR_ROOM - 10
    with open(path, "wb") as f:
        f.write(b" " * HDR_ROOM)
        step = 300_000
        for i in range(0, len(arr), step):
            f.write(arr[i:i + step].tobytes())
    hdr = build_header_chunk(arr.shape, header_len)
    with open(path, "r+b") as f:
        f.write(b"\x93NUMPY")
        f.write(bytes([1, 0]))
        f.write(struct.pack("<H", header_len))
        f.write(hdr)


def main() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        rng = np.random.default_rng(42)
        arr = rng.integers(0, 65536, size=1_234_567).astype(np.uint16)

        a = td / "a.npy"
        b = td / "b.npy"
        np.save(a, arr)
        write_like_numpy(b, arr)

        ra = np.load(a)
        rb = np.load(b)
        assert rb.dtype == np.uint16 and rb.shape == arr.shape, "dtype/shape 不符"
        assert np.array_equal(ra, rb), "值与 np.save 不一致"

        m = np.load(b, mmap_mode="r")
        assert np.array_equal(m[::997], arr[::997]), "mmap 读不一致"

        fa, fb = a.stat().st_size, b.stat().st_size
        print(f"np.save 文件: {fa:,} 字节 | 回填方案: {fb:,} 字节（+{fb - fa} 头部长）")
        print("PASS：占位 header 回填方案与 np.save 等价（load + mmap）")

        small = np.arange(7, dtype=np.uint16)
        c = td / "c.npy"
        write_like_numpy(c, small)
        assert np.array_equal(np.load(c), small)
        print("PASS：边界样例（7 元素）")


if __name__ == "__main__":
    main()
