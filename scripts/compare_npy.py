# -*- coding: utf-8 -*-
"""比较两个 npy 文件（一维 uint16）是否逐位一致；退出码 0=一致，1=不一致。

用法：.venv/Scripts/python.exe scripts/compare_npy.py <a.npy> <b.npy>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    p1, p2 = (Path(a) for a in sys.argv[1:3])
    a = np.load(p1, mmap_mode="r")
    b = np.load(p2, mmap_mode="r")
    if a.shape != b.shape:
        print(f"FAIL: 形状不一致 {a.shape} vs {b.shape}")
        raise SystemExit(1)
    n = len(a)
    step = 1 << 24
    for i in range(0, n, step):
        if not np.array_equal(a[i:i + step], b[i:i + step]):
            print(f"FAIL: 数据不一致（区间起点 {i}）")
            raise SystemExit(1)
    print(f"PASS: 一致（{n:,} 元素）")


if __name__ == "__main__":
    main()
