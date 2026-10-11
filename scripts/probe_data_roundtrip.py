"""探针：训练数据（npy）与分词器的编解码对账。

用法：.venv\\Scripts\\python.exe scripts\probe_data_roundtrip.py <run-dir>

读一个训练分片，用运行侧 tokenizer 解码开头一段 → 打印文本；再把文本重新编码 →
逐位置对比是否与原 ids 一致。若不一致，定位第一处差异并打印两侧片段。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.config import load_config
from src.tokenizer import load_tokenizer


def main():
    if len(sys.argv) < 2:
        raise SystemExit("用法: probe_data_roundtrip.py <run-dir>")
    run_dir = Path(sys.argv[1])
    cfg = load_config(run_dir / "intent.json")

    tok_dir = cfg.data.tokenizer_dir
    if tok_dir is not None and not Path(tok_dir).is_absolute():
        tok_dir = PROJECT_ROOT / tok_dir
    tokenizer = load_tokenizer(cfg.data.kind, tok_dir)
    print(f"tokenizer: kind={cfg.data.kind} dir={tok_dir} vocab={tokenizer.vocab_size}")

    corpus_dir = Path(cfg.data.corpus)
    if not corpus_dir.is_absolute():
        corpus_dir = PROJECT_ROOT / corpus_dir
    files = sorted(corpus_dir.glob("*.npy"))
    print(f"corpus: {corpus_dir} | files={len(files)}")
    if not files:
        raise SystemExit("没有找到 npy 分片")

    arr = np.load(files[0])
    print(f"first file: {files[0].name} | dtype={arr.dtype} | size={arr.size}")

    head = arr[:400].astype(np.int64).tolist()
    text = tokenizer.decode(head)
    print("=== decoded head (first 400 ids) ===")
    print(repr(text[:280]))

    enc = tokenizer.encode(text)
    print("=== roundtrip ===")
    print(f"orig ids: {len(head)} | re-encoded: {len(enc)}")

    # 对齐比较：找第一处不一致（先做前缀区简单对齐）
    n = min(len(head), len(enc))
    mism = None
    for i in range(n):
        if head[i] != enc[i]:
            mism = i
            break
    print(f"first mismatch: {mism}")
    if mism is not None:
        lo, hi = max(0, mism - 6), mism + 6
        seg_o, seg_n = head[lo:hi], enc[lo:hi]
        print(f"orig ids [{lo}:{hi}]: {seg_o}")
        print(f"new  ids [{lo}:{hi}]: {seg_n}")
        print(f"orig seg decode: {tokenizer.decode(seg_o)!r}")
        print(f"new  seg decode: {tokenizer.decode(seg_n)!r}")
    else:
        print("前缀区间逐位一致")


if __name__ == "__main__":
    main()
