"""语料准备：raw（原始文本编码）与 encoded（已编码产物目录）两条路径。

raw 路径（单文档）：
    原始文本 → 分词 → uint16 分片（data/derived/<语料名>-<指纹>/train.npy|val.npy）。
    val 按 token 比例从尾部切出（简版语义，供 toy / 测试与临时语料使用）。

encoded 路径（多文档，正式数据管线）：
    输入为已编码产物目录（tok_encode 输出：data/derived/<名>-<指纹>/ 内若干 <stem>.npy，
    每篇文档 [BOS] + tokens 顺序拼接）。本模块负责：
    - 目录名与词表指纹的一致性校验（防止不同分词器的数据混用）；
    - 文档索引的构建与缓存（<目录>/doc_index/：meta.json + 每文件 BOS 位置 .bos.npy）——
      首次扫描全部约数分钟，之后直接复用；分片被改动（size/mtime 变化）时自动重建；
    - 验证集划分：从语料尾部按文档边界回数（切点落在文档起点，不截断文档）。
    训练侧由 dataloader.BestFitPacker 从文档索引出发做 BOS 对齐 best-fit 打包。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import DataConfig

INDEX_VERSION = 1
_SCAN_CHUNK = 50_000_000  # 文档索引扫描分块（token 数）


# ---------------------------------------------------------------------------
# raw 路径（原始文本 → 编码分片）
# ---------------------------------------------------------------------------

def _prepare_raw_corpus(data_cfg: DataConfig, tokenizer, project_root: Path) -> dict:
    """原始文本语料：分词并落 train/val 分片（已存在时复用）。"""
    corpus_path = Path(data_cfg.corpus)
    if not corpus_path.is_absolute():
        corpus_path = project_root / corpus_path
    if not corpus_path.exists():
        raise FileNotFoundError(f"语料文件不存在: {corpus_path}")

    out_dir = project_root / "data" / "derived" / f"{corpus_path.stem}-{tokenizer.fingerprint}"
    train_path = out_dir / "train.npy"
    val_path = out_dir / "val.npy"

    if train_path.exists() and val_path.exists():
        train_ids = np.load(train_path, mmap_mode="r")
        val_ids = np.load(val_path, mmap_mode="r")
        return {
            "kind": "raw",
            "train_path": train_path,
            "val_path": val_path,
            "train_tokens": int(len(train_ids)),
            "val_tokens": int(len(val_ids)),
            "derived_dir": out_dir,
        }

    text = corpus_path.read_text(encoding="utf-8")
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)
    if len(ids) < 1000:
        raise ValueError(f"语料过短（{len(ids)} token），至少需要 1000: {corpus_path}")

    n_val = int(round(len(ids) * data_cfg.val_fraction))
    if n_val < 1:
        raise ValueError("val_fraction 太小，验证集不足 1 个 token")
    train_ids = ids[: len(ids) - n_val]
    val_ids = ids[len(ids) - n_val:]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(train_path, train_ids)
    np.save(val_path, val_ids)

    return {
        "kind": "raw",
        "train_path": train_path,
        "val_path": val_path,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "derived_dir": out_dir,
    }


# ---------------------------------------------------------------------------
# encoded 路径（已编码产物目录）
# ---------------------------------------------------------------------------

class EncodedCorpus:
    """已编码语料：文件清单、文档索引与文档读取。

    全局文档序：全部文档按文件名字典序依次编号（0 .. total_docs-1）。
    """

    def __init__(self, derived_dir: Path, files: list[Path], file_tokens: list[int],
                 file_docs: list[int], index_dir: Path, bos_id: int) -> None:
        self.derived_dir = Path(derived_dir)
        self.files = [Path(f) for f in files]
        self.file_tokens = [int(t) for t in file_tokens]
        self.file_docs = [int(d) for d in file_docs]
        self.index_dir = Path(index_dir)
        self.bos_id = int(bos_id)
        self.doc_prefix = np.concatenate(
            [[0], np.cumsum(np.array(self.file_docs, dtype=np.int64))]
        )
        self._bos_cache: dict[int, np.ndarray] = {}
        self._mm_cache: dict[int, np.ndarray] = {}

    @property
    def total_docs(self) -> int:
        return int(self.doc_prefix[-1])

    @property
    def total_tokens(self) -> int:
        return int(sum(self.file_tokens))

    # ---- 定位与读取 ----

    def locate(self, global_doc: int) -> tuple[int, int]:
        """全局文档序 → (文件序, 文件内文档序)。"""
        if not 0 <= global_doc < self.total_docs:
            raise IndexError(f"文档序越界: {global_doc}（共 {self.total_docs}）")
        f = int(np.searchsorted(self.doc_prefix, global_doc, side="right")) - 1
        return f, global_doc - int(self.doc_prefix[f])

    def bos(self, file_idx: int) -> np.ndarray:
        """文件内全部 BOS 位置数组（int64；首次访问时从索引加载）。"""
        cached = self._bos_cache.get(file_idx)
        if cached is None:
            cached = np.load(self.index_dir / (self.files[file_idx].stem + ".bos.npy"))
            self._bos_cache[file_idx] = cached
        return cached

    def _mm(self, file_idx: int) -> np.ndarray:
        arr = self._mm_cache.get(file_idx)
        if arr is None:
            arr = np.load(self.files[file_idx], mmap_mode="r")
            self._mm_cache[file_idx] = arr
        return arr

    def doc_span(self, file_idx: int, doc_idx: int) -> tuple[int, int]:
        """文档在文件内的 [start, end) token 区间。"""
        bos = self.bos(file_idx)
        start = int(bos[doc_idx])
        if doc_idx + 1 < len(bos):
            end = int(bos[doc_idx + 1])
        else:
            end = self.file_tokens[file_idx]
        return start, end

    def doc_len(self, file_idx: int, doc_idx: int) -> int:
        start, end = self.doc_span(file_idx, doc_idx)
        return end - start

    def read_doc(self, file_idx: int, doc_idx: int) -> np.ndarray:
        """读取文档 token（含起始 BOS；int64 数组）。"""
        start, end = self.doc_span(file_idx, doc_idx)
        return np.asarray(self._mm(file_idx)[start:end], dtype=np.int64)


# ---------------------------------------------------------------------------
# 文档索引：构建 / 复用
# ---------------------------------------------------------------------------

def _scan_bos_positions(path: Path, bos_id: int) -> np.ndarray:
    """扫描单个 npy 分片，返回全部 BOS 位置（int64 数组）。"""
    arr = np.load(path, mmap_mode="r")
    n = len(arr)
    parts: list[np.ndarray] = []
    for start in range(0, n, _SCAN_CHUNK):
        end = min(n, start + _SCAN_CHUNK)
        chunk = np.asarray(arr[start:end])
        idx = np.flatnonzero(chunk == bos_id).astype(np.int64)
        if len(idx):
            parts.append(idx + start)
    pos = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    if n > 0 and (len(pos) == 0 or pos[0] != 0):
        raise ValueError(
            f"分片首个 token 不是 BOS（{path.name}）——不是本管线预期的编码产物（[BOS]+tokens 拼接）"
        )
    return pos


def _index_is_fresh(meta: dict, files: list[Path], bos_id: int) -> bool:
    """索引缓存是否可用：版本 / BOS / 文件清单 / 各文件 size+mtime 全部一致。"""
    if not isinstance(meta, dict) or meta.get("version") != INDEX_VERSION:
        return False
    if meta.get("bos_id") != bos_id:
        return False
    records = meta.get("files")
    if not isinstance(records, list) or [r.get("name") for r in records] != [f.name for f in files]:
        return False
    for rec, f in zip(records, files):
        st = f.stat()
        if rec.get("size") != st.st_size:
            return False
        if abs(float(rec.get("mtime", 0.0)) - st.st_mtime) > 1e-6:
            return False
    return True


def load_or_build_doc_index(derived_dir: Path, files: list[Path], bos_id: int) -> dict:
    """构建或复用文档索引；返回含每文件 tokens/docs 与索引目录的 meta。"""
    index_dir = derived_dir / "doc_index"
    meta_path = index_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = None
        if _index_is_fresh(meta, files, bos_id):
            return {"index_dir": index_dir, **meta}

    index_dir.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    for i, f in enumerate(files, 1):
        pos = _scan_bos_positions(f, bos_id)
        np.save(index_dir / (f.stem + ".bos.npy"), pos)
        arr = np.load(f, mmap_mode="r")
        st = f.stat()
        records.append({"name": f.name, "tokens": int(len(arr)), "docs": int(len(pos)),
                        "size": st.st_size, "mtime": st.st_mtime})
        if i % 5 == 0 or i == len(files):
            print(f"[index] 扫描 {i}/{len(files)}  {f.name}  "
                  f"{records[-1]['tokens']:,} token / {records[-1]['docs']:,} 文档", flush=True)
    meta = {
        "version": INDEX_VERSION,
        "bos_id": int(bos_id),
        "files": records,
        "total_tokens": int(sum(r["tokens"] for r in records)),
        "total_docs": int(sum(r["docs"] for r in records)),
    }
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)
    print(f"[index] 索引构建完成：{meta['total_docs']:,} 文档 / "
          f"{meta['total_tokens']:,} token（{time.time() - t0:.1f}s）", flush=True)
    return {"index_dir": index_dir, **meta}


# ---------------------------------------------------------------------------
# 验证集划分（尾部、文档边界）
# ---------------------------------------------------------------------------

def compute_val_cut(corpus: EncodedCorpus, val_fraction: float) -> tuple[int, int]:
    """从语料尾部按文档边界回数 val_fraction 比例。

    返回 (val 起始的全局文档序, val token 数)；切点落在文档起点。
    """
    total = corpus.total_tokens
    val_target = int(round(total * val_fraction))
    if val_target < 1:
        raise ValueError(f"val_fraction 太小，验证集不足 1 个 token（总 {total:,}）")
    if val_target >= total:
        raise ValueError(f"val_fraction 过大（{val_fraction}），将切走全部语料")
    remaining = val_target
    for f in range(len(corpus.files) - 1, -1, -1):
        bos = corpus.bos(f)
        if len(bos) == 0:
            continue
        lens = np.diff(np.append(bos, corpus.file_tokens[f]))
        cs = np.cumsum(lens[::-1])
        k = int(np.searchsorted(cs, remaining))
        if k < len(lens):
            d = len(lens) - 1 - k
            g = int(corpus.doc_prefix[f]) + d
            return g, int(cs[k])
        remaining -= int(cs[-1])
    raise ValueError("val 切点在语料中找不到（数据异常）")


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _prepare_encoded_corpus(data_cfg: DataConfig, tokenizer, project_root: Path) -> dict:
    """已编码产物目录：校验 → 文档索引 → val 切点。"""
    corpus_path = Path(data_cfg.corpus)
    if not corpus_path.is_absolute():
        corpus_path = project_root / corpus_path
    if not corpus_path.is_dir():
        raise FileNotFoundError(f"编码产物目录不存在: {corpus_path}")
    files = sorted(corpus_path.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"编码产物目录内没有 .npy 分片: {corpus_path}")

    # 指纹校验：目录名须以 -<指纹> 结尾（防止不同分词器的数据混用）
    fingerprint = str(tokenizer.fingerprint)
    if not corpus_path.name.endswith("-" + fingerprint):
        raise ValueError(
            f"产物目录名与词表指纹不一致（防止数据混用）：目录 {corpus_path.name}，"
            f"词表指纹 {fingerprint}"
        )
    # 未完成分片检查
    leftover = sorted(corpus_path.glob("*.tmp"))
    if leftover:
        raise ValueError(
            f"产物目录存在未完成的 .tmp 分片（编码可能未收尾）: {leftover[0].name}"
        )

    meta = load_or_build_doc_index(corpus_path, files, bos_id=tokenizer.bos_id)
    corpus = EncodedCorpus(
        corpus_path, files,
        [r["tokens"] for r in meta["files"]],
        [r["docs"] for r in meta["files"]],
        meta["index_dir"], tokenizer.bos_id,
    )
    val_start_doc, val_tokens = compute_val_cut(corpus, data_cfg.val_fraction)
    return {
        "kind": "encoded",
        "corpus": corpus,
        "val_start_doc": val_start_doc,
        "val_tokens": val_tokens,
        "train_tokens": corpus.total_tokens - val_tokens,
        "total_tokens": corpus.total_tokens,
        "total_docs": corpus.total_docs,
        "derived_dir": corpus_path,
    }


def prepare_corpus(data_cfg: DataConfig, tokenizer, project_root: Path) -> dict:
    """语料准备入口：按 corpus 形态分派（文件 → raw 编码；目录 → 产物装载）。

    返回形态：raw 为 {"kind": "raw", "train_path", "val_path", ...}；
    encoded 为 {"kind": "encoded", "corpus": EncodedCorpus, "val_start_doc", ...}。
    """
    corpus_path = Path(data_cfg.corpus)
    if not corpus_path.is_absolute():
        corpus_path = project_root / corpus_path
    if corpus_path.is_dir():
        return _prepare_encoded_corpus(data_cfg, tokenizer, project_root)
    if corpus_path.is_file():
        return _prepare_raw_corpus(data_cfg, tokenizer, project_root)
    raise FileNotFoundError(f"语料路径不存在: {corpus_path}")
