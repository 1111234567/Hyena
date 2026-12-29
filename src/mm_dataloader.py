# -*- coding: utf-8 -*-
"""Loop-Omni v0.3.0 全原生多模态高速二进制 DataLoader 与异步预取引擎。

设计要点：
- 零在线解码：训练期直接通过只读 mmap 读取预处理生成的顺序二进制分片
  （tokens.bin / targets.bin / doc_id.bin / frame_id.bin / modality_id.bin /
  t_phys.bin / h_pos.bin / w_pos.bin / vision_patches.bin / audio_mels.bin /
  audio_seg_id.bin / doc_index.bin），彻底消除 JPEG/MP4/MP3 CPU 瓶颈；
- 微批三模态均衡混装：按文档级三模态游标（text/vis/aud）配合实时缺口控制器
  向每个微批 [B, T] 内同时装入文本、视觉与音频样本，杜绝 R=0 跳核下多卡负载
  失衡与 DDP unused_parameters；
- DDP 无重叠分片：支持 (rank, world_size) 按分片或按文档步进严格无重叠读取；
- 异步双缓冲 H2D：MMBatchPrefetcher 使用高水位可复用 pinned CPU 缓冲（避免变长
  vision_patches / audio_mels 每步触发 cudaHostAlloc）+ 独立 copy_stream + Event
  同步，游标状态严格锁定在「已消费的最后一个 batch」。
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
from typing import Any
import zlib

import numpy as np
import torch

# ---------------------------------------------------------------------------
# SuperBPE-64k 原生控制槽与逻辑别名（严禁修改 tokenizer.json 词表字符串）
# ---------------------------------------------------------------------------

BOS_ID = 65280
EOS_ID = 65281
PAD_ID = 65282
FRAME_S_ID = 65291
FRAME_E_ID = 65292
AUDIO_S_ID = 65293
AUDIO_E_ID = 65294
IM_START_ID = 65295
IM_END_ID = 65296
VID_S_ID = 65303          # <|ctrl_023|> 逻辑别名 <vid_s>
VID_E_ID = 65304          # <|ctrl_024|> 逻辑别名 <vid_e>
VIS_PLACEHOLDER_ID = 65305  # <|ctrl_025|> 视觉 patch 占位符
AUD_PLACEHOLDER_ID = 65306  # <|ctrl_026|> 音频 80ms 帧占位符

MODALITY_TEXT = 0
MODALITY_VISION = 1
MODALITY_AUDIO = 2

MOD_GROUP_TEXT = 0
MOD_GROUP_VISION = 1
MOD_GROUP_AUDIO = 2

NON_FRAME_ID = -1
IGNORE_INDEX = -100

MM_FORMAT_VERSION_V1 = 1
MM_FORMAT_VERSION = 2
SUPPORTED_MM_FORMAT_VERSIONS = (MM_FORMAT_VERSION_V1, MM_FORMAT_VERSION)
MM_FORMAT_NAME = "loop-omni-v0.3.0-mm-bin"

VISION_CODEC_JPEG = 1
VISION_CODEC_ZLIB_U8 = 2

AUDIO_MEL_QMIN = -12.0
AUDIO_MEL_QMAX = 4.0
AUDIO_MEL_QSPAN = AUDIO_MEL_QMAX - AUDIO_MEL_QMIN
AUDIO_MEL_QSCALE = AUDIO_MEL_QSPAN / 255.0

DOC_INDEX_DTYPE = np.dtype([
    ("tok_start", "<i8"),
    ("tok_len", "<i4"),
    ("vis_start", "<i8"),
    ("vis_len", "<i4"),
    ("aud_start", "<i8"),
    ("aud_len", "<i4"),
    ("domain_id", "u1"),
    ("mod_group", "u1"),
    ("_pad", "u2"),
])

VISION_INDEX_DTYPE = np.dtype([
    ("offset", "<i8"),
    ("length", "<i4"),
    ("n_patches", "<i4"),
    ("patch_start", "<i8"),
    ("codec", "u1"),
    ("_pad", "u1", 7),
])


def quantize_audio_mels_u8(mels: np.ndarray) -> np.ndarray:
    """将 Log-Mel 线性量化到 uint8（固定标定 [-12.0, 4.0] -> [0, 255]，最大量化误差 ~0.0314）。"""
    arr = np.asarray(mels, dtype=np.float32)
    scaled = (arr - AUDIO_MEL_QMIN) * (255.0 / AUDIO_MEL_QSPAN)
    return np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)


def dequantize_audio_mels_f16(q8: np.ndarray) -> np.ndarray:
    """将 uint8 量化 Log-Mel 快速向量化反量化回 float16。"""
    arr = np.asarray(q8, dtype=np.float32)
    return (arr * AUDIO_MEL_QSCALE + AUDIO_MEL_QMIN).astype(np.float16)


def decode_vision_blob(raw_bytes: bytes, codec: int, n_patches: int) -> np.ndarray:
    """解码单条视觉压缩载荷（codec=1: Q95 JPEG; codec=2: zlib uint8）为 [n_patches, 3, 16, 16] uint8。"""
    n_p = int(n_patches)
    if n_p <= 0:
        return np.zeros((0, 3, 16, 16), dtype=np.uint8)
    c = int(codec)
    if c == VISION_CODEC_JPEG:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            rgb = np.asarray(im, dtype=np.uint8)
        h_pad, w_pad, _ = rgb.shape
        if (h_pad % 16) != 0 or (w_pad % 16) != 0:
            raise ValueError(f"JPEG 解码尺寸非 16 倍数: {(h_pad, w_pad)}")
        gh, gw = h_pad // 16, w_pad // 16
        if gh * gw != n_p:
            raise ValueError(f"JPEG 解码 patch 数不匹配: {gh * gw} != {n_p}")
        patches = (
            rgb.reshape(gh, 16, gw, 16, 3)
            .transpose(0, 2, 4, 1, 3)
            .reshape(n_p, 3, 16, 16)
        )
        return np.ascontiguousarray(patches, dtype=np.uint8)
    if c == VISION_CODEC_ZLIB_U8:
        raw = zlib.decompress(raw_bytes)
        expected = n_p * 3 * 16 * 16
        if len(raw) != expected:
            raise ValueError(f"zlib 解压视觉 patch 字节不符: {len(raw)} != {expected}")
        return np.frombuffer(raw, dtype=np.uint8).reshape(n_p, 3, 16, 16)
    raise ValueError(f"未知视觉编码格式 codec={codec}")


# ---------------------------------------------------------------------------
# 分片只读 mmap 句柄与元数据校验
# ---------------------------------------------------------------------------

def _open_memmap_or_empty(path: Path, dtype: np.dtype | type, shape: tuple[int, ...]) -> np.ndarray:
    """打开只读 memmap；元素数为 0 时返回空数组（规避 Windows 0 字节文件 mmap 报错）。"""
    if int(np.prod(shape)) == 0:
        return np.zeros(shape, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


def _close_mmap(arr: np.ndarray | None) -> None:
    if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None:
        try:
            arr._mmap.close()
        except Exception:
            pass


def _normalize_mod_group(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val if val in (MOD_GROUP_TEXT, MOD_GROUP_VISION, MOD_GROUP_AUDIO) else None
    s = str(val).strip().lower()
    if s in ("text", "0"):
        return MOD_GROUP_TEXT
    if s in ("vision", "vis", "1"):
        return MOD_GROUP_VISION
    if s in ("audio", "aud", "2"):
        return MOD_GROUP_AUDIO
    return None


class _ShardReader:
    """单个二进制多模态分片的只读 mmap 视图（兼容 v1 裸存与 v2 紧凑格式）。"""

    def __init__(self, root_dir: Path, meta: dict[str, Any], *, format_version: int = 1) -> None:
        self.shard_id = int(meta["shard"])
        self.dir = root_dir / str(meta["dir"])
        self.format_version = int(meta.get("format_version", format_version))
        if self.format_version not in SUPPORTED_MM_FORMAT_VERSIONS:
            raise ValueError(f"不支持的分片格式版本: {self.format_version}")
        self.shard_mod_group = _normalize_mod_group(meta.get("mod_group"))
        self.n_tokens = int(meta["tokens"])
        self.n_docs = int(meta["docs"])
        self.n_vis = int(meta["vis_patches"])
        self.n_aud = int(meta["aud_mels"])

        files = meta.get("files") or {}

        def _p(key: str, default_name: str) -> Path:
            entry = files.get(key)
            if isinstance(entry, dict) and entry.get("path"):
                return root_dir / str(entry["path"])
            return self.dir / default_name

        n = self.n_tokens
        self.tokens = _open_memmap_or_empty(_p("tokens", "tokens.bin"), np.uint16, (n,))
        self.doc_index = _open_memmap_or_empty(
            _p("doc_index", "doc_index.bin"),
            DOC_INDEX_DTYPE,
            (self.n_docs,),
        )

        self.targets: np.ndarray | None = None
        self.doc_id: np.ndarray | None = None
        self.frame_id: np.ndarray | None = None
        self.modality_id: np.ndarray | None = None
        self.t_phys: np.ndarray | None = None
        self.h_pos: np.ndarray | None = None
        self.w_pos: np.ndarray | None = None
        self.vision_patches: np.ndarray | None = None
        self.vision_blob: np.ndarray | None = None
        self.vision_index: np.ndarray | None = None
        self.vision_patch_starts: np.ndarray = np.zeros((0,), dtype=np.int64)
        self.audio_mels: np.ndarray | None = None
        self.audio_mels_q8: np.ndarray | None = None
        self.audio_seg_id: np.ndarray | None = None
        self.is_text_only = False

        if self.format_version == MM_FORMAT_VERSION_V1:
            self.targets = _open_memmap_or_empty(_p("targets", "targets.bin"), np.int32, (n,))
            self.doc_id = _open_memmap_or_empty(_p("doc_id", "doc_id.bin"), np.int32, (n,))
            self.frame_id = _open_memmap_or_empty(_p("frame_id", "frame_id.bin"), np.int32, (n,))
            self.modality_id = _open_memmap_or_empty(_p("modality_id", "modality_id.bin"), np.uint8, (n,))
            self.t_phys = _open_memmap_or_empty(_p("t_phys", "t_phys.bin"), np.float32, (n,))
            self.h_pos = _open_memmap_or_empty(_p("h_pos", "h_pos.bin"), np.int32, (n,))
            self.w_pos = _open_memmap_or_empty(_p("w_pos", "w_pos.bin"), np.int32, (n,))
            self.vision_patches = _open_memmap_or_empty(
                _p("vision_patches", "vision_patches.bin"),
                np.uint8,
                (self.n_vis, 3, 16, 16),
            )
            self.audio_mels = _open_memmap_or_empty(
                _p("audio_mels", "audio_mels.bin"),
                np.float16,
                (self.n_aud, 80, 8),
            )
            self.audio_seg_id = _open_memmap_or_empty(
                _p("audio_seg_id", "audio_seg_id.bin"),
                np.int32,
                (self.n_aud,),
            )
            return

        # v2 紧凑格式按模态分片决定落盘与只读 mmap 集合
        mod_path = _p("modality_id", "modality_id.bin")
        is_pure_text = (
            self.shard_mod_group == MOD_GROUP_TEXT
            or ("modality_id" not in files and not mod_path.is_file())
        )
        if is_pure_text:
            self.is_text_only = True
            return

        self.modality_id = _open_memmap_or_empty(mod_path, np.uint8, (n,))
        tp_path = _p("t_phys", "t_phys.bin")
        if "t_phys" in files or tp_path.is_file():
            self.t_phys = _open_memmap_or_empty(tp_path, np.float32, (n,))

        fid_path = _p("frame_id", "frame_id.bin")
        if "frame_id" in files or fid_path.is_file():
            self.frame_id = _open_memmap_or_empty(fid_path, np.int32, (n,))
        hp_path = _p("h_pos", "h_pos.bin")
        if "h_pos" in files or hp_path.is_file():
            self.h_pos = _open_memmap_or_empty(hp_path, np.int32, (n,))
        wp_path = _p("w_pos", "w_pos.bin")
        if "w_pos" in files or wp_path.is_file():
            self.w_pos = _open_memmap_or_empty(wp_path, np.int32, (n,))

        if self.n_vis > 0:
            vidx_path = _p("vision_index", "vision_index.bin")
            vblob_path = _p("vision_blob", "vision_blob.bin")
            vidx_entry = files.get("vision_index") or {}
            n_blobs = int(vidx_entry.get("num_blobs") or (vidx_path.stat().st_size // VISION_INDEX_DTYPE.itemsize))
            vblob_entry = files.get("vision_blob") or {}
            blob_bytes = int(vblob_entry.get("bytes") if "bytes" in vblob_entry else vblob_path.stat().st_size)
            self.vision_index = _open_memmap_or_empty(vidx_path, VISION_INDEX_DTYPE, (n_blobs,))
            self.vision_blob = _open_memmap_or_empty(vblob_path, np.uint8, (blob_bytes,))
            self.vision_patch_starts = np.asarray(self.vision_index["patch_start"], dtype=np.int64)

        if self.n_aud > 0:
            aud_path = _p("audio_mels", "audio_mels.bin")
            aud_dtype = str((files.get("audio_mels") or {}).get("dtype") or "uint8").lower()
            if aud_dtype == "float16":
                self.audio_mels = _open_memmap_or_empty(aud_path, np.float16, (self.n_aud, 80, 8))
            else:
                self.audio_mels_q8 = _open_memmap_or_empty(aud_path, np.uint8, (self.n_aud, 80, 8))
            self.audio_seg_id = _open_memmap_or_empty(
                _p("audio_seg_id", "audio_seg_id.bin"),
                np.int32,
                (self.n_aud,),
            )

    def close(self) -> None:
        for attr in (
            "tokens", "targets", "doc_id", "frame_id", "modality_id",
            "t_phys", "h_pos", "w_pos", "vision_patches", "vision_blob",
            "vision_index", "audio_mels", "audio_mels_q8", "audio_seg_id",
            "doc_index",
        ):
            _close_mmap(getattr(self, attr, None))
            setattr(self, attr, None)


def load_mm_shards_index(data_dir: str | Path, *, require_gate: bool = False) -> dict[str, Any]:
    """读取并校验 shards.json 与可选 mix_manifest.json 门禁（兼容 v1 / v2）。"""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"多模态分片目录不存在: {root}")
    shards_path = root / "shards.json"
    if not shards_path.is_file():
        raise FileNotFoundError(f"缺少分片索引 shards.json: {shards_path}")
    index = json.loads(shards_path.read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not index.get("shards"):
        raise ValueError(f"shards.json 格式非法或分片列表为空: {shards_path}")
    version = int(index.get("version", MM_FORMAT_VERSION_V1))
    if version not in SUPPORTED_MM_FORMAT_VERSIONS:
        raise ValueError(
            f"不支持的多模态分片版本 version={version}（支持 {SUPPORTED_MM_FORMAT_VERSIONS}）: {shards_path}"
        )

    if require_gate:
        manifest_path = root / "mix_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少门禁清单 mix_manifest.json: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("gate_passed") is not True:
            raise ValueError(
                f"语料门禁未通过（gate_passed={manifest.get('gate_passed')!r}）: {manifest_path}"
            )
    return index


# ---------------------------------------------------------------------------
# 多模态分片数据集（三模态微批均衡混装 + DDP 无重叠分片）
# ---------------------------------------------------------------------------

class _ModalityCursor:
    """单个模态组（text / vis / aud）的文档流游标与片内偏移状态（支持 epoch 轮转洗牌）。"""

    def __init__(
        self,
        entries: np.ndarray,
        *,
        group: int = 0,
        seed: int = 42,
        rank: int = 0,
        shuffle: bool = True,
    ) -> None:
        # entries: shape [M, 2] int64 -> (shard_list_idx, doc_idx_in_shard)
        self.entries = entries
        self.group = int(group)
        self.seed = int(seed)
        self.rank = int(rank)
        self.shuffle = bool(shuffle)
        self.pos = 0
        self.sub_off = 0
        self.epoch = 0
        self._order: np.ndarray | None = None

    def _rebuild_order(self) -> None:
        n = len(self.entries)
        if not self.shuffle or self.epoch <= 0 or n <= 1:
            self._order = None
            return
        rng = np.random.Generator(
            np.random.PCG64([self.seed, self.rank, self.group, self.epoch])
        )
        self._order = rng.permutation(n)

    def clone(self) -> _ModalityCursor:
        nc = _ModalityCursor(
            self.entries,
            group=self.group,
            seed=self.seed,
            rank=self.rank,
            shuffle=self.shuffle,
        )
        nc.pos = self.pos
        nc.sub_off = self.sub_off
        nc.epoch = self.epoch
        nc._order = self._order.copy() if self._order is not None else None
        return nc

    def empty(self) -> bool:
        return len(self.entries) == 0

    def state(self) -> dict[str, int]:
        return {
            "pos": int(self.pos),
            "sub_off": int(self.sub_off),
            "epoch": int(self.epoch),
            "len": int(len(self.entries)),
        }

    def load_state(self, s: dict[str, Any]) -> None:
        n = len(self.entries)
        expected_len = int(s.get("len", n))
        if expected_len != n:
            raise ValueError(f"游标文档数不匹配：期望 {n}，断点记录 {expected_len}")
        pos = int(s["pos"])
        if n > 0 and not (0 <= pos < n):
            raise ValueError(f"游标 pos 越界：{pos} not in [0, {n})")
        new_epoch = max(0, int(s.get("epoch", 0)))
        epoch_changed = (new_epoch != self.epoch)
        self.pos = pos
        self.sub_off = max(0, int(s.get("sub_off", 0)))
        self.epoch = new_epoch
        if epoch_changed or (self.shuffle and self.epoch > 0 and n > 1 and self._order is None):
            self._rebuild_order()

    def reset(self) -> None:
        self.pos = 0
        self.sub_off = 0
        self.epoch = 0
        self._order = None

    def peek_entry(self) -> tuple[int, int]:
        idx = int(self._order[self.pos]) if self._order is not None else self.pos
        row = self.entries[idx]
        return int(row[0]), int(row[1])

    def advance_doc(self) -> None:
        self.sub_off = 0
        self.pos += 1
        if self.pos >= len(self.entries):
            self.pos = 0
            self.epoch += 1
            self._rebuild_order()


class MMShardedDataset:
    """Loop-Omni v0.3.0 原生多模态高速二进制数据集（兼容 v1 裸存与 v2 紧凑格式）。

    严格输出契约字段：
    - tokens:         [B, T] int64
    - targets:        [B, T] int64
    - doc_id:         [B, T] int32
    - frame_id:       [B, T] int32
    - modality_id:    [B, T] uint8   (0=text, 1=vis, 2=aud)
    - t_phys:         [B, T] float32
    - h_pos:          [B, T] int32
    - w_pos:          [B, T] int32
    - vision_patches: [N_vis, 3, 16, 16] uint8
    - audio_mels:     [N_aud, 80, 8] float16
    - audio_seg_id:   [N_aud] int32
    """

    def __init__(
        self,
        data_dir: str | Path,
        sequence_len: int,
        *,
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        device: str | torch.device = "cpu",
        ensure_all_modalities: bool = True,
        vis_ratio: float = 0.27,
        aud_ratio: float = 0.15,
        require_gate: bool = False,
        decode_workers: int | None = None,
        multi_lane_text: bool = False,
    ) -> None:
        if int(sequence_len) < 2:
            raise ValueError(f"sequence_len 必须 >= 2，收到 {sequence_len}")
        if split not in ("train", "val", "all"):
            raise ValueError(f"split 仅支持 train / val / all，收到 {split!r}")
        if int(world_size) < 1 or not (0 <= int(rank) < int(world_size)):
            raise ValueError(f"rank/world_size 非法: rank={rank}, world_size={world_size}")

        self.data_dir = Path(data_dir)
        self.sequence_len = int(sequence_len)
        self.split = split
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.ensure_all_modalities = bool(ensure_all_modalities)
        self.multi_lane_text = bool(multi_lane_text)
        self.vis_ratio = float(vis_ratio)
        self.aud_ratio = float(aud_ratio)
        if self.vis_ratio < 0.0 or self.aud_ratio < 0.0 or (self.vis_ratio + self.aud_ratio) >= 1.0:
            raise ValueError(
                f"vis_ratio ({self.vis_ratio}) + aud_ratio ({self.aud_ratio}) 必须在 [0, 1) 内"
            )
        self.text_ratio = 1.0 - self.vis_ratio - self.aud_ratio
        self.decode_workers = (
            max(1, int(decode_workers))
            if decode_workers is not None
            else min(8, max(2, (os.cpu_count() or 4) // 2))
        )
        self._decode_executor: ThreadPoolExecutor | None = None

        index = load_mm_shards_index(self.data_dir, require_gate=require_gate)
        self.format_version = int(index.get("version", MM_FORMAT_VERSION_V1))
        self.vocab_size = int(index.get("vocab_size", 65536))
        self.fingerprint = str(index.get("fingerprint", ""))

        shard_metas = sorted(index["shards"], key=lambda m: int(m["shard"]))
        val_cut = index.get("val_cut") or {}
        val_start_doc = int(val_cut.get("val_start_doc", 0)) if val_cut else 0

        # 计算每个分片的活跃文档区间 [lo, hi)：
        # v2 独立模态池优先使用分片级 val_start_doc_local；v1 兼容全局 val_start_doc
        shard_doc_ranges: list[tuple[int, int, dict[str, Any]]] = []
        g_cursor = 0
        for sm in shard_metas:
            nd = int(sm["docs"])
            g_lo, g_hi = g_cursor, g_cursor + nd
            g_cursor = g_hi
            if "val_start_doc_local" in sm:
                v_loc = max(0, min(nd, int(sm["val_start_doc_local"])))
                if split == "train":
                    lo, hi = 0, v_loc
                elif split == "val":
                    lo, hi = v_loc, nd
                else:
                    lo, hi = 0, nd
            else:
                if split == "train" and val_cut:
                    lo, hi = 0, max(0, min(nd, val_start_doc - g_lo))
                elif split == "val" and val_cut:
                    lo, hi = max(0, min(nd, val_start_doc - g_lo)), nd
                else:
                    lo, hi = 0, nd
            if hi > lo:
                shard_doc_ranges.append((lo, hi, sm))

        if not shard_doc_ranges:
            raise ValueError(f"split={split!r} 下没有任何可用文档（val_start_doc={val_start_doc}）")

        # 决定 DDP 划分策略：
        # 1) 若为独立三模态池分片且每个活跃池分片数均 >= world_size，按池内分片步进隔离；
        # 2) 若为混合分片且分片数 >= world_size 且每卡均有各活跃模态，按全局分片步进隔离；
        # 3) 否则打开全部可用分片走文档级步进（idx % world_size == rank），确保任意分片数下 0 重叠！
        pool_groups = [_normalize_mod_group(sm.get("mod_group")) for _, _, sm in shard_doc_ranges]
        has_pool_tags = all(pg is not None for pg in pool_groups)
        self._readers = []
        groups: dict[int, np.ndarray] = {}
        assigned_via_shards = False

        if self.world_size == 1:
            self._readers = [
                _ShardReader(self.data_dir, sm, format_version=self.format_version)
                for _, _, sm in shard_doc_ranges
            ]
            groups = self._collect_doc_groups(shard_doc_ranges, stride=1, offset=0)
            assigned_via_shards = True
        elif has_pool_tags:
            by_pool: dict[int, list[tuple[int, int, dict[str, Any]]]] = {
                MOD_GROUP_TEXT: [],
                MOD_GROUP_VISION: [],
                MOD_GROUP_AUDIO: [],
            }
            for pg, item in zip(pool_groups, shard_doc_ranges):
                assert pg is not None
                by_pool[pg].append(item)
            active_pools = [g for g, lst in by_pool.items() if lst]
            if all(len(by_pool[g]) >= self.world_size for g in active_pools):
                rank_ranges = [
                    item
                    for g in active_pools
                    for item in by_pool[g][self.rank :: self.world_size]
                ]
                self._readers = [
                    _ShardReader(self.data_dir, sm, format_version=self.format_version)
                    for _, _, sm in rank_ranges
                ]
                groups = self._collect_doc_groups(rank_ranges, stride=1, offset=0)
                if all(len(groups[g]) > 0 for g in active_pools):
                    assigned_via_shards = True
                else:
                    for r in self._readers:
                        r.close()
                    self._readers = []
        elif len(shard_doc_ranges) >= self.world_size:
            rank_ranges = [
                shard_doc_ranges[i] for i in range(self.rank, len(shard_doc_ranges), self.world_size)
            ]
            self._readers = [
                _ShardReader(self.data_dir, sm, format_version=self.format_version)
                for _, _, sm in rank_ranges
            ]
            groups = self._collect_doc_groups(rank_ranges, stride=1, offset=0)
            global_groups_present = self._check_global_groups_present(shard_doc_ranges)
            if all((not global_groups_present[g]) or len(groups[g]) > 0 for g in global_groups_present):
                assigned_via_shards = True
            else:
                for r in self._readers:
                    r.close()
                self._readers = []

        if not assigned_via_shards:
            self._readers = [
                _ShardReader(self.data_dir, sm, format_version=self.format_version)
                for _, _, sm in shard_doc_ranges
            ]
            groups = self._collect_doc_groups(
                shard_doc_ranges, stride=self.world_size, offset=self.rank
            )

        shuffle_epochs = (split == "train")
        self._corpus_hash = self._compute_corpus_hash(shard_metas)
        self._cursors: dict[int, _ModalityCursor] = {
            g: _ModalityCursor(
                groups[g],
                group=g,
                seed=self.seed,
                rank=self.rank,
                shuffle=shuffle_epochs,
            )
            for g in (MOD_GROUP_TEXT, MOD_GROUP_VISION, MOD_GROUP_AUDIO)
        }
        self._group_tokens_seen: list[int] = [0, 0, 0]
        self._batches_served: int = 0
        self._text_lane_cursors: list[_ModalityCursor] | None = None
        self._prev_row_end: list[tuple[int, int, int, int] | None] | None = None
        self._closed = False

    def _check_global_groups_present(
        self, shard_doc_ranges: list[tuple[int, int, dict[str, Any]]]
    ) -> dict[int, bool]:
        present = {MOD_GROUP_TEXT: False, MOD_GROUP_VISION: False, MOD_GROUP_AUDIO: False}
        for lo, hi, sm in shard_doc_ranges:
            pg = _normalize_mod_group(sm.get("mod_group"))
            if pg is not None:
                present[pg] = True
                continue
            r = _ShardReader(self.data_dir, sm, format_version=self.format_version)
            try:
                mg = np.asarray(r.doc_index["mod_group"][lo:hi])
                for g in present:
                    if np.any(mg == g):
                        present[g] = True
            finally:
                r.close()
        return present

    def _collect_doc_groups(
        self,
        ranges: list[tuple[int, int, dict[str, Any]]],
        *,
        stride: int,
        offset: int,
    ) -> dict[int, np.ndarray]:
        by_group: dict[int, list[tuple[int, int]]] = {
            MOD_GROUP_TEXT: [],
            MOD_GROUP_VISION: [],
            MOD_GROUP_AUDIO: [],
        }
        raw_by_group: dict[int, list[tuple[int, int]]] = {
            MOD_GROUP_TEXT: [],
            MOD_GROUP_VISION: [],
            MOD_GROUP_AUDIO: [],
        }
        for s_idx, (lo, hi, _) in enumerate(ranges):
            reader = self._readers[s_idx]
            mg = np.asarray(reader.doc_index["mod_group"][lo:hi])
            for g in (MOD_GROUP_TEXT, MOD_GROUP_VISION, MOD_GROUP_AUDIO):
                local_hits = np.flatnonzero(mg == g)
                for h in local_hits:
                    raw_by_group[g].append((s_idx, lo + int(h)))

        for g in (MOD_GROUP_TEXT, MOD_GROUP_VISION, MOD_GROUP_AUDIO):
            all_docs = raw_by_group[g]
            if not all_docs:
                by_group[g] = []
                continue
            if stride == 1:
                picked = all_docs
            elif len(all_docs) >= stride:
                picked = all_docs[offset::stride]
            else:
                # 极端小验证集（< world_size 篇文档）允许安全回环兜底，保证不空流
                picked = [all_docs[offset % len(all_docs)]]
            by_group[g] = picked

        return {
            g: (
                np.array(lst, dtype=np.int64)
                if lst
                else np.zeros((0, 2), dtype=np.int64)
            )
            for g, lst in by_group.items()
        }

    @staticmethod
    def _compute_corpus_hash(shard_metas: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        for sm in shard_metas:
            h.update(
                f"{sm.get('shard')}:{sm.get('tokens')}:{sm.get('docs')}:"
                f"{sm.get('vis_patches')}:{sm.get('aud_mels')}\n".encode("utf-8")
            )
        return h.hexdigest()[:16]

    @property
    def epoch(self) -> int:
        if self.multi_lane_text and self._text_lane_cursors:
            return max(c.epoch for c in self._text_lane_cursors)
        if not self._cursors[MOD_GROUP_TEXT].empty():
            return self._cursors[MOD_GROUP_TEXT].epoch
        return max(c.epoch for c in self._cursors.values())

    @property
    def tokens_consumed(self) -> int:
        return int(sum(self._group_tokens_seen))

    def get_assigned_doc_keys(self) -> dict[int, list[tuple[int, int]]]:
        """返回本 rank 分配到的唯一 (shard_id, doc_idx) 列表（按模态分组，供多卡去重校验）。"""
        out: dict[int, list[tuple[int, int]]] = {}
        for g, cur in self._cursors.items():
            out[g] = [
                (self._readers[int(s_i)].shard_id, int(d_i))
                for s_i, d_i in cur.entries
            ]
        return out

    # ---- 文档切片提取 ----

    def _ensure_text_lanes(self, batch_size: int) -> None:
        """为 multi_lane_text 模式初始化 B 条在文本文档池上均匀错开的独立游标。"""
        B = int(batch_size)
        base = self._cursors[MOD_GROUP_TEXT]
        if (
            self._text_lane_cursors is not None
            and len(self._text_lane_cursors) == B
        ):
            if self._prev_row_end is None or len(self._prev_row_end) != B:
                self._prev_row_end = [None] * B
            return
        n_docs = len(base.entries)
        lanes: list[_ModalityCursor] = []
        for r in range(B):
            cur = _ModalityCursor(
                base.entries,
                group=MOD_GROUP_TEXT,
                seed=base.seed,
                rank=base.rank,
                shuffle=base.shuffle,
            )
            cur.epoch = base.epoch
            cur._rebuild_order()
            if n_docs > 1:
                cur.pos = (base.pos + (r * n_docs) // B) % n_docs
                cur.sub_off = base.sub_off if r == 0 else 0
            elif n_docs == 1:
                cur.pos = 0
                s_idx, doc_idx = cur.peek_entry()
                tok_len = int(self._readers[s_idx].doc_index[doc_idx]["tok_len"])
                if r == 0:
                    cur.sub_off = base.sub_off
                else:
                    cur.sub_off = (base.sub_off + (r * tok_len) // B) % max(1, tok_len)
            lanes.append(cur)
        self._text_lane_cursors = lanes
        self._prev_row_end = [None] * B

    def _slice_info_for_cursor(
        self, cur: _ModalityCursor, group: int, max_len: int
    ) -> tuple[int, int, int, int, int, int]:
        """读取指定游标文档元数据并计算本次提取长度 [sub_off, sub_off + take)。"""
        s_idx, doc_idx = cur.peek_entry()
        reader = self._readers[s_idx]
        rec = reader.doc_index[doc_idx]
        tok_start = int(rec["tok_start"])
        tok_len = int(rec["tok_len"])
        sub = cur.sub_off
        if sub >= tok_len:
            cur.advance_doc()
            s_idx, doc_idx = cur.peek_entry()
            reader = self._readers[s_idx]
            rec = reader.doc_index[doc_idx]
            tok_start = int(rec["tok_start"])
            tok_len = int(rec["tok_len"])
            sub = 0

        rem_doc = tok_len - sub
        take = min(rem_doc, max_len)
        a = tok_start + sub
        b = a + take
        if group == MOD_GROUP_TEXT or reader.is_text_only or reader.modality_id is None:
            vis_cnt = 0
            aud_cnt = 0
        else:
            mod_slice = reader.modality_id[a:b]
            vis_cnt = int(np.count_nonzero(mod_slice == MODALITY_VISION))
            aud_cnt = int(np.count_nonzero(mod_slice == MODALITY_AUDIO))
        return s_idx, doc_idx, sub, take, vis_cnt, aud_cnt

    def _consume_slice_for_cursor(
        self, cur: _ModalityCursor, take: int
    ) -> tuple[int, int, int, int]:
        """推进指定游标，返回 (shard_idx, doc_idx, sub_off, take)。"""
        s_idx, doc_idx = cur.peek_entry()
        reader = self._readers[s_idx]
        tok_len = int(reader.doc_index[doc_idx]["tok_len"])
        sub = cur.sub_off
        if sub + take >= tok_len:
            cur.advance_doc()
        else:
            cur.sub_off = sub + take
        return s_idx, doc_idx, sub, take

    def _slice_info(
        self, group: int, max_len: int
    ) -> tuple[int, int, int, int, int, int]:
        """读取当前游标文档元数据并计算本次提取长度 [sub_off, sub_off + take)。

        返回 (shard_idx, doc_idx, sub_off, take, vis_cnt, aud_cnt)。
        """
        return self._slice_info_for_cursor(self._cursors[group], group, max_len)

    def _capped_first_mm_take(
        self,
        group: int,
        rem_doc: int,
        avail_row: int,
        raw_budget: int,
        target_mod: int,
    ) -> int:
        """在保证至少取入 1 个目标模态占位符前提下，避免超长多模态文档突破配比预算。"""
        base_lim = min(rem_doc, avail_row)
        if rem_doc <= max(1, raw_budget) or base_lim <= max(1, raw_budget):
            return base_lim
        cur = self._cursors[group]
        s_idx, doc_idx = cur.peek_entry()
        reader = self._readers[s_idx]
        if reader.modality_id is None:
            return base_lim
        rec = reader.doc_index[doc_idx]
        a = int(rec["tok_start"]) + cur.sub_off
        mod_sl = np.asarray(reader.modality_id[a : a + base_lim], dtype=np.uint8)
        hits = np.flatnonzero(mod_sl == target_mod)
        if len(hits) == 0:
            return base_lim
        min_need = int(hits[0]) + 1
        return min(base_lim, max(min_need, raw_budget))

    def _consume_slice(self, group: int, take: int) -> tuple[int, int, int, int]:
        """推进游标，返回 (shard_idx, doc_idx, sub_off, take)。"""
        return self._consume_slice_for_cursor(self._cursors[group], take)

    def _peek_doc_full_len(self, group: int) -> tuple[int, int]:
        """返回 (剩余文档长度, 完整文档长度)。"""
        cur = self._cursors[group]
        s_idx, doc_idx = cur.peek_entry()
        tok_len = int(self._readers[s_idx].doc_index[doc_idx]["tok_len"])
        return tok_len - cur.sub_off, tok_len

    # ---- 微批三模态均衡规划与装配 ----

    def _plan_batch_rows(self, batch_size: int) -> list[list[tuple[int, int, int, int, int]]]:
        """为 [B, T] 微批规划各行装入的文档切片列表。

        每个条目为 (group, shard_idx, doc_idx, sub_off, take)。
        确保：
        1. 每行精确填满 T 个 token（无浪费 padding）；
        2. 只要数据集中包含该模态，每个微批内部必同时包含 text / vis / aud；
        3. 长于行余量的多模态文档优先整篇放进最空行，仅在 doc_len > T 时安全切分。
        """
        B = batch_size
        T = self.sequence_len
        total_tok = B * T
        rows: list[list[tuple[int, int, int, int, int]]] = [[] for _ in range(B)]
        row_rem = [T] * B

        has_txt = not self._cursors[MOD_GROUP_TEXT].empty()
        has_vis = not self._cursors[MOD_GROUP_VISION].empty()
        has_aud = not self._cursors[MOD_GROUP_AUDIO].empty()
        if not (has_txt or has_vis or has_aud):
            raise RuntimeError("MMShardedDataset 所有模态游标均为空")

        if self.multi_lane_text:
            self._ensure_text_lanes(B)
            assert self._text_lane_cursors is not None and self._prev_row_end is not None
            row_has_text_cont = [
                (
                    self._prev_row_end[r] is not None
                    and self._prev_row_end[r][0] == MOD_GROUP_TEXT
                )
                for r in range(B)
            ]
        else:
            row_has_text_cont = [False] * B

        def _pick_mm_row() -> int:
            if not self.multi_lane_text:
                return max(range(B), key=lambda r: row_rem[r])
            # 多路文本模式下优先把视听样本放到高行号、且当前无未完长文续接的行，保护低行号连续长文泳道
            return max(
                range(B),
                key=lambda r: (row_rem[r], 0 if row_has_text_cont[r] else 1, r),
            )

        total_seen = sum(self._group_tokens_seen) + total_tok
        raw_vis_target = int(round(self.vis_ratio * total_seen - self._group_tokens_seen[1])) if has_vis else 0
        raw_aud_target = int(round(self.aud_ratio * total_seen - self._group_tokens_seen[2])) if has_aud else 0
        vis_target = max(1, raw_vis_target) if has_vis else 0
        aud_target = max(1, raw_aud_target) if has_aud else 0

        # 给文本与音频保留最小可行空间
        min_text_reserve = max(1, min(total_tok // 3, 64 * B)) if has_txt else 0
        min_aud_reserve = min(total_tok // 5, 64) if has_aud else 0
        if has_vis:
            vis_cap = max(1, total_tok - min_text_reserve - min_aud_reserve)
            vis_target = min(vis_target, vis_cap)
        if has_aud:
            aud_cap = max(1, total_tok - min_text_reserve - (vis_target if has_vis else 0))
            aud_target = min(aud_target, aud_cap)

        def _place_one_mm(group: int, target_left: int, must_have_mod: bool) -> int:
            """尝试放置 1 个多模态片段到当前最合适行；返回实际消耗 token 数，无法放下返回 0。"""
            rem_doc, full_len = self._peek_doc_full_len(group)
            # 寻找最适合整篇放入的行
            best_r = -1
            best_key = None
            for r in range(B):
                if row_rem[r] >= rem_doc:
                    if not self.multi_lane_text:
                        cand_key = (row_rem[r], r)
                    else:
                        # 优先选非长文续接行，再选余量最紧的行、高行号
                        cand_key = (1 if row_has_text_cont[r] else 0, row_rem[r], -r)
                    if best_r == -1 or cand_key < best_key:
                        best_r = r
                        best_key = cand_key
            if best_r != -1:
                take_max = rem_doc
                r_pick = best_r
            else:
                # 无法整篇放入任何行：找最空余的行
                r_pick = _pick_mm_row()
                if row_rem[r_pick] <= 0:
                    return 0
                # 若文档本身 <= T 但只是现有行不够大，非强制时留到下一批以防不必要拆断
                if not must_have_mod and rem_doc <= T:
                    return 0
                take_max = row_rem[r_pick]

            # 若非强制首条且剩余预算不足该完整片段的一半（且已有其他行可用），停在预算边界
            if not must_have_mod and rem_doc > target_left and target_left < rem_doc // 2:
                return 0

            s_idx, doc_idx, sub, take, _, _ = self._slice_info(group, take_max)
            self._consume_slice(group, take)
            rows[r_pick].append((group, s_idx, doc_idx, sub, take))
            row_rem[r_pick] -= take
            self._group_tokens_seen[group] += take
            return take

        # 第 1 步：强保本微批内至少命中 1 个视觉片段与 1 个音频片段（且为文本保留空间）
        vis_placed = 0
        aud_placed = 0
        vis_mods_in_batch = 0
        aud_mods_in_batch = 0
        aud_guard = min(64, max(2, T // 4)) if (has_aud and self.ensure_all_modalities) else 0
        txt_guard = min(32, max(2, T // 8)) if (has_txt and self.ensure_all_modalities) else 0

        if has_vis and self.ensure_all_modalities:
            # 若遇上一篇被切残的纯文本尾段，最多尝试几个片段直到本批至少拿进 1 个 mod==1
            for _ in range(4):
                rem_doc, _ = self._peek_doc_full_len(MOD_GROUP_VISION)
                r_pick = _pick_mm_row()
                other_space = sum(row_rem) - row_rem[r_pick]
                need_reserve = max(0, (aud_guard + txt_guard) - other_space)
                avail_row = row_rem[r_pick] - need_reserve
                if avail_row <= 0:
                    break
                take_lim = self._capped_first_mm_take(
                    MOD_GROUP_VISION, rem_doc, avail_row, raw_vis_target, MODALITY_VISION
                )
                s_idx, doc_idx, sub, take, v_cnt, a_cnt = self._slice_info(MOD_GROUP_VISION, take_lim)
                self._consume_slice(MOD_GROUP_VISION, take)
                rows[r_pick].append((MOD_GROUP_VISION, s_idx, doc_idx, sub, take))
                row_rem[r_pick] -= take
                self._group_tokens_seen[MOD_GROUP_VISION] += take
                vis_placed += take
                vis_mods_in_batch += v_cnt
                aud_mods_in_batch += a_cnt
                if vis_mods_in_batch > 0:
                    break

        if has_aud and self.ensure_all_modalities and aud_mods_in_batch == 0:
            for _ in range(4):
                rem_doc, _ = self._peek_doc_full_len(MOD_GROUP_AUDIO)
                r_pick = _pick_mm_row()
                other_space = sum(row_rem) - row_rem[r_pick]
                need_reserve = max(0, txt_guard - other_space)
                avail_row = row_rem[r_pick] - need_reserve
                if avail_row <= 0:
                    break
                take_lim = self._capped_first_mm_take(
                    MOD_GROUP_AUDIO, rem_doc, avail_row, raw_aud_target, MODALITY_AUDIO
                )
                s_idx, doc_idx, sub, take, v_cnt, a_cnt = self._slice_info(MOD_GROUP_AUDIO, take_lim)
                self._consume_slice(MOD_GROUP_AUDIO, take)
                rows[r_pick].append((MOD_GROUP_AUDIO, s_idx, doc_idx, sub, take))
                row_rem[r_pick] -= take
                self._group_tokens_seen[MOD_GROUP_AUDIO] += take
                aud_placed += take
                vis_mods_in_batch += v_cnt
                aud_mods_in_batch += a_cnt
                if aud_mods_in_batch > 0:
                    break

        # 第 2 步：按预算继续补齐视觉与音频片段（同时给文本留出空间）
        while has_vis and vis_placed < vis_target and sum(row_rem) > min_text_reserve + max(0, aud_target - aud_placed):
            added = _place_one_mm(MOD_GROUP_VISION, vis_target - vis_placed, False)
            if added == 0:
                break
            vis_placed += added

        while has_aud and aud_placed < aud_target and sum(row_rem) > min_text_reserve:
            added = _place_one_mm(MOD_GROUP_AUDIO, aud_target - aud_placed, False)
            if added == 0:
                break
            aud_placed += added

        # 第 3 步：用文本（multi_lane_text=True 时各行用独立错开游标）精确填满每行剩余空间至 T
        fill_order = [MOD_GROUP_TEXT, MOD_GROUP_VISION, MOD_GROUP_AUDIO]
        for r in range(B):
            row_text_slices: list[tuple[int, int, int, int, int]] = []
            while row_rem[r] > 0:
                filled_step = False
                for g in fill_order:
                    if g == MOD_GROUP_TEXT and self.multi_lane_text and self._text_lane_cursors is not None:
                        tcur = self._text_lane_cursors[r]
                        if tcur.empty():
                            continue
                        s_idx, doc_idx, sub, take, _, _ = self._slice_info_for_cursor(tcur, g, row_rem[r])
                        self._consume_slice_for_cursor(tcur, take)
                        row_text_slices.append((g, s_idx, doc_idx, sub, take))
                        row_rem[r] -= take
                        self._group_tokens_seen[g] += take
                        filled_step = True
                        break
                    if self._cursors[g].empty():
                        continue
                    s_idx, doc_idx, sub, take, _, _ = self._slice_info(g, row_rem[r])
                    self._consume_slice(g, take)
                    rows[r].append((g, s_idx, doc_idx, sub, take))
                    row_rem[r] -= take
                    self._group_tokens_seen[g] += take
                    filled_step = True
                    break
                if not filled_step:
                    raise RuntimeError("所有模态游标均无可用数据可填充微批")
            if row_text_slices:
                # 若本行首段文本正好续接上批行尾未完文档，将其置于行首以保持跨批无缝 carry
                if (
                    self.multi_lane_text
                    and self._prev_row_end is not None
                    and self._prev_row_end[r] is not None
                    and rows[r]
                ):
                    pg, ps, pd, pend = self._prev_row_end[r]
                    fg, fs, fd, fsub, _ = row_text_slices[0]
                    if fg == pg and fs == ps and fd == pd and fsub == pend and fsub > 0:
                        rows[r] = [row_text_slices[0]] + rows[r] + row_text_slices[1:]
                    else:
                        rows[r].extend(row_text_slices)
                else:
                    rows[r].extend(row_text_slices)

        # 同步 lane 0 到主文本游标以便常规监控/旧状态读取看到一致进度
        if self.multi_lane_text and self._text_lane_cursors:
            t0 = self._text_lane_cursors[0]
            base_t = self._cursors[MOD_GROUP_TEXT]
            base_t.pos = t0.pos
            base_t.sub_off = t0.sub_off
            base_t.epoch = t0.epoch
            base_t._order = t0._order.copy() if t0._order is not None else None

        return rows

    def _decode_v2_vision_spans(
        self,
        pending_spans: list[tuple[int, int, int, int]],
    ) -> list[np.ndarray]:
        """批量并行解码 v2 vision_blob 片段为严格 [N, 3, 16, 16] uint8。"""
        # 收集本批需要解码的唯一 (s_idx, blob_idx) 任务，避免同一 blob 被重复解码
        unique_jobs: dict[tuple[int, int], tuple[bytes, int, int]] = {}
        span_refs: list[list[tuple[tuple[int, int], int, int]]] = []
        for s_idx, v_lo, v_hi in pending_spans:
            reader = self._readers[s_idx]
            assert reader.vision_index is not None and reader.vision_blob is not None
            b_lo = int(np.searchsorted(reader.vision_patch_starts, v_lo, side="right")) - 1
            b_hi = int(np.searchsorted(reader.vision_patch_starts, v_hi - 1, side="right")) - 1
            refs: list[tuple[tuple[int, int], int, int]] = []
            for b_idx in range(b_lo, b_hi + 1):
                entry = reader.vision_index[b_idx]
                p0 = int(entry["patch_start"])
                n_p = int(entry["n_patches"])
                take_lo = max(0, v_lo - p0)
                take_hi = min(n_p, v_hi - p0)
                if take_hi <= take_lo:
                    continue
                key = (s_idx, b_idx)
                if key not in unique_jobs:
                    off = int(entry["offset"])
                    length = int(entry["length"])
                    codec = int(entry["codec"])
                    raw_bytes = bytes(reader.vision_blob[off : off + length])
                    unique_jobs[key] = (raw_bytes, codec, n_p)
                refs.append((key, take_lo, take_hi))
            span_refs.append(refs)

        decoded_blobs: dict[tuple[int, int], np.ndarray] = {}
        keys = list(unique_jobs.keys())
        if len(keys) == 1 or self.decode_workers <= 1:
            for k in keys:
                raw_b, codec, n_p = unique_jobs[k]
                decoded_blobs[k] = decode_vision_blob(raw_b, codec, n_p)
        elif keys:
            if self._decode_executor is None:
                self._decode_executor = ThreadPoolExecutor(
                    max_workers=self.decode_workers,
                    thread_name_prefix="mm-vis-decode",
                )
            futs = {
                k: self._decode_executor.submit(decode_vision_blob, *unique_jobs[k])
                for k in keys
            }
            for k, fut in futs.items():
                decoded_blobs[k] = fut.result()

        out: list[np.ndarray] = []
        for refs in span_refs:
            chunks = [decoded_blobs[k][t0:t1] for k, t0, t1 in refs]
            if len(chunks) == 1:
                out.append(chunks[0])
            else:
                out.append(np.concatenate(chunks, axis=0))
        return out

    def _assemble_batch_cpu(
        self, rows: list[list[tuple[int, int, int, int, int]]]
    ) -> dict[str, torch.Tensor]:
        """按规划切片直接从 mmap 顺序拷贝/解码并组装严格契约张量字典（CPU）。"""
        B = len(rows)
        T = self.sequence_len

        tokens_np = np.empty((B, T), dtype=np.int64)
        targets_np = np.empty((B, T), dtype=np.int64)
        doc_id_np = np.empty((B, T), dtype=np.int32)
        frame_id_np = np.empty((B, T), dtype=np.int32)
        modality_np = np.empty((B, T), dtype=np.uint8)
        t_phys_np = np.empty((B, T), dtype=np.float32)
        h_pos_np = np.empty((B, T), dtype=np.int32)
        w_pos_np = np.empty((B, T), dtype=np.int32)

        vis_slots: list[np.ndarray | None] = []
        v2_vis_jobs: list[tuple[int, int, int, int]] = []  # (slot_idx, s_idx, v_lo, v_hi)
        aud_parts: list[np.ndarray] = []
        seg_parts: list[np.ndarray] = []

        doc_counter = 0
        seg_counter = 0

        for b, slices in enumerate(rows):
            col = 0
            frame_counter = 0
            for _, s_idx, doc_idx, sub, take in slices:
                reader = self._readers[s_idx]
                rec = reader.doc_index[doc_idx]
                tok_start = int(rec["tok_start"])
                tok_len = int(rec["tok_len"])
                doc_end = tok_start + tok_len
                a = tok_start + sub
                c = a + take
                end_col = col + take
                end_tgt = IGNORE_INDEX if (int(rec["_pad"]) & 1) else EOS_ID

                tokens_np[b, col:end_col] = reader.tokens[a:c]
                doc_id_np[b, col:end_col] = doc_counter
                doc_counter += 1

                if reader.is_text_only:
                    # v2 纯文本分片：全字段零拷贝内存合成
                    modality_np[b, col:end_col] = MODALITY_TEXT
                    frame_id_np[b, col:end_col] = NON_FRAME_ID
                    t_phys_np[b, col:end_col] = 0.0
                    h_pos_np[b, col:end_col] = 0
                    w_pos_np[b, col:end_col] = 0
                    if c < doc_end:
                        targets_np[b, col:end_col] = reader.tokens[a + 1 : c + 1]
                    else:
                        if take > 1:
                            targets_np[b, col : end_col - 1] = reader.tokens[a + 1 : c]
                        targets_np[b, end_col - 1] = end_tgt
                    col = end_col
                    continue

                assert reader.modality_id is not None
                mod_sl = np.asarray(reader.modality_id[a:c], dtype=np.uint8)
                modality_np[b, col:end_col] = mod_sl
                t_phys_np[b, col:end_col] = reader.t_phys[a:c] if reader.t_phys is not None else 0.0
                h_pos_np[b, col:end_col] = reader.h_pos[a:c] if reader.h_pos is not None else 0
                w_pos_np[b, col:end_col] = reader.w_pos[a:c] if reader.w_pos is not None else 0

                if reader.targets is not None:
                    targets_np[b, col:end_col] = reader.targets[a:c]
                else:
                    tgt_sl = np.empty(take, dtype=np.int64)
                    if c < doc_end:
                        tgt_sl[:] = reader.tokens[a + 1 : c + 1]
                        next_mm = np.asarray(reader.modality_id[a + 1 : c + 1], dtype=np.uint8) != MODALITY_TEXT
                        tgt_sl[next_mm] = IGNORE_INDEX
                    else:
                        if take > 1:
                            tgt_sl[:-1] = reader.tokens[a + 1 : c]
                            next_mm = np.asarray(reader.modality_id[a + 1 : c], dtype=np.uint8) != MODALITY_TEXT
                            tgt_sl[:-1][next_mm] = IGNORE_INDEX
                        tgt_sl[-1] = end_tgt
                    tgt_sl[mod_sl != MODALITY_TEXT] = IGNORE_INDEX
                    targets_np[b, col:end_col] = tgt_sl

                # 重映射行内视觉 frame_id，确保每帧获得唯一非负 ID（0, 1, 2, ...；非视觉统一为 -1）
                vis_mask = mod_sl == MODALITY_VISION
                has_vis_slice = bool(np.any(vis_mask))
                if not has_vis_slice or reader.frame_id is None:
                    frame_id_np[b, col:end_col] = NON_FRAME_ID
                else:
                    raw_fid = np.asarray(reader.frame_id[a:c], dtype=np.int32)
                    out_fid = np.full(take, NON_FRAME_ID, dtype=np.int32)
                    prev_orig = -2
                    cur_mapped = -1
                    for idx_v in np.flatnonzero(vis_mask):
                        orig_f = int(raw_fid[idx_v])
                        if orig_f != prev_orig or cur_mapped < 0:
                            cur_mapped = frame_counter
                            frame_counter += 1
                            prev_orig = orig_f
                        out_fid[idx_v] = cur_mapped
                    frame_id_np[b, col:end_col] = out_fid

                    # 精确索引本切片命中的 vision_patches / vision_blob
                    vis_base = int(rec["vis_start"])
                    vis_pre = (
                        int(np.count_nonzero(reader.modality_id[tok_start:a] == MODALITY_VISION))
                        if sub > 0
                        else 0
                    )
                    vis_cnt = int(np.count_nonzero(vis_mask))
                    v_lo = vis_base + vis_pre
                    if reader.vision_patches is not None:
                        vis_slots.append(np.asarray(reader.vision_patches[v_lo : v_lo + vis_cnt]))
                    else:
                        slot_idx = len(vis_slots)
                        vis_slots.append(None)
                        v2_vis_jobs.append((slot_idx, s_idx, v_lo, v_lo + vis_cnt))

                aud_mask = mod_sl == MODALITY_AUDIO
                if np.any(aud_mask):
                    aud_base = int(rec["aud_start"])
                    aud_pre = (
                        int(np.count_nonzero(reader.modality_id[tok_start:a] == MODALITY_AUDIO))
                        if sub > 0
                        else 0
                    )
                    aud_cnt = int(np.count_nonzero(aud_mask))
                    a_lo = aud_base + aud_pre
                    a_hi = a_lo + aud_cnt
                    if reader.audio_mels is not None:
                        aud_parts.append(np.asarray(reader.audio_mels[a_lo:a_hi]))
                    elif reader.audio_mels_q8 is not None:
                        aud_parts.append(dequantize_audio_mels_f16(reader.audio_mels_q8[a_lo:a_hi]))
                    else:
                        raise RuntimeError(f"分片 {reader.shard_id} 缺少 audio_mels 数据")

                    assert reader.audio_seg_id is not None
                    raw_segs = np.asarray(reader.audio_seg_id[a_lo:a_hi], dtype=np.int32)
                    out_segs = np.empty(aud_cnt, dtype=np.int32)
                    prev_seg = -1
                    cur_seg = -1
                    for k_a in range(aud_cnt):
                        s_val = int(raw_segs[k_a])
                        if k_a == 0 or s_val != prev_seg:
                            cur_seg = seg_counter
                            seg_counter += 1
                            prev_seg = s_val
                        out_segs[k_a] = cur_seg
                    seg_parts.append(out_segs)

                col = end_col

        if v2_vis_jobs:
            decoded_list = self._decode_v2_vision_spans(
                [(s_i, v0, v1) for _, s_i, v0, v1 in v2_vis_jobs]
            )
            for (slot_idx, _, _, _), arr in zip(v2_vis_jobs, decoded_list):
                vis_slots[slot_idx] = arr

        vis_parts = [p for p in vis_slots if p is not None]
        vision_patches_np = (
            np.concatenate(vis_parts, axis=0)
            if vis_parts
            else np.zeros((0, 3, 16, 16), dtype=np.uint8)
        )
        audio_mels_np = (
            np.concatenate(aud_parts, axis=0)
            if aud_parts
            else np.zeros((0, 80, 8), dtype=np.float16)
        )
        audio_seg_id_np = (
            np.concatenate(seg_parts, axis=0)
            if seg_parts
            else np.zeros((0,), dtype=np.int32)
        )

        return {
            "tokens": torch.from_numpy(tokens_np),
            "targets": torch.from_numpy(targets_np),
            "doc_id": torch.from_numpy(doc_id_np),
            "frame_id": torch.from_numpy(frame_id_np),
            "modality_id": torch.from_numpy(modality_np),
            "t_phys": torch.from_numpy(t_phys_np),
            "h_pos": torch.from_numpy(h_pos_np),
            "w_pos": torch.from_numpy(w_pos_np),
            "vision_patches": torch.from_numpy(vision_patches_np),
            "audio_mels": torch.from_numpy(audio_mels_np),
            "audio_seg_id": torch.from_numpy(audio_seg_id_np),
        }

    def next_batch_cpu(self, batch_size: int) -> dict[str, torch.Tensor]:
        """在 CPU 上构造下一微批张量字典。"""
        if self._closed:
            raise RuntimeError("MMShardedDataset 已关闭，无法继续读取")
        b = int(batch_size)
        if b < 1:
            raise ValueError(f"batch_size 必须 >= 1，收到 {batch_size}")
        rows = self._plan_batch_rows(b)
        lane_cont_np: np.ndarray | None = None
        if self.multi_lane_text:
            assert self._prev_row_end is not None and len(self._prev_row_end) == b
            lane_cont_np = np.zeros(b, dtype=np.bool_)
            new_ends: list[tuple[int, int, int, int] | None] = [None] * b
            for r, slices in enumerate(rows):
                if slices:
                    g0, s0, d0, sub0, _ = slices[0]
                    prev = self._prev_row_end[r]
                    if (
                        prev is not None
                        and g0 == prev[0]
                        and s0 == prev[1]
                        and d0 == prev[2]
                        and sub0 == prev[3]
                        and sub0 > 0
                    ):
                        lane_cont_np[r] = True
                    gl, sl, dl, subl, takel = slices[-1]
                    tok_len_l = int(self._readers[sl].doc_index[dl]["tok_len"])
                    if subl + takel < tok_len_l:
                        new_ends[r] = (gl, sl, dl, subl + takel)
            self._prev_row_end = new_ends
        self._batches_served += 1
        batch = self._assemble_batch_cpu(rows)
        if lane_cont_np is not None:
            batch["lane_continued"] = torch.from_numpy(lane_cont_np)
        return batch

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        """取出一批契约多模态张量字典并搬运至目标设备。"""
        batch = self.next_batch_cpu(batch_size)
        if self.device.type != "cpu":
            return {k: v.to(self.device) for k, v in batch.items()}
        return batch

    # ---- 状态快照与精确恢复 ----

    def state(self) -> dict[str, Any]:
        st: dict[str, Any] = {
            "kind": "mm-sharded-position",
            "version": MM_FORMAT_VERSION,
            "corpus_hash": self._corpus_hash,
            "split": self.split,
            "sequence_len": self.sequence_len,
            "rank": self.rank,
            "world_size": self.world_size,
            "cursors": {str(g): c.state() for g, c in self._cursors.items()},
            "group_tokens_seen": list(self._group_tokens_seen),
            "batches_served": int(self._batches_served),
        }
        if self.multi_lane_text:
            st["multi_lane_text"] = True
            st["text_lane_cursors"] = (
                [c.state() for c in self._text_lane_cursors]
                if self._text_lane_cursors is not None
                else None
            )
            st["prev_row_end"] = (
                [list(x) if x is not None else None for x in self._prev_row_end]
                if self._prev_row_end is not None
                else None
            )
        return st

    def state_dict(self) -> dict[str, Any]:
        return self.state()

    def load_state(self, s: dict[str, Any]) -> None:
        if not isinstance(s, dict) or s.get("kind") != "mm-sharded-position":
            raise ValueError("无法恢复：状态格式不是 mm-sharded-position")
        if s.get("corpus_hash") != self._corpus_hash:
            raise ValueError("无法恢复：多模态语料指纹已发生变化")
        if str(s.get("split")) != self.split:
            raise ValueError(f"无法恢复：split 不匹配 ({s.get('split')} != {self.split})")
        if int(s.get("rank", -1)) != self.rank or int(s.get("world_size", -1)) != self.world_size:
            raise ValueError("无法恢复：rank / world_size 与断点不一致")
        c_map = s.get("cursors") or {}
        for g, cur in self._cursors.items():
            cur.load_state(c_map[str(g)])
        seen = s.get("group_tokens_seen") or [0, 0, 0]
        self._group_tokens_seen = [int(x) for x in seen[:3]]
        self._batches_served = int(s.get("batches_served", 0))
        if self.multi_lane_text:
            tlc = s.get("text_lane_cursors")
            if isinstance(tlc, list) and len(tlc) > 0:
                base = self._cursors[MOD_GROUP_TEXT]
                if (
                    self._text_lane_cursors is not None
                    and len(self._text_lane_cursors) == len(tlc)
                ):
                    for cur_i, cs in zip(self._text_lane_cursors, tlc):
                        cur_i.load_state(cs)
                else:
                    lanes: list[_ModalityCursor] = []
                    for cs in tlc:
                        nc = _ModalityCursor(
                            base.entries,
                            group=MOD_GROUP_TEXT,
                            seed=base.seed,
                            rank=base.rank,
                            shuffle=base.shuffle,
                        )
                        nc.load_state(cs)
                        lanes.append(nc)
                    self._text_lane_cursors = lanes
                pre = s.get("prev_row_end")
                if isinstance(pre, list) and len(pre) == len(tlc):
                    self._prev_row_end = [
                        (int(x[0]), int(x[1]), int(x[2]), int(x[3]))
                        if isinstance(x, (list, tuple)) and len(x) == 4
                        else None
                        for x in pre
                    ]
                else:
                    self._prev_row_end = [None] * len(tlc)
            else:
                self._text_lane_cursors = None
                self._prev_row_end = None
        else:
            self._text_lane_cursors = None
            self._prev_row_end = None

    def load_state_dict(self, s: dict[str, Any]) -> None:
        self.load_state(s)

    def load_state_from_ranks(self, rank_states: list[dict[str, Any]]) -> dict[str, Any]:
        """支持 1–8 卡任意拓扑切换的数据游标恢复（同拓扑精确恢复，跨拓扑按比例重分片）。"""
        if not rank_states:
            raise ValueError("无法恢复：rank_states 为空")

        if (
            len(rank_states) == self.world_size
            and 0 <= self.rank < len(rank_states)
            and int(rank_states[self.rank].get("world_size", -1)) == self.world_size
            and int(rank_states[self.rank].get("rank", -1)) == self.rank
        ):
            self.load_state(rank_states[self.rank])
            return {
                "mode": "exact",
                "old_world_size": self.world_size,
                "new_world_size": self.world_size,
            }

        for st in rank_states:
            if not isinstance(st, dict) or st.get("kind") != "mm-sharded-position":
                raise ValueError("无法恢复：状态格式不是 mm-sharded-position")
            if st.get("corpus_hash") != self._corpus_hash:
                raise ValueError("无法恢复：多模态语料指纹已发生变化")
            if str(st.get("split")) != self.split:
                raise ValueError(f"无法恢复：split 不匹配 ({st.get('split')} != {self.split})")

        old_ws = int(rank_states[0].get("world_size", len(rank_states)))
        progress_map: dict[str, float] = {}
        for g, cur in self._cursors.items():
            progs: list[float] = []
            for st in rank_states:
                if g == MOD_GROUP_TEXT and isinstance(st.get("text_lane_cursors"), list) and st["text_lane_cursors"]:
                    for cs in st["text_lane_cursors"]:
                        if not isinstance(cs, dict):
                            continue
                        old_len = int(cs.get("len", 0))
                        if old_len <= 0:
                            continue
                        old_ep = max(0, int(cs.get("epoch", 0)))
                        old_pos = max(0, min(old_len, int(cs.get("pos", 0))))
                        progs.append(float(old_ep) + float(old_pos) / float(old_len))
                    continue
                cs = (st.get("cursors") or {}).get(str(g))
                if not isinstance(cs, dict):
                    continue
                old_len = int(cs.get("len", 0))
                if old_len <= 0:
                    continue
                old_ep = max(0, int(cs.get("epoch", 0)))
                old_pos = max(0, min(old_len, int(cs.get("pos", 0))))
                progs.append(float(old_ep) + float(old_pos) / float(old_len))
            avg_prog = (sum(progs) / float(len(progs))) if progs else 0.0
            progress_map[str(g)] = round(avg_prog, 6)
            if len(cur.entries) > 0:
                new_epoch = max(0, int(math.floor(avg_prog)))
                frac = max(0.0, avg_prog - float(new_epoch))
                new_pos = min(len(cur.entries) - 1, int(round(frac * float(len(cur.entries)))))
                cur.epoch = new_epoch
                cur.pos = new_pos
                cur.sub_off = 0
                cur._rebuild_order()

        self._text_lane_cursors = None
        self._prev_row_end = None
        agg_seen = [0, 0, 0]
        for st in rank_states:
            seen = st.get("group_tokens_seen") or [0, 0, 0]
            for idx in range(min(3, len(seen))):
                agg_seen[idx] += int(seen[idx])
        denom = max(1, int(self.world_size))
        self._group_tokens_seen = [v // denom for v in agg_seen]
        self._batches_served = sum(int(st.get("batches_served", 0)) for st in rank_states) // denom
        return {
            "mode": "repartitioned",
            "old_world_size": old_ws,
            "new_world_size": self.world_size,
            "progress": progress_map,
        }

    def reset(self) -> None:
        for cur in self._cursors.values():
            cur.reset()
        self._group_tokens_seen = [0, 0, 0]
        self._batches_served = 0
        self._text_lane_cursors = None
        self._prev_row_end = None

    def _shutdown_decode_executor(self) -> None:
        ex = self._decode_executor
        self._decode_executor = None
        if ex is not None:
            ex.shutdown(wait=True)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._shutdown_decode_executor()
        for r in self._readers:
            r.close()
        self._readers = []

    def __enter__(self) -> MMShardedDataset:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 高速异步双缓冲 CUDA 预取器（高水位可复用 Pinned Buffer + 零超前状态）
# ---------------------------------------------------------------------------

def _record_stream_dict(batch: dict[str, torch.Tensor], stream: torch.cuda.Stream) -> None:
    for v in batch.values():
        if torch.is_tensor(v) and v.is_cuda:
            v.record_stream(stream)


class MMBatchPrefetcher:
    """多模态异步双缓冲预取引擎。

    特点：
    - 后台线程通过 MMShardedDataset 私有游标预装配下一批 CPU 张量；
    - CUDA 上维护按高水位自动扩容的 Pinned CPU 缓冲池，避免变长视觉/音频张量
      每步触发昂贵的 cudaHostAlloc，配合独立 copy_stream + non_blocking=True H2D；
    - 游标状态严格锁定在「已消费的最后一个 batch」，绝不因超前预取污染续训断点。
    """

    def __init__(
        self,
        dataset: MMShardedDataset | str | Path,
        batch_size: int | None = None,
        *,
        sequence_len: int | None = None,
        split: str = "train",
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        device: str | torch.device | None = None,
        num_buffers: int = 2,
        n_rows: int | None = None,
        ensure_all_modalities: bool = True,
        require_gate: bool = False,
        decode_workers: int | None = None,
        multi_lane_text: bool = False,
    ) -> None:
        if int(num_buffers) < 1:
            raise ValueError(f"num_buffers 必须 >= 1，收到 {num_buffers}")

        eff_bs = batch_size if batch_size is not None else n_rows
        if eff_bs is None or int(eff_bs) < 1:
            raise ValueError(f"必须指定 batch_size >= 1，收到 {eff_bs!r}")
        self.batch_size = int(eff_bs)
        self._num_buffers = int(num_buffers)
        self.decode_workers = (
            max(1, int(decode_workers))
            if decode_workers is not None
            else min(8, max(2, (os.cpu_count() or 4) // 2))
        )

        if isinstance(dataset, MMShardedDataset):
            self._owns_dataset = False
            self._dataset = dataset
        else:
            if sequence_len is None:
                raise ValueError("直接传入目录路径时必须指定 sequence_len")
            self._owns_dataset = True
            self._dataset = MMShardedDataset(
                dataset,
                int(sequence_len),
                split=split,
                rank=rank,
                world_size=world_size,
                seed=seed,
                device="cpu",
                ensure_all_modalities=ensure_all_modalities,
                require_gate=require_gate,
                decode_workers=self.decode_workers,
                multi_lane_text=multi_lane_text,
            )

        raw_dev = device if device is not None else self._dataset.device
        dev = torch.device(raw_dev)
        if dev.type == "cuda" and torch.cuda.is_available() and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self._use_cuda = (self.device.type == "cuda" and torch.cuda.is_available())

        self._cond = threading.Condition()
        self._free_slots: deque[int] = deque()
        self._ready: deque[tuple[int, dict[str, torch.Tensor], dict[str, Any]]] = deque()
        self._stop_flag = False
        self._closed = False
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

        self._copy_stream: torch.cuda.Stream | None = None
        self._h2d_events: list[torch.cuda.Event] = []
        self._slot_h2d_pending: list[bool] = []
        self._pinned_pools: list[dict[str, torch.Tensor]] = []
        self._shadow_dataset: MMShardedDataset | None = None

        self._last_state: dict[str, Any] = copy.deepcopy(self._dataset.state())
        self._start_worker()

    def _clone_shadow_dataset(self) -> MMShardedDataset:
        src = self._dataset
        clone = object.__new__(MMShardedDataset)
        clone.data_dir = src.data_dir
        clone.sequence_len = src.sequence_len
        clone.split = src.split
        clone.rank = src.rank
        clone.world_size = src.world_size
        clone.seed = src.seed
        clone.device = torch.device("cpu")
        clone.ensure_all_modalities = src.ensure_all_modalities
        clone.multi_lane_text = src.multi_lane_text
        clone.vis_ratio = src.vis_ratio
        clone.aud_ratio = src.aud_ratio
        clone.text_ratio = src.text_ratio
        clone.decode_workers = self.decode_workers
        clone._decode_executor = None
        clone.format_version = src.format_version
        clone.vocab_size = src.vocab_size
        clone.fingerprint = src.fingerprint
        clone._readers = src._readers
        clone._corpus_hash = src._corpus_hash
        clone._cursors = {g: cur.clone() for g, cur in src._cursors.items()}
        clone._group_tokens_seen = list(src._group_tokens_seen)
        clone._batches_served = src._batches_served
        clone._text_lane_cursors = (
            [c.clone() for c in src._text_lane_cursors]
            if src._text_lane_cursors is not None
            else None
        )
        clone._prev_row_end = (
            list(src._prev_row_end) if src._prev_row_end is not None else None
        )
        clone._closed = False
        return clone

    def _start_worker(self) -> None:
        self._stop_flag = False
        self._error = None
        self._ready.clear()
        self._free_slots = deque(range(self._num_buffers))
        self._pinned_pools = [{} for _ in range(self._num_buffers)]
        self._h2d_events = []
        self._slot_h2d_pending = [False] * self._num_buffers

        if self._use_cuda:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=self.device)
            self._h2d_events = [torch.cuda.Event() for _ in range(self._num_buffers)]

        self._shadow_dataset = self._clone_shadow_dataset()
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="MMBatchPrefetcher",
            daemon=True,
        )
        self._thread.start()

    def _stop_worker(self) -> None:
        with self._cond:
            self._stop_flag = True
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5.0)
        self._thread = None
        if self._copy_stream is not None:
            self._copy_stream.synchronize()
        self._ready.clear()
        self._free_slots.clear()
        self._pinned_pools.clear()
        self._h2d_events.clear()
        self._slot_h2d_pending.clear()
        if self._shadow_dataset is not None:
            self._shadow_dataset._shutdown_decode_executor()
            self._shadow_dataset = None

    def _stage_to_device(self, slot: int, cpu_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self._use_cuda:
            if self.device.type == "cpu":
                return cpu_batch
            return {k: v.to(self.device) for k, v in cpu_batch.items()}

        assert self._copy_stream is not None
        pool = self._pinned_pools[slot]
        out: dict[str, torch.Tensor] = {}
        with torch.cuda.stream(self._copy_stream):
            for key, tensor in cpu_batch.items():
                n0 = tensor.shape[0]
                if n0 == 0:
                    out[key] = torch.empty(tensor.shape, dtype=tensor.dtype, device=self.device)
                    continue
                pinned = pool.get(key)
                if (
                    pinned is None
                    or pinned.dtype != tensor.dtype
                    or pinned.shape[1:] != tensor.shape[1:]
                    or pinned.shape[0] < n0
                ):
                    cap0 = n0 if key not in ("vision_patches", "audio_mels", "audio_seg_id") else max(n0, int(n0 * 1.25) + 16)
                    pinned = torch.empty((cap0, *tensor.shape[1:]), dtype=tensor.dtype, pin_memory=True)
                    pool[key] = pinned
                view = pinned[:n0]
                view.copy_(tensor)
                out[key] = view.to(self.device, non_blocking=True)
            self._h2d_events[slot].record(self._copy_stream)
            self._slot_h2d_pending[slot] = True
        return out

    def _produce_one(self, slot: int) -> tuple[int, dict[str, torch.Tensor], dict[str, Any]]:
        if self._use_cuda and self._slot_h2d_pending[slot]:
            self._h2d_events[slot].synchronize()
            self._slot_h2d_pending[slot] = False
        assert self._shadow_dataset is not None
        cpu_batch = self._shadow_dataset.next_batch_cpu(self.batch_size)
        post_state = self._shadow_dataset.state()
        staged = self._stage_to_device(slot, cpu_batch)
        return slot, staged, post_state

    def _worker_loop(self) -> None:
        if self._use_cuda:
            torch.cuda.set_device(self.device)
        while True:
            with self._cond:
                while not self._free_slots and not self._stop_flag:
                    self._cond.wait()
                if self._stop_flag:
                    return
                slot = self._free_slots.popleft()
            try:
                item = self._produce_one(slot)
            except BaseException as exc:
                with self._cond:
                    self._free_slots.append(slot)
                    self._error = exc
                    self._cond.notify_all()
                return
            with self._cond:
                if self._stop_flag:
                    self._free_slots.append(slot)
                    self._cond.notify_all()
                    return
                self._ready.append(item)
                self._cond.notify_all()

    def next_batch(self, batch_size: int | None = None) -> dict[str, torch.Tensor]:
        if self._closed:
            raise RuntimeError("MMBatchPrefetcher 已关闭，无法继续读取")
        if batch_size is not None and int(batch_size) != self.batch_size:
            nb = int(batch_size)
            if nb < 1:
                raise ValueError(f"batch_size 必须 >= 1，收到 {nb}")
            self._stop_worker()
            self.batch_size = nb
            self._start_worker()

        with self._cond:
            while not self._ready and self._error is None and not self._closed:
                self._cond.wait()
            if self._ready:
                slot, batch, post_state = self._ready.popleft()
            elif self._error is not None:
                err = self._error
                self._error = None
                raise err
            else:
                raise RuntimeError("MMBatchPrefetcher 已关闭，无法继续读取")

        if self._use_cuda:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_event(self._h2d_events[slot])
            _record_stream_dict(batch, cur_stream)

        self._last_state = post_state
        self._dataset.load_state(post_state)

        with self._cond:
            if not self._closed and not self._stop_flag:
                self._free_slots.append(slot)
                self._cond.notify_all()
        return batch

    def __iter__(self) -> MMBatchPrefetcher:
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        return self.next_batch()

    @property
    def epoch(self) -> int:
        return self._dataset.epoch

    def state(self) -> dict[str, Any]:
        return copy.deepcopy(self._last_state)

    def state_dict(self) -> dict[str, Any]:
        return self.state()

    def load_state(self, s: dict[str, Any]) -> None:
        was_closed = self._closed
        if not was_closed:
            self._stop_worker()
        try:
            self._dataset.load_state(s)
            self._last_state = copy.deepcopy(self._dataset.state())
        finally:
            if not was_closed:
                self._start_worker()

    def load_state_dict(self, s: dict[str, Any]) -> None:
        self.load_state(s)

    def load_state_from_ranks(self, rank_states: list[dict[str, Any]]) -> dict[str, Any]:
        was_closed = self._closed
        if not was_closed:
            self._stop_worker()
        try:
            info = self._dataset.load_state_from_ranks(rank_states)
            self._last_state = copy.deepcopy(self._dataset.state())
            return info
        finally:
            if not was_closed:
                self._start_worker()

    def reset(self) -> None:
        was_closed = self._closed
        if not was_closed:
            self._stop_worker()
        try:
            self._dataset.reset()
            self._last_state = copy.deepcopy(self._dataset.state())
        finally:
            if not was_closed:
                self._start_worker()

    def is_alive(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
        self._stop_worker()
        self._copy_stream = None
        if self._owns_dataset:
            self._dataset.close()

    def __enter__(self) -> MMBatchPrefetcher:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def take_mm_eval_batches(
    dataset: MMShardedDataset, n_batches: int, batch_size: int
) -> list[dict[str, torch.Tensor]]:
    """从验证集起点顺序抽取固定个数的多模态评估微批。"""
    dataset.reset()
    return [dataset.next_batch(batch_size) for _ in range(int(n_batches))]
