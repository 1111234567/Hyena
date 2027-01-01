"""Unified data streaming, multimodal sharding, long-book streams, and DataBundle assembly.

Uses PEP 562 lazy ``__getattr__`` exports so importing ``src.loop_omni.data`` does not
eagerly import ``torch`` or ``numpy`` until an underlying stream or factory is accessed.
"""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    # Submodules
    "text_stream": ("src.loop_omni.data.text_stream", None),
    "mm_stream": ("src.loop_omni.data.mm_stream", None),
    "long_books": ("src.loop_omni.data.long_books", None),
    "bundle": ("src.loop_omni.data.bundle", None),
    # text_stream
    "TokenStream": ("src.loop_omni.data.text_stream", "TokenStream"),
    "AsyncCudaPrefetcher": ("src.loop_omni.data.text_stream", "AsyncCudaPrefetcher"),
    "take_eval_batches": ("src.loop_omni.data.text_stream", "take_eval_batches"),
    "StridedTokenStream": ("src.loop_omni.data.text_stream", "StridedTokenStream"),
    "build_sharded_token_stream": ("src.loop_omni.data.text_stream", "build_sharded_token_stream"),
    # mm_stream
    "BOS_ID": ("src.loop_omni.data.mm_stream", "BOS_ID"),
    "EOS_ID": ("src.loop_omni.data.mm_stream", "EOS_ID"),
    "PAD_ID": ("src.loop_omni.data.mm_stream", "PAD_ID"),
    "FRAME_S_ID": ("src.loop_omni.data.mm_stream", "FRAME_S_ID"),
    "FRAME_E_ID": ("src.loop_omni.data.mm_stream", "FRAME_E_ID"),
    "AUDIO_S_ID": ("src.loop_omni.data.mm_stream", "AUDIO_S_ID"),
    "AUDIO_E_ID": ("src.loop_omni.data.mm_stream", "AUDIO_E_ID"),
    "IM_START_ID": ("src.loop_omni.data.mm_stream", "IM_START_ID"),
    "IM_END_ID": ("src.loop_omni.data.mm_stream", "IM_END_ID"),
    "VID_S_ID": ("src.loop_omni.data.mm_stream", "VID_S_ID"),
    "VID_E_ID": ("src.loop_omni.data.mm_stream", "VID_E_ID"),
    "VIS_PLACEHOLDER_ID": ("src.loop_omni.data.mm_stream", "VIS_PLACEHOLDER_ID"),
    "AUD_PLACEHOLDER_ID": ("src.loop_omni.data.mm_stream", "AUD_PLACEHOLDER_ID"),
    "MODALITY_TEXT": ("src.loop_omni.data.mm_stream", "MODALITY_TEXT"),
    "MODALITY_VISION": ("src.loop_omni.data.mm_stream", "MODALITY_VISION"),
    "MODALITY_AUDIO": ("src.loop_omni.data.mm_stream", "MODALITY_AUDIO"),
    "MOD_GROUP_TEXT": ("src.loop_omni.data.mm_stream", "MOD_GROUP_TEXT"),
    "MOD_GROUP_VISION": ("src.loop_omni.data.mm_stream", "MOD_GROUP_VISION"),
    "MOD_GROUP_AUDIO": ("src.loop_omni.data.mm_stream", "MOD_GROUP_AUDIO"),
    "NON_FRAME_ID": ("src.loop_omni.data.mm_stream", "NON_FRAME_ID"),
    "IGNORE_INDEX": ("src.loop_omni.data.mm_stream", "IGNORE_INDEX"),
    "MM_FORMAT_VERSION_V1": ("src.loop_omni.data.mm_stream", "MM_FORMAT_VERSION_V1"),
    "MM_FORMAT_VERSION": ("src.loop_omni.data.mm_stream", "MM_FORMAT_VERSION"),
    "SUPPORTED_MM_FORMAT_VERSIONS": ("src.loop_omni.data.mm_stream", "SUPPORTED_MM_FORMAT_VERSIONS"),
    "MM_FORMAT_NAME": ("src.loop_omni.data.mm_stream", "MM_FORMAT_NAME"),
    "VISION_CODEC_JPEG": ("src.loop_omni.data.mm_stream", "VISION_CODEC_JPEG"),
    "VISION_CODEC_ZLIB_U8": ("src.loop_omni.data.mm_stream", "VISION_CODEC_ZLIB_U8"),
    "AUDIO_MEL_QMIN": ("src.loop_omni.data.mm_stream", "AUDIO_MEL_QMIN"),
    "AUDIO_MEL_QMAX": ("src.loop_omni.data.mm_stream", "AUDIO_MEL_QMAX"),
    "AUDIO_MEL_QSPAN": ("src.loop_omni.data.mm_stream", "AUDIO_MEL_QSPAN"),
    "AUDIO_MEL_QSCALE": ("src.loop_omni.data.mm_stream", "AUDIO_MEL_QSCALE"),
    "DOC_INDEX_DTYPE": ("src.loop_omni.data.mm_stream", "DOC_INDEX_DTYPE"),
    "VISION_INDEX_DTYPE": ("src.loop_omni.data.mm_stream", "VISION_INDEX_DTYPE"),
    "quantize_audio_mels_u8": ("src.loop_omni.data.mm_stream", "quantize_audio_mels_u8"),
    "dequantize_audio_mels_f16": ("src.loop_omni.data.mm_stream", "dequantize_audio_mels_f16"),
    "decode_vision_blob": ("src.loop_omni.data.mm_stream", "decode_vision_blob"),
    "load_mm_shards_index": ("src.loop_omni.data.mm_stream", "load_mm_shards_index"),
    "MMShardedDataset": ("src.loop_omni.data.mm_stream", "MMShardedDataset"),
    "MMBatchPrefetcher": ("src.loop_omni.data.mm_stream", "MMBatchPrefetcher"),
    "take_mm_eval_batches": ("src.loop_omni.data.mm_stream", "take_mm_eval_batches"),
    # long_books
    "SLEEP_BOOKS_FORMAT": ("src.loop_omni.data.long_books", "SLEEP_BOOKS_FORMAT"),
    "SLEEP_BOOK_SOURCE_NAMES": ("src.loop_omni.data.long_books", "SLEEP_BOOK_SOURCE_NAMES"),
    "SLEEP_BOOK_SOURCE_TO_ID": ("src.loop_omni.data.long_books", "SLEEP_BOOK_SOURCE_TO_ID"),
    "SLEEP_BOOK_INDEX_DTYPE": ("src.loop_omni.data.long_books", "SLEEP_BOOK_INDEX_DTYPE"),
    "SleepBookPairSampler": ("src.loop_omni.data.long_books", "SleepBookPairSampler"),
    "LongBookLaneStream": ("src.loop_omni.data.long_books", "LongBookLaneStream"),
    "LongShortTokenScheduler": ("src.loop_omni.data.long_books", "LongShortTokenScheduler"),
    "load_unseen_val_books": ("src.loop_omni.data.long_books", "load_unseen_val_books"),
    # bundle
    "DEFAULT_EVAL_BATCH_ROWS": ("src.loop_omni.data.bundle", "DEFAULT_EVAL_BATCH_ROWS"),
    "DataBundle": ("src.loop_omni.data.bundle", "DataBundle"),
    "build_data_bundle": ("src.loop_omni.data.bundle", "build_data_bundle"),
    "check_mix_manifest_gate": ("src.loop_omni.data.bundle", "check_mix_manifest_gate"),
    "move_batch_to_device": ("src.loop_omni.data.bundle", "move_batch_to_device"),
    "read_mm_manifest_meta": ("src.loop_omni.data.bundle", "read_mm_manifest_meta"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = sorted(_LAZY_EXPORTS)
