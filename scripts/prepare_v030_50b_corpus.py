# -*- coding: utf-8 -*-
"""Loop-Omni v0.3.0 (200M / 50B) 全原生多模态离线预处理与二进制分片管线。

严格遵循 docs/loop_omni_v0.3.0_spec.md §3.1 / §3.6 / §5.1 与契约 C：
1. 六域 20 桶均衡配比（58% 文本/代码/数学 + 27% 视觉/OCR/事件视频 + 15% 音频/音画对齐）：
   - 文本/代码/数学 16 桶直接复用 scripts/prepare_50m_mix.py 的 Arrow Schema 预检、
     纯机械退化过滤、自然边界切块与 SuperBPE-64k 分词流；
   - 视觉 OCR（vision_finevision_ocr）：保留原生宽高比 + max_pixels 护栏（如 512×512），
     右/下 pad 至 16 的倍数，切为 [N_patch, 3, 16, 16] uint8 并记录 (h_pos, w_pos) 与
     frame_id；用 <im_start>(65295)/<frame_s>(65291)...<frame_e>(65292)/<im_end>(65296)
     包裹，视觉位 targets=-100，QA/Caption 算完整 NTP 损失；
   - 离线鲁棒视频差分门（video_finevideo，严格按 §3.1 实施）：基础 2 FPS / 上限 8 FPS，
     仅在检测分支对亮度做 2×2 轻平滑 + 全局亮度均值/对比度漂移归一化 + 每 16×16 内
     4×4 子块 MAD 取 max + 滞回双阈值 (tau_on > tau_off) + 单帧 >50% 触发升级全量关键帧
     + 每 4s 强制关键帧 + 最大沉默年龄上限；保存 100% 未模糊原生 16×16 patch + t_phys，
     同步提取视频音轨对齐 80ms 时间轴，整段用逻辑别名 <vid_s>=65303 / <vid_e>=65304 包裹；
   - 音频（audio_emilia_en / audio_emilia_zh）：PyAV 内存流式解码重采样至 16kHz 单声道 →
     10ms 步长 80-bin Log-Mel → 每 8 帧 (80ms / 12.5Hz) 切为 [N_aud, 80, 8] float16，
     包裹 <audio_s>(65293)/<audio_e>(65294)，精确 t_phys (+0.08s/步) 与转写文本 NTP；
2. 顺序二进制分片落盘（tokens.bin / targets.bin / doc_id.bin / frame_id.bin / modality_id.bin /
   t_phys.bin / h_pos.bin / w_pos.bin / vision_patches.bin / audio_mels.bin / audio_seg_id.bin /
   doc_index.bin + shards.json + mix_manifest.json），训练期零在线解码；
3. 执行五道强制门禁审计（全局配比、val_split、eval_window、32k 均匀度与单篇上限、
   去污清账与多模态张量一一对应完整性校验），不通过非零退出。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any, Iterator
import zlib

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import prepare_50m_mix as pm  # noqa: E402
from src.evaluate import EVAL_BATCH_ROWS  # noqa: E402
from src.mm_dataloader import (  # noqa: E402
    AUD_PLACEHOLDER_ID,
    AUDIO_E_ID,
    AUDIO_MEL_QMAX,
    AUDIO_MEL_QMIN,
    AUDIO_S_ID,
    BOS_ID,
    DOC_INDEX_DTYPE,
    EOS_ID,
    FRAME_E_ID,
    FRAME_S_ID,
    IGNORE_INDEX,
    IM_END_ID,
    IM_START_ID,
    MM_FORMAT_NAME,
    MM_FORMAT_VERSION,
    MM_FORMAT_VERSION_V1,
    MOD_GROUP_AUDIO,
    MOD_GROUP_TEXT,
    MOD_GROUP_VISION,
    MODALITY_AUDIO,
    MODALITY_TEXT,
    MODALITY_VISION,
    NON_FRAME_ID,
    PAD_ID,
    VID_E_ID,
    VID_S_ID,
    VIS_PLACEHOLDER_ID,
    VISION_CODEC_JPEG,
    VISION_CODEC_ZLIB_U8,
    VISION_INDEX_DTYPE,
    quantize_audio_mels_u8,
)
from src.tokenizer import load_tokenizer  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_RAW_ROOT = Path(r"F:\数据集\loop_omni_corpus\raw")
DEFAULT_TOKENIZER = PROJECT_ROOT / "assets" / "tokenizer" / "superbpe-64k"

# 六域 20 桶配比：58% 文本/代码/数学（沿用 40:30:18:12）+ 27% 视觉/视频 + 15% 音频
MM_DOMAIN_SPEC: dict[str, dict[str, object]] = {
    "zh": {
        "ratio": 0.232,
        "buckets": dict(pm.DOMAIN_SPEC["zh"]["buckets"]),  # type: ignore[arg-type]
    },
    "en": {
        "ratio": 0.174,
        "buckets": dict(pm.DOMAIN_SPEC["en"]["buckets"]),  # type: ignore[arg-type]
    },
    "code": {
        "ratio": 0.1044,
        "buckets": dict(pm.DOMAIN_SPEC["code"]["buckets"]),  # type: ignore[arg-type]
    },
    "math": {
        "ratio": 0.0696,
        "buckets": dict(pm.DOMAIN_SPEC["math"]["buckets"]),  # type: ignore[arg-type]
    },
    "vision": {
        "ratio": 0.27,
        "buckets": {
            "vision_finevision_ocr": 0.60,
            "video_finevideo": 0.40,
        },
    },
    "audio": {
        "ratio": 0.15,
        "buckets": {
            "audio_emilia_en": 0.50,
            "audio_emilia_zh": 0.50,
        },
    },
}

# v0.4.0 七域 27 桶长书强化配比：保持 58% 文本（35:20:18:16:11）+ 27% 视觉/视频 + 15% 音频
# 新增长书/现代开放教材/论文域 books 占总训练 10.44%（占文本池 18%），激活 L2 16 槽章页与 FetchGate
MM_DOMAIN_SPEC_V040_BOOKS: dict[str, dict[str, object]] = {
    "zh": {
        "ratio": 0.2030,
        "buckets": dict(pm.DOMAIN_SPEC["zh"]["buckets"]),  # type: ignore[arg-type]
    },
    "en": {
        "ratio": 0.1160,
        "buckets": dict(pm.DOMAIN_SPEC["en"]["buckets"]),  # type: ignore[arg-type]
    },
    "books": {
        "ratio": 0.1044,
        "buckets": {
            "books_harvard_en": 0.400,
            "books_modern_pes2o": 0.250,
            "books_modern_loc": 0.150,
            "books_modern_doab": 0.130,
            "books_modern_pressbooks": 0.043,
            "books_modern_libretexts": 0.025,
            "books_modern_oercommons": 0.002,
        },
    },
    "code": {
        "ratio": 0.0928,
        "buckets": dict(pm.DOMAIN_SPEC["code"]["buckets"]),  # type: ignore[arg-type]
    },
    "math": {
        "ratio": 0.0638,
        "buckets": dict(pm.DOMAIN_SPEC["math"]["buckets"]),  # type: ignore[arg-type]
    },
    "vision": {
        "ratio": 0.2700,
        "buckets": {
            "vision_finevision_ocr": 0.60,
            "video_finevideo": 0.40,
        },
    },
    "audio": {
        "ratio": 0.1500,
        "buckets": {
            "audio_emilia_en": 0.50,
            "audio_emilia_zh": 0.50,
        },
    },
}

MIX_PROFILES: dict[str, dict[str, dict[str, object]]] = {
    "v030": MM_DOMAIN_SPEC,
    "v040-books": MM_DOMAIN_SPEC_V040_BOOKS,
}


def _text_domain_names(domain_spec: dict[str, dict[str, object]]) -> list[str]:
    return [d for d in domain_spec if d not in ("vision", "audio")]

DEFAULT_MAX_PIXELS = 512 * 512          # 262,144 (全量 50B 护栏)
DEFAULT_MAX_VIDEO_PIXELS = 320 * 320    # 102,400
DEFAULT_VIDEO_CLIP_SECONDS = 12.0
DEFAULT_MAX_AUDIO_SECONDS = 30.0

PRESET_50B_COMPACT_TEXT = 30_000_000_000
PRESET_50B_COMPACT_VIS = 300_000_000
PRESET_50B_COMPACT_AUD = 150_000_000

MOD_GROUP_NAMES: dict[int, str] = {
    MOD_GROUP_TEXT: "text",
    MOD_GROUP_VISION: "vision",
    MOD_GROUP_AUDIO: "audio",
}

AUDIO_SR = 16_000
AUDIO_N_FFT = 400
AUDIO_HOP = 160       # 10ms @ 16kHz
AUDIO_N_MELS = 80
AUDIO_FRAMES_PER_TOK = 8   # 80ms / 12.5Hz
AUDIO_SAMPLES_PER_TOK = AUDIO_HOP * AUDIO_FRAMES_PER_TOK  # 1280

# 预缓存 Hann 窗与 80-bin Mel 滤波器矩阵（零 librosa / torchaudio 依赖）
_HANN_WIN = np.hanning(AUDIO_N_FFT).astype(np.float32)


def _build_mel_filterbank(
    sr: int = AUDIO_SR,
    n_fft: int = AUDIO_N_FFT,
    n_mels: int = AUDIO_N_MELS,
    f_min: float = 0.0,
    f_max: float = 8000.0,
) -> np.ndarray:
    """构造 Slaney 归一化三角形 Mel 滤波器组 [n_mels, n_fft // 2 + 1]。"""
    def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)

    def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_pts = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_l) / max(1e-8, f_c - f_l)
        dn = (f_r - fft_freqs) / max(1e-8, f_r - f_c)
        tri = np.maximum(0.0, np.minimum(up, dn))
        enorm = 2.0 / max(1e-8, f_r - f_l)
        fb[m] = (tri * enorm).astype(np.float32)
    return fb


_MEL_FB = _build_mel_filterbank()


# ---------------------------------------------------------------------------
# 1. 图像预处理（保留宽高比 + max_pixels + 右下补齐至 16 倍数 + 切 patch）
# ---------------------------------------------------------------------------

def _resize_to_max_pixels(
    img, max_pixels: int
):
    from PIL import Image

    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"非法图像尺寸: {(w, h)}")
    if w * h <= max_pixels:
        return img
    scale = math.sqrt(float(max_pixels) / float(w * h))
    nw = max(1, int(math.floor(w * scale)))
    nh = max(1, int(math.floor(h * scale)))
    while nw * nh > max_pixels and max(nw, nh) > 1:
        if nw >= nh:
            nw -= 1
        else:
            nh -= 1
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def pad_and_patchify_rgb(
    rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """将 [H, W, 3] uint8 图像在右/下方零填充至 16 的倍数并切为 [N_patch, 3, 16, 16] uint8。

    返回 (patches, h_pos, w_pos, (H_pad, W_pad))。
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"期望 [H, W, 3] RGB 图像，收到 {rgb.shape}")
    h, w, _ = rgb.shape
    h_pad = ((h + 15) // 16) * 16
    w_pad = ((w + 15) // 16) * 16
    if h_pad != h or w_pad != w:
        padded = np.zeros((h_pad, w_pad, 3), dtype=np.uint8)
        padded[:h, :w, :] = rgb
    else:
        padded = np.ascontiguousarray(rgb, dtype=np.uint8)

    gh = h_pad // 16
    gw = w_pad // 16
    patches = (
        padded.reshape(gh, 16, gw, 16, 3)
        .transpose(0, 2, 4, 1, 3)
        .reshape(gh * gw, 3, 16, 16)
    )
    h_pos = np.repeat(np.arange(gh, dtype=np.int32), gw)
    w_pos = np.tile(np.arange(gw, dtype=np.int32), gh)
    return np.ascontiguousarray(patches), h_pos, w_pos, (h_pad, w_pad)


def preprocess_image(
    img_input: bytes | Any,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """解码并预处理单张图像，返回 (patches [N,3,16,16] uint8, h_pos, w_pos, (H_pad, W_pad))。"""
    from PIL import Image, ImageOps

    if isinstance(img_input, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(img_input)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = _resize_to_max_pixels(im, int(max_pixels))
            rgb = np.asarray(im, dtype=np.uint8)
    else:
        im = ImageOps.exif_transpose(img_input).convert("RGB")
        im = _resize_to_max_pixels(im, int(max_pixels))
        rgb = np.asarray(im, dtype=np.uint8)
    return pad_and_patchify_rgb(rgb)


# ---------------------------------------------------------------------------
# 2. 离线鲁棒视频差分门（严格按 §3.1.2 实施）
# ---------------------------------------------------------------------------

def _detect_branch_luma_norm(padded_rgb: np.ndarray) -> np.ndarray:
    """检测分支：亮度计算 + 2×2 轻平滑 + 全局亮度均值与对比度漂移扣除。"""
    f = padded_rgb.astype(np.float32)
    y = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]

    # 2×2 轻平滑（边界复制填充以维持原始高宽）
    h, w = y.shape
    y_pad = np.empty((h + 1, w + 1), dtype=np.float32)
    y_pad[:h, :w] = y
    y_pad[h, :w] = y[h - 1, :]
    y_pad[:h, w] = y[:, w - 1]
    y_pad[h, w] = y[h - 1, w - 1]
    y_smooth = 0.25 * (
        y_pad[:h, :w] + y_pad[:h, 1:] + y_pad[1:, :w] + y_pad[1:, 1:]
    )

    mu = float(y_smooth.mean())
    std = max(float(y_smooth.std()), 12.0)
    return (y_smooth - mu) / std


def extract_video_event_patches(
    frames_rgb: list[np.ndarray],
    timestamps_s: list[float],
    *,
    tau_on: float = 0.55,
    tau_off: float = 0.25,
    base_fps: float = 2.0,
    max_fps: float = 8.0,
    keyframe_interval_s: float = 4.0,
    scene_cut_ratio: float = 0.50,
    max_patch_age_s: float = 4.0,
) -> list[dict[str, Any]]:
    """对输入视频帧序列执行 §3.1 离线鲁棒事件差分门。

    严格规则：
    1. 基础 base_fps=2 FPS、动态动作上限 max_fps=8 FPS；
    2. 仅检测分支对亮度做 2×2 轻平滑 + 全局均值/对比度归一化；
    3. 每 16×16 patch 内划分 4×4 子块计算平均绝对差后取 max（防小物体被稀释）；
    4. 滞回双阈值 (tau_on > tau_off)；
    5. 单帧触发比例 > 50% 直接升级全量关键帧；
    6. 每 4s 强制插入关键帧，且单 patch 沉默年龄达到 max_patch_age_s 强制刷新；
    7. 送出保存的 patches 来自 100% 未经模糊的原始像素块。
    """
    if not frames_rgb:
        return []
    if len(frames_rgb) != len(timestamps_s):
        raise ValueError("frames_rgb 与 timestamps_s 长度必须一致")
    if tau_on <= tau_off:
        raise ValueError(f"滞回阈值必须满足 tau_on > tau_off ({tau_on} <= {tau_off})")

    min_dt = 1.0 / max(1e-6, float(max_fps))
    base_dt = 1.0 / max(1e-6, float(base_fps))

    events: list[dict[str, Any]] = []
    ref_y_norm: np.ndarray | None = None
    hyst_state: np.ndarray | None = None
    last_patch_t: np.ndarray | None = None
    last_kf_t = -1e9
    last_base_t = -1e9
    last_eval_t = -1e9
    ref_shape: tuple[int, int] | None = None

    for raw_rgb, t_raw in zip(frames_rgb, timestamps_s):
        t = float(t_raw)
        if ref_y_norm is not None and (t - last_eval_t) < (min_dt - 1e-4):
            continue
        last_eval_t = t

        patches_all, h_pos_all, w_pos_all, (h_pad, w_pad) = pad_and_patchify_rgb(raw_rgb)
        padded_rgb = (
            patches_all.reshape(h_pad // 16, w_pad // 16, 3, 16, 16)
            .transpose(0, 3, 1, 4, 2)
            .reshape(h_pad, w_pad, 3)
        )
        gh, gw = h_pad // 16, w_pad // 16
        n_patches = gh * gw

        y_norm = _detect_branch_luma_norm(padded_rgb)

        # 首帧或分辨率变更：强制全量关键帧
        if ref_y_norm is None or ref_shape != (h_pad, w_pad):
            ref_y_norm = y_norm.copy()
            hyst_state = np.zeros((gh, gw), dtype=bool)
            last_patch_t = np.full((gh, gw), t, dtype=np.float64)
            ref_shape = (h_pad, w_pad)
            last_kf_t = t
            last_base_t = t
            events.append({
                "t_phys": t,
                "is_keyframe": True,
                "patches": patches_all,
                "h_pos": h_pos_all,
                "w_pos": w_pos_all,
            })
            continue

        assert hyst_state is not None and last_patch_t is not None

        # 每 16×16 patch 内 4×4 子块平均绝对差取 max
        diff = np.abs(y_norm - ref_y_norm)
        sub_mad = (
            diff.reshape(gh, 4, 4, gw, 4, 4)
            .mean(axis=(2, 5))
        )  # [gh, 4, gw, 4]
        patch_score = sub_mad.max(axis=(1, 3))  # [gh, gw]

        # 滞回双阈值更新
        trig = np.where(hyst_state, patch_score >= tau_off, patch_score >= tau_on)
        hyst_state = trig

        # 最大沉默年龄强刷
        aged = (t - last_patch_t) >= float(max_patch_age_s)
        emit_mask = trig | aged

        is_base_tick = (t - last_base_t) >= (base_dt - 1e-4)
        due_keyframe = (t - last_kf_t) >= (float(keyframe_interval_s) - 1e-4)
        trig_frac = float(np.count_nonzero(emit_mask)) / float(max(1, n_patches))
        is_scene_cut = trig_frac > float(scene_cut_ratio)

        is_keyframe = due_keyframe or is_scene_cut
        if not is_keyframe:
            if not np.any(emit_mask):
                if is_base_tick:
                    last_base_t = t
                continue
            # 2..8 FPS 区间内仅在确实触发变化时采样，否则等 base_fps 节拍
            if not is_base_tick and float(np.count_nonzero(trig)) == 0:
                continue

        if is_base_tick:
            last_base_t = t

        if is_keyframe:
            last_kf_t = t
            last_base_t = t
            ref_y_norm[:, :] = y_norm
            last_patch_t[:, :] = t
            hyst_state[:, :] = False
            events.append({
                "t_phys": t,
                "is_keyframe": True,
                "patches": patches_all,
                "h_pos": h_pos_all,
                "w_pos": w_pos_all,
            })
        else:
            flat_idx = np.flatnonzero(emit_mask.reshape(-1))
            # 仅更新被送出 patch 的参考亮度与时间戳
            emit_px_mask = np.repeat(np.repeat(emit_mask, 16, axis=0), 16, axis=1)
            ref_y_norm[emit_px_mask] = y_norm[emit_px_mask]
            last_patch_t[emit_mask] = t
            events.append({
                "t_phys": t,
                "is_keyframe": False,
                "patches": np.ascontiguousarray(patches_all[flat_idx]),
                "h_pos": np.ascontiguousarray(h_pos_all[flat_idx]),
                "w_pos": np.ascontiguousarray(w_pos_all[flat_idx]),
            })

    return events


# ---------------------------------------------------------------------------
# 3. 音频预处理（16kHz 单声道 → 10ms 80-bin Log-Mel → [N_aud, 80, 8] float16）
# ---------------------------------------------------------------------------

def compute_log_mel_80(
    waveform_16k: np.ndarray,
) -> np.ndarray:
    """将 16kHz 单声道 float32 波形转为 [N_aud, 80, 8] float16 连续片段（80ms/步）。"""
    wav = np.asarray(waveform_16k, dtype=np.float32).reshape(-1)
    if wav.size == 0 or not np.all(np.isfinite(wav)):
        return np.zeros((0, AUDIO_N_MELS, AUDIO_FRAMES_PER_TOK), dtype=np.float16)

    rem = wav.size % AUDIO_SAMPLES_PER_TOK
    if rem != 0 or wav.size < AUDIO_SAMPLES_PER_TOK:
        pad_n = (AUDIO_SAMPLES_PER_TOK - rem) if rem != 0 else AUDIO_SAMPLES_PER_TOK
        wav = np.pad(wav, (0, pad_n), mode="constant")

    n_aud = wav.size // AUDIO_SAMPLES_PER_TOK
    n_frames = n_aud * AUDIO_FRAMES_PER_TOK

    pad_half = AUDIO_N_FFT // 2
    wav_padded = np.pad(wav, (pad_half, pad_half), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(wav_padded, AUDIO_N_FFT)[::AUDIO_HOP][:n_frames]
    windowed = frames * _HANN_WIN[None, :]
    spec = np.fft.rfft(windowed, axis=-1)
    power = (spec.real * spec.real) + (spec.imag * spec.imag)
    mel = power @ _MEL_FB.T  # [n_frames, 80]
    log_mel = np.log(np.maximum(mel, 1e-6))
    np.clip(log_mel, -20.0, 20.0, out=log_mel)

    # [n_aud, 8, 80] -> [n_aud, 80, 8] float16
    chunks = log_mel.reshape(n_aud, AUDIO_FRAMES_PER_TOK, AUDIO_N_MELS).transpose(0, 2, 1)
    return np.ascontiguousarray(chunks, dtype=np.float16)


def decode_audio_bytes_to_16k_mono(
    raw_bytes: bytes,
    *,
    max_seconds: float = DEFAULT_MAX_AUDIO_SECONDS,
) -> np.ndarray:
    """纯内存通过 PyAV 解码 MP3/音频流并重采样为 16kHz 单声道 float32。"""
    import av

    max_samples = int(round(max_seconds * AUDIO_SR))
    chunks: list[np.ndarray] = []
    collected = 0
    with av.open(io.BytesIO(raw_bytes)) as container:
        if not container.streams.audio:
            return np.zeros((0,), dtype=np.float32)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=AUDIO_SR)
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size > 0:
                    chunks.append(arr)
                    collected += arr.size
            if collected >= max_samples:
                break
        if collected < max_samples:
            for rframe in resampler.resample(None):
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size > 0:
                    chunks.append(arr)
    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    wav = np.concatenate(chunks, axis=0)
    if wav.size > max_samples:
        wav = wav[:max_samples]
    return wav


def decode_video_clip_from_mp4_bytes(
    mp4_bytes: bytes,
    *,
    start_s: float = 0.0,
    clip_seconds: float = DEFAULT_VIDEO_CLIP_SECONDS,
    max_fps: float = 8.0,
    max_frame_pixels: int = DEFAULT_MAX_VIDEO_PIXELS,
) -> tuple[list[np.ndarray], list[float], np.ndarray]:
    """纯内存解码 MP4 指定时间窗口 [start_s, start_s + clip_seconds] 的视频帧与同步音轨。"""
    import av
    from PIL import Image

    end_s = float(start_s) + float(clip_seconds)
    min_dt = 1.0 / max(1e-6, float(max_fps))
    frames_rgb: list[np.ndarray] = []
    timestamps_s: list[float] = []
    audio_chunks: list[np.ndarray] = []

    with av.open(io.BytesIO(mp4_bytes)) as container:
        if not container.streams.video:
            return [], [], np.zeros((0,), dtype=np.float32)
        vs = container.streams.video[0]
        v_tb = float(vs.time_base) if vs.time_base is not None else (1.0 / 30.0)
        has_audio = len(container.streams.audio) > 0
        a_stream = container.streams.audio[0] if has_audio else None
        a_tb = float(a_stream.time_base) if (a_stream and a_stream.time_base is not None) else (1.0 / AUDIO_SR)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=AUDIO_SR) if has_audio else None

        if start_s > 0.25:
            try:
                container.seek(int(start_s / v_tb), stream=vs, backward=True, any_frame=False)
            except Exception:
                pass

        streams_to_demux = [vs, a_stream] if a_stream is not None else [vs]
        last_v_t = -1e9
        v_done = False
        a_done = not has_audio

        for pkt in container.demux(streams_to_demux):
            if pkt.dts is None and pkt.pts is None:
                continue
            if pkt.stream.type == "video":
                for fr in pkt.decode():
                    t_sec = float(fr.pts * v_tb) if fr.pts is not None else 0.0
                    if t_sec < start_s - 1e-3:
                        continue
                    if t_sec > end_s + 1e-3:
                        v_done = True
                        break
                    if t_sec - last_v_t >= min_dt - 1e-4:
                        pil = fr.to_image()
                        pil = _resize_to_max_pixels(pil, int(max_frame_pixels))
                        frames_rgb.append(np.asarray(pil.convert("RGB"), dtype=np.uint8))
                        timestamps_s.append(max(0.0, t_sec - start_s))
                        last_v_t = t_sec
            elif pkt.stream.type == "audio" and resampler is not None and not a_done:
                for fr in pkt.decode():
                    t_sec = float(fr.pts * a_tb) if fr.pts is not None else 0.0
                    if t_sec > end_s + 0.05:
                        a_done = True
                        break
                    if t_sec + 0.1 < start_s:
                        continue
                    for rfr in resampler.resample(fr):
                        arr = rfr.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        if arr.size > 0 and t_sec >= start_s - 0.02:
                            audio_chunks.append(arr)
            if v_done and a_done:
                break

        if resampler is not None:
            for rfr in resampler.resample(None):
                arr = rfr.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                if arr.size > 0:
                    audio_chunks.append(arr)

    wav = np.concatenate(audio_chunks, axis=0) if audio_chunks else np.zeros((0,), dtype=np.float32)
    max_samples = int(round(clip_seconds * AUDIO_SR))
    if wav.size > max_samples:
        wav = wav[:max_samples]
    return frames_rgb, timestamps_s, wav


# ---------------------------------------------------------------------------
# 4. 文档序列构建（Token / Target / 元数据张量组装）
# ---------------------------------------------------------------------------

@dataclass
class EncodedMMDoc:
    tokens: np.ndarray          # uint16 [L]
    targets: np.ndarray         # int32  [L]
    frame_id: np.ndarray        # int32  [L]
    modality_id: np.ndarray     # uint8  [L]
    t_phys: np.ndarray          # float32 [L]
    h_pos: np.ndarray           # int32  [L]
    w_pos: np.ndarray           # int32  [L]
    vision_patches: np.ndarray  # uint8  [N_vis, 3, 16, 16]
    audio_mels: np.ndarray      # float16 [N_aud, 80, 8]
    audio_seg_id: np.ndarray    # int32  [N_aud]
    domain_id: int
    mod_group: int
    vision_blobs: list[tuple[int, int, bytes]] | None = None


def _encode_jpeg_q95(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _patches_to_padded_rgb(patches: np.ndarray, h_pad: int, w_pad: int) -> np.ndarray:
    gh, gw = int(h_pad) // 16, int(w_pad) // 16
    return (
        patches.reshape(gh, gw, 3, 16, 16)
        .transpose(0, 3, 1, 4, 2)
        .reshape(int(h_pad), int(w_pad), 3)
    )


def _finalize_mm_doc(
    tok_list: list[int],
    mod_list: list[int],
    fid_list: list[int],
    t_list: list[float],
    h_list: list[int],
    w_list: list[int],
    vis_parts: list[np.ndarray],
    aud_parts: list[np.ndarray],
    seg_parts: list[np.ndarray],
    *,
    domain_id: int,
    mod_group: int,
    end_target: int = EOS_ID,
    vision_blobs: list[tuple[int, int, bytes]] | None = None,
) -> EncodedMMDoc:
    """将各模态拼接好的序列统一生成因果偏移 targets（非文本/占位下一跳置 -100）。"""
    n = len(tok_list)
    tokens = np.asarray(tok_list, dtype=np.uint16)
    mod = np.asarray(mod_list, dtype=np.uint8)
    frame_id = np.asarray(fid_list, dtype=np.int32)
    t_phys = np.asarray(t_list, dtype=np.float32)
    h_pos = np.asarray(h_list, dtype=np.int32)
    w_pos = np.asarray(w_list, dtype=np.int32)

    targets = np.empty(n, dtype=np.int32)
    if n > 1:
        targets[:-1] = tokens[1:].astype(np.int32)
    targets[-1] = int(end_target)

    # 所有多模态输入位置（mod != 0）以及下一位置是占位符的边界位置均屏蔽损失
    targets[mod != MODALITY_TEXT] = IGNORE_INDEX
    if n > 1:
        next_is_mm = mod[1:] != MODALITY_TEXT
        targets[:-1][next_is_mm] = IGNORE_INDEX

    if vision_blobs is not None:
        vision_patches = np.zeros((0, 3, 16, 16), dtype=np.uint8)
        n_vis_expected = sum(int(np_b) for _, np_b, _ in vision_blobs)
    else:
        vision_patches = (
            np.concatenate(vis_parts, axis=0)
            if vis_parts
            else np.zeros((0, 3, 16, 16), dtype=np.uint8)
        )
        n_vis_expected = len(vision_patches)

    audio_mels = (
        np.concatenate(aud_parts, axis=0)
        if aud_parts
        else np.zeros((0, AUDIO_N_MELS, AUDIO_FRAMES_PER_TOK), dtype=np.float16)
    )
    audio_seg_id = (
        np.concatenate(seg_parts, axis=0)
        if seg_parts
        else np.zeros((0,), dtype=np.int32)
    )

    if np.count_nonzero(mod == MODALITY_VISION) != n_vis_expected:
        raise AssertionError("内部错误：视觉 token 数与视觉载荷长度不一致")
    if np.count_nonzero(mod == MODALITY_AUDIO) != len(audio_mels):
        raise AssertionError("内部错误：音频 token 数与 audio_mels 长度不一致")

    return EncodedMMDoc(
        tokens=tokens,
        targets=targets,
        frame_id=frame_id,
        modality_id=mod,
        t_phys=t_phys,
        h_pos=h_pos,
        w_pos=w_pos,
        vision_patches=vision_patches,
        audio_mels=audio_mels,
        audio_seg_id=audio_seg_id,
        domain_id=int(domain_id),
        mod_group=int(mod_group),
        vision_blobs=vision_blobs,
    )


def _append_text_tokens(
    tok_ids: list[int],
    cur_t_phys: float,
    tok_list: list[int],
    mod_list: list[int],
    fid_list: list[int],
    t_list: list[float],
    h_list: list[int],
    w_list: list[int],
) -> None:
    for tid in tok_ids:
        tok_list.append(int(tid))
        mod_list.append(MODALITY_TEXT)
        fid_list.append(NON_FRAME_ID)
        t_list.append(cur_t_phys)
        h_list.append(0)
        w_list.append(0)


def _append_ctrl_token(
    tid: int,
    cur_t_phys: float,
    tok_list: list[int],
    mod_list: list[int],
    fid_list: list[int],
    t_list: list[float],
    h_list: list[int],
    w_list: list[int],
) -> None:
    tok_list.append(int(tid))
    mod_list.append(MODALITY_TEXT)
    fid_list.append(NON_FRAME_ID)
    t_list.append(cur_t_phys)
    h_list.append(0)
    w_list.append(0)


def _encode_pure_text_doc(
    ids: list[int],
    *,
    bos_id: int,
    domain_id: int,
    end_target: int,
) -> EncodedMMDoc:
    tok_list = [bos_id] + [int(t) for t in ids]
    n = len(tok_list)
    zeros_i = [0] * n
    fids = [NON_FRAME_ID] * n
    zeros_f = [0.0] * n
    zeros_m = [MODALITY_TEXT] * n
    return _finalize_mm_doc(
        tok_list,
        zeros_m,
        fids,
        zeros_f,
        zeros_i,
        zeros_i,
        [],
        [],
        [],
        domain_id=domain_id,
        mod_group=MOD_GROUP_TEXT,
        end_target=end_target,
    )


def _encode_vision_ocr_sample(
    sample: dict[str, Any],
    tok,
    *,
    domain_id: int,
    max_pixels: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
    encode_vision_blobs: bool = False,
) -> EncodedMMDoc | None:
    images = sample.get("images") or []
    texts = sample.get("texts") or []
    if not images or not texts:
        filter_counts["empty_vision_sample"] = filter_counts.get("empty_vision_sample", 0) + 1
        return None

    qa_parts: list[str] = []
    for turn in texts:
        if not isinstance(turn, dict):
            continue
        u = str(turn.get("user") or "").strip()
        a = str(turn.get("assistant") or "").strip()
        if u and a:
            qa_parts.append(f"User: {u}\nAssistant: {a}")
        elif a:
            qa_parts.append(a)
    qa_text = "\n".join(qa_parts).strip()
    if not qa_text:
        filter_counts["empty_vision_qa"] = filter_counts.get("empty_vision_qa", 0) + 1
        return None

    qa_ids = [t for t in tok.encode(qa_text) if t != bos_id]
    if not qa_ids:
        return None

    # 限制每图最大像素以保障图像+QA 能完整装入 max_chunk_tokens
    n_imgs = min(len(images), 4)
    min_qa_budget = min(len(qa_ids), max(64, max_chunk_tokens // 6))
    per_img_patch_budget = max(16, (max_chunk_tokens - 1 - min_qa_budget - 4 * n_imgs) // n_imgs)
    eff_max_pixels = min(int(max_pixels), per_img_patch_budget * 224)

    tok_list: list[int] = [bos_id]
    mod_list: list[int] = [MODALITY_TEXT]
    fid_list: list[int] = [NON_FRAME_ID]
    t_list: list[float] = [0.0]
    h_list: list[int] = [0]
    w_list: list[int] = [0]
    vis_parts: list[np.ndarray] = []
    vision_blobs: list[tuple[int, int, bytes]] | None = [] if encode_vision_blobs else None

    cur_t = 0.0
    fid_counter = 0
    for idx_img in range(n_imgs):
        im_entry = images[idx_img]
        raw_bytes = im_entry.get("bytes") if isinstance(im_entry, dict) else None
        if not raw_bytes:
            continue
        try:
            patches, h_pos, w_pos, (h_pad, w_pad) = preprocess_image(raw_bytes, max_pixels=eff_max_pixels)
        except Exception:
            filter_counts["corrupt_image"] = filter_counts.get("corrupt_image", 0) + 1
            continue
        if len(patches) == 0:
            continue
        if len(tok_list) + 4 + len(patches) + 32 > max_chunk_tokens:
            # 若超限且已有图片，停止追加更多图片
            if vis_parts or (vision_blobs is not None and len(vision_blobs) > 0):
                break
            # 单图仍略超（因 padding 对齐取整），微缩重试一次
            patches, h_pos, w_pos, (h_pad, w_pad) = preprocess_image(
                raw_bytes, max_pixels=max(256, int(eff_max_pixels * 0.7))
            )
            if len(tok_list) + 4 + len(patches) + 16 > max_chunk_tokens:
                filter_counts["oversize_image"] = filter_counts.get("oversize_image", 0) + 1
                return None

        cur_t = float(idx_img)
        fid = fid_counter
        fid_counter += 1
        _append_ctrl_token(IM_START_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)
        _append_ctrl_token(FRAME_S_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)
        n_p = len(patches)
        tok_list.extend([VIS_PLACEHOLDER_ID] * n_p)
        mod_list.extend([MODALITY_VISION] * n_p)
        fid_list.extend([fid] * n_p)
        t_list.extend([cur_t] * n_p)
        h_list.extend(h_pos.tolist())
        w_list.extend(w_pos.tolist())
        if vision_blobs is not None:
            rgb_pad = _patches_to_padded_rgb(patches, h_pad, w_pad)
            vision_blobs.append((VISION_CODEC_JPEG, int(n_p), _encode_jpeg_q95(rgb_pad)))
        else:
            vis_parts.append(patches)
        _append_ctrl_token(FRAME_E_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)
        _append_ctrl_token(IM_END_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    if (vision_blobs is not None and not vision_blobs) or (vision_blobs is None and not vis_parts):
        return None

    rem_qa = max_chunk_tokens - len(tok_list)
    if rem_qa <= 0:
        return None
    truncated = len(qa_ids) > rem_qa
    _append_text_tokens(
        qa_ids[:rem_qa], cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list
    )

    return _finalize_mm_doc(
        tok_list,
        mod_list,
        fid_list,
        t_list,
        h_list,
        w_list,
        vis_parts,
        [],
        [],
        domain_id=domain_id,
        mod_group=MOD_GROUP_VISION,
        end_target=IGNORE_INDEX if truncated else EOS_ID,
        vision_blobs=vision_blobs,
    )


def _parse_hhmmss(ts: str) -> float:
    parts = ts.strip().split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        return float(parts[0])
    except Exception:
        return 0.0


def _encode_video_sample(
    mp4_bytes: bytes,
    meta: dict[str, Any],
    tok,
    *,
    domain_id: int,
    start_s: float,
    clip_seconds: float,
    max_video_pixels: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
    encode_vision_blobs: bool = False,
) -> EncodedMMDoc | None:
    try:
        frames_rgb, timestamps_s, wav = decode_video_clip_from_mp4_bytes(
            mp4_bytes,
            start_s=start_s,
            clip_seconds=clip_seconds,
            max_fps=8.0,
            max_frame_pixels=max_video_pixels,
        )
    except Exception:
        filter_counts["corrupt_video"] = filter_counts.get("corrupt_video", 0) + 1
        return None

    events = extract_video_event_patches(frames_rgb, timestamps_s)
    if not events:
        filter_counts["empty_video"] = filter_counts.get("empty_video", 0) + 1
        return None

    aud_mels_all = compute_log_mel_80(wav) if wav.size > 0 else np.zeros((0, AUDIO_N_MELS, AUDIO_FRAMES_PER_TOK), dtype=np.float16)

    # 组织时间区间匹配的文本（timecoded TTS + Q&A + description）
    text_parts: list[str] = []
    cm = meta.get("content_metadata") if isinstance(meta.get("content_metadata"), dict) else {}
    tts = meta.get("timecoded_text_to_speech") or []
    clip_end = start_s + clip_seconds
    tts_lines = []
    for item in tts:
        if not isinstance(item, dict):
            continue
        ts0 = _parse_hhmmss(str(item.get("start") or "0"))
        ts1 = _parse_hhmmss(str(item.get("end") or "0"))
        if ts1 >= start_s and ts0 <= clip_end:
            txt = str(item.get("text") or "").strip()
            if txt:
                tts_lines.append(txt)
    if tts_lines:
        text_parts.append("Speech: " + " ".join(tts_lines))

    desc = str(cm.get("description") or "").strip()
    if desc:
        text_parts.append("Summary: " + desc)
    for qa in (cm.get("qAndA") or [])[:3]:
        if isinstance(qa, dict):
            q = str(qa.get("question") or "").strip()
            a = str(qa.get("answer") or "").strip()
            if q and a:
                text_parts.append(f"Question: {q}\nAnswer: {a}")
    full_text = "\n".join(text_parts).strip()
    text_ids = [t for t in tok.encode(full_text) if t != bos_id] if full_text else []

    # 预留足够文本槽位，剩余预算按 80ms 时间轴交错写入帧事件与音频块
    reserve_text = min(len(text_ids), max(64, max_chunk_tokens // 5))
    mm_budget = max_chunk_tokens - reserve_text - 3  # BOS + <vid_s> + <vid_e>

    tok_list: list[int] = [bos_id]
    mod_list: list[int] = [MODALITY_TEXT]
    fid_list: list[int] = [NON_FRAME_ID]
    t_list: list[float] = [0.0]
    h_list: list[int] = [0]
    w_list: list[int] = [0]
    _append_ctrl_token(VID_S_ID, 0.0, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    vis_parts: list[np.ndarray] = []
    aud_parts: list[np.ndarray] = []
    seg_parts: list[np.ndarray] = []

    aud_cursor = 0
    seg_idx = 0
    cur_t = 0.0
    fid_counter = 0

    def _emit_audio_until(t_limit: float) -> None:
        nonlocal aud_cursor, seg_idx, cur_t
        if aud_cursor >= len(aud_mels_all):
            return
        target_end = min(len(aud_mels_all), int(math.floor((t_limit + 1e-6) / 0.08)))
        if target_end <= aud_cursor:
            return
        # 保留 >= 4 帧（320ms）块长再切段，避免超短 1 帧音频碎片
        avail_space = mm_budget - (len(tok_list) - 2)
        if avail_space < 6:
            return
        cnt = min(target_end - aud_cursor, avail_space - 2)
        if cnt < 1:
            return
        t_start = aud_cursor * 0.08
        _append_ctrl_token(AUDIO_S_ID, t_start, tok_list, mod_list, fid_list, t_list, h_list, w_list)
        tok_list.extend([AUD_PLACEHOLDER_ID] * cnt)
        mod_list.extend([MODALITY_AUDIO] * cnt)
        fid_list.extend([NON_FRAME_ID] * cnt)
        ts_aud = [float((aud_cursor + k) * 0.08) for k in range(cnt)]
        t_list.extend(ts_aud)
        h_list.extend([0] * cnt)
        w_list.extend([0] * cnt)
        aud_parts.append(aud_mels_all[aud_cursor : aud_cursor + cnt])
        seg_parts.append(np.full((cnt,), seg_idx, dtype=np.int32))
        seg_idx += 1
        cur_t = ts_aud[-1]
        aud_cursor += cnt
        _append_ctrl_token(AUDIO_E_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    for ev in events:
        t_ev = float(ev["t_phys"])
        # 按 >= 1.0s 节拍同步注入前置音频段
        if (t_ev - aud_cursor * 0.08) >= 1.0:
            _emit_audio_until(t_ev)

        patches = ev["patches"]
        n_p = len(patches)
        if (len(tok_list) - 2) + 2 + n_p > mm_budget:
            if vis_parts:
                break
            # 若首帧本身超出 mm_budget，裁剪 text 预留保住首帧关键帧
            if 2 + n_p + 16 < max_chunk_tokens - 2:
                mm_budget = max_chunk_tokens - 20
            else:
                filter_counts["oversize_video_frame"] = filter_counts.get("oversize_video_frame", 0) + 1
                return None

        cur_fid = fid_counter
        fid_counter += 1
        cur_t = t_ev
        _append_ctrl_token(FRAME_S_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)
        tok_list.extend([VIS_PLACEHOLDER_ID] * n_p)
        mod_list.extend([MODALITY_VISION] * n_p)
        fid_list.extend([cur_fid] * n_p)
        t_list.extend([cur_t] * n_p)
        h_list.extend(ev["h_pos"].tolist())
        w_list.extend(ev["w_pos"].tolist())
        vis_parts.append(patches)
        _append_ctrl_token(FRAME_E_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    # 补充尾段音频
    _emit_audio_until(cur_t + 0.8)
    _append_ctrl_token(VID_E_ID, cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    if not vis_parts:
        return None

    rem_txt = max_chunk_tokens - len(tok_list)
    truncated = False
    if rem_txt > 0 and text_ids:
        truncated = len(text_ids) > rem_txt
        _append_text_tokens(
            text_ids[:rem_txt], cur_t, tok_list, mod_list, fid_list, t_list, h_list, w_list
        )

    vision_blobs: list[tuple[int, int, bytes]] | None = None
    if encode_vision_blobs:
        vis_all = np.ascontiguousarray(np.concatenate(vis_parts, axis=0), dtype=np.uint8)
        comp = zlib.compress(vis_all.tobytes(), level=1)
        vision_blobs = [(VISION_CODEC_ZLIB_U8, int(len(vis_all)), comp)]
        vis_parts_out: list[np.ndarray] = []
    else:
        vis_parts_out = vis_parts

    return _finalize_mm_doc(
        tok_list,
        mod_list,
        fid_list,
        t_list,
        h_list,
        w_list,
        vis_parts_out,
        aud_parts,
        seg_parts,
        domain_id=domain_id,
        mod_group=MOD_GROUP_VISION,
        end_target=IGNORE_INDEX if truncated else EOS_ID,
        vision_blobs=vision_blobs,
    )


def _encode_audio_sample(
    mp3_bytes: bytes,
    meta: dict[str, Any],
    tok,
    *,
    domain_id: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
) -> EncodedMMDoc | None:
    text = str(meta.get("text") or "").strip()
    if not text:
        filter_counts["empty_audio_text"] = filter_counts.get("empty_audio_text", 0) + 1
        return None

    text_ids = [t for t in tok.encode(text) if t != bos_id]
    if not text_ids:
        return None

    max_aud_tokens = max(8, max_chunk_tokens - min(len(text_ids), max_chunk_tokens // 2) - 4)
    max_aud_s = min(DEFAULT_MAX_AUDIO_SECONDS, max_aud_tokens * 0.08)
    try:
        wav = decode_audio_bytes_to_16k_mono(mp3_bytes, max_seconds=max_aud_s)
    except Exception:
        filter_counts["corrupt_audio"] = filter_counts.get("corrupt_audio", 0) + 1
        return None

    mels = compute_log_mel_80(wav)
    if len(mels) == 0:
        filter_counts["empty_audio_wav"] = filter_counts.get("empty_audio_wav", 0) + 1
        return None
    if len(mels) > max_aud_tokens:
        mels = mels[:max_aud_tokens]

    n_aud = len(mels)
    tok_list: list[int] = [bos_id]
    mod_list: list[int] = [MODALITY_TEXT]
    fid_list: list[int] = [NON_FRAME_ID]
    t_list: list[float] = [0.0]
    h_list: list[int] = [0]
    w_list: list[int] = [0]

    _append_ctrl_token(AUDIO_S_ID, 0.0, tok_list, mod_list, fid_list, t_list, h_list, w_list)
    tok_list.extend([AUD_PLACEHOLDER_ID] * n_aud)
    mod_list.extend([MODALITY_AUDIO] * n_aud)
    fid_list.extend([NON_FRAME_ID] * n_aud)
    ts_aud = [float(i * 0.08) for i in range(n_aud)]
    t_list.extend(ts_aud)
    h_list.extend([0] * n_aud)
    w_list.extend([0] * n_aud)
    last_t = ts_aud[-1]
    _append_ctrl_token(AUDIO_E_ID, last_t, tok_list, mod_list, fid_list, t_list, h_list, w_list)

    rem_txt = max_chunk_tokens - len(tok_list)
    if rem_txt <= 0:
        return None
    truncated = len(text_ids) > rem_txt
    _append_text_tokens(
        text_ids[:rem_txt], last_t, tok_list, mod_list, fid_list, t_list, h_list, w_list
    )

    seg_id = np.zeros((n_aud,), dtype=np.int32)
    return _finalize_mm_doc(
        tok_list,
        mod_list,
        fid_list,
        t_list,
        h_list,
        w_list,
        [],
        [mels],
        [seg_id],
        domain_id=domain_id,
        mod_group=MOD_GROUP_AUDIO,
        end_target=IGNORE_INDEX if truncated else EOS_ID,
    )


# ---------------------------------------------------------------------------
# 5. 多模态 20 桶扫描与分片迭代器
# ---------------------------------------------------------------------------

def _parquet_has_columns(path: Path, required_cols: tuple[str, ...]) -> bool:
    import pyarrow.parquet as pq

    try:
        names = set(pq.read_schema(path).names)
    except Exception:
        return False
    return all(col in names for col in required_cols)


def prefilter_mm_bucket_files(
    raw_root: Path,
    domain_spec: dict[str, dict[str, object]] | None = None,
    max_workers: int = 8,
) -> tuple[dict[str, list[str]], list[str]]:
    """扫描 20 桶语料文件，文本 16 桶复用 prepare_50m_mix Schema 预检，视听桶做列/格式预检。"""
    if domain_spec is None:
        domain_spec = MM_DOMAIN_SPEC
    raw_root = Path(raw_root)

    text_doms = set(_text_domain_names(domain_spec))
    text_spec = {
        d: spec for d, spec in domain_spec.items() if d in text_doms
    }
    bucket_files, skipped = (
        pm.prefilter_bucket_files(raw_root, domain_spec=text_spec, max_workers=max_workers)
        if text_spec
        else ({}, [])
    )

    for dom in ("vision", "audio"):
        if dom not in domain_spec:
            continue
        buckets = dict(domain_spec[dom]["buckets"])  # type: ignore[arg-type]
        for b in buckets:
            b_dir = raw_root / b
            if not b_dir.is_dir():
                bucket_files[b] = []
                continue
            if b.startswith("audio"):
                tars = sorted(str(p) for p in b_dir.rglob("*.tar") if p.is_file())
                bucket_files[b] = tars
            else:
                pqs = sorted(p for p in b_dir.rglob("*.parquet") if p.is_file())
                req_cols = ("images", "texts") if b == "vision_finevision_ocr" else ("mp4", "json")
                kept: list[str] = []
                for p in pqs:
                    if _parquet_has_columns(p, req_cols):
                        kept.append(str(p))
                    else:
                        try:
                            rel = p.relative_to(raw_root).as_posix()
                        except ValueError:
                            rel = p.as_posix()
                        skipped.append(rel)
                bucket_files[b] = kept

    skipped.sort()
    return bucket_files, skipped


def _shard_assign_files(
    files: list[str], shard_id: int, num_shards: int
) -> tuple[list[str], int, int]:
    """将桶内文件无重叠分配给 shard_id；若文件数少于分片数则通过 (mod, rem) 行级切分。"""
    if not files:
        return [], 1, 0
    if len(files) >= num_shards:
        assigned = [files[i] for i in range(shard_id, len(files), num_shards)]
        step = max(1, len(assigned) // 7)
        ordered: list[str] = []
        used: set[int] = set()
        for start in range(step):
            for idx in range(start, len(assigned), step):
                if idx not in used:
                    used.add(idx)
                    ordered.append(assigned[idx])
        return ordered, 1, 0
    ordered = [files[shard_id % len(files)]]
    peers = [s for s in range(num_shards) if (s % len(files)) == (shard_id % len(files))]
    mod = max(1, len(peers))
    rem = peers.index(shard_id) if shard_id in peers else 0
    return ordered, mod, rem


def _iter_vision_ocr_docs(
    files: list[str],
    shard_id: int,
    num_shards: int,
    tok,
    *,
    domain_id: int,
    max_pixels: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
    encode_vision_blobs: bool = False,
) -> Iterator[EncodedMMDoc]:
    import pyarrow.parquet as pq

    ordered, mod, rem = _shard_assign_files(files, shard_id, num_shards)
    row_idx = 0
    for fp in ordered:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=16, columns=["images", "texts"]):
            d = batch.to_pydict()
            for imgs, txts in zip(d["images"], d["texts"]):
                cur_idx = row_idx
                row_idx += 1
                if mod > 1 and (cur_idx % mod) != rem:
                    continue
                doc = _encode_vision_ocr_sample(
                    {"images": imgs, "texts": txts},
                    tok,
                    domain_id=domain_id,
                    max_pixels=max_pixels,
                    max_chunk_tokens=max_chunk_tokens,
                    bos_id=bos_id,
                    filter_counts=filter_counts,
                    encode_vision_blobs=encode_vision_blobs,
                )
                if doc is not None:
                    yield doc


def _iter_video_docs(
    files: list[str],
    shard_id: int,
    num_shards: int,
    tok,
    *,
    domain_id: int,
    max_video_pixels: int,
    clip_seconds: float,
    max_clips_per_video: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
    encode_vision_blobs: bool = False,
) -> Iterator[EncodedMMDoc]:
    import pyarrow.parquet as pq

    ordered, mod, rem = _shard_assign_files(files, shard_id, num_shards)
    row_idx = 0
    for fp in ordered:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=1, columns=["mp4", "json"]):
            d = batch.to_pydict()
            mp4_bytes = d["mp4"][0]
            meta = d["json"][0]
            cur_idx = row_idx
            row_idx += 1
            if mod > 1 and (cur_idx % mod) != rem:
                continue
            if not isinstance(mp4_bytes, (bytes, bytearray, memoryview)):
                continue
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            if not isinstance(meta, dict):
                meta = {}
            dur = float(meta.get("duration_seconds") or clip_seconds)
            n_clips = 1 if dur <= clip_seconds * 1.5 else min(max_clips_per_video, max(1, int(dur // clip_seconds)))
            for c_idx in range(n_clips):
                if n_clips == 1:
                    t0 = 0.0
                else:
                    t0 = float(c_idx) * max(clip_seconds, (dur - clip_seconds) / max(1, n_clips - 1))
                doc = _encode_video_sample(
                    bytes(mp4_bytes),
                    meta,
                    tok,
                    domain_id=domain_id,
                    start_s=t0,
                    clip_seconds=clip_seconds,
                    max_video_pixels=max_video_pixels,
                    max_chunk_tokens=max_chunk_tokens,
                    bos_id=bos_id,
                    filter_counts=filter_counts,
                    encode_vision_blobs=encode_vision_blobs,
                )
                if doc is not None:
                    yield doc


def _iter_audio_tar_docs(
    files: list[str],
    shard_id: int,
    num_shards: int,
    tok,
    *,
    domain_id: int,
    max_chunk_tokens: int,
    bos_id: int,
    filter_counts: dict[str, int],
) -> Iterator[EncodedMMDoc]:
    ordered, mod, rem = _shard_assign_files(files, shard_id, num_shards)
    pair_idx = 0
    for fp in ordered:
        pending: dict[str, dict[str, bytes]] = {}
        with tarfile.open(fp, "r|") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                if "." not in name:
                    continue
                stem, ext = name.rsplit(".", 1)
                ext_low = ext.lower()
                if ext_low not in ("json", "mp3"):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                payload = fh.read()
                entry = pending.setdefault(stem, {})
                entry[ext_low] = payload
                if "json" in entry and "mp3" in entry:
                    bundle = pending.pop(stem)
                    cur_idx = pair_idx
                    pair_idx += 1
                    if mod > 1 and (cur_idx % mod) != rem:
                        continue
                    try:
                        meta = json.loads(bundle["json"].decode("utf-8", errors="replace"))
                    except Exception:
                        filter_counts["corrupt_audio_json"] = filter_counts.get("corrupt_audio_json", 0) + 1
                        continue
                    doc = _encode_audio_sample(
                        bundle["mp3"],
                        meta if isinstance(meta, dict) else {},
                        tok,
                        domain_id=domain_id,
                        max_chunk_tokens=max_chunk_tokens,
                        bos_id=bos_id,
                        filter_counts=filter_counts,
                    )
                    if doc is not None:
                        yield doc


# ---------------------------------------------------------------------------
# 6. 顺序二进制分片写入器与单分片构建逻辑
# ---------------------------------------------------------------------------

class _ShardBinWriter:
    """将 EncodedMMDoc 流顺序刷入二进制文件，内存占用 O(flush_threshold)（支持 v1 / v2）。"""

    def __init__(
        self,
        tmp_dir: Path,
        flush_tokens: int = 65_536,
        *,
        format_version: int = MM_FORMAT_VERSION,
        mod_group: int | None = None,
    ) -> None:
        self.dir = tmp_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.flush_tokens = int(flush_tokens)
        self.format_version = int(format_version)
        self.mod_group = mod_group

        self._f_tok = open(self.dir / "tokens.bin", "wb")
        self._f_didx = open(self.dir / "doc_index.bin", "wb")

        self._f_tgt = None
        self._f_doc = None
        self._f_fid = None
        self._f_mod = None
        self._f_tp = None
        self._f_hp = None
        self._f_wp = None
        self._f_vis = None
        self._f_vblob = None
        self._f_vidx = None
        self._f_aud = None
        self._f_seg = None

        if self.format_version == MM_FORMAT_VERSION_V1:
            self._f_tgt = open(self.dir / "targets.bin", "wb")
            self._f_doc = open(self.dir / "doc_id.bin", "wb")
            self._f_fid = open(self.dir / "frame_id.bin", "wb")
            self._f_mod = open(self.dir / "modality_id.bin", "wb")
            self._f_tp = open(self.dir / "t_phys.bin", "wb")
            self._f_hp = open(self.dir / "h_pos.bin", "wb")
            self._f_wp = open(self.dir / "w_pos.bin", "wb")
            self._f_vis = open(self.dir / "vision_patches.bin", "wb")
            self._f_aud = open(self.dir / "audio_mels.bin", "wb")
            self._f_seg = open(self.dir / "audio_seg_id.bin", "wb")
        elif self.mod_group == MOD_GROUP_VISION:
            self._f_fid = open(self.dir / "frame_id.bin", "wb")
            self._f_mod = open(self.dir / "modality_id.bin", "wb")
            self._f_tp = open(self.dir / "t_phys.bin", "wb")
            self._f_hp = open(self.dir / "h_pos.bin", "wb")
            self._f_wp = open(self.dir / "w_pos.bin", "wb")
            self._f_vblob = open(self.dir / "vision_blob.bin", "wb")
            self._f_vidx = open(self.dir / "vision_index.bin", "wb")
        elif self.mod_group == MOD_GROUP_AUDIO:
            self._f_mod = open(self.dir / "modality_id.bin", "wb")
            self._f_tp = open(self.dir / "t_phys.bin", "wb")
            self._f_aud = open(self.dir / "audio_mels.bin", "wb")
            self._f_seg = open(self.dir / "audio_seg_id.bin", "wb")
        elif self.mod_group != MOD_GROUP_TEXT:
            raise ValueError(f"v2 写入器不支持的 mod_group={self.mod_group!r}")

        self._tok_buf: list[np.ndarray] = []
        self._tgt_buf: list[np.ndarray] = []
        self._doc_buf: list[np.ndarray] = []
        self._fid_buf: list[np.ndarray] = []
        self._mod_buf: list[np.ndarray] = []
        self._tp_buf: list[np.ndarray] = []
        self._hp_buf: list[np.ndarray] = []
        self._wp_buf: list[np.ndarray] = []
        self._vis_buf: list[np.ndarray] = []
        self._vblob_buf: list[bytes] = []
        self._vidx_buf: list[tuple] = []
        self._aud_buf: list[np.ndarray] = []
        self._seg_buf: list[np.ndarray] = []
        self._didx_buf: list[tuple] = []
        self._buf_tokens = 0

        self.total_tokens = 0
        self.total_docs = 0
        self.total_vis = 0
        self.total_vis_blobs = 0
        self.total_vis_blob_bytes = 0
        self.total_aud = 0
        self.mod_tokens = [0, 0, 0]

    def write_doc(self, doc: EncodedMMDoc) -> int:
        n = int(len(doc.tokens))
        na = int(len(doc.audio_mels))
        did = self.total_docs
        end_flag = 1 if (len(doc.targets) > 0 and int(doc.targets[-1]) == IGNORE_INDEX) else 0

        if self.format_version == MM_FORMAT_VERSION_V1:
            nv = int(len(doc.vision_patches))
            self._tok_buf.append(doc.tokens)
            self._tgt_buf.append(doc.targets)
            self._doc_buf.append(np.full(n, did, dtype=np.int32))
            self._fid_buf.append(doc.frame_id)
            self._mod_buf.append(doc.modality_id)
            self._tp_buf.append(doc.t_phys)
            self._hp_buf.append(doc.h_pos)
            self._wp_buf.append(doc.w_pos)
            if nv > 0:
                self._vis_buf.append(doc.vision_patches)
            if na > 0:
                self._aud_buf.append(doc.audio_mels)
                self._seg_buf.append(doc.audio_seg_id)
            pad_val = 0
        else:
            pad_val = end_flag
            self._tok_buf.append(doc.tokens)
            if self.mod_group == MOD_GROUP_TEXT:
                nv = 0
            elif self.mod_group == MOD_GROUP_VISION:
                blobs = doc.vision_blobs or []
                nv = sum(int(np_b) for _, np_b, _ in blobs)
                self._fid_buf.append(doc.frame_id)
                self._mod_buf.append(doc.modality_id)
                self._tp_buf.append(doc.t_phys)
                self._hp_buf.append(doc.h_pos)
                self._wp_buf.append(doc.w_pos)
                local_p = 0
                for codec, n_p, payload in blobs:
                    off = self.total_vis_blob_bytes
                    blen = len(payload)
                    self._vblob_buf.append(payload)
                    self._vidx_buf.append((
                        off,
                        blen,
                        int(n_p),
                        self.total_vis + local_p,
                        int(codec),
                        (0, 0, 0, 0, 0, 0, 0),
                    ))
                    self.total_vis_blob_bytes += blen
                    self.total_vis_blobs += 1
                    local_p += int(n_p)
                if na > 0:
                    if self._f_aud is None:
                        self._f_aud = open(self.dir / "audio_mels.bin", "wb")
                        self._f_seg = open(self.dir / "audio_seg_id.bin", "wb")
                    self._aud_buf.append(quantize_audio_mels_u8(doc.audio_mels))
                    self._seg_buf.append(doc.audio_seg_id)
            else:
                # MOD_GROUP_AUDIO
                nv = 0
                self._mod_buf.append(doc.modality_id)
                self._tp_buf.append(doc.t_phys)
                if na > 0:
                    self._aud_buf.append(quantize_audio_mels_u8(doc.audio_mels))
                    self._seg_buf.append(doc.audio_seg_id)

        self._didx_buf.append((
            self.total_tokens,
            n,
            self.total_vis,
            nv,
            self.total_aud,
            na,
            doc.domain_id,
            doc.mod_group,
            pad_val,
        ))

        self.total_tokens += n
        self.total_docs += 1
        self.total_vis += nv
        self.total_aud += na
        self.mod_tokens[MODALITY_VISION] += nv
        self.mod_tokens[MODALITY_AUDIO] += na
        self.mod_tokens[MODALITY_TEXT] += (n - nv - na)
        self._buf_tokens += n

        if self._buf_tokens >= self.flush_tokens:
            self.flush()
        return n

    def flush(self) -> None:
        if self._buf_tokens == 0 and not self._didx_buf:
            return
        if self._tok_buf:
            self._f_tok.write(np.concatenate(self._tok_buf).tobytes())
        if self._f_tgt is not None and self._tgt_buf:
            self._f_tgt.write(np.concatenate(self._tgt_buf).tobytes())
        if self._f_doc is not None and self._doc_buf:
            self._f_doc.write(np.concatenate(self._doc_buf).tobytes())
        if self._f_fid is not None and self._fid_buf:
            self._f_fid.write(np.concatenate(self._fid_buf).tobytes())
        if self._f_mod is not None and self._mod_buf:
            self._f_mod.write(np.concatenate(self._mod_buf).tobytes())
        if self._f_tp is not None and self._tp_buf:
            self._f_tp.write(np.concatenate(self._tp_buf).tobytes())
        if self._f_hp is not None and self._hp_buf:
            self._f_hp.write(np.concatenate(self._hp_buf).tobytes())
        if self._f_wp is not None and self._wp_buf:
            self._f_wp.write(np.concatenate(self._wp_buf).tobytes())
        if self._f_vis is not None and self._vis_buf:
            self._f_vis.write(np.concatenate(self._vis_buf, axis=0).tobytes())
        if self._f_vblob is not None and self._vblob_buf:
            self._f_vblob.write(b"".join(self._vblob_buf))
        if self._f_vidx is not None and self._vidx_buf:
            self._f_vidx.write(np.array(self._vidx_buf, dtype=VISION_INDEX_DTYPE).tobytes())
        if self._f_aud is not None and self._aud_buf:
            self._f_aud.write(np.concatenate(self._aud_buf, axis=0).tobytes())
        if self._f_seg is not None and self._seg_buf:
            self._f_seg.write(np.concatenate(self._seg_buf).tobytes())
        if self._didx_buf:
            self._f_didx.write(np.array(self._didx_buf, dtype=DOC_INDEX_DTYPE).tobytes())

        self._tok_buf.clear()
        self._tgt_buf.clear()
        self._doc_buf.clear()
        self._fid_buf.clear()
        self._mod_buf.clear()
        self._tp_buf.clear()
        self._hp_buf.clear()
        self._wp_buf.clear()
        self._vis_buf.clear()
        self._vblob_buf.clear()
        self._vidx_buf.clear()
        self._aud_buf.clear()
        self._seg_buf.clear()
        self._didx_buf.clear()
        self._buf_tokens = 0

    def close(self) -> None:
        try:
            self.flush()
        finally:
            for fh in (
                self._f_tok, self._f_tgt, self._f_doc, self._f_fid,
                self._f_mod, self._f_tp, self._f_hp, self._f_wp,
                self._f_vis, self._f_vblob, self._f_vidx,
                self._f_aud, self._f_seg, self._f_didx,
            ):
                if fh is not None:
                    fh.close()


def _shard_file_manifest(shard_name: str, n: int, nv: int, na: int, nd: int) -> dict[str, Any]:
    return {
        "tokens": {"path": f"{shard_name}/tokens.bin", "dtype": "uint16", "shape": [n]},
        "targets": {"path": f"{shard_name}/targets.bin", "dtype": "int32", "shape": [n]},
        "doc_id": {"path": f"{shard_name}/doc_id.bin", "dtype": "int32", "shape": [n]},
        "frame_id": {"path": f"{shard_name}/frame_id.bin", "dtype": "int32", "shape": [n]},
        "modality_id": {"path": f"{shard_name}/modality_id.bin", "dtype": "uint8", "shape": [n]},
        "t_phys": {"path": f"{shard_name}/t_phys.bin", "dtype": "float32", "shape": [n]},
        "h_pos": {"path": f"{shard_name}/h_pos.bin", "dtype": "int32", "shape": [n]},
        "w_pos": {"path": f"{shard_name}/w_pos.bin", "dtype": "int32", "shape": [n]},
        "vision_patches": {"path": f"{shard_name}/vision_patches.bin", "dtype": "uint8", "shape": [nv, 3, 16, 16]},
        "audio_mels": {"path": f"{shard_name}/audio_mels.bin", "dtype": "float16", "shape": [na, 80, 8]},
        "audio_seg_id": {"path": f"{shard_name}/audio_seg_id.bin", "dtype": "int32", "shape": [na]},
        "doc_index": {"path": f"{shard_name}/doc_index.bin", "dtype": "structured", "num_docs": nd},
    }


def _shard_file_manifest_v2(
    shard_name: str,
    mod_group: int,
    n: int,
    nv: int,
    na: int,
    nd: int,
    n_blobs: int,
    blob_bytes: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "tokens": {"path": f"{shard_name}/tokens.bin", "dtype": "uint16", "shape": [n]},
        "doc_index": {"path": f"{shard_name}/doc_index.bin", "dtype": "structured", "num_docs": nd},
    }
    if mod_group == MOD_GROUP_TEXT:
        return out
    out["modality_id"] = {"path": f"{shard_name}/modality_id.bin", "dtype": "uint8", "shape": [n]}
    out["t_phys"] = {"path": f"{shard_name}/t_phys.bin", "dtype": "float32", "shape": [n]}
    if mod_group == MOD_GROUP_VISION:
        out["frame_id"] = {"path": f"{shard_name}/frame_id.bin", "dtype": "int32", "shape": [n]}
        out["h_pos"] = {"path": f"{shard_name}/h_pos.bin", "dtype": "int32", "shape": [n]}
        out["w_pos"] = {"path": f"{shard_name}/w_pos.bin", "dtype": "int32", "shape": [n]}
        out["vision_blob"] = {"path": f"{shard_name}/vision_blob.bin", "dtype": "bytes", "bytes": int(blob_bytes)}
        out["vision_index"] = {
            "path": f"{shard_name}/vision_index.bin",
            "dtype": "structured",
            "num_blobs": int(n_blobs),
            "total_patches": int(nv),
        }
        if na > 0:
            out["audio_mels"] = {
                "path": f"{shard_name}/audio_mels.bin",
                "dtype": "uint8",
                "shape": [na, 80, 8],
                "quant": "linear_u8_m12_4",
            }
            out["audio_seg_id"] = {"path": f"{shard_name}/audio_seg_id.bin", "dtype": "int32", "shape": [na]}
        return out
    # MOD_GROUP_AUDIO
    out["audio_mels"] = {
        "path": f"{shard_name}/audio_mels.bin",
        "dtype": "uint8",
        "shape": [na, 80, 8],
        "quant": "linear_u8_m12_4",
    }
    out["audio_seg_id"] = {"path": f"{shard_name}/audio_seg_id.bin", "dtype": "int32", "shape": [na]}
    return out


def _build_one_mm_shard(
    shard_id: int,
    num_shards: int,
    shard_tokens: int,
    bucket_files: dict[str, list[str]],
    out_dir_str: str,
    tok_kind: str,
    tok_dir: str | None,
    overwrite: bool,
    domain_spec: dict[str, dict[str, object]],
    seed: int,
    max_doc_chars: int,
    max_chunk_tokens: int,
    max_chunks_per_doc: int,
    reservoir_size: int,
    mm_reservoir_size: int,
    l_bar: float,
    max_pixels: int,
    max_video_pixels: int,
    video_clip_seconds: float,
    max_clips_per_video: int,
    format_version: int = MM_FORMAT_VERSION,
    shard_mod_group: int | None = None,
    pool_shard_idx: int | None = None,
    pool_num_shards: int | None = None,
    shard_dir_name: str | None = None,
    global_dom_to_id: dict[str, int] | None = None,
    resume_text: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir_str)
    shard_name = shard_dir_name or f"shard_{shard_id:03d}"
    final_dir = out_dir / shard_name
    tmp_dir = out_dir / f"{shard_name}.tmp"
    assign_idx = int(pool_shard_idx) if pool_shard_idx is not None else int(shard_id)
    assign_n = int(pool_num_shards) if pool_num_shards is not None else int(num_shards)
    encode_blobs = (int(format_version) == MM_FORMAT_VERSION)

    if tmp_dir.is_dir():
        shutil.rmtree(tmp_dir)

    if (
        resume_text
        and int(format_version) == MM_FORMAT_VERSION
        and shard_mod_group == MOD_GROUP_TEXT
        and final_dir.is_dir()
        and (final_dir / "tokens.bin").is_file()
        and (final_dir / "doc_index.bin").is_file()
    ):
        tb = (final_dir / "tokens.bin").stat().st_size
        db = (final_dir / "doc_index.bin").stat().st_size
        n_tok = tb // 2
        n_docs = db // DOC_INDEX_DTYPE.itemsize
        if tb == n_tok * 2 and db == n_docs * DOC_INDEX_DTYPE.itemsize and n_tok >= int(0.95 * shard_tokens):
            didx = np.fromfile(final_dir / "doc_index.bin", dtype=DOC_INDEX_DTYPE)
            if int(didx["tok_len"].sum()) == n_tok and bool(np.all(didx["mod_group"] == MOD_GROUP_TEXT)):
                dom_names = list(domain_spec.keys())
                dom_to_id = (
                    dict(global_dom_to_id)
                    if global_dom_to_id is not None
                    else {d: i for i, d in enumerate(dom_names)}
                )
                doc_lens_arr = didx["tok_len"].astype(np.int32)
                doc_doms_arr = didx["domain_id"].astype(np.uint8)
                by_dom = {
                    d: int(doc_lens_arr[doc_doms_arr == dom_to_id[d]].sum())
                    for d in dom_names
                }
                disk_bytes = sum(p.stat().st_size for p in final_dir.rglob("*") if p.is_file())
                files_manifest = _shard_file_manifest_v2(
                    shard_name, MOD_GROUP_TEXT, n_tok, 0, 0, n_docs, 0, 0
                )
                return {
                    "shard": shard_id,
                    "dir": shard_name,
                    "format_version": int(format_version),
                    "mod_group": MOD_GROUP_NAMES[MOD_GROUP_TEXT],
                    "skipped": False,
                    "resumed": True,
                    "tokens": int(n_tok),
                    "docs": int(n_docs),
                    "vis_patches": 0,
                    "aud_mels": 0,
                    "disk_bytes": int(disk_bytes),
                    "modality_tokens": {"text": int(n_tok), "vis": 0, "aud": 0},
                    "files": files_manifest,
                    "by_domain": by_dom,
                    "by_bucket": {},
                    "filtered_by_reason": {},
                    "doc_lens": doc_lens_arr,
                    "doc_doms": doc_doms_arr,
                    "dt_s": time.perf_counter() - t0,
                }

    if final_dir.is_dir() and overwrite:
        shutil.rmtree(final_dir)
    if final_dir.is_dir() and not overwrite:
        didx_path = final_dir / "doc_index.bin"
        n_docs = didx_path.stat().st_size // DOC_INDEX_DTYPE.itemsize
        return {
            "shard": shard_id,
            "dir": shard_name,
            "format_version": int(format_version),
            "mod_group": MOD_GROUP_NAMES.get(shard_mod_group) if shard_mod_group is not None else None,
            "skipped": True,
            "tokens": (final_dir / "tokens.bin").stat().st_size // 2,
            "docs": n_docs,
            "vis_patches": 0,
            "aud_mels": 0,
            "disk_bytes": 0,
            "modality_tokens": {"text": 0, "vis": 0, "aud": 0},
            "by_domain": {},
            "by_bucket": {},
            "filtered_by_reason": {},
            "doc_lens": np.zeros(0, dtype=np.int32),
            "doc_doms": np.zeros(0, dtype=np.uint8),
            "dt_s": time.perf_counter() - t0,
        }

    tok = pm._get_worker_tokenizer(tok_kind, tok_dir)
    bos_id = int(tok.bos_id)
    if max_chunk_tokens < 16:
        raise ValueError(f"max_chunk_tokens 必须 >= 16，收到 {max_chunk_tokens}")
    max_body_tokens = max_chunk_tokens - 1

    rng = np.random.Generator(np.random.PCG64(int(seed) + int(shard_id)))
    filter_counts: dict[str, int] = {}

    dom_names = list(domain_spec.keys())
    dom_to_id = dict(global_dom_to_id) if global_dom_to_id is not None else {d: i for i, d in enumerate(dom_names)}
    ratio_sum = sum(float(domain_spec[d]["ratio"]) for d in dom_names)
    if ratio_sum <= 0.0:
        raise ValueError("MM_DOMAIN_SPEC 总配比必须 > 0")
    dom_ratios = {d: float(domain_spec[d]["ratio"]) / ratio_sum for d in dom_names}

    active_buckets: dict[str, dict[str, float]] = {}
    reservoirs: dict[str, pm.BucketReservoir] = {}
    bucket_done: dict[str, int] = {}
    domain_done: dict[str, int] = {d: 0 for d in dom_names}

    for dom in dom_names:
        spec_buckets = dict(domain_spec[dom]["buckets"])  # type: ignore[arg-type]
        avail = {b: float(w) for b, w in spec_buckets.items() if bucket_files.get(b)}
        if not avail or sum(avail.values()) <= 0.0:
            raise RuntimeError(f"shard {shard_id}: 域 {dom!r} 下没有任何可用语料文件")
        active_buckets[dom] = avail
        dom_id = dom_to_id[dom]
        for b in avail:
            bucket_done[b] = 0
            if b == "vision_finevision_ocr":
                it = _iter_vision_ocr_docs(
                    bucket_files[b],
                    assign_idx,
                    assign_n,
                    tok,
                    domain_id=dom_id,
                    max_pixels=max_pixels,
                    max_chunk_tokens=max_chunk_tokens,
                    bos_id=bos_id,
                    filter_counts=filter_counts,
                    encode_vision_blobs=encode_blobs,
                )
                cap = mm_reservoir_size
            elif b == "video_finevideo":
                it = _iter_video_docs(
                    bucket_files[b],
                    assign_idx,
                    assign_n,
                    tok,
                    domain_id=dom_id,
                    max_video_pixels=max_video_pixels,
                    clip_seconds=video_clip_seconds,
                    max_clips_per_video=max_clips_per_video,
                    max_chunk_tokens=max_chunk_tokens,
                    bos_id=bos_id,
                    filter_counts=filter_counts,
                    encode_vision_blobs=encode_blobs,
                )
                cap = mm_reservoir_size
            elif b.startswith("audio_"):
                it = _iter_audio_tar_docs(
                    bucket_files[b],
                    assign_idx,
                    assign_n,
                    tok,
                    domain_id=dom_id,
                    max_chunk_tokens=max_chunk_tokens,
                    bos_id=bos_id,
                    filter_counts=filter_counts,
                )
                cap = mm_reservoir_size
            else:
                bkt_max_chunks = max(int(max_chunks_per_doc), 32) if b.startswith("books_") else int(max_chunks_per_doc)
                it = pm._iter_bucket_chunks_for_shard(
                    bucket_files[b],
                    shard_id=assign_idx,
                    num_shards=assign_n,
                    domain=dom,
                    max_doc_chars=max_doc_chars,
                    max_chunks_per_doc=bkt_max_chunks,
                    filter_counts=filter_counts,
                )
                cap = reservoir_size
            reservoirs[b] = pm.BucketReservoir(it, capacity=cap)

    writer = _ShardBinWriter(
        tmp_dir,
        format_version=int(format_version),
        mod_group=shard_mod_group,
    )
    doc_lens: list[int] = []
    doc_doms: list[int] = []

    try:
        while writer.total_tokens < shard_tokens:
            pos_doms: list[str] = []
            pos_weights: list[float] = []
            for d in dom_names:
                deficit = dom_ratios[d] * (writer.total_tokens + l_bar) - domain_done[d]
                if deficit > 0.0:
                    pos_doms.append(d)
                    pos_weights.append(deficit)
            if not pos_doms:
                pos_doms = dom_names
                pos_weights = [dom_ratios[d] for d in dom_names]

            dom = pm._weighted_choice(rng, pos_doms, pos_weights)
            dom_id = dom_to_id[dom]

            wrote_doc = False
            while active_buckets[dom]:
                b_map = active_buckets[dom]
                w_sum = sum(b_map.values())
                b_names = list(b_map.keys())
                dom_active_tok = sum(bucket_done[b] for b in b_names)
                b_pos: list[str] = []
                b_weights: list[float] = []
                for b in b_names:
                    p_bd = b_map[b] / w_sum
                    b_def = p_bd * (dom_active_tok + l_bar) - bucket_done[b]
                    if b_def > 0.0:
                        b_pos.append(b)
                        b_weights.append(b_def)
                if not b_pos:
                    b_pos = b_names
                    b_weights = [b_map[b] / w_sum for b in b_names]

                bkt = pm._weighted_choice(rng, b_pos, b_weights)
                item = reservoirs[bkt].pop_random(rng)
                if item is None:
                    del active_buckets[dom][bkt]
                    continue

                if isinstance(item, EncodedMMDoc):
                    doc = item
                else:
                    ids = tok.encode(item)
                    if not ids:
                        continue
                    if bos_id in ids:
                        ids = [t for t in ids if t != bos_id]
                        if not ids:
                            continue
                    truncated = len(ids) > max_body_tokens
                    if truncated:
                        ids = ids[:max_body_tokens]
                    doc = _encode_pure_text_doc(
                        ids,
                        bos_id=bos_id,
                        domain_id=dom_id,
                        end_target=IGNORE_INDEX if truncated else EOS_ID,
                    )

                n_add = writer.write_doc(doc)
                domain_done[dom] += n_add
                bucket_done[bkt] += n_add
                doc_lens.append(n_add)
                doc_doms.append(dom_id)
                wrote_doc = True

                if (writer.total_docs & 2047) == 0 and hasattr(tok, "clear_cache"):
                    tok.clear_cache()
                break

            if not wrote_doc:
                raise RuntimeError(
                    f"shard {shard_id}: 域 {dom!r} 下全部子桶已耗尽"
                    f"（已写 {writer.total_tokens:,}/{shard_tokens:,} tokens）"
                )

        writer.close()
        os.replace(tmp_dir, final_dir)
    except Exception:
        try:
            writer.close()
        except Exception:
            pass
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        if hasattr(tok, "clear_cache"):
            tok.clear_cache()

    disk_bytes = sum(p.stat().st_size for p in final_dir.rglob("*") if p.is_file())
    if int(format_version) == MM_FORMAT_VERSION:
        assert shard_mod_group is not None
        files_manifest = _shard_file_manifest_v2(
            shard_name,
            shard_mod_group,
            writer.total_tokens,
            writer.total_vis,
            writer.total_aud,
            writer.total_docs,
            writer.total_vis_blobs,
            writer.total_vis_blob_bytes,
        )
    else:
        files_manifest = _shard_file_manifest(
            shard_name,
            writer.total_tokens,
            writer.total_vis,
            writer.total_aud,
            writer.total_docs,
        )

    return {
        "shard": shard_id,
        "dir": shard_name,
        "format_version": int(format_version),
        "mod_group": MOD_GROUP_NAMES.get(shard_mod_group) if shard_mod_group is not None else None,
        "skipped": False,
        "tokens": int(writer.total_tokens),
        "docs": int(writer.total_docs),
        "vis_patches": int(writer.total_vis),
        "aud_mels": int(writer.total_aud),
        "disk_bytes": int(disk_bytes),
        "modality_tokens": {
            "text": int(writer.mod_tokens[MODALITY_TEXT]),
            "vis": int(writer.mod_tokens[MODALITY_VISION]),
            "aud": int(writer.mod_tokens[MODALITY_AUDIO]),
        },
        "files": files_manifest,
        "by_domain": domain_done,
        "by_bucket": bucket_done,
        "filtered_by_reason": filter_counts,
        "doc_lens": np.array(doc_lens, dtype=np.int32),
        "doc_doms": np.array(doc_doms, dtype=np.uint8),
        "dt_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 7. 五道门禁审计 + 编排主入口
# ---------------------------------------------------------------------------

def _verify_mm_binary_integrity(
    out_dir: Path,
    shard_results: list[dict[str, Any]],
    *,
    format_version: int = MM_FORMAT_VERSION_V1,
) -> dict[str, Any]:
    """校验磁盘二进制分片多模态计数、占位符掩码与越界一致性（兼容 v1 / v2）。"""
    checked_shards = 0
    total_tok = 0
    total_vis = 0
    total_aud = 0
    total_disk_bytes = 0

    for sr in shard_results:
        sdir = out_dir / str(sr["dir"])
        n = int(sr["tokens"])
        nd = int(sr["docs"])
        nv = int(sr["vis_patches"])
        na = int(sr["aud_mels"])
        fv = int(sr.get("format_version", format_version))
        total_disk_bytes += sum(p.stat().st_size for p in sdir.rglob("*") if p.is_file())

        if fv == MM_FORMAT_VERSION_V1:
            mod = np.memmap(sdir / "modality_id.bin", dtype=np.uint8, mode="r", shape=(n,))
            tgt = np.memmap(sdir / "targets.bin", dtype=np.int32, mode="r", shape=(n,))
            try:
                cnt_vis = int(np.count_nonzero(mod == MODALITY_VISION))
                cnt_aud = int(np.count_nonzero(mod == MODALITY_AUDIO))
                if cnt_vis != nv:
                    raise AssertionError(f"{sdir.name}: modality_id==1 ({cnt_vis}) != vis_patches ({nv})")
                if cnt_aud != na:
                    raise AssertionError(f"{sdir.name}: modality_id==2 ({cnt_aud}) != aud_mels ({na})")
                if np.any(tgt[mod != MODALITY_TEXT] != IGNORE_INDEX):
                    raise AssertionError(f"{sdir.name}: 发现非文本位置 target != -100")
                if nv > 0:
                    exp_vis_bytes = nv * 3 * 16 * 16
                    act_vis_bytes = (sdir / "vision_patches.bin").stat().st_size
                    if act_vis_bytes != exp_vis_bytes:
                        raise AssertionError(f"{sdir.name}: vision_patches.bin 字节不符 {act_vis_bytes} != {exp_vis_bytes}")
                if na > 0:
                    exp_aud_bytes = na * 80 * 8 * 2
                    act_aud_bytes = (sdir / "audio_mels.bin").stat().st_size
                    if act_aud_bytes != exp_aud_bytes:
                        raise AssertionError(f"{sdir.name}: audio_mels.bin 字节不符 {act_aud_bytes} != {exp_aud_bytes}")
            finally:
                for mm in (mod, tgt):
                    if getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()
        else:
            # v2 紧凑格式校验
            tok_bytes = (sdir / "tokens.bin").stat().st_size
            didx_bytes = (sdir / "doc_index.bin").stat().st_size
            if tok_bytes != n * 2:
                raise AssertionError(f"{sdir.name}: tokens.bin 字节不符 {tok_bytes} != {n * 2}")
            if didx_bytes != nd * DOC_INDEX_DTYPE.itemsize:
                raise AssertionError(f"{sdir.name}: doc_index.bin 字节不符 {didx_bytes} != {nd * DOC_INDEX_DTYPE.itemsize}")
            mg_name = str(sr.get("mod_group") or "")
            didx = np.memmap(sdir / "doc_index.bin", dtype=DOC_INDEX_DTYPE, mode="r", shape=(nd,))
            mod = None
            vidx = None
            try:
                if mg_name == "text":
                    if nv != 0 or na != 0:
                        raise AssertionError(f"{sdir.name}: text 分片不应包含视听载荷 ({nv}, {na})")
                    if np.any(didx["mod_group"] != MOD_GROUP_TEXT):
                        raise AssertionError(f"{sdir.name}: text 分片存在非文本 mod_group")
                    for forbidden in ("targets.bin", "doc_id.bin", "modality_id.bin", "frame_id.bin", "t_phys.bin", "h_pos.bin", "w_pos.bin"):
                        if (sdir / forbidden).exists():
                            raise AssertionError(f"{sdir.name}: v2 text 分片不得落盘冗余 {forbidden}")
                else:
                    mod = np.memmap(sdir / "modality_id.bin", dtype=np.uint8, mode="r", shape=(n,))
                    cnt_vis = int(np.count_nonzero(mod == MODALITY_VISION))
                    cnt_aud = int(np.count_nonzero(mod == MODALITY_AUDIO))
                    if cnt_vis != nv:
                        raise AssertionError(f"{sdir.name}: modality_id==1 ({cnt_vis}) != vis_patches ({nv})")
                    if cnt_aud != na:
                        raise AssertionError(f"{sdir.name}: modality_id==2 ({cnt_aud}) != aud_mels ({na})")
                    if mg_name == "vision" and nv > 0:
                        vidx_path = sdir / "vision_index.bin"
                        vblob_path = sdir / "vision_blob.bin"
                        n_blobs = vidx_path.stat().st_size // VISION_INDEX_DTYPE.itemsize
                        blob_sz = vblob_path.stat().st_size
                        vidx = np.memmap(vidx_path, dtype=VISION_INDEX_DTYPE, mode="r", shape=(n_blobs,))
                        if int(vidx["n_patches"].sum()) != nv:
                            raise AssertionError(
                                f"{sdir.name}: vision_index n_patches 求和 ({int(vidx['n_patches'].sum())}) != {nv}"
                            )
                        offs = np.asarray(vidx["offset"], dtype=np.int64)
                        lens = np.asarray(vidx["length"], dtype=np.int64)
                        codecs = np.asarray(vidx["codec"], dtype=np.uint8)
                        if np.any(offs < 0) or np.any(lens <= 0) or np.any(offs + lens > blob_sz):
                            raise AssertionError(f"{sdir.name}: vision_index 越界 vision_blob.bin ({blob_sz})")
                        if np.any((codecs != VISION_CODEC_JPEG) & (codecs != VISION_CODEC_ZLIB_U8)):
                            raise AssertionError(f"{sdir.name}: vision_index 出现未知 codec")
                    if na > 0:
                        exp_aud_bytes = na * 80 * 8
                        act_aud_bytes = (sdir / "audio_mels.bin").stat().st_size
                        if act_aud_bytes != exp_aud_bytes:
                            raise AssertionError(f"{sdir.name}: v2 uint8 audio_mels.bin 字节不符 {act_aud_bytes} != {exp_aud_bytes}")
                        act_seg_bytes = (sdir / "audio_seg_id.bin").stat().st_size
                        if act_seg_bytes != na * 4:
                            raise AssertionError(f"{sdir.name}: audio_seg_id.bin 字节不符 {act_seg_bytes} != {na * 4}")
            finally:
                for mm in (didx, mod, vidx):
                    if mm is not None and getattr(mm, "_mmap", None) is not None:
                        mm._mmap.close()

        total_tok += n
        total_vis += nv
        total_aud += na
        checked_shards += 1

    return {
        "passed": True,
        "format_version": int(format_version),
        "checked_shards": checked_shards,
        "total_tokens": total_tok,
        "total_vis_patches": total_vis,
        "total_aud_mels": total_aud,
        "total_disk_bytes": total_disk_bytes,
    }


def _resolve_v2_pool_targets(
    *,
    total_tokens: int,
    preset: str | None,
    text_tokens: int | None,
    vis_tokens: int | None,
    aud_tokens: int | None,
    domain_spec: dict[str, dict[str, object]],
) -> dict[str, int]:
    """解析 v2 三模态独立池目标 token 数（支持 --preset 50b-compact 与独立覆写）。"""
    text_doms = _text_domain_names(domain_spec)
    has_text = bool(text_doms)
    has_vis = "vision" in domain_spec
    has_aud = "audio" in domain_spec

    explicit_any = (text_tokens is not None or vis_tokens is not None or aud_tokens is not None)
    if preset == "50b-compact":
        base_t = PRESET_50B_COMPACT_TEXT if has_text else 0
        base_v = PRESET_50B_COMPACT_VIS if has_vis else 0
        base_a = PRESET_50B_COMPACT_AUD if has_aud else 0
        base_sum = base_t + base_v + base_a
        if int(total_tokens) < 10_000_000_000 and not explicit_any and base_sum > 0:
            scale = float(total_tokens) / float(base_sum)
            t_v = max(1, int(round(base_v * scale))) if has_vis else 0
            t_a = max(1, int(round(base_a * scale))) if has_aud else 0
            t_t = max(1, int(total_tokens) - t_v - t_a) if has_text else 0
        else:
            t_t, t_v, t_a = base_t, base_v, base_a
        if text_tokens is not None:
            t_t = max(0, int(text_tokens))
        if vis_tokens is not None:
            t_v = max(0, int(vis_tokens))
        if aud_tokens is not None:
            t_a = max(0, int(aud_tokens))
        return {"text": t_t, "vision": t_v, "audio": t_a}

    if explicit_any:
        return {
            "text": max(0, int(text_tokens)) if text_tokens is not None else 0,
            "vision": max(0, int(vis_tokens)) if vis_tokens is not None else 0,
            "audio": max(0, int(aud_tokens)) if aud_tokens is not None else 0,
        }

    if int(total_tokens) >= 10_000_000_000:
        return {
            "text": PRESET_50B_COMPACT_TEXT if has_text else 0,
            "vision": PRESET_50B_COMPACT_VIS if has_vis else 0,
            "audio": PRESET_50B_COMPACT_AUD if has_aud else 0,
        }

    # 小规模调试/单测默认按 domain_spec 比例分配各独立池，保持足够训练与验证文档数
    tot = max(1, int(total_tokens))
    text_dom_ratio = sum(float(domain_spec[d]["ratio"]) for d in text_doms)
    vis_dom_ratio = float(domain_spec["vision"]["ratio"]) if has_vis else 0.0
    aud_dom_ratio = float(domain_spec["audio"]["ratio"]) if has_aud else 0.0
    r_sum = max(1e-9, text_dom_ratio + vis_dom_ratio + aud_dom_ratio)
    t_v = max(1, int(round(tot * (vis_dom_ratio / r_sum)))) if has_vis else 0
    t_a = max(1, int(round(tot * (aud_dom_ratio / r_sum)))) if has_aud else 0
    t_t = max(1, tot - t_v - t_a) if has_text else 0
    return {"text": t_t, "vision": t_v, "audio": t_a}


def _allocate_v2_pool_shards(
    pool_targets: dict[str, int],
    num_shards: int | None,
    is_small: bool,
) -> dict[str, int]:
    active = [p for p in ("text", "vision", "audio") if pool_targets.get(p, 0) > 0]
    if not active:
        raise ValueError("v2 至少需要一个非零目标模态池")
    if num_shards is None:
        if is_small:
            defaults = {"text": 2, "vision": 1, "audio": 1}
        elif sum(pool_targets.values()) <= 1_000_000_000:
            defaults = {"text": 8, "vision": 4, "audio": 4}
        else:
            defaults = {"text": 96, "vision": 16, "audio": 16}
        return {p: defaults[p] for p in active}

    k = max(len(active), int(num_shards))
    if len(active) == 1:
        return {active[0]: k}

    out = {p: 1 for p in active}
    rem = k - len(active)
    if k >= 24:
        for p in ("vision", "audio"):
            if p in out and rem > 0:
                add = min(15, max(0, (k // 8) - 1), rem)
                out[p] += add
                rem -= add
    elif k >= 8:
        for p in ("vision", "audio"):
            if p in out and rem > 0:
                add = min(3, max(0, (k // 6) - 1), rem)
                out[p] += add
                rem -= add
    if "text" in out:
        out["text"] += rem
    else:
        for i in range(rem):
            p = active[i % len(active)]
            out[p] += 1
    return out


def _compute_pool_val_cut(
    pool_results: list[dict[str, Any]],
    val_fraction: float,
) -> dict[str, Any]:
    """为单个独立模态池计算尾部文档边界 val_cut，并写回每个分片的 val_start_doc_local。"""
    sorted_res = sorted(pool_results, key=lambda r: int(r["shard"]))
    file_tokens = [int(r["tokens"]) for r in sorted_res]
    total_tokens = int(sum(file_tokens))
    doc_counts = [int(len(r["doc_lens"])) for r in sorted_res]
    total_docs = int(sum(doc_counts))
    if total_docs < 2 or total_tokens < 2:
        raise ValueError(f"模态池文档数过少无法切分验证集 (docs={total_docs}, tokens={total_tokens})")

    val_target = max(1, min(total_tokens - 1, int(round(total_tokens * float(val_fraction)))))
    cut = pm._compute_val_cut_from_metas(sorted_res, float(val_target) / float(total_tokens))
    split_f = int(cut["shard_idx"])
    val_start_doc_global = int(cut["val_start_doc"])

    # 护栏：若尾部文档偏大导致 train_docs == 0，则保底至少留 1 篇给 train
    if val_start_doc_global == 0:
        first_lens = np.asarray(sorted_res[0]["doc_lens"], dtype=np.int64)
        d_loc = 1
        val_start_doc_global = 1
        val_tokens = int(total_tokens - int(first_lens[0]))
        cut = {
            "shard_idx": 0,
            "shard_offset": int(first_lens[0]),
            "global_token": int(first_lens[0]),
            "val_start_doc": 1,
            "val_tokens": val_tokens,
            "train_tokens": int(first_lens[0]),
            "val_fraction": float(val_fraction),
        }
        split_f = 0

    g_doc = 0
    for idx_r, r in enumerate(sorted_res):
        nd = int(r["docs"])
        if idx_r < split_f:
            v_loc = nd
        elif idx_r == split_f:
            v_loc = max(0, min(nd, val_start_doc_global - g_doc))
        else:
            v_loc = 0
        r["val_start_doc_local"] = int(v_loc)
        g_doc += nd
    return cut


def _audit_v2_independent_pools(
    results: list[dict[str, Any]],
    *,
    domain_spec: dict[str, dict[str, object]],
    pool_targets: dict[str, int],
    max_chunk_tokens: int,
    val_fraction: float,
    seq_len: int,
    eval_batches: int,
    train_window: int,
    skipped_metadata_files: list[str],
    filtered_low_entropy_docs: int,
    filtered_by_reason: dict[str, int],
) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    """v2 独立三模态池五道门禁审计：兼顾各独立池大小/均匀度与三模态均衡采样配比。"""
    by_pool: dict[str, list[dict[str, Any]]] = {"text": [], "vision": [], "audio": []}
    for r in results:
        mg = str(r.get("mod_group") or "text")
        by_pool[mg].append(r)

    dom_names = list(domain_spec.keys())
    ratio_sum = sum(float(domain_spec[d]["ratio"]) for d in dom_names)
    target_ratios = {d: float(domain_spec[d]["ratio"]) / ratio_sum for d in dom_names}
    text_doms = _text_domain_names(domain_spec)

    pool_val_cuts: dict[str, dict[str, Any]] = {}
    pool_audit: dict[str, dict[str, Any]] = {}
    pool_sizes_ok = True
    bucket_balance_ok = True

    for pname in ("text", "vision", "audio"):
        p_res = by_pool[pname]
        tgt_tok = int(pool_targets.get(pname, 0))
        if not p_res:
            if tgt_tok > 0:
                pool_sizes_ok = False
                pool_audit[pname] = {"passed": False, "target_tokens": tgt_tok, "actual_tokens": 0}
            continue
        cut = _compute_pool_val_cut(p_res, val_fraction)
        pool_val_cuts[pname] = cut
        act_tok = sum(int(r["tokens"]) for r in p_res)
        max_len = max(int(np.max(r["doc_lens"])) for r in p_res if len(r["doc_lens"]) > 0)
        size_ok = (act_tok >= int(0.95 * tgt_tok)) and (act_tok <= tgt_tok + len(p_res) * max_chunk_tokens + max_chunk_tokens)
        val_ok = (int(cut["val_tokens"]) > 0) and (int(cut["train_tokens"]) > 0)
        doc_ok = max_len <= int(max_chunk_tokens)
        if not size_ok:
            pool_sizes_ok = False
        p_info: dict[str, Any] = {
            "passed": bool(size_ok and val_ok and doc_ok),
            "target_tokens": tgt_tok,
            "actual_tokens": act_tok,
            "train_tokens": int(cut["train_tokens"]),
            "val_tokens": int(cut["val_tokens"]),
            "shards": len(p_res),
            "max_doc_tokens": max_len,
            "disk_bytes": sum(int(r.get("disk_bytes", 0)) for r in p_res),
        }
        if pname in ("vision", "audio"):
            spec_bkts = dict(domain_spec[pname]["buckets"])  # type: ignore[arg-type]
            b_counts = {b: sum(int((r.get("by_bucket") or {}).get(b, 0)) for r in p_res) for b in spec_bkts}
            w_sum = max(1e-9, sum(float(v) for v in spec_bkts.values()))
            b_diff = max(
                abs((b_counts[b] / max(1, act_tok)) - (float(w) / w_sum))
                for b, w in spec_bkts.items()
            )
            tol_b = max(0.05, 4.0 * float(max_chunk_tokens) / float(max(1, act_tok)))
            b_ok = b_diff <= tol_b
            if not b_ok:
                bucket_balance_ok = False
            p_info["bucket_tokens"] = b_counts
            p_info["bucket_max_diff"] = round(float(b_diff), 6)
            p_info["bucket_threshold"] = round(float(tol_b), 6)
            p_info["passed"] = bool(p_info["passed"] and b_ok)
        pool_audit[pname] = p_info

    # 文本池复用 prepare_50m_mix 五道门禁审计（40:30:18:12）
    text_audit: dict[str, Any] | None = None
    if by_pool["text"]:
        t_sum = max(1e-9, sum(float(domain_spec[d]["ratio"]) for d in text_doms))
        text_spec_norm = {
            d: {"ratio": float(domain_spec[d]["ratio"]) / t_sum, "buckets": dict(domain_spec[d]["buckets"])}  # type: ignore[arg-type]
            for d in text_doms
        }
        _, text_audit = pm.audit_corpus_mix(
            by_pool["text"],
            domain_spec=text_spec_norm,
            max_chunk_tokens=int(max_chunk_tokens),
            val_fraction=float(val_fraction),
            seq_len=int(seq_len),
            eval_batches=int(eval_batches),
            eval_batch_rows=EVAL_BATCH_ROWS,
            train_window=int(train_window),
            skipped_metadata_files=skipped_metadata_files,
            filtered_low_entropy_docs=filtered_low_entropy_docs,
            filtered_by_reason=filtered_by_reason,
        )

    # 汇总三模态均衡采样（58% / 27% / 15%）投射下的 6 域全局/验证配比
    samp_text = sum(target_ratios[d] for d in text_doms) if by_pool["text"] else 0.0
    samp_vis = target_ratios.get("vision", 0.0) if by_pool["vision"] else 0.0
    samp_aud = target_ratios.get("audio", 0.0) if by_pool["audio"] else 0.0
    samp_tot = max(1e-9, samp_text + samp_vis + samp_aud)
    sampling_ratios = {
        "text": round(samp_text / samp_tot, 6),
        "vision": round(samp_vis / samp_tot, 6),
        "audio": round(samp_aud / samp_tot, 6),
    }

    eff_global_ratios: dict[str, float] = {}
    eff_val_ratios: dict[str, float] = {}
    if text_audit is not None:
        tg = text_audit["global_domain"]["ratios"]
        tv = text_audit["val_split"]["ratios"]
        for d in text_doms:
            eff_global_ratios[d] = sampling_ratios["text"] * float(tg[d])
            eff_val_ratios[d] = sampling_ratios["text"] * float(tv[d])
    if "vision" in domain_spec:
        eff_global_ratios["vision"] = sampling_ratios["vision"]
        eff_val_ratios["vision"] = sampling_ratios["vision"]
    if "audio" in domain_spec:
        eff_global_ratios["audio"] = sampling_ratios["audio"]
        eff_val_ratios["audio"] = sampling_ratios["audio"]

    # Gate 1: 独立三模态池规模 + 均衡采样后 6 域全局配比 + 桶均衡
    global_diffs = {d: abs(eff_global_ratios.get(d, 0.0) - target_ratios[d]) for d in dom_names}
    global_max_diff = max(global_diffs.values()) if global_diffs else 0.0
    gate1_passed = (
        pool_sizes_ok
        and bucket_balance_ok
        and (global_max_diff <= pm.GATE1_GLOBAL_MAX_DIFF)
        and (text_audit is None or bool(text_audit["global_domain"]["passed"]))
    )

    # Gate 2: 三模态均具非空验证集 + 均衡采样验证配比 <= ±2.5%
    val_diffs = {d: abs(eff_val_ratios.get(d, 0.0) - target_ratios[d]) for d in dom_names}
    val_max_diff = max(val_diffs.values()) if val_diffs else 0.0
    all_vals_nonempty = all(pool_audit[p]["val_tokens"] > 0 and pool_audit[p]["train_tokens"] > 0 for p in pool_audit)
    text_val_ok = True
    if text_audit is not None and int(text_audit["val_split"]["total_tokens"]) >= 20_000:
        text_val_ok = bool(text_audit["val_split"]["passed"])
    gate2_passed = all_vals_nonempty and (val_max_diff <= pm.GATE2_VAL_SPLIT_MAX_DIFF) and text_val_ok

    # Gate 3: 评估窗门禁（将文本评估窗按 58/27/15 采样权重投影到全 6 域，<= ±4.0% 且无域 < 0.5*target）
    eff_eval_ratios: dict[str, float] = {}
    if text_audit is not None:
        te = text_audit["eval_window"]["ratios"]
        for d in text_doms:
            eff_eval_ratios[d] = sampling_ratios["text"] * float(te[d])
    if "vision" in domain_spec:
        eff_eval_ratios["vision"] = sampling_ratios["vision"]
    if "audio" in domain_spec:
        eff_eval_ratios["audio"] = sampling_ratios["audio"]
    eval_diffs = {d: abs(eff_eval_ratios.get(d, 0.0) - target_ratios[d]) for d in dom_names}
    eval_max_diff = max(eval_diffs.values()) if eval_diffs else 0.0
    eval_min_rot = min(
        (eff_eval_ratios.get(d, 0.0) / target_ratios[d]) if target_ratios[d] > 0 else 1.0
        for d in dom_names
    ) if dom_names else 1.0
    eval_131k_ok = True
    if text_audit is not None and "eval_window_131k" in text_audit:
        te131 = text_audit["eval_window_131k"]["ratios"]
        eff131 = {d: sampling_ratios["text"] * float(te131[d]) for d in text_doms}
        if "vision" in domain_spec:
            eff131["vision"] = sampling_ratios["vision"]
        if "audio" in domain_spec:
            eff131["audio"] = sampling_ratios["audio"]
        d131 = max(abs(eff131.get(d, 0.0) - target_ratios[d]) for d in dom_names)
        r131 = min((eff131.get(d, 0.0) / target_ratios[d]) if target_ratios[d] > 0 else 1.0 for d in dom_names)
        eval_131k_ok = (d131 <= pm.GATE3_EVAL_WIN_MAX_DIFF) and (r131 >= pm.GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET)

    gate3_passed = (
        all_vals_nonempty
        and (eval_max_diff <= pm.GATE3_EVAL_WIN_MAX_DIFF)
        and (eval_min_rot >= pm.GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET)
        and eval_131k_ok
    )

    # Gate 4: 文本 32k 训练窗均匀度 + 全池单篇长度 <= max_chunk_tokens
    all_lens_list = [np.asarray(r["doc_lens"], dtype=np.int64) for r in results if len(r["doc_lens"]) > 0]
    all_lens = np.concatenate(all_lens_list) if all_lens_list else np.zeros((0,), dtype=np.int64)
    max_single_doc = int(all_lens.max()) if len(all_lens) > 0 else 0
    doc_cap_ok = max_single_doc <= int(max_chunk_tokens)
    gate4_passed = doc_cap_ok and (text_audit is None or bool(text_audit["window_32k_audit"]["passed"]))

    # Gate 5: 去污清账与长度分位数
    total_docs = int(len(all_lens))
    doc_len_percentiles = {
        "min": int(all_lens.min()) if total_docs > 0 else 0,
        "p50": int(round(float(np.percentile(all_lens, 50)))) if total_docs > 0 else 0,
        "p95": int(round(float(np.percentile(all_lens, 95)))) if total_docs > 0 else 0,
        "p99": int(round(float(np.percentile(all_lens, 99)))) if total_docs > 0 else 0,
        "max": max_single_doc,
        "mean": round(float(all_lens.mean()), 2) if total_docs > 0 else 0.0,
    }
    gate5_passed = (
        total_docs > 0
        and doc_cap_ok
        and isinstance(skipped_metadata_files, list)
        and int(filtered_low_entropy_docs) >= 0
    )

    failed_gates: list[str] = []
    if not gate1_passed:
        failed_gates.append("gate1_global_domain")
    if not gate2_passed:
        failed_gates.append("gate2_val_split")
    if not gate3_passed:
        failed_gates.append("gate3_eval_window")
    if not gate4_passed:
        failed_gates.append("gate4_window_32k_and_doc_cap")
    if not gate5_passed:
        failed_gates.append("gate5_decontamination")

    total_val_tokens = sum(int(c["val_tokens"]) for c in pool_val_cuts.values())
    total_train_tokens = sum(int(c["train_tokens"]) for c in pool_val_cuts.values())
    combined_val_cut = {
        "mode": "per_modality_pool",
        "val_tokens": int(total_val_tokens),
        "train_tokens": int(total_train_tokens),
        "val_fraction": float(val_fraction),
        "pools": pool_val_cuts,
    }

    raw_dom_counts = {d: sum(int((r.get("by_domain") or {}).get(d, 0)) for r in results) for d in dom_names}
    audit: dict[str, Any] = {
        "mode": "v2_independent_pools",
        "target_ratios": {d: round(float(target_ratios[d]), 6) for d in dom_names},
        "sampling_ratios": sampling_ratios,
        "pool_audit": pool_audit,
        "val_cut": combined_val_cut,
        "global_domain": {
            "passed": bool(gate1_passed),
            "pool_sizes_ok": bool(pool_sizes_ok),
            "bucket_balance_ok": bool(bucket_balance_ok),
            "max_abs_diff": round(float(global_max_diff), 6),
            "threshold": pm.GATE1_GLOBAL_MAX_DIFF,
            "ratios": {d: round(float(eff_global_ratios.get(d, 0.0)), 6) for d in dom_names},
            "pct": {d: round(100.0 * float(eff_global_ratios.get(d, 0.0)), 2) for d in dom_names},
            "abs_diffs": {d: round(float(global_diffs.get(d, 0.0)), 6) for d in dom_names},
            "tokens": raw_dom_counts,
        },
        "val_split": {
            "passed": bool(gate2_passed),
            "total_tokens": int(total_val_tokens),
            "max_abs_diff": round(float(val_max_diff), 6),
            "threshold": pm.GATE2_VAL_SPLIT_MAX_DIFF,
            "ratios": {d: round(float(eff_val_ratios.get(d, 0.0)), 6) for d in dom_names},
            "pct": {d: round(100.0 * float(eff_val_ratios.get(d, 0.0)), 2) for d in dom_names},
            "abs_diffs": {d: round(float(val_diffs.get(d, 0.0)), 6) for d in dom_names},
        },
        "eval_window": (
            {
                "passed": bool(gate3_passed),
                "window_tokens": int(text_audit["eval_window"]["window_tokens"]),
                "actual_tokens": int(total_val_tokens),
                "max_abs_diff": round(float(eval_max_diff), 6),
                "threshold": pm.GATE3_EVAL_WIN_MAX_DIFF,
                "min_ratio_of_target": round(float(eval_min_rot), 6),
                "min_ratio_floor": pm.GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET,
                "ratios": {d: round(float(eff_eval_ratios.get(d, 0.0)), 6) for d in dom_names},
                "pct": {d: round(100.0 * float(eff_eval_ratios.get(d, 0.0)), 2) for d in dom_names},
                "abs_diffs": {d: round(float(eval_diffs.get(d, 0.0)), 6) for d in dom_names},
            }
            if text_audit is not None
            else {"passed": bool(gate3_passed), "actual_tokens": int(total_val_tokens)}
        ),
        "window_32k_audit": (
            {**text_audit["window_32k_audit"], "max_single_doc_tokens": max_single_doc, "doc_cap_ok": doc_cap_ok, "passed": bool(gate4_passed)}
            if text_audit is not None
            else {"passed": bool(gate4_passed), "max_single_doc_tokens": max_single_doc, "max_chunk_tokens": int(max_chunk_tokens), "doc_cap_ok": doc_cap_ok}
        ),
        "decontamination_audit": {
            "passed": bool(gate5_passed),
            "skipped_metadata_files_count": len(skipped_metadata_files),
            "filtered_low_entropy_docs": int(filtered_low_entropy_docs),
            "filtered_by_reason": dict(filtered_by_reason),
            "doc_len_percentiles": doc_len_percentiles,
        },
        "failed_gates": failed_gates,
    }
    if text_audit is not None and "eval_window_131k" in text_audit:
        audit["eval_window_131k"] = text_audit["eval_window_131k"]

    return len(failed_gates) == 0, audit, combined_val_cut


def build_mm_corpus(
    *,
    raw_root: Path,
    out_dir: Path,
    tok_kind: str = "bpe",
    tok_dir: Path | None = DEFAULT_TOKENIZER,
    total_tokens: int = 50_000_000_000,
    num_shards: int | None = None,
    workers: int | None = None,
    overwrite: bool = False,
    domain_spec: dict[str, dict[str, object]] | None = None,
    seed: int = 42,
    max_doc_chars: int | None = None,
    max_chunk_tokens: int | None = None,
    max_chunks_per_doc: int = 8,
    reservoir_size: int = 256,
    mm_reservoir_size: int | None = None,
    l_bar: float = 1024.0,
    val_fraction: float = 0.02,
    seq_len: int | None = None,
    eval_batches: int = 32,
    train_window: int = 32_768,
    max_pixels: int | None = None,
    max_video_pixels: int | None = None,
    video_clip_seconds: float | None = None,
    max_clips_per_video: int | None = None,
    format_version: int = MM_FORMAT_VERSION,
    preset: str | None = None,
    text_tokens: int | None = None,
    vis_tokens: int | None = None,
    aud_tokens: int | None = None,
    resume_text: bool = False,
) -> dict[str, Any]:
    """执行全链路多模态语料预处理：20 桶预检 → 多进程二进制编码 → 五道门禁审计（默认 v2 紧凑格式）。"""
    if domain_spec is None:
        domain_spec = MM_DOMAIN_SPEC
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"原始语料根目录不存在：{raw_root}")

    fv = int(format_version)
    if fv not in (MM_FORMAT_VERSION_V1, MM_FORMAT_VERSION):
        raise ValueError(f"不支持的 format_version={fv}（仅支持 1 或 2）")
    if preset is not None and preset != "50b-compact":
        raise ValueError(f"未知 --preset={preset!r}（仅支持 '50b-compact'）")
    if fv == MM_FORMAT_VERSION_V1 and preset == "50b-compact":
        raise ValueError("preset='50b-compact' 仅支持 format_version=2")

    if fv == MM_FORMAT_VERSION:
        pool_targets = _resolve_v2_pool_targets(
            total_tokens=int(total_tokens),
            preset=preset,
            text_tokens=text_tokens,
            vis_tokens=vis_tokens,
            aud_tokens=aud_tokens,
            domain_spec=domain_spec,
        )
        eff_total_tokens = int(sum(pool_targets.values()))
    else:
        pool_targets = {}
        eff_total_tokens = int(total_tokens)

    is_small = eff_total_tokens <= 20_000_000

    eff_max_doc_chars = int(max_doc_chars) if max_doc_chars is not None else (4_000 if is_small else 12_000)
    eff_max_chunk_tokens = int(max_chunk_tokens) if max_chunk_tokens is not None else (1_024 if is_small else 4_096)
    eff_seq_len = int(seq_len) if seq_len is not None else (1_024 if is_small else 4_096)
    eff_max_pixels = int(max_pixels) if max_pixels is not None else (384 * 384 if is_small else DEFAULT_MAX_PIXELS)
    eff_max_video_pixels = int(max_video_pixels) if max_video_pixels is not None else (256 * 256 if is_small else DEFAULT_MAX_VIDEO_PIXELS)
    eff_video_clip_s = float(video_clip_seconds) if video_clip_seconds is not None else (6.0 if is_small else DEFAULT_VIDEO_CLIP_SECONDS)
    eff_max_clips = int(max_clips_per_video) if max_clips_per_video is not None else (1 if is_small else 4)
    eff_mm_reservoir = int(mm_reservoir_size) if mm_reservoir_size is not None else (24 if is_small else 64)

    tok_dir_str = str(tok_dir) if tok_dir is not None else None
    tok = load_tokenizer(tok_kind, tok_dir)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 规划分片任务列表
    global_dom_to_id = {d: i for i, d in enumerate(domain_spec.keys())}
    shard_jobs: list[dict[str, Any]] = []
    if fv == MM_FORMAT_VERSION_V1:
        eff_shards = int(num_shards) if num_shards is not None else (4 if is_small else (16 if eff_total_tokens <= 1_000_000_000 else 128))
        eff_shards = max(1, eff_shards)
        shard_tokens = max(1, eff_total_tokens // eff_shards)
        for s in range(eff_shards):
            shard_jobs.append({
                "shard_id": s,
                "num_shards": eff_shards,
                "shard_tokens": shard_tokens,
                "domain_spec": domain_spec,
                "shard_mod_group": None,
                "pool_shard_idx": s,
                "pool_num_shards": eff_shards,
                "shard_dir_name": f"shard_{s:03d}",
            })
    else:
        pool_shard_counts = _allocate_v2_pool_shards(pool_targets, num_shards, is_small)
        text_doms_set = set(_text_domain_names(domain_spec))
        pool_specs = {
            "text": {d: domain_spec[d] for d in domain_spec if d in text_doms_set},
            "vision": {"vision": domain_spec["vision"]} if "vision" in domain_spec else {},
            "audio": {"audio": domain_spec["audio"]} if "audio" in domain_spec else {},
        }
        pool_group_ids = {"text": MOD_GROUP_TEXT, "vision": MOD_GROUP_VISION, "audio": MOD_GROUP_AUDIO}
        g_sid = 0
        for pname in ("text", "vision", "audio"):
            n_p_shards = pool_shard_counts.get(pname, 0)
            if n_p_shards <= 0:
                continue
            p_tok = int(pool_targets[pname])
            per_s_tok = max(1, p_tok // n_p_shards)
            for ps in range(n_p_shards):
                shard_jobs.append({
                    "shard_id": g_sid,
                    "num_shards": sum(pool_shard_counts.values()),
                    "shard_tokens": per_s_tok,
                    "domain_spec": pool_specs[pname],
                    "shard_mod_group": pool_group_ids[pname],
                    "pool_shard_idx": ps,
                    "pool_num_shards": n_p_shards,
                    "shard_dir_name": f"shard_{pname}_{ps:03d}",
                })
                g_sid += 1
        eff_shards = len(shard_jobs)

    eff_workers = int(workers) if workers is not None else min(eff_shards, max(1, min(8, os.cpu_count() or 4)))
    eff_workers = max(1, min(eff_workers, eff_shards))

    t_all = time.perf_counter()
    bucket_files, skipped_metadata_files = prefilter_mm_bucket_files(
        raw_root, domain_spec=domain_spec, max_workers=max(1, eff_workers)
    )
    n_buckets_total = sum(len(dict(s["buckets"])) for s in domain_spec.values())
    print(
        f"[mm-prep] Schema 预检完成 (format=v{fv})：{n_buckets_total} 桶扫描就绪，跳过纯元数据分片 {len(skipped_metadata_files)} 个",
        flush=True,
    )
    if fv == MM_FORMAT_VERSION:
        print(
            f"[mm-prep] v2 独立三模态池目标 text={pool_targets['text']:,} | vis={pool_targets['vision']:,} | "
            f"aud={pool_targets['audio']:,} | 共 {eff_shards} 分片 | max_chunk={eff_max_chunk_tokens} | "
            f"workers={eff_workers} | 输出 {out_dir}",
            flush=True,
        )
    else:
        print(
            f"[mm-prep] v1 目标 {eff_total_tokens:,} tok | {eff_shards} 分片 | "
            f"max_chunk={eff_max_chunk_tokens} | workers={eff_workers} | 输出 {out_dir}",
            flush=True,
        )

    results: list[dict[str, Any]] = []
    if eff_workers == 1:
        for job in shard_jobs:
            res = _build_one_mm_shard(
                job["shard_id"],
                job["num_shards"],
                job["shard_tokens"],
                bucket_files,
                str(out_dir),
                tok_kind,
                tok_dir_str,
                bool(overwrite),
                job["domain_spec"],
                int(seed),
                eff_max_doc_chars,
                eff_max_chunk_tokens,
                int(max_chunks_per_doc),
                int(reservoir_size),
                eff_mm_reservoir,
                float(l_bar),
                eff_max_pixels,
                eff_max_video_pixels,
                eff_video_clip_s,
                eff_max_clips,
                format_version=fv,
                shard_mod_group=job["shard_mod_group"],
                pool_shard_idx=job["pool_shard_idx"],
                pool_num_shards=job["pool_num_shards"],
                shard_dir_name=job["shard_dir_name"],
                global_dom_to_id=global_dom_to_id,
                resume_text=bool(resume_text),
            )
            results.append(res)
            print(
                f"  [{len(results)}/{eff_shards}] {res['dir']} | {res['tokens']:,} tok | "
                f"vis={res['vis_patches']:,} aud={res['aud_mels']:,} | "
                f"{res['disk_bytes'] / (1024 * 1024):.2f} MB | {res['dt_s']:.1f}s",
                flush=True,
            )
    else:
        ex = ProcessPoolExecutor(max_workers=eff_workers)
        try:
            futs = {
                ex.submit(
                    _build_one_mm_shard,
                    job["shard_id"],
                    job["num_shards"],
                    job["shard_tokens"],
                    bucket_files,
                    str(out_dir),
                    tok_kind,
                    tok_dir_str,
                    bool(overwrite),
                    job["domain_spec"],
                    int(seed),
                    eff_max_doc_chars,
                    eff_max_chunk_tokens,
                    int(max_chunks_per_doc),
                    int(reservoir_size),
                    eff_mm_reservoir,
                    float(l_bar),
                    eff_max_pixels,
                    eff_max_video_pixels,
                    eff_video_clip_s,
                    eff_max_clips,
                    format_version=fv,
                    shard_mod_group=job["shard_mod_group"],
                    pool_shard_idx=job["pool_shard_idx"],
                    pool_num_shards=job["pool_num_shards"],
                    shard_dir_name=job["shard_dir_name"],
                    global_dom_to_id=global_dom_to_id,
                    resume_text=bool(resume_text),
                ): job["shard_id"]
                for job in shard_jobs
            }
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print(
                    f"  [{len(results)}/{eff_shards}] {res['dir']} | {res['tokens']:,} tok | "
                    f"vis={res['vis_patches']:,} aud={res['aud_mels']:,} | "
                    f"{res['disk_bytes'] / (1024 * 1024):.2f} MB | {res['dt_s']:.1f}s",
                    flush=True,
                )
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)

    results.sort(key=lambda r: int(r["shard"]))
    if any(r["skipped"] for r in results):
        raise RuntimeError(
            "检测到部分分片未重编（skipped=True），无法产出完整五道门禁审计；请携带 --overwrite 重编。"
        )

    total_tok = sum(int(r["tokens"]) for r in results)
    total_docs = sum(int(r["docs"]) for r in results)
    total_vis = sum(int(r["vis_patches"]) for r in results)
    total_aud = sum(int(r["aud_mels"]) for r in results)

    mod_sum = {"text": 0, "vis": 0, "aud": 0}
    dom_sum = {dom: 0 for dom in domain_spec}
    bkt_sum: dict[str, int] = {}
    filtered_by_reason: dict[str, int] = {}
    for r in results:
        mt = r.get("modality_tokens") or {}
        for k in mod_sum:
            mod_sum[k] += int(mt.get(k, 0))
        for dom, v in (r.get("by_domain") or {}).items():
            dom_sum[dom] = dom_sum.get(dom, 0) + int(v)
        for b, v in (r.get("by_bucket") or {}).items():
            bkt_sum[b] = bkt_sum.get(b, 0) + int(v)
        for reason, cnt in (r.get("filtered_by_reason") or {}).items():
            filtered_by_reason[reason] = filtered_by_reason.get(reason, 0) + int(cnt)

    filtered_low_entropy_docs = int(sum(filtered_by_reason.values()))
    integrity = _verify_mm_binary_integrity(out_dir, results, format_version=fv)

    if fv == MM_FORMAT_VERSION:
        gate_passed, audit, val_cut = _audit_v2_independent_pools(
            results,
            domain_spec=domain_spec,
            pool_targets=pool_targets,
            max_chunk_tokens=eff_max_chunk_tokens,
            val_fraction=float(val_fraction),
            seq_len=eff_seq_len,
            eval_batches=int(eval_batches),
            train_window=int(train_window),
            skipped_metadata_files=skipped_metadata_files,
            filtered_low_entropy_docs=filtered_low_entropy_docs,
            filtered_by_reason=filtered_by_reason,
        )
    else:
        gate_passed, audit = pm.audit_corpus_mix(
            results,
            domain_spec=domain_spec,
            max_chunk_tokens=eff_max_chunk_tokens,
            val_fraction=float(val_fraction),
            seq_len=eff_seq_len,
            eval_batches=int(eval_batches),
            eval_batch_rows=EVAL_BATCH_ROWS,
            train_window=int(train_window),
            skipped_metadata_files=skipped_metadata_files,
            filtered_low_entropy_docs=filtered_low_entropy_docs,
            filtered_by_reason=filtered_by_reason,
        )
        val_cut = audit["val_cut"]

    audit["multimodal_integrity"] = integrity

    shard_entries = []
    for r in results:
        entry: dict[str, Any] = {
            "shard": int(r["shard"]),
            "dir": str(r["dir"]),
            "format_version": int(fv),
            "tokens": int(r["tokens"]),
            "docs": int(r["docs"]),
            "vis_patches": int(r["vis_patches"]),
            "aud_mels": int(r["aud_mels"]),
            "modality_tokens": r["modality_tokens"],
            "files": r["files"],
        }
        if r.get("mod_group") is not None:
            entry["mod_group"] = r["mod_group"]
        if "val_start_doc_local" in r:
            entry["val_start_doc_local"] = int(r["val_start_doc_local"])
        shard_entries.append(entry)

    shards_index = {
        "version": int(fv),
        "format": MM_FORMAT_NAME,
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "control_tokens": {
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
            "pad_id": PAD_ID,
            "frame_s_id": FRAME_S_ID,
            "frame_e_id": FRAME_E_ID,
            "audio_s_id": AUDIO_S_ID,
            "audio_e_id": AUDIO_E_ID,
            "im_start_id": IM_START_ID,
            "im_end_id": IM_END_ID,
            "vid_s_id": VID_S_ID,
            "vid_e_id": VID_E_ID,
            "vis_placeholder_id": VIS_PLACEHOLDER_ID,
            "aud_placeholder_id": AUD_PLACEHOLDER_ID,
        },
        "total_tokens": int(total_tok),
        "total_docs": int(total_docs),
        "total_vis_patches": int(total_vis),
        "total_aud_mels": int(total_aud),
        "val_cut": val_cut,
        "shards": shard_entries,
    }

    shards_path = out_dir / "shards.json"
    tmp_s = shards_path.with_name(shards_path.name + ".tmp")
    tmp_s.write_text(json.dumps(shards_index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_s, shards_path)

    total_disk_bytes = int(integrity["total_disk_bytes"])
    disk_bytes_by_pool = (
        {
            p: sum(int(r.get("disk_bytes", 0)) for r in results if r.get("mod_group") == p)
            for p in ("text", "vision", "audio")
        }
        if fv == MM_FORMAT_VERSION
        else {"mixed": total_disk_bytes}
    )
    pool_tokens_actual = (
        {
            p: sum(int(r["tokens"]) for r in results if r.get("mod_group") == p)
            for p in ("text", "vision", "audio")
        }
        if fv == MM_FORMAT_VERSION
        else {}
    )

    val_tok_total = int(val_cut.get("val_tokens", 0))
    train_tok_total = int(val_cut.get("train_tokens", max(0, total_tok - val_tok_total)))

    manifest = {
        "format": MM_FORMAT_NAME,
        "format_version": int(fv),
        "preset": preset,
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "bos_id": int(tok.bos_id),
        "total_tokens": int(total_tok),
        "train_tokens": train_tok_total,
        "val_tokens": val_tok_total,
        "total_docs": int(total_docs),
        "total_vis_patches": int(total_vis),
        "total_aud_mels": int(total_aud),
        "shards": len(results),
        "disk_bytes": total_disk_bytes,
        "disk_gb": round(total_disk_bytes / (1024.0 ** 3), 4),
        "disk_bytes_by_pool": disk_bytes_by_pool,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "gate_passed": bool(gate_passed and integrity["passed"]),
        "by_domain": dom_sum,
        "domain_pct": {
            dom: round(100.0 * v / max(1, total_tok), 2) for dom, v in dom_sum.items()
        },
        "modality_tokens": mod_sum,
        "modality_pct": {
            k: round(100.0 * v / max(1, total_tok), 2) for k, v in mod_sum.items()
        },
        "by_bucket": bkt_sum,
        "skipped_metadata_files": skipped_metadata_files,
        "filtered_low_entropy_docs": int(sum(filtered_by_reason.values())),
        "filtered_by_reason": filtered_by_reason,
        "doc_len_percentiles": audit["decontamination_audit"]["doc_len_percentiles"],  # type: ignore[index]
        "config": {
            "format_version": int(fv),
            "preset": preset,
            "seed": int(seed),
            "max_doc_chars": eff_max_doc_chars,
            "max_chunk_tokens": eff_max_chunk_tokens,
            "max_chunks_per_doc": int(max_chunks_per_doc),
            "max_pixels": eff_max_pixels,
            "max_video_pixels": eff_max_video_pixels,
            "video_clip_seconds": eff_video_clip_s,
            "max_clips_per_video": eff_max_clips,
            "reservoir_size": int(reservoir_size),
            "mm_reservoir_size": eff_mm_reservoir,
            "l_bar": float(l_bar),
            "val_fraction": float(val_fraction),
            "seq_len": eff_seq_len,
            "eval_batches": int(eval_batches),
            "train_window_tokens": int(train_window),
        },
        "audit": audit,
    }
    if fv == MM_FORMAT_VERSION:
        manifest["pool_targets"] = pool_targets
        manifest["pool_tokens"] = pool_tokens_actual
        manifest["sampling_ratios"] = audit["sampling_ratios"]
        manifest["audio_quant"] = {"dtype": "uint8", "qmin": AUDIO_MEL_QMIN, "qmax": AUDIO_MEL_QMAX}

    manifest_path = out_dir / "mix_manifest.json"
    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)

    print(
        f"[mm-prep] 完成 (v{fv})：{total_tok:,} tok ({total_docs:,} doc) | "
        f"vis={total_vis:,} aud={total_aud:,} | 体积 {total_disk_bytes / (1024 * 1024):.2f} MB | "
        f"耗时 {manifest['elapsed_s']}s | gate_passed={manifest['gate_passed']}",
        flush=True,
    )
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="生成 Loop-Omni v0.3.0 全原生多模态高速二进制语料分片与五道门禁审计"
    )
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--tokenizer-kind", default="bpe", choices=["bpe", "byte"])
    parser.add_argument(
        "--out",
        default=str(PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.3.0-50b-mm"),
    )
    parser.add_argument(
        "--mix-profile",
        default="v030",
        choices=sorted(MIX_PROFILES.keys()),
        help="语料配比方案：v030 (经典20桶) 或 v040-books (27桶，含18%%文本/10.44%%全局长书与现代教材)",
    )
    parser.add_argument("--format-version", type=int, default=MM_FORMAT_VERSION, choices=[1, 2])
    parser.add_argument("--preset", default=None, choices=["50b-compact"])
    parser.add_argument("--text-tokens", type=int, default=None)
    parser.add_argument("--vis-tokens", type=int, default=None)
    parser.add_argument("--aud-tokens", type=int, default=None)
    parser.add_argument("--total-tokens", type=int, default=50_000_000_000)
    parser.add_argument("--limit-tokens", type=int, default=None, help="截断总 token 数（如 3000000 冒烟）")
    parser.add_argument("--shards", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-doc-chars", type=int, default=None)
    parser.add_argument("--max-chunk-tokens", type=int, default=None)
    parser.add_argument("--max-chunks-per-doc", type=int, default=8)
    parser.add_argument("--reservoir-size", type=int, default=256)
    parser.add_argument("--mm-reservoir-size", type=int, default=None)
    parser.add_argument("--l-bar", type=float, default=1024.0)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--train-window", type=int, default=32_768)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--max-video-pixels", type=int, default=None)
    parser.add_argument("--video-clip-seconds", type=float, default=None)
    parser.add_argument("--max-clips-per-video", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume-text",
        action="store_true",
        help="v2 模式下校验并无损复用已落盘的完整 shard_text_*（仅重编缺失片与视听片）",
    )
    args = parser.parse_args(argv)

    tok_dir: Path | None = None
    if args.tokenizer_kind == "bpe":
        tok_dir = Path(args.tokenizer)
        if not tok_dir.is_absolute():
            tok_dir = PROJECT_ROOT / tok_dir

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    target_tokens = int(args.limit_tokens) if args.limit_tokens is not None else int(args.total_tokens)

    manifest = build_mm_corpus(
        raw_root=Path(args.raw_root),
        out_dir=out_dir,
        tok_kind=args.tokenizer_kind,
        tok_dir=tok_dir,
        total_tokens=target_tokens,
        num_shards=args.shards,
        workers=args.workers,
        overwrite=args.overwrite,
        domain_spec=MIX_PROFILES[args.mix_profile],
        seed=args.seed,
        max_doc_chars=args.max_doc_chars,
        max_chunk_tokens=args.max_chunk_tokens,
        max_chunks_per_doc=args.max_chunks_per_doc,
        reservoir_size=args.reservoir_size,
        mm_reservoir_size=args.mm_reservoir_size,
        l_bar=args.l_bar,
        val_fraction=args.val_fraction,
        seq_len=args.seq_len,
        eval_batches=args.eval_batches,
        train_window=args.train_window,
        max_pixels=args.max_pixels,
        max_video_pixels=args.max_video_pixels,
        video_clip_seconds=args.video_clip_seconds,
        max_clips_per_video=args.max_clips_per_video,
        format_version=args.format_version,
        preset=args.preset,
        text_tokens=args.text_tokens,
        vis_tokens=args.vis_tokens,
        aud_tokens=args.aud_tokens,
        resume_text=args.resume_text,
    )

    if not manifest["gate_passed"]:
        failed = manifest["audit"]["failed_gates"]
        raise SystemExit(
            f"五道强制门禁校验失败（gate_passed=False），未通过项：{failed}；"
            f"详见 {out_dir / 'mix_manifest.json'}"
        )


if __name__ == "__main__":
    main()
