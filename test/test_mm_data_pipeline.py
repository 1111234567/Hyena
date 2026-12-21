# -*- coding: utf-8 -*-
"""Loop-Omni v0.3.0 全原生多模态预处理与高速二进制 DataLoader 单测。

覆盖契约 C 全部核心条款：
1. SuperBPE-64k 控制槽与逻辑别名 (<vid_s>=65303, <vid_e>=65304) 校验；
2. 图像预处理（原生宽高比、max_pixels 护栏、右/下 16 倍数零填充、未模糊原生 patch）；
3. 离线鲁棒视频差分门（§3.1.2：2 FPS 基础 / 8 FPS 上限、2×2 检测平滑、全局亮度/对比度
   漂移消除、4×4 子块 MAD max、滞回双阈值、>50% 升关键帧、4s 强制关键帧、最大沉默年龄、
   100% 未模糊原生像素回送）；
4. 音频预处理（16 kHz 重采样、10ms 80-bin Log-Mel、[N_aud, 80, 8] float16）；
5. 端到端六域合成语料（含真 PNG/MP4/MP3 内存编码）预处理 + 五道门禁通过 + 严格掩码；
6. MMShardedDataset / MMBatchPrefetcher 契约张量、1:1 映射不变量、每微批三模态均衡、
   DDP 多卡无重叠分片、精确断点恢复、CUDA 异步预取与线程/mmap 清理；
7. 如本地真实冒烟语料 data/derived/loop-omni-v0.3.0-smoke-mm 已落盘，同步端到端验收。
"""
from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
import tarfile
import threading
import time

import av
import numpy as np
from PIL import Image, ImageDraw
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts import prepare_v030_50b_corpus as prep
from src.mm_dataloader import (
    AUD_PLACEHOLDER_ID,
    AUDIO_E_ID,
    AUDIO_S_ID,
    BOS_ID,
    EOS_ID,
    FRAME_E_ID,
    FRAME_S_ID,
    IGNORE_INDEX,
    IM_END_ID,
    IM_START_ID,
    MM_FORMAT_VERSION,
    MMBatchPrefetcher,
    MMShardedDataset,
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
    dequantize_audio_mels_f16,
    load_mm_shards_index,
    quantize_audio_mels_u8,
    take_mm_eval_batches,
)
from src.tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPERBPE_DIR = PROJECT_ROOT / "assets" / "tokenizer" / "superbpe-64k"
SMOKE_MM_DIR = PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.3.0-smoke-mm"


# ---------------------------------------------------------------------------
# 合成多模态编码工具（纯内存生成 PNG / MP4 / MP3）
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_mp4_bytes(
    frames_rgb: list[np.ndarray],
    fps: int = 8,
    *,
    with_audio: bool = True,
) -> bytes:
    h, w, _ = frames_rgb[0].shape
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        vstream = container.add_stream("mpeg4", rate=fps)
        vstream.cctx.width = w
        vstream.cctx.height = h
        vstream.cctx.pix_fmt = "yuv420p"

        astream = None
        if with_audio:
            astream = container.add_stream("aac", rate=16000)
            astream.cctx.layout = "mono"

        for i, rgb in enumerate(frames_rgb):
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vf.pts = i
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)

        if astream is not None:
            dur_s = len(frames_rgb) / float(fps)
            n_samp = int(round(dur_s * 16000))
            t = np.arange(n_samp, dtype=np.float32) / 16000.0
            pcm = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            # fltp mono
            step = 1024
            pts = 0
            for off in range(0, len(pcm), step):
                seg = pcm[off : off + step]
                af = av.AudioFrame.from_ndarray(seg[None, :], format="fltp", layout="mono")
                af.sample_rate = 16000
                af.pts = pts
                pts += len(seg)
                for pkt in astream.encode(af):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)
    return buf.getvalue()


def _make_mp3_bytes(duration_s: float = 1.6, sr_in: int = 24000, freq: float = 520.0) -> bytes:
    buf = io.BytesIO()
    n_samp = int(round(duration_s * sr_in))
    t = np.arange(n_samp, dtype=np.float32) / float(sr_in)
    pcm = (0.4 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    with av.open(buf, mode="w", format="mp3") as container:
        astream = container.add_stream("mp3", rate=sr_in)
        astream.cctx.layout = "mono"
        step = 1152
        pts = 0
        for off in range(0, len(pcm), step):
            seg = pcm[off : off + step]
            af = av.AudioFrame.from_ndarray(seg[None, :], format="fltp", layout="mono")
            af.sample_rate = sr_in
            af.pts = pts
            pts += len(seg)
            for pkt in astream.encode(af):
                container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)
    return buf.getvalue()


def _assert_contract_batch(batch: dict[str, torch.Tensor], B: int, T: int) -> None:
    expected_keys = {
        "tokens", "targets", "doc_id", "frame_id", "modality_id",
        "t_phys", "h_pos", "w_pos", "vision_patches", "audio_mels", "audio_seg_id",
    }
    assert set(batch.keys()) == expected_keys

    assert batch["tokens"].shape == (B, T) and batch["tokens"].dtype == torch.int64
    assert batch["targets"].shape == (B, T) and batch["targets"].dtype == torch.int64
    assert batch["doc_id"].shape == (B, T) and batch["doc_id"].dtype == torch.int32
    assert batch["frame_id"].shape == (B, T) and batch["frame_id"].dtype == torch.int32
    assert batch["modality_id"].shape == (B, T) and batch["modality_id"].dtype == torch.uint8
    assert batch["t_phys"].shape == (B, T) and batch["t_phys"].dtype == torch.float32
    assert batch["h_pos"].shape == (B, T) and batch["h_pos"].dtype == torch.int32
    assert batch["w_pos"].shape == (B, T) and batch["w_pos"].dtype == torch.int32

    mod = batch["modality_id"]
    n_vis = int((mod == MODALITY_VISION).sum().item())
    n_aud = int((mod == MODALITY_AUDIO).sum().item())

    vp = batch["vision_patches"]
    am = batch["audio_mels"]
    asid = batch["audio_seg_id"]

    assert vp.shape == (n_vis, 3, 16, 16) and vp.dtype == torch.uint8
    assert am.shape == (n_aud, 80, 8) and am.dtype == torch.float16
    assert asid.shape == (n_aud,) and asid.dtype == torch.int32
    if n_aud > 0:
        assert torch.isfinite(am.float()).all()

    # 所有非文本模态位置 targets 必须严格为 -100
    assert torch.all(batch["targets"][mod != MODALITY_TEXT] == IGNORE_INDEX)
    # 视觉 token 必有非负 frame_id (0, 1, 2, ...)；非视觉 token (文本/音频/控制槽) 统一为 -1
    if n_vis > 0:
        assert torch.all(batch["frame_id"][mod == MODALITY_VISION] >= 0)
    assert torch.all(batch["frame_id"][mod != MODALITY_VISION] == NON_FRAME_ID)


# ---------------------------------------------------------------------------
# 1. 控制槽 ID 与逻辑别名校验
# ---------------------------------------------------------------------------

def test_superbpe_control_slots_and_aliases():
    if not SUPERBPE_DIR.is_dir():
        pytest.skip("superbpe-64k tokenizer not present")
    tok = load_tokenizer("bpe", SUPERBPE_DIR)
    assert tok.vocab_size == 65536
    assert tok.special_to_id["<|bos|>"] == BOS_ID == 65280
    assert tok.special_to_id["<|eos|>"] == EOS_ID == 65281
    assert tok.special_to_id["<|pad|>"] == PAD_ID == 65282
    assert tok.special_to_id["<frame_s>"] == FRAME_S_ID == 65291
    assert tok.special_to_id["<frame_e>"] == FRAME_E_ID == 65292
    assert tok.special_to_id["<audio_s>"] == AUDIO_S_ID == 65293
    assert tok.special_to_id["<audio_e>"] == AUDIO_E_ID == 65294
    assert tok.special_to_id["<im_start>"] == IM_START_ID == 65295
    assert tok.special_to_id["<im_end>"] == IM_END_ID == 65296
    # 逻辑别名绑定在 <|ctrl_023|> / <|ctrl_024|>，绝不篡改原始字符串
    assert tok.special_to_id["<|ctrl_023|>"] == VID_S_ID == 65303
    assert tok.special_to_id["<|ctrl_024|>"] == VID_E_ID == 65304
    assert tok.special_to_id["<|ctrl_025|>"] == VIS_PLACEHOLDER_ID == 65305
    assert tok.special_to_id["<|ctrl_026|>"] == AUD_PLACEHOLDER_ID == 65306


# ---------------------------------------------------------------------------
# 2. 图像预处理测试（宽高比、max_pixels、右/下 16 倍数填充、未模糊原像素）
# ---------------------------------------------------------------------------

def test_image_preprocess_aspect_pad16_and_unblurred():
    # 非 16 倍数尺寸 50x35 (35 高, 50 宽)，应右/下补 0 至 48x64 -> 3x4 = 12 patches
    rng = np.random.default_rng(7)
    raw = rng.integers(10, 240, size=(35, 50, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(raw, mode="RGB").save(buf, format="PNG")

    patches, h_pos, w_pos, (hp, wp) = prep.preprocess_image(buf.getvalue(), max_pixels=512 * 512)
    assert (hp, wp) == (48, 64)
    assert patches.shape == (12, 3, 16, 16) and patches.dtype == np.uint8
    assert h_pos.tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    assert w_pos.tolist() == [0, 1, 2, 3] * 3

    # 验证还原画布左上角 [0:35, 0:50] 与原始像素逐位一致（无缩放模糊），右下 pad 区全 0
    recon = patches.reshape(3, 4, 3, 16, 16).transpose(0, 3, 1, 4, 2).reshape(48, 64, 3)
    assert np.array_equal(recon[:35, :50], raw)
    assert np.all(recon[35:, :] == 0)
    assert np.all(recon[:, 50:] == 0)

    # 超大图像受 max_pixels 护栏约束并保留原生宽高比 (2:1)
    big = _make_png_bytes(1600, 800, seed=11)
    p2, _, _, (hp2, wp2) = prep.preprocess_image(big, max_pixels=65536)  # ~256x256 -> ~362x181
    assert hp2 % 16 == 0 and wp2 % 16 == 0
    assert (wp2 / hp2) == pytest.approx(2.0, abs=0.2)
    assert len(p2) <= (65536 // 256) + 64


# ---------------------------------------------------------------------------
# 3. 离线鲁棒视频差分门测试（§3.1.2 全条款）
# ---------------------------------------------------------------------------

def test_video_event_gate_rules_strict():
    # 构造 64x64 (4x4 = 16 个 16x16 patch) 纹理背景，避免全局 std=0
    rng = np.random.default_rng(123)
    base_img = rng.integers(40, 180, size=(64, 64, 3), dtype=np.uint8)

    # (a) 全局亮度与对比度渐漂：整帧变亮变对比，不应误报触发差分帧
    frames_drift = [base_img]
    ts_drift = [0.0]
    for k in range(1, 7):  # 0.5s .. 3.0s (<4s 强制关键帧间隔)
        drifted = np.clip(base_img.astype(np.float32) * (1.0 + 0.05 * k) + 15.0, 0, 255).astype(np.uint8)
        frames_drift.append(drifted)
        ts_drift.append(0.5 * k)

    ev_drift = prep.extract_video_event_patches(frames_drift, ts_drift)
    assert len(ev_drift) == 1 and ev_drift[0]["is_keyframe"] is True

    # (b) 小物体 4x4 变化 + 滞回 + 8 FPS 响应 + 4s 强制关键帧 + 未模糊原像素校验
    frames = []
    ts = []
    for idx in range(36):  # 0.0s .. 4.375s @ 8 FPS (0.125s 步长)
        t = idx * 0.125
        fr = base_img.copy()
        if idx == 4:  # t = 0.50s：仅 patch (1, 2) 内一块 4x4 亮斑变化
            fr[20:24, 36:40, :] = 255
        if idx == 8:  # t = 1.00s：>50% 区域发生切镜变化（上半幅 + 左半幅 > 9/16 patch）
            fr[:48, :48, :] = (255 - base_img[:48, :48, :])
        elif idx > 8:
            fr[:48, :48, :] = (255 - base_img[:48, :48, :])
        frames.append(fr)
        ts.append(t)

    evs = prep.extract_video_event_patches(frames, ts)
    # 0.0s 首帧关键帧
    assert evs[0]["is_keyframe"] is True and evs[0]["t_phys"] == pytest.approx(0.0)
    # 0.50s 仅触发了 (1, 2) 单个小变化 patch（或极少相邻平滑边缘）且非关键帧
    ev_small = [e for e in evs if abs(e["t_phys"] - 0.5) < 1e-4]
    assert len(ev_small) == 1
    assert ev_small[0]["is_keyframe"] is False
    coords = set(zip(ev_small[0]["h_pos"].tolist(), ev_small[0]["w_pos"].tolist()))
    assert (1, 2) in coords
    assert len(coords) <= 4
    # 验证送出 patch 100% 未经模糊：精确等于原图 frames[4] 的对应 16x16 块
    idx_12 = list(zip(ev_small[0]["h_pos"].tolist(), ev_small[0]["w_pos"].tolist())).index((1, 2))
    got_patch = ev_small[0]["patches"][idx_12].transpose(1, 2, 0)
    assert np.array_equal(got_patch, frames[4][16:32, 32:48])

    # 1.00s 触发 > 50% 升级为全量关键帧
    ev_cut = [e for e in evs if abs(e["t_phys"] - 1.0) < 1e-4]
    assert len(ev_cut) == 1 and ev_cut[0]["is_keyframe"] is True and len(ev_cut[0]["patches"]) == 16

    # 切镜 1.0s 起静止 4s -> 约 t=5.0s（若仅到 4.375s 则再补一帧到 5.0s）必插全量关键帧
    frames.append(frames[-1].copy())
    ts.append(5.0)
    evs2 = prep.extract_video_event_patches(frames, ts)
    assert any(e["is_keyframe"] and abs(e["t_phys"] - 5.0) < 1e-4 for e in evs2)


# ---------------------------------------------------------------------------
# 4. 音频解码与 10ms 80-bin Log-Mel -> [N_aud, 80, 8] float16 测试
# ---------------------------------------------------------------------------

def test_audio_decode_and_log_mel_80():
    mp3 = _make_mp3_bytes(duration_s=1.6, sr_in=24000, freq=600.0)
    wav = prep.decode_audio_bytes_to_16k_mono(mp3, max_seconds=10.0)
    assert wav.dtype == np.float32
    assert 22_000 <= len(wav) <= 28_000

    mels = prep.compute_log_mel_80(wav)
    assert mels.ndim == 3 and mels.shape[1:] == (80, 8)
    assert mels.dtype == np.float16
    assert 18 <= len(mels) <= 22
    assert np.all(np.isfinite(mels.astype(np.float32)))
    assert float(mels.astype(np.float32).std()) > 0.2


# ---------------------------------------------------------------------------
# 5. 端到端六域合成语料构建 + 五道门禁 + MMShardedDataset / Prefetcher 全契约测试
# ---------------------------------------------------------------------------

def _make_unique_text(prefix: str, i: int) -> str:
    return "\n\n".join(
        f"{prefix} sample={i:04d} para={p:02d} val={(i * 37 + p * 19) % 9973:04d} "
        f"hex={hex((i + 3) * (p + 11))}"
        for p in range(6)
    )


def _create_toy_mm_corpus(raw_root: Path) -> dict[str, dict[str, object]]:
    spec: dict[str, dict[str, object]] = {
        "zh": {"ratio": 0.232, "buckets": {"zh_b": 1.0}},
        "en": {"ratio": 0.174, "buckets": {"en_b": 1.0}},
        "code": {"ratio": 0.1044, "buckets": {"code_b": 1.0}},
        "math": {"ratio": 0.0696, "buckets": {"math_b": 1.0}},
        "vision": {
            "ratio": 0.27,
            "buckets": {"vision_finevision_ocr": 0.60, "video_finevideo": 0.40},
        },
        "audio": {
            "ratio": 0.15,
            "buckets": {"audio_emilia_en": 0.50, "audio_emilia_zh": 0.50},
        },
    }
    for dspec in spec.values():
        for b in dspec["buckets"]:  # type: ignore[union-attr]
            (raw_root / b).mkdir(parents=True, exist_ok=True)

    # 文本 4 域（含 1 个纯元数据 parquet 测试跳过，以及退化垃圾文本）
    pq.write_table(
        pa.table({"text": ["短"] + [_make_unique_text("中文科技段落测试", i) for i in range(360)]}),
        raw_root / "zh_b" / "part0.parquet",
    )
    with gzip.open(raw_root / "en_b" / "part0.jsonl.gz", "wt", encoding="utf-8") as fh:
        for i in range(360):
            fh.write(json.dumps({"text": _make_unique_text("English multimodal corpus", i)}) + "\n")
    pq.write_table(
        pa.table({
            "content": [
                "\n".join(
                    f"def fn_{i}_{k}(x_{k}):\n    return (x_{k} * {(i + 1) * (k + 3)}) + {k * 17 ^ i}"
                    for k in range(8)
                )
                for i in range(360)
            ]
        }),
        raw_root / "code_b" / "part0.parquet",
    )
    pq.write_table(
        pa.table({
            "text": [
                "\n".join(
                    f"Theorem {i}.{k}: Sum_{{m=1}}^{k + 2} m = {(k + 2) * (k + 3) // 2} + {i * 13 + k * 7}."
                    for k in range(8)
                )
                for i in range(360)
            ]
        }),
        raw_root / "math_b" / "part0.parquet",
    )
    pq.write_table(
        pa.table({"meta_only": ["x"], "sha": ["y"]}),
        raw_root / "math_b" / "metadata_only.parquet",
    )

    # 视觉 OCR
    png1 = _make_png_bytes(48, 36, seed=1)
    png2 = _make_png_bytes(64, 48, seed=2)
    vis_imgs = []
    vis_txts = []
    for i in range(420):
        vis_imgs.append([{"bytes": png1 if i % 2 == 0 else png2, "path": f"img_{i}.png"}])
        vis_txts.append([{"user": f"Read invoice item {i} and describe details?", "assistant": f"The recorded value for item {i} is {1000 + i} USD."}])
    pq.write_table(
        pa.table({"images": vis_imgs, "texts": vis_txts}),
        raw_root / "vision_finevision_ocr" / "part0.parquet",
    )

    # 视频 MP4（含音频与 Q&A）
    rng = np.random.default_rng(9)
    fr0 = rng.integers(30, 200, size=(48, 64, 3), dtype=np.uint8)
    fr1 = fr0.copy()
    fr1[16:32, 16:32] = 240
    mp4 = _make_mp4_bytes([fr0, fr0.copy(), fr1, fr1.copy(), fr0.copy(), fr0.copy()], fps=2, with_audio=True)
    vid_mp4s = [mp4] * 240
    vid_jsons = [
        {
            "duration_seconds": 3,
            "content_metadata": {
                "description": f"Synthetic clip {i} moving block across canvas.",
                "qAndA": [{"question": "What moved in the video?", "answer": f"Center bright block {i}."}],
            },
            "timecoded_text_to_speech": [{"start": "00:00:00.000", "end": "00:00:02.500", "text": f"Clip {i} narration."}],
        }
        for i in range(240)
    ]
    pq.write_table(
        pa.table({"mp4": vid_mp4s, "json": vid_jsons}),
        raw_root / "video_finevideo" / "part0.parquet",
    )

    # 音频 Emilia EN & ZH tar
    mp3_a = _make_mp3_bytes(duration_s=1.6, sr_in=16000, freq=440.0)
    mp3_b = _make_mp3_bytes(duration_s=1.6, sr_in=24000, freq=660.0)
    for bname, lang, mp3_bytes in [
        ("audio_emilia_en", "en", mp3_a),
        ("audio_emilia_zh", "zh", mp3_b),
    ]:
        tar_path = raw_root / bname / "part0.tar"
        with tarfile.open(tar_path, "w") as tf:
            for i in range(360):
                stem = f"{lang}_{i:04d}"
                jbytes = json.dumps({
                    "id": stem,
                    "text": f"{lang} spoken transcription sample index {i} with enough words for balance.",
                }).encode("utf-8")
                ti_j = tarfile.TarInfo(f"{stem}.json")
                ti_j.size = len(jbytes)
                tf.addfile(ti_j, io.BytesIO(jbytes))

                ti_m = tarfile.TarInfo(f"{stem}.mp3")
                ti_m.size = len(mp3_bytes)
                tf.addfile(ti_m, io.BytesIO(mp3_bytes))

    return spec


@pytest.fixture(scope="module")
def built_toy_mm_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("mm_toy")
    raw = root / "raw"
    out = root / "derived"
    spec = _create_toy_mm_corpus(raw)
    manifest = prep.build_mm_corpus(
        raw_root=raw,
        out_dir=out,
        tok_kind="bpe" if SUPERBPE_DIR.is_dir() else "byte",
        tok_dir=SUPERBPE_DIR if SUPERBPE_DIR.is_dir() else None,
        total_tokens=100_000,
        num_shards=4,
        workers=1,
        overwrite=True,
        domain_spec=spec,
        max_doc_chars=800,
        max_chunk_tokens=256,
        reservoir_size=32,
        mm_reservoir_size=16,
        l_bar=128.0,
        val_fraction=0.10,
        seq_len=128,
        eval_batches=6,
        train_window=4_096,
        max_pixels=64 * 64,
        max_video_pixels=64 * 48,
        video_clip_seconds=3.0,
    )
    assert manifest["gate_passed"] is True
    return out, manifest


def test_end_to_end_manifest_gates_and_no_tmp(built_toy_mm_dir):
    out, manifest = built_toy_mm_dir
    assert manifest["gate_passed"] is True
    assert "math_b/metadata_only.parquet" in manifest["skipped_metadata_files"]
    assert manifest["total_vis_patches"] > 0
    assert manifest["total_aud_mels"] > 0
    assert (out / "shards.json").is_file()
    assert (out / "mix_manifest.json").is_file()
    assert not list(out.glob("*.tmp"))


def test_mm_dataloader_contract_balancing_and_ddp_disjoint(built_toy_mm_dir):
    out, _ = built_toy_mm_dir
    # 1. 微批三模态均衡 + 1:1 映射不变量（含 B=1 极端情况）
    for B, T in [(2, 128), (1, 128)]:
        with MMShardedDataset(out, sequence_len=T, split="train", require_gate=True) as ds:
            for _ in range(12):
                batch = ds.next_batch(B)
                _assert_contract_batch(batch, B, T)
                mod = batch["modality_id"]
                assert int((mod == MODALITY_TEXT).sum()) > 0
                assert int((mod == MODALITY_VISION).sum()) > 0
                assert int((mod == MODALITY_AUDIO).sum()) > 0

    # 2. DDP 4-rank 无重叠分片验证
    rank_doc_sets = []
    for r in range(4):
        with MMShardedDataset(out, sequence_len=128, split="train", rank=r, world_size=4) as ds_r:
            assigned = ds_r.get_assigned_doc_keys()
            flat = {k for lst in assigned.values() for k in lst}
            assert len(flat) > 0
            rank_doc_sets.append(flat)
            b = ds_r.next_batch(2)
            _assert_contract_batch(b, 2, 128)
    for i in range(4):
        for j in range(i + 1, 4):
            assert rank_doc_sets[i].isdisjoint(rank_doc_sets[j])

    # 3. 验证集流固定评估切分
    with MMShardedDataset(out, sequence_len=128, split="val") as ds_val:
        eval1 = take_mm_eval_batches(ds_val, 2, 2)
        eval2 = take_mm_eval_batches(ds_val, 2, 2)
        assert torch.equal(eval1[0]["tokens"], eval2[0]["tokens"])
        assert torch.equal(eval1[0]["vision_patches"], eval2[0]["vision_patches"])


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_mm_prefetcher_cursor_resume_and_cleanup(built_toy_mm_dir, dev_name: str):
    out, _ = built_toy_mm_dir
    dev = torch.device(dev_name)
    before_threads = {t.ident for t in threading.enumerate()}

    with MMBatchPrefetcher(out, batch_size=2, sequence_len=128, split="train", device=dev, num_buffers=2) as loader:
        time.sleep(0.05)
        init_st = loader.state()
        assert init_st["batches_served"] == 0

        b0 = loader.next_batch()
        b1 = loader.next_batch()
        _assert_contract_batch({k: v.cpu() for k, v in b0.items()}, 2, 128)
        _assert_contract_batch({k: v.cpu() for k, v in b1.items()}, 2, 128)
        assert b0["tokens"].device.type == dev.type

        time.sleep(0.05)
        ckpt_st = loader.state()
        assert ckpt_st["batches_served"] == 2
        b2 = loader.next_batch()

    assert {t.ident for t in threading.enumerate()} <= before_threads

    # 从 ckpt_st 断点精确恢复，b2_resume 必须与 b2 逐位一致
    with MMBatchPrefetcher(out, batch_size=2, sequence_len=128, split="train", device=dev, num_buffers=2) as loader2:
        loader2.load_state(ckpt_st)
        b2_res = loader2.next_batch()
        for k in b2:
            assert torch.equal(b2[k].cpu(), b2_res[k].cpu()), f"恢复后字段 {k} 不一致"


# ---------------------------------------------------------------------------
# 6. 本地真实全模态冒烟分片验收（若已生成）
# ---------------------------------------------------------------------------

def test_real_smoke_corpus_if_present():
    if not (SMOKE_MM_DIR / "mix_manifest.json").is_file():
        pytest.skip("real smoke corpus not generated yet")
    manifest = json.loads((SMOKE_MM_DIR / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gate_passed"] is True
    assert manifest["total_vis_patches"] > 0
    assert manifest["total_aud_mels"] > 0
    assert len(manifest.get("by_bucket") or {}) == 20

    # 8 卡 DDP 在 4 分片真实冒烟集上仍严格无重叠
    rank_sets = []
    for r in range(8):
        with MMShardedDataset(
            SMOKE_MM_DIR, sequence_len=1024, split="train", rank=r, world_size=8
        ) as ds_r:
            flat = {k for lst in ds_r.get_assigned_doc_keys().values() for k in lst}
            assert len(flat) > 0
            rank_sets.append(flat)
    for i in range(8):
        for j in range(i + 1, 8):
            assert rank_sets[i].isdisjoint(rank_sets[j])

    with MMBatchPrefetcher(
        SMOKE_MM_DIR,
        batch_size=2,
        sequence_len=1024,
        split="train",
        device="cpu",
        num_buffers=2,
        require_gate=True,
    ) as loader:
        for _ in range(5):
            batch = loader.next_batch()
            _assert_contract_batch(batch, 2, 1024)
            mod = batch["modality_id"]
            assert int((mod == MODALITY_TEXT).sum()) > 0
            assert int((mod == MODALITY_VISION).sum()) > 0
            assert int((mod == MODALITY_AUDIO).sum()) > 0


# ---------------------------------------------------------------------------
# 7. MM_FORMAT_VERSION = 2 紧凑格式专项验证（体积压缩 >10x / 无损视频 / Q95 / 量化 / 轮转 / 8卡）
# ---------------------------------------------------------------------------

def _make_structured_ocr_png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    """生成贴近真实 OCR 文档的白底黑字结构化图像（用于真实测量 Q95 JPEG 压缩比与画质）。"""
    bg = (246 - (seed % 5), 245 - (seed % 4), 240 - (seed % 6))
    im = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([4, 4, width - 5, height - 5], outline=(60, 70, 90), width=1)
    y = 10
    line_idx = 0
    while y + 12 < height:
        draw.text((10, y), f"Doc#{seed:03d} L{line_idx:02d}: val={seed * 17 + line_idx}", fill=(20, 22, 28))
        y += 16
        line_idx += 1
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _create_realistic_compact_corpus(raw_root: Path) -> dict[str, dict[str, object]]:
    """构造含真实可压缩 OCR 文档、视频差分帧与音频的六域小样语料。"""
    spec: dict[str, dict[str, object]] = {
        "zh": {"ratio": 0.232, "buckets": {"zh_b": 1.0}},
        "en": {"ratio": 0.174, "buckets": {"en_b": 1.0}},
        "code": {"ratio": 0.1044, "buckets": {"code_b": 1.0}},
        "math": {"ratio": 0.0696, "buckets": {"math_b": 1.0}},
        "vision": {
            "ratio": 0.27,
            "buckets": {"vision_finevision_ocr": 0.60, "video_finevideo": 0.40},
        },
        "audio": {
            "ratio": 0.15,
            "buckets": {"audio_emilia_en": 0.50, "audio_emilia_zh": 0.50},
        },
    }
    for dspec in spec.values():
        for b in dspec["buckets"]:  # type: ignore[union-attr]
            (raw_root / b).mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.table({"text": [_make_unique_text("中文科技段落测试", i) for i in range(360)]}),
        raw_root / "zh_b" / "part0.parquet",
    )
    with gzip.open(raw_root / "en_b" / "part0.jsonl.gz", "wt", encoding="utf-8") as fh:
        for i in range(360):
            fh.write(json.dumps({"text": _make_unique_text("English multimodal corpus", i)}) + "\n")
    pq.write_table(
        pa.table({
            "content": [
                "\n".join(
                    f"def fn_{i}_{k}(x_{k}):\n    return (x_{k} * {(i + 1) * (k + 3)}) + {k * 17 ^ i}"
                    for k in range(8)
                )
                for i in range(360)
            ]
        }),
        raw_root / "code_b" / "part0.parquet",
    )
    pq.write_table(
        pa.table({
            "text": [
                "\n".join(
                    f"Theorem {i}.{k}: Sum_{{m=1}}^{k + 2} m = {(k + 2) * (k + 3) // 2} + {i * 13 + k * 7}."
                    for k in range(8)
                )
                for i in range(360)
            ]
        }),
        raw_root / "math_b" / "part0.parquet",
    )

    # 清晰结构化 OCR 文档（非随机白噪声）
    png_a = _make_structured_ocr_png_bytes(160, 128, seed=1)
    png_b = _make_structured_ocr_png_bytes(172, 118, seed=2)  # 非 16 倍数测试 pad16 + JPEG
    vis_imgs, vis_txts = [], []
    for i in range(320):
        vis_imgs.append([{"bytes": png_a if i % 2 == 0 else png_b, "path": f"ocr_{i}.png"}])
        vis_txts.append([{"user": f"Extract doc {i} line value?", "assistant": f"Item {i} value is {1000 + i}."}],)
    pq.write_table(
        pa.table({"images": vis_imgs, "texts": vis_txts}),
        raw_root / "vision_finevision_ocr" / "part0.parquet",
    )

    # 真实视频（含平滑背景 + 局部变化方块）
    yy, xx = np.mgrid[0:64, 0:80]
    base_v = np.stack([
        (60 + xx * 2).astype(np.uint8),
        (50 + yy * 2).astype(np.uint8),
        np.full((64, 80), 110, dtype=np.uint8),
    ], axis=-1)
    fr1 = base_v.copy()
    fr1[16:32, 32:48, :] = 235
    mp4 = _make_mp4_bytes([base_v, base_v.copy(), fr1, fr1.copy(), base_v.copy(), base_v.copy()], fps=2, with_audio=True)
    pq.write_table(
        pa.table({
            "mp4": [mp4] * 220,
            "json": [
                {
                    "duration_seconds": 3,
                    "content_metadata": {
                        "description": f"Realistic clip {i} with moving region.",
                        "qAndA": [{"question": "What changed?", "answer": f"Top patch {i}."}],
                    },
                    "timecoded_text_to_speech": [{"start": "00:00:00.000", "end": "00:00:02.500", "text": f"Clip {i} speech."}],
                }
                for i in range(220)
            ],
        }),
        raw_root / "video_finevideo" / "part0.parquet",
    )

    mp3_a = _make_mp3_bytes(duration_s=1.2, sr_in=16000, freq=440.0)
    mp3_b = _make_mp3_bytes(duration_s=1.2, sr_in=24000, freq=660.0)
    for bname, lang, mp3_bytes in [("audio_emilia_en", "en", mp3_a), ("audio_emilia_zh", "zh", mp3_b)]:
        tar_path = raw_root / bname / "part0.tar"
        with tarfile.open(tar_path, "w") as tf:
            for i in range(460):
                stem = f"{lang}_{i:04d}"
                jb = json.dumps({"id": stem, "text": f"{lang} spoken audio sample {i} transcription."}).encode("utf-8")
                ti_j = tarfile.TarInfo(f"{stem}.json")
                ti_j.size = len(jb)
                tf.addfile(ti_j, io.BytesIO(jb))
                ti_m = tarfile.TarInfo(f"{stem}.mp3")
                ti_m.size = len(mp3_bytes)
                tf.addfile(ti_m, io.BytesIO(mp3_bytes))

    return spec


def _create_full_20bucket_compact_corpus(raw_root: Path) -> None:
    """按默认 MM_DOMAIN_SPEC 20 桶生成紧凑测试原始语料，供 CLI prep.main 端到端验收。"""
    for dom, dspec in prep.MM_DOMAIN_SPEC.items():
        buckets = dict(dspec["buckets"])  # type: ignore[arg-type]
        for b in buckets:
            bdir = raw_root / b
            bdir.mkdir(parents=True, exist_ok=True)
            if dom in ("zh", "en", "code", "math"):
                if dom == "zh":
                    rows = [_make_unique_text(f"中文语料_{b}", i) for i in range(120)]
                elif dom == "en":
                    rows = [_make_unique_text(f"English_{b}", i) for i in range(120)]
                elif dom == "code":
                    rows = ["\n".join(f"def f_{b}_{i}_{k}(x): return x + {k}" for k in range(8)) for i in range(120)]
                else:
                    rows = ["\n".join(f"Eq {b}_{i}.{k}: x^2 + {k}x = {i}" for k in range(8)) for i in range(120)]
                pq.write_table(pa.table({"text": rows}), bdir / "part0.parquet")

    png_a = _make_structured_ocr_png_bytes(160, 128, seed=1)
    pq.write_table(
        pa.table({
            "images": [[{"bytes": png_a, "path": f"o_{i}.png"}] for i in range(120)],
            "texts": [[{"user": f"OCR {i}?", "assistant": f"Line {i} OK."}] for i in range(120)],
        }),
        raw_root / "vision_finevision_ocr" / "part0.parquet",
    )

    yy, xx = np.mgrid[0:64, 0:80]
    base_v = np.stack([(60 + xx * 2).astype(np.uint8), (50 + yy * 2).astype(np.uint8), np.full((64, 80), 110, dtype=np.uint8)], axis=-1)
    fr1 = base_v.copy()
    fr1[16:32, 32:48, :] = 235
    mp4 = _make_mp4_bytes([base_v, base_v.copy(), fr1, fr1.copy()], fps=2, with_audio=True)
    pq.write_table(
        pa.table({
            "mp4": [mp4] * 100,
            "json": [
                {"duration_seconds": 2, "content_metadata": {"description": f"Clip {i}"}}
                for i in range(100)
            ],
        }),
        raw_root / "video_finevideo" / "part0.parquet",
    )

    mp3_a = _make_mp3_bytes(duration_s=1.2, sr_in=16000, freq=440.0)
    for bname, lang in [("audio_emilia_en", "en"), ("audio_emilia_zh", "zh")]:
        tar_path = raw_root / bname / "part0.tar"
        with tarfile.open(tar_path, "w") as tf:
            for i in range(120):
                stem = f"{lang}_{i:04d}"
                jb = json.dumps({"id": stem, "text": f"{lang} clip {i} transcript text."}).encode("utf-8")
                ti_j = tarfile.TarInfo(f"{stem}.json")
                ti_j.size = len(jb)
                tf.addfile(ti_j, io.BytesIO(jb))
                ti_m = tarfile.TarInfo(f"{stem}.mp3")
                ti_m.size = len(mp3_a)
                tf.addfile(ti_m, io.BytesIO(mp3_a))


def test_v2_compact_vs_v1_disk_reduction_and_backward_compat(tmp_path):
    """实测 v2 紧凑格式（按 50b-compact 同比例缩样）相对 v1 裸存体积缩小 > 10x，且 v1/v2 均可正常读回。"""
    raw = tmp_path / "raw"
    out_v1 = tmp_path / "derived_v1"
    out_v2 = tmp_path / "derived_v2"
    spec = _create_realistic_compact_corpus(raw)

    tok_kind = "bpe" if SUPERBPE_DIR.is_dir() else "byte"
    tok_dir = SUPERBPE_DIR if SUPERBPE_DIR.is_dir() else None

    m_v1 = prep.build_mm_corpus(
        raw_root=raw,
        out_dir=out_v1,
        tok_kind=tok_kind,
        tok_dir=tok_dir,
        total_tokens=90_000,
        num_shards=4,
        workers=1,
        overwrite=True,
        domain_spec=spec,
        max_doc_chars=800,
        max_chunk_tokens=256,
        reservoir_size=32,
        mm_reservoir_size=16,
        l_bar=128.0,
        val_fraction=0.10,
        seq_len=128,
        eval_batches=6,
        train_window=4_096,
        max_pixels=192 * 192,
        max_video_pixels=80 * 64,
        video_clip_seconds=3.0,
        format_version=1,
    )
    assert m_v1["gate_passed"] is True

    # v2 按 50b-compact 等比缩放（30B : 300M : 150M ≈ 100 : 1 : 0.5）
    m_v2 = prep.build_mm_corpus(
        raw_root=raw,
        out_dir=out_v2,
        tok_kind=tok_kind,
        tok_dir=tok_dir,
        total_tokens=90_000,
        num_shards=4,
        workers=1,
        overwrite=True,
        domain_spec=spec,
        max_doc_chars=800,
        max_chunk_tokens=256,
        reservoir_size=32,
        mm_reservoir_size=16,
        l_bar=128.0,
        val_fraction=0.10,
        seq_len=128,
        eval_batches=6,
        train_window=4_096,
        max_pixels=192 * 192,
        max_video_pixels=80 * 64,
        video_clip_seconds=3.0,
        format_version=2,
        text_tokens=88_500,
        vis_tokens=900,
        aud_tokens=450,
    )
    assert m_v2["gate_passed"] is True

    v1_bytes = sum(p.stat().st_size for p in out_v1.rglob("*.bin") if p.is_file())
    v2_bytes = sum(p.stat().st_size for p in out_v2.rglob("*.bin") if p.is_file())
    v1_mb = v1_bytes / (1024.0 * 1024.0)
    v2_mb = v2_bytes / (1024.0 * 1024.0)
    ratio = v1_bytes / max(1, v2_bytes)
    print(f"\n[compact-bench] v1={v1_mb:.3f} MB vs v2={v2_mb:.3f} MB | compression={ratio:.2f}x")
    assert ratio > 10.0, f"v2 压缩倍数不足 10x: v1={v1_mb:.3f} MB, v2={v2_mb:.3f} MB ({ratio:.2f}x)"

    # 自动识别 v1 / v2 读取均满足全部契约
    assert int(load_mm_shards_index(out_v1)["version"]) == 1
    assert int(load_mm_shards_index(out_v2)["version"]) == MM_FORMAT_VERSION
    for d in (out_v1, out_v2):
        with MMShardedDataset(d, sequence_len=128, split="train", require_gate=True) as ds:
            b = ds.next_batch(2)
            _assert_contract_batch(b, 2, 128)
            assert int((b["modality_id"] == MODALITY_TEXT).sum()) > 0
            assert int((b["modality_id"] == MODALITY_VISION).sum()) > 0
            assert int((b["modality_id"] == MODALITY_AUDIO).sum()) > 0


def test_v2_pure_text_minimal_files_and_bit_exact_synthesis(tmp_path):
    """验证 v2 纯文本分片仅落盘 tokens.bin + doc_index.bin，且内存合成字段与 v1 逐位一致。"""
    raw = tmp_path / "raw"
    text_spec = {"zh": {"ratio": 0.5, "buckets": {"zh_b": 1.0}}, "en": {"ratio": 0.5, "buckets": {"en_b": 1.0}}}
    (raw / "zh_b").mkdir(parents=True)
    (raw / "en_b").mkdir(parents=True)
    pq.write_table(
        pa.table({"text": [_make_unique_text("中文纯文本合成验证", i) for i in range(360)]}),
        raw / "zh_b" / "part0.parquet",
    )
    pq.write_table(
        pa.table({"text": [_make_unique_text("English pure text synthesis check", i) for i in range(360)]}),
        raw / "en_b" / "part0.parquet",
    )

    tok_kind = "bpe" if SUPERBPE_DIR.is_dir() else "byte"
    tok_dir = SUPERBPE_DIR if SUPERBPE_DIR.is_dir() else None
    out_v1 = tmp_path / "v1_txt"
    out_v2 = tmp_path / "v2_txt"
    common = dict(
        raw_root=raw,
        tok_kind=tok_kind,
        tok_dir=tok_dir,
        total_tokens=16_000,
        num_shards=2,
        workers=1,
        overwrite=True,
        domain_spec=text_spec,
        seed=77,
        max_doc_chars=240,
        max_chunk_tokens=48,  # 故意触发截断尾端 IGNORE_INDEX (-100) 与 EOS_ID 混排
        reservoir_size=16,
        l_bar=128.0,
        val_fraction=0.10,
        seq_len=64,
        eval_batches=2,
        train_window=2_048,
    )
    prep.build_mm_corpus(out_dir=out_v1, format_version=1, **common)
    prep.build_mm_corpus(out_dir=out_v2, format_version=2, text_tokens=16_000, vis_tokens=0, aud_tokens=0, **common)

    # 校验 v2 纯文本分片目录内严格只有 tokens.bin 与 doc_index.bin
    for sdir in out_v2.glob("shard_text_*"):
        files_in_shard = sorted(p.name for p in sdir.iterdir() if p.is_file())
        assert files_in_shard == ["doc_index.bin", "tokens.bin"], f"存在冗余文件: {files_in_shard}"

    with (
        MMShardedDataset(out_v1, sequence_len=64, split="train", ensure_all_modalities=False) as ds1,
        MMShardedDataset(out_v2, sequence_len=64, split="train", ensure_all_modalities=False) as ds2,
    ):
        for _ in range(6):
            b1 = ds1.next_batch(2)
            b2 = ds2.next_batch(2)
            for k in ("tokens", "targets", "doc_id", "frame_id", "modality_id", "t_phys", "h_pos", "w_pos"):
                assert torch.equal(b1[k], b2[k]), f"纯文本合成字段 {k} 与 v1 不一致"


def test_v2_vision_lossless_video_zlib_and_jpeg_ocr_quality(tmp_path):
    """验证视频 zlib(level=1) 100% 逐字节无损还原，以及静态 OCR Q95 JPEG 尺寸精确且画质正常。"""
    tok = load_tokenizer("bpe", SUPERBPE_DIR) if SUPERBPE_DIR.is_dir() else load_tokenizer("byte", None)
    bos_id = int(tok.bos_id)

    # 1) 静态 OCR (非 16 倍数尺寸 93x67 -> pad 至 80x96 -> 5x6=30 patches)
    ocr_png = _make_structured_ocr_png_bytes(93, 67, seed=5)
    ocr_sample = {
        "images": [{"bytes": ocr_png}],
        "texts": [{"user": "Read line?", "assistant": "OCR Line 00 value 42."}],
    }
    raw_patches, _, _, (hp, wp) = prep.preprocess_image(ocr_png, max_pixels=256 * 256)
    assert (hp, wp) == (80, 96)
    doc_ocr = prep._encode_vision_ocr_sample(
        ocr_sample,
        tok,
        domain_id=4,
        max_pixels=256 * 256,
        max_chunk_tokens=256,
        bos_id=bos_id,
        filter_counts={},
        encode_vision_blobs=True,
    )
    assert doc_ocr is not None and doc_ocr.vision_blobs is not None
    assert doc_ocr.vision_blobs[0][0] == 1  # codec=1 JPEG

    # 2) 稀疏视频事件 (无音轨确保仅测视频通道；保留原始未压缩参考 patches)
    rng = np.random.default_rng(31)
    fr0 = rng.integers(30, 210, size=(48, 64, 3), dtype=np.uint8)
    fr1 = fr0.copy()
    fr1[16:32, 16:32] = 250
    mp4_bytes = _make_mp4_bytes([fr0, fr0.copy(), fr1, fr1.copy()], fps=2, with_audio=False)
    frames_dec, ts_dec, _ = prep.decode_video_clip_from_mp4_bytes(
        mp4_bytes, start_s=0.0, clip_seconds=3.0, max_fps=8.0, max_frame_pixels=64 * 48
    )
    evs_ref = prep.extract_video_event_patches(frames_dec, ts_dec)
    ref_vid_patches = np.concatenate([e["patches"] for e in evs_ref], axis=0)

    vid_meta = {"duration_seconds": 2, "content_metadata": {"description": "Lossless test clip."}}
    doc_vid = prep._encode_video_sample(
        mp4_bytes,
        vid_meta,
        tok,
        domain_id=4,
        start_s=0.0,
        clip_seconds=3.0,
        max_video_pixels=64 * 48,
        max_chunk_tokens=256,
        bos_id=bos_id,
        filter_counts={},
        encode_vision_blobs=True,
    )
    assert doc_vid is not None and doc_vid.vision_blobs is not None
    assert doc_vid.vision_blobs[0][0] == 2  # codec=2 zlib

    # 写入 v2 vision 分片，验证加载还原（含多线程 prefetcher）
    shard_dir = tmp_path / "shard_vision_000"
    w = prep._ShardBinWriter(shard_dir, format_version=2, mod_group=MOD_GROUP_VISION)
    w.write_doc(doc_ocr)
    w.write_doc(doc_vid)
    w.close()

    shards_json = {
        "version": 2,
        "format": "loop-omni-v0.3.0-mm-bin",
        "vocab_size": int(tok.vocab_size),
        "fingerprint": str(tok.fingerprint),
        "total_tokens": w.total_tokens,
        "total_docs": w.total_docs,
        "total_vis_patches": w.total_vis,
        "total_aud_mels": w.total_aud,
        "val_cut": {},
        "shards": [{
            "shard": 0,
            "dir": "shard_vision_000",
            "format_version": 2,
            "mod_group": "vision",
            "val_start_doc_local": w.total_docs,
            "tokens": w.total_tokens,
            "docs": w.total_docs,
            "vis_patches": w.total_vis,
            "aud_mels": w.total_aud,
            "modality_tokens": {"text": w.mod_tokens[0], "vis": w.mod_tokens[1], "aud": w.mod_tokens[2]},
            "files": prep._shard_file_manifest_v2(
                "shard_vision_000", MOD_GROUP_VISION, w.total_tokens, w.total_vis,
                w.total_aud, w.total_docs, w.total_vis_blobs, w.total_vis_blob_bytes
            ),
        }],
    }
    (tmp_path / "shards.json").write_text(json.dumps(shards_json), encoding="utf-8")

    # 一次性读取全长度切片验证还原精度
    seq_len = max(len(doc_ocr.tokens), len(doc_vid.tokens)) + 16
    with MMBatchPrefetcher(
        tmp_path,
        batch_size=2,
        sequence_len=seq_len,
        split="train",
        device="cpu",
        ensure_all_modalities=False,
        decode_workers=4,
    ) as loader:
        batch = loader.next_batch()
        vp = batch["vision_patches"].numpy()
        n_ocr = len(raw_patches)
        n_vid = len(ref_vid_patches)
        # 检查 OCR 图像 patch 尺寸与 Q95 画质（MAE < 3.0 像素值）
        ocr_dec = vp[:n_ocr]
        assert ocr_dec.shape == raw_patches.shape and ocr_dec.dtype == np.uint8
        ocr_mae = float(np.mean(np.abs(ocr_dec.astype(np.float32) - raw_patches.astype(np.float32))))
        assert ocr_mae < 3.0, f"Q95 JPEG OCR MAE 过高: {ocr_mae:.3f}"
        # 检查视频 patch zlib 100% 无损逐字节相等
        vid_dec = vp[n_ocr : n_ocr + n_vid]
        assert np.array_equal(vid_dec, ref_vid_patches), "视频 zlib 还原与原始 uint8 patch 不完全一致！"


def test_v2_audio_quantization_error_bound_and_end_to_end():
    """验证音频 uint8 线性量化 [-12.0, 4.0] -> [0, 255] 最大误差 < 0.04。"""
    grid = np.linspace(-12.0, 4.0, num=65536, dtype=np.float32).reshape(128, 64, 8)
    q8 = quantize_audio_mels_u8(grid)
    assert q8.dtype == np.uint8
    deq = dequantize_audio_mels_f16(q8)
    assert deq.dtype == np.float16
    max_err = float(np.max(np.abs(deq.astype(np.float32) - grid)))
    assert max_err < 0.04, f"音频量化反量化误差超限: {max_err:.5f} >= 0.04"

    # 真实合成 MP3 Log-Mel 量化误差（仅考察标定有效区 [-12.0, 4.0] 内）
    mp3 = _make_mp3_bytes(duration_s=1.2, sr_in=16000, freq=520.0)
    wav = prep.decode_audio_bytes_to_16k_mono(mp3, max_seconds=5.0)
    mels = prep.compute_log_mel_80(wav)
    mels_clamped = np.clip(mels.astype(np.float32), -12.0, 4.0)
    deq_m = dequantize_audio_mels_f16(quantize_audio_mels_u8(mels))
    in_range_err = float(np.max(np.abs(deq_m.astype(np.float32) - mels_clamped)))
    assert in_range_err < 0.04, f"真实 Log-Mel 量化误差超限: {in_range_err:.5f}"


def test_v2_independent_pools_50b_preset_epoch_shuffle_and_8rank_ddp(tmp_path):
    """验证 50b-compact 预设解析、三模态独立游标 epoch 洗牌维持 58/27/15、多线程预取与 8 卡无重叠。"""
    # 1. 校验 50b-compact 预设池目标解析
    preset_targets = prep._resolve_v2_pool_targets(
        total_tokens=50_000_000_000,
        preset="50b-compact",
        text_tokens=None,
        vis_tokens=None,
        aud_tokens=None,
        domain_spec=prep.MM_DOMAIN_SPEC,
    )
    assert preset_targets == {"text": 30_000_000_000, "vision": 300_000_000, "audio": 150_000_000}

    # 2. 用 CLI 入口构造 20 桶独立三模态池（64 分片: 48 text + 8 vis + 8 aud，触发池内分片级 8-rank 隔离）
    raw = tmp_path / "raw"
    out = tmp_path / "derived_pools"
    _create_full_20bucket_compact_corpus(raw)

    argv = [
        "--raw-root", str(raw),
        "--out", str(out),
        "--tokenizer-kind", "bpe" if SUPERBPE_DIR.is_dir() else "byte",
        "--format-version", "2",
        "--text-tokens", "60000",
        "--vis-tokens", "6000",
        "--aud-tokens", "3000",
        "--shards", "64",
        "--workers", "2",
        "--max-doc-chars", "600",
        "--max-chunk-tokens", "256",
        "--reservoir-size", "24",
        "--mm-reservoir-size", "12",
        "--l-bar", "128",
        "--val-fraction", "0.10",
        "--seq-len", "128",
        "--eval-batches", "4",
        "--train-window", "4096",
        "--max-pixels", "16384",
        "--max-video-pixels", "5120",
        "--video-clip-seconds", "3.0",
        "--overwrite",
    ]
    if SUPERBPE_DIR.is_dir():
        argv.extend(["--tokenizer", str(SUPERBPE_DIR)])
    prep.main(argv)

    manifest = json.loads((out / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gate_passed"] is True
    assert manifest["format_version"] == 2
    assert manifest["pool_targets"] == {"text": 60000, "vision": 6000, "audio": 3000}

    # 3. 8 卡 DDP 严格无重叠 + 分片级隔离验证
    rank_doc_sets = []
    for r in range(8):
        with MMShardedDataset(out, sequence_len=128, split="train", rank=r, world_size=8, decode_workers=2) as ds_r:
            assert 3 <= len(ds_r._readers) <= 10  # 仅打开本卡分片 (远小于总分片 64)，已走池内分片级隔离
            assigned = ds_r.get_assigned_doc_keys()
            assert len(assigned[MOD_GROUP_TEXT]) > 0
            assert len(assigned[MOD_GROUP_VISION]) > 0
            assert len(assigned[MOD_GROUP_AUDIO]) > 0
            flat = {k for lst in assigned.values() for k in lst}
            rank_doc_sets.append(flat)
            _assert_contract_batch(ds_r.next_batch(2), 2, 128)
    for i in range(8):
        for j in range(i + 1, 8):
            assert rank_doc_sets[i].isdisjoint(rank_doc_sets[j])

    # 4. 跨多个 epoch 轮转洗牌，验证维持 58/27/15 配比、epoch 洗牌置换与多线程 prefetcher 一致性
    with MMShardedDataset(out, sequence_len=128, split="train", seed=123, decode_workers=4) as ds:
        for _ in range(100):
            batch = ds.next_batch(4)
            _assert_contract_batch(batch, 4, 128)
        assert ds._cursors[MOD_GROUP_VISION].epoch >= 2
        assert ds._cursors[MOD_GROUP_AUDIO].epoch >= 2
        seen = ds._group_tokens_seen
        tot = sum(seen)
        assert abs(seen[0] / tot - 0.58) < 0.03
        assert abs(seen[1] / tot - 0.27) < 0.03
        assert abs(seen[2] / tot - 0.15) < 0.03

        # 检查 epoch 1 与 epoch 2 轮转洗牌顺序不同（真洗牌）
        cur_v = ds._cursors[MOD_GROUP_VISION]
        st_saved = ds.state()
        cur_v.epoch = 1
        cur_v._rebuild_order()
        ord1 = cur_v._order.copy()
        cur_v.epoch = 2
        cur_v._rebuild_order()
        ord2 = cur_v._order.copy()
        assert not np.array_equal(ord1, ord2)
        ds.load_state(st_saved)

    before_threads = {t.ident for t in threading.enumerate()}
    with MMBatchPrefetcher(out, batch_size=2, sequence_len=128, split="train", seed=123, device="cpu", decode_workers=4) as pf:
        b0 = pf.next_batch()
        _assert_contract_batch(b0, 2, 128)
        for _ in range(15):
            pf.next_batch()
        st_mid = pf.state()
        b_next = pf.next_batch()
    assert {t.ident for t in threading.enumerate()} <= before_threads

    with MMBatchPrefetcher(out, batch_size=2, sequence_len=128, split="train", seed=123, device="cpu", decode_workers=4) as pf2:
        pf2.load_state(st_mid)
        b_res = pf2.next_batch()
        for k in b_next:
            assert torch.equal(b_next[k], b_res[k]), f"跨 epoch 恢复字段 {k} 不一致"


def test_mm_load_state_from_ranks_1_to_8_switching(built_toy_mm_dir):
    """验证 MMShardedDataset 与 MMBatchPrefetcher 支持 1->4->6->8->3->1 自由切换与精确同拓扑恢复。"""
    derived_dir, _ = built_toy_mm_dir
    # 1 -> 4 -> 6 -> 8 -> 3 -> 1
    with MMShardedDataset(derived_dir, sequence_len=128, split="train", rank=0, world_size=1, seed=7, device="cpu") as ds1:
        for _ in range(12):
            _assert_contract_batch(ds1.next_batch(2), 2, 128)
        st_1 = ds1.state()
        seen_1 = list(st_1["group_tokens_seen"])
        tot_1 = max(1, sum(seen_1))
        ratio_1 = [v / tot_1 for v in seen_1]

        # 同拓扑精确 fast-path
        b_ref = ds1.next_batch(2)
        info_exact = ds1.load_state_from_ranks([st_1])
        assert info_exact["mode"] == "exact"
        b_exact = ds1.next_batch(2)
        for k in b_ref:
            assert torch.equal(b_ref[k], b_exact[k])

    cur_states = [st_1]
    for prev_ws, next_ws in ((1, 4), (4, 6), (6, 8), (8, 3), (3, 1)):
        next_states = []
        for rk in range(next_ws):
            with MMBatchPrefetcher(
                derived_dir,
                batch_size=1,
                sequence_len=128,
                split="train",
                rank=rk,
                world_size=next_ws,
                seed=7,
                device="cpu",
            ) as pf:
                info = pf.load_state_from_ranks(cur_states)
                assert info["mode"] == "repartitioned"
                assert info["old_world_size"] == prev_ws
                assert info["new_world_size"] == next_ws
                b = pf.next_batch()
                _assert_contract_batch(b, 1, 128)
                st_rk = pf.state()
                seen_rk = st_rk["group_tokens_seen"]
                tot_rk = max(1, sum(seen_rk))
                if prev_ws == 1 and rk == 0:
                    for a, b_r in zip(ratio_1, [v / tot_rk for v in seen_rk]):
                        assert abs(a - b_r) < 0.08
                next_states.append(st_rk)
        cur_states = next_states

    # corpus_hash 变更仍必须严格报错
    bad_st = dict(st_1)
    bad_st["corpus_hash"] = "deadbeef00000000"
    with MMShardedDataset(derived_dir, sequence_len=128, split="train", rank=0, world_size=2, seed=7, device="cpu") as ds2:
        with pytest.raises(ValueError, match="指纹"):
            ds2.load_state_from_ranks([bad_st])
