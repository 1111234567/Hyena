# -*- coding: utf-8 -*-
"""v0.4.0 27 桶长书多模态预训配比与 Phase 3A 整本跨章睡眠书包端到端测试。"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import prepare_v030_50b_corpus as prep
from scripts import prepare_v040_sleep_books as psleep
from src.mm_dataloader import MMShardedDataset
from src.sleep_books import SleepBookPairSampler
from test.test_mm_data_pipeline import (
    _assert_contract_batch,
    _make_mp3_bytes,
    _make_mp4_bytes,
    _make_structured_ocr_png_bytes,
    _make_unique_text,
)


def _create_full_27bucket_compact_corpus(raw_root: Path) -> None:
    """按 MM_DOMAIN_SPEC_V040_BOOKS 27 桶构造紧凑测试原始语料。"""
    for dom, dspec in prep.MM_DOMAIN_SPEC_V040_BOOKS.items():
        buckets = dict(dspec["buckets"])  # type: ignore[arg-type]
        for b in buckets:
            bdir = raw_root / b
            bdir.mkdir(parents=True, exist_ok=True)
            if dom in ("zh", "en", "books", "code", "math"):
                if dom == "zh":
                    rows = [_make_unique_text(f"中文语料_{b}", i) for i in range(120)]
                elif dom in ("en", "books"):
                    rows = [_make_unique_text(f"Book_{b}", i) for i in range(120)]
                elif dom == "code":
                    rows = ["\n".join(f"def f_{b}_{i}_{k}(x): return x + {k}" for k in range(8)) for i in range(120)]
                else:
                    rows = ["\n".join(f"Eq {b}_{i}.{k}: x^2 + {k}x = {i}" for k in range(8)) for i in range(120)]
                if b.startswith("books_modern_"):
                    with gzip.open(bdir / "part0.jsonl.gz", "wt", encoding="utf-8") as fh:
                        for row in rows:
                            fh.write(json.dumps({"text": row}) + "\n")
                else:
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
    base_v = np.stack(
        [(60 + xx * 2).astype(np.uint8), (50 + yy * 2).astype(np.uint8), np.full((64, 80), 110, dtype=np.uint8)],
        axis=-1,
    )
    fr1 = base_v.copy()
    fr1[16:32, 32:48, :] = 235
    mp4 = _make_mp4_bytes([base_v, base_v.copy(), fr1, fr1.copy()], fps=2, with_audio=True)
    pq.write_table(
        pa.table({
            "mp4": [mp4] * 100,
            "json": [{"duration_seconds": 2, "content_metadata": {"description": f"Clip {i}"}} for i in range(100)],
        }),
        raw_root / "video_finevideo" / "part0.parquet",
    )

    mp3_a = _make_mp3_bytes(duration_s=1.2, sr_in=16000, freq=440.0)
    for bname, lang in [("audio_emilia_en", "en"), ("audio_emilia_zh", "zh")]:
        import io as _io

        with tarfile.open(raw_root / bname / "part0.tar", "w") as tf:
            for i in range(120):
                stem = f"{lang}_{i:04d}"
                jb = json.dumps({"id": stem, "text": f"{lang} clip {i} transcript text."}).encode("utf-8")
                ti_j = tarfile.TarInfo(f"{stem}.json")
                ti_j.size = len(jb)
                tf.addfile(ti_j, _io.BytesIO(jb))
                ti_m = tarfile.TarInfo(f"{stem}.mp3")
                ti_m.size = len(mp3_a)
                tf.addfile(ti_m, _io.BytesIO(mp3_a))


def test_v040_books_27bucket_spec_and_cli_gates(tmp_path):
    """校验 v040-books 27 桶配比、CLI 端到端五道门禁与 MMShardedDataset 58/27/15 读回。"""
    spec = prep.MIX_PROFILES["v040-books"]
    assert abs(sum(float(v["ratio"]) for v in spec.values()) - 1.0) < 1e-9
    text_ratio = sum(float(spec[d]["ratio"]) for d in ("zh", "en", "books", "code", "math"))
    assert abs(text_ratio - 0.58) < 1e-9
    assert abs(float(spec["books"]["ratio"]) - 0.1044) < 1e-9
    assert abs(sum(dict(spec["books"]["buckets"]).values()) - 1.0) < 1e-9

    raw = tmp_path / "raw"
    out = tmp_path / "derived_v040_books"
    _create_full_27bucket_compact_corpus(raw)

    prep.main([
        "--mix-profile", "v040-books",
        "--raw-root", str(raw),
        "--out", str(out),
        "--tokenizer-kind", "byte",
        "--format-version", "2",
        "--text-tokens", "180000",
        "--vis-tokens", "12000",
        "--aud-tokens", "6000",
        "--shards", "16",
        "--workers", "2",
        "--max-doc-chars", "600",
        "--max-chunk-tokens", "256",
        "--reservoir-size", "24",
        "--mm-reservoir-size", "12",
        "--l-bar", "128",
        "--val-fraction", "0.10",
        "--seq-len", "128",
        "--eval-batches", "12",
        "--train-window", "4096",
        "--max-pixels", "16384",
        "--max-video-pixels", "5120",
        "--video-clip-seconds", "3.0",
        "--overwrite",
    ])

    manifest = json.loads((out / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gate_passed"] is True
    assert "books" in manifest["by_domain"] and manifest["by_domain"]["books"] > 0
    for bname in ("books_harvard_en", "books_modern_pes2o", "books_modern_loc", "books_modern_doab"):
        assert manifest["by_bucket"].get(bname, 0) > 0, f"主长书桶 {bname} 未产出 token"

    with MMShardedDataset(out, sequence_len=128, split="train", seed=7) as ds:
        for _ in range(12):
            _assert_contract_batch(ds.next_batch(2), 2, 128)

    # 校验 --resume-text 无损复用已有文本分片且五道门禁依旧全绿、域计数精确一致
    prep.main([
        "--mix-profile", "v040-books",
        "--raw-root", str(raw),
        "--out", str(out),
        "--tokenizer-kind", "byte",
        "--format-version", "2",
        "--text-tokens", "180000",
        "--vis-tokens", "12000",
        "--aud-tokens", "6000",
        "--shards", "16",
        "--workers", "2",
        "--max-doc-chars", "600",
        "--max-chunk-tokens", "256",
        "--reservoir-size", "24",
        "--mm-reservoir-size", "12",
        "--l-bar", "128",
        "--val-fraction", "0.10",
        "--seq-len", "128",
        "--eval-batches", "12",
        "--train-window", "4096",
        "--max-pixels", "16384",
        "--max-video-pixels", "5120",
        "--video-clip-seconds", "3.0",
        "--overwrite",
        "--resume-text",
    ])
    manifest_res = json.loads((out / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest_res["gate_passed"] is True
    for dom in ("zh", "en", "books", "code", "math"):
        assert manifest_res["by_domain"][dom] == manifest["by_domain"][dom]


def test_v040_sleep_books_build_zero_leak_and_ddp_pair_sampler(tmp_path):
    """验证 Phase 3A 整本长书打包（零截断、书级零泄漏）与 DDP 无重叠跨章配对采样。"""
    raw = tmp_path / "raw"
    out = tmp_path / "sleep_books"

    # 造 24 本哈佛长书 + 12 本 DOAB 现代专著（每本 ~2,400 byte tokens，保证完整不截断）
    hdir = raw / "books_harvard_en"
    hdir.mkdir(parents=True)
    h_texts = [
        f"Chapter 1 of Harvard Volume {i}. " + " ".join(
            f"Paragraph {p} discusses historical experiment {i * 100 + p} with unique observation {p * 7 + i}."
            for p in range(36)
        )
        for i in range(24)
    ]
    pq.write_table(
        pa.table({"text": h_texts, "year": [1880 + i for i in range(24)]}),
        hdir / "harvard_en_000.parquet",
    )

    ddir = raw / "books_modern_doab"
    ddir.mkdir(parents=True)
    with gzip.open(ddir / "doab_00.jsonl.gz", "wt", encoding="utf-8") as fh:
        for i in range(12):
            txt = f"Modern Monograph {i}. " + " ".join(
                f"Section {p} analyzes molecular mechanism {i * 50 + p} and theorem {p * 11 + i}."
                for p in range(36)
            )
            fh.write(json.dumps({"text": txt}) + "\n")

    manifest = psleep.build_sleep_books_corpus(
        raw_root=raw,
        out_dir=out,
        tok_kind="byte",
        tok_dir=None,
        total_tokens=45_000,
        min_book_tokens=512,
        max_book_tokens=8192,
        val_fraction=0.15,
        seed=123,
        workers=2,
        overwrite=True,
    )
    assert manifest["gate_passed"] is True
    assert manifest["checks"]["zero_train_val_book_leak"] is True
    assert manifest["train_books"] >= 8
    assert manifest["val_books"] >= 2

    # 校验单卡采样因果对齐（y == x 右移 1 位）与 4 卡 DDP 书本集合严格不相交
    rank_sets = []
    for rk in range(4):
        with SleepBookPairSampler(out, split="train", seg_len=128, min_gap=32, max_gap=256, rank=rk, world_size=4) as smp:
            rank_sets.append(set(smp.book_ids.tolist()))
            b = smp.sample_batch(batch_size=3, anchor_len=96)
            assert b["x1"].shape == (3, 128)
            assert b["y1"].shape == (3, 128)
            assert b["x2"].shape == (3, 128)
            assert b["y2"].shape == (3, 128)
            assert b["x_anchor"].shape == (3, 96)
            assert b["x_old"].shape == (3, 128)
            # 同一段内严格满足 y[:-1] == x[1:]
            assert (b["y1"][:, :-1] == b["x1"][:, 1:]).all()
            assert (b["y2"][:, :-1] == b["x2"][:, 1:]).all()
            assert (b["y_old"][:, :-1] == b["x_old"][:, 1:]).all()

    for i in range(4):
        for j in range(i + 1, 4):
            assert rank_sets[i].isdisjoint(rank_sets[j])

    with SleepBookPairSampler(out, split="val", seg_len=128, min_gap=16, max_gap=128) as smp_v:
        bv = smp_v.sample_batch(batch_size=2)
        assert bv["x1"].shape == (2, 128)
