# -*- coding: utf-8 -*-
"""prepare_50m_mix 数据管线单元测试。

覆盖 §5.1.1 全套规约：
- 文件级 Arrow Schema 预检（纯元数据 parquet 跳过并登记 skipped_metadata_files）；
- 纯机械退化文本过滤（最小长度、\ufffd/控制符、连续重复行、64-char 滑动去重、minified 单行）；
- 超长文档自然边界切块 split_long_doc_natural（四级优先级 + 尾段 <128 并回 + max_chunks 封顶）；
- 256 槽蓄水池打散；
- 端到端四域交错重编（BOS 起点、uint16、无 .tmp、同域耗尽重归一、整域耗尽报错、
  与 src.dataset.prepare_corpus 切点逐位一致）；
- 五道强制校验门禁通过与逐项拦截（含 CLI 非零退出）。
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import prepare_50m_mix as pm
from src.config import DataConfig
from src.dataset import prepare_corpus
from src.tokenizer import ByteTokenizer


# ---------------------------------------------------------------------------
# 1. 文件级 Schema 预检
# ---------------------------------------------------------------------------

def test_prefilter_skips_metadata_only_parquet(tmp_path):
    raw = tmp_path / "raw"
    (raw / "zh_a").mkdir(parents=True)
    (raw / "math_m" / "megamath-code").mkdir(parents=True)

    # 有效文本 parquet / jsonl / jsonl.gz
    pq.write_table(
        pa.table({"text": ["hello world " * 10]}),
        raw / "zh_a" / "ok_text.parquet",
    )
    pq.write_table(
        pa.table({"content": ["x = 1 + 2\n" * 10]}),
        raw / "math_m" / "ok_content.parquet",
    )
    (raw / "zh_a" / "extra.jsonl").write_text(
        json.dumps({"text": "中文语料段落测试" * 20}) + "\n", encoding="utf-8"
    )
    with gzip.open(raw / "zh_a" / "extra.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "压缩语料段落测试" * 20}) + "\n")

    # 纯元数据 parquet（无正文列）
    pq.write_table(
        pa.table({"file_info": ["a.py"], "repo_info": ["org/repo"]}),
        raw / "math_m" / "megamath-code" / "00000.parquet",
    )
    pq.write_table(
        pa.table({"sha256": ["abc"], "license": ["mit"]}),
        raw / "math_m" / "megamath-code" / "00001.parquet",
    )

    spec = {
        "zh": {"ratio": 0.6, "buckets": {"zh_a": 1.0}},
        "math": {"ratio": 0.4, "buckets": {"math_m": 1.0}},
    }
    bucket_files, skipped = pm.prefilter_bucket_files(raw, domain_spec=spec, max_workers=2)

    assert len(bucket_files["zh_a"]) == 3
    assert len(bucket_files["math_m"]) == 1
    assert bucket_files["math_m"][0].endswith("ok_content.parquet")
    assert skipped == [
        "math_m/megamath-code/00000.parquet",
        "math_m/megamath-code/00001.parquet",
    ]


# ---------------------------------------------------------------------------
# 2. 纯机械退化文本过滤
# ---------------------------------------------------------------------------

def test_degenerate_filter_min_length_by_domain():
    # 40 字符：散文 (<64) 拦截，代码/数学 (>=32) 放行
    snippet = "def f(x):\n    return x * x + 2 * x + 1\n"
    assert 32 <= len(snippet.strip()) < 64
    assert pm.is_degenerate_text(snippet, domain="zh") == "too_short"
    assert pm.is_degenerate_text(snippet, domain="en") == "too_short"
    assert pm.is_degenerate_text(snippet, domain="code") is None
    assert pm.is_degenerate_text(snippet, domain="math") is None
    # <32 字符连代码/数学也拦截
    assert pm.is_degenerate_text("x = 1 + 2", domain="code") == "too_short"
    assert pm.is_degenerate_text("1 + 1 = 2", domain="math") == "too_short"


def test_degenerate_filter_corrupt_control_and_replacement():
    clean = "Normal technical paragraph about systems engineering and compiler design.\n" * 3
    assert pm.is_degenerate_text(clean, domain="en") is None

    # >5% \ufffd
    bad_repl = ("abcde" * 18) + ("\ufffd" * 10)  # 10 / 100 = 10%
    assert pm.is_degenerate_text(bad_repl, domain="en") == "control_corrupt"

    # >5% C0 控制符（保留 \n \t \r 不算损坏）
    bad_ctrl = ("hello world\n" * 8) + ("\x00\x01\x07" * 4)
    assert pm.is_degenerate_text(bad_ctrl, domain="en") == "control_corrupt"

    # <= 5% 正常文本含大量 \t \n 应放行
    tabbed = "\n".join(f"\tcol_{i}\tval_{i * 17 + 3}\tdesc_{i}" for i in range(12))
    assert pm.is_degenerate_text(tabbed, domain="en") is None


def test_degenerate_filter_repeated_lines_and_low_entropy_and_minified():
    # 20 行连续相同非空行（中间穿插空行也应拦截）
    rep_lines = (
        "Unique header sentence explaining the dataset structure and context.\n"
        + "same_boilerplate_row_content\n\n" * 20
        + "Unique footer with different phrasing to avoid triggering sliding dedup.\n" * 20
    )
    assert pm.is_degenerate_text(rep_lines, domain="en") == "repeated_lines"

    # 64 字符滑动块去重率 < 0.25（含质数周期 101，确保无跨步盲区）
    unit = (
        "INFO 2026-12-15T00:00:00Z worker=03 status=OK heartbeat_seq_check_alive_"
        "payload_crc32_deadbeef_01234\n"
    )
    assert len(unit) == 101
    low_ent = unit * 10
    assert pm.is_degenerate_text(low_ent, domain="en") == "low_entropy_64"

    # minified 单行代码 (>4000 字符无换行)
    minified = "".join(f"var v{i}=fn({i},'{i:04x}');" for i in range(300))
    assert "\n" not in minified and len(minified) > 4000
    assert pm.is_degenerate_text(minified, domain="code") == "minified_single_line"

    # 带 1 行注释头的 minified 代码（平均行长 > 4000）
    minified_hdr = "/* bundle.min.js */\n" + minified * 2
    assert pm.is_degenerate_text(minified_hdr, domain="code") == "minified_single_line"

    # 正常多行长代码（>4000 字符但每行正常）放行
    normal_code = "\n".join(
        f"def func_{i}(x_{i}: int) -> int: return (x_{i} * {i + 3}) ^ {i * 7 + 1}"
        for i in range(120)
    )
    assert len(normal_code) > 4000
    assert pm.is_degenerate_text(normal_code, domain="code") is None


# ---------------------------------------------------------------------------
# 3. 超长文档自然边界切块 split_long_doc_natural
# ---------------------------------------------------------------------------

def test_split_long_doc_natural_priority_order():
    # Priority 1: "\n\n" 优先于 "\ndef " 和 "\n"
    # max_doc_chars=200 → 搜索窗 [130, 200]
    part1 = "A" * 145
    part2 = "B" * 20 + "\ndef foo():\n    return 1\n" + "C" * 120
    text = part1 + "\n\n" + part2
    chunks = pm.split_long_doc_natural(text, max_doc_chars=200, min_tail_chars=32)
    assert len(chunks) == 2
    assert chunks[0] == part1
    assert chunks[1].startswith("B" * 20)

    # Priority 2a: 无 "\n\n" 时，"\ndef " 优先于更靠右的普通 "\n"
    code = (
        "x = 1\n" * 24                # 144 chars
        + "def target_fn():\n"        # "\ndef " 位于 index 143 ∈ [130, 200]
        + "    y = 2\n" * 4           # 普通 "\n" 在 160..195 更靠右
        + "    return y + 42\n" * 6
    )
    chunks_c = pm.split_long_doc_natural(code, max_doc_chars=200, min_tail_chars=32)
    assert len(chunks_c) >= 2
    assert chunks_c[1].startswith("def target_fn():")

    # Priority 2b: 无 "\n\n" 与代码声明时，在普通 "\n" 处切分（优于句号）
    lines_text = ("a" * 80 + "。") * 2 + "\n" + "b" * 160  # "\n" 在 162 ∈ [130, 200]
    chunks_nl = pm.split_long_doc_natural(lines_text, max_doc_chars=200, min_tail_chars=32)
    assert len(chunks_nl) == 2
    assert chunks_nl[0].endswith("。")
    assert chunks_nl[1] == "b" * 160

    # Priority 3: 全无换行时，按句末标点 "。！？.!?" 切分
    sent_text = "甲" * 150 + "。" + "乙" * 20 + "丙" * 150
    chunks_s = pm.split_long_doc_natural(sent_text, max_doc_chars=200, min_tail_chars=32)
    assert len(chunks_s) == 2
    assert chunks_s[0] == "甲" * 150 + "。"
    assert chunks_s[1].startswith("乙" * 20)

    # Priority 4: 窗内全无断口时硬切
    solid = "Z" * 450
    chunks_h = pm.split_long_doc_natural(solid, max_doc_chars=200, min_tail_chars=32)
    assert len(chunks_h) == 3
    assert len(chunks_h[0]) == 200
    assert len(chunks_h[1]) == 200
    assert len(chunks_h[2]) == 50


def test_split_long_doc_natural_tail_merge_and_max_chunks():
    # 尾段 < 128 字符时并回前段（允许 +256 宽容）
    body = "第一段正文内容。" * 100  # 800 chars
    tail = "极短尾段仅有四十个字符左右。" * 2  # ~28 chars < 128
    doc = body + "\n\n" + tail
    chunks = pm.split_long_doc_natural(doc, max_doc_chars=810, min_tail_chars=128, tail_slack_chars=256)
    assert len(chunks) == 1
    assert chunks[0] == doc

    # 尾段 >= 128 字符时不并回
    long_tail = "较长尾段足以独立成段。" * 15  # 165 chars >= 128
    doc2 = body + "\n\n" + long_tail
    chunks2 = pm.split_long_doc_natural(doc2, max_doc_chars=810, min_tail_chars=128, tail_slack_chars=256)
    assert len(chunks2) == 2
    assert chunks2[1] == long_tail

    # max_chunks=8 封顶限制（对超长多段落文档）
    huge = "\n\n".join(f"Section {i}: " + ("narrative text with variety " * 15) for i in range(40))
    capped = pm.split_long_doc_natural(huge, max_doc_chars=500, max_chunks=8)
    assert len(capped) == 8
    unlimited = pm.split_long_doc_natural(huge, max_doc_chars=500, max_chunks=None)
    assert len(unlimited) > 20


# ---------------------------------------------------------------------------
# 4. 256 槽蓄水池打散
# ---------------------------------------------------------------------------

def test_bucket_reservoir_shuffles_and_drains():
    items = [f"book_{i // 8}_chunk_{i % 8}" for i in range(320)]
    res = pm.BucketReservoir(iter(items), capacity=256)
    rng = np.random.Generator(np.random.PCG64(123))
    out = []
    while True:
        x = res.pop_random(rng)
        if x is None:
            break
        out.append(x)
    assert len(out) == 320
    assert sorted(out) == sorted(items)
    # 同一本书的 8 段已被充分打散（不会全部连续相邻）
    book0_pos = [idx for idx, v in enumerate(out) if v.startswith("book_0_")]
    assert max(book0_pos) - min(book0_pos) > 30


# ---------------------------------------------------------------------------
# 5. 端到端四域玩具语料重编 + 门禁通过 + dataset 切点对齐 + 整域耗尽报错
# ---------------------------------------------------------------------------

def _make_unique_text(prefix: str, doc_idx: int, repeat_lines: int = 8) -> str:
    """生成高熵、无重复、带段落边界的合成文档。"""
    lines = [
        f"{prefix} doc={doc_idx:05d} para={p:02d} token={(doc_idx * 97 + p * 31) % 9973:04d} "
        f"alpha={(doc_idx + p) * 13:05d} beta={hex((doc_idx + 1) * (p + 7))}"
        for p in range(repeat_lines)
    ]
    return "\n\n".join(lines)


def _create_toy_corpus(raw_root: Path, *, exhaust_domain: str | None = None) -> dict[str, dict[str, object]]:
    spec: dict[str, dict[str, object]] = {
        "zh": {"ratio": 0.40, "buckets": {"zh_main": 0.70, "zh_small": 0.30}},
        "en": {"ratio": 0.30, "buckets": {"en_main": 1.00}},
        "code": {"ratio": 0.18, "buckets": {"code_main": 1.00}},
        "math": {"ratio": 0.12, "buckets": {"math_main": 1.00}},
    }
    for dom, dspec in spec.items():
        for b in dspec["buckets"]:  # type: ignore[union-attr]
            (raw_root / b).mkdir(parents=True, exist_ok=True)

    # zh_main：parquet（含正常文档 + 超长多段文档 + 各类退化垃圾文档）
    zh_rows = []
    # 故意混入 5 类退化垃圾验证去污统计
    zh_rows.append("过短")  # too_short
    zh_rows.append(("合法汉字序列" * 15) + ("\ufffd" * 30))  # control_corrupt
    zh_rows.append("标题行用于测试重复拦截\n" + "完全重复的垃圾行内容\n" * 25 + "尾注行\n")  # repeated_lines
    zh_rows.append(("INFO log heartbeat status=OK seq=00001 check=deadbeef_0123456789abcd\n") * 12)  # low_entropy_64
    zh_rows.append("".join(f"词条{i:04d}编码值{i*7:05d}；" for i in range(400)))  # minified_single_line (>4000无换行)
    # 5 篇超长多段落中文文档（每篇 > 6000 字符，测试自然切块与 max_chunks_per_doc）
    for k in range(5):
        zh_rows.append(
            "\n\n".join(
                f"第{k}篇第{p}段：讨论循环神经网络与线性注意力的数值稳定性，参数序号 {k * 1000 + p * 37}，"
                f"采样标记 {hex(k * 997 + p * 53)}，覆盖中文技术长文切块测试。"
                for p in range(90)
            )
        )
    # 充足正常中文文档
    n_zh = 4 if exhaust_domain == "zh" else 480
    for i in range(n_zh):
        zh_rows.append(_make_unique_text("中文技术文档分析", i, repeat_lines=6))
    pq.write_table(pa.table({"text": zh_rows}), raw_root / "zh_main" / "part_000.parquet")

    # zh_small：故意放极少文档验证“单子桶耗尽仅同域重归一”
    with open(raw_root / "zh_small" / "tiny.jsonl", "w", encoding="utf-8") as fh:
        for i in range(8):
            fh.write(json.dumps({"text": _make_unique_text("中文小桶文档", i, repeat_lines=4)}, ensure_ascii=False) + "\n")

    # en_main：jsonl.gz
    n_en = 4 if exhaust_domain == "en" else 400
    with gzip.open(raw_root / "en_main" / "part_000.jsonl.gz", "wt", encoding="utf-8") as fh:
        for i in range(n_en):
            fh.write(json.dumps({"text": _make_unique_text("English science article", i, repeat_lines=6)}) + "\n")

    # code_main：parquet（含顶层 def/class 边界）
    n_code = 4 if exhaust_domain == "code" else 300
    code_rows = []
    for i in range(n_code):
        code_rows.append(
            "\n".join(
                f"def solve_{i}_{j}(x: int) -> int:\n"
                f"    acc = (x * {i + j + 3}) ^ {i * 19 + j * 11}\n"
                f"    return acc + {j * 7 + 1}\n"
                for j in range(6)
            )
        )
    pq.write_table(pa.table({"content": code_rows}), raw_root / "code_main" / "part_000.parquet")

    # math_main：含 1 个纯元数据 parquet（应跳过） + 1 个有效 parquet
    pq.write_table(
        pa.table({"file_info": ["meta.tex"], "repo_info": ["math/meta"]}),
        raw_root / "math_main" / "000_metadata_only.parquet",
    )
    n_math = 4 if exhaust_domain == "math" else 260
    math_rows = [
        _make_unique_text("Theorem proof derivation sum_{k=1}^n k^2 =", i, repeat_lines=5)
        for i in range(n_math)
    ]
    pq.write_table(pa.table({"text": math_rows}), raw_root / "math_main" / "001_valid.parquet")
    return spec


def test_end_to_end_build_mix_and_dataset_parity(tmp_path):
    raw_root = tmp_path / "raw"
    spec = _create_toy_corpus(raw_root)
    tok = ByteTokenizer()
    out_dir = tmp_path / f"toy-mix-{tok.fingerprint}"

    manifest = pm.build_mix(
        raw_root=raw_root,
        out_dir=out_dir,
        tok_kind="byte",
        tok_dir=None,
        total_tokens=200_000,
        num_shards=4,
        workers=1,
        overwrite=True,
        domain_spec=spec,
        seed=42,
        max_doc_chars=300,
        max_chunk_tokens=256,
        max_chunks_per_doc=4,
        reservoir_size=32,
        l_bar=128.0,
        val_fraction=0.20,
        seq_len=64,
        eval_batches=32,        # 32 * 8 * 64 = 16,384 tokens（256/16384 = 1.56%，同比例复刻 50M 4096/262144）
        train_window=4_096,
    )

    assert manifest["gate_passed"] is True
    assert manifest["audit"]["failed_gates"] == []
    assert manifest["skipped_metadata_files"] == ["math_main/000_metadata_only.parquet"]
    assert manifest["filtered_low_entropy_docs"] >= 5
    for reason in ("too_short", "control_corrupt", "repeated_lines", "low_entropy_64", "minified_single_line"):
        assert manifest["filtered_by_reason"].get(reason, 0) >= 1

    # 无 .tmp 残留；所有分片均为 uint16 且以 BOS 开头
    assert list(out_dir.glob("*.tmp")) == []
    shards = sorted(out_dir.glob("shard_*.npy"))
    assert len(shards) == 4
    for sp in shards:
        arr = np.load(sp, mmap_mode="r")
        assert arr.dtype == np.uint16
        assert int(arr[0]) == tok.bos_id

    # 文档长度上限硬约束
    w_audit = manifest["audit"]["window_32k_audit"]
    assert w_audit["max_single_doc_tokens"] <= 256
    assert w_audit["all_domains_present_frac"] >= 0.95
    assert manifest["doc_len_percentiles"]["max"] <= 256

    # 同域子桶耗尽重归一：zh_small 极小但 zh 总占比仍紧贴 40%
    assert manifest["by_bucket"]["zh_small"] > 0
    assert manifest["by_bucket"]["zh_main"] > manifest["by_bucket"]["zh_small"]
    assert abs(manifest["audit"]["global_domain"]["ratios"]["zh"] - 0.40) <= 0.015

    # 验证切点与 src.dataset.prepare_corpus 100% 逐位一致
    cfg = DataConfig(kind="byte", corpus=str(out_dir), val_fraction=0.20, tokenizer_dir=None)
    ds = prepare_corpus(cfg, tok, tmp_path)
    vc = manifest["audit"]["val_cut"]
    assert ds["val_start"] == (vc["shard_idx"], vc["shard_offset"])
    assert ds["total_tokens"] == manifest["total_tokens"]
    assert ds["total_docs"] == manifest["total_docs"]


def test_build_mix_raises_on_whole_domain_exhaustion(tmp_path):
    raw_root = tmp_path / "raw"
    spec = _create_toy_corpus(raw_root, exhaust_domain="math")
    tok = ByteTokenizer()
    out_dir = tmp_path / f"exhaust-{tok.fingerprint}"

    with pytest.raises(RuntimeError, match="已耗尽"):
        pm.build_mix(
            raw_root=raw_root,
            out_dir=out_dir,
            tok_kind="byte",
            tok_dir=None,
            total_tokens=160_000,
            num_shards=2,
            workers=1,
            overwrite=True,
            domain_spec=spec,
            max_doc_chars=800,
            max_chunk_tokens=512,
            reservoir_size=16,
            val_fraction=0.10,
            seq_len=64,
            eval_batches=8,
            train_window=8_192,
        )
    # 失败后不得遗留 .tmp 文件
    assert list(out_dir.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# 6. 五道强制门禁通过与逐项拦截行为（含 CLI 非零退出）
# ---------------------------------------------------------------------------

def _synthetic_metas(
    doc_lens: list[int],
    doc_doms: list[int],
    n_shards: int = 2,
) -> list[dict]:
    per = len(doc_lens) // n_shards
    metas = []
    for s in range(n_shards):
        lo = s * per
        hi = len(doc_lens) if s == n_shards - 1 else (s + 1) * per
        l_arr = np.array(doc_lens[lo:hi], dtype=np.int32)
        d_arr = np.array(doc_doms[lo:hi], dtype=np.uint8)
        metas.append({
            "shard": s,
            "tokens": int(l_arr.sum()),
            "doc_lens": l_arr,
            "doc_doms": d_arr,
        })
    return metas


def _balanced_pattern(n_cycles: int, unit_len: int = 200) -> tuple[list[int], list[int]]:
    # 严格 40/30/18/12 配比（每 50 篇 = 20 zh, 15 en, 9 code, 6 math，均匀打散）
    # 按缺口生成单周期 50 篇顺序，确保任意小窗均极度均衡
    ratios = [0.40, 0.30, 0.18, 0.12]
    counts = [0, 0, 0, 0]
    cycle: list[int] = []
    for step in range(50):
        deficits = [ratios[d] * (step + 1) - counts[d] for d in range(4)]
        best = int(np.argmax(deficits))
        cycle.append(best)
        counts[best] += 1
    doms = cycle * n_cycles
    lens = [unit_len] * len(doms)
    return lens, doms


def test_audit_gates_pass_and_individually_reject():
    # 基线：100 周期 × 50 篇 × 200 tok = 1,000,000 tok → 5 道门禁全过
    lens, doms = _balanced_pattern(100, unit_len=200)
    metas = _synthetic_metas(lens, doms, n_shards=4)
    passed, audit = pm.audit_corpus_mix(
        metas,
        pm.DOMAIN_SPEC,
        max_chunk_tokens=4096,
        val_fraction=0.05,
        seq_len=128,
        eval_batches=16,  # 16 * 8 * 128 = 16,384 tok
        train_window=32_768,
    )
    assert passed is True
    assert audit["failed_gates"] == []

    # Gate 1 拦截：全局 zh 偏高 (+6%)
    doms_g1 = [0 if (i % 10 == 0 and d == 1) else d for i, d in enumerate(doms)]
    # 再推高一点确保 > 1.5%
    doms_g1 = [0 if (i % 4 == 0 and d == 1) else d for i, d in enumerate(doms)]
    p1, a1 = pm.audit_corpus_mix(
        _synthetic_metas(lens, doms_g1, 4), pm.DOMAIN_SPEC,
        max_chunk_tokens=4096, val_fraction=0.05, seq_len=128, eval_batches=16, train_window=32_768,
    )
    assert p1 is False
    assert "gate1_global_domain" in a1["failed_gates"]

    # Gate 2 拦截：全局大致均衡，但尾部 5% val_split 几乎全为 zh
    doms_g2 = list(doms)
    n_tail = int(len(doms_g2) * 0.05)
    for i in range(len(doms_g2) - n_tail, len(doms_g2)):
        doms_g2[i] = 0
    p2, a2 = pm.audit_corpus_mix(
        _synthetic_metas(lens, doms_g2, 4), pm.DOMAIN_SPEC,
        max_chunk_tokens=4096, val_fraction=0.05, seq_len=128, eval_batches=16, train_window=32_768,
    )
    assert p2 is False
    assert "gate2_val_split" in a2["failed_gates"]

    # Gate 3 拦截：eval_window 内丢失 math 域（0% < 0.5 * 0.12），但 val_split 其余部分补回
    doms_g3 = list(doms)
    val_start_idx = len(doms_g3) - int(len(doms_g3) * 0.05)  # 4750
    # 前 85 篇（17,000 tok > 16,384 eval_window）内把 math(3) 全替换为 zh(0)
    for i in range(val_start_idx, val_start_idx + 85):
        if doms_g3[i] == 3:
            doms_g3[i] = 0
    # 后段把等价数量的 zh(0) 换回 math(3)，使 val_split 整体保持均衡
    swapped = 0
    for i in range(val_start_idx + 90, len(doms_g3)):
        if doms_g3[i] == 0 and swapped < 10:
            doms_g3[i] = 3
            swapped += 1
    p3, a3 = pm.audit_corpus_mix(
        _synthetic_metas(lens, doms_g3, 4), pm.DOMAIN_SPEC,
        max_chunk_tokens=4096, val_fraction=0.05, seq_len=128, eval_batches=16, train_window=32_768,
    )
    assert p3 is False
    assert "gate3_eval_window" in a3["failed_gates"]
    assert a3["eval_window"]["tokens"]["math"] == 0

    # Gate 4a 拦截：单篇文档超 max_chunk_tokens
    lens_g4a = list(lens)
    lens_g4a[10] = 5000  # > 4096
    p4a, a4a = pm.audit_corpus_mix(
        _synthetic_metas(lens_g4a, doms, 4), pm.DOMAIN_SPEC,
        max_chunk_tokens=4096, val_fraction=0.05, seq_len=128, eval_batches=16, train_window=32_768,
    )
    assert p4a is False
    assert "gate4_window_32k_and_doc_cap" in a4a["failed_gates"]
    assert a4a["window_32k_audit"]["doc_cap_ok"] is False

    # Gate 4b 拦截：大块顺序桶写（模拟旧版 n_rounds=16 病灶 → 32k 窗单域刷屏）
    n_tot = len(lens)
    doms_block = (
        [0] * int(n_tot * 0.40)
        + [1] * int(n_tot * 0.30)
        + [2] * int(n_tot * 0.18)
        + [3] * (n_tot - int(n_tot * 0.40) - int(n_tot * 0.30) - int(n_tot * 0.18))
    )
    p4b, a4b = pm.audit_corpus_mix(
        _synthetic_metas(lens, doms_block, 4), pm.DOMAIN_SPEC,
        max_chunk_tokens=4096, val_fraction=0.05, seq_len=128, eval_batches=16, train_window=32_768,
    )
    assert p4b is False
    assert "gate4_window_32k_and_doc_cap" in a4b["failed_gates"]
    assert a4b["window_32k_audit"]["all_domains_present_frac"] < 0.95


def test_cli_exits_nonzero_when_gate_fails(tmp_path, monkeypatch):
    """门禁不通过时，CLI main() 必须非零退出且仍落盘含 gate_passed=False 的 manifest。"""
    raw_root = tmp_path / "raw"
    spec = _create_toy_corpus(raw_root)
    tok = ByteTokenizer()
    out_dir = tmp_path / f"fail-cli-{tok.fingerprint}"

    # 覆盖 DOMAIN_SPEC 为玩具域，并用极严厉的阈值（通过 monkeypatch）强制触发门禁拦截
    monkeypatch.setattr(pm, "DOMAIN_SPEC", spec)
    monkeypatch.setattr(pm, "GATE4_32K_MAX_SPIKE_OVER_TARGET", -0.01)

    with pytest.raises(SystemExit) as exc_info:
        pm.main([
            "--raw-root", str(raw_root),
            "--tokenizer-kind", "byte",
            "--out", str(out_dir),
            "--total-tokens", "80000",
            "--shards", "2",
            "--workers", "1",
            "--max-doc-chars", "800",
            "--max-chunk-tokens", "512",
            "--reservoir-size", "16",
            "--val-fraction", "0.10",
            "--seq-len", "64",
            "--eval-batches", "8",
            "--train-window", "4096",
            "--overwrite",
        ])
    assert exc_info.value.code != 0
    manifest = json.loads((out_dir / "mix_manifest.json").read_text(encoding="utf-8"))
    assert manifest["gate_passed"] is False
    assert "gate4_window_32k_and_doc_cap" in manifest["audit"]["failed_gates"]


def test_deterministic_seed_across_workers(tmp_path):
    """PCG64(seed + shard_id) 在 workers=1 与 workers=2 下逐分片逐 token 确定一致。"""
    raw_root = tmp_path / "raw"
    spec = _create_toy_corpus(raw_root)
    out1 = tmp_path / "out_w1-byte-v1"
    out2 = tmp_path / "out_w2-byte-v1"
    common = dict(
        raw_root=raw_root,
        tok_kind="byte",
        tok_dir=None,
        total_tokens=160_000,
        num_shards=2,
        overwrite=True,
        domain_spec=spec,
        seed=77,
        max_doc_chars=300,
        max_chunk_tokens=256,
        reservoir_size=32,
        l_bar=128.0,
        val_fraction=0.20,
        seq_len=64,
        eval_batches=32,
        train_window=4_096,
    )
    m1 = pm.build_mix(out_dir=out1, workers=1, **common)
    m2 = pm.build_mix(out_dir=out2, workers=2, **common)
    assert m1["gate_passed"] is True and m2["gate_passed"] is True
    for s in range(2):
        a1 = np.load(out1 / f"shard_{s:03d}.npy")
        a2 = np.load(out2 / f"shard_{s:03d}.npy")
        assert np.array_equal(a1, a2)


def test_corpus_prep_module_eliminates_script_cross_imports():
    """验证公共原语已抽入 src.corpus_prep，且 prepare_v030 / prepare_v040 不再互引 prepare_50m_mix。"""
    import src.corpus_prep as cp

    for sym in (
        "DOMAIN_SPEC",
        "BucketReservoir",
        "prefilter_bucket_files",
        "is_degenerate_text",
        "split_long_doc_natural",
        "audit_corpus_mix",
        "_get_worker_tokenizer",
        "_iter_bucket_chunks_for_shard",
        "_weighted_choice",
        "_compute_val_cut_from_metas",
    ):
        assert getattr(pm, sym) is getattr(cp, sym), f"重导出不一致: {sym}"

    root = Path(__file__).resolve().parents[1]
    for rel in ("scripts/prepare_v030_50b_corpus.py", "scripts/prepare_v040_sleep_books.py"):
        txt = (root / rel).read_text(encoding="utf-8")
        assert "prepare_50m_mix" not in txt, f"{rel} 仍残留 prepare_50m_mix 脚本互引"
        assert "corpus_prep" in txt, f"{rel} 未从 src.corpus_prep 导入"


