# -*- coding: utf-8 -*-
"""为 Loop-Omni-∞ 50M 本地代理构建四域均衡 SuperBPE-64k 编码语料包。

公共语料清洗/蓄水池/门禁原语已抽离至 `src/corpus_prep.py`；本脚本保留原名重导出
与 50M 四域分片编码 CLI 入口，零破坏 `scripts/autodl_prep_data.sh` 与既有测试。

严格遵循 archived/docs/loop_omni_infinity_master_spec.md §5.1.1 规约：
1. 文件级 Schema 预检：启动前仅读 .parquet Arrow Schema，剔除无正文列的纯元数据分片，
   记录 skipped_metadata_files，避免空文件占位耗尽子桶；
2. 纯机械退化文本过滤：最小长度（散文 64 字符 / 代码与数学 32 字符）、\ufffd/控制符 >5%、
   连续相同非空行 >=20 次、64 字符滑动块去重率 <0.25、或 minified 单行超长代码（>4000 字符无换行），
   统计进 filtered_low_entropy_docs；
3. 阶段化超长文档自然边界切块 split_long_doc_natural：50M 默认 max_doc_chars=12000、
   max_chunk_tokens=4096、max_chunks_per_doc=8；在 [0.65*max_doc_chars, max_doc_chars] 内
   逆向优先 "\n\n" → 代码顶层声明/换行 → 句末标点 → 硬切，尾段 <128 字符并回前段（宽容 +256）；
4. 256 槽蓄水池 + 文档级实时缺口加权随机交错写入：废除桶级大块写，采用 PCG64(seed + shard_id)
   与平滑常数 L_bar=1024 实时按域/子桶正缺口加权随机抽样，严格写入 [BOS] + ids (uint16)，
   单子桶耗尽仅同域重归一、整域耗尽立即报错停工；
5. mix_manifest.json 五道强制校验门禁（与 src.dataset.compute_val_cut 同源切点）：
   全局域占比、尾部 val_split、精确 eval_window（默认 262,144 tok，并验 131,072 窗）、
   全域 32k 训练窗均匀度与单篇上限、去污清账与文档长度分位数；任一门禁不通过直接非零退出。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus_prep import (  # noqa: E402, F401
    BucketReservoir,
    DEFAULT_L_BAR,
    DEFAULT_MAX_CHUNKS_PER_DOC,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_MAX_DOC_CHARS,
    DEFAULT_MIN_TAIL_CHARS,
    DEFAULT_RESERVOIR_SIZE,
    DEFAULT_SEED,
    DEFAULT_TAIL_SLACK_CHARS,
    DOMAIN_SPEC,
    GATE1_GLOBAL_MAX_DIFF,
    GATE2_VAL_SPLIT_MAX_DIFF,
    GATE3_EVAL_WIN_MAX_DIFF,
    GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET,
    GATE4_32K_MAX_SPIKE_OVER_TARGET,
    GATE4_32K_MIN_ALL_DOMAINS_FRAC,
    MAX_CONSECUTIVE_IDENTICAL_LINES,
    MAX_CTRL_RATIO,
    MAX_SINGLE_LINE_CHARS,
    MIN_DOC_CHARS_CODE_MATH,
    MIN_DOC_CHARS_PROSE,
    MIN_SLIDING_DEDUP_RATIO,
    SLIDING_DEDUP_WINDOW,
    _BAD_CTRL_RE,
    _CODE_SPLIT_MARKERS,
    _SENTENCE_END_EN,
    _SENTENCE_END_ZH,
    _SENTENCE_TRAIL_CLOSERS,
    _compute_val_cut_from_metas,
    _eval_window_audit,
    _find_sentence_break,
    _get_worker_tokenizer,
    _interval_domain_counts,
    _iter_bucket_chunks_for_shard,
    _min_doc_chars_for_domain,
    _parquet_has_text_column,
    _sliding_dedup_below,
    _weighted_choice,
    audit_corpus_mix,
    is_degenerate_text,
    prefilter_bucket_files,
    split_long_doc_natural,
)
from src.evaluate import EVAL_BATCH_ROWS  # noqa: E402
from src.tok_encode import CHUNK_TOKENS, HDR_ROOM, _patch_npy_header  # noqa: E402
from src.tokenizer import load_tokenizer  # noqa: E402

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_RAW_ROOT = Path(r"F:\数据集\loop_omni_corpus\raw")
DEFAULT_TOKENIZER = PROJECT_ROOT / "assets" / "tokenizer" / "superbpe-64k"


def _build_one_shard(
    shard_id: int,
    num_shards: int,
    shard_tokens: int,
    bucket_files: dict[str, list[str]],
    out_path_str: str,
    tok_kind: str,
    tok_dir: str | None,
    overwrite: bool,
    domain_spec: dict[str, dict[str, object]],
    seed: int,
    max_doc_chars: int,
    max_chunk_tokens: int,
    max_chunks_per_doc: int,
    reservoir_size: int,
    l_bar: float,
) -> dict:
    t0 = time.perf_counter()
    out_path = Path(out_path_str)
    if out_path.exists() and not overwrite:
        arr = np.load(out_path, mmap_mode="r")
        return {
            "shard": shard_id,
            "file": out_path.name,
            "skipped": True,
            "tokens": int(len(arr)),
            "docs": 0,
            "by_domain": {},
            "by_bucket": {},
            "filtered_by_reason": {},
            "doc_lens": np.zeros(0, dtype=np.int32),
            "doc_doms": np.zeros(0, dtype=np.uint8),
            "dt_s": time.perf_counter() - t0,
        }

    tok = _get_worker_tokenizer(tok_kind, tok_dir)
    bos_id = int(tok.bos_id)
    if max_chunk_tokens < 2:
        raise ValueError(f"max_chunk_tokens 必须 >= 2（含 BOS），收到 {max_chunk_tokens}")
    max_body_tokens = max_chunk_tokens - 1

    rng = np.random.Generator(np.random.PCG64(int(seed) + int(shard_id)))
    filter_counts: dict[str, int] = {}

    dom_names = list(domain_spec.keys())
    dom_to_id = {d: i for i, d in enumerate(dom_names)}
    raw_ratio_sum = sum(float(domain_spec[d]["ratio"]) for d in dom_names)
    if raw_ratio_sum <= 0.0:
        raise ValueError("DOMAIN_SPEC 总配比必须 > 0")
    dom_ratios = {d: float(domain_spec[d]["ratio"]) / raw_ratio_sum for d in dom_names}

    active_buckets: dict[str, dict[str, float]] = {}
    reservoirs: dict[str, BucketReservoir] = {}
    bucket_done: dict[str, int] = {}
    domain_done: dict[str, int] = {d: 0 for d in dom_names}

    for dom in dom_names:
        spec_buckets = dict(domain_spec[dom]["buckets"])  # type: ignore[arg-type]
        avail = {b: float(w) for b, w in spec_buckets.items() if bucket_files.get(b)}
        if not avail or sum(avail.values()) <= 0.0:
            raise RuntimeError(f"shard {shard_id}: 域 {dom!r} 下没有任何可用语料文件")
        active_buckets[dom] = avail
        for b in avail:
            bucket_done[b] = 0
            it = _iter_bucket_chunks_for_shard(
                bucket_files[b],
                shard_id=shard_id,
                num_shards=num_shards,
                domain=dom,
                max_doc_chars=max_doc_chars,
                max_chunks_per_doc=max_chunks_per_doc,
                filter_counts=filter_counts,
            )
            reservoirs[b] = BucketReservoir(it, capacity=reservoir_size)

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    write_buf: list[int] = []
    flushed_tokens = 0
    total_tokens = 0
    total_docs = 0
    doc_lens: list[int] = []
    doc_doms: list[int] = []

    def flush_buf(fh) -> None:
        nonlocal write_buf, flushed_tokens
        if write_buf:
            fh.write(np.array(write_buf, dtype=np.uint16).tobytes())
            flushed_tokens += len(write_buf)
            write_buf = []

    try:
        with open(tmp_path, "wb") as fh:
            fh.write(b" " * HDR_ROOM)

            while total_tokens < shard_tokens:
                # 1. 计算活跃域实时缺口 Δ_d = p_d * (T_cur + L_bar) - T_dom[d]
                pos_doms: list[str] = []
                pos_weights: list[float] = []
                for d in dom_names:
                    deficit = dom_ratios[d] * (total_tokens + l_bar) - domain_done[d]
                    if deficit > 0.0:
                        pos_doms.append(d)
                        pos_weights.append(deficit)
                if not pos_doms:
                    pos_doms = dom_names
                    pos_weights = [dom_ratios[d] for d in dom_names]

                dom = _weighted_choice(rng, pos_doms, pos_weights)
                dom_id = dom_to_id[dom]

                # 2. 在选定域内按同构子桶缺口抽子桶并从 256 槽蓄水池弹出切块
                wrote_doc = False
                while active_buckets[dom]:
                    b_map = active_buckets[dom]
                    w_sum = sum(b_map.values())
                    b_names = list(b_map.keys())
                    # 同域活跃子桶实时 token 和（子桶耗尽重归一后保持 L_bar 紧度）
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

                    bkt = _weighted_choice(rng, b_pos, b_weights)
                    chunk = reservoirs[bkt].pop_random(rng)
                    if chunk is None:
                        # 子桶耗尽：仅从同域活跃集合中剔除，余量在同域自动重归一
                        del active_buckets[dom][bkt]
                        continue

                    ids = tok.encode(chunk)
                    if not ids:
                        continue
                    # 防止异常词表或脏输入把 bos_id 编进正文破坏 doc_index 边界
                    if bos_id in ids:
                        ids = [t for t in ids if t != bos_id]
                        if not ids:
                            continue
                    if len(ids) > max_body_tokens:
                        ids = ids[:max_body_tokens]

                    write_buf.append(bos_id)
                    write_buf.extend(ids)
                    n_add = 1 + len(ids)

                    total_tokens += n_add
                    domain_done[dom] += n_add
                    bucket_done[bkt] += n_add
                    total_docs += 1
                    doc_lens.append(n_add)
                    doc_doms.append(dom_id)
                    wrote_doc = True

                    if len(write_buf) >= CHUNK_TOKENS:
                        flush_buf(fh)
                    if (total_docs & 2047) == 0 and hasattr(tok, "clear_cache"):
                        tok.clear_cache()
                    break

                if not wrote_doc:
                    raise RuntimeError(
                        f"shard {shard_id}: 域 {dom!r} 下全部子桶已耗尽"
                        f"（已写 {total_tokens:,}/{shard_tokens:,} tokens），"
                        "禁止静默借用他域改变配比"
                    )

            flush_buf(fh)

        if flushed_tokens != total_tokens:
            raise RuntimeError(
                f"shard {shard_id}: 落盘 token 数不一致 ({flushed_tokens} != {total_tokens})"
            )

        _patch_npy_header(tmp_path, total_tokens)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        if hasattr(tok, "clear_cache"):
            tok.clear_cache()

    return {
        "shard": shard_id,
        "file": out_path.name,
        "skipped": False,
        "tokens": int(total_tokens),
        "docs": int(total_docs),
        "by_domain": domain_done,
        "by_bucket": bucket_done,
        "filtered_by_reason": filter_counts,
        "doc_lens": np.array(doc_lens, dtype=np.int32),
        "doc_doms": np.array(doc_doms, dtype=np.uint8),
        "dt_s": time.perf_counter() - t0,
    }


def build_mix(
    *,
    raw_root: Path,
    out_dir: Path,
    tok_kind: str = "bpe",
    tok_dir: Path | None = DEFAULT_TOKENIZER,
    total_tokens: int = 268_435_456,
    num_shards: int = 16,
    workers: int = 8,
    overwrite: bool = False,
    domain_spec: dict[str, dict[str, object]] | None = None,
    seed: int = DEFAULT_SEED,
    max_doc_chars: int = DEFAULT_MAX_DOC_CHARS,
    max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    max_chunks_per_doc: int = DEFAULT_MAX_CHUNKS_PER_DOC,
    reservoir_size: int = DEFAULT_RESERVOIR_SIZE,
    l_bar: float = DEFAULT_L_BAR,
    val_fraction: float = 0.02,
    seq_len: int = 1024,
    eval_batches: int = 32,
    train_window: int = 32_768,
) -> dict:
    """执行全流程编排：Schema 预检 → 多分片交错编码 → 五道门禁审计 → 原子落盘 manifest。"""
    if domain_spec is None:
        domain_spec = DOMAIN_SPEC
    raw_root = Path(raw_root)
    if not raw_root.is_dir():
        raise FileNotFoundError(f"原始语料根目录不存在：{raw_root}")

    tok_dir_str = str(tok_dir) if tok_dir is not None else None
    tok = load_tokenizer(tok_kind, tok_dir)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    bucket_files, skipped_metadata_files = prefilter_bucket_files(
        raw_root, domain_spec=domain_spec, max_workers=max(1, workers)
    )
    print(
        f"Schema 预检完成：跳过纯元数据 parquet {len(skipped_metadata_files)} 个",
        flush=True,
    )

    num_shards = max(1, int(num_shards))
    shard_tokens = max(1, int(total_tokens) // num_shards)
    workers = max(1, min(int(workers), num_shards))

    print(
        f"准备编码 {num_shards} 个文档级交错分片 | 每片约 {shard_tokens:,} tokens | "
        f"切块 <= {max_doc_chars:,} chars / {max_chunk_tokens:,} tok (max_chunks={max_chunks_per_doc}) | "
        f"蓄水池 {reservoir_size} 槽 | 并发 {workers} | 输出 {out_dir}",
        flush=True,
    )

    results: list[dict] = []
    if workers == 1:
        for s in range(num_shards):
            res = _build_one_shard(
                s,
                num_shards,
                shard_tokens,
                bucket_files,
                str(out_dir / f"shard_{s:03d}.npy"),
                tok_kind,
                tok_dir_str,
                bool(overwrite),
                domain_spec,
                int(seed),
                int(max_doc_chars),
                int(max_chunk_tokens),
                int(max_chunks_per_doc),
                int(reservoir_size),
                float(l_bar),
            )
            results.append(res)
            tag = "跳过" if res["skipped"] else f"{res['dt_s']:.1f}s"
            print(
                f"  [{len(results)}/{num_shards}] {res['file']} | "
                f"{res['tokens']:,} tok | {res['docs']:,} doc | {tag}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    _build_one_shard,
                    s,
                    num_shards,
                    shard_tokens,
                    bucket_files,
                    str(out_dir / f"shard_{s:03d}.npy"),
                    tok_kind,
                    tok_dir_str,
                    bool(overwrite),
                    domain_spec,
                    int(seed),
                    int(max_doc_chars),
                    int(max_chunk_tokens),
                    int(max_chunks_per_doc),
                    int(reservoir_size),
                    float(l_bar),
                ): s
                for s in range(num_shards)
            }
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                tag = "跳过" if res["skipped"] else f"{res['dt_s']:.1f}s"
                print(
                    f"  [{len(results)}/{num_shards}] {res['file']} | "
                    f"{res['tokens']:,} tok | {res['docs']:,} doc | {tag}",
                    flush=True,
                )

    results.sort(key=lambda r: r["shard"])
    if any(r["skipped"] for r in results):
        raise RuntimeError(
            "检测到部分分片未重新编码（skipped=True），无法产出完整文档级五道门禁审计；"
            "请携带 --overwrite 全量重编以通过门禁校验。"
        )

    total_tok = sum(int(r["tokens"]) for r in results)
    total_docs = sum(int(r["docs"]) for r in results)
    dom_sum: dict[str, int] = {dom: 0 for dom in domain_spec}
    bkt_sum: dict[str, int] = {}
    filtered_by_reason: dict[str, int] = {}

    for r in results:
        for dom, v in (r.get("by_domain") or {}).items():
            dom_sum[dom] = dom_sum.get(dom, 0) + int(v)
        for b, v in (r.get("by_bucket") or {}).items():
            bkt_sum[b] = bkt_sum.get(b, 0) + int(v)
        for reason, cnt in (r.get("filtered_by_reason") or {}).items():
            filtered_by_reason[reason] = filtered_by_reason.get(reason, 0) + int(cnt)

    filtered_low_entropy_docs = int(sum(filtered_by_reason.values()))

    gate_passed, audit = audit_corpus_mix(
        results,
        domain_spec=domain_spec,
        max_chunk_tokens=int(max_chunk_tokens),
        val_fraction=float(val_fraction),
        seq_len=int(seq_len),
        eval_batches=int(eval_batches),
        eval_batch_rows=EVAL_BATCH_ROWS,
        train_window=int(train_window),
        skipped_metadata_files=skipped_metadata_files,
        filtered_low_entropy_docs=filtered_low_entropy_docs,
        filtered_by_reason=filtered_by_reason,
        gate1_max_diff=GATE1_GLOBAL_MAX_DIFF,
        gate2_max_diff=GATE2_VAL_SPLIT_MAX_DIFF,
        gate3_max_diff=GATE3_EVAL_WIN_MAX_DIFF,
        gate3_min_ratio=GATE3_EVAL_WIN_MIN_RATIO_OF_TARGET,
        gate4_min_present_frac=GATE4_32K_MIN_ALL_DOMAINS_FRAC,
        gate4_max_spike=GATE4_32K_MAX_SPIKE_OVER_TARGET,
    )

    decontam = audit["decontamination_audit"]  # type: ignore[index]
    doc_len_percentiles = decontam["doc_len_percentiles"]  # type: ignore[index]

    manifest = {
        "fingerprint": str(tok.fingerprint),
        "vocab_size": int(tok.vocab_size),
        "bos_id": int(tok.bos_id),
        "total_tokens": int(total_tok),
        "total_docs": int(total_docs),
        "shards": len(results),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "gate_passed": bool(gate_passed),
        "by_domain": dom_sum,
        "domain_pct": {
            dom: round(100.0 * v / max(1, total_tok), 2)
            for dom, v in dom_sum.items()
        },
        "by_bucket": bkt_sum,
        "skipped_metadata_files": skipped_metadata_files,
        "filtered_low_entropy_docs": int(filtered_low_entropy_docs),
        "filtered_by_reason": filtered_by_reason,
        "doc_len_percentiles": doc_len_percentiles,
        "config": {
            "seed": int(seed),
            "max_doc_chars": int(max_doc_chars),
            "max_chunk_tokens": int(max_chunk_tokens),
            "max_chunks_per_doc": int(max_chunks_per_doc),
            "reservoir_size": int(reservoir_size),
            "l_bar": float(l_bar),
            "val_fraction": float(val_fraction),
            "seq_len": int(seq_len),
            "eval_batches": int(eval_batches),
            "eval_batch_rows": int(EVAL_BATCH_ROWS),
            "eval_window_tokens": int(eval_batches) * int(EVAL_BATCH_ROWS) * int(seq_len),
            "train_window_tokens": int(train_window),
        },
        "audit": audit,
    }

    manifest_path = out_dir / "mix_manifest.json"
    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)

    eval_pct = audit["eval_window"]["pct"]  # type: ignore[index]
    w32 = audit["window_32k_audit"]  # type: ignore[index]
    print(
        f"编码完成：{total_tok:,} tokens（{total_docs:,} 篇切块）| 耗时 {manifest['elapsed_s']}s | "
        f"全局 {manifest['domain_pct']} | eval_window {eval_pct} | "
        f"32k全4域 {100.0 * w32['all_domains_present_frac']:.2f}% | "
        f"max_doc {w32['max_single_doc_tokens']} | gate_passed={gate_passed}",
        flush=True,
    )
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="生成 Loop-Omni-∞ 四域均衡、自然切块、文档级交错编码分片并执行五道门禁审计"
    )
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--tokenizer-kind", default="bpe", choices=["bpe", "byte"])
    parser.add_argument(
        "--out",
        default=None,
        help="输出目录（默认 data/derived/loop-omni-50m-mix-<fingerprint>）",
    )
    parser.add_argument(
        "--total-tokens",
        type=int,
        default=268_435_456,
        help="目标总 token 数（默认 256Mi = 268,435,456）",
    )
    parser.add_argument("--shards", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-doc-chars", type=int, default=DEFAULT_MAX_DOC_CHARS)
    parser.add_argument("--max-chunk-tokens", type=int, default=DEFAULT_MAX_CHUNK_TOKENS)
    parser.add_argument("--max-chunks-per-doc", type=int, default=DEFAULT_MAX_CHUNKS_PER_DOC)
    parser.add_argument("--reservoir-size", type=int, default=DEFAULT_RESERVOIR_SIZE)
    parser.add_argument("--l-bar", type=float, default=DEFAULT_L_BAR)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--train-window", type=int, default=32_768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    tok_dir: Path | None = None
    if args.tokenizer_kind == "bpe":
        tok_dir = Path(args.tokenizer)
        if not tok_dir.is_absolute():
            tok_dir = PROJECT_ROOT / tok_dir
    tok = load_tokenizer(args.tokenizer_kind, tok_dir)

    if args.out is None:
        out_dir = PROJECT_ROOT / "data" / "derived" / f"loop-omni-50m-mix-{tok.fingerprint}"
    else:
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = PROJECT_ROOT / out_dir

    manifest = build_mix(
        raw_root=Path(args.raw_root),
        out_dir=out_dir,
        tok_kind=args.tokenizer_kind,
        tok_dir=tok_dir,
        total_tokens=args.total_tokens,
        num_shards=args.shards,
        workers=args.workers,
        overwrite=args.overwrite,
        seed=args.seed,
        max_doc_chars=args.max_doc_chars,
        max_chunk_tokens=args.max_chunk_tokens,
        max_chunks_per_doc=args.max_chunks_per_doc,
        reservoir_size=args.reservoir_size,
        l_bar=args.l_bar,
        val_fraction=args.val_fraction,
        seq_len=args.seq_len,
        eval_batches=args.eval_batches,
        train_window=args.train_window,
    )

    if not manifest["gate_passed"]:
        failed = manifest["audit"]["failed_gates"]
        raise SystemExit(
            f"五道强制门禁校验失败（gate_passed=False），未通过项：{failed}；"
            f"详见 {out_dir / 'mix_manifest.json'}"
        )


if __name__ == "__main__":
    main()
