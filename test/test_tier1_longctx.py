# -*- coding: utf-8 -*-
"""Tier-1 超长上下文训练管线、原生无同步 KDA+ Carry 与方案 A 集成验收测试套件。

覆盖：
1. `TokenStream(multi_lane=True)` 与 `AsyncCudaPrefetcher` 多路去相关、`last_lane_continued` 语义与断点续训。
2. `MMShardedDataset(multi_lane_text=True)` 多路文本去相关、`lane_continued` 语义、断点续训与跨卡重分片。
3. `LongBookLaneStream` 整本长书分片（DDP 无重叠）、跨书 `doc_id` 递增/零泄漏、`lane_continued` 语义与断点续训。
4. `LoopOmniV4Model.forward()` 突破 `sequence_len` 硬锁与长上下文 `_effective_m_max(T)`。
5. `kda_carry_state` / `kda_carry_mask` / `return_kda_carry` 在 `ckpt_mode="none"/"kda"/"deep3"/"kda+deep3"/"all"`
   下的前反向严格一致、零 `CheckpointError`、跨微批延续与 `reset_mask` 优先重置，以及 `sleep_delta` 透传。
6. `train.py` 短微批 + 长书微批 token 守恒调度、`long_ckpt_mode` 临时切换恢复、四维 Pareto 采样与续训闭环。
7. 全部 3 份 `configs/loop-omni-*-v0.4.0-*.json` 校验、200M 精确参数核对与 `scripts/run_v040_cloud_ablation.py` 4 臂校验。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checkpoint import load_checkpoint
from src.config import load_config
from src.dataloader import AsyncCudaPrefetcher, TokenStream
from src.loop_omni_v4 import build_loop_omni_v4_model
from src.mm_dataloader import DOC_INDEX_DTYPE, MMShardedDataset
from src.sleep_books import SLEEP_BOOK_INDEX_DTYPE, SLEEP_BOOKS_FORMAT, LongBookLaneStream
import src.train as train_mod
from test.test_loop_omni_v4 import _small_v4_model_cfg


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")


def _make_synthetic_sleep_books(
    root: Path,
    *,
    train_lens: list[int],
    val_lens: list[int],
    use_index_json: bool = False,
    max_tok: int | None = None,
) -> tuple[Path, list[np.ndarray], list[np.ndarray]]:
    """构造内容严格可辨识（含书号+偏移编码）的合成整本长书目录。"""
    root.mkdir(parents=True, exist_ok=True)
    train_books: list[np.ndarray] = []
    val_books: list[np.ndarray] = []
    all_toks: list[np.ndarray] = []
    records = []
    offset = 0

    def _make_book(bid: int, length: int, split_code: int) -> np.ndarray:
        # 首尾固定可辨，内部单调编码保证任意跨书错位立刻暴露
        if max_tok is not None:
            span = max(8, int(max_tok) - 10)
            arr = (10 + ((np.arange(length, dtype=np.int64) + bid * 17) % span)).astype(np.uint16)
        else:
            base = 100 + (bid % 40) * 1000
            arr = (base + (np.arange(length, dtype=np.int64) % 900)).astype(np.uint16)
        arr[0] = 1  # BOS
        arr[-1] = 2  # EOS
        return arr

    for i, ln in enumerate(train_lens):
        b_arr = _make_book(i, ln, 0)
        train_books.append(b_arr)
        all_toks.append(b_arr)
        records.append((offset, ln, 0, 0, 2020, i + 1))
        offset += ln
    for j, ln in enumerate(val_lens):
        b_arr = _make_book(len(train_lens) + j, ln, 1)
        val_books.append(b_arr)
        all_toks.append(b_arr)
        records.append((offset, ln, 0, 1, 2021, 1000 + j))
        offset += ln

    tok_cat = np.concatenate(all_toks, axis=0).astype(np.uint16)
    tok_cat.tofile(root / "tokens.bin")

    if use_index_json:
        idx_obj = {
            "tokens_file": "tokens.bin",
            "dtype": "uint16",
            "total_tokens": int(tok_cat.size),
            "books": [
                {"tok_start": st, "tok_len": ln, "split": ("train" if sp == 0 else "val")}
                for (st, ln, _src, sp, _yr, _bh) in records
            ],
        }
        (root / "index.json").write_text(json.dumps(idx_obj), encoding="utf-8")
    else:
        idx_arr = np.zeros(len(records), dtype=SLEEP_BOOK_INDEX_DTYPE)
        for k, (st, ln, src, sp, yr, bh) in enumerate(records):
            idx_arr[k]["tok_start"] = st
            idx_arr[k]["tok_len"] = ln
            idx_arr[k]["source_id"] = src
            idx_arr[k]["split"] = sp
            idx_arr[k]["year"] = yr
            idx_arr[k]["book_hash"] = bh
        idx_arr.tofile(root / "books_index.bin")
        manifest = {
            "format": SLEEP_BOOKS_FORMAT,
            "gate_passed": True,
            "total_tokens": int(tok_cat.size),
            "total_books": len(records),
            "train_books": len(train_lens),
            "val_books": len(val_lens),
        }
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, train_books, val_books


def _make_synthetic_mm_text_corpus(root: Path, *, n_docs: int = 16, doc_len: int = 96) -> Path:
    """构造含长文本文档的紧凑 v2 MMShardedDataset 目录用于 multi_lane_text 测试。"""
    root.mkdir(parents=True, exist_ok=True)
    s0 = root / "shard_text_000"
    s0.mkdir(parents=True, exist_ok=True)
    toks_list = []
    di = np.zeros(n_docs, dtype=DOC_INDEX_DTYPE)
    off = 0
    for d_i in range(n_docs):
        # 每篇文档使用互斥的唯一数值段，便于直接检测跨行相关性与跨批续接
        arr = (1000 + d_i * 200 + np.arange(doc_len, dtype=np.int64)).astype(np.uint16)
        toks_list.append(arr)
        di[d_i]["tok_start"] = off
        di[d_i]["tok_len"] = doc_len
        off += doc_len
    np.concatenate(toks_list, axis=0).tofile(s0 / "tokens.bin")
    di.tofile(s0 / "doc_index.bin")
    (root / "shards.json").write_text(
        json.dumps({
            "version": 2,
            "vocab_size": 65536,
            "shards": [{
                "shard": 0,
                "dir": "shard_text_000",
                "mod_group": "text",
                "tokens": off,
                "docs": n_docs,
                "vis_patches": 0,
                "aud_mels": 0,
                "val_start_doc_local": n_docs - 2,
            }],
        }),
        encoding="utf-8",
    )
    return root


# ===========================================================================
# 1. TokenStream & MMShardedDataset Multi-Lane Decorrelation & Resume
# ===========================================================================

def test_token_stream_multi_lane_decorrelation_continued_and_resume(tmp_path):
    """验证 TokenStream(multi_lane=True) 均匀错开、无缝衔接、回绕清零、续训逐位等价与 AsyncCudaPrefetcher 对齐。"""
    s0 = tmp_path / "shard_0.npy"
    s1 = tmp_path / "shard_1.npy"
    np.save(s0, np.arange(0, 600, dtype=np.int64))
    np.save(s1, np.arange(600, 1200, dtype=np.int64))

    # 1. 默认 multi_lane=False 保持兼容（last_lane_continued 全 False）
    ts_old = TokenStream([s0, s1], sequence_len=32, device=torch.device("cpu"), multi_lane=False)
    x0_old, _ = ts_old.next_batch(4)
    assert ts_old.last_lane_continued is not None
    assert not ts_old.last_lane_continued.any()
    assert int(x0_old[1, 0].item()) == int(x0_old[0, -1].item()) + 2  # 单游标连续步进 row_len=33
    legacy_state = ts_old.state()
    ts_old.close()

    # 2. multi_lane=True：4 泳道在 1200 token 上均匀错开（间距 300），泳道内无缝推进 x_next[r,0] == y_prev[r,-1]
    ts = TokenStream([s0, s1], sequence_len=32, device=torch.device("cpu"), multi_lane=True)
    x0, y0 = ts.next_batch(4)
    lc0 = ts.last_lane_continued.copy()
    assert lc0.shape == (4,) and not lc0.any()
    starts = [int(x0[r, 0].item()) for r in range(4)]
    assert starts == [0, 300, 600, 900], f"泳道未均匀错开: {starts}"

    # 连续推进多批直到最后一条泳道 (900) 回绕 [900->932->...->1156->回绕到 0]
    prev_y = y0
    saw_wrap_false = False
    saved_state = None
    ref_after_save = []
    for step_i in range(12):
        xb, yb = ts.next_batch(4)
        lcb = ts.last_lane_continued.copy()
        for r in range(4):
            if lcb[r]:
                assert int(xb[r, 0].item()) == int(prev_y[r, -1].item()), f"泳道 {r} 续接断层"
            else:
                assert int(xb[r, 0].item()) == 0, f"泳道 {r} 非续接时未回绕至 _start"
                saw_wrap_false = True
        prev_y = yb
        if step_i == 4:
            saved_state = ts.state()
        elif step_i > 4:
            ref_after_save.append((xb.clone(), yb.clone(), lcb.copy()))
    assert saw_wrap_false, "未触发泳道回绕重置 last_lane_continued=False"
    ts.close()

    # 3. state() / load_state() 精确断点续训（含回绕边界）
    ts_res = TokenStream([s0, s1], sequence_len=32, device=torch.device("cpu"), multi_lane=True)
    ts_res.load_state(saved_state)
    for exp_x, exp_y, exp_lc in ref_after_save:
        rx, ry = ts_res.next_batch(4)
        assert torch.equal(rx, exp_x)
        assert torch.equal(ry, exp_y)
        assert np.array_equal(ts_res.last_lane_continued, exp_lc)
    ts_res.close()

    # 4. 兼容加载旧单游标 state 到 multi_lane=True
    ts_compat = TokenStream([s0, s1], sequence_len=32, device=torch.device("cpu"), multi_lane=True)
    ts_compat.load_state(legacy_state)
    xc, _ = ts_compat.next_batch(4)
    assert int(xc[0, 0].item()) == int(legacy_state["pos"])
    assert len({int(xc[r, 0].item()) for r in range(4)}) == 4
    ts_compat.close()

    # 5. AsyncCudaPrefetcher 与直读 TokenStream(multi_lane=True) 逐批、last_lane_continued 与 state 严格一致
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    ts_ref = TokenStream([s0, s1], sequence_len=32, device=dev, multi_lane=True)
    ts_pf_src = TokenStream([s0, s1], sequence_len=32, device=dev, multi_lane=True)
    with AsyncCudaPrefetcher(ts_pf_src, n_rows=4, device=dev, num_buffers=2) as pf:
        for _ in range(6):
            rx, ry = ts_ref.next_batch(4)
            px, py = pf.next_batch(4)
            assert torch.equal(px, rx)
            assert torch.equal(py, ry)
            assert np.array_equal(pf.last_lane_continued, ts_ref.last_lane_continued)
            assert pf.state() == ts_ref.state()
    ts_ref.close()
    ts_pf_src.close()


def test_mm_sharded_dataset_multi_lane_text_lane_continued_resume_and_reshard(tmp_path):
    """验证 MMShardedDataset(multi_lane_text=True) 去相关、lane_continued、断点续训与跨卡重分片。"""
    mm_dir = _make_synthetic_mm_text_corpus(tmp_path / "mm_ml", n_docs=16, doc_len=96)

    # 1. multi_lane_text=False 严守旧契约（不含 lane_continued 键）
    with MMShardedDataset(mm_dir, sequence_len=32, split="train", seed=11, multi_lane_text=False) as ds_old:
        b_old = ds_old.next_batch(4)
        assert "lane_continued" not in b_old

    # 2. multi_lane_text=True：4 行错开指向不同文档 + lane_continued 严格反映跨批同文档延续
    with MMShardedDataset(mm_dir, sequence_len=32, split="train", seed=11, multi_lane_text=True) as ds:
        b0 = ds.next_batch(4)
        assert "lane_continued" in b0
        assert b0["lane_continued"].dtype == torch.bool and b0["lane_continued"].shape == (4,)
        assert not b0["lane_continued"].any().item()
        # 4 行首词落在不同文档段（间距 200）
        doc_buckets = {int(b0["tokens"][r, 0].item()) // 200 for r in range(4)}
        assert len(doc_buckets) == 4, f"multi_lane_text 未去相关: {b0['tokens'][:, 0].tolist()}"

        # doc_len=96, seq_len=32 -> 批 1、2 全部延续同一篇文档 (True)，批 3 全部切新文档 (False)!
        b1 = ds.next_batch(4)
        assert b1["lane_continued"].all().item()
        for r in range(4):
            assert int(b1["tokens"][r, 0].item()) == int(b0["targets"][r, -1].item())

        st_mid = ds.state()
        b2 = ds.next_batch(4)
        b3 = ds.next_batch(4)
        assert b2["lane_continued"].all().item()
        assert not b3["lane_continued"].any().item()

    # 3. 断点续训逐位一致
    with MMShardedDataset(mm_dir, sequence_len=32, split="train", seed=11, multi_lane_text=True) as ds_res:
        ds_res.load_state(st_mid)
        r2 = ds_res.next_batch(4)
        r3 = ds_res.next_batch(4)
        assert torch.equal(r2["tokens"], b2["tokens"])
        assert torch.equal(r2["lane_continued"], b2["lane_continued"])
        assert torch.equal(r3["tokens"], b3["tokens"])
        assert torch.equal(r3["lane_continued"], b3["lane_continued"])

    # 4. 2 卡 -> 4 卡跨拓扑重分片恢复
    rank_states = []
    for rk in range(2):
        with MMShardedDataset(mm_dir, sequence_len=32, split="train", rank=rk, world_size=2, seed=11, multi_lane_text=True) as d2:
            d2.next_batch(2)
            rank_states.append(d2.state())
    for rk in range(4):
        with MMShardedDataset(mm_dir, sequence_len=32, split="train", rank=rk, world_size=4, seed=11, multi_lane_text=True) as d4:
            info = d4.load_state_from_ranks(rank_states)
            assert info["mode"] == "repartitioned"
            bx = d4.next_batch(2)
            assert bx["tokens"].shape == (2, 32) and bx["lane_continued"].shape == (2,)


# ===========================================================================
# 2. LongBookLaneStream Sharding, doc_id, lane_continued & Resume
# ===========================================================================

@pytest.mark.parametrize("use_index_json", [False, True])
def test_long_book_lane_stream_sharding_doc_id_continued_and_resume(tmp_path, use_index_json: bool):
    """验证 LongBookLaneStream 两种索引格式、DDP 书级无重叠、跨书 doc_id 递增零泄漏、lane_continued 与续训。"""
    # 含超长书 (200 > 64)、整除书 (65 -> 64 pairs 恰好占满 1 批!)、短书 (25 < 64)
    lb_dir, _, _ = _make_synthetic_sleep_books(
        tmp_path / ("lb_json" if use_index_json else "lb_bin"),
        train_lens=[200, 65, 25, 140, 30, 180, 90, 110],
        val_lens=[150, 80, 120, 95],
        use_index_json=use_index_json,
    )

    # 1. DDP 4 卡书本严格不相交
    rank_books = []
    for rk in range(4):
        with LongBookLaneStream(lb_dir, seq_len=64, split="train", rank=rk, world_size=4, seed=7) as st:
            rank_books.append(set(st.book_ids.tolist()))
    for i in range(4):
        for j in range(i + 1, 4):
            assert rank_books[i].isdisjoint(rank_books[j])

    # 2. 确定性顺序 (shuffle=False)：验证 200 -> 65 -> 25 -> 140 的 doc_id / 零跨书泄漏 / lane_continued
    with LongBookLaneStream(lb_dir, seq_len=64, split="train", seed=7, shuffle=False) as st:
        # 批 0: 书 0 [0..64) (len=200, n_pairs=199 -> rem 135)
        x0, y0, d0, c0 = st.next_batch(1)
        assert x0.shape == (1, 64) and y0.shape == (1, 64) and d0.shape == (1, 64) and c0.shape == (1,)
        assert bool(c0[0].item()) is False
        assert (d0 == 0).all().item()
        assert torch.equal(y0[:, :-1], x0[:, 1:])

        # 批 1: 书 0 [64..128) -> lane_continued=True，且 x1[0]==y0[-1]
        x1, y1, d1, c1 = st.next_batch(1)
        assert bool(c1[0].item()) is True
        assert int(x1[0, 0].item()) == int(y0[0, -1].item())
        assert (d1 == 0).all().item()

        # 批 2: 书 0 [128..192) -> lane_continued=True
        x2, y2, d2, c2 = st.next_batch(1)
        assert bool(c2[0].item()) is True
        assert int(x2[0, 0].item()) == int(y1[0, -1].item())
        saved_st = st.state_dict()

        # 批 3: 书 0 余 7 对 [192..199) (doc=0, 末 target == EOS=2!) + 书 1 前 57 对 [0..57) (doc=1, 首 x == BOS=1!)
        x3, y3, d3, c3 = st.next_batch(1)
        assert bool(c3[0].item()) is True
        assert (d3[0, :7] == 0).all().item() and (d3[0, 7:] == 1).all().item()
        assert int(y3[0, 6].item()) == 2, "书尾 target 必须是 EOS(2)，严禁泄漏下本书 BOS"
        assert int(x3[0, 7].item()) == 1, "新书首 token 必须是 BOS(1)"
        # 书内严格 y[t] == x[t+1]
        same_d = d3[0, 1:] == d3[0, :-1]
        assert torch.equal(y3[0, :-1][same_d], x3[0, 1:][same_d])

        # 批 4: 书 1 余 7 对 (doc=0) + 书 2 全 24 对 (doc=1) + 书 3 前 33 对 (doc=2) -> 单批跨 3 本书!
        x4, y4, d4, c4 = st.next_batch(1)
        assert bool(c4[0].item()) is True
        assert d4[0].unique().tolist() == [0, 1, 2]
        assert int(y4[0, 6].item()) == 2 and int(x4[0, 7].item()) == 1
        assert int(y4[0, 30].item()) == 2 and int(x4[0, 31].item()) == 1

    # 3. 精确整除书边界测试：书长 65 (n_pairs == 64 == seq_len) 结束后，下批 lane_continued 必须为 False！
    lb_exact, _, _ = _make_synthetic_sleep_books(
        tmp_path / ("lb_exact_j" if use_index_json else "lb_exact_b"),
        train_lens=[65, 130],
        val_lens=[80],
        use_index_json=use_index_json,
    )
    with LongBookLaneStream(lb_exact, seq_len=64, split="train", shuffle=False) as st_ex:
        _, y_ex0, d_ex0, c_ex0 = st_ex.next_batch(1)
        assert bool(c_ex0[0].item()) is False and (d_ex0 == 0).all().item() and int(y_ex0[0, -1].item()) == 2
        x_ex1, _, d_ex1, c_ex1 = st_ex.next_batch(1)
        assert bool(c_ex1[0].item()) is False, "前批正好在书尾结束，下批切新书必须 lane_continued=False"
        assert int(x_ex1[0, 0].item()) == 1

    # 4. 断点续训逐位一致 + 4->2 重分片
    with LongBookLaneStream(lb_dir, seq_len=64, split="train", seed=7, shuffle=False) as st_res:
        st_res.load_state_dict(saved_st)
        rx3, ry3, rd3, rc3 = st_res.next_batch(1)
        rx4, ry4, rd4, rc4 = st_res.next_batch(1)
        assert torch.equal(rx3, x3) and torch.equal(ry3, y3) and torch.equal(rd3, d3) and torch.equal(rc3, c3)
        assert torch.equal(rx4, x4) and torch.equal(ry4, y4) and torch.equal(rd4, d4) and torch.equal(rc4, c4)

    r4_states = []
    for rk in range(4):
        with LongBookLaneStream(lb_dir, seq_len=64, split="train", rank=rk, world_size=4, seed=7) as s4r:
            s4r.next_batch(1)
            r4_states.append(s4r.state_dict())
    with LongBookLaneStream(lb_dir, seq_len=64, split="train", rank=0, world_size=2, seed=7) as s2r:
        info = s2r.load_state_from_ranks(r4_states)
        assert info["mode"] == "repartitioned"
        bx, by, bd, bc = s2r.next_batch(1)
        assert bx.shape == (1, 64) and bd.shape == (1, 64) and bc.shape == (1,)


# ===========================================================================
# 3. Model Breaking sequence_len & KDA+ Carry Across All 5 ckpt_modes
# ===========================================================================

def test_v4_forward_exceeds_sequence_len_and_long_context_cuda():
    """验证 LoopOmniV4Model.forward() 彻底解除 sequence_len 硬锁，支持 T >> cfg.sequence_len 前反向与自适应 L2。"""
    _require_cuda()
    torch.manual_seed(9101)
    dev = torch.device("cuda")
    mc = _small_v4_model_cfg(
        seq_len=64, vocab_size=512,
        l2_page_size=8, l2_page_max_slots=64, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        ckpt_mode="all",
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=torch.bfloat16).to(dev)
    model.init_weights()

    # _effective_m_max(T) 在 32k / 64k / 128k 下合法无溢出
    for sm in model._slot_modules:
        for t_long in (32768, 65536, 131072):
            mm = sm._effective_m_max(t_long)
            assert isinstance(mm, int) and mm >= t_long

    # T = 512 (8x sequence_len=64) 完整前向 + 反向 + carry
    model.train()
    idx = torch.randint(1, 512, (1, 512), device=dev)
    tgt = torch.randint(1, 512, (1, 512), device=dev)
    model.zero_grad(set_to_none=True)
    _, loss, carry = model(idx, tgt, return_kda_carry=True)
    assert torch.isfinite(loss).item()
    assert carry is not None and set(carry.keys()) == {"prelude.0", "prelude.1", "prelude.2", "core.1", "core.2", "core.3", "coda.0"}
    loss.backward()
    grad_ok = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_ok == sum(1 for p in model.parameters() if p.requires_grad)

    # T = 8192 (128x sequence_len=64) 推理前向冒烟（无长度锁、自适应 L2 零越界）
    model.eval()
    with torch.no_grad():
        idx_8k = torch.randint(1, 512, (1, 8192), device=dev)
        logits_8k, _, carry_8k = model(idx_8k, last_token_only=True, return_kda_carry=True, record_stats=True)
        assert logits_8k.shape == (1, 1, 512) and torch.isfinite(logits_8k).all().item()
        assert carry_8k is not None and torch.isfinite(carry_8k["prelude.0"]["S"]).all().item()
        assert model.last_probes["avg_page_slots"].item() >= 1.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dynamic_core", [False, True])
def test_kda_carry_state_all_ckpt_modes_parity_and_continuity(dtype: torch.dtype, dynamic_core: bool):
    """验证 kda_carry_state 在 5 档 ckpt_mode(none/kda/deep3/kda+deep3/all) 下的前反向严格等价、
    按行掩码延续/清零、reset_mask 优先重置、零 CheckpointError 及 sleep_delta 透传。"""
    _require_cuda()
    torch.manual_seed(9102 + (1 if dtype == torch.bfloat16 else 0) + (2 if dynamic_core else 0))
    dev = torch.device("cuda")
    B, T = 2, 48
    mc = _small_v4_model_cfg(
        seq_len=T, vocab_size=256,
        l2_page_size=4, l2_page_max_slots=8, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
        loop_explore_prob=0.0, slot_rand_open_prob=0.0, page_rand_open_prob=0.0, bw_explore_prob=0.0,
    )
    model = build_loop_omni_v4_model(mc, compute_dtype=dtype).to(dev)
    model.init_weights()
    with torch.no_grad():
        # dynamic_core=True 时让 b_ctrl_loop 略偏 0 使不同行/不同 token 走不同深度（触发变长压实 T_run）
        if hasattr(model, "b_ctrl_loop"):
            model.b_ctrl_loop.fill_(0.35 if dynamic_core else 6.0)
        elif hasattr(model, "b_loop"):
            model.b_loop.fill_(0.35 if dynamic_core else 6.0)
        if hasattr(model, "tau_cold"):
            model.tau_cold.fill_(0.85)
        if hasattr(model, "tau_hot"):
            model.tau_hot.fill_(1.0)
        if hasattr(model, "tau_bw"):
            model.tau_bw.fill_(-1.5)

    idx1 = torch.randint(1, 256, (B, T), device=dev)
    idx2 = torch.randint(1, 256, (B, T), device=dev)
    tgt2 = torch.randint(1, 256, (B, T), device=dev)
    carry_mask = torch.tensor([True, False], dtype=torch.bool, device=dev)  # 行 0 延续，行 1 清零！
    loop_kw = {} if dynamic_core else {"loop_steps": 3}

    # 先跑 chunk 1 采集真实非零 6 层 carry 态（含 Core 多圈 loops）
    model.eval()
    with torch.no_grad():
        _, _, carry1 = model(idx1, **loop_kw, return_kda_carry=True, record_stats=False)
    assert carry1 is not None
    assert carry1["prelude.0"]["S"].abs().max().item() > 1e-4

    # 1. 5 档 ckpt_mode 在 chunk 2（带混合 True/False kda_carry_mask）前反向 & carry 严格一致
    model.train()
    ref_loss = None
    ref_grads: dict[str, torch.Tensor] = {}
    ref_carry = None
    for mode in ("none", "kda", "deep3", "kda+deep3", "all"):
        model.set_ckpt_mode(mode)
        model.zero_grad(set_to_none=True)
        _, loss_m, carry_m = model(
            idx2, tgt2, **loop_kw,
            kda_carry_state=carry1, kda_carry_mask=carry_mask,
            return_kda_carry=True, record_stats=False,
        )
        assert torch.isfinite(loss_m).item(), f"ckpt_mode={mode} loss non-finite"
        loss_m.backward()
        assert model.last_kda_carry is carry_m
        cur_grads = {
            n: p.grad.detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        if ref_loss is None:
            ref_loss = float(loss_m.item())
            ref_grads = cur_grads
            ref_carry = carry_m
        else:
            l_tol = 1e-5 if dtype == torch.float32 else 2e-2
            g_tol = 1e-4 if dtype == torch.float32 else 5e-2
            assert abs(float(loss_m.item()) - ref_loss) < l_tol, f"ckpt_mode={mode} loss mismatch"
            assert set(cur_grads.keys()) == set(ref_grads.keys())
            for n, g_ref in ref_grads.items():
                assert torch.isfinite(cur_grads[n]).all().item()
                if dtype == torch.float32:
                    assert (cur_grads[n] - g_ref).abs().max().item() < g_tol, f"ckpt_mode={mode} grad mismatch on {n}"
                else:
                    rel = (cur_grads[n].float() - g_ref.float()).norm().item() / (g_ref.float().norm().item() + 1e-4)
                    assert rel < 0.03, f"ckpt_mode={mode} BF16 grad mismatch on {n}: rel={rel:.4f}"
            for lk in ("prelude.0", "prelude.1", "prelude.2", "core.1", "core.2", "core.3", "coda.0"):
                assert (carry_m[lk]["S"] - ref_carry[lk]["S"]).abs().max().item() < l_tol
                assert (carry_m[lk]["dwconv"].float() - ref_carry[lk]["dwconv"].float()).abs().max().item() < l_tol

    # 2. FP32 精确语义核验：Prelude KDA+ 2 段拼接 == 整段 2T；行 1 (mask=False) == 零初态；reset_mask 覆盖 carry
    if dtype == torch.float32 and not dynamic_core:
        model.eval()
        with torch.no_grad():
            idx_cat = torch.cat([idx1, idx2], dim=1)  # [B, 2T]
            pre_full = model.forward_waking_prelude(idx_cat, record_stats=False, collect_kda_carry=True)
            pre_c1 = model.forward_waking_prelude(idx1, record_stats=False, collect_kda_carry=True)
            pre_c2_carry = model.forward_waking_prelude(
                idx2, record_stats=False,
                kda_carry_state=pre_c1["kda_pre_carry"], carry_bool=carry_mask, collect_kda_carry=True,
            )
            pre_c2_fresh = model.forward_waking_prelude(idx2, record_stats=False, collect_kda_carry=True)

            # 行 0 (mask=True): e_anchor & 末端 S/dwconv 与整段 2T 后半段严格等价!
            assert (pre_c2_carry["e_anchor"][0] - pre_full["e_anchor"][0, T:]).abs().max().item() < 1e-4
            assert (pre_c2_carry["kda_pre_carry"]["prelude.0"]["S"][0] - pre_full["kda_pre_carry"]["prelude.0"]["S"][0]).abs().max().item() < 1e-4
            # 行 1 (mask=False): 与零初态 fresh 完全一致!
            assert (pre_c2_carry["e_anchor"][1] - pre_c2_fresh["e_anchor"][1]).abs().max().item() < 1e-6
            # 显式 reset_mask[:, 0]=True 严格优先于 carry_bool=True（零跨文档泄漏）
            rst_force = torch.zeros((B, T), dtype=torch.bool, device=dev)
            rst_force[:, 0] = True
            pre_c2_rst = model.forward_waking_prelude(
                idx2, reset_mask=rst_force, record_stats=False,
                kda_carry_state=pre_c1["kda_pre_carry"], carry_bool=torch.ones(B, dtype=torch.bool, device=dev),
                collect_kda_carry=True,
            )
            assert (pre_c2_rst["e_anchor"] - pre_c2_fresh["e_anchor"]).abs().max().item() < 1e-6

            # 3. sleep_delta 递归转发分支完整透传 kda_carry_state / kda_carry_mask / return_kda_carry
            zero_sd = model.zero_sleep_delta(device=dev, dtype=torch.float32)
            lg_plain, _, c_plain = model(
                idx2, loop_steps=2, kda_carry_state=carry1, kda_carry_mask=carry_mask,
                return_kda_carry=True, record_stats=False,
            )
            lg_sd, _, c_sd = model(
                idx2, loop_steps=2, sleep_delta=zero_sd, kda_carry_state=carry1, kda_carry_mask=carry_mask,
                return_kda_carry=True, record_stats=False,
            )
            assert (lg_sd - lg_plain).abs().max().item() < 1e-5
            assert (c_sd["prelude.0"]["S"] - c_plain["prelude.0"]["S"]).abs().max().item() < 1e-5


# ===========================================================================
# 4. train.py Mixed Short+Long Token Conservation, ckpt Switch & Resume E2E
# ===========================================================================

def test_train_mixed_long_short_token_conservation_and_resume_gpu(tmp_path, monkeypatch):
    """验证 _LongShortTokenScheduler 守恒性与 train.py 短+长书混训、long_ckpt_mode 切回、4D Pareto 及断点续训。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    # 1. _LongShortTokenScheduler 严格守恒单元测试
    sched = train_mod._LongShortTokenScheduler(
        local_step_tokens=16384 * 4,
        short_mb_tokens=16384,
        long_mb_tokens=32768,
        long_book_ratio=0.25,
    )
    for _ in range(16):
        plan = sched.next_step_plan()
        assert sum(tok for _, tok in plan) == 16384 * 4
    assert abs(sched.total_long_tokens / float(sched.total_long_tokens + sched.total_short_tokens) - 0.25) < 1e-6

    s_snap = sched.state_dict()
    p_ref = [sched.next_step_plan() for _ in range(4)]
    sched2 = train_mod._LongShortTokenScheduler(
        local_step_tokens=16384 * 4, short_mb_tokens=16384, long_mb_tokens=32768, long_book_ratio=0.25,
    )
    sched2.load_state_dict(s_snap)
    assert [sched2.next_step_plan() for _ in range(4)] == p_ref

    # 2. GPU E2E 短+长混训 -> step 3 落盘 -> 续训 step 4..6
    _require_cuda()
    corpus_txt = tmp_path / "short_corpus.txt"
    corpus_txt.write_text(("Loop-Omni Tier-1 long-context training verification corpus. " * 200 + "\n") * 20, encoding="utf-8")
    lb_dir, _, _ = _make_synthetic_sleep_books(
        tmp_path / "long_books",
        train_lens=[600, 450, 700, 520],
        val_lens=[400, 350],
        max_tok=250,
    )
    # 构造紧凑 byte 级 intent：short_mb = 2*64 = 128, long_seq_len = 256, batch_tokens = 512, ratio = 0.50 -> 每步 1 长 + 2 短 = 512 tok
    intent = {
        "name": "tier1-mixed-e2e",
        "model": {
            "arch": "loop_omni_v4",
            "depth": 8,
            "sequence_len": 64,
            "aspect_ratio": 32,
            "head_dim": 64,
            "n_kv_heads": None,
            "loop_omni_v4": {
                "prelude_layers": 3, "core_layers": 4, "coda_layers": 1,
                "loop_steps": 2, "kda_rank": 64, "d_raw": 128,
                "l2_page_size": 4, "l2_page_max_slots": 16, "l2_top_pages": 4,
                "enable_adaptive_l2_pages": True,
                "page_target_rate": 0.0625, "page_warmup_rate": 0.15, "page_warmup_steps": 2,
                "page_rand_open_prob": 0.005, "page_dual_lr": 0.03, "page_kp": 1.0, "page_gate_bias_init": -0.15,
                "moe_shared_dim": 128, "moe_routed_pc": 4, "moe_routed_dim": 128, "moe_pc_topk": 2,
                "moe_core_shared_dim": 256, "moe_routed_core": 8, "moe_core_routed_dim": 64, "moe_core_topk": 2,
                "pkm_grid": 16, "pkm_key_dim": 32, "pkm_val_dim": 128, "pkm_topk": 4,
                "enable_multimodal": False, "enable_sleep": False,
                "enable_l2_fetch_gate": True, "ckpt_mode": "deep3",
                "loop_max_steps": 4, "loop_warmup_depth": 2.5, "loop_target_depth": 2.0,
                "loop_warmup_steps": 2, "slot_warmup_steps": 2, "bw_warmup_steps": 2,
            },
        },
        "data": {"kind": "byte", "corpus": str(corpus_txt), "val_fraction": 0.2},
        "train": {
            "total_tokens": 512 * 6,
            "batch_tokens": 512,
            "micro_batch_size": 2,
            "lr": 0.002,
            "warmup_steps": 2,
            "warmdown_ratio": 0.3,
            "final_lr_frac": 0.1,
            "grad_clip": 1.0,
            "weight_decay": 0.05,
            "log_every": 1,
            "seed": 42,
            "compute": "bf16",
            "optimizer": "normuon",
            "pareto_beta_prob": 0.35,
            "pareto_beta_min": 0.25,
            "pareto_beta_max": 2.0,
            "multi_lane_batch": True,
            "kda_carry": True,
            "long_books_dir": str(lb_dir),
            "long_seq_len": 256,
            "long_book_ratio": 0.50,
            "long_ckpt_mode": "all",
        },
        "eval": {"eval_every": 6, "eval_batches": 2, "sample_every": -1, "sample_prompts": ["Loop"]},
        "checkpoint": {"save_every": 3},
    }
    cfg_path = tmp_path / "tier1_mixed.json"
    cfg_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "run_tier1"

    # Steps 1..3
    train_mod.main(["--config", str(cfg_path), "--run-dir", str(run_dir), "--device", "cuda", "--max-steps", "3"])
    assert (tmp_path / "data" / "derived" / "short_corpus-byte-v1" / "train.npy").is_file()
    ck3_path = run_dir / "checkpoints" / "step_000003.pt"
    assert ck3_path.is_file()
    ck3 = load_checkpoint(ck3_path, device="cpu")
    ds3 = ck3["data_state"]
    assert ds3["tokens_seen"] == 3 * 512
    assert ds3.get("multi_lane") is True and isinstance(ds3.get("lane_positions"), list)
    assert isinstance(ds3.get("long_book_state"), dict)
    assert isinstance(ds3.get("long_scheduler_state"), dict)
    assert ds3["long_scheduler_state"]["total_long_tokens"] == 3 * 256
    assert ds3["long_scheduler_state"]["total_short_tokens"] == 3 * 256

    # Resume steps 4..6
    train_mod.main(["--run-dir", str(run_dir), "--device", "cuda", "--resume", "--max-steps", "6"])
    ck6 = load_checkpoint(run_dir / "checkpoints" / "step_000006.pt", device="cpu")
    assert ck6["step"] == 6
    assert ck6["data_state"]["tokens_seen"] == 6 * 512
    assert ck6["data_state"]["long_scheduler_state"]["total_long_tokens"] == 6 * 256
    assert ck6["data_state"]["long_scheduler_state"]["total_short_tokens"] == 6 * 256

    metrics = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    step_events = [m for m in metrics if m.get("event") == "step"]
    eval_events = [m for m in metrics if m.get("event") == "eval"]
    assert len(step_events) == 6
    assert eval_events and math.isfinite(eval_events[-1]["val_bpb"])
    for se in step_events:
        assert math.isfinite(se["loss"])
        for pk in (
            "depth_mean",
            "slot_rate",
            "slot_min_head_rate",
            "slot_max_head_rate",
            "page_rate",
            "avg_page_slots",
            "hot_pages_per_tok",
            "fetch_rate",
            "bw_slots_per_tok",
            "tau_cold",
            "tau_hot",
            "tau_bw",
            "b_ctrl_loop",
            "alpha_loop",
            "lambda_loop",
            "w_beta_loop",
        ):
            assert pk in se and math.isfinite(se[pk]), f"Missing/non-finite {pk} in step {se.get('step')}"


# ===========================================================================
# 5. Production Configs, 200M Ledger & Cloud Ablation Arm Validation
# ===========================================================================

def test_v040_all_three_configs_200m_instantiation_and_ablation_arms():
    """校验 3 份 v0.4.0 JSON 配置加载、200M 实例精确参数总账、以及 run_v040_cloud_ablation 4 臂意图构造。"""
    import scripts.run_v040_cloud_ablation as cloud_abl

    expected_plan_a = {
        "prelude_layers": 3,
        "core_layers": 4,
        "coda_layers": 1,
        "enable_adaptive_l2_pages": True,
        "l2_page_min_slots": 4,
        "l2_page_max_slots": 32,
        "page_target_rate": 0.0625,
        "page_warmup_rate": 0.15,
        "page_rand_open_prob": 0.005,
        "page_dual_lr": 0.03,
        "page_kp": 1.0,
        "loop_kp": 1.0,
        "slot_kp": 1.0,
        "bw_kp": 1.0,
        "page_gate_bias_init": -0.15,
    }
    cfgs = {
        "50m": load_config(ROOT / "configs" / "loop-omni-50m-v0.4.0-local.json"),
        "200m_smoke": load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-smoke.json"),
        "200m_20b": load_config(ROOT / "configs" / "loop-omni-200m-v0.4.0-20b.json"),
    }
    for name, c in cfgs.items():
        assert c.model.arch == "loop_omni_v4"
        for k, v in expected_plan_a.items():
            assert c.model.loop_omni_v4[k] == pytest.approx(v), f"{name}: {k} mismatch"
        assert c.train.multi_lane_batch is True
        assert c.train.kda_carry is True
        assert c.train.long_ckpt_mode == "all"

    assert cfgs["50m"].train.long_books_dir == "" and cfgs["50m"].train.long_seq_len == 0
    assert cfgs["200m_smoke"].train.long_books_dir == "" and cfgs["200m_smoke"].train.long_seq_len == 0
    assert cfgs["200m_20b"].train.long_books_dir == "data/derived/loop-omni-v0.4.0-sleep-books"
    assert cfgs["200m_20b"].train.long_seq_len == 32768
    assert cfgs["200m_20b"].train.long_book_ratio == pytest.approx(0.25)

    # 200M 实例化精确参数核对（3+4+1 单金字塔 7 KDA+ : 1 SlotMHA + 可学 alpha_loop）
    c200 = cfgs["200m_20b"]
    c200.model.vocab_size = 65536
    m200 = build_loop_omni_v4_model(c200.model, compute_dtype=torch.float32)
    assert len(m200._slot_modules) == 1
    assert m200.num_params() == 211_830_213
    assert m200.num_scaling_params() == 178_275_781
    ledger = m200.param_ledger()
    assert ledger["waking"] == 200_013_751
    assert ledger["kda"] == 9_254_168
    assert ledger["slot_and_raw"] == 1_677_424
    assert ledger["norms_and_loop"] == 20_485

    # 4 臂云端消融意图校验
    for arm, exp_adapt, exp_ratio, exp_lseq in (
        ("ctrl_4k", False, 0.0, 0),
        ("tier1_32k_fixed_l2", False, 0.25, 32768),
        ("tier1_32k_plan_a", True, 0.25, 32768),
        ("tier1_64k_plan_a", True, 0.25, 65536),
    ):
        args = cloud_abl.parse_args(["--arm", arm, "--steps", "20"])
        _, cfg_arm, _ = cloud_abl.build_arm_intent(args)
        assert cfg_arm.model.loop_omni_v4["enable_adaptive_l2_pages"] is exp_adapt
        assert cfg_arm.model.loop_omni_v4["l2_page_min_slots"] == 4
        assert cfg_arm.model.loop_omni_v4["l2_page_max_slots"] == 32
        assert cfg_arm.model.loop_omni_v4["page_rand_open_prob"] == pytest.approx(0.005)
        assert cfg_arm.train.long_book_ratio == pytest.approx(exp_ratio)
        assert cfg_arm.train.long_seq_len == exp_lseq
        assert cfg_arm.train.multi_lane_batch is True
        assert cfg_arm.train.kda_carry is True
        assert cfg_arm.train.init_vocab_stat_prior is True
        assert cfg_arm.train.init_copy_prior is True


# ===========================================================================
# 6. Regression Tests: evaluate_bpb, generate CLI, Pareto beta_hot, DDP Probes
# ===========================================================================

def test_evaluate_bpb_ignore_index_and_preserves_mode():
    """验证 evaluate_bpb 屏蔽 y<0 (ignore_index=-100) 且退出时还原原 model.training 状态。"""
    import torch.nn as nn
    import torch.nn.functional as F
    from src.evaluate import evaluate_bpb

    torch.manual_seed(2026)
    V = 16
    token_bytes = torch.arange(1, V + 1, dtype=torch.float32)

    class _DummyLM(nn.Module):
        def __init__(self, fused: bool) -> None:
            super().__init__()
            self.emb = nn.Embedding(V, 8)
            self.head = nn.Linear(8, V)
            if fused:
                self.ce_chunk_size = 8

        def forward(self, x: torch.Tensor, targets: torch.Tensor | None = None):
            logits = self.head(self.emb(x))
            if targets is not None:
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
                return None, loss
            return logits, None

    x = torch.randint(0, V, (2, 6), dtype=torch.long)
    y_valid = torch.randint(0, V, (2, 6), dtype=torch.long)
    y_masked = y_valid.clone()
    y_masked[0, 1] = -100
    y_masked[1, 3] = -100
    y_masked[1, 5] = -100
    all_ignored = torch.full((2, 6), -100, dtype=torch.long)

    for fused in (False, True):
        m = _DummyLM(fused=fused)
        # 1. 手工参考 bpb（仅计 y >= 0 位置）
        m.eval()
        with torch.no_grad():
            logits_ref = m.head(m.emb(x)).float()
            loss_all = F.cross_entropy(
                logits_ref.reshape(-1, V), y_masked.reshape(-1), reduction="none", ignore_index=-100,
            )
            valid_mask = y_masked.reshape(-1) >= 0
            ref_bpb = float(
                loss_all[valid_mask].sum()
                / (math.log(2.0) * token_bytes[y_masked.reshape(-1)[valid_mask]].sum())
            )

        # 2. eval 模式下调用 evaluate_bpb（含 -100 与全 -100 批次）必须保持 eval 模式
        m.eval()
        bpb_eval = evaluate_bpb(m, [(x, y_masked), (x, all_ignored)], token_bytes)
        assert m.training is False
        assert math.isfinite(bpb_eval)
        assert bpb_eval == pytest.approx(ref_bpb, rel=1e-5)

        # 3. train 模式下调用 evaluate_bpb 必须恢复 train 模式
        m.train()
        bpb_train = evaluate_bpb(m, [(x, y_masked)], token_bytes)
        assert m.training is True
        assert bpb_train == pytest.approx(ref_bpb, rel=1e-5)


def test_generate_cli_v4_four_axis_budget_flags_and_compat():
    """验证 generate.py 补齐 --beta-hot / --page-bias-offset / --beta-cold 并保持 --beta-s / --beta-storage 兼容。"""
    import src.generate as gen_mod
    from src.model import GPT, GPTConfig

    parser = gen_mod._build_arg_parser()

    # 1. 全四维 v0.4.0 CLI 解析与透传
    args = parser.parse_args([
        "--run-dir", "runs/dummy", "--prompt", "hi",
        "--beta-compute", "0.5",
        "--beta-cold", "0.6",
        "--beta-hot", "0.75",
        "--beta-bw", "0.8",
        "--loop-bias-offset", "0.1",
        "--slot-bias-offset", "-0.2",
        "--page-bias-offset", "0.3",
        "--bw-bias-offset", "-0.1",
    ])
    gen_mod._validate_args(args)
    assert args.beta_cold == pytest.approx(0.6)
    assert args.beta_hot == pytest.approx(0.75)
    assert args.page_bias_offset == pytest.approx(0.3)

    class _FakeV4:
        def generate(
            self, idx, max_new_tokens, temperature=1.0, top_k=None,
            repetition_penalty=1.0, no_repeat_ngram_size=0,
            beta_compute=1.0, beta_cold=None, beta_storage=None, beta_hot=1.0, beta_bw=1.0,
            loop_bias_offset=None, slot_bias_offset=None, page_bias_offset=None, bw_bias_offset=None,
        ):
            return idx

    kw = gen_mod._build_generate_kwargs(_FakeV4(), args)
    assert kw["beta_compute"] == pytest.approx(0.5)
    assert kw["beta_cold"] == pytest.approx(0.6)
    assert kw["beta_hot"] == pytest.approx(0.75)
    assert kw["beta_bw"] == pytest.approx(0.8)
    assert kw["page_bias_offset"] == pytest.approx(0.3)

    # 2. --beta-s 向后兼容别名映射至 beta_storage
    args_alias = parser.parse_args(["--run-dir", "runs/dummy", "--prompt", "hi", "--beta-s", "0.4"])
    gen_mod._validate_args(args_alias)
    assert args_alias.beta_storage == pytest.approx(0.4)
    kw_alias = gen_mod._build_generate_kwargs(_FakeV4(), args_alias)
    assert kw_alias["beta_storage"] == pytest.approx(0.4)

    # 3. 非法 beta_hot / beta_cold / page_bias_offset 必须报错退出
    for bad_argv in (
        ["--run-dir", "runs/dummy", "--prompt", "hi", "--beta-hot", "0.0"],
        ["--run-dir", "runs/dummy", "--prompt", "hi", "--beta-cold", "-0.5"],
        ["--run-dir", "runs/dummy", "--prompt", "hi", "--beta-hot", "nan"],
        ["--run-dir", "runs/dummy", "--prompt", "hi", "--page-bias-offset", "inf"],
    ):
        with pytest.raises(SystemExit):
            gen_mod._validate_args(parser.parse_args(bad_argv))

    # 4. 非 v4 GPT 模型传入新四维参数明确报 SystemExit，且旧 dummy_args（无新属性）不抛 AttributeError
    gpt_m = GPT(GPTConfig(sequence_len=32, vocab_size=257, n_layer=1, n_head=2, n_head_kv=2, n_embd=32, head_dim=16))
    with pytest.raises(SystemExit, match="--beta-hot"):
        gen_mod._build_generate_kwargs(gpt_m, args)

    legacy_args = type("Args", (), {
        "temperature": 0.8, "top_k": 50, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0,
        "beta_compute": None, "beta_storage": None, "beta_bw": None,
        "loop_bias_offset": None, "slot_bias_offset": None, "bw_bias_offset": None,
        "sleep_delta": None, "stream": False, "run_dir": "runs/dummy",
    })()
    kw_legacy = gen_mod._build_generate_kwargs(gpt_m, legacy_args)
    assert kw_legacy["temperature"] == pytest.approx(0.8)


def test_pareto_beta_hot_lower_bound_and_local_accum1_probe_freshness():
    """验证训练期 Pareto 仅采样 beta_compute（beta_cold/hot/bw 恒 1.0 零训练几何阈值）、步内统计清零与探针刷新。"""
    assert train_mod._pareto_beta_hot_bounds(0.2, 2.0) == (0.5, 2.0)
    assert train_mod._pareto_beta_hot_bounds(0.8, 2.0) == (0.8, 2.0)
    assert train_mod._pareto_beta_hot_bounds(0.2, 0.4) == (0.5, 0.5)

    # 1. 大量随机步采样：仅 beta_compute 在 [0.2, 2.0] 探索，beta_cold / beta_hot / beta_bw 严格恒为名义 1.0
    saw_pareto = 0
    saw_low_comp = False
    saw_high_comp = False
    for st in range(10, 410):
        kw, is_p, reset_after = train_mod._plan_v4_microbatch_pareto(
            seed=1234, step=st, mb_idx=0, total_mbs=2,
            pareto_beta_prob=0.5, pareto_start_step=0,
            pareto_beta_min=0.2, pareto_beta_max=2.0,
            adaptive_l2_on=True, supports_beta_cold=True, supports_beta_hot=True,
            is_log_step=False, need_health=False, log_every=10,
            is_first_step=False, step_had_nominal=False,
        )
        assert kw["beta_cold"] == pytest.approx(1.0)
        assert kw["beta_hot"] == pytest.approx(1.0)
        assert kw["beta_bw"] == pytest.approx(1.0)
        if is_p:
            saw_pareto += 1
            assert 0.2 - 1e-12 <= kw["beta_compute"] <= 2.0 + 1e-12
            assert kw["record_stats"] is False
            assert reset_after is False
            if kw["beta_compute"] < 0.45:
                saw_low_comp = True
            if kw["beta_compute"] > 1.3:
                saw_high_comp = True
        else:
            assert kw["beta_compute"] == pytest.approx(1.0)
            assert kw["record_stats"] is True
    assert saw_pareto >= 100 and saw_low_comp and saw_high_comp

    # 2. local_accum == 1 且 log_every > 1：日志步回落名义 beta=1.0 + record_stats=True，不卡滞也不污染控制器
    kw_log, is_p_log, reset_log = train_mod._plan_v4_microbatch_pareto(
        seed=7, step=20, mb_idx=0, total_mbs=1,
        pareto_beta_prob=0.99, pareto_start_step=0,
        pareto_beta_min=0.2, pareto_beta_max=2.0,
        adaptive_l2_on=True, supports_beta_cold=True, supports_beta_hot=True,
        is_log_step=True, need_health=False, log_every=10,
        is_first_step=False, step_had_nominal=False,
    )
    assert is_p_log is False and kw_log["record_stats"] is True and reset_log is False
    assert kw_log["beta_compute"] == pytest.approx(1.0)
    assert kw_log["beta_hot"] == pytest.approx(1.0)

    # 3. local_accum == 1 且 log_every == 1 命中 is_pareto：开启 record_stats=True 刷新探针，且 reset_dual_after=True 保护控制器
    kw_acc1, is_p_acc1, reset_acc1 = train_mod._plan_v4_microbatch_pareto(
        seed=7, step=20, mb_idx=0, total_mbs=1,
        pareto_beta_prob=1.0, pareto_start_step=0,
        pareto_beta_min=0.2, pareto_beta_max=2.0,
        adaptive_l2_on=True, supports_beta_cold=True, supports_beta_hot=True,
        is_log_step=True, need_health=False, log_every=1,
        is_first_step=False, step_had_nominal=False,
    )
    assert is_p_acc1 is True and kw_acc1["record_stats"] is True and reset_acc1 is True
    assert kw_acc1["beta_cold"] == pytest.approx(1.0)
    assert kw_acc1["beta_hot"] == pytest.approx(1.0)
    assert kw_acc1["beta_bw"] == pytest.approx(1.0)

    # 4. _reset_v4_dual_step_counters 彻底清零步内缓冲，使 post_step 不修改阈值与 KKT 影子价
    mc = _small_v4_model_cfg(
        seq_len=32, vocab_size=128,
        l2_page_size=4, l2_page_max_slots=16, l2_top_pages=4,
        enable_l2_fetch_gate=True, enable_adaptive_l2_pages=True,
    )
    m = build_loop_omni_v4_model(mc, compute_dtype=torch.float32)
    for attr in (
        "_step_loop_depth_sum", "_step_loop_tok_cnt",
        "_step_loop_h_sum", "_step_loop_h_cnt",
        "_step_loop_dh_sum", "_step_loop_rel_sum",
        "_step_loop_z0_sum", "_step_loop_z0_sq_sum", "_step_loop_z0_cnt",
        "_step_loop_zr_sum", "_step_loop_zr_sq_sum", "_step_loop_zr_cnt",
        "_step_loop_g_ce_sum", "_step_loop_gc_w_sum",
        "_step_loop_gc_num", "_step_loop_gc_den",
    ):
        buf = getattr(m, attr, None)
        if torch.is_tensor(buf):
            buf.fill_(5.0)
    for sm in m._slot_modules:
        for attr in (
            "_step_nonforced_cnt", "_step_nonforced_hard",
            "_step_page_nonforced_cnt", "_step_page_nonforced_hard",
            "_step_page_tok_cnt", "_step_fetch_cnt", "_step_fetch_hard",
            "_step_bw_slots_sum", "_step_bw_tok_cnt",
            "_step_k_step_sq_sum", "_step_k_step_cnt",
            "_step_slot_step_sq_sum", "_step_slot_step_cnt",
        ):
            buf = getattr(sm, attr, None)
            if torch.is_tensor(buf):
                buf.fill_(6.0)
    ctrl_names = [
        nm for nm in ("b_ctrl_loop", "lambda_loop", "tau_cold", "tau_hot", "tau_bw")
        if hasattr(m, nm) and torch.is_tensor(getattr(m, nm))
    ]
    assert len(ctrl_names) == 5
    before_vals = [getattr(m, nm).clone() for nm in ctrl_names]
    train_mod._reset_v4_dual_step_counters(m)
    for sm in m._slot_modules:
        for extra_attr in (
            "_step_page_tok_cnt", "_step_bw_slots_sum", "_step_bw_tok_cnt",
            "_step_k_step_cnt", "_step_slot_step_cnt",
        ):
            extra_buf = getattr(sm, extra_attr, None)
            if torch.is_tensor(extra_buf):
                assert float(extra_buf.abs().max().item()) == 0.0
    m.post_step()
    for nm, before in zip(ctrl_names, before_vals):
        assert torch.equal(before, getattr(m, nm)), f"{nm} changed after reset + post_step"


def test_reset_v4_dual_step_counters_compat_and_physical_budget_probes():
    """验证 _reset_v4_dual_step_counters 优先委派与 fallback 新缓冲清零、新物理总量探针透传及 Pareto 4D 记录。"""
    import scripts.run_v040_cloud_ablation as cloud_abl
    from src.ddp_utils import DistContext

    # 1. 优先调用模型原生 reset_dual_step_counters()
    called = {"n": 0}

    class _WithReset(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._step_loop_depth_sum = torch.tensor(5.0)

        def reset_dual_step_counters(self) -> None:
            called["n"] += 1
            self._step_loop_depth_sum.zero_()

    m_with = _WithReset()
    train_mod._reset_v4_dual_step_counters(m_with)
    assert called["n"] == 1
    assert float(m_with._step_loop_depth_sum.item()) == 0.0

    # 2. Fallback 路径清零全部步内缓冲（含新拆分 r=0/r>=1 LoopGate 与步进方差 SlotPyramid 缓冲）
    class _FakeSlot(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for attr in (
                "_step_k_step_sq_sum",
                "_step_k_step_cnt",
                "_step_slot_step_sq_sum",
                "_step_slot_step_cnt",
                "_step_nonforced_cnt",
                "_step_nonforced_hard",
                "_step_page_nonforced_cnt",
                "_step_page_nonforced_hard",
                "_step_page_tok_cnt",
                "_step_fetch_cnt",
                "_step_fetch_hard",
                "_step_bw_slots_sum",
                "_step_bw_tok_cnt",
            ):
                setattr(self, attr, torch.tensor(3.5))

    class _FallbackModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for attr in (
                "_step_loop_depth_sum",
                "_step_loop_tok_cnt",
                "_step_loop_h_sum",
                "_step_loop_h_cnt",
                "_step_loop_dh_sum",
                "_step_loop_rel_sum",
                "_step_loop_z0_sum",
                "_step_loop_z0_sq_sum",
                "_step_loop_z0_cnt",
                "_step_loop_zr_sum",
                "_step_loop_zr_sq_sum",
                "_step_loop_zr_cnt",
                "_step_loop_g_ce_sum",
                "_step_loop_gc_w_sum",
                "_step_loop_gc_num",
                "_step_loop_gc_den",
            ):
                setattr(self, attr, torch.tensor(7.0))
            self._slot_modules = [_FakeSlot()]

    m_fb = _FallbackModel()
    train_mod._reset_v4_dual_step_counters(m_fb)
    for attr in (
        "_step_loop_depth_sum", "_step_loop_tok_cnt",
        "_step_loop_h_sum", "_step_loop_h_cnt",
        "_step_loop_dh_sum", "_step_loop_rel_sum",
        "_step_loop_z0_sum", "_step_loop_z0_sq_sum", "_step_loop_z0_cnt",
        "_step_loop_zr_sum", "_step_loop_zr_sq_sum", "_step_loop_zr_cnt",
        "_step_loop_g_ce_sum", "_step_loop_gc_w_sum",
        "_step_loop_gc_num", "_step_loop_gc_den",
    ):
        assert float(getattr(m_fb, attr).item()) == 0.0
    for sm in m_fb._slot_modules:
        for attr in (
            "_step_k_step_sq_sum", "_step_k_step_cnt",
            "_step_slot_step_sq_sum", "_step_slot_step_cnt",
            "_step_nonforced_cnt", "_step_nonforced_hard",
            "_step_page_nonforced_cnt", "_step_page_nonforced_hard",
            "_step_page_tok_cnt", "_step_fetch_cnt", "_step_fetch_hard",
            "_step_bw_slots_sum", "_step_bw_tok_cnt",
        ):
            assert float(getattr(sm, attr).item()) == 0.0

    # 3. _extract_v3_probes & _fill_missing_v4_page_metrics 完整保留单金字塔几何/KKT/alpha_loop 探针（无 *_l6）
    new_probe_vals = {
        "slot_min_head_rate": 0.11,
        "slot_max_head_rate": 0.14,
        "hot_pages_per_tok": 0.007812,
        "hot_pages_per_tok_l2": 0.007812,
        "bw_slots_per_tok": 25.5,
        "bw_slots_per_tok_l2": 25.5,
        "target_comp": 2.5,
        "target_cold": 0.125,
        "target_hot": 0.007812,
        "target_bw": 25.5,
        "b_ctrl_loop": 1.8,
        "alpha_loop": 0.35,
        "tau_cold": 1.0,
        "tau_hot": 1.0,
        "tau_bw": -1.5,
        "lambda_loop": 0.005,
        "lambda_loop_kkt": 0.005,
        "w_beta_loop": 0.95,
    }

    class _ProbeModel(torch.nn.Module):
        def __init__(self, include_phys: bool) -> None:
            super().__init__()
            self.include_phys = include_phys
            self.b_ctrl_loop = torch.tensor(1.8)
            self.tau_cold = torch.tensor(1.0)
            self.tau_hot = torch.tensor(1.0)
            self.tau_bw = torch.tensor(-1.5)
            self.lambda_loop = torch.tensor(0.005)
            self.last_probes: dict[str, torch.Tensor] = {}

        def w_beta_loop(self) -> torch.Tensor:
            return torch.tensor(0.95)

        def alpha_loop(self) -> torch.Tensor:
            return torch.tensor(0.35)

        def forward(
            self,
            x,
            y=None,
            *,
            reset_mask=None,
            doc_id=None,
            beta_compute=1.0,
            beta_cold=1.0,
            beta_hot=1.0,
            beta_bw=1.0,
            record_stats=True,
        ):
            _ = (reset_mask, doc_id, record_stats)
            self.last_probes = {
                "depth_mean": torch.tensor(2.5 / beta_compute),
                "slot_rate": torch.tensor(0.125 / beta_cold),
                "page_rate": torch.tensor(0.0625 / beta_hot),
                "avg_page_slots": torch.tensor(16.0 * beta_hot),
                "fetch_rate": torch.tensor(0.15 / beta_bw),
            }
            if self.include_phys:
                for k, v in new_probe_vals.items():
                    self.last_probes[k] = torch.tensor(v)
            return None, torch.tensor(2.5)

    single_ctx = DistContext(
        distributed=False, rank=0, local_rank=0, world_size=1,
        backend=None, device=torch.device("cpu"),
    )
    pm = _ProbeModel(include_phys=True)
    pm(torch.zeros((1, 8), dtype=torch.long), torch.zeros((1, 8), dtype=torch.long))
    extracted = train_mod._extract_v3_probes(pm, single_ctx)
    train_mod._fill_missing_v4_page_metrics(pm, extracted)
    for k, v in new_probe_vals.items():
        assert extracted[k] == pytest.approx(v, rel=1e-5)
    assert "lambda_slot" not in extracted and "lambda_page" not in extracted and "lambda_bw" not in extracted
    verdict_ok = train_mod.evaluate_v4_health_probe(
        extracted, step_done=50, warmup_steps=10, v4_cfg={}, loss_val=2.5, grad_norm_val=0.8,
    )
    assert verdict_ok["status"] == "ok"
    summary_str = train_mod._format_v4_probe_summary(extracted)
    for tok in ("depth=", "slot=", "page=", "hot=", "fetch=", "tau(c/h/b)=", "b_l=", "alpha_l=", "lam_l=", "w_beta_l="):
        assert tok in summary_str
    # 校验 _fill_missing_v4_page_metrics 可在 last_probes 缺失 alpha_loop 时从 model.alpha_loop() 回填
    missing_al = dict(extracted)
    missing_al.pop("alpha_loop", None)
    train_mod._fill_missing_v4_page_metrics(pm, missing_al)
    assert missing_al["alpha_loop"] == pytest.approx(0.35, rel=1e-5)

    # 4. _eval_pareto_4d_sweep 记录 hot_pages_per_tok & bw_slots_per_tok 且缺失时容错为 None
    px = torch.zeros((1, 8), dtype=torch.long)
    py = torch.zeros((1, 8), dtype=torch.long)
    sw_with = cloud_abl._eval_pareto_4d_sweep(_ProbeModel(include_phys=True), px, py, torch.device("cpu"))
    sw_without = cloud_abl._eval_pareto_4d_sweep(_ProbeModel(include_phys=False), px, py, torch.device("cpu"))
    for axis in ("beta_compute", "beta_cold", "beta_hot", "beta_bw"):
        assert sw_with[axis]["supported"] is True
        assert sw_with[axis]["monotonic_non_increasing"] is True
        for pt in ("0.5", "1.0", "2.0"):
            row_w = sw_with[axis]["points"][pt]
            row_wo = sw_without[axis]["points"][pt]
            assert row_w["hot_pages_per_tok"] == pytest.approx(0.007812, rel=1e-4)
            assert row_w["bw_slots_per_tok"] == pytest.approx(25.5, rel=1e-4)
            assert row_wo["hot_pages_per_tok"] is None
            assert row_wo["bw_slots_per_tok"] is None

    # 5. _eval_l2_diagnostics 校验 GaussMax（含 active_heads / slot_min_head_rate / slot_max_head_rate）及旧 AABB 回退
    for use_gm in (True, False):
        torch.manual_seed(100 + int(use_gm))
        H_d, dh_d, L_d = 4, 8, 256
        slots_per_h = [32, 32, 32, 32] if use_gm else [64, 0, 0, 0]
        head_offs = [0]
        for cnt in slots_per_h:
            head_offs.append(head_offs[-1] + cnt)
        s_tot = head_offs[-1]
        slot_k = torch.randn(s_tot, dh_d)
        p_starts, p_cnts, p_close_list, p_kmean_l, p_disp_l, p_kmin_l, p_kmax_l = [], [], [], [], [], [], []
        p_offs = [0]
        for h_i in range(H_d):
            s0_h, s1_h = head_offs[h_i], head_offs[h_i + 1]
            cur = s0_h
            while cur < s1_h:
                c = min(8, s1_h - cur)
                ks = slot_k[cur : cur + c]
                km = ks.mean(dim=0)
                disp = ((ks - km).pow(2).sum(dim=-1).mean().clamp_min(0.0).sqrt()).item()
                p_starts.append(cur)
                p_cnts.append(c)
                # 均布因果闭合位，覆盖前半段使后半查询有多个因果候选页
                p_close_list.append(min(L_d - 2, int(((cur + c - s0_h) / max(s1_h - s0_h, 1)) * (L_d // 2))))
                p_kmean_l.append(km)
                p_disp_l.append(disp)
                p_kmin_l.append(ks.amin(dim=0))
                p_kmax_l.append(ks.amax(dim=0))
                cur += c
            p_offs.append(len(p_starts))

        l2_dict: dict[str, torch.Tensor] = {
            "page_slot_start": torch.tensor(p_starts, dtype=torch.int32),
            "page_slot_cnt": torch.tensor(p_cnts, dtype=torch.int32),
            "page_head_offs": torch.tensor(p_offs, dtype=torch.int32),
            "page_close_pos": torch.tensor(p_close_list, dtype=torch.int32),
        }
        if use_gm:
            l2_dict["page_k_mean"] = torch.stack(p_kmean_l, dim=0)
            l2_dict["page_disp"] = torch.tensor(p_disp_l, dtype=torch.float32)
        else:
            l2_dict["page_k_min"] = torch.stack(p_kmin_l, dim=0)
            l2_dict["page_k_max"] = torch.stack(p_kmax_l, dim=0)
        comp_dict = {
            "K_slot": slot_k,
            "head_offs": torch.tensor(head_offs, dtype=torch.int32),
        }

        class _DiagAttn(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_head = H_d
                self.head_dim = dh_d
                self.enable_adaptive_l2_pages = True
                self.wq = torch.nn.Linear(H_d * dh_d, H_d * dh_d, bias=False)
                self.q_norm = torch.nn.Identity()
                self.seen_tau = None

            def prepare_kv_cache(
                self, x, *, eta_tilde=None, doc_id=None, modality_id=None,
                enable_slot_compression=True, enable_l2_pages=True,
                record_stats=False, precompress=True, tau_cold=None, tau_hot=None,
            ):
                _ = (x, eta_tilde, doc_id, modality_id, enable_slot_compression, enable_l2_pages, record_stats, precompress)
                self.seen_tau = (tau_cold, tau_hot)
                return {"compressed": comp_dict, "l2_pages": l2_dict}

        class _DiagCore0(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.pre_attn_norm = torch.nn.Identity()
                self.attn = _DiagAttn()

        class _DiagModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.core = torch.nn.ModuleList([_DiagCore0()])
                self.tau_cold = torch.tensor(1.25)
                self.tau_hot = torch.tensor(1.35)
                self.last_probes = {}

            def forward_waking_prelude(self, x, **kwargs):
                _ = kwargs
                b, t = x.shape
                return {
                    "e_anchor": torch.randn(b, t, H_d * dh_d),
                    "eta_l1": torch.zeros(b, t, H_d),
                    "modality_id": torch.zeros(b, t, dtype=torch.int32),
                }

        dm = _DiagModel()
        xb = torch.zeros((1, L_d), dtype=torch.long)
        diag = cloud_abl._eval_l2_diagnostics(dm, [(xb, xb)], torch.device("cpu"), max_diag_len=L_d)
        assert diag["scorer"] == ("gaussmax" if use_gm else "aabb")
        assert diag["active_heads"] == pytest.approx(4.0 if use_gm else 1.0)
        assert diag["slot_min_head_rate"] == pytest.approx((32.0 / 255.0) if use_gm else 0.0, rel=1e-4)
        assert diag["slot_max_head_rate"] == pytest.approx((32.0 / 255.0) if use_gm else (64.0 / 255.0), rel=1e-4)
        assert 0.0 <= diag["recall_at_4"] <= 1.0 and 0.0 <= diag["recall_at_8"] <= 1.0
        assert diag["recall_at_8"] >= diag["recall_at_4"]
        assert diag["tightness_gap"] >= 0.0
        assert dm.core[0].attn.seen_tau == (dm.tau_cold, dm.tau_hot)


def test_ddp_count_probes_use_reduce_sum_and_train_dead_imports_cleaned(monkeypatch):
    """验证 DDP 下计数探针走 reduce_sum_tensor、slot_overflow_count 告警不截断为 0，且 train.py 无死导入。"""
    from src.ddp_utils import DistContext

    for dead_sym in ("is_main_process", "unwrap_model", "lr_multiplier"):
        assert not hasattr(train_mod, dead_sym), f"src.train 仍残留未用导入: {dead_sym}"

    sum_keys: list[str] = []
    mean_keys: list[str] = []

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.last_probes = {
                "slot_overflow_count": torch.tensor(1.0),
                "mm_skip_count": torch.tensor(2.0),
                "mm_active_count": torch.tensor(3.0),
                "slot_rate": torch.tensor(0.25),
            }

    # 用模拟分布式上下文拦截 reduce_sum_tensor / reduce_mean_tensor（模拟 8 卡仅 1 卡溢出）
    monkeypatch.setattr(train_mod, "_all_reduce_min_int64", lambda val, _ctx: int(val))

    def _spy_sum(t: torch.Tensor) -> torch.Tensor:
        sum_keys.append(f"{float(t.item()):.1f}")
        t.mul_(1.0)  # 保持总和（如 1 + 0*7 = 1）
        return t

    def _spy_mean(t: torch.Tensor) -> torch.Tensor:
        mean_keys.append(f"{float(t.item()):.2f}")
        t.div_(8.0)
        return t

    monkeypatch.setattr(train_mod, "reduce_sum_tensor", _spy_sum)
    monkeypatch.setattr(train_mod, "reduce_mean_tensor", _spy_mean)

    fake_ctx = DistContext(
        distributed=True, rank=0, local_rank=0, world_size=8,
        backend="gloo", device=torch.device("cpu"),
    )
    out = train_mod._extract_v3_probes(_DummyModel(), fake_ctx)
    assert out["slot_overflow_count"] == pytest.approx(1.0)
    assert out["mm_skip_count"] == pytest.approx(2.0)
    assert out["mm_active_count"] == pytest.approx(3.0)
    assert out["slot_rate"] == pytest.approx(0.25 / 8.0)
    assert sorted(sum_keys) == ["1.0", "2.0", "3.0"]
    assert mean_keys == ["0.25"]

    verdict = train_mod.evaluate_v3_health_probe(
        {"slot_overflow_count": 0.125},
        step_done=10, warmup_steps=5, v3_cfg={}, loss_val=1.0, grad_norm_val=1.0,
    )
    assert verdict["warnings"] and "slot_overflow_count=1 > 0" in verdict["warnings"][0]


def test_cloud_ablation_multigpu_ddp_intent_and_two_rank_gloo(tmp_path):
    """验证 run_v040_cloud_ablation 多卡 DDP 意图校验与 2-rank torchrun (gloo) 端到端训练+rank0 评测。"""
    import os
    import subprocess
    import sys
    import scripts.run_v040_cloud_ablation as cloud_abl
    from src.sleep_books import SLEEP_BOOK_INDEX_DTYPE, SLEEP_BOOKS_FORMAT

    repo_root = Path(__file__).resolve().parents[1]

    # 1. 多卡 build_arm_intent 整除校验与 --auto-align-batch
    args4 = cloud_abl.parse_args([
        "--arm", "tier1_32k_plan_a",
        "--config", str(repo_root / "configs" / "loop-omni-200m-v0.4.0-20b.json"),
        "--batch-tokens", "262144",
        "--micro-batch-size", "4",
        "--target-tokens", "500000000",
    ])
    _, cfg4, _ = cloud_abl.build_arm_intent(args4, world_size=4)
    assert cfg4.train.batch_tokens == 262144
    assert cfg4.train.grad_accum_steps == 16

    with pytest.raises(ValueError, match="必须整除 grad_accum_steps"):
        cloud_abl.build_arm_intent(args4, world_size=3)

    args4_align = cloud_abl.parse_args([
        "--arm", "tier1_32k_plan_a",
        "--config", str(repo_root / "configs" / "loop-omni-200m-v0.4.0-20b.json"),
        "--target-tokens", "500000000",
        "--auto-align-batch",
    ])
    _, cfg4_aligned, _ = cloud_abl.build_arm_intent(args4_align, world_size=4)
    assert cfg4_aligned.train.grad_accum_steps % 4 == 0

    # 2. 构造极小合成文本语料 + 合成长书库，走真实 2-rank torchrun (gloo, CPU) 端到端跑通
    corpus_path = tmp_path / "tiny_corpus.txt"
    text_block = ("The quick brown fox jumps over the lazy dog 12345. " * 200) + "\n"
    corpus_path.write_text(text_block * 20, encoding="utf-8")

    lb_dir = tmp_path / "tiny_books"
    lb_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n_books = 6
    book_len = 320
    all_toks = rng.integers(5, 60, size=n_books * book_len, dtype=np.uint16)
    all_toks.tofile(lb_dir / "tokens.bin")
    idx_arr = np.zeros(n_books, dtype=SLEEP_BOOK_INDEX_DTYPE)
    for bi in range(n_books):
        idx_arr[bi]["tok_start"] = bi * book_len
        idx_arr[bi]["tok_len"] = book_len
        idx_arr[bi]["split"] = 1 if bi >= 4 else 0
    idx_arr.tofile(lb_dir / "books_index.bin")
    (lb_dir / "manifest.json").write_text(
        json.dumps({
            "format": SLEEP_BOOKS_FORMAT,
            "gate_passed": True,
            "total_tokens": int(all_toks.size),
            "total_books": n_books,
        }),
        encoding="utf-8",
    )

    tiny_cfg = json.loads((repo_root / "configs" / "loop-omni-50m-v0.4.0-local.json").read_text(encoding="utf-8"))
    tiny_cfg["name"] = "tiny-ddp-ablation"
    tiny_cfg["model"]["depth"] = 8
    tiny_cfg["model"]["sequence_len"] = 64
    tiny_cfg["model"]["aspect_ratio"] = 8
    tiny_cfg["model"]["head_dim"] = 32
    v4 = tiny_cfg["model"]["loop_omni_v4"]
    v4.update({
        "prelude_layers": 3,
        "core_layers": 4,
        "coda_layers": 1,
        "kda_rank": 32,
        "d_raw": 64,
        "l2_page_size": 4,
        "l2_top_pages": 2,
        "l2_page_min_slots": 2,
        "l2_page_max_slots": 8,
        "moe_shared_dim": 64,
        "moe_routed_pc": 4,
        "moe_routed_dim": 64,
        "moe_pc_topk": 2,
        "moe_core_shared_dim": 64,
        "moe_routed_core": 4,
        "moe_core_routed_dim": 64,
        "moe_core_topk": 2,
        "pkm_grid": 8,
        "pkm_key_dim": 16,
        "pkm_val_dim": 64,
        "pkm_topk": 4,
        "enable_multimodal": False,
        "enable_sleep": False,
        "grad_checkpoint": False,
        "ckpt_mode": "none",
        "loop_max_steps": 3,
        "loop_target_depth": 1.5,
        "loop_warmup_depth": 2.0,
    })
    tiny_cfg["data"] = {
        "kind": "byte",
        "corpus": str(corpus_path),
        "val_fraction": 0.1,
        "tokenizer_dir": None,
    }
    tiny_cfg["train"].update({
        "total_tokens": 3 * 512,
        "batch_tokens": 512,
        "micro_batch_size": 2,
        "warmup_steps": 1,
        "log_every": 1,
        "optimizer": "adamw",
        "ddp_bf16_compress": False,
    })
    tiny_cfg["eval"].update({"eval_every": 10, "eval_batches": 2, "sample_every": -1})
    tiny_cfg["checkpoint"]["save_every"] = 3
    cfg_file = tmp_path / "tiny_ddp.json"
    cfg_file.write_text(json.dumps(tiny_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        master_port = int(s.getsockname()[1])

    out_dir = tmp_path / "ddp_out"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_v040_cloud_ablation.py"),
        "--arm", "tier1_32k_plan_a",
        "--config", str(cfg_file),
        "--long-books-dir", str(lb_dir),
        "--out-dir", str(out_dir),
        "--steps", "3",
        "--short-seq-len", "64",
        "--long-seq-len", "128",
        "--long-ckpt-mode", "none",
        "--l2-page-min-slots", "2",
        "--l2-page-max-slots", "8",
        "--eval-long-lens", "128,256",
        "--eval-long-books", "2",
        "--eval-batches", "2",
        "--device", "cpu",
    ]
    procs = []
    for rk in range(2):
        env = os.environ.copy()
        env["USE_LIBUV"] = "0"
        env["PYTHONUTF8"] = "1"
        env["MASTER_ADDR"] = "127.0.0.1"
        env["MASTER_PORT"] = str(master_port)
        env["RANK"] = str(rk)
        env["LOCAL_RANK"] = str(rk)
        env["WORLD_SIZE"] = "2"
        procs.append(
            subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        )

    outs = [p.communicate(timeout=180) for p in procs]
    for rk, (p, (so, se)) in enumerate(zip(procs, outs)):
        assert p.returncode == 0, f"rank {rk} failed (rc={p.returncode}):\nSTDOUT:\n{so}\nSTDERR:\n{se}"

    summary_path = out_dir / "tier1_32k_plan_a" / "summary.json"
    assert summary_path.is_file(), f"Missing summary.json: {outs[0][0]}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["train"]["world_size"] == 2
    assert summary["train"]["steps_completed"] == 3
    assert summary["eval"]["val_bpb"] is not None and math.isfinite(summary["eval"]["val_bpb"])
    assert "128" in summary["eval"]["long_books"] and "256" in summary["eval"]["long_books"]
    assert summary["eval"]["l2_diagnostics"].get("scorer") == "gaussmax"
    assert summary["eval"]["pareto_4d"]["beta_compute"]["supported"] is True

