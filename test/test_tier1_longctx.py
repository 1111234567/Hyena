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
    assert carry is not None and set(carry.keys()) == {"prelude.0", "prelude.1", "core.1", "core.2", "core.3", "coda.1"}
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
        # dynamic_core=True 时让 b_loop 略偏 0 使不同行/不同 token 走不同深度（触发变长压实 T_run）
        model.b_loop.fill_(0.35 if dynamic_core else 6.0)
        for sm in model._slot_modules:
            sm.b_slot.fill_(0.7)
            sm.b_page.fill_(0.0)
            sm.b_fetch.fill_(0.0)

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
            for lk in ("prelude.0", "prelude.1", "core.1", "core.2", "core.3", "coda.1"):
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

def test_train_mixed_long_short_token_conservation_and_resume_gpu(tmp_path):
    """验证 _LongShortTokenScheduler 守恒性与 train.py 短+长书混训、long_ckpt_mode 切回、4D Pareto 及断点续训。"""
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
                "prelude_layers": 2, "core_layers": 4, "coda_layers": 2,
                "loop_steps": 2, "kda_rank": 64, "d_raw": 128,
                "l2_page_size": 4, "l2_page_max_slots": 16, "l2_top_pages": 4,
                "enable_adaptive_l2_pages": True,
                "page_target_rate": 0.0625, "page_warmup_rate": 0.15, "page_warmup_steps": 2,
                "page_rand_open_prob": 0.02, "page_dual_lr": 0.03, "page_kp": 0.01, "page_gate_bias_init": -0.15,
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
        for pk in ("page_rate", "avg_page_slots", "lambda_page", "w_beta_page", "slot_rate", "depth_mean", "fetch_rate"):
            assert pk in se and math.isfinite(se[pk]), f"Missing/non-finite {pk} in step {se.get('step')}"


# ===========================================================================
# 5. Production Configs, 200M Ledger & Cloud Ablation Arm Validation
# ===========================================================================

def test_v040_all_three_configs_200m_instantiation_and_ablation_arms():
    """校验 3 份 v0.4.0 JSON 配置加载、200M 实例精确参数总账、以及 run_v040_cloud_ablation 4 臂意图构造。"""
    import scripts.run_v040_cloud_ablation as cloud_abl

    expected_plan_a = {
        "enable_adaptive_l2_pages": True,
        "l2_page_max_slots": 64,
        "page_target_rate": 0.0625,
        "page_warmup_rate": 0.15,
        "page_rand_open_prob": 0.02,
        "page_dual_lr": 0.03,
        "page_kp": 0.01,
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

    # 200M 实例化精确参数核对
    c200 = cfgs["200m_20b"]
    c200.model.vocab_size = 65536
    m200 = build_loop_omni_v4_model(c200.model, compute_dtype=torch.float32)
    assert m200.num_params() == 212_137_791
    assert m200.num_scaling_params() == 178_583_359
    assert m200.param_ledger()["waking"] == 200_321_329
    assert m200.param_ledger()["slot_and_raw"] == 3_307_024
    assert m200.param_ledger()["norms_and_loop"] == 20_487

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
        assert cfg_arm.train.long_book_ratio == pytest.approx(exp_ratio)
        assert cfg_arm.train.long_seq_len == exp_lseq
        assert cfg_arm.train.multi_lane_batch is True
        assert cfg_arm.train.kda_carry is True
        assert cfg_arm.train.init_vocab_stat_prior is True
        assert cfg_arm.train.init_copy_prior is True
