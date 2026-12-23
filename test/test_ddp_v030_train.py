# -*- coding: utf-8 -*-
"""Loop-Omni v0.3.0 DDP 训练循环、Sync-R、WSD 调度、9 项探针、续训与 AutoDL 脚本验证。"""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import src.train as train_mod
from src.checkpoint import load_checkpoint
from src.config import derive, load_config
from src.ddp_utils import (
    DistContext,
    build_geometric_loop_probs,
    build_sharded_token_stream,
    cleanup_distributed,
    compute_lr_multiplier,
    extract_rank_data_state,
    gather_data_states,
    init_distributed,
    is_main_process,
    lr_phase,
    reduce_mean_tensor,
    sync_loop_steps,
    unwrap_model,
    wrap_ddp_model,
    wsd_decay_start_step,
    wsd_lr_multiplier,
)
from src.experiment import RunLogger
from src.train import HealthAbortError, _apply_batch_tokens_override, run_training

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dummy_v3_model_build_helper(vocab_size: int = 257, d_model: int = 32):
    class _DummyV3(nn.Module):
        def __init__(self):
            super().__init__()
            self.wte = nn.Embedding(vocab_size, d_model)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            self.register_buffer("lambda_loop", torch.full((), 0.008, dtype=torch.float32))
            self.register_buffer("mu_loop_mod", torch.zeros(3, dtype=torch.float32))
            self.register_buffer("lambda_slot", torch.full((), 0.001, dtype=torch.float32))
            self.register_buffer("b_loop", torch.full((), 0.45, dtype=torch.float32))
            self.register_buffer("b_slot", torch.full((4,), -0.25, dtype=torch.float32))
            self.register_buffer("mu_slot_head", torch.zeros(4, dtype=torch.float32))
            self.register_buffer("expert_bias", torch.zeros(8, dtype=torch.float32))
            self.register_buffer("pkm_counts", torch.zeros(16, dtype=torch.int64))
            self.raw_group_size = 16
            self.leak_on_g1 = False
            self.cfg = SimpleNamespace(bias_clamp=2.0)
            self.last_probes: dict[str, torch.Tensor] = {}

        def num_params(self) -> int:
            return sum(p.numel() for p in self.parameters())

        def num_scaling_params(self) -> int:
            return sum(p.numel() for n, p in self.named_parameters() if n != "wte.weight")

        def forward(
            self,
            idx: torch.Tensor,
            targets: torch.Tensor | None = None,
            *,
            loop_steps: int | None = None,
            raw_group_size: int | None = None,
            loop_bias_offset: float = 0.0,
            slot_bias_offset: float = 0.0,
        ):
            _ = (loop_bias_offset, slot_bias_offset)
            r_eff = int(loop_steps) if loop_steps is not None else 2
            h = self.wte(idx)
            for _ in range(r_eff):
                h = h + 0.1 * torch.tanh(self.proj(h))
            g_eff = int(raw_group_size) if raw_group_size is not None else int(self.raw_group_size)
            if self.leak_on_g1 and g_eff == 1:
                h = h + 0.5
            logits = self.lm_head(h)
            loss = None
            if targets is not None:
                loss = nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            self.last_probes = {
                "slot_hard_rate_L5": torch.tensor(0.22, device=idx.device),
                "slot_hard_rate_L7": torch.tensor(0.19, device=idx.device),
                "slot_min_head_rate": torch.tensor(0.05, device=idx.device),
                "slot_max_head_rate": torch.tensor(0.38, device=idx.device),
                "slot_gate_tanh_saturation_frac": torch.tensor(0.04, device=idx.device),
                "slot_gate_ambiguous_frac": torch.tensor(0.18, device=idx.device),
                "slot_overflow_count": torch.tensor(0.0, device=idx.device),
                "core_active_rate_text": torch.tensor(0.66, device=idx.device),
                "core_active_rate_vis": torch.tensor(0.21, device=idx.device),
                "core_active_rate_aud": torch.tensor(0.19, device=idx.device),
                "loop_depth_mean": torch.tensor(2.5, device=idx.device),
                "loop_depth_mean_text": torch.tensor(2.8, device=idx.device),
                "loop_depth_mean_vis": torch.tensor(1.5, device=idx.device),
                "loop_depth_mean_aud": torch.tensor(1.2, device=idx.device),
                "loop_depth_hist": torch.tensor([0.1, 0.2, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01, 0.01], device=idx.device),
                "loop_gate_tanh_saturation_frac": torch.tensor(0.05, device=idx.device),
                "loop_gate_ambiguous_frac": torch.tensor(0.16, device=idx.device),
                "lambda_loop": self.lambda_loop.detach().clone(),
                "lambda_slot": self.lambda_slot.detach().clone(),
                "b_loop": self.b_loop.detach().clone(),
                "b_slot_mean": self.b_slot.detach().mean(),
                "mu_loop_mod_max": self.mu_loop_mod.detach().amax(),
                "mu_slot_head_max": self.mu_slot_head.detach().amax(),
                "raw_expand_ratio": torch.tensor(0.35, device=idx.device),
                "g_raw_mean": torch.tensor(0.42, device=idx.device),
                "kda_wy_cond_max": torch.tensor(3.1, device=idx.device),
                "kda_state_norm_max": torch.tensor(2.4, device=idx.device),
                "loop_attn_entropy": torch.tensor(1.85, device=idx.device),
                "loop_qk_std": torch.tensor(0.75, device=idx.device),
                "slot_single_token_frac": torch.tensor(0.41, device=idx.device),
                "slot_coarse_expand_frac": torch.tensor(0.59, device=idx.device),
            }
            return logits, loss

        @torch.no_grad()
        def post_step(self, reduce_fn=None, lr_mult: float = 1.0) -> None:
            del lr_mult
            rank_val = float(dist.get_rank() + 1) if dist.is_initialized() else 1.0
            self.lambda_loop.add_(0.01 * rank_val)
            self.mu_loop_mod.add_(0.004 * rank_val)
            self.lambda_slot.add_(0.015 * rank_val)
            self.mu_slot_head.add_(0.005 * rank_val)
            self.expert_bias.add_(0.003 * rank_val)
            self.pkm_counts.add_(int(rank_val * 2))
            if reduce_fn is not None:
                reduce_fn(self.lambda_loop)
                reduce_fn(self.mu_loop_mod)
                reduce_fn(self.lambda_slot)
                reduce_fn(self.mu_slot_head)
                reduce_fn(self.expert_bias)
                reduce_fn(self.pkm_counts)

    return _DummyV3()


# ---------------------------------------------------------------------------
# 多进程 Gloo DDP worker（Windows/Linux 通用，必须定义在模块顶层供 spawn 序列化）
# ---------------------------------------------------------------------------

def _worker_gloo_2rank_ddp(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    ctx = init_distributed(backend="gloo", prefer_device="cpu")
    try:
        assert ctx.distributed is True
        assert ctx.rank == rank
        assert ctx.world_size == world_size
        assert is_main_process() == (rank == 0)

        # 1. Sync-R 测试：仅 rank 0 用不同局部 RNG 抽取，全卡必须拿到完全一致的 R 序列
        torch.manual_seed(1000 + rank * 777)
        probs = build_geometric_loop_probs(1, 8, 0.72, peak=4)
        drawn_r = [
            sync_loop_steps(r_min=1, r_max=8, probs=probs, device=ctx.device, src=0)
            for _ in range(12)
        ]

        # 2. DDP + reduce_mean_tensor 同步测试
        torch.manual_seed(42)  # 初始权重全卡一致
        raw_model = _dummy_v3_model_build_helper(vocab_size=64, d_model=16)
        ddp_model = wrap_ddp_model(
            raw_model,
            ctx,
            bucket_cap_mb=64.0,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        )
        assert unwrap_model(ddp_model) is raw_model
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-2)

        # 各卡输入不同数据，验证梯度 AllReduce 后参数与控制器缓冲区全卡逐位一致
        torch.manual_seed(2026 + rank)
        for step_i in range(3):
            opt.zero_grad()
            x = torch.randint(0, 64, (2, 8))
            y = torch.randint(0, 64, (2, 8))
            _, loss = ddp_model(x, y, loop_steps=drawn_r[step_i])
            loss.backward()
            opt.step()
            raw_model.post_step(reduce_fn=reduce_mean_tensor)

        # 验证跨卡 gather_data_states
        ds_global = gather_data_states({"pos": (rank + 1) * 100, "epoch": rank}, ctx)

        payload = {
            "drawn_r": drawn_r,
            "wte_sum": float(raw_model.wte.weight.sum().item()),
            "proj_sum": float(raw_model.proj.weight.sum().item()),
            "lambda_loop": float(raw_model.lambda_loop.item()),
            "mu_loop_mod": raw_model.mu_loop_mod.tolist(),
            "lambda_slot": float(raw_model.lambda_slot.item()),
            "mu_slot_head": raw_model.mu_slot_head.tolist(),
            "expert_bias": raw_model.expert_bias.tolist(),
            "pkm_counts": raw_model.pkm_counts.tolist(),
            "ds_global": ds_global,
        }
        Path(out_dir, f"rank_{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        cleanup_distributed()


def _worker_gloo_core_active_rate_ddp(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    ctx = init_distributed(backend="gloo", prefer_device="cpu")
    try:
        # 1) 精确 (num, den) 路径：rank 0 有 100 个视觉 token (活跃率 0.066, 均深 1.5)，rank 1 无视觉 token (-1.0 哨兵)
        m_exact = SimpleNamespace(
            _last_core_active_num=torch.tensor([0.0, 6.6 if rank == 0 else 0.0, 6.0 if rank == 0 else 4.0], dtype=torch.float32),
            _last_core_active_den=torch.tensor([0.0, 100.0 if rank == 0 else 0.0, 30.0 if rank == 0 else 10.0], dtype=torch.float32),
            _last_loop_depth_num=torch.tensor([0.0, 150.0 if rank == 0 else 0.0, 60.0 if rank == 0 else 40.0], dtype=torch.float32),
            _last_loop_depth_den=torch.tensor([0.0, 100.0 if rank == 0 else 0.0, 30.0 if rank == 0 else 10.0], dtype=torch.float32),
            last_probes={
                "core_active_rate_text": torch.tensor(-1.0),
                "core_active_rate_vis": torch.tensor(0.066 if rank == 0 else -1.0),
                "core_active_rate_aud": torch.tensor(0.20 if rank == 0 else 0.40),
                "loop_depth_mean_text": torch.tensor(-1.0),
                "loop_depth_mean_vis": torch.tensor(1.5 if rank == 0 else -1.0),
                "loop_depth_mean_aud": torch.tensor(2.0 if rank == 0 else 4.0),
                "kda_state_norm_max": torch.tensor(1.5 if rank == 0 else 2.5),
            },
        )
        exact_out = train_mod._extract_v3_probes(m_exact, ctx)

        # 2) 回退路径（无 _last_core_active_num/den 与 _last_loop_depth_num/den 缓冲，仅含 -1.0 哨兵）：绝不能把 -1.0 混入均值
        m_fb = SimpleNamespace(
            last_probes={
                "core_active_rate_text": torch.tensor(-1.0),
                "core_active_rate_vis": torch.tensor(0.066 if rank == 0 else -1.0),
                "core_active_rate_aud": torch.tensor(0.20 if rank == 0 else 0.40),
                "loop_depth_mean_text": torch.tensor(-1.0),
                "loop_depth_mean_vis": torch.tensor(1.5 if rank == 0 else -1.0),
                "loop_depth_mean_aud": torch.tensor(2.0 if rank == 0 else 4.0),
            },
        )
        fb_out = train_mod._extract_v3_probes(m_fb, ctx)

        Path(out_dir, f"probe_rank_{rank}.json").write_text(
            json.dumps({"exact": exact_out, "fallback": fb_out}), encoding="utf-8"
        )
    finally:
        cleanup_distributed()


# ---------------------------------------------------------------------------
# 1. 单元测试：单卡直通、WSD 调度、Sync-R、分片流
# ---------------------------------------------------------------------------

def test_init_distributed_single_process_passthrough(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    ctx = init_distributed(prefer_device="cpu")
    assert ctx.distributed is False
    assert ctx.rank == 0
    assert ctx.local_rank == 0
    assert ctx.world_size == 1
    assert ctx.is_main is True
    assert ctx.device == torch.device("cpu")
    assert is_main_process() is True
    cleanup_distributed()


def test_wsd_lr_schedule_and_plateau_boundary():
    cfg = SimpleNamespace(
        num_steps=20,
        warmup_steps=4,
        warmdown_ratio=0.25,  # decay_steps = 5 -> decay_start = 15
        final_lr_frac=0.1,
        lr_schedule="wsd",
    )
    assert wsd_decay_start_step(cfg) == 15
    # Warmup: 0..3
    assert [wsd_lr_multiplier(s, cfg) for s in range(4)] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert [lr_phase(s, cfg) for s in range(4)] == ["warmup"] * 4
    # Stable plateau: 4..14
    for s in range(4, 15):
        assert wsd_lr_multiplier(s, cfg) == pytest.approx(1.0)
        assert lr_phase(s, cfg) == "stable"
    # Cosine decay: 15..19
    assert wsd_lr_multiplier(15, cfg) == pytest.approx(1.0)
    assert wsd_lr_multiplier(19, cfg) == pytest.approx(0.1)
    assert lr_phase(15, cfg) == "decay"
    assert lr_phase(19, cfg) == "decay"
    mid = wsd_lr_multiplier(17, cfg)
    assert 0.1 < mid < 1.0
    assert mid == pytest.approx(0.55, abs=1e-6)  # 0.1 + 0.9 * 0.5*(1+cos(pi*0.5))

    # wsd_decay_steps / wsd_stable_ratio 覆写优先级
    cfg_exp = SimpleNamespace(
        num_steps=100, warmup_steps=10, warmdown_ratio=0.1, final_lr_frac=0.05,
        lr_schedule="wsd", wsd_decay_steps=20,
    )
    assert wsd_decay_start_step(cfg_exp) == 80
    assert compute_lr_multiplier(79, cfg_exp) == pytest.approx(1.0)
    assert compute_lr_multiplier(99, cfg_exp) == pytest.approx(0.05)

    # cosine 与 linear 向后兼容
    cfg_cos = SimpleNamespace(
        num_steps=10, warmup_steps=2, warmdown_ratio=0.2, final_lr_frac=0.1, lr_schedule="cosine",
    )
    assert compute_lr_multiplier(1, cfg_cos) == pytest.approx(1.0)
    assert compute_lr_multiplier(9, cfg_cos) == pytest.approx(0.1)


def test_sync_loop_steps_deterministic_and_sharded_token_stream(tmp_path):
    probs = build_geometric_loop_probs(1, 8, 0.72, peak=4)
    r_a = [
        sync_loop_steps(r_min=1, r_max=8, probs=probs, deterministic_seed=42, step=s, micro_step=m)
        for s in range(5) for m in range(2)
    ]
    r_b = [
        sync_loop_steps(r_min=1, r_max=8, probs=probs, deterministic_seed=42, step=s, micro_step=m)
        for s in range(5) for m in range(2)
    ]
    assert r_a == r_b
    assert all(1 <= r <= 8 for r in r_a)

    # 分片 TokenStream：2 rank 互不重叠覆盖
    shard = tmp_path / "data.npy"
    np.save(shard, np.arange(512, dtype=np.uint16))
    s0 = build_sharded_token_stream([shard], sequence_len=15, device=torch.device("cpu"), rank=0, world_size=2)
    s1 = build_sharded_token_stream([shard], sequence_len=15, device=torch.device("cpu"), rank=1, world_size=2)
    x0, _ = s0.next_batch(2)
    x1, _ = s1.next_batch(2)
    assert x0[0, 0].item() == 0
    assert x1[0, 0].item() == 256
    st = {"kind": "ddp-sharded-state", "world_size": 2, "ranks": [s0.state(), s1.state()]}
    assert extract_rank_data_state(st, 0, 2) == s0.state()
    assert extract_rank_data_state(st, 1, 2) == s1.state()
    assert extract_rank_data_state(st, 0, 4) is None


# ---------------------------------------------------------------------------
# 2. 真实 2-rank Gloo DDP 联调（Sync-R + reduce_mean_tensor + 梯度同步）
# ---------------------------------------------------------------------------

def test_gloo_2rank_ddp_sync_r_and_controller_mean(tmp_path):
    port = _find_free_port()
    mp.spawn(_worker_gloo_2rank_ddp, args=(2, port, str(tmp_path)), nprocs=2, join=True)

    r0 = json.loads((tmp_path / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((tmp_path / "rank_1.json").read_text(encoding="utf-8"))

    # Sync-R 全卡一致
    assert r0["drawn_r"] == r1["drawn_r"]
    assert all(1 <= r <= 8 for r in r0["drawn_r"])

    # DDP 参数更新完全一致
    assert r0["wte_sum"] == pytest.approx(r1["wte_sum"], abs=1e-6)
    assert r0["proj_sum"] == pytest.approx(r1["proj_sum"], abs=1e-6)

    # reduce_mean_tensor 同步全部控制器缓冲（rank0=+1*step, rank1=+2*step -> mean=+1.5*step）
    assert r0["lambda_loop"] == pytest.approx(r1["lambda_loop"], abs=1e-6)
    assert r0["lambda_loop"] == pytest.approx(0.008 + 3 * 0.015, abs=1e-6)
    assert r0["mu_loop_mod"] == pytest.approx(r1["mu_loop_mod"], abs=1e-6)
    assert r0["mu_loop_mod"][0] == pytest.approx(3 * 0.006, abs=1e-6)
    assert r0["lambda_slot"] == pytest.approx(r1["lambda_slot"], abs=1e-6)
    assert r0["lambda_slot"] == pytest.approx(0.001 + 3 * 0.0225, abs=1e-6)
    assert r0["mu_slot_head"][0] == pytest.approx(3 * 0.0075, abs=1e-6)
    assert r0["expert_bias"][0] == pytest.approx(3 * 0.0045, abs=1e-6)
    assert r0["pkm_counts"] == r1["pkm_counts"]
    assert r0["pkm_counts"][0] == 9  # 3 步 * mean(2, 4) = 9

    assert r0["ds_global"]["kind"] == "ddp-sharded-state"
    assert len(r0["ds_global"]["ranks"]) == 2


def test_gloo_ddp_core_active_rate_no_sentinel_pollution(tmp_path):
    """回归：部分卡缺失某模态时 (-1.0 哨兵)，DDP 聚合不得产生负数 core_active_rate_*。"""
    port = _find_free_port()
    mp.spawn(_worker_gloo_core_active_rate_ddp, args=(2, port, str(tmp_path)), nprocs=2, join=True)

    for rk in (0, 1):
        res = json.loads((tmp_path / f"probe_rank_{rk}.json").read_text(encoding="utf-8"))
        ex = res["exact"]
        assert ex["core_active_rate_text"] == -1.0
        assert ex["core_active_rate_vis"] == pytest.approx(0.066, abs=1e-6)
        assert ex["core_active_rate_aud"] == pytest.approx((6.0 + 4.0) / (30.0 + 10.0), abs=1e-6)
        assert ex["loop_depth_mean_text"] == -1.0
        assert ex["loop_depth_mean_vis"] == pytest.approx(1.5, abs=1e-6)
        assert ex["loop_depth_mean_aud"] == pytest.approx((60.0 + 40.0) / (30.0 + 10.0), abs=1e-6)
        assert ex["kda_state_norm_max"] == pytest.approx(2.5, abs=1e-6)

        fb = res["fallback"]
        assert fb["core_active_rate_text"] == -1.0
        assert fb["core_active_rate_vis"] == pytest.approx(0.066, abs=1e-6)
        assert fb["core_active_rate_aud"] == pytest.approx(0.30, abs=1e-6)
        assert fb["loop_depth_mean_text"] == -1.0
        assert fb["loop_depth_mean_vis"] == pytest.approx(1.5, abs=1e-6)
        assert fb["loop_depth_mean_aud"] == pytest.approx(3.0, abs=1e-6)


def _worker_gloo_r1_and_mismatched_probes(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    ctx = init_distributed(backend="gloo", prefer_device="cpu")
    try:
        from src.config import ModelConfig
        from src.loop_omni_v3 import build_loop_omni_v3_model

        torch.manual_seed(99)
        mc = ModelConfig(
            depth=6,
            sequence_len=16,
            aspect_ratio=64,
            head_dim=64,
            n_kv_heads=None,
            vocab_size=64,
            n_embd=256,
            n_head=4,
            n_head_kv=4,
            arch="loop_omni_v3",
            loop_omni_v3={
                "prelude_layers": 2,
                "core_layers": 2,
                "coda_layers": 2,
                "loop_steps": 2,
                "loop_train_min": 0,
                "loop_train_max": 0,
                "loop_train_peak": 0,
                "loop_train_decay": 0.0,
                "anchor_orth_decay": 0.55,
                "infi_unit_d1": True,
                "infi_beta": 0.88,
                "kda_rank": 64,
                "l1_window": 16,
                "d_raw": 128,
                "m_max": 16,
                "raw_top_slots": 2,
                "max_raw_tokens": 16,
                "raw_group_size": 4,
                "raw_lambda_route": 0.1,
                "moe_shared": 1,
                "moe_shared_dim": 128,
                "moe_routed_pc": 4,
                "moe_routed_dim": 128,
                "moe_pc_topk": 2,
                "moe_core_shared_dim": 256,
                "moe_routed_core": 8,
                "moe_core_routed_dim": 64,
                "moe_core_topk": 2,
                "moe_core_unnorm_gate": True,
                "pkm_grid": 16,
                "pkm_key_dim": 32,
                "pkm_val_dim": 128,
                "pkm_topk": 4,
                "pkm_bias_lr": 0.005,
                "tie_embeddings": True,
                "grad_checkpoint": False,
                "enable_slot_compression": True,
                "enable_core_skip": True,
                "enable_raw_expand": True,
                "enable_multimodal": False,
                "slot_rand_open_prob": 0.0,
                "loop_explore_prob": 0.0,
                "raw_drop_prob": 0.0,
            },
        )
        raw_model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
        ddp_model = wrap_ddp_model(
            raw_model,
            ctx,
            bucket_cap_mb=64.0,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        )
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        # 1) 验证 DDP(find_unused_parameters=False) 下 no_sync + synced 微批命中 R=1 与 R=2 均不报漏梯度
        torch.manual_seed(500 + rank)
        for mb_r_seq in ((2, 1), (1, 1), (1, 2)):
            opt.zero_grad()
            for mb_idx, r_val in enumerate(mb_r_seq):
                x = torch.randint(0, 64, (1, 16))
                y = torch.randint(0, 64, (1, 16))
                sync_ctx = ddp_model.no_sync() if mb_idx == 0 else __import__("contextlib").nullcontext()
                with sync_ctx:
                    _, loss = ddp_model(x, y, loop_steps=r_val)
                    (loss / 2.0).backward()
            opt.step()

        # 2) 验证 _preserve_v3_probes 保护 rank 0 评估期间的 loop_gamma_mean 与 _last_core_active/_last_loop_depth 缓冲
        prev_gamma = raw_model.last_probes["loop_gamma_mean"].detach().clone()
        prev_num = raw_model._last_core_active_num.detach().clone()
        prev_den = raw_model._last_core_active_den.detach().clone()
        prev_l_num = raw_model._last_loop_depth_num.detach().clone()
        prev_l_den = raw_model._last_loop_depth_den.detach().clone()
        if rank == 0:
            with train_mod._preserve_v3_probes(raw_model), torch.no_grad():
                x_ev = torch.randint(0, 64, (1, 16))
                raw_model(x_ev, loop_steps=4)
                assert raw_model.last_probes["loop_gamma_mean"].numel() >= 4
        assert torch.equal(raw_model.last_probes["loop_gamma_mean"], prev_gamma)
        assert torch.equal(raw_model._last_core_active_num, prev_num)
        assert torch.equal(raw_model._last_core_active_den, prev_den)
        assert torch.equal(raw_model._last_loop_depth_num, prev_l_num)
        assert torch.equal(raw_model._last_loop_depth_den, prev_l_den)

        # 3) 验证 _extract_v3_probes 即使跨卡遇到 [4] vs [2] 不等长 loop_gamma_mean 也不死锁
        m_mis = SimpleNamespace(
            last_probes={
                "loop_gamma_mean": (
                    torch.tensor([1.0, 0.5, 0.3, 0.2], dtype=torch.float32)
                    if rank == 0
                    else torch.tensor([1.0, 0.7], dtype=torch.float32)
                ),
                "loop_attn_qk_std": torch.tensor(1.0 if rank == 0 else 2.0, dtype=torch.float32),
            }
        )
        mis_out = train_mod._extract_v3_probes(m_mis, ctx)

        # 4) 验证单卡 last_probes 为空时全卡安全返回 {} 不死锁
        m_empty = SimpleNamespace(last_probes=({} if rank == 0 else {"x": torch.tensor(1.0)}))
        empty_out = train_mod._extract_v3_probes(m_empty, ctx)

        Path(out_dir, f"r1_mis_rank_{rank}.json").write_text(
            json.dumps({"mis": mis_out, "empty": empty_out}), encoding="utf-8"
        )
    finally:
        cleanup_distributed()


def _worker_gloo_real_v3_mismatched_steps_run(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    ctx = init_distributed(backend="gloo", prefer_device="cpu")
    try:
        from src.config import ModelConfig
        from src.loop_omni_v3 import build_loop_omni_v3_model

        torch.manual_seed(123)
        mc = ModelConfig(
            depth=6,
            sequence_len=16,
            aspect_ratio=64,
            head_dim=64,
            n_kv_heads=None,
            vocab_size=64,
            n_embd=256,
            n_head=4,
            n_head_kv=4,
            arch="loop_omni_v3",
            loop_omni_v3={
                "prelude_layers": 2,
                "core_layers": 2,
                "coda_layers": 2,
                "loop_steps": 2,
                "loop_train_min": 0,
                "loop_train_max": 0,
                "loop_train_peak": 0,
                "loop_train_decay": 0.0,
                "loop_max_steps": 3,
                "loop_target_depth": 1.5,
                "loop_warmup_depth": 1.5,
                "loop_warmup_steps": 10,
                "loop_min_mod_depth": 0.15,
                "loop_explore_prob": 0.0,
                "loop_dual_lr": 0.05,
                "slot_dual_lr": 0.05,
                "anchor_orth_decay": 0.55,
                "infi_unit_d1": True,
                "infi_beta": 0.88,
                "kda_rank": 64,
                "l1_window": 16,
                "d_raw": 128,
                "m_max": 16,
                "raw_top_slots": 2,
                "max_raw_tokens": 16,
                "raw_group_size": 4,
                "raw_lambda_route": 0.1,
                "moe_shared": 1,
                "moe_shared_dim": 128,
                "moe_routed_pc": 4,
                "moe_routed_dim": 128,
                "moe_pc_topk": 2,
                "moe_core_shared_dim": 256,
                "moe_routed_core": 8,
                "moe_core_routed_dim": 64,
                "moe_core_topk": 2,
                "moe_core_unnorm_gate": True,
                "pkm_grid": 16,
                "pkm_key_dim": 32,
                "pkm_val_dim": 128,
                "pkm_topk": 4,
                "pkm_bias_lr": 0.005,
                "tie_embeddings": True,
                "grad_checkpoint": False,
                "enable_slot_compression": True,
                "enable_core_skip": True,
                "enable_raw_expand": True,
                "enable_multimodal": False,
                "slot_rand_open_prob": 0.0,
                "slot_warmup_rate": 0.35,
                "raw_drop_prob": 0.0,
            },
        )
        raw_model = build_loop_omni_v3_model(mc, compute_dtype=torch.float32).train()
        ddp_model = wrap_ddp_model(
            raw_model, ctx, bucket_cap_mb=64.0, gradient_as_bucket_view=True, find_unused_parameters=False,
        )
        opt = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        # 刻意使 rank 0 走满 steps_run=3，rank 1 走 steps_run=0，验证无挂死且控制器同步一致
        torch.manual_seed(700 + rank)
        opt.zero_grad()
        x = torch.randint(0, 64, (1, 16))
        y = torch.randint(0, 64, (1, 16))
        bias_off = 6.0 if rank == 0 else -6.0
        _, loss = ddp_model(x, y, loop_steps=None, loop_bias_offset=bias_off)
        loss.backward()
        opt.step()
        raw_model.post_step(reduce_fn=reduce_mean_tensor)
        probes = train_mod._extract_v3_probes(raw_model, ctx)
        Path(out_dir, f"real_v3_rank_{rank}.json").write_text(
            json.dumps({
                "lambda_loop": float(raw_model.lambda_loop.item()),
                "lambda_slot": float(raw_model.lambda_slot.item()),
                "mu_loop_mod": raw_model.mu_loop_mod.tolist(),
                "loop_depth_mean_local": float(raw_model.last_probes["loop_depth_mean"].item()),
                "probes": probes,
            }),
            encoding="utf-8",
        )
    finally:
        cleanup_distributed()


def test_gloo_2rank_real_v3_mismatched_steps_run_and_bias_sync(tmp_path):
    """回归：真实 LoopOmniV3Model 2-rank Gloo DDP 下两卡 steps_run 不等（3 vs 0）无挂死且 lambda_loop/lambda_slot 同步一致。"""
    port = _find_free_port()
    mp.spawn(_worker_gloo_real_v3_mismatched_steps_run, args=(2, port, str(tmp_path)), nprocs=2, join=True)

    r0 = json.loads((tmp_path / "real_v3_rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((tmp_path / "real_v3_rank_1.json").read_text(encoding="utf-8"))
    assert r0["loop_depth_mean_local"] == pytest.approx(3.0)
    assert r1["loop_depth_mean_local"] == pytest.approx(0.0)
    assert r0["lambda_loop"] == pytest.approx(r1["lambda_loop"], abs=1e-6)
    assert r0["lambda_slot"] == pytest.approx(r1["lambda_slot"], abs=1e-6)
    assert r0["mu_loop_mod"] == pytest.approx(r1["mu_loop_mod"], abs=1e-6)
    assert r0["probes"]["loop_depth_mean"] == pytest.approx(1.5, abs=1e-5)
    assert r0["probes"]["loop_depth_mean"] == pytest.approx(r1["probes"]["loop_depth_mean"], abs=1e-6)


def test_gloo_2rank_ddp_r1_and_mismatched_probe_no_deadlock(tmp_path):
    """回归：717 机实测两处 DDP 故障（R=1 infi_scorer 漏梯度 + eval 覆盖探针致不等长死锁）。"""
    port = _find_free_port()
    mp.spawn(_worker_gloo_r1_and_mismatched_probes, args=(2, port, str(tmp_path)), nprocs=2, join=True)

    for rk in (0, 1):
        res = json.loads((tmp_path / f"r1_mis_rank_{rk}.json").read_text(encoding="utf-8"))
        mis = res["mis"]
        assert mis["loop_gamma_mean"] == pytest.approx([1.0, 0.6], abs=1e-6)
        assert mis["loop_attn_qk_std"] == pytest.approx(1.5, abs=1e-6)
        assert res["empty"] == {}


def test_resolve_dist_timeout_env(monkeypatch):
    from datetime import timedelta
    from src.ddp_utils import _resolve_dist_timeout

    monkeypatch.delenv("TORCH_NCCL_TIMEOUT_SEC", raising=False)
    assert _resolve_dist_timeout(30) == timedelta(minutes=30)
    monkeypatch.setenv("TORCH_NCCL_TIMEOUT_SEC", "300")
    assert _resolve_dist_timeout(30) == timedelta(seconds=300)
    monkeypatch.setenv("TORCH_NCCL_TIMEOUT_SEC", "bad")
    assert _resolve_dist_timeout(15) == timedelta(minutes=15)


# ---------------------------------------------------------------------------
# 3. 端到端 train.py：v0.3.0 9 项探针、WSD 平台母盘保存、G=16/G=1 泄漏拦截与续训
# ---------------------------------------------------------------------------

def test_train_v030_wsd_plateau_probes_resume_and_leak_abort(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("loop omni v3 ddp wsd probes test " * 400, encoding="utf-8")

    intent = {
        "name": "v3-mock-smoke",
        "model": {"depth": 2, "sequence_len": 16, "aspect_ratio": 16, "head_dim": 16, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 1280,   # 10 steps
            "batch_tokens": 128,
            "micro_batch_size": 2,
            "lr": 0.004,
            "warmup_steps": 2,
            "warmdown_ratio": 0.3,  # decay_start = 7
            "final_lr_frac": 0.1,
            "grad_clip": 1.0,
            "weight_decay": 0.0,
            "log_every": 1,
            "seed": 7,
            "compute": "bf16",
        },
        "eval": {"eval_every": 5, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": 4},
    }
    cfg = derive(intent)
    # 模拟 v0.3.0 架构与 WSD 字段（兼容当前未扩展 loop_omni_v3 的旧版 src/config.py）
    from src.checkpoint import _LOOP_OMNI_ADDED_DEFAULTS
    cfg.model.arch = "loop_omni_v3"
    cfg.model.loop_omni = {
        **_LOOP_OMNI_ADDED_DEFAULTS,
        "prelude_layers": 2, "core_layers": 4, "coda_layers": 2,
        "loop_steps": 2, "loop_train_min": 1, "loop_train_max": 4,
        "loop_train_peak": 2, "loop_train_decay": 0.72,
        "enable_raw_expand": True, "enable_core_skip": True,
        "loop_max_steps": 8, "loop_target_depth": 2.5, "loop_warmup_depth": 4.0,
        "loop_warmup_steps": 1000, "loop_min_mod_depth": 0.15,
        "loop_explore_prob": 0.05, "loop_dual_lr": 0.05, "slot_dual_lr": 0.05,
    }
    cfg.train.lr_schedule = "wsd"

    created_models: list[nn.Module] = []

    def _mock_build_v3(model_cfg, compute_dtype=None):
        m = _dummy_v3_model_build_helper(vocab_size=model_cfg.vocab_size, d_model=16)
        created_models.append(m)
        return m

    monkeypatch.setattr(train_mod, "_build_model_for_cfg", _mock_build_v3)

    # A. 完整 10 步对比（连续跑）
    run_ref = RunLogger.create(tmp_path / "runs", "v3-ref")
    try:
        res_ref = run_training(cfg, run_ref, device=torch.device("cpu"), project_root=tmp_path)
    finally:
        run_ref.close()
    assert res_ref["steps"] == 10
    assert (run_ref.run_dir / "checkpoints" / "plateau_step_000007.pt").is_file()

    metrics = [json.loads(ln) for ln in (run_ref.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    step_evs = [m for m in metrics if m.get("event") == "step"]
    eval_evs = [m for m in metrics if m.get("event") == "eval"]
    health_evs = [m for m in metrics if m.get("event") == "health"]
    assert len(step_evs) == 10
    assert step_evs[0]["lr_phase"] == "warmup"
    assert step_evs[3]["lr_phase"] == "stable"
    assert step_evs[8]["lr_phase"] == "decay"
    # 校验探针（含新增 loop_* 与 bias_* 键）全部写入 metrics.jsonl
    for probe_key in (
        "slot_hard_rate_L5", "slot_gate_tanh_saturation_frac", "slot_overflow_count",
        "core_active_rate_text", "core_active_rate_vis", "core_active_rate_aud",
        "loop_depth_mean", "loop_depth_mean_text", "loop_depth_mean_vis", "loop_depth_mean_aud",
        "loop_depth_hist", "loop_gate_tanh_saturation_frac", "loop_gate_ambiguous_frac",
        "lambda_loop", "lambda_slot", "b_loop", "b_slot_mean", "mu_loop_mod_max", "mu_slot_head_max",
        "raw_expand_ratio", "g_raw_mean", "kda_wy_cond_max", "loop_attn_entropy",
        "slot_single_token_frac",
    ):
        assert probe_key in step_evs[-1]
    assert eval_evs and eval_evs[-1]["raw_leak_check_passed"] is True
    assert eval_evs[-1]["raw_leak_check_max_diff"] == pytest.approx(0.0, abs=1e-6)
    assert health_evs and health_evs[-1]["status"] == "ok"

    # B. 第 4 步断点续训至第 10 步逐位等价（含 WSD、控制器与 DataLoader）
    run_res = RunLogger.create(tmp_path / "runs", "v3-res")
    try:
        run_training(cfg, run_res, device=torch.device("cpu"), max_steps=4, project_root=tmp_path)
        res_2 = run_training(cfg, run_res, device=torch.device("cpu"), resume=True, project_root=tmp_path)
    finally:
        run_res.close()
    assert res_2["steps"] == 10
    res_metrics = [json.loads(ln) for ln in (run_res.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    res_steps = [m for m in res_metrics if m.get("event") == "step"]
    assert [m["loss"] for m in res_steps] == pytest.approx([m["loss"] for m in step_evs], abs=1e-6)
    ck_a = load_checkpoint(run_ref.run_dir / "checkpoints" / "step_000010.pt")
    ck_b = load_checkpoint(run_res.run_dir / "checkpoints" / "step_000010.pt")
    assert ck_a["data_state"] == ck_b["data_state"]
    assert torch.equal(ck_a["model"]["lambda_loop"], ck_b["model"]["lambda_loop"])
    assert torch.equal(ck_a["model"]["mu_loop_mod"], ck_b["model"]["mu_loop_mod"])
    assert torch.equal(ck_a["model"]["lambda_slot"], ck_b["model"]["lambda_slot"])

    # C. 注入 G=16 vs G=1 原文泄漏，验证必须立即触发 HealthAbortError
    def _leaking_v3(model_cfg, compute_dtype=None):
        m = _dummy_v3_model_build_helper(vocab_size=model_cfg.vocab_size, d_model=16)
        m.leak_on_g1 = True
        return m

    monkeypatch.setattr(train_mod, "_build_model_for_cfg", _leaking_v3)
    run_leak = RunLogger.create(tmp_path / "runs", "v3-leak")
    try:
        with pytest.raises(HealthAbortError, match="因果零泄漏"):
            run_training(cfg, run_leak, device=torch.device("cpu"), max_steps=5, project_root=tmp_path)
    finally:
        run_leak.close()


# ---------------------------------------------------------------------------
# 4. AutoDL 运维脚本规范与安全静态检查
# ---------------------------------------------------------------------------

def test_autodl_scripts_hygiene_and_requirements():
    prep_path = PROJECT_ROOT / "scripts" / "autodl_prep_data.sh"
    launch_path = PROJECT_ROOT / "scripts" / "autodl_launch_8x5090.sh"
    assert prep_path.is_file() and launch_path.is_file()

    secret_re = re.compile(r"(C:\\Users\\|F:\\|hf_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,})")
    for p in (prep_path, launch_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"{p.name} 不得包含 CRLF"
        txt = raw.decode("utf-8")
        assert txt.startswith("#!/usr/bin/env bash\n")
        assert "set -euo pipefail" in txt
        assert not secret_re.search(txt), f"{p.name} 疑似包含硬编码路径或密钥"

    prep_txt = prep_path.read_text(encoding="utf-8")
    for token in (
        "prepare_v030_50b_corpus.py",
        "mix_manifest.json",
        "gate_passed",
        "modelscope",
        "pillow",
        "pyarrow",
    ):
        assert token in prep_txt, f"autodl_prep_data.sh 缺少关键项: {token}"

    buckets_cfg_path = PROJECT_ROOT / "configs" / "loop_omni_20b_buckets.json"
    if buckets_cfg_path.is_file():
        assert "loop_omni_20b_buckets.json" in prep_txt
        buckets_data = json.loads(buckets_cfg_path.read_text(encoding="utf-8"))
        buckets_dict = buckets_data.get("buckets", {})
        for bucket in ("vision_finevision_ocr", "video_finevideo", "audio_emilia_en", "audio_emilia_zh"):
            assert bucket in buckets_dict, f"loop_omni_20b_buckets.json 缺少关键桶: {bucket}"
    else:
        for bucket in ("vision_finevision_ocr", "video_finevideo", "audio_emilia_en", "audio_emilia_zh"):
            assert bucket in prep_txt, f"autodl_prep_data.sh 缺少关键项: {bucket}"

    launch_txt = launch_path.read_text(encoding="utf-8")
    for token in (
        "NCCL_IB_DISABLE",
        "OMP_NUM_THREADS",
        "expandable_segments:True",
        "compile_kda_plus_offline",
        "compile_slot_mha_offline",
        "gate_passed",
        "torchrun",
        "--nproc_per_node",
        "--resume",
        "--batch-tokens",
        "configs/loop-omni-200m-v0.3.0-50b.json",
    ):
        assert token in launch_txt, f"autodl_launch_8x5090.sh 缺少关键项: {token}"


def test_apply_batch_tokens_override_cli_resume_and_ddp_check(tmp_path, monkeypatch):
    """校验 _apply_batch_tokens_override、--batch-tokens CLI、intent.json 同步及 DDP 整除校验。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello batch tokens align test " * 400, encoding="utf-8", newline="\n")

    intent = {
        "name": "bt-override",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64, "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 1536,
            "batch_tokens": 256,
            "micro_batch_size": 2,
            "lr": 0.003,
            "warmup_steps": 1,
            "warmdown_ratio": 0.5,
            "final_lr_frac": 0.5,
            "grad_clip": 1.0,
            "weight_decay": 0.0,
            "log_every": 1,
            "seed": 0,
            "compute": "bf16",
        },
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    cfg0 = derive(intent)

    # 1. None 直通
    assert _apply_batch_tokens_override(cfg0, None) is cfg0

    # 2. 整除 total_tokens 的合法覆写：256 -> 128
    cfg_128 = _apply_batch_tokens_override(cfg0, 128)
    assert cfg_128.train.batch_tokens == 128
    assert cfg_128.train.rows_per_batch == 4
    assert cfg_128.train.grad_accum_steps == 2
    assert cfg_128.train.num_steps == 12
    assert cfg_128.train.total_tokens == 1536

    # 3. 非整除 total_tokens 的对齐：1536 / 640 -> 2 步 (1280 tokens)
    cfg_640 = _apply_batch_tokens_override(cfg0, 640)
    assert cfg_640.train.batch_tokens == 640
    assert cfg_640.train.rows_per_batch == 20
    assert cfg_640.train.grad_accum_steps == 10
    assert cfg_640.train.num_steps == 2
    assert cfg_640.train.total_tokens == 1280

    # 4. 非法 batch_tokens 严格拦截
    for bad in (0, -128, True, 96):  # 96 % 32 == 0 但 96 % (32*2) != 0
        with pytest.raises(ValueError, match="batch-tokens"):
            _apply_batch_tokens_override(cfg0, bad)

    # 5. DDP 下保留 grad_accum_steps % world_size == 0 校验
    cfg_odd = _apply_batch_tokens_override(cfg0, 192)  # rows=6, accum=3
    assert cfg_odd.train.grad_accum_steps == 3
    run_ddp_err = RunLogger.create(tmp_path / "runs", "ddp-err")
    try:
        with pytest.raises(ValueError, match="world_size"):
            run_training(
                cfg_odd,
                run_ddp_err,
                device=torch.device("cpu"),
                max_steps=1,
                project_root=tmp_path,
                dist_ctx=DistContext(
                    distributed=True,
                    rank=0,
                    local_rank=0,
                    world_size=4,
                    backend="gloo",
                    device=torch.device("cpu"),
                ),
            )
    finally:
        run_ddp_err.close()

    # 6. CLI 非法参数返回 SystemExit(2)
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    for bad_cli in ("0", "96"):
        with pytest.raises(SystemExit) as ei:
            train_mod.main([
                "--config", str(intent_path),
                "--run-dir", str(tmp_path / "runs" / f"bad-{bad_cli}"),
                "--device", "cpu",
                "--batch-tokens", bad_cli,
            ])
        assert ei.value.code == 2

    # 7. CLI 新跑 + 续训（含非整除 total_tokens 自动对齐 intent.json）
    run_aligned = tmp_path / "runs" / "bt-aligned"
    train_mod.main([
        "--config", str(intent_path),
        "--run-dir", str(run_aligned),
        "--device", "cpu",
        "--batch-tokens", "640",
        "--max-steps", "1",
    ])
    synced_intent = json.loads((run_aligned / "intent.json").read_text(encoding="utf-8"))
    assert synced_intent["train"]["batch_tokens"] == 640
    assert synced_intent["train"]["total_tokens"] == 1280
    reloaded = load_config(run_aligned / "intent.json")
    assert (reloaded.train.batch_tokens, reloaded.train.num_steps, reloaded.train.grad_accum_steps) == (640, 2, 10)

    train_mod.main([
        "--run-dir", str(run_aligned),
        "--device", "cpu",
        "--resume",
    ])
    ck_done = load_checkpoint(run_aligned / "checkpoints" / "step_000002.pt")
    assert ck_done["step"] == 2
    assert ck_done["config"]["train"]["batch_tokens"] == 640

    # 8. CLI 组合 --micro-batch-size 3 --batch-tokens 96（仅组合后整除：256%(32*3)!=0 且 96%(32*2)!=0）
    run_combo = tmp_path / "runs" / "bt-combo"
    train_mod.main([
        "--config", str(intent_path),
        "--run-dir", str(run_combo),
        "--device", "cpu",
        "--micro-batch-size", "3",
        "--batch-tokens", "96",
        "--max-steps", "2",
    ])
    combo_intent = json.loads((run_combo / "intent.json").read_text(encoding="utf-8"))
    assert combo_intent["train"]["micro_batch_size"] == 3
    assert combo_intent["train"]["batch_tokens"] == 96
    assert combo_intent["train"]["total_tokens"] == 1536

    # 9. --resume --batch-tokens 同步更新 intent.json（成功续训更新；不匹配检查点则拒绝且不污染 intent.json）
    run_res_sync = tmp_path / "runs" / "bt-res-sync"
    train_mod.main([
        "--config", str(intent_path),
        "--run-dir", str(run_res_sync),
        "--device", "cpu",
        "--max-steps", "2",
    ])
    stale_intent = json.loads((run_res_sync / "intent.json").read_text(encoding="utf-8"))
    stale_intent["train"]["batch_tokens"] = 128
    (run_res_sync / "intent.json").write_text(json.dumps(stale_intent), encoding="utf-8")

    with pytest.raises(ValueError, match="不一致"):
        train_mod.main([
            "--run-dir", str(run_res_sync),
            "--device", "cpu",
            "--resume",
            "--batch-tokens", "128",
        ])
    assert json.loads((run_res_sync / "intent.json").read_text(encoding="utf-8"))["train"]["batch_tokens"] == 128

    train_mod.main([
        "--run-dir", str(run_res_sync),
        "--device", "cpu",
        "--resume",
        "--batch-tokens", "256",
    ])
    assert json.loads((run_res_sync / "intent.json").read_text(encoding="utf-8"))["train"]["batch_tokens"] == 256


def test_autodl_launch_batch_tokens_alignment_all_nproc(tmp_path):
    """验证 scripts/autodl_launch_8x5090.sh 为严格 LF 且对 NPROC=(4,5,6,7,8,12) 正确对齐 batch_tokens。"""
    launch_path = PROJECT_ROOT / "scripts" / "autodl_launch_8x5090.sh"
    raw = launch_path.read_bytes()
    assert b"\r" not in raw, "autodl_launch_8x5090.sh 必须严格为 Unix LF (cr=0)"
    launch_txt = raw.decode("utf-8")

    # 校验脚本内全部 Python heredoc 可通过 AST 语法解析
    heredocs = re.findall(r"<<'(PY[^']*)'\n(.*?)\n\1\n", launch_txt, flags=re.DOTALL)
    assert heredocs, "未找到内嵌 Python heredoc 块"
    align_code = None
    for tag, code in heredocs:
        ast.parse(code)
        if tag == "PY_ALIGN_BATCH_TOKENS":
            align_code = code
    assert align_code is not None, "autodl_launch_8x5090.sh 缺少 PY_ALIGN_BATCH_TOKENS 对齐块"

    bash_bin = shutil.which("bash") or (r"C:\Git\bin\bash.exe" if Path(r"C:\Git\bin\bash.exe").is_file() else None)
    if bash_bin:
        bash_chk = subprocess.run([bash_bin, "-n", str(launch_path)], capture_output=True, text=True)
        assert bash_chk.returncode == 0, bash_chk.stderr

    cfg_50b_path = PROJECT_ROOT / "configs" / "loop-omni-200m-v0.3.0-50b.json"
    cfg_50b = load_config(cfg_50b_path)

    def _run_align(cfg_file: Path, nproc: int, cli_micro: str = "", cli_bt: str = "") -> tuple[int, ...]:
        proc = subprocess.run(
            [sys.executable, "-c", align_code, str(cfg_file), str(nproc), cli_micro, cli_bt],
            capture_output=True,
            text=True,
            check=True,
        )
        return tuple(int(x) for x in proc.stdout.strip().split())

    expected_50b = {
        4: (4096, 8, 524288, 131072, 4, 524288, 0, 0),
        5: (4096, 8, 524288, 163840, 3, 491520, 1, 1),
        6: (4096, 8, 524288, 196608, 3, 589824, 1, 1),
        7: (4096, 8, 524288, 229376, 2, 458752, 1, 1),
        8: (4096, 8, 524288, 262144, 2, 524288, 0, 0),
        12: (4096, 8, 524288, 393216, 1, 393216, 1, 1),
    }
    for nproc in (4, 5, 6, 7, 8, 12):
        res = _run_align(cfg_50b_path, nproc)
        assert res == expected_50b[nproc], (nproc, res)
        seq_len, micro, _, unit, local_accum, aligned, _, _ = res
        assert aligned % unit == 0
        assert aligned == local_accum * unit
        cfg_aligned = _apply_batch_tokens_override(cfg_50b, aligned)
        assert cfg_aligned.train.grad_accum_steps == local_accum * nproc
        assert cfg_aligned.train.grad_accum_steps % nproc == 0
        assert cfg_aligned.train.rows_per_batch == aligned // seq_len
        assert cfg_aligned.train.total_tokens % aligned == 0

    # 尊重 --micro-batch-size 覆盖
    res_mb4 = _run_align(cfg_50b_path, 7, cli_micro="4")
    assert res_mb4 == (4096, 4, 524288, 114688, 5, 573440, 1, 1)

    # 显式传 --batch-tokens 时即使已整除也透传；未整除时自动对齐并透传
    res_cli_exact = _run_align(cfg_50b_path, 8, cli_bt="262144")
    assert res_cli_exact == (4096, 8, 262144, 262144, 1, 262144, 0, 1)
    res_cli_unaligned = _run_align(cfg_50b_path, 8, cli_bt="500000")
    assert res_cli_unaligned == (4096, 8, 500000, 262144, 2, 524288, 1, 1)

    # --resume 时读取已对齐的 intent.json 不触发额外对齐或强行覆盖
    intent_7gpu = json.loads(cfg_50b_path.read_text(encoding="utf-8"))
    intent_7gpu["train"]["batch_tokens"] = 458752
    intent_7gpu_path = tmp_path / "intent.json"
    intent_7gpu_path.write_text(json.dumps(intent_7gpu), encoding="utf-8")
    assert _run_align(intent_7gpu_path, 7) == (4096, 8, 458752, 229376, 2, 458752, 0, 0)

    # 若系统存在 bash，直接用 --dry-run 端到端验证 NPROC=(4,5,6,7,8,12) 与 --resume
    if bash_bin:
        env = dict(os.environ)
        venv_scripts = str(Path(sys.executable).resolve().parent)
        env["PATH"] = venv_scripts + os.pathsep + env.get("PATH", "")
        for nproc, expected_bt, expect_flag in (
            (4, 524288, False),
            (5, 491520, True),
            (6, 589824, True),
            (7, 458752, True),
            (8, 524288, False),
            (12, 393216, True),
        ):
            dr = subprocess.run(
                [
                    bash_bin,
                    str(launch_path),
                    "--dry-run",
                    "--skip-data-gate",
                    "--nproc",
                    str(nproc),
                    "--config",
                    str(cfg_50b_path),
                    "--runs-dir",
                    str(tmp_path / "runs"),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            assert f"--nproc_per_node={nproc}" in dr.stdout
            if expect_flag:
                assert f"--batch-tokens {expected_bt}" in dr.stdout
            else:
                assert "--batch-tokens" not in dr.stdout

        res_run_dir = tmp_path / "res_7gpu"
        res_run_dir.mkdir(parents=True, exist_ok=True)
        (res_run_dir / "intent.json").write_text(json.dumps(intent_7gpu), encoding="utf-8")
        dr_res = subprocess.run(
            [
                bash_bin,
                str(launch_path),
                "--dry-run",
                "--skip-data-gate",
                "--nproc",
                "7",
                "--resume",
                "--run-dir",
                str(res_run_dir),
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert "--resume --run-dir" in dr_res.stdout
        assert "--batch-tokens" not in dr_res.stdout

        # 1–8 卡全覆盖 --resume 切换：从 4 卡 intent.json 切至任意 N∈{1..8} 均合法对齐且非整除/改动时传 --allow-batch-change
        res_4gpu_dir = tmp_path / "res_4gpu_switch"
        res_4gpu_dir.mkdir(parents=True, exist_ok=True)
        (res_4gpu_dir / "intent.json").write_text(cfg_50b_path.read_text(encoding="utf-8"), encoding="utf-8")
        for nproc, exp_bt, expect_allow in (
            (1, 524288, False),
            (2, 524288, False),
            (3, 491520, True),
            (4, 524288, False),
            (5, 491520, True),
            (6, 589824, True),
            (7, 458752, True),
            (8, 524288, False),
        ):
            dr_sw = subprocess.run(
                [
                    bash_bin,
                    str(launch_path),
                    "--dry-run",
                    "--skip-data-gate",
                    "--nproc",
                    str(nproc),
                    "--resume",
                    "--run-dir",
                    str(res_4gpu_dir),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            assert f"--nproc_per_node={nproc}" in dr_sw.stdout
            if expect_allow:
                assert f"--batch-tokens {exp_bt}" in dr_sw.stdout
                assert "--allow-batch-change" in dr_sw.stdout
            else:
                assert "--batch-tokens" not in dr_sw.stdout
                assert "--allow-batch-change" not in dr_sw.stdout


# ---------------------------------------------------------------------------
# 5. 端到端真实模型/多模态数据与本地 4060 Ti 冒烟验收（待模型/数据落地后自动启用）
# ---------------------------------------------------------------------------

def _has_real_v3_stack() -> bool:
    try:
        import src.kda_plus_nvrtc  # noqa: F401
        import src.slot_mha_nvrtc  # noqa: F401
        import src.loop_omni_v3  # noqa: F401
        import src.mm_dataloader  # noqa: F401
        return (PROJECT_ROOT / "configs" / "loop-omni-200m-v0.3.0-smoke.json").is_file()
    except ImportError:
        return False


@pytest.mark.skipif(not _has_real_v3_stack(), reason="等待 @model-v030 与 @kda-mha-kernels 落地真实 v0.3.0 模块")
def test_real_v030_smoke_4060ti_and_resume(tmp_path):
    """在本地 RTX 4060 Ti 实跑真实 200M v0.3.0 多模态冒烟 20+ 步及断点续训验收。"""
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU (RTX 4060 Ti)")
    smoke_data = PROJECT_ROOT / "data" / "derived" / "loop-omni-v0.3.0-smoke-mm"
    if not (smoke_data / "mix_manifest.json").is_file():
        pytest.skip(f"真实多模态冒烟数据集尚未生成: {smoke_data}")

    run_dir = tmp_path / "runs" / "smoke-4060ti"
    torch.cuda.reset_peak_memory_stats()
    train_mod.main([
        "--config", str(PROJECT_ROOT / "configs" / "loop-omni-200m-v0.3.0-smoke.json"),
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--max-steps", "20",
    ])
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    assert peak_gib < 6.91, f"4060 Ti 峰值显存超限: {peak_gib:.3f} GiB >= 6.91 GiB"

    metrics = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [m for m in metrics if m.get("event") == "step"]
    evals = [m for m in metrics if m.get("event") == "eval"]
    assert len(steps) == 20
    assert all(math.isfinite(m["loss"]) for m in steps)
    mean_first5 = sum(m["loss"] for m in steps[:5]) / 5.0
    mean_last5 = sum(m["loss"] for m in steps[-5:]) / 5.0
    assert mean_last5 < mean_first5, (
        f"loss 未见下降趋势: first5={mean_first5:.4f}, last5={mean_last5:.4f}"
    )

    logged_steps = [m for m in steps if "slot_hard_rate_l5" in m]
    assert logged_steps, "metrics.jsonl 缺少 v0.3.0 探针日志步"
    expected_step_probe_keys = (
        "slot_hard_rate_l5",
        "slot_hard_rate_l7",
        "slot_min_head_rate",
        "slot_max_head_rate",
        "slot_gate_tanh_saturation_frac",
        "slot_gate_ambiguous_frac",
        "core_active_rate_text",
        "core_active_rate_vis",
        "core_active_rate_aud",
        "loop_depth_mean",
        "loop_depth_mean_text",
        "loop_depth_mean_vis",
        "loop_depth_mean_aud",
        "loop_depth_hist",
        "loop_gate_tanh_saturation_frac",
        "loop_gate_ambiguous_frac",
        "lambda_loop",
        "lambda_slot",
        "b_loop",
        "b_slot_mean",
        "mu_loop_mod_max",
        "mu_slot_head_max",
        "raw_expand_ratio",
        "g_raw_mean",
        "kda_beta_e_max",
        "kda_beta_e_gt1_frac",
        "kda_state_norm_max",
        "loop_rel_diff",
        "loop_gamma_mean",
        "loop_attn_qk_std",
        "slot_len_1_frac",
        "slot_len_ge2_frac",
        "slot_overflow_count",
        "vis_stem_rms",
        "aud_stem_rms",
    )
    last_probe_rec = logged_steps[-1]
    for k in expected_step_probe_keys:
        assert k in last_probe_rec, f"metrics.jsonl 缺少探针键: {k}"

    assert evals, "step 20 应触发评估与因果零泄漏抽检"
    last_ev = evals[-1]
    assert math.isfinite(last_ev["val_bpb"])
    assert last_ev.get("raw_leak_check_passed") is True
    assert "raw_drop_eval_ppl_diff" in last_ev

    # 断点续训 5 步
    train_mod.main([
        "--run-dir", str(run_dir),
        "--device", "cuda",
        "--max-steps", "25",
        "--resume",
    ])
    peak_resume_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    assert peak_resume_gib < 6.91, f"4060 Ti 续训峰值显存超限: {peak_resume_gib:.3f} GiB >= 6.91 GiB"

    metrics2 = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    steps2 = [m for m in metrics2 if m.get("event") == "step"]
    evals2 = [m for m in metrics2 if m.get("event") == "eval"]
    assert len(steps2) == 25
    assert [m["step"] for m in steps2[-5:]] == [21, 22, 23, 24, 25]
    assert all(math.isfinite(m["loss"]) for m in steps2)
    mean_tps = sum(m["tok_per_sec"] for m in steps2[2:]) / max(1, len(steps2[2:]))
    print(
        f"\n[SMOKE-SUMMARY] steps={len(steps2)} first5_loss={mean_first5:.4f} "
        f"last5_loss={mean_last5:.4f} step25_loss={steps2[-1]['loss']:.4f} "
        f"peak_vram_gib={max(peak_gib, peak_resume_gib):.3f} mean_tps={mean_tps:.0f} "
        f"val_bpb={evals2[-1]['val_bpb']:.4f} "
        f"raw_leak_diff={evals2[-1].get('raw_leak_check_max_diff')} "
        f"raw_drop_ppl_diff={evals2[-1].get('raw_drop_eval_ppl_diff')} "
        f"vis_reach={evals2[-1].get('vis_reachability_abs_diff')}"
    )


def _worker_gloo_resume_from_1gpu(rank: int, world_size: int, port: int, run_dir_str: str, corpus_str: str, intent_str: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)

    ctx = init_distributed(backend="gloo", prefer_device="cpu")
    try:
        cfg = load_config(intent_str)
        run_dir = Path(run_dir_str)
        logger = RunLogger(run_dir) if ctx.is_main else train_mod._NoopRunLogger(run_dir)
        try:
            res = run_training(
                cfg,
                logger,
                device=ctx.device,
                max_steps=4,
                resume=True,
                project_root=Path(corpus_str).parent,
                dist_ctx=ctx,
                allow_batch_change=True,
            )
            assert res["steps"] == 4
        finally:
            logger.close()
    finally:
        cleanup_distributed()


def test_end_to_end_1gpu_to_2gpu_to_1gpu_and_auto_align_3gpu(tmp_path):
    """验证真实训练断点在 1 卡 -> 2 卡 Gloo DDP -> 1 卡 与 --auto-align-batch (batch 变更) 之间无缝续训。"""
    from src.ddp_utils import align_batch_tokens_for_world_size, extract_all_rank_data_states

    # 1. 对齐函数单测
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 1) == (524288, False)
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 3) == (491520, True)
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 4) == (524288, False)
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 6) == (589824, True)
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 7) == (458752, True)
    assert align_batch_tokens_for_world_size(524288, 8, 4096, 8) == (524288, False)

    # 2. extract_rank_data_state 不得把 world_size=1 的断点误发给多卡 rank>0
    s1 = {"kind": "mm-sharded-position", "world_size": 1, "rank": 0}
    assert extract_rank_data_state(s1, 0, 1) == s1
    assert extract_rank_data_state(s1, 0, 2) is None
    assert extract_rank_data_state(s1, 1, 2) is None
    assert extract_all_rank_data_states(s1) == [s1]

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("free gpu switching test sequence " * 600, encoding="utf-8", newline="\n")
    intent = {
        "name": "switch-1-2-1",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64, "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 1536,
            "batch_tokens": 256,
            "micro_batch_size": 2,
            "lr": 0.003,
            "warmup_steps": 1,
            "warmdown_ratio": 0.5,
            "final_lr_frac": 0.5,
            "grad_clip": 1.0,
            "weight_decay": 0.0,
            "log_every": 1,
            "seed": 0,
            "compute": "bf16",
        },
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": 2},
    }
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    # 1 卡跑 2 步
    run_dir = tmp_path / "runs" / "switch-run"
    train_mod.main([
        "--config", str(intent_path),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--max-steps", "2",
    ])
    assert (run_dir / "checkpoints" / "step_000002.pt").is_file()

    # 2 卡 Gloo DDP 从 step 2 续训到 step 4（生成 ddp-sharded-state）
    port = _find_free_port()
    mp.spawn(
        _worker_gloo_resume_from_1gpu,
        args=(2, port, str(run_dir), str(corpus), str(run_dir / "intent.json")),
        nprocs=2,
        join=True,
    )
    ck4 = load_checkpoint(run_dir / "checkpoints" / "step_000004.pt")
    assert ck4["step"] == 4
    assert ck4["data_state"]["kind"] == "ddp-sharded-state"
    assert ck4["data_state"]["world_size"] == 2

    # 切回 1 卡从 step 4 续训到 step 6，同时显式变 batch_tokens (256 -> 192) 验证 --allow-batch-change
    train_mod.main([
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--resume",
        "--batch-tokens", "192",
        "--allow-batch-change",
        "--max-steps", "6",
    ])
    ck6 = load_checkpoint(run_dir / "checkpoints" / "step_000006.pt")
    assert ck6["step"] == 6
    assert ck6["config"]["train"]["batch_tokens"] == 192
    assert json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))["train"]["batch_tokens"] == 192


def test_run_v3_eval_checks_detects_bf16_layer_and_rejects_future_leak(monkeypatch):
    """回归：参数 #0 为 FP32 但 slot_mods[0] 输出 BF16（或含 BF16 参数）时应启用 BF16 容差，同时严守 future_diff <= 1e-4。"""
    import types
    import src.slot_mha_nvrtc as slot_nvrtc

    class _DummySlot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta_raw = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
            self.q_raw_proj = torch.zeros((2, 4, 4), dtype=torch.bfloat16)
            self.max_top_slots = 1
            self.raw_lambda_route = 0.1
            self.max_raw_tokens = 8

        def forward(self, g_val: int) -> torch.Tensor:
            delta = 0.0019531 if g_val == 16 else 0.0
            return torch.full((1, 4, 8), delta, dtype=torch.bfloat16)

    class _DummyV3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fp32_first = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.bf16_other = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
            self._slot_modules = torch.nn.ModuleList([_DummySlot()])

        def forward(self, tokens, doc_id, modality_id=None, raw_group_size=16, **_kw):
            _ = self._slot_modules[0](raw_group_size)
            loss = torch.tensor(1.0 + (8.33e-5 if raw_group_size == 16 else 0.0), dtype=torch.float32)
            return None, loss

    batch = {
        "tokens": torch.zeros((1, 4), dtype=torch.long),
        "doc_id": torch.zeros((1, 4), dtype=torch.int32),
        "modality_id": torch.zeros((1, 4), dtype=torch.int8),
    }

    # 情况 1：纯 1-ULP BF16 差异 + future_diff == 0 -> 通过
    monkeypatch.setattr(
        slot_nvrtc,
        "raw_mqa_micro_attn",
        lambda q, k, v, *a, **kw: (torch.zeros((1, q.size(1), q.size(2), q.size(3))), None),
    )
    m = _DummyV3()
    res_ok = train_mod._run_v3_eval_checks(m, batch, {"enable_raw_expand": True})
    assert res_ok["raw_leak_check_passed"] is True
    assert res_ok["raw_leak_check_future_diff"] == 0.0

    # 情况 2：即使 param #0 为 FP32 且仅通过输出 dtype=bf16 判断（全部参数均为 fp32）也应通过
    m_fp32_params = _DummyV3()
    m_fp32_params.bf16_other = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    res_out_dt = train_mod._run_v3_eval_checks(m_fp32_params, batch, {"enable_raw_expand": True})
    assert res_out_dt["raw_leak_check_passed"] is True

    # 情况 3：真实未来词泄漏 (future_diff > 1e-4) -> 必须拦截失败
    def _leaking_raw_mqa(q, k, v, *a, **kw):
        # 当对抗扰动加到最后一个 token (+50.0) 时，在 t < T-1 泄漏 5e-4
        leak = 5e-4 if float(k[:, -1:].abs().max().item()) > 20.0 else 0.0
        return (torch.full((1, q.size(1), q.size(2), q.size(3)), leak), None)

    monkeypatch.setattr(slot_nvrtc, "raw_mqa_micro_attn", _leaking_raw_mqa)
    res_leak = train_mod._run_v3_eval_checks(m, batch, {"enable_raw_expand": True})
    assert res_leak["raw_leak_check_passed"] is False
    assert res_leak["raw_leak_check_future_diff"] > 1e-4
    _ = types
