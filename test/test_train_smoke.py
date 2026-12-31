"""训练链路测试：单批过拟合、端到端微跑、终态事件与停止协议（集成）。"""
from __future__ import annotations

from collections import deque
import json
import math
import os
import threading
import time

import numpy as np
import pytest
import torch

import src.train as train_mod
from src.checkpoint import load_checkpoint
from src.config import ModelConfig, derive
from src.evaluate import EVAL_BATCH_ROWS
from src.experiment import RunLogger
from src.model import build_model
from src.train import (
    _CudaGraphMicroStep,
    _apply_micro_batch_override,
    _assess_wddm_step,
    evaluate_health_probe,
    run_training,
)


def _mini_model():
    mc = ModelConfig(depth=2, sequence_len=64, aspect_ratio=64, head_dim=64,
                     n_kv_heads=None, vocab_size=257, n_embd=128, n_head=2,
                     n_head_kv=2)
    return build_model(mc, compute_dtype=torch.float32)


def _intent(corpus_path: str) -> dict:
    return {
        "name": "smoke",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": corpus_path, "val_fraction": 0.2},
        "train": {"total_tokens": 8192, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }


def _write_corpus(tmp_path, repeats: int = 400):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * repeats, encoding="utf-8", newline="\n")
    return corpus


def _read_metrics(run_dir):
    return [json.loads(line) for line in
            (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------------------
# 单体与装配
# ---------------------------------------------------------------------------

def test_overfit_single_batch():
    """小模型对固定的一小段文本训练，loss 应显著下降。"""
    torch.manual_seed(0)
    model = _mini_model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)

    pattern = ("hello world, this is a tiny corpus. " * 8).encode()
    n_rows, row = 4, 65
    need = n_rows * row
    arr = np.array(list(pattern * (need // len(pattern) + 1))[:need], dtype=np.int64)
    arr = arr.reshape(n_rows, row)
    x = torch.from_numpy(arr[:, :64].copy())
    y = torch.from_numpy(arr[:, 1:].copy())

    losses = []
    for _ in range(60):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    assert losses[-1] < 2.0, f"loss 未显著下降：{losses[0]:.3f} -> {losses[-1]:.3f}"


def test_end_to_end_micro(tmp_path):
    """装配链微跑：数据 → 模型 → 训练 → 评估 → 采样 → run 记录。"""
    corpus = _write_corpus(tmp_path)

    cfg = derive(_intent(str(corpus)))
    run = RunLogger.create(tmp_path / "runs", "t")
    try:
        out = run_training(cfg, run, device=torch.device("cpu"), max_steps=6,
                           project_root=tmp_path)
    finally:
        run.close()

    assert out["steps"] == 6
    assert out["stopped"] is False
    assert out["final_bpb"] is not None and math.isfinite(out["final_bpb"])
    assert (run.run_dir / "config.json").exists()
    assert (run.run_dir / "env.json").exists()
    assert (run.run_dir / "metrics.jsonl").exists()
    lines = (run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any('"eval"' in ln for ln in lines)


# ---------------------------------------------------------------------------
# main：终态事件与停止协议
# ---------------------------------------------------------------------------

def test_main_exit_done(tmp_path, monkeypatch):
    """main 正常跑完：写入终态事件 exit=done；intent / job 元信息落盘。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _intent(str(corpus))
    intent["eval"]["eval_every"] = 3
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "norm-test"

    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "3"])

    metrics = _read_metrics(run_dir)
    exits = [m for m in metrics if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"

    saved_intent = json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))
    assert saved_intent["name"] == "smoke"
    info = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
    assert info["pid"] == os.getpid()


def test_main_clears_stale_stop_flag(tmp_path, monkeypatch):
    """先于进程启动写入的 stop.flag（陈旧）被清理，训练正常完成。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _intent(str(corpus))
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "stale-test"
    run_dir.mkdir(parents=True)
    flag = run_dir / "stop.flag"
    flag.write_text("{}", encoding="utf-8")
    old = time.time() - 3600
    os.utime(flag, (old, old))

    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "2"])

    assert not flag.exists()
    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"


def test_main_stop_request(tmp_path, monkeypatch):
    """运行中写入 stop.flag：训练在步边界停止，exit=stopped。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path, repeats=800)
    intent = _intent(str(corpus))
    intent["train"]["total_tokens"] = 32768      # 128 步，给停止留窗口
    intent["train"]["log_every"] = 1000
    intent["eval"]["eval_every"] = 100000
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")
    run_dir = tmp_path / "runs" / "stop-test"

    def run():
        train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                        "--device", "cpu"])

    t = threading.Thread(target=run, daemon=True)
    t.start()

    metrics_path = run_dir / "metrics.jsonl"
    deadline = time.time() + 120
    while time.time() < deadline:
        if metrics_path.is_file() and '"step"' in metrics_path.read_text(encoding="utf-8"):
            break
        time.sleep(0.02)
    else:
        raise AssertionError("训练未在时间内产生第一步指标")

    (run_dir / "stop.flag").write_text("{}", encoding="utf-8")
    t.join(timeout=180)
    assert not t.is_alive(), "训练未在停止请求后退出"

    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "stopped"


def test_eval_rows_independent_of_micro(tmp_path, monkeypatch):
    """评估装载行数固定为 EVAL_BATCH_ROWS，不随 micro_batch_size 变。

    锁住「评估口径与显存参数解耦」：改 micro 不能让 val bpb 的历史不可比。
    """
    seen = []
    real = train_mod.take_eval_batches

    def spy(stream, n_batches, rows_per_batch):
        seen.append(rows_per_batch)
        return real(stream, n_batches, rows_per_batch)

    monkeypatch.setattr(train_mod, "take_eval_batches", spy)

    for micro in (1, 2):
        sub = tmp_path / f"micro{micro}"
        sub.mkdir()
        intent = _intent(str(_write_corpus(sub)))
        intent["train"]["micro_batch_size"] = micro
        intent["eval"]["eval_every"] = 2
        cfg = derive(intent)
        run = RunLogger.create(sub / "runs", "t")
        try:
            run_training(cfg, run, device=torch.device("cpu"), max_steps=2,
                         project_root=sub)
        finally:
            run.close()

    assert seen, "评估未触发"
    assert all(r == EVAL_BATCH_ROWS for r in seen), seen


def test_cli_micro_batch_size_override_and_no_cuda_graph(tmp_path, monkeypatch):
    """校验 CLI --micro-batch-size 自动重算 grad_accum_steps、非法整除拦截及 --no-cuda-graph。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _intent(str(corpus))
    # batch_tokens=256, sequence_len=32 -> rows_per_batch=8
    cfg0 = derive(intent)
    assert (cfg0.train.micro_batch_size, cfg0.train.grad_accum_steps) == (2, 4)

    cfg4 = _apply_micro_batch_override(cfg0, 4)
    assert (cfg4.train.micro_batch_size, cfg4.train.grad_accum_steps) == (4, 2)
    assert cfg4.train.batch_tokens == cfg0.train.batch_tokens
    assert cfg4.train.rows_per_batch == cfg0.train.rows_per_batch

    with pytest.raises(ValueError, match="micro-batch-size"):
        _apply_micro_batch_override(cfg0, 3)
    with pytest.raises(ValueError, match="micro-batch-size"):
        _apply_micro_batch_override(cfg0, 0)

    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    # 非整除参数经 CLI 拦截（argparse SystemExit code=2）
    with pytest.raises(SystemExit) as ei:
        train_mod.main([
            "--config", str(intent_path),
            "--run-dir", str(tmp_path / "runs" / "bad-mb"),
            "--device", "cpu", "--micro-batch-size", "3", "--max-steps", "1",
        ])
    assert ei.value.code == 2

    # 合法 --micro-batch-size 4 + --no-cuda-graph 跑通并写入新微批配置
    run_dir = tmp_path / "runs" / "mb4"
    train_mod.main([
        "--config", str(intent_path),
        "--run-dir", str(run_dir),
        "--device", "cpu",
        "--micro-batch-size", "4",
        "--no-cuda-graph",
        "--max-steps", "2",
    ])
    saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["train"]["micro_batch_size"] == 4
    assert saved_cfg["train"]["grad_accum_steps"] == 2
    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_graph_training_matches_eager_and_fallback(tmp_path, monkeypatch):
    """CUDA 上校验 WDDM CUDAGraph 捕获复放与 --no-cuda-graph 数值等价及捕获失败自动回退。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = {
        "name": "cg-eq",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 32,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": {
                "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
                "loop_steps": 2, "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2,
            },
        },
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 2048, "batch_tokens": 256, "micro_batch_size": 4,
            "lr": 0.005, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 1000, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }
    intent_path = tmp_path / "cg_intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    run_eager = tmp_path / "runs" / "eager"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_eager),
        "--device", "cuda", "--max-steps", "4", "--no-cuda-graph", "--cuda-mem-fraction", "0",
    ])
    run_cg = tmp_path / "runs" / "cg"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_cg),
        "--device", "cuda", "--max-steps", "4", "--cuda-mem-fraction", "0",
    ])

    cg_log = (run_cg / "stdout.log").read_text(encoding="utf-8")
    assert "[cuda-graph] 已捕获训练微步图" in cg_log
    losses_e = [m["loss"] for m in _read_metrics(run_eager) if m.get("event") == "step"]
    losses_c = [m["loss"] for m in _read_metrics(run_cg) if m.get("event") == "step"]
    assert len(losses_e) == 4 and len(losses_c) == 4
    for le, lc in zip(losses_e, losses_c):
        assert abs(le - lc) < 5e-3, f"eager={le} vs cg={lc}"

    # 模拟捕获异常：验证自动回退 eager 且完整跑完不丢步
    def _boom_graph(*args, **kwargs):
        raise RuntimeError("simulated capture failure")

    monkeypatch.setattr(torch.cuda, "graph", _boom_graph)
    run_fb = tmp_path / "runs" / "fallback"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_fb),
        "--device", "cuda", "--max-steps", "4", "--cuda-mem-fraction", "0",
    ])
    fb_log = (run_fb / "stdout.log").read_text(encoding="utf-8")
    assert "[cuda-graph] 捕获失败，自动回退 eager" in fb_log
    losses_fb = [m["loss"] for m in _read_metrics(run_fb) if m.get("event") == "step"]
    assert len(losses_fb) == 4
    for le, lfb in zip(losses_e, losses_fb):
        assert abs(le - lfb) < 5e-3, f"eager={le} vs fallback={lfb}"


def _loop_omni_extrap_intent(corpus_path: str, *, total_tokens: int = 1536, micro: int = 2) -> dict:
    return {
        "name": "omni-extrap-smoke",
        "model": {
            "arch": "loop_omni",
            "depth": 6,
            "sequence_len": 32,
            "aspect_ratio": 32,
            "head_dim": 32,
            "n_kv_heads": None,
            "loop_omni": {
                "prelude_layers": 2, "core_layers": 2, "coda_layers": 2,
                "loop_steps": 3, "loop_train_min": 2, "loop_train_max": 4,
                "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2,
            },
        },
        "data": {"kind": "byte", "corpus": corpus_path, "val_fraction": 0.2},
        "train": {
            "total_tokens": total_tokens, "batch_tokens": 256, "micro_batch_size": micro,
            "lr": 0.005, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["a"]},
        "checkpoint": {"save_every": 3},
    }


def test_loop_omni_random_depth_end_to_end_and_resume_bitwise(tmp_path, monkeypatch):
    """端到端校验 loop_train_min=2, loop_train_max=4、step_record['loop_steps'] 落盘、v0.2.0 健康探针及 --resume 位级等价。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=1536, micro=2)
    intent_path = tmp_path / "extrap_intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    run_ref = tmp_path / "runs" / "extrap-ref"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_ref), "--device", "cpu",
    ])

    run_res = tmp_path / "runs" / "extrap-res"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_res),
        "--device", "cpu", "--max-steps", "3",
    ])
    train_mod.main([
        "--run-dir", str(run_res), "--device", "cpu", "--resume",
    ])

    stdout_txt = (run_ref / "stdout.log").read_text(encoding="utf-8")
    assert "[2, 4]" in stdout_txt and "muon_clip_tau=" in stdout_txt
    assert "h_orth=" in stdout_txt and "dbpb(1->R/R->2R/R->4R)=" in stdout_txt
    for removed in ("stars_r=", "film_s=", "gdla=", "voi_acc="):
        assert removed not in stdout_txt

    metrics_ref = _read_metrics(run_ref)
    step_evs_ref = [m for m in metrics_ref if m.get("event") == "step"]
    assert len(step_evs_ref) == 6
    assert all(isinstance(m.get("loop_steps"), int) and 2 <= m["loop_steps"] <= 4 for m in step_evs_ref)

    health_evs = [m for m in metrics_ref if m.get("event") == "health"]
    assert health_evs
    last_h = health_evs[-1]
    assert "loop_depth_delta_bpb" in last_h
    assert "loop_extrap_delta_bpb" in last_h
    assert "loop_extrap16_delta_bpb" in last_h
    assert "h_orth_ratio" in last_h and isinstance(last_h["h_orth_ratio"], float)
    assert "grad_high_frac_50" in last_h
    for removed_k in ("film_scale_abs_mean", "gdla_lambda_mean", "stars_ratio_mean", "voi_halt_acc"):
        assert removed_k not in last_h

    losses_ref = [m["loss"] for m in step_evs_ref]
    losses_res = [m["loss"] for m in _read_metrics(run_res) if m.get("event") == "step"]
    assert len(losses_ref) == 6 and len(losses_res) == 6
    for l_ref, l_res in zip(losses_ref, losses_res):
        assert l_ref == pytest.approx(l_res, abs=1e-7)

    ck_ref = load_checkpoint(run_ref / "checkpoints" / "step_000006.pt")
    ck_res = load_checkpoint(run_res / "checkpoints" / "step_000006.pt")
    assert ck_ref["data_state"] == ck_res["data_state"]
    for k, v in ck_ref["model"].items():
        assert torch.equal(v, ck_res["model"][k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_graph_multi_r_shared_pool_matches_eager(tmp_path, monkeypatch):
    """CUDA 下校验 R∈[1,8] 几何采样全命中共享 MemPool CUDAGraph（不二次紧缩梯度）及端到端等价。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=2048, micro=4)
    intent["model"]["loop_omni"]["loop_steps"] = 4
    intent["model"]["loop_omni"]["loop_train_min"] = 1
    intent["model"]["loop_omni"]["loop_train_max"] = 8
    intent["model"]["loop_omni"]["loop_train_decay"] = 0.75
    intent["eval"]["eval_every"] = 1000
    intent["checkpoint"]["save_every"] = -1
    intent_path = tmp_path / "cg_multi_r.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    # 1. 单元级校验 R=1..8 全部命中共享 MemPool 且 p.grad 地址锁定
    device = torch.device("cuda")
    cfg = derive(intent)
    cfg.model.vocab_size = 257
    m = build_model(cfg.model, compute_dtype=torch.bfloat16).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    cg = _CudaGraphMicroStep(
        m, device=device, target_shape=(4, 32), accum=2, enabled=True, warmup_steps=2,
        max_graph_loop_steps=8,
    )
    x = torch.randint(0, 257, (4, 32), device=device)
    y = torch.randint(0, 257, (4, 32), device=device)
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    try:
        seq_r = (2, 4, 1, 2, 3, 4, 5, 6, 7, 8, 4, 1)
        for step_idx, r_val in enumerate(seq_r):
            opt.zero_grad(set_to_none=cg.zero_grad_set_to_none)
            loss_acc.zero_()
            if step_idx == 3:
                grad_ptrs_before = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
                pool_before = cg.pool
            for mb in range(2):
                cg.run_micro_step(x, y, loss_acc, step_index=step_idx, mb_index=mb, loop_steps=r_val)
            if step_idx == 2:
                assert set(cg.graphs) == {1}
            if step_idx == 3:
                assert set(cg.graphs) == {1, 2}
                assert cg.pool is pool_before
                grad_ptrs_after = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
                assert grad_ptrs_after == grad_ptrs_before
            cg.run_optimizer_and_post_step(opt, m.post_step)
        assert set(cg.graphs) == set(range(1, 9)) and cg.is_captured
        cg.pause()
        assert cg.graphs == {} and cg.pool is None and not cg.is_captured
        assert cg.static_x is None and cg.static_y is None and cg._loss_acc_ptr is None
    finally:
        cg.close()
        del m, opt, x, y, loss_acc
        torch.cuda.empty_cache()

    # 2. 端到端 8 步训练：R∈[1,8] 几何采样 CUDAGraph vs eager 数值等价且 loop_steps 落盘
    run_eager = tmp_path / "runs" / "multi-r-eager"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_eager),
        "--device", "cuda", "--max-steps", "8", "--no-cuda-graph", "--cuda-mem-fraction", "0",
    ])
    run_cg = tmp_path / "runs" / "multi-r-cg"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_cg),
        "--device", "cuda", "--max-steps", "8", "--cuda-mem-fraction", "0",
    ])
    cg_log = (run_cg / "stdout.log").read_text(encoding="utf-8")
    assert "[cuda-graph] 已捕获训练微步图 loop_steps=" in cg_log
    steps_e = [m for m in _read_metrics(run_eager) if m.get("event") == "step"]
    steps_c = [m for m in _read_metrics(run_cg) if m.get("event") == "step"]
    assert len(steps_e) == 8 and len(steps_c) == 8
    assert [m["loop_steps"] for m in steps_e] == [m["loop_steps"] for m in steps_c]
    assert all(1 <= m["loop_steps"] <= 8 for m in steps_c)
    for se, sc in zip(steps_e, steps_c):
        assert abs(se["loss"] - sc["loss"]) < 5e-3, f"eager={se['loss']} vs cg={sc['loss']}"


def test_geometric_loop_probs_end_to_end_and_resume_bitwise(tmp_path, monkeypatch):
    """验证峰值=1 几何递减 R∈[1,8] (decay=0.75) 分布、step_record['loop_steps'] 及 --resume 位级等价。"""
    probs = train_mod._build_geometric_loop_probs(1, 8, 0.75)
    assert probs.shape == (8,)
    assert float(probs.sum().item()) == pytest.approx(1.0, abs=1e-12)
    assert int(torch.argmax(probs).item()) == 0  # 峰值精确在 R=1
    for a, b in zip(probs.tolist(), probs[1:].tolist()):
        assert (b / a) == pytest.approx(0.75, rel=1e-12)
    r_axis = torch.arange(1, 9, dtype=torch.float64)
    mean_r = float((r_axis * probs).sum().item())
    assert 3.05 <= mean_r <= 3.25

    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=1536, micro=2)
    intent["model"]["loop_omni"]["loop_steps"] = 4
    intent["model"]["loop_omni"]["loop_train_min"] = 1
    intent["model"]["loop_omni"]["loop_train_max"] = 8
    intent["model"]["loop_omni"]["loop_train_decay"] = 0.75
    intent_path = tmp_path / "geom_intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    run_ref = tmp_path / "runs" / "geom-ref"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_ref), "--device", "cpu"])

    run_res = tmp_path / "runs" / "geom-res"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_res), "--device", "cpu", "--max-steps", "3",
    ])
    train_mod.main(["--run-dir", str(run_res), "--device", "cpu", "--resume"])

    stdout_txt = (run_ref / "stdout.log").read_text(encoding="utf-8")
    assert "峰值=1 几何递减 [1, 8]" in stdout_txt and "decay=0.75" in stdout_txt

    metrics_ref = _read_metrics(run_ref)
    steps_ref = [m for m in metrics_ref if m.get("event") == "step"]
    steps_res = [m for m in _read_metrics(run_res) if m.get("event") == "step"]
    assert len(steps_ref) == 6 and len(steps_res) == 6
    assert [m["loop_steps"] for m in steps_ref] == [m["loop_steps"] for m in steps_res]
    assert all(1 <= m["loop_steps"] <= 8 for m in steps_ref)

    health_evs = [m for m in metrics_ref if m.get("event") == "health"]
    assert health_evs
    assert "loop_depth_delta_bpb" in health_evs[-1]
    assert "loop_extrap_delta_bpb" in health_evs[-1]
    assert "loop_extrap16_delta_bpb" in health_evs[-1]
    assert "h_orth_ratio" in health_evs[-1]

    for s_ref, s_res in zip(steps_ref, steps_res):
        assert s_ref["loss"] == pytest.approx(s_res["loss"], abs=1e-7)

    ck_ref = load_checkpoint(run_ref / "checkpoints" / "step_000006.pt")
    ck_res = load_checkpoint(run_res / "checkpoints" / "step_000006.pt")
    for k, v in ck_ref["model"].items():
        assert torch.equal(v, ck_res["model"][k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_graph_hot_cache_and_deep_tail_eager_interleave():
    """CUDA 下校验 R=4(捕获) -> R=8(同池捕获) -> R=12(超热区共享 MemPool eager 兜底) -> R=4(复放)。"""
    device = torch.device("cuda")
    intent = _loop_omni_extrap_intent("assets/toy-corpus.txt", total_tokens=2048, micro=4)
    cfg = derive(intent)
    cfg.model.vocab_size = 257
    m = build_model(cfg.model, compute_dtype=torch.bfloat16).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    cg = _CudaGraphMicroStep(
        m, device=device, target_shape=(4, 32), accum=1, enabled=True, warmup_steps=1,
        max_graph_loop_steps=8,
    )
    x = torch.randint(0, 257, (4, 32), device=device)
    y = torch.randint(0, 257, (4, 32), device=device)
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    try:
        # Step 0: eager warmup; Step 1: 捕获 R=4; Step 2: 捕获 R=8; Step 3: 深尾 R=12 共享池 eager; Step 4: 复放 R=4
        for step_idx, r_val in enumerate((4, 4, 8, 12, 4)):
            opt.zero_grad(set_to_none=cg.zero_grad_set_to_none)
            loss_acc.zero_()
            cg.run_micro_step(
                x, y, loss_acc, step_index=step_idx, mb_index=0, loop_steps=r_val,
            )
            assert torch.isfinite(loss_acc)
            if step_idx == 1:
                grad_ptrs = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
                pool_ref = cg.pool
            if step_idx >= 2:
                assert {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None} == grad_ptrs
                assert cg.pool is pool_ref
            if step_idx >= 3:
                assert {4, 8}.issubset(cg.graphs) and 12 not in cg.graphs
            for p in m.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            cg.run_optimizer_and_post_step(opt, m.post_step)
    finally:
        cg.close()
        del m, opt, x, y, loss_acc
        torch.cuda.empty_cache()


def test_evaluate_health_probe_v2_rules():
    """验证 Loop-Omni v0.2.0 健康探针全部规则：jaccard>0.85、50 步高梯度占比、warmup 豁免与 h_orth_ratio。"""
    ok_stats = {
        "infi_gamma_r": [1.0, 0.50, 0.35, 0.28],
        "infi_s_abs_mean": 0.45,
        "core_rel_diff": 0.20,
        "prelude_to_loop1_rel_diff": 0.35,
        "h_orth_ratio": 0.53,
        "moe_core_active_ratio": 1.0,
        "moe_pc_active_ratio": 1.0,
        "moe_core_max_load": 2.5,
        "moe_core_entropy_norm": 0.91,
        "moe_window_tokens": 32768,
        "moe_bias_abs_max": 0.25,
        "moe_core_loop_jaccard": 0.62,
        "mla_max_logit_peak": 12.0,
        "muon_clip_rate": 0.0,
        "muon_clip_window_steps": 100,
        "loop_depth_delta_bpb": 0.05,
        "grad_norm": 1.2,
        "loss": 3.5,
    }
    assert evaluate_health_probe(ok_stats, step_done=400, warmup_steps=300, progress=0.5)["status"] == "ok"

    # 1. Jaccard 阈值放宽至 > 0.85：0.62 / 0.85 均 ok，0.86 才 warn
    assert evaluate_health_probe(
        {**ok_stats, "moe_core_loop_jaccard": 0.85}, step_done=400, warmup_steps=300, progress=0.5
    )["status"] == "ok"
    v_jacc = evaluate_health_probe(
        {**ok_stats, "moe_core_loop_jaccard": 0.86}, step_done=400, warmup_steps=300, progress=0.5
    )
    assert v_jacc["status"] == "warn" and any("jaccard" in w for w in v_jacc["warnings"])

    # 2. 50 步滑窗高梯度占比：>=0.10 redline / >=0.25 critical（即便当步 grad_norm 正常也不被浅步掩盖）
    assert evaluate_health_probe(
        ok_stats, step_done=400, warmup_steps=300, grad_high_frac_50=0.08
    )["status"] == "ok"
    v_gr = evaluate_health_probe(
        ok_stats, step_done=400, warmup_steps=300, grad_high_frac_50=0.10
    )
    assert v_gr["status"] == "redline" and any("grad_high_frac_50" in r for r in v_gr["redlines"])
    v_gc = evaluate_health_probe(
        ok_stats, step_done=400, warmup_steps=300, grad_high_frac_50=0.25
    )
    assert v_gc["status"] == "critical" and any("grad_high_frac_50" in c for c in v_gc["criticals"])

    # 3. warmup 期内豁免 moe_core_max_load > 4.0x warn，但保留 > 10.0x 红线；warmup 后恢复 > 4.0x warn
    warm_load = {**ok_stats, "moe_core_max_load": 5.0}
    assert evaluate_health_probe(warm_load, step_done=300, warmup_steps=300)["status"] == "ok"
    assert evaluate_health_probe(warm_load, step_done=301, warmup_steps=300)["status"] == "warn"
    severe_load = {**ok_stats, "moe_core_max_load": 10.5}
    assert evaluate_health_probe(severe_load, step_done=300, warmup_steps=300)["status"] == "redline"

    # 4. h_orth_ratio > 2.5 触发 warn
    assert evaluate_health_probe(
        {**ok_stats, "h_orth_ratio": 2.5}, step_done=400, warmup_steps=300
    )["status"] == "ok"
    v_orth = evaluate_health_probe(
        {**ok_stats, "h_orth_ratio": 2.6}, step_done=400, warmup_steps=300
    )
    assert v_orth["status"] == "warn" and any("h_orth_ratio" in w for w in v_orth["warnings"])

    # 5. 已移除机制的旧字段不再触发死告警
    legacy_noise = {
        **ok_stats,
        "film_scale_abs_max": 0.99,
        "film_sat_frac": 0.99,
        "gdla_lambda_mean": 0.99,
        "stars_ratio_mean": 9.9,
    }
    assert evaluate_health_probe(legacy_noise, step_done=400, warmup_steps=300)["status"] == "ok"


def test_wddm_step_assessment_normalized_and_ext_contention():
    """验证 WDDM 慢步检测按等效层数 P+C*R+D 归一化，并区分外部抢显存与本进程换页。"""
    norm_tps_win: deque[float] = deque(maxlen=100)
    dt_layer_win: deque[float] = deque(maxlen=100)
    # 模拟 25 步稳定训练：每等效层耗时 0.1s，batch=32768
    for r in [1, 2, 4, 8, 3] * 5:
        eff_l = 4 + 4 * r + 4
        dt_s = 0.1 * eff_l
        tps = 32768.0 / dt_s
        norm_tps_win.append(tps * eff_l)
        dt_layer_win.append(dt_s / eff_l)

    # 1. R=8 (L_eff=40, dt=4.0s) 虽然原始 tok/s 只有 R=1 的 30%，但按层归一化正常 -> vram=5.3 不误报换页
    r8_ok = _assess_wddm_step(
        dt_s=4.0, tok_per_sec=32768.0 / 4.0, eff_layers=40, vram_res_gib=5.3,
        norm_tps_window=norm_tps_win, dt_per_layer_window=dt_layer_win,
    )
    assert r8_ok["vram_warn"] is True
    assert r8_ok["wddm_paging_risk"] is False
    assert r8_ok["ext_gpu_contention"] is False

    # 2. 同 R=8 真掉速至 2× 耗时 (norm_tps=50% < 70%) 且 vram=5.3 -> 触发本进程换页风险
    r8_slow = _assess_wddm_step(
        dt_s=8.0, tok_per_sec=32768.0 / 8.0, eff_layers=40, vram_res_gib=5.3,
        norm_tps_window=norm_tps_win, dt_per_layer_window=dt_layer_win,
    )
    assert r8_slow["wddm_paging_risk"] is True
    assert r8_slow["ext_gpu_contention"] is False

    # 3. 外部桌面软件抢显存：本进程 vram=2.6 <= 5.0，但 R=4 (med_dt=2.4s) 卡死 45s (> max(30, 24))
    ext = _assess_wddm_step(
        dt_s=45.0, tok_per_sec=32768.0 / 45.0, eff_layers=24, vram_res_gib=2.6,
        norm_tps_window=norm_tps_win, dt_per_layer_window=dt_layer_win,
    )
    assert ext["ext_gpu_contention"] is True
    assert ext["wddm_paging_risk"] is False
    assert ext["vram_warn"] is False


def test_health_probe_calls_diagnostic_stats_before_clearing_mla_window(tmp_path, monkeypatch):
    """验证 do_health_probe 先调 diagnostic_stats 读未清零 MLA 窗口，再 pop/reset，修复时序 bug。"""
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=512, micro=2)
    intent["model"]["loop_omni"]["loop_train_min"] = 0
    intent["model"]["loop_omni"]["loop_train_max"] = 0
    intent["model"]["loop_omni"]["muon_clip_tau"] = 100.0
    intent["train"]["log_every"] = 100
    intent["train"]["warmup_steps"] = 2
    intent["eval"]["eval_every"] = 100
    cfg = derive(intent)

    events_order: list[str] = []
    real_build = train_mod.build_model

    def _wrapped_build(model_cfg, compute_dtype=None):
        m = real_build(model_cfg, compute_dtype=compute_dtype)
        orig_diag = m.diagnostic_stats
        pop_name = "step_window_stats" if hasattr(m, "step_window_stats") else "pop_step_stats"
        orig_pop = getattr(m, pop_name)

        def _spy_diag(*args, **kwargs):
            events_order.append("diagnostic_stats")
            return orig_diag(*args, **kwargs)

        def _spy_pop(*args, **kwargs):
            events_order.append("clear_mla_window")
            return orig_pop(*args, **kwargs)

        monkeypatch.setattr(m, "diagnostic_stats", _spy_diag)
        monkeypatch.setattr(m, pop_name, _spy_pop)
        return m

    monkeypatch.setattr(train_mod, "build_model", _wrapped_build)
    run = RunLogger.create(tmp_path / "runs", "probe-order")
    try:
        run_training(cfg, run, device=torch.device("cpu"), max_steps=2, project_root=tmp_path)
    finally:
        run.close()

    assert "diagnostic_stats" in events_order
    # 在最后一次探针（step=2, warmup probe）前，先发生 diagnostic_stats，再发生 clear_mla_window
    d_idx = events_order.index("diagnostic_stats")
    assert events_order[d_idx:d_idx + 2] == ["diagnostic_stats", "clear_mla_window"], events_order


def test_evaluate_v4_health_probe_and_format_summary():
    """验证 v0.4.0 新全几何探针健康判定（移除旧 lambda_slot/page/bw 零误报）与紧凑摘要缺失回退 '-'。"""
    probes_new = {
        "depth_mean": 2.48,
        "slot_rate": 0.126,
        "slot_min_head_rate": 0.105,
        "slot_max_head_rate": 0.148,
        "page_rate": 0.064,
        "avg_page_slots": 15.6,
        "hot_pages_per_tok": 0.00806,
        "fetch_rate": 0.152,
        "bw_slots_per_tok": 25.5,
        "tau_cold": 1.0,
        "tau_hot": 1.0,
        "tau_bw": -1.48,
        "b_ctrl_loop": 1.8,
        "alpha_loop": 0.35,
        "lambda_loop": 0.0042,
        "lambda_loop_kkt": 0.0042,
        "w_beta_loop": 0.94,
        "loop_gate_tanh_saturation_frac": 0.0,
    }
    verdict = train_mod.evaluate_v4_health_probe(
        probes_new, step_done=200, warmup_steps=50, v4_cfg={}, loss_val=2.3, grad_norm_val=0.7,
    )
    assert verdict["status"] == "ok" and not verdict["warnings"] and not verdict["redlines"] and not verdict["criticals"]

    line = train_mod._format_v4_probe_summary(probes_new)
    assert "depth=2.48" in line
    assert "slot=0.126(0.105/0.148)" in line
    assert "page=0.064(s=15.6)" in line
    assert "hot=0.00806" in line
    assert "fetch=0.152(bw=25.5)" in line
    assert "tau(c/h/b)=1.0/1.0/-1.48" in line
    assert "b_l=1.8" in line
    assert "alpha_l=0.35" in line
    assert "lam_l=0.0042" in line
    assert "w_beta_l=0.94" in line

    # 缺失旧/新键时统一回退 '-'，绝不抛出 KeyError
    empty_line = train_mod._format_v4_probe_summary({})
    assert "depth=-" in empty_line and "slot=-(-/-)" in empty_line and "tau(c/h/b)=-/-/-" in empty_line
    assert "alpha_l=-" in empty_line

    # 新阈值及 alpha_loop NaN/Inf 必须触发 critical
    bad = train_mod.evaluate_v4_health_probe(
        {**probes_new, "tau_cold": float("nan")},
        step_done=200, warmup_steps=50, v4_cfg={}, loss_val=2.3, grad_norm_val=0.7,
    )
    assert bad["status"] == "critical" and any("tau_cold" in c for c in bad["criticals"])
    bad_alpha = train_mod.evaluate_v4_health_probe(
        {**probes_new, "alpha_loop": float("inf")},
        step_done=200, warmup_steps=50, v4_cfg={}, loss_val=2.3, grad_norm_val=0.7,
    )
    assert bad_alpha["status"] == "critical" and any("alpha_loop" in c for c in bad_alpha["criticals"])


