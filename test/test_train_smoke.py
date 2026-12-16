"""训练链路测试：单批过拟合、端到端微跑、终态事件与停止协议（集成）。"""
from __future__ import annotations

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
from src.train import _CudaGraphMicroStep, _apply_micro_batch_override, run_training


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
                "gdla_group": 2, "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2, "use_plan_slots": False, "use_mtp": False,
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
                "stars_weight": 0.01,
                "mla_every": 2, "mla_dc": 32, "mla_rope_dim": 16,
                "gdla_group": 2, "moe_shared": 1, "moe_shared_dim": 64,
                "moe_routed_pc": 4, "moe_routed_core": 8, "moe_routed_dim": 64,
                "moe_topk": 2, "use_plan_slots": False, "use_mtp": False,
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


def test_loop_omni_random_depth_stars_end_to_end_and_resume_bitwise(tmp_path, monkeypatch):
    """端到端校验 loop_train_min=2, loop_train_max=4, stars_weight=0.01 与 --resume 位级等价。"""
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
    assert "[2, 4]" in stdout_txt and "stars_weight=0.01" in stdout_txt
    assert "stars_r=" in stdout_txt and "extrap_dbpb=" in stdout_txt

    health_evs = [m for m in _read_metrics(run_ref) if m.get("event") == "health"]
    assert health_evs
    assert "loop_extrap_delta_bpb" in health_evs[-1]
    assert isinstance(health_evs[-1]["stars_ratio_mean"], float)
    assert isinstance(health_evs[-1]["stars_ratio_max"], float)

    losses_ref = [m["loss"] for m in _read_metrics(run_ref) if m.get("event") == "step"]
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
    """CUDA 下校验多 R 共享 MemPool _CudaGraphMicroStep 捕获/复放（不二次紧缩梯度）及端到端等价。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=2048, micro=4)
    intent["eval"]["eval_every"] = 1000
    intent["checkpoint"]["save_every"] = -1
    intent_path = tmp_path / "cg_multi_r.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    # 1. 单元级校验多 R 共享 MemPool 与 p.grad 地址锁定
    device = torch.device("cuda")
    cfg = derive(intent)
    cfg.model.vocab_size = 257
    m = build_model(cfg.model, compute_dtype=torch.bfloat16).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    cg = _CudaGraphMicroStep(
        m, device=device, target_shape=(4, 32), accum=2, enabled=True, warmup_steps=2,
    )
    x = torch.randint(0, 257, (4, 32), device=device)
    y = torch.randint(0, 257, (4, 32), device=device)
    loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    try:
        for step_idx, r_val in enumerate((2, 4, 2, 4, 3)):
            opt.zero_grad(set_to_none=cg.zero_grad_set_to_none)
            loss_acc.zero_()
            if step_idx == 3:
                grad_ptrs_before = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
                pool_before = cg.pool
            for mb in range(2):
                cg.run_micro_step(x, y, loss_acc, step_index=step_idx, mb_index=mb, loop_steps=r_val)
            if step_idx == 2:
                assert set(cg.graphs) == {2}
            if step_idx == 3:
                assert set(cg.graphs) == {2, 4}
                assert cg.pool is pool_before
                grad_ptrs_after = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
                assert grad_ptrs_after == grad_ptrs_before
            cg.run_optimizer_and_post_step(opt, m.post_step)
        assert set(cg.graphs) == {2, 3, 4} and cg.is_captured
        cg.pause()
        assert cg.graphs == {} and cg.pool is None and not cg.is_captured
        assert cg.static_x is None and cg.static_y is None and cg._loss_acc_ptr is None
    finally:
        cg.close()
        del m, opt, x, y, loss_acc
        torch.cuda.empty_cache()

    # 2. 端到端 8 步训练：多 R CUDAGraph vs eager 数值等价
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
    losses_e = [m["loss"] for m in _read_metrics(run_eager) if m.get("event") == "step"]
    losses_c = [m["loss"] for m in _read_metrics(run_cg) if m.get("event") == "step"]
    assert len(losses_e) == 8 and len(losses_c) == 8
    for le, lc in zip(losses_e, losses_c):
        assert abs(le - lc) < 5e-3, f"eager={le} vs cg={lc}"


def test_geometric_loop_probs_voi_end_to_end_and_resume_bitwise(tmp_path, monkeypatch):
    """验证峰值=1 几何递减 probs + 无阈值 VoI 训练（决策头真实更新 & health 指标）及 --resume 位级等价。"""
    probs = train_mod._build_geometric_loop_probs(1, 16, 0.78)
    assert probs.shape == (16,)
    assert float(probs.sum().item()) == pytest.approx(1.0, abs=1e-12)
    assert int(torch.argmax(probs).item()) == 0  # 峰值精确在 R=1
    for a, b in zip(probs.tolist(), probs[1:].tolist()):
        assert (b / a) == pytest.approx(0.78, rel=1e-12)
    r_axis = torch.arange(1, 17, dtype=torch.float64)
    mean_r = float((r_axis * probs).sum().item())
    assert 4.20 <= mean_r <= 4.30
    assert float(probs[8:].sum().item()) == pytest.approx(0.1213, abs=0.005)

    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent = _loop_omni_extrap_intent(str(corpus), total_tokens=1536, micro=2)
    intent["model"]["loop_omni"]["loop_steps"] = 4
    intent["model"]["loop_omni"]["loop_train_min"] = 1
    intent["model"]["loop_omni"]["loop_train_max"] = 12
    intent["model"]["loop_omni"]["loop_train_decay"] = 0.78
    intent["model"]["loop_omni"]["voi_weight"] = 0.1
    intent_path = tmp_path / "geom_voi_intent.json"
    intent_path.write_text(json.dumps(intent), encoding="utf-8")

    run_ref = tmp_path / "runs" / "gv-ref"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_ref), "--device", "cpu"])

    run_res = tmp_path / "runs" / "gv-res"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_res), "--device", "cpu", "--max-steps", "3",
    ])
    train_mod.main(["--run-dir", str(run_res), "--device", "cpu", "--resume"])

    stdout_txt = (run_ref / "stdout.log").read_text(encoding="utf-8")
    assert "峰值=1 几何递减 [1, 12]" in stdout_txt and "decay=0.78" in stdout_txt
    assert "voi_weight=0.1" in stdout_txt
    assert "voi_acc=" in stdout_txt and "voi_corr=" in stdout_txt

    health_evs = [m for m in _read_metrics(run_ref) if m.get("event") == "health"]
    assert health_evs
    assert "voi_halt_acc" in health_evs[-1] and "voi_gain_corr" in health_evs[-1]
    assert "voi_loss" in health_evs[-1] and "voi_mean_delta" in health_evs[-1]

    losses_ref = [m["loss"] for m in _read_metrics(run_ref) if m.get("event") == "step"]
    losses_res = [m["loss"] for m in _read_metrics(run_res) if m.get("event") == "step"]
    assert len(losses_ref) == 6 and len(losses_res) == 6
    for l_ref, l_res in zip(losses_ref, losses_res):
        assert l_ref == pytest.approx(l_res, abs=1e-7)

    ck_3 = load_checkpoint(run_res / "checkpoints" / "step_000003.pt")
    ck_ref = load_checkpoint(run_ref / "checkpoints" / "step_000006.pt")
    ck_res = load_checkpoint(run_res / "checkpoints" / "step_000006.pt")
    assert not torch.equal(ck_3["model"]["energy_head.weight"], ck_ref["model"]["energy_head.weight"])
    assert not torch.equal(ck_3["model"]["halt_head.weight"], ck_ref["model"]["halt_head.weight"])
    for k, v in ck_ref["model"].items():
        assert torch.equal(v, ck_res["model"][k]), k


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA GPU")
def test_cuda_graph_hot_cache_and_deep_tail_eager_interleave():
    """CUDA 下校验 R=4(捕获) -> R=12(eager+bptt_steps=8) -> R=4(复放) 与外部 VoI 反向无缝共存。"""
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
    e_w0 = m.energy_head.weight.detach().clone()
    try:
        # Step 0: eager warmup; Step 1: 捕获 R=4; Step 2: 深尾 R=12 + bptt_steps=8 走 eager; Step 3: 复放 R=4
        for step_idx, (r_val, bptt) in enumerate(((4, None), (4, None), (12, 8), (4, None))):
            opt.zero_grad(set_to_none=cg.zero_grad_set_to_none)
            loss_acc.zero_()
            cg.run_micro_step(
                x, y, loss_acc, step_index=step_idx, mb_index=0, loop_steps=r_val, bptt_steps=bptt,
            )
            voi_loss, _ = m.compute_voi_loss(x[:1], y[:1], loop_steps=r_val, return_metrics=False)
            (0.1 * voi_loss).backward()
            assert torch.isfinite(loss_acc) and torch.isfinite(voi_loss)
            if step_idx == 1:
                grad_ptrs = {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None}
            if step_idx >= 2:
                assert {n: p.grad.data_ptr() for n, p in m.named_parameters() if p.grad is not None} == grad_ptrs
                assert 4 in cg.graphs and 12 not in cg.graphs
            for p in m.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            cg.run_optimizer_and_post_step(opt, m.post_step)
        assert not torch.equal(m.energy_head.weight.detach(), e_w0)
    finally:
        cg.close()
        del m, opt, x, y, loss_acc
        torch.cuda.empty_cache()

