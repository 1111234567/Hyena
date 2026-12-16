"""续训测试：位级等价（黄金验收）、停止保存、配置校验、错误路径。"""
from __future__ import annotations

import json
import threading
import time

import pytest
import torch

import src.train as train_mod
from src.checkpoint import load_checkpoint


def _intent(corpus_path: str, **overrides) -> dict:
    intent = {
        "name": "resume-test",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": corpus_path, "val_fraction": 0.2},
        "train": {"total_tokens": 1536, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }
    for section, values in overrides.items():
        intent[section].update(values)
    return intent


def _write_corpus(tmp_path, repeats: int = 400):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello tiny world " * repeats, encoding="utf-8", newline="\n")
    return corpus


def _write_intent(tmp_path, corpus_path, **overrides):
    intent = _intent(str(corpus_path), **overrides)
    path = tmp_path / "intent.json"
    path.write_text(json.dumps(intent), encoding="utf-8")
    return path


def _read_metrics(run_dir):
    return [json.loads(line) for line in
            (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]


def _step_losses(run_dir):
    return [m["loss"] for m in _read_metrics(run_dir) if m.get("event") == "step"]


def test_resume_matches_continuous(tmp_path, monkeypatch):
    """黄金验收：中断续跑与连续跑位级等价（第 4~6 步 loss + 最终检查点全等）。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus)     # 6 步（1536 / 256）

    run_a = tmp_path / "runs" / "a"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_a),
                    "--device", "cpu"])

    run_b = tmp_path / "runs" / "b"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_b),
                    "--device", "cpu", "--max-steps", "3"])
    assert (run_b / "checkpoints" / "step_000003.pt").is_file(), "首段结束应写检查点"

    train_mod.main(["--run-dir", str(run_b), "--device", "cpu", "--resume"])

    a_steps = _step_losses(run_a)
    b_steps = _step_losses(run_b)
    assert len(a_steps) == 6 and len(b_steps) == 6
    assert b_steps[3:] == a_steps[3:], "续跑段 loss 必须与连续跑逐位一致"

    ckpt_a = load_checkpoint(run_a / "checkpoints" / "step_000006.pt")
    ckpt_b = load_checkpoint(run_b / "checkpoints" / "step_000006.pt")
    assert ckpt_a["step"] == ckpt_b["step"] == 6
    assert ckpt_a["data_state"] == ckpt_b["data_state"]
    for key in ckpt_a["model"]:
        assert torch.equal(ckpt_a["model"][key], ckpt_b["model"][key]), key
    st_a = ckpt_a["optimizer"]["state"]
    st_b = ckpt_b["optimizer"]["state"]
    for idx in st_a:
        for key, value in st_a[idx].items():
            other = st_b[idx][key]
            if torch.is_tensor(value):
                assert torch.equal(value, other), (idx, key)
            else:
                assert value == other


def test_stop_saves_checkpoint(tmp_path, monkeypatch):
    """停止请求（stop.flag）：步边界停止并在收尾写出检查点（步数 = 实际完成）。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path, repeats=800)
    intent_path = _write_intent(tmp_path, corpus,
                                train={"total_tokens": 32768, "log_every": 1000},
                                eval={"eval_every": 100000})
    run_dir = tmp_path / "runs" / "stop-ckpt"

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

    ckpts = sorted((run_dir / "checkpoints").glob("step_*.pt"))
    assert ckpts, "停止后应写出收尾检查点"
    last_step = max(m["step"] for m in _read_metrics(run_dir)
                    if m.get("event") == "step")
    payload = load_checkpoint(ckpts[-1])
    assert payload["step"] == last_step


def test_resume_rejects_changed_intent(tmp_path, monkeypatch):
    """run 内 intent.json 被改动后，续训必须报错（不留静默路径）。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus)

    run_dir = tmp_path / "runs" / "changed"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "2"])

    saved = json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))
    saved["train"]["lr"] = 0.02
    (run_dir / "intent.json").write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(ValueError, match="不一致"):
        train_mod.main(["--run-dir", str(run_dir), "--device", "cpu", "--resume"])

    exits = [m for m in _read_metrics(run_dir) if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "error"


def test_resume_without_checkpoint(tmp_path, monkeypatch):
    """没有检查点时的续训请求必须报错。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus)

    run_dir = tmp_path / "runs" / "nockpt"
    run_dir.mkdir(parents=True)
    (run_dir / "intent.json").write_text(intent_path.read_text(encoding="utf-8"),
                                          encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        train_mod.main(["--run-dir", str(run_dir), "--device", "cpu", "--resume"])


def test_resume_after_completion_rejected(tmp_path, monkeypatch):
    """已完成全部步数的 run 不允许再续训（报错）。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus)

    run_dir = tmp_path / "runs" / "done"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu"])

    with pytest.raises(ValueError, match="无需续训"):
        train_mod.main(["--run-dir", str(run_dir), "--device", "cpu", "--resume"])


def test_periodic_checkpoints(tmp_path, monkeypatch):
    """save_every>0：周期保存到点写检查点；收尾不重复保存同一步。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus, checkpoint={"save_every": 2})

    run_dir = tmp_path / "runs" / "periodic"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu"])

    names = sorted(p.name for p in (run_dir / "checkpoints").glob("step_*.pt"))
    assert names == ["step_000002.pt", "step_000004.pt", "step_000006.pt"]


def test_resume_extended_new_segment(tmp_path, monkeypatch):
    """延长训练：修改 total（计划延长）→ resume 追加接管段；
    数据按恒等式续点（含旧代位置记录分支）；学习率自检查点末步连续接入。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(
        tmp_path, corpus,
        train={"warmup_steps": 2, "warmdown_ratio": 1.0, "final_lr_frac": 0.1})
    run_dir = tmp_path / "runs" / "ext"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_dir),
                    "--device", "cpu", "--max-steps", "3"])

    # 模拟旧代检查点（旧格式数据位置记录）：resume 应走「恒等式续点」分支
    ck = run_dir / "checkpoints" / "step_000003.pt"
    payload = torch.load(ck, weights_only=True)
    payload["data_state"] = {"cursor": 0, "epoch": 0}
    torch.save(payload, ck)

    saved = json.loads((run_dir / "intent.json").read_text(encoding="utf-8"))
    saved["train"]["total_tokens"] = 3072     # 6 → 12 步
    (run_dir / "intent.json").write_text(json.dumps(saved), encoding="utf-8")
    train_mod.main(["--run-dir", str(run_dir), "--device", "cpu", "--resume"])

    metrics = _read_metrics(run_dir)
    steps = [m for m in metrics if m.get("event") == "step"]
    assert len(steps) == 12
    exits = [m for m in metrics if m.get("event") == "exit"]
    assert exits and exits[-1]["reason"] == "done"
    extends = [m for m in metrics if m.get("event") == "extend"]
    assert extends and extends[0]["step"] == 3

    # 学习率：旧段第 3 步（坐标 2）倍率 1-(2/5)*0.9=0.64；
    # 接管段第 1 步（段坐标 0）= 0.64 + 0.36*(1/2) = 0.82（连续升接，非跳变）
    assert steps[2]["lr"] == pytest.approx(0.003 * 0.64)
    assert steps[3]["lr"] == pytest.approx(0.003 * 0.82)

    # 数据恒等式：12 步后位置 = 12 × 8 行 × 33 行长 = 3168
    final_ckpt = torch.load(run_dir / "checkpoints" / "step_000012.pt",
                            weights_only=True)
    assert final_ckpt["data_state"]["pos"] == 12 * 8 * 33


def test_resume_config_conflict(tmp_path):
    """--resume 与 --config 互斥；--resume 缺 --run-dir 报错（argparse 退出码 2）。"""
    with pytest.raises(SystemExit):
        train_mod.main(["--resume", "--config", "x.json", "--run-dir", "y"])
    with pytest.raises(SystemExit):
        train_mod.main(["--resume"])


def test_resume_switch_micro_batch_size_cli(tmp_path, monkeypatch):
    """通过 --resume --micro-batch-size 4 从 micro=2 检查点无缝切换微批续训，数据游标与 loss 严格连续。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    intent_path = _write_intent(tmp_path, corpus)  # batch_tokens=256, seq=32 -> rows=8, micro=2, accum=4

    # 连续跑 6 步（始终 micro=2）作为参考
    run_ref = tmp_path / "runs" / "ref"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_ref), "--device", "cpu"])

    # 前 3 步 micro=2，后 3 步通过 CLI --micro-batch-size 4 (accum=2) 续训
    run_sw = tmp_path / "runs" / "switch"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_sw),
                    "--device", "cpu", "--max-steps", "3"])
    train_mod.main(["--run-dir", str(run_sw), "--device", "cpu", "--resume",
                    "--micro-batch-size", "4"])

    ref_losses = _step_losses(run_ref)
    sw_losses = _step_losses(run_sw)
    assert len(ref_losses) == 6 and len(sw_losses) == 6
    for i in range(6):
        assert sw_losses[i] == pytest.approx(ref_losses[i], abs=1e-5), (i, sw_losses[i], ref_losses[i])

    ck_ref = load_checkpoint(run_ref / "checkpoints" / "step_000006.pt")
    ck_sw = load_checkpoint(run_sw / "checkpoints" / "step_000006.pt")
    assert ck_ref["data_state"] == ck_sw["data_state"]
    assert ck_sw["config"]["train"]["micro_batch_size"] == 4
    assert ck_sw["config"]["train"]["grad_accum_steps"] == 2


def test_resume_switch_micro_batch_and_grad_checkpoint_cli(tmp_path, monkeypatch):
    """校验 loop_omni 通过 --micro-batch-size 8 --grad-checkpoint 与 --no-grad-checkpoint 无缝续训切换。"""
    monkeypatch.setattr(train_mod, "PROJECT_ROOT", tmp_path)
    corpus = _write_corpus(tmp_path)
    omni_intent = {
        "name": "omni-resume-gckpt",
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
                "grad_checkpoint": False,
            },
        },
        "data": {"kind": "byte", "corpus": str(corpus), "val_fraction": 0.2},
        "train": {
            "total_tokens": 1536, "batch_tokens": 256, "micro_batch_size": 2,
            "lr": 0.005, "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.1,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1, "seed": 0,
            "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 100000, "eval_batches": 1, "sample_every": -1, "sample_prompts": ["hi"]},
        "checkpoint": {"save_every": -1},
    }
    intent_path = tmp_path / "omni_intent.json"
    intent_path.write_text(json.dumps(omni_intent), encoding="utf-8")

    # 参考连续跑 6 步（micro=2, grad_checkpoint=False）
    run_ref = tmp_path / "runs" / "omni-ref"
    train_mod.main(["--config", str(intent_path), "--run-dir", str(run_ref), "--device", "cpu"])

    # 段 1 (step 1..2): micro=2, gckpt=False
    # 段 2 (step 3..4): --resume --micro-batch-size 8 --grad-checkpoint (gckpt=True, accum=1)
    # 段 3 (step 5..6): --resume --micro-batch-size 4 --no-grad-checkpoint (gckpt=False, accum=2)
    run_sw = tmp_path / "runs" / "omni-sw"
    train_mod.main([
        "--config", str(intent_path), "--run-dir", str(run_sw),
        "--device", "cpu", "--max-steps", "2",
    ])
    train_mod.main([
        "--run-dir", str(run_sw), "--device", "cpu", "--resume",
        "--micro-batch-size", "8", "--grad-checkpoint", "--max-steps", "4",
    ])
    ck4 = load_checkpoint(run_sw / "checkpoints" / "step_000004.pt")
    assert ck4["config"]["train"]["micro_batch_size"] == 8
    assert ck4["config"]["train"]["grad_accum_steps"] == 1
    assert ck4["config"]["model"]["loop_omni"]["grad_checkpoint"] is True

    train_mod.main([
        "--run-dir", str(run_sw), "--device", "cpu", "--resume",
        "--micro-batch-size", "4", "--no-grad-checkpoint",
    ])
    ck6 = load_checkpoint(run_sw / "checkpoints" / "step_000006.pt")
    ck_ref = load_checkpoint(run_ref / "checkpoints" / "step_000006.pt")
    assert ck6["config"]["train"]["micro_batch_size"] == 4
    assert ck6["config"]["train"]["grad_accum_steps"] == 2
    assert ck6["config"]["model"]["loop_omni"]["grad_checkpoint"] is False
    assert ck6["data_state"] == ck_ref["data_state"]

    ref_losses = _step_losses(run_ref)
    sw_losses = _step_losses(run_sw)
    assert len(ref_losses) == 6 and len(sw_losses) == 6
    for i in range(6):
        assert sw_losses[i] == pytest.approx(ref_losses[i], abs=1e-4), (i, sw_losses[i], ref_losses[i])


