"""检查点测试：往返全等（含 RNG）、原子性、坏文件、最新定位、配置校验。"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.checkpoint import (CHECKPOINT_KIND, CHECKPOINT_VERSION, assert_matches,
                            capture_rng, latest_checkpoint, load_checkpoint,
                            restore_rng, save_checkpoint)
from src.config import config_to_dict, derive, load_config
from src.model import build_model
from src.tokenizer import load_tokenizer


def _make_cfg() -> object:
    intent = {
        "name": "ckpt-test",
        "model": {"depth": 2, "sequence_len": 32, "aspect_ratio": 64,
                  "head_dim": 64, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt",
                 "val_fraction": 0.2},
        "train": {"total_tokens": 8192, "batch_tokens": 256, "micro_batch_size": 2,
                  "lr": 0.003, "warmup_steps": 1, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.5, "grad_clip": 1.0, "weight_decay": 0.0,
                  "log_every": 1, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }
    return derive(intent)


def _make_state():
    """小模型 + 优化器 + 走两步（让优化器状态非空）。"""
    torch.manual_seed(0)
    cfg = _make_cfg()
    tok = load_tokenizer("byte")
    cfg.model.vocab_size = tok.vocab_size
    model = build_model(cfg.model, compute_dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x = torch.randint(0, tok.vocab_size, (2, 32))
    y = torch.randint(0, tok.vocab_size, (2, 32))
    for _ in range(2):
        opt.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        opt.step()
    return cfg, tok, model, opt


def test_roundtrip(tmp_path):
    """保存 → 加载：模型参数、优化器状态、步数、数据状态逐位一致。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "ck" / "step_000002.pt"
    save_checkpoint(path, step=2, model=model, optimizer=opt,
                    data_state={"pos": 7, "epoch": 1}, cfg=cfg, tokenizer=tok)
    assert path.is_file()

    loaded = load_checkpoint(path)
    assert loaded["kind"] == CHECKPOINT_KIND
    assert loaded["version"] == CHECKPOINT_VERSION
    assert loaded["step"] == 2
    assert loaded["data_state"] == {"pos": 7, "epoch": 1}

    sd = model.state_dict()
    assert set(loaded["model"]) == set(sd)
    for key, value in sd.items():
        assert torch.equal(loaded["model"][key], value), key

    osd = opt.state_dict()
    for idx, state in osd["state"].items():
        for key, value in state.items():
            loaded_value = loaded["optimizer"]["state"][idx][key]
            if torch.is_tensor(value):
                assert torch.equal(loaded_value, value), (idx, key)
            else:
                assert loaded_value == value
    assert loaded["optimizer"]["param_groups"][0]["lr"] == osd["param_groups"][0]["lr"]

    assert loaded["config"]["model"]["vocab_size"] == tok.vocab_size
    assert loaded["tokenizer"]["fingerprint"] == tok.fingerprint


def test_rng_roundtrip():
    """RNG 四源采集 → 消耗 → 恢复 → 序列逐位重现。"""
    state = capture_rng()
    a_torch = torch.rand(4)
    a_numpy = np.random.rand(4)
    a_python = random.random()

    restore_rng(state)
    assert torch.equal(torch.rand(4), a_torch)
    assert np.array_equal(np.random.rand(4), a_numpy)
    assert random.random() == a_python


def test_atomic_no_tmp_left(tmp_path):
    """保存后无 .tmp 残留；正式文件存在。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000001.pt"
    save_checkpoint(path, step=1, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)
    assert path.is_file()
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_rejects_non_checkpoint(tmp_path):
    """普通 pt 文件（缺 kind 字段）必须报错，不静默当检查点。"""
    bad = tmp_path / "bad.pt"
    torch.save({"hello": "world"}, bad)
    with pytest.raises(ValueError, match="不是本项目的检查点"):
        load_checkpoint(bad)


def test_load_rejects_bad_version(tmp_path):
    """版本不匹配必须报错并说明。"""
    bad = tmp_path / "v99.pt"
    torch.save({"kind": CHECKPOINT_KIND, "version": 99}, bad)
    with pytest.raises(ValueError, match="不支持的检查点版本"):
        load_checkpoint(bad)


def test_load_missing(tmp_path):
    """不存在的路径报 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt")


def test_latest_checkpoint(tmp_path):
    """按步数取最新；目录不存在或为空时返回 None。"""
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    for step in (2, 10, 4):
        (ckpt_dir / f"step_{step:06d}.pt").write_bytes(b"x")
    assert latest_checkpoint(tmp_path).name == "step_000010.pt"
    assert latest_checkpoint(tmp_path / "empty") is None


def test_assert_matches(tmp_path):
    """一致时通过；改动配置字段时报错并指明差异。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000001.pt"
    save_checkpoint(path, step=1, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)
    loaded = load_checkpoint(path)

    assert_matches(loaded, cfg=cfg, tokenizer=tok)

    cfg2 = _make_cfg()
    cfg2.model.vocab_size = tok.vocab_size
    cfg2.model.depth = 3
    with pytest.raises(ValueError, match="depth"):
        assert_matches(loaded, cfg=cfg2, tokenizer=tok)

    with pytest.raises(ValueError, match="注入"):
        assert_matches(loaded, cfg=_make_cfg(), tokenizer=tok)


def test_assert_matches_fills_legacy_defaults(tmp_path):
    """旧快照缺后期新增字段（compute）：比较前内存补齐默认值，不误报差异。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000001.pt"
    save_checkpoint(path, step=1, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)
    loaded = load_checkpoint(path)
    del loaded["config"]["train"]["compute"]      # 模拟旧版本文档
    assert_matches(loaded, cfg=cfg, tokenizer=tok)   # 应通过（defaults 补齐）

    loaded["config"]["train"]["depth"] = 99      # 真实差异仍报错
    with pytest.raises(ValueError, match="depth"):
        assert_matches(loaded, cfg=cfg, tokenizer=tok)


def test_assert_matches_plan_fields_allowed(tmp_path):
    """计划字段（total/num_steps）差异：返回差异列表、不报错（延长训练场景）；
    计划字段之外的真实差异（如 lr）仍被拒绝。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000001.pt"
    save_checkpoint(path, step=1, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)
    loaded = load_checkpoint(path)

    cfg2 = _make_cfg()
    cfg2.model.vocab_size = tok.vocab_size
    cfg2.train.total_tokens = 16384          # 计划延长
    cfg2.train.num_steps = 16384 // 256
    plan = assert_matches(loaded, cfg=cfg2, tokenizer=tok)
    assert any("total_tokens" in d for d in plan)
    assert any("num_steps" in d for d in plan)

    cfg2.train.lr = 0.02                    # 非计划字段差异仍报错
    with pytest.raises(ValueError, match="lr"):
        assert_matches(loaded, cfg=cfg2, tokenizer=tok)


def test_assert_matches_monitor_fields_allowed(tmp_path):
    """监控字段（评估频率 / 批数 / 采样提示）差异：不影响续训，直接忽略（返回空）。

    评估口径与权重无关——允许独立调整，不必为了改 val 频率而重跑。
    """
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000001.pt"
    save_checkpoint(path, step=1, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)
    loaded = load_checkpoint(path)

    cfg2 = _make_cfg()
    cfg2.model.vocab_size = tok.vocab_size
    cfg2.eval.eval_batches = 8
    cfg2.eval.eval_every = 999
    cfg2.eval.sample_prompts = ["changed"]
    assert assert_matches(loaded, cfg=cfg2, tokenizer=tok) == []

    cfg2.train.lr = 0.02                    # 非监控字段差异仍报错
    with pytest.raises(ValueError, match="lr"):
        assert_matches(loaded, cfg=cfg2, tokenizer=tok)


def test_load_checkpoint_stays_on_cpu_and_restores_target_device(tmp_path):
    """检查点加载始终先落 CPU（防 GPU 双份峰值 OOM），再向目标设备流式恢复。"""
    cfg, tok, model, opt = _make_state()
    path = tmp_path / "step_000002.pt"
    save_checkpoint(path, step=2, model=model, optimizer=opt,
                    data_state={"pos": 0, "epoch": 0}, cfg=cfg, tokenizer=tok)

    loaded = load_checkpoint(path, device="cuda" if torch.cuda.is_available() else "cpu")
    for t in loaded["model"].values():
        assert t.device.type == "cpu"

    if torch.cuda.is_available():
        gpu_model = build_model(cfg.model, compute_dtype=torch.float32).to("cuda")
        gpu_opt = torch.optim.AdamW(gpu_model.parameters(), lr=0.01)
        gpu_model.load_state_dict(loaded["model"])
        gpu_opt.load_state_dict(loaded["optimizer"])
        for k, v in model.state_dict().items():
            assert torch.equal(gpu_model.state_dict()[k].cpu(), v)
        for st in gpu_opt.state.values():
            for val in st.values():
                if torch.is_tensor(val) and val.ndim > 0:
                    assert val.device.type == "cuda"


def _make_loop_omni_cfg(
    *,
    batch_tokens: int = 256,
    micro_batch_size: int = 2,
    sequence_len: int = 32,
    grad_checkpoint: bool = False,
    total_tokens: int = 8192,
    loop_steps: int = 2,
    loop_train_min: int = 0,
    loop_train_max: int = 0,
    loop_train_decay: float = 0.0,
) -> object:
    intent = {
        "name": "ckpt-loop-omni-test",
        "model": {
            "depth": 3, "sequence_len": sequence_len, "aspect_ratio": 16,
            "head_dim": 16, "n_kv_heads": None, "arch": "loop_omni",
            "loop_omni": {
                "prelude_layers": 1, "core_layers": 1, "coda_layers": 1,
                "loop_steps": loop_steps,
                "loop_train_min": loop_train_min,
                "loop_train_max": loop_train_max,
                "loop_train_decay": loop_train_decay,
                "mla_every": 1, "mla_dc": 16, "mla_rope_dim": 16,
                "moe_shared": 1, "moe_shared_dim": 16,
                "moe_routed_pc": 2, "moe_routed_core": 2, "moe_routed_dim": 16,
                "moe_topk": 1, "grad_checkpoint": grad_checkpoint,
            },
        },
        "data": {"kind": "byte", "corpus": "assets/toy-corpus.txt", "val_fraction": 0.2},
        "train": {
            "total_tokens": total_tokens, "batch_tokens": batch_tokens,
            "micro_batch_size": micro_batch_size, "lr": 0.003,
            "warmup_steps": 1, "warmdown_ratio": 0.5, "final_lr_frac": 0.5,
            "grad_clip": 1.0, "weight_decay": 0.1, "log_every": 1,
            "seed": 0, "compute": "bf16", "optimizer": "normuon",
        },
        "eval": {"eval_every": 3, "eval_batches": 1, "sample_every": -1,
                 "sample_prompts": ["hello"]},
        "checkpoint": {"save_every": -1},
    }
    return derive(intent)


def test_assert_matches_exec_equiv_fields_allowed_when_locked(tmp_path):
    """三项硬锁（batch_tokens / rows_per_batch / sequence_len）一致时，放行微批与 grad_checkpoint 差异。"""
    tok = load_tokenizer("byte")
    cfg_saved = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=2, sequence_len=32, grad_checkpoint=False,
    )
    cfg_saved.model.vocab_size = tok.vocab_size
    payload = {
        "config": {
            "name": cfg_saved.name,
            "model": cfg_saved.model.__dict__.copy(),
            "data": cfg_saved.data.__dict__.copy(),
            "train": cfg_saved.train.__dict__.copy(),
            "eval": cfg_saved.eval.__dict__.copy(),
            "checkpoint": cfg_saved.checkpoint.__dict__.copy(),
        },
        "tokenizer": {"kind": "byte", "vocab_size": tok.vocab_size, "fingerprint": str(tok.fingerprint)},
    }
    payload["config"]["model"]["loop_omni"] = dict(cfg_saved.model.loop_omni)

    # 等价变换：B=2,accum=4 -> B=4,accum=2 + grad_checkpoint=True（不进 plan，不改 LR 延长分支）
    cfg_equiv = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=4, sequence_len=32, grad_checkpoint=True,
    )
    cfg_equiv.model.vocab_size = tok.vocab_size
    assert assert_matches(payload, cfg=cfg_equiv, tokenizer=tok) == []

    # 叠加计划延长：仅返回 plan 字段，不混入执行等价字段
    cfg_extend = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=8, sequence_len=32,
        grad_checkpoint=True, total_tokens=16384,
    )
    cfg_extend.model.vocab_size = tok.vocab_size
    plan = assert_matches(payload, cfg=cfg_extend, tokenizer=tok)
    assert len(plan) == 2
    assert all("total_tokens" in d or "num_steps" in d for d in plan)

    # 非白名单字段（如 lr / loop_steps）依然被严格拦截
    cfg_bad_lr = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=4, sequence_len=32, grad_checkpoint=True,
    )
    cfg_bad_lr.model.vocab_size = tok.vocab_size
    cfg_bad_lr.train.lr = 0.01
    with pytest.raises(ValueError, match="lr"):
        assert_matches(payload, cfg=cfg_bad_lr, tokenizer=tok)


def test_assert_matches_exec_equiv_rejects_lock_mismatch():
    """batch_tokens / rows_per_batch / sequence_len 任一不一致时，立即拒绝（含执行等价字段）。"""
    tok = load_tokenizer("byte")
    cfg_saved = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=2, sequence_len=32, grad_checkpoint=False,
    )
    cfg_saved.model.vocab_size = tok.vocab_size
    from src.config import config_to_dict
    payload = {
        "config": config_to_dict(cfg_saved),
        "tokenizer": {"kind": "byte", "vocab_size": tok.vocab_size, "fingerprint": str(tok.fingerprint)},
    }

    # 1. batch_tokens 不一致（256 -> 512）
    cfg_bt = _make_loop_omni_cfg(batch_tokens=512, micro_batch_size=4, sequence_len=32, grad_checkpoint=True)
    cfg_bt.model.vocab_size = tok.vocab_size
    with pytest.raises(ValueError, match="batch_tokens"):
        assert_matches(payload, cfg=cfg_bt, tokenizer=tok)

    # 2. sequence_len 不一致（32 -> 64，即使 batch_tokens 仍为 256，rows_per_batch 变了）
    cfg_seq = _make_loop_omni_cfg(batch_tokens=256, micro_batch_size=4, sequence_len=64, grad_checkpoint=True)
    cfg_seq.model.vocab_size = tok.vocab_size
    with pytest.raises(ValueError, match="sequence_len"):
        assert_matches(payload, cfg=cfg_seq, tokenizer=tok)

    # 3. 人工篡改 rows_per_batch 不一致
    cfg_rows = _make_loop_omni_cfg(batch_tokens=256, micro_batch_size=4, sequence_len=32, grad_checkpoint=True)
    cfg_rows.model.vocab_size = tok.vocab_size
    cfg_rows.train.rows_per_batch = 16
    with pytest.raises(ValueError, match="rows_per_batch"):
        assert_matches(payload, cfg=cfg_rows, tokenizer=tok)


def test_assert_matches_loop_omni_added_defaults_and_rejects_mismatch():
    """旧 v2 loop_omni 快照缺失 loop_train_min/max/decay 时：匹配 0/0/0.0 通过，匹配外推配置拒绝；v1 归档快照亦拒绝。"""
    tok = load_tokenizer("byte")
    cfg_00 = _make_loop_omni_cfg(
        loop_steps=4, loop_train_min=0, loop_train_max=0, loop_train_decay=0.0
    )
    cfg_00.model.vocab_size = tok.vocab_size
    payload = {
        "config": config_to_dict(cfg_00),
        "tokenizer": {"kind": "byte", "vocab_size": tok.vocab_size, "fingerprint": str(tok.fingerprint)},
    }
    # 模拟缺失随机深度新增键的快照：内存补齐 0/0/0.0 不改原字典
    for k in ("loop_train_min", "loop_train_max", "loop_train_decay"):
        del payload["config"]["model"]["loop_omni"][k]

    assert assert_matches(payload, cfg=cfg_00, tokenizer=tok) == []
    for k in ("loop_train_min", "loop_train_max", "loop_train_decay"):
        assert k not in payload["config"]["model"]["loop_omni"]

    cfg_decay = _make_loop_omni_cfg(
        loop_steps=4, loop_train_min=1, loop_train_max=8, loop_train_decay=0.75
    )
    cfg_decay.model.vocab_size = tok.vocab_size
    with pytest.raises(ValueError, match="loop_train_decay"):
        assert_matches(payload, cfg=cfg_decay, tokenizer=tok)

    # 若本地存在归档的 Round-1 (v1) 检查点，v2 22 项配置必须显式拒绝（防止误载不兼容权重）
    root = Path(__file__).resolve().parents[1]
    ckpt_6400 = root / "runs" / "loop-omni-50m-20261215-161533" / "checkpoints" / "step_006400.pt"
    if ckpt_6400.is_file():
        real_payload = load_checkpoint(ckpt_6400)
        tok_64k = load_tokenizer("bpe", root / "assets" / "tokenizer" / "superbpe-64k")
        cfg_base = load_config(root / "archived" / "configs" / "loop-omni-50m.json")
        cfg_base.model.vocab_size = tok_64k.vocab_size
        with pytest.raises(ValueError, match="不一致"):
            assert_matches(real_payload, cfg=cfg_base, tokenizer=tok_64k)


def test_assert_matches_allow_batch_change_for_gpu_topology_switch():
    """allow_batch_change=True 仅在 sequence_len 一致时放行批对齐字段，仍严拒模型/LR/分词器差异。"""
    tok = load_tokenizer("byte")
    cfg_saved = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=2, sequence_len=32, grad_checkpoint=False, total_tokens=8192,
    )
    cfg_saved.model.vocab_size = tok.vocab_size
    payload = {
        "config": config_to_dict(cfg_saved),
        "tokenizer": {"kind": "byte", "vocab_size": tok.vocab_size, "fingerprint": str(tok.fingerprint)},
    }

    cfg_new_bt = _make_loop_omni_cfg(
        batch_tokens=192, micro_batch_size=2, sequence_len=32, grad_checkpoint=True, total_tokens=8064,
    )
    cfg_new_bt.model.vocab_size = tok.vocab_size
    # 默认严格拒绝
    with pytest.raises(ValueError, match="batch_tokens"):
        assert_matches(payload, cfg=cfg_new_bt, tokenizer=tok)

    # 显式开启 allow_batch_change：批对齐字段进 plan，grad_checkpoint 直接忽略
    plan = assert_matches(payload, cfg=cfg_new_bt, tokenizer=tok, allow_batch_change=True)
    assert any("batch_tokens" in d for d in plan)
    assert any("rows_per_batch" in d for d in plan)
    assert not any("grad_checkpoint" in d for d in plan)

    # sequence_len 改变依然严格拒绝
    cfg_bad_seq = _make_loop_omni_cfg(
        batch_tokens=256, micro_batch_size=2, sequence_len=64, grad_checkpoint=True, total_tokens=8192,
    )
    cfg_bad_seq.model.vocab_size = tok.vocab_size
    with pytest.raises(ValueError, match="sequence_len"):
        assert_matches(payload, cfg=cfg_bad_seq, tokenizer=tok, allow_batch_change=True)

    # lr 改变依然严格拒绝
    cfg_bad_lr = _make_loop_omni_cfg(
        batch_tokens=192, micro_batch_size=2, sequence_len=32, grad_checkpoint=True, total_tokens=8064,
    )
    cfg_bad_lr.model.vocab_size = tok.vocab_size
    cfg_bad_lr.train.lr = 0.02
    with pytest.raises(ValueError, match="lr"):
        assert_matches(payload, cfg=cfg_bad_lr, tokenizer=tok, allow_batch_change=True)
