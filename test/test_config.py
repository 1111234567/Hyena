"""config 模块测试：推导换算与非法配置报错。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import ConfigError, DEFAULT_LOOP_OMNI_PARAMS, derive, load_config


def _intent() -> dict:
    return {
        "name": "t",
        "model": {"depth": 4, "sequence_len": 512, "aspect_ratio": 64,
                  "head_dim": 128, "n_kv_heads": None},
        "data": {"kind": "byte", "corpus": "x.txt", "val_fraction": 0.02},
        "train": {"total_tokens": 65536, "batch_tokens": 8192, "micro_batch_size": 4,
                  "lr": 0.003, "warmup_steps": 2, "warmdown_ratio": 0.5,
                  "final_lr_frac": 0.05, "grad_clip": 1.0, "weight_decay": 0.1,
                  "log_every": 2, "seed": 0, "compute": "bf16"},
        "eval": {"eval_every": 5, "eval_batches": 2, "sample_every": 10,
                 "sample_prompts": ["a"]},
        "checkpoint": {"save_every": -1},
    }


def test_derive_basic():
    cfg = derive(_intent())
    assert cfg.model.n_embd == 256
    assert cfg.model.n_head == 2
    assert cfg.model.n_head_kv == 2
    assert cfg.train.num_steps == 8
    assert cfg.train.rows_per_batch == 16
    assert cfg.train.grad_accum_steps == 4


def test_derive_gqa():
    intent = _intent()
    intent["model"]["depth"] = 8       # n_embd=512，n_head=4
    intent["model"]["n_kv_heads"] = 2
    cfg = derive(intent)
    assert cfg.model.n_head == 4
    assert cfg.model.n_head_kv == 2


def test_missing_field():
    intent = _intent()
    del intent["train"]["lr"]
    with pytest.raises(ConfigError, match="lr"):
        derive(intent)


def test_compute_defaults_bf16_when_missing():
    """compute 为后期新增字段：旧版本文档缺该字段时按 bf16 解（值非法仍报错）。"""
    intent = _intent()
    del intent["train"]["compute"]
    cfg = derive(intent)
    assert cfg.train.compute == "bf16"
    intent["train"]["compute"] = "fp4"
    with pytest.raises(ConfigError, match="compute"):
        derive(intent)


def test_unknown_field():
    intent = _intent()
    intent["model"]["widht"] = 512
    with pytest.raises(ConfigError, match="未知字段"):
        derive(intent)


def test_bad_type():
    intent = _intent()
    intent["train"]["micro_batch_size"] = "4"
    with pytest.raises(ConfigError, match="micro_batch_size"):
        derive(intent)


def test_bool_is_not_int():
    intent = _intent()
    intent["model"]["depth"] = True
    with pytest.raises(ConfigError, match="depth"):
        derive(intent)


def test_bad_divisibility():
    intent = _intent()
    intent["train"]["batch_tokens"] = 8000   # 不能被 sequence_len(512) 整除
    with pytest.raises(ConfigError, match="batch_tokens"):
        derive(intent)


def test_bad_kv_heads():
    intent = _intent()
    intent["model"]["n_kv_heads"] = 3        # n_head=2，超出范围
    with pytest.raises(ConfigError, match="n_kv_heads"):
        derive(intent)


def test_load_from_file(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(_intent(), ensure_ascii=False), encoding="utf-8")
    cfg = load_config(p)
    assert cfg.name == "t"


def test_load_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="不存在"):
        load_config(tmp_path / "nope.json")


def test_int_accepted_for_float():
    """JSON 的 1 与 1.0 不可区分：float 字段接受 int 并转为 float。"""
    intent = _intent()
    intent["train"]["grad_clip"] = 1
    intent["train"]["weight_decay"] = 0
    cfg = derive(intent)
    assert cfg.train.grad_clip == 1.0
    assert isinstance(cfg.train.grad_clip, float)
    assert cfg.train.weight_decay == 0.0
    assert isinstance(cfg.train.weight_decay, float)


def test_bool_not_accepted_for_float():
    intent = _intent()
    intent["train"]["grad_clip"] = True
    with pytest.raises(ConfigError, match="grad_clip"):
        derive(intent)


def test_dashboard_and_loop_omni_config_do_not_import_torch():
    """控制台校验/加载 loop_omni 配置不得把 torch（及数 GB CUDA DLL）拉进进程。"""
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys, src.dashboard, src.config\n"
        "cfg = src.config.load_config('configs/loop-omni-50m.json')\n"
        "assert cfg.model.arch == 'loop_omni'\n"
        "cfg2 = src.config.load_config('configs/loop-omni-50m-extrap.json')\n"
        "assert cfg2.model.loop_omni['loop_train_min'] == 1\n"
        "assert cfg2.model.loop_omni['loop_train_decay'] == 0.78\n"
        "assert cfg2.model.loop_omni['voi_weight'] == 0.1\n"
        "assert 'torch' not in sys.modules, f'unexpected torch import: {list(k for k in sys.modules if k.startswith(\"torch\"))}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


def test_loop_omni_random_depth_and_stars_config_validation():
    """校验 DEFAULT_LOOP_OMNI_PARAMS (38 项)、50M extrap 几何递减+VoI 配置及非法拒绝。"""
    assert len(DEFAULT_LOOP_OMNI_PARAMS) == 38
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_min"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_max"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_decay"] == 0.0
    assert DEFAULT_LOOP_OMNI_PARAMS["voi_weight"] == 0.0

    root = Path(__file__).resolve().parents[1]
    base_cfg = load_config(root / "configs" / "loop-omni-50m.json")
    assert base_cfg.model.loop_omni["loop_train_min"] == 0
    assert base_cfg.model.loop_omni["loop_train_max"] == 0
    assert base_cfg.model.loop_omni["loop_train_decay"] == pytest.approx(0.0)
    assert base_cfg.model.loop_omni["voi_weight"] == pytest.approx(0.0)
    assert base_cfg.model.loop_omni["stars_weight"] == pytest.approx(0.0)

    extrap_cfg = load_config(root / "configs" / "loop-omni-50m-extrap.json")
    assert extrap_cfg.name == "loop-omni-50m-extrap"
    assert extrap_cfg.model.loop_omni["loop_steps"] == 4
    assert extrap_cfg.model.loop_omni["loop_train_min"] == 1
    assert extrap_cfg.model.loop_omni["loop_train_max"] == 16
    assert extrap_cfg.model.loop_omni["loop_train_decay"] == pytest.approx(0.78)
    assert extrap_cfg.model.loop_omni["stars_weight"] == pytest.approx(0.01)
    assert extrap_cfg.model.loop_omni["voi_weight"] == pytest.approx(0.1)
    assert extrap_cfg.train.total_tokens == base_cfg.train.total_tokens
    assert extrap_cfg.train.micro_batch_size == base_cfg.train.micro_batch_size
    assert extrap_cfg.train.seed == base_cfg.train.seed

    raw_base = json.loads((root / "configs" / "loop-omni-50m.json").read_text(encoding="utf-8"))

    # 边界合法：均匀下 min == loop_steps == max
    eq_case = json.loads(json.dumps(raw_base))
    eq_case["model"]["loop_omni"]["loop_train_min"] = 4
    eq_case["model"]["loop_omni"]["loop_train_max"] = 4
    derive(eq_case)

    # 非法区间与非法值均须抛出 ConfigError
    invalid_cases = [
        {"loop_train_min": 5, "loop_train_max": 6},   # min > loop_steps(4)
        {"loop_train_min": 2, "loop_train_max": 3},   # max < loop_steps(4)
        {"loop_train_min": 0, "loop_train_max": 6},   # 仅设置 max -> min=0 违反 >=1
        {"loop_train_min": 2, "loop_train_max": 0},   # 仅设置 min -> max=0 违反 >=loop_steps
        {"loop_train_min": -1, "loop_train_max": 6},
        {"loop_train_min": 2, "loop_train_max": -1},
        {"loop_train_min": True, "loop_train_max": 6},
        {"loop_train_decay": -0.1},
        {"loop_train_decay": 1.0},   # 必须 < 1.0
        {"loop_train_decay": True},
        {"loop_train_decay": 0.78},  # 未设置 [min, max]
        {"loop_train_min": 4, "loop_train_max": 4, "loop_train_decay": 0.78},  # min == max 不构成分布
        {"voi_weight": -0.05},
        {"voi_weight": True},
        {"stars_weight": -0.01},
    ]
    for patch in invalid_cases:
        bad = json.loads(json.dumps(raw_base))
        bad["model"]["loop_omni"].update(patch)
        with pytest.raises(ConfigError):
            derive(bad)
