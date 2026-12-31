"""config 模块测试：推导换算与非法配置报错。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.config import (
    ConfigError,
    DEFAULT_LOOP_OMNI_PARAMS,
    DEFAULT_LOOP_OMNI_V4_PARAMS,
    derive,
    load_config,
)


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
        "cfg = src.config.load_config('archived/configs/loop-omni-50m.json')\n"
        "assert cfg.model.arch == 'loop_omni'\n"
        "assert len(cfg.model.loop_omni) == 32\n"
        "assert cfg.model.loop_omni['muon_clip_tau'] == 0.0\n"
        "cfg2 = src.config.load_config('archived/configs/loop-omni-50m-extrap.json')\n"
        "assert cfg2.model.loop_omni['loop_train_min'] == 1\n"
        "assert cfg2.model.loop_omni['loop_train_max'] == 8\n"
        "assert cfg2.model.loop_omni['loop_train_decay'] == 0.75\n"
        "cfg21 = src.config.load_config('archived/configs/loop-omni-50m-v0.2.1.json')\n"
        "assert len(cfg21.model.loop_omni) == 32 and cfg21.model.loop_omni['pkm_grid'] == 128\n"
        "cfg21_15b = src.config.load_config('archived/configs/loop-omni-50m-v0.2.1-1.5b.json')\n"
        "assert cfg21_15b.train.num_steps == 46000 and cfg21_15b.model.loop_omni['pkm_grid'] == 128\n"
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


def test_loop_omni_v2_config_whitelist_and_boundary_validation():
    """校验 DEFAULT_LOOP_OMNI_PARAMS (32 项)、50M/v0.2.1 配置、WebUI 同步与全部 32 项边界校验。"""
    expected_keys = {
        "prelude_layers", "core_layers", "coda_layers",
        "loop_steps", "loop_train_min", "loop_train_max", "loop_train_decay",
        "mla_every", "mla_dc", "mla_rope_dim",
        "moe_shared", "moe_shared_dim", "moe_routed_pc", "moe_routed_core",
        "moe_routed_dim", "moe_topk",
        "tie_embeddings", "grad_checkpoint",
        "muon_clip_tau", "router_bias_lr", "core_lr_scale", "infi_beta",
        "loop_train_peak", "anchor_orth_decay", "infi_unit_d1",
        "moe_core_shared_dim", "moe_core_routed_dim", "moe_core_unnorm_gate",
        "pkm_grid", "pkm_val_dim", "pkm_topk", "pkm_bias_lr",
    }
    assert len(DEFAULT_LOOP_OMNI_PARAMS) == 32
    assert set(DEFAULT_LOOP_OMNI_PARAMS) == expected_keys
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_min"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_max"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_decay"] == 0.0
    assert DEFAULT_LOOP_OMNI_PARAMS["muon_clip_tau"] == 0.0
    assert DEFAULT_LOOP_OMNI_PARAMS["router_bias_lr"] == pytest.approx(0.002)
    assert DEFAULT_LOOP_OMNI_PARAMS["core_lr_scale"] == pytest.approx(0.5)
    assert DEFAULT_LOOP_OMNI_PARAMS["infi_beta"] == pytest.approx(0.9)
    assert DEFAULT_LOOP_OMNI_PARAMS["loop_train_peak"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["anchor_orth_decay"] == 0.0
    assert DEFAULT_LOOP_OMNI_PARAMS["infi_unit_d1"] is False
    assert DEFAULT_LOOP_OMNI_PARAMS["moe_core_shared_dim"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["moe_core_routed_dim"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["moe_core_unnorm_gate"] is False
    assert DEFAULT_LOOP_OMNI_PARAMS["pkm_grid"] == 0
    assert DEFAULT_LOOP_OMNI_PARAMS["pkm_val_dim"] == 384
    assert DEFAULT_LOOP_OMNI_PARAMS["pkm_topk"] == 8
    assert DEFAULT_LOOP_OMNI_PARAMS["pkm_bias_lr"] == pytest.approx(0.005)

    root = Path(__file__).resolve().parents[1]
    archived_cfg = root / "archived" / "configs"
    raw_base = json.loads((archived_cfg / "loop-omni-50m.json").read_text(encoding="utf-8"))
    raw_extrap = json.loads((archived_cfg / "loop-omni-50m-extrap.json").read_text(encoding="utf-8"))
    raw_v21 = json.loads((archived_cfg / "loop-omni-50m-v0.2.1.json").read_text(encoding="utf-8"))
    raw_v21_15b = json.loads((archived_cfg / "loop-omni-50m-v0.2.1-1.5b.json").read_text(encoding="utf-8"))
    assert set(raw_base["model"]["loop_omni"]) <= expected_keys
    assert set(raw_extrap["model"]["loop_omni"]) <= expected_keys
    assert set(raw_v21["model"]["loop_omni"]) == expected_keys
    assert set(raw_v21_15b["model"]["loop_omni"]) == expected_keys

    base_cfg = load_config(archived_cfg / "loop-omni-50m.json")
    assert base_cfg.model.loop_omni["loop_steps"] == 4
    assert base_cfg.model.loop_omni["loop_train_min"] == 0
    assert base_cfg.model.loop_omni["loop_train_max"] == 0
    assert base_cfg.model.loop_omni["loop_train_decay"] == pytest.approx(0.0)
    assert base_cfg.model.loop_omni["grad_checkpoint"] is True
    assert base_cfg.model.loop_omni["muon_clip_tau"] == pytest.approx(0.0)

    extrap_cfg = load_config(archived_cfg / "loop-omni-50m-extrap.json")
    assert extrap_cfg.name == "loop-omni-50m-extrap"
    assert extrap_cfg.model.loop_omni["loop_steps"] == 4
    assert extrap_cfg.model.loop_omni["loop_train_min"] == 1
    assert extrap_cfg.model.loop_omni["loop_train_max"] == 8
    assert extrap_cfg.model.loop_omni["loop_train_decay"] == pytest.approx(0.75)
    assert extrap_cfg.model.loop_omni["grad_checkpoint"] is True
    assert extrap_cfg.model.loop_omni["muon_clip_tau"] == pytest.approx(0.0)
    assert extrap_cfg.train.total_tokens == base_cfg.train.total_tokens
    assert extrap_cfg.train.micro_batch_size == base_cfg.train.micro_batch_size
    assert extrap_cfg.train.seed == base_cfg.train.seed

    v21_cfg = load_config(archived_cfg / "loop-omni-50m-v0.2.1.json")
    assert v21_cfg.name == "loop-omni-50m-v0.2.1"
    assert v21_cfg.model.loop_omni["loop_train_peak"] == 4
    assert v21_cfg.model.loop_omni["anchor_orth_decay"] == pytest.approx(0.55)
    assert v21_cfg.model.loop_omni["infi_unit_d1"] is True
    assert v21_cfg.model.loop_omni["moe_core_shared_dim"] == 512
    assert v21_cfg.model.loop_omni["moe_core_routed_dim"] == 128
    assert v21_cfg.model.loop_omni["moe_core_unnorm_gate"] is True
    assert v21_cfg.model.loop_omni["pkm_grid"] == 128
    assert v21_cfg.model.loop_omni["pkm_val_dim"] == 384
    assert v21_cfg.model.loop_omni["pkm_topk"] == 8
    assert v21_cfg.train.micro_batch_size == 4

    v21_15b_cfg = load_config(archived_cfg / "loop-omni-50m-v0.2.1-1.5b.json")
    assert v21_15b_cfg.name == "loop-omni-50m-v0.2.1-1.5b"
    assert v21_15b_cfg.model.loop_omni == v21_cfg.model.loop_omni
    assert v21_15b_cfg.train.num_steps == 46000
    assert v21_15b_cfg.train.micro_batch_size == 4

    # WebUI DEFAULT_LOOP_OMNI 与后端 32 项白名单完全同步
    drawer_js = (root / "webui" / "train-drawer.js").read_text(encoding="utf-8")
    start_marker = "const DEFAULT_LOOP_OMNI = {"
    s_idx = drawer_js.index(start_marker) + len(start_marker)
    e_idx = drawer_js.index("};", s_idx)
    js_keys = {
        ln.split(":", 1)[0].strip()
        for ln in drawer_js[s_idx:e_idx].splitlines()
        if ":" in ln and not ln.strip().startswith("//")
    }
    assert js_keys == expected_keys

    # 已砍掉的 v0.1.0 字段一律被严格白名单拒绝
    for legacy_key, legacy_val in (
        ("gdla_group", 4),
        ("use_plan_slots", False),
        ("plan_chunk_size", 32),
        ("plan_slots", 4),
        ("plan_dim", 64),
        ("use_mtp", False),
        ("mtp_weight", 0.1),
        ("stars_weight", 0.0),
        ("voi_weight", 0.0),
        ("tau_default", 0.5),
        ("adamw_lr_scale", 0.125),
        ("adamw_embed_scale", 0.125),
        ("adamw_eps", 1e-8),
        ("bias_clamp", 2.0),
        ("rope_base", 10000.0),
        ("core_nope_alternating", True),
    ):
        bad = json.loads(json.dumps(raw_base))
        bad["model"]["loop_omni"][legacy_key] = legacy_val
        with pytest.raises(ConfigError, match="未知字段"):
            derive(bad)

    # 边界合法用例
    for patch in (
        {"loop_train_min": 4, "loop_train_max": 4, "loop_train_decay": 0.0},
        {"loop_train_min": 1, "loop_train_max": 8, "loop_train_peak": 4, "loop_train_decay": 0.72},
        {"anchor_orth_decay": 0.55, "infi_unit_d1": True, "moe_core_shared_dim": 64, "moe_core_routed_dim": 32, "moe_core_unnorm_gate": True},
        {"pkm_grid": 16, "pkm_val_dim": 64, "pkm_topk": 8, "pkm_bias_lr": 0.0},
        {"mla_rope_dim": 0, "moe_shared": 0, "muon_clip_tau": 0.0, "router_bias_lr": 0.0},
        {"core_lr_scale": 2.0, "infi_beta": 1.0, "muon_clip_tau": 100},
    ):
        ok = json.loads(json.dumps(raw_base))
        ok["model"]["loop_omni"].update(patch)
        derive(ok)

    # 全部 32 项非法值与越界均须抛出 ConfigError
    invalid_cases = [
        {"loop_train_peak": -1},
        {"loop_train_peak": 4},  # 未设置随机衰减分布
        {"loop_train_min": 1, "loop_train_max": 8, "loop_train_decay": 0.72, "loop_train_peak": 9},
        {"anchor_orth_decay": -0.1},
        {"anchor_orth_decay": 1.0},
        {"moe_core_shared_dim": 24},
        {"moe_core_routed_dim": 24},
        {"pkm_grid": -1},
        {"pkm_grid": 4},  # >0 时须 >= 8
        {"pkm_val_dim": 24},
        {"pkm_topk": 7},
        {"pkm_grid": 8, "pkm_topk": 130},  # > 2 * 8^2
        {"pkm_bias_lr": -0.01},
        {"prelude_layers": 0, "core_layers": 8},
        {"core_layers": 0, "coda_layers": 8},
        {"coda_layers": 0, "prelude_layers": 8},
        {"prelude_layers": 5},  # 层数之和 != depth(12)
        {"loop_steps": 0},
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
        {"loop_train_decay": float("nan")},
        {"loop_train_decay": 0.75},  # 未设置 [min, max]
        {"loop_train_min": 4, "loop_train_max": 4, "loop_train_decay": 0.75},  # min == max 不构成分布
        {"mla_every": 0},
        {"mla_dc": 0},
        {"mla_dc": 24},
        {"mla_rope_dim": -16},
        {"mla_rope_dim": 24},
        {"moe_shared": -1},
        {"moe_shared_dim": 0},
        {"moe_shared_dim": 24},
        {"moe_routed_dim": 0},
        {"moe_routed_dim": 24},
        {"moe_topk": 0},
        {"moe_routed_pc": 1, "moe_topk": 2},
        {"moe_routed_core": 1, "moe_topk": 2},
        {"tie_embeddings": 1},
        {"grad_checkpoint": "true"},
        {"muon_clip_tau": -1.0},
        {"muon_clip_tau": float("inf")},
        {"muon_clip_tau": True},
        {"router_bias_lr": -0.001},
        {"router_bias_lr": float("nan")},
        {"core_lr_scale": 0.0},
        {"core_lr_scale": -0.5},
        {"core_lr_scale": 2.1},
        {"infi_beta": 0.0},          # 必须严格 > 0
        {"infi_beta": -0.1},
        {"infi_beta": 1.01},
    ]
    for patch in invalid_cases:
        bad = json.loads(json.dumps(raw_base))
        bad["model"]["loop_omni"].update(patch)
        with pytest.raises(ConfigError):
            derive(bad)


def test_platform_version_independent_from_loop_omni_model_version():
    """校验平台版本 (0.19.2) 与控制台 server_version 独立于 Loop-Omni 模型版本标签 (0.2.1)，且控制台不导入 torch。"""
    root = Path(__file__).resolve().parents[1]
    script = (
        "import sys, src.dashboard\n"
        "assert src.dashboard.DashboardHandler.server_version == 'ModelTrainingConsole/0.6', src.dashboard.DashboardHandler.server_version\n"
        "assert 'torch' not in sys.modules, f'unexpected torch import: {list(k for k in sys.modules if k.startswith(\"torch\"))}'\n"
        "import tomllib, pathlib\n"
        "meta = tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))\n"
        "assert meta['project']['version'] == '0.19.2', meta['project']['version']\n"
        "import src.legacy.loop_omni\n"
        "assert src.legacy.loop_omni.LOOP_OMNI_VERSION == '0.2.1', src.legacy.loop_omni.LOOP_OMNI_VERSION\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"


def test_loop_omni_v4_defaults_ckpt_mode_kda_and_webui_sync():
    """校验 v0.4.0 默认值（含 l2_page_min_slots=4、32/0.005、kp=1.0）、4 份活跃配置 JSON、ckpt_mode='kda' 及 WebUI 表单同步。"""
    import src.train as train_mod

    assert DEFAULT_LOOP_OMNI_V4_PARAMS["prelude_layers"] == 3
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["core_layers"] == 4
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["coda_layers"] == 1
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["l2_page_min_slots"] == 4
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["l2_page_max_slots"] == 32
    assert DEFAULT_LOOP_OMNI_V4_PARAMS["page_rand_open_prob"] == pytest.approx(0.005)
    for kp_key in ("loop_kp", "slot_kp", "page_kp", "bw_kp"):
        assert DEFAULT_LOOP_OMNI_V4_PARAMS[kp_key] == pytest.approx(1.0)

    def _v4_intent(ckpt_mode: str = "none", **extra_v4) -> dict:
        intent = _intent()
        v4_sub = {
            "prelude_layers": 3,
            "core_layers": 4,
            "coda_layers": 1,
            "ckpt_mode": ckpt_mode,
        }
        v4_sub.update(extra_v4)
        intent["model"] = {
            "arch": "loop_omni_v4",
            "depth": 8,
            "sequence_len": 128,
            "aspect_ratio": 32,
            "head_dim": 64,
            "n_kv_heads": None,
            "loop_omni_v4": v4_sub,
        }
        return intent

    cfg_default = derive(_v4_intent())
    assert cfg_default.model.loop_omni_v4["prelude_layers"] == 3
    assert cfg_default.model.loop_omni_v4["core_layers"] == 4
    assert cfg_default.model.loop_omni_v4["coda_layers"] == 1
    assert cfg_default.model.loop_omni_v4["l2_page_min_slots"] == 4
    assert cfg_default.model.loop_omni_v4["l2_page_max_slots"] == 32
    assert cfg_default.model.loop_omni_v4["page_rand_open_prob"] == pytest.approx(0.005)
    for kp_key in ("loop_kp", "slot_kp", "page_kp", "bw_kp"):
        assert cfg_default.model.loop_omni_v4[kp_key] == pytest.approx(1.0)

    # 校验 3+4+1 / 2+4+2 / 2+5+1 放宽边界（prelude>=2, core>=2, coda>=1）
    cfg_242 = derive(_v4_intent(prelude_layers=2, core_layers=4, coda_layers=2))
    assert (
        cfg_242.model.loop_omni_v4["prelude_layers"],
        cfg_242.model.loop_omni_v4["core_layers"],
        cfg_242.model.loop_omni_v4["coda_layers"],
    ) == (2, 4, 2)
    with pytest.raises(ConfigError, match="coda_layers"):
        derive(_v4_intent(prelude_layers=4, core_layers=4, coda_layers=0))
    with pytest.raises(ConfigError, match="prelude_layers"):
        derive(_v4_intent(prelude_layers=1, core_layers=5, coda_layers=2))
    with pytest.raises(ConfigError, match="core_layers"):
        derive(_v4_intent(prelude_layers=5, core_layers=1, coda_layers=2))

    # 校验 1 <= l2_page_min_slots <= l2_page_max_slots
    cfg_eq = derive(_v4_intent(l2_page_min_slots=32, l2_page_max_slots=32))
    assert cfg_eq.model.loop_omni_v4["l2_page_min_slots"] == 32
    cfg_one = derive(_v4_intent(l2_page_min_slots=1, l2_page_max_slots=4))
    assert cfg_one.model.loop_omni_v4["l2_page_min_slots"] == 1
    with pytest.raises(ConfigError, match="l2_page_min_slots"):
        derive(_v4_intent(l2_page_min_slots=0))
    with pytest.raises(ConfigError, match="l2_page_min_slots"):
        derive(_v4_intent(l2_page_min_slots=33, l2_page_max_slots=32))
    with pytest.raises(ConfigError, match="l2_page_min_slots"):
        derive(_v4_intent(l2_page_min_slots=True))

    for mode in ("none", "kda", "all", "deep3", "kda+deep3"):
        c = derive(_v4_intent(mode))
        assert c.model.loop_omni_v4["ckpt_mode"] == mode

    with pytest.raises(ConfigError, match="ckpt_mode"):
        derive(_v4_intent("invalid_mode"))

    # 全部 4 份现役 configs/*.json 均通过 load_config()，且 3 份 v0.4.0 JSON 同步 l2_page_min_slots=4 与 kp=1.0
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs" / "smoke-d4.json").model.arch == "gpt"
    for cfg_name in (
        "loop-omni-200m-v0.4.0-20b.json",
        "loop-omni-200m-v0.4.0-smoke.json",
        "loop-omni-50m-v0.4.0-local.json",
    ):
        c_file = load_config(root / "configs" / cfg_name)
        assert c_file.model.loop_omni_v4["prelude_layers"] == 3, cfg_name
        assert c_file.model.loop_omni_v4["core_layers"] == 4, cfg_name
        assert c_file.model.loop_omni_v4["coda_layers"] == 1, cfg_name
        assert c_file.model.loop_omni_v4["l2_page_min_slots"] == 4, cfg_name
        assert c_file.model.loop_omni_v4["l2_page_max_slots"] == 32, cfg_name
        for kp_key in ("loop_kp", "slot_kp", "page_kp", "bw_kp"):
            assert c_file.model.loop_omni_v4[kp_key] == pytest.approx(1.0), f"{cfg_name}: {kp_key}"

    # train._resolve_ckpt_mode 放行 loop_omni_v4 + ckpt_mode="kda"
    cfg_kda, resolved_mode = train_mod._resolve_ckpt_mode(cfg_default, None, "kda")
    assert resolved_mode == "kda"
    assert cfg_kda.model.loop_omni_v4["ckpt_mode"] == "kda"
    assert cfg_kda.model.loop_omni_v4["grad_checkpoint"] is True

    # WebUI DEFAULT_LOOP_OMNI_V4 与后端白名单、默认值及 ckpt_mode='kda' 完全同步
    drawer_js = (root / "webui" / "train-drawer.js").read_text(encoding="utf-8")
    start_marker = "const DEFAULT_LOOP_OMNI_V4 = {"
    s_idx = drawer_js.index(start_marker) + len(start_marker)
    e_idx = drawer_js.index("};", s_idx)
    block = drawer_js[s_idx:e_idx]
    js_keys = {
        ln.split(":", 1)[0].strip()
        for ln in block.splitlines()
        if ":" in ln and not ln.strip().startswith("//")
    }
    assert js_keys == set(DEFAULT_LOOP_OMNI_V4_PARAMS)
    assert "prelude_layers: 3," in block
    assert "core_layers: 4," in block
    assert "coda_layers: 1," in block
    assert "l2_page_min_slots: 4," in block
    assert "l2_page_max_slots: 32," in block
    assert "page_rand_open_prob: 0.005," in block
    assert '{ key: "coda_layers", label: "后置层数 (coda_layers)", type: "int", min: 1 }' in drawer_js
    for kp_key in ("loop_kp", "slot_kp", "page_kp", "bw_kp"):
        assert f"{kp_key}: 1.0," in block
    assert '"kda"' in drawer_js[drawer_js.index("LOOP_V4_VALID_CKPT_MODES"):drawer_js.index("LOOP_V4_VALID_CKPT_MODES") + 120]
