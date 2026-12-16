"""对比数据组装测试：序列提取、摘要、配置差异（纯函数）。"""
from __future__ import annotations

from src.compare import (build_comparison, config_diff, parse_params_from_stdout,
                         series_of, summarize_run)


def _metrics():
    return [
        {"event": "step", "step": 1, "loss": 5.0, "dt_s": 0.1, "t": 0.1},
        {"event": "step", "step": 2, "loss": 4.0, "dt_s": 0.1, "t": 0.2},
        {"event": "eval", "step": 2, "val_bpb": 3.0, "t": 0.25},
    ]


def _config(**over):
    cfg = {
        "name": "x",
        "model": {"depth": 2, "sequence_len": 32},
        "train": {"batch_tokens": 256, "lr": 0.003},
        "data": {"kind": "byte", "corpus": "a.txt", "tokenizer_dir": None},
    }
    for key, value in over.items():
        cfg["train"][key] = value
    return cfg


def test_series_of():
    s = series_of(_metrics())
    assert s["loss"] == [[1, 5.0], [2, 4.0]]
    assert s["bpb"] == [[2, 3.0]]
    assert series_of([]) == {"loss": [], "bpb": []}


def test_parse_params():
    assert parse_params_from_stdout("前文 模型参数 3,277,312（推导基准 1） 后文") == 3277312
    assert parse_params_from_stdout("无此内容") is None
    assert parse_params_from_stdout("") is None


def test_summarize_run():
    s = summarize_run("r1", _metrics(), _config(),
                      "[16:28:46] 模型参数 3,277,312（推导基准 1）")
    assert s["final_loss"] == 4.0
    assert s["final_bpb"] == 3.0
    assert s["steps"] == 2
    assert s["params"] == 3277312
    assert abs(s["avg_tok_per_sec"] - (2 * 256) / 0.2) < 1e-9
    assert s["train_time_s"] == 0.2
    assert s["corpus"] == "a.txt"
    assert s["tokenizer"] == "byte"   # kind=byte 时无 tokenizer_dir

    s2 = summarize_run("r2", _metrics(), None, "")
    assert s2["params"] is None
    assert s2["avg_tok_per_sec"] is None
    assert s2["tokenizer"] is None


def test_summarize_run_resumed_train_time_and_fallback():
    """续训 run 跨天挂起时 train_time_s 累计 dt_s（与 dashboard 一致）；无 dt_s 时兜底 last_t。"""
    resumed = [
        {"event": "step", "step": 1, "loss": 5.0, "dt_s": 50.24, "t": 50.24},
        {"event": "exit", "reason": "stopped", "t": 51.0},
        {"event": "resume", "step": 1, "t": 500000.0},
        {"event": "step", "step": 2, "loss": 4.2, "dt_s": 49.82, "t": 583200.0},
        {"event": "eval", "step": 2, "val_bpb": 2.1, "t": 583210.0},
    ]
    s = summarize_run("resumed-run", resumed, _config())
    assert s["train_time_s"] == 100.1   # round(50.24 + 49.82, 1)，而非墙钟 583210.0

    # 无 dt_s（total_dt == 0）→ 兜底 last_t
    no_dt = [
        {"event": "step", "step": 1, "loss": 5.0, "t": 12.5},
        {"event": "eval", "step": 1, "val_bpb": 3.0, "t": 15.0},
    ]
    s_fb = summarize_run("no-dt", no_dt, _config())
    assert s_fb["train_time_s"] == 15.0

    # 空 metrics → None
    assert summarize_run("empty", [], None)["train_time_s"] is None


def test_config_diff_only_lists_differences():
    diff = config_diff([_config(lr=0.003), _config(lr=0.02)])
    assert [d["key"] for d in diff] == ["train.lr"]
    assert diff[0]["values"] == [0.003, 0.02]

    # 相同配置 → 无差异项；嵌套展平后用点路径
    assert config_diff([_config(), _config()]) == []

    diff3 = config_diff([_config(), _config(), None])
    keys = [d["key"] for d in diff3]
    assert keys == ["data.corpus", "data.kind", "model.depth", "model.sequence_len",
                    "name", "train.batch_tokens", "train.lr"]


def test_build_comparison():
    payload = build_comparison([
        {"name": "a", "metrics": _metrics(), "config": _config(lr=0.003),
         "stdout_head": "模型参数 1,000"},
        {"name": "b", "metrics": _metrics(), "config": _config(lr=0.02),
         "stdout_head": "模型参数 2,000"},
    ])
    assert [r["name"] for r in payload["runs"]] == ["a", "b"]
    assert payload["runs"][0]["summary"]["params"] == 1000
    assert payload["runs"][1]["summary"]["params"] == 2000
    assert [s["name"] for s in payload["series"]["loss"]] == ["a", "b"]
    assert [d["key"] for d in payload["diff"]] == ["train.lr"]
