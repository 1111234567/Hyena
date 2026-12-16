"""对比数据组装：多 run 的指标序列、摘要与配置差异（纯函数，IO 由调用方提供）。

数据契约（见主文档「控制台」节的对比段）：
- series：{loss: [{name, points: [[step, value]]}], bpb: [...]}（按步数值直接绘制，不重采样）；
- runs：每项含 name / 摘要（终值、步数、时长、吞吐、参数量、数据源与词表）/ config；
- diff：配置字段级差异（嵌套展平为 model.depth 形态；仅列不同项）。
"""
from __future__ import annotations

import re
from typing import Any

_PARAMS_RE = re.compile(r"模型参数 ([\d,]+)")


def series_of(metrics: list[dict]) -> dict:
    """从 metrics 记录提取叠加曲线数据：loss（逐步）与 bpb（评估点）。"""
    loss: list[list] = []
    bpb: list[list] = []
    for m in metrics:
        if m.get("event") == "step" and m.get("loss") is not None:
            loss.append([m.get("step"), m.get("loss")])
        elif m.get("event") == "eval" and m.get("val_bpb") is not None:
            bpb.append([m.get("step"), m.get("val_bpb")])
    return {"loss": loss, "bpb": bpb}


def parse_params_from_stdout(text: str) -> int | None:
    """从 stdout 文本解析模型参数量（训练启动行「模型参数 N」）。"""
    m = _PARAMS_RE.search(text or "")
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def summarize_run(name: str, metrics: list[dict], config: dict | None,
                  stdout_head: str = "") -> dict:
    """单 run 摘要：终值、步数、时长、平均吞吐、参数量、数据源与词表。"""
    last_step = None
    last_loss = None
    last_bpb = None
    total_dt = 0.0
    last_t = None
    for m in metrics:
        t = m.get("t")
        if isinstance(t, (int, float)) and not isinstance(t, bool):
            last_t = t
        if m.get("event") == "step":
            if m.get("step") is not None:
                last_step = m["step"]
            if m.get("loss") is not None:
                last_loss = m["loss"]
            dt = m.get("dt_s")
            if isinstance(dt, (int, float)) and not isinstance(dt, bool):
                total_dt += float(dt)
        elif m.get("event") == "eval" and m.get("val_bpb") is not None:
            last_bpb = m["val_bpb"]

    train_cfg = (config or {}).get("train") or {}
    data_cfg = (config or {}).get("data") or {}
    batch_tokens = train_cfg.get("batch_tokens")
    avg_tok_s = None
    if last_step and batch_tokens and total_dt > 0:
        avg_tok_s = (last_step * batch_tokens) / total_dt

    train_time_s = round(total_dt, 1) if total_dt > 0 else last_t

    return {
        "name": name,
        "final_bpb": last_bpb,
        "final_loss": last_loss,
        "steps": last_step,
        "train_time_s": train_time_s,
        "avg_tok_per_sec": avg_tok_s,
        "params": parse_params_from_stdout(stdout_head),
        "corpus": data_cfg.get("corpus"),
        "tokenizer": data_cfg.get("tokenizer_dir") or data_cfg.get("kind"),
    }


def _flatten(d: Any, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(d, dict):
        for key, value in d.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                out.update(_flatten(value, f"{path}."))
            else:
                out[path] = value
    return out


def config_diff(configs: list[dict | None]) -> list[dict]:
    """配置字段级差异（展平嵌套；仅列不同项）；值按输入顺序对齐。"""
    flats = [_flatten(c or {}) for c in configs]
    keys = sorted({k for f in flats for k in f})
    diff = []
    for key in keys:
        values = [f.get(key) for f in flats]
        if any(v != values[0] for v in values):
            diff.append({"key": key, "values": values})
    return diff


def build_comparison(entries: list[dict]) -> dict:
    """组装对比数据。

    entries：每项为 {name, metrics, config | None, stdout_head}。
    返回：{runs: [{name, summary, config}], series: {loss: [...], bpb: [...]}, diff: [...]}。
    """
    runs = []
    series = {"loss": [], "bpb": []}
    for e in entries:
        metrics = e.get("metrics") or []
        config = e.get("config")
        runs.append({
            "name": e["name"],
            "summary": summarize_run(e["name"], metrics, config,
                                     e.get("stdout_head") or ""),
            "config": config,
        })
        s = series_of(metrics)
        series["loss"].append({"name": e["name"], "points": s["loss"]})
        series["bpb"].append({"name": e["name"], "points": s["bpb"]})
    return {
        "runs": runs,
        "series": series,
        "diff": config_diff([e.get("config") for e in entries]),
    }
