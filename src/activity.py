"""作业活性：作业自述记录（job.json）+ 毫秒级存活探测 + 进度取证。

与「谁发起」无关：控制台、命令行、脚本启动的作业同样可见（区别仅在 source
标记：控制台经 spawn_detached 注入 MT_SOURCE=console，其余按外部启动显示）。

- 记录来源：runs / data/derived / assets/tokenizer 三域的 job.json（作业进程
  自写——单一写者）；
- 存活探测：job.json 的 pid + 创建时间校验（ctypes；毫秒级——不扫进程表）；
- 进度取证：活跃训练的 metrics.jsonl 尾部读（轻量）。

本模块只依赖标准库与 src.jobs（存活判定复用）；供 dashboard（HTTP 层）调用。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import jobs


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _argv_value(argv, name: str):
    """从 argv 数组提取参数值（支持 --name value 与 --name=value；无则 None）。"""
    if not isinstance(argv, list):
        return None
    for i, a in enumerate(argv):
        if not isinstance(a, str):
            continue
        if a == name:
            if i + 1 < len(argv) and isinstance(argv[i + 1], str):
                return argv[i + 1]
            return None
        if a.startswith(name + "="):
            return a[len(name) + 1:]
    return None


def _int_or_none(v) -> int | None:
    try:
        n = int(v)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 进度取证（文件活动）
# ---------------------------------------------------------------------------

def _read_metrics_tail(path: Path, max_bytes: int = 262144) -> list[dict]:
    """读 metrics.jsonl 尾部（不读全文）；容忍坏行与截断首行。"""
    try:
        size = path.stat().st_size
    except OSError:
        return []
    try:
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read()
    except OSError:
        return []
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]          # 首行可能从中间截断
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _count_npy(d: Path) -> int:
    try:
        return sum(1 for _ in d.glob("*.npy"))
    except OSError:
        return 0


def _count_jsonl(src) -> int | None:
    if not isinstance(src, str) or not src:
        return None
    from .corpus_io import iter_corpus_files

    p = Path(src)
    try:
        if p.is_dir():
            return len(iter_corpus_files(p, recursive=True))
        if p.is_file():
            return 1
    except OSError:
        return None
    return None


def _compute_progress(job: dict, dir_path: Path, params: dict,
                      record: dict, now: float) -> None:
    """就地填充 job 的 progress / rate / eta_seconds / metrics。

    params：train 从 argv 提炼、encode / tok_train 为 job.json 的自写快照；
    record：job.json 原始负载（编码的 total 兜底链）。
    """
    jtype = job["type"]
    done = None
    total = None
    metrics = None
    per_item_s = None            # 训练：秒/步

    if jtype == "encode":
        if dir_path.is_dir():
            done = _count_npy(dir_path)
        total = _int_or_none(params.get("total"))
        if total is None:
            total = _int_or_none(params.get("limit"))
        if total is None:
            total = _count_jsonl(params.get("source"))

    elif jtype == "train":
        events = _read_metrics_tail(dir_path / "metrics.jsonl")
        steps = [m for m in events if m.get("event") == "step"]
        evals = [m for m in events if m.get("event") == "eval"]
        if steps:
            last = steps[-1]
            step_no = last.get("step")
            if isinstance(step_no, int):
                done = step_no
            metrics = {"step": done,
                       "loss": last.get("loss"),
                       "tok_per_sec": last.get("tok_per_sec")}
            if evals:
                metrics["bpb"] = evals[-1].get("val_bpb")
            dts = [s.get("dt_s") for s in steps[-20:]
                   if isinstance(s.get("dt_s"), (int, float)) and s.get("dt_s") > 0]
            if dts:
                per_item_s = sum(dts) / len(dts)
        total = _int_or_none(params.get("max_steps"))
        if total is None:
            cfg = _read_json(dir_path / "config.json")
            if isinstance(cfg, dict):
                t = cfg.get("train")
                if isinstance(t, dict) and isinstance(t.get("num_steps"), int):
                    total = t["num_steps"]

    elif jtype == "tok_train":
        prog = _read_json(dir_path / "progress.json")
        if isinstance(prog, dict):
            merges_done = prog.get("merges_done")
            total_merges = prog.get("total_merges")
            done_val = (merges_done if isinstance(merges_done, int)
                        and not isinstance(merges_done, bool) else None)
            total_val = (total_merges if isinstance(total_merges, int)
                         and not isinstance(total_merges, bool)
                         and total_merges > 0 else None)
            frac = None
            is_reading = (prog.get("status") == "reading"
                          or prog.get("stage") == "reading")
            if (done_val is not None and total_val is not None
                    and not (is_reading and done_val == 0)):
                frac = min(1.0, max(0.0, done_val / total_val))
            job["progress"] = {
                "done": done_val,
                "total": total_val,
                "fraction": frac,
                "unit": "merges",
                "stage": prog.get("stage"),
                "stage_label": prog.get("stage_label"),
                "status": prog.get("status"),
            }
            m: dict = {
                "chars_read": prog.get("chars_read"),
                "target_chars": prog.get("target_chars"),
                "vocab_size": prog.get("vocab_size"),
            }
            for extra in ("stage1_merges", "stage2_merges",
                          "elapsed_s", "compression_bpt"):
                if extra in prog:
                    m[extra] = prog.get(extra)
            job["metrics"] = m
            mps = prog.get("merges_per_sec")
            job["rate"] = (float(mps) if isinstance(mps, (int, float))
                           and not isinstance(mps, bool) else None)
            eta_s = prog.get("eta_s")
            job["eta_seconds"] = (float(eta_s) if isinstance(eta_s, (int, float))
                                  and not isinstance(eta_s, bool)
                                  and eta_s >= 0 else None)
            return
        # 无 progress.json 时保持旧行为（progress / metrics 均为 None）

    job["metrics"] = metrics
    if isinstance(done, int):
        frac = None
        if isinstance(total, int) and total > 0:
            frac = min(1.0, done / total)
        job["progress"] = {"done": done, "total": total,
                           "fraction": frac}
    else:
        job["progress"] = None

    # 速率与预计完成
    started_at = job.get("started_at")
    rate = None
    eta = None
    if (jtype == "encode" and isinstance(done, int) and done > 0
            and isinstance(total, int) and total > 0
            and isinstance(started_at, (int, float))):
        elapsed = now - started_at
        if elapsed >= 60.0:
            rate = done / elapsed               # 片/秒（全程平均）
            if rate > 0 and done < total:
                eta = (total - done) / rate
    elif (jtype == "train" and isinstance(done, int)
            and isinstance(total, int) and total > 0
            and per_item_s is not None):
        rate = 1.0 / per_item_s if per_item_s > 0 else None
        if rate is not None and done < total:
            eta = (total - done) * per_item_s
    job["rate"] = rate
    job["eta_seconds"] = eta


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def snapshot(*, runs_dir, derived_dir, tokenizer_dir) -> dict:
    """活跃作业快照：三域 job.json 记录 + 存活探测 + 进度取证。

    返回 {"jobs": [...], "by_run": {...}, "by_encode": {...}}；
    jobs 只含存活作业（与「谁发起」无关），by_run / by_encode 为其按名索引。
    """
    now = time.time()
    out_jobs: list[dict] = []
    for base, default_type in ((Path(runs_dir), "train"),
                               (Path(derived_dir), "encode"),
                               (Path(tokenizer_dir), "tok_train")):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            rec = _read_json(d / "job.json")
            if not isinstance(rec, dict):
                continue
            pid = rec.get("pid")
            if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
                continue
            started = rec.get("started_at")
            started_ok = (isinstance(started, (int, float))
                          and not isinstance(started, bool))
            if not jobs.is_process_alive(pid, started if started_ok else None):
                continue

            jtype = rec.get("type") or default_type
            argv = rec.get("argv")
            rec_params = rec.get("params")
            if not isinstance(rec_params, dict):
                rec_params = {}
            if jtype == "train":
                params = {"max_steps": _int_or_none(_argv_value(argv, "--max-steps")),
                          "device": _argv_value(argv, "--device")}
            else:
                params = dict(rec_params)

            job = {
                "key": f"{jtype}:{str(d).lower()}",
                "type": jtype,
                "name": d.name,
                "dir": str(d),
                "status": "running",
                "pid": pid,
                "root_pid": pid,
                "started_at": float(started) if started_ok else None,
                "pids": [pid],
                "external": rec.get("source") != "console",
                "params": params,
            }
            workers = params.get("workers")
            if (jtype == "encode" and isinstance(workers, int)
                    and not isinstance(workers, bool)):
                job["workers"] = workers
            _compute_progress(job, d, params, rec, now)
            out_jobs.append(job)

    out_jobs.sort(key=lambda j: (j["type"], j["name"] or ""))
    return {
        "jobs": out_jobs,
        "by_run": {j["name"]: j for j in out_jobs
                   if j["type"] == "train" and j.get("name")},
        "by_encode": {j["name"]: j for j in out_jobs
                      if j["type"] == "encode" and j.get("name")},
        "by_tok_train": {j["name"]: j for j in out_jobs
                         if j["type"] == "tok_train" and j.get("name")},
    }
