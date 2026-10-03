"""作业活性：机器事实（进程快照 + 文件活动 + 作业自述）合并为统一作业视图。

与「谁发起」无关：控制台、命令行、脚本启动的作业同样可见。

- 进程快照：PowerShell 查询进程表（10 秒缓存；不可用时降级为文件证据模式）；
- 三源合并：进程（身份与存活）→ 文件（进度证据）→ job.json（补充元数据）；
- 输出：活跃作业列表（含进度、速率、预计完成时间）。

本模块只依赖标准库；供 dashboard（HTTP 层）调用。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# 进程快照
# ---------------------------------------------------------------------------

_PROBE_CMD = (
    "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
    "Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | "
    "ConvertTo-Json -Compress"
)

_PROC_CACHE: dict = {"t": 0.0, "fetched": False, "data": None}


def _parse_created(value):
    """解析进程创建时间（pwsh 7 的 ConvertTo-Json 输出 ISO 8601 字符串）。"""
    if not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _scan_processes_raw() -> list[dict] | None:
    """查询进程表；两种 PowerShell 都不可用时返回 None（降级）。"""
    for exe in ("pwsh", "powershell"):
        try:
            proc = subprocess.run(
                [exe, "-NoProfile", "-NonInteractive", "-Command", _PROBE_CMD],
                capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = [data]
        out = []
        for p in data:
            if not isinstance(p, dict):
                continue
            pid = p.get("ProcessId")
            cmd = p.get("CommandLine")
            if not isinstance(pid, int) or not isinstance(cmd, str):
                continue
            ppid = p.get("ParentProcessId")
            out.append({"pid": pid,
                        "ppid": int(ppid) if isinstance(ppid, int) else 0,
                        "created": _parse_created(p.get("CreationDate")),
                        "cmd": cmd})
        return out
    return None


def scan_processes(ttl: float = 10.0) -> list[dict] | None:
    """进程表快照（ttl 秒内复用缓存）；不可用时返回 None。"""
    now = time.time()
    if _PROC_CACHE["fetched"] and now - _PROC_CACHE["t"] < ttl:
        return _PROC_CACHE["data"]
    raw = _scan_processes_raw()
    _PROC_CACHE.update(t=now, fetched=True, data=raw)
    return raw


# ---------------------------------------------------------------------------
# 命令行解析
# ---------------------------------------------------------------------------

_JOB_PATTERNS = (
    ("train", re.compile(r"-m\s+src\.train(\s|$)")),
    ("encode", re.compile(r"-m\s+src\.tok_encode(\s|$)")),
    ("tok_train", re.compile(r"-m\s+src\.tok_train(\s|$)")),
)


def _arg(cmd: str, name: str) -> str | None:
    """提取命令行参数值（支持 --name value 与 --name=value，去引号）。"""
    m = re.search(re.escape(name) + r"(?:\s+|=)(\"[^\"]*\"|'[^']*'|\S+)", cmd)
    if not m:
        return None
    v = m.group(1)
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1]
    return v


def _int_or_none(v) -> int | None:
    try:
        n = int(v)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def parse_job(cmd: str) -> dict | None:
    """从命令行识别作业（类型 + 关键参数）；非作业命令返回 None。"""
    jtype = None
    for t, pat in _JOB_PATTERNS:
        if pat.search(cmd):
            jtype = t
            break
    if jtype is None:
        return None
    if jtype == "train":
        return {"type": "train", "dir": _arg(cmd, "--run-dir"),
                "max_steps": _int_or_none(_arg(cmd, "--max-steps")),
                "device": _arg(cmd, "--device")}
    if jtype == "encode":
        return {"type": "encode", "dir": _arg(cmd, "--out"),
                "source": _arg(cmd, "--input"),
                "limit": _int_or_none(_arg(cmd, "--limit-files")),
                "workers": _int_or_none(_arg(cmd, "--workers"))}
    return {"type": "tok_train", "dir": _arg(cmd, "--out"),
            "corpus": _arg(cmd, "--corpus"),
            "max_chars": _int_or_none(_arg(cmd, "--max-chars"))}


# ---------------------------------------------------------------------------
# 进程分组与主进程选择
# ---------------------------------------------------------------------------

_RUN_DIRS_CACHE: dict = {"t": 0.0, "dirs": None}


def _list_run_dirs(runs_dir: Path, ttl: float = 30.0) -> list[Path]:
    """runs 目录的子目录列表（ttl 秒缓存；供无 --run-dir 的命令行训练反查）。"""
    now = time.time()
    if _RUN_DIRS_CACHE["dirs"] is not None and now - _RUN_DIRS_CACHE["t"] < ttl:
        return _RUN_DIRS_CACHE["dirs"]
    try:
        dirs = [d for d in runs_dir.iterdir() if d.is_dir()]
    except OSError:
        dirs = []
    _RUN_DIRS_CACHE.update(t=now, dirs=dirs)
    return dirs


def _find_run_dir_by_pids(runs_dir: Path, pid_created: dict[int, float]) -> Path | None:
    """按进程 pid + 创建时间在 runs/*/job.json 中反查 run 目录。

    训练进程启动时会把自身 pid 与 started_at 写入 run 目录的 job.json；
    命令行未带 --run-dir（如终端 / 脚本直接启动）时用此关联。
    Windows 的 pid 会被循环复用，仅凭 pid 会把旧 run 的 job.json 误匹配到
    新进程上（实测：旧 run 记录的 pid 被新训练复用）——因此必须加上
    「进程创建时间 ≈ job.json 记录的启动时间」的时间窗校验。
    """
    if not pid_created:
        return None
    for d in _list_run_dirs(runs_dir):
        rec = _read_json(d / "job.json")
        if not isinstance(rec, dict):
            continue
        created = pid_created.get(rec.get("pid"))
        started = rec.get("started_at")
        if created is None or not isinstance(started, (int, float)):
            continue
        if abs(created - started) < 120.0:
            return d
    return None


def _norm_dir(p) -> str | None:
    """目录归一键（绝对路径 + 大小写归一）；非字符串返回 None。"""
    if not isinstance(p, str) or not p:
        return None
    try:
        return os.path.normcase(str(Path(p).resolve()))
    except OSError:
        return os.path.normcase(p)


def _pick_main(group: list[dict], by_pid: dict[int, dict]) -> dict:
    """组内主进程：沿 ppid 链取最深者（venv 的 launcher 是真身的父）。"""
    def depth(p: dict) -> int:
        d = 0
        cur = p
        while d < 10 and cur.get("ppid") in by_pid and by_pid[cur["ppid"]] in group:
            cur = by_pid[cur["ppid"]]
            d += 1
        return d
    return max(group, key=depth)


def _pick_root(group: list[dict], by_pid: dict[int, dict]) -> dict:
    """组内链根：没有「组内父进程」的那个（终止进程树时从它出发）。"""
    in_group = {p["pid"] for p in group}
    roots = [p for p in group if p["ppid"] not in in_group]
    return roots[0] if roots else group[0]


def _descendant_count(procs: list[dict], root_pid: int) -> int:
    """root_pid 的后代进程数（含各级；用于 worker 计数）。"""
    by_ppid: dict[int, list[dict]] = {}
    for p in procs:
        by_ppid.setdefault(p["ppid"], []).append(p)
    n = 0
    stack = list(by_ppid.get(root_pid, []))
    seen = set()
    while stack:
        p = stack.pop()
        if p["pid"] in seen:
            continue
        seen.add(p["pid"])
        n += 1
        stack.extend(by_ppid.get(p["pid"], []))
    return n


# ---------------------------------------------------------------------------
# 进度取证（文件活动）
# ---------------------------------------------------------------------------

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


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
    p = Path(src)
    try:
        if p.is_dir():
            return sum(1 for _ in p.glob("*.jsonl"))
        if p.is_file():
            return 1
    except OSError:
        return None
    return None


def _compute_progress(job: dict, dir_path: Path | None, info: dict,
                      record: dict | None, now: float) -> None:
    """就地填充 job 的 progress / rate / eta_seconds / metrics。"""
    jtype = job["type"]
    done = None
    total = None
    metrics = None
    per_item_s = None            # 训练：秒/步

    if jtype == "encode":
        if dir_path is not None and dir_path.is_dir():
            done = _count_npy(dir_path)
        total = info.get("limit")
        if total is None:
            total = _count_jsonl(info.get("source"))
        if total is None and isinstance(record, dict):
            params = record.get("params")
            if isinstance(params, dict) and isinstance(params.get("total"), int):
                total = params["total"]

    elif jtype == "train":
        if dir_path is not None:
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
            total = info.get("max_steps")
            if total is None:
                cfg = _read_json(dir_path / "config.json")
                if isinstance(cfg, dict):
                    t = cfg.get("train")
                    if isinstance(t, dict) and isinstance(t.get("num_steps"), int):
                        total = t["num_steps"]

    # tok_train：单次长跑，无结构化进度（只显示运行中）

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

def snapshot(*, ttl: float = 10.0, runs_dir: str | Path | None = None) -> dict:
    """活跃作业快照。

    返回 {"jobs": [...], "degraded": bool, "scanned_at": float}。
    degraded=True 表示进程表不可用（此时无活跃作业输出；文件侧状态仍由
    runs / derived 接口独立给出）。
    runs_dir 提供时：命令行未带 --run-dir 的训练作业按进程 pid 在
    runs/*/job.json 中反查真实 run 目录（补全名字与进度，并重判 external）。
    """
    procs = scan_processes(ttl)
    now = time.time()
    if procs is None:
        return {"jobs": [], "degraded": True, "scanned_at": now,
                "by_run": {}, "by_encode": {}}

    by_pid = {p["pid"]: p for p in procs}
    groups: dict[tuple, list[dict]] = {}
    for p in procs:
        info = parse_job(p["cmd"])
        if info is None:
            continue
        key = (info["type"],
               _norm_dir(info.get("dir")) or f"raw:{p['cmd'][:200]}")
        groups.setdefault(key, []).append({"proc": p, "info": info})

    jobs: list[dict] = []
    for (jtype, key_part), members in groups.items():
        group = [m["proc"] for m in members]
        info = members[0]["info"]
        main = _pick_main(group, by_pid)
        root = _pick_root(group, by_pid)

        dir_path = None
        if isinstance(info.get("dir"), str) and info["dir"]:
            dir_path = Path(info["dir"])
        elif jtype == "train" and runs_dir is not None:
            dir_path = _find_run_dir_by_pids(
                Path(runs_dir),
                {p["pid"]: p["created"] for p in group
                 if isinstance(p.get("created"), (int, float))})

        record = None
        if dir_path is not None:
            record = _read_json(dir_path / "job.json")
            if not isinstance(record, dict):
                record = None

        record_pid = record.get("pid") if isinstance(record, dict) else None
        in_group = {p["pid"] for p in group}
        external = not (isinstance(record_pid, int) and record_pid in in_group)

        job = {
            "key": f"{jtype}:{key_part}",
            "type": jtype,
            "name": dir_path.name if dir_path is not None else None,
            "dir": str(dir_path) if dir_path is not None else None,
            "status": "running",
            "pid": main["pid"],
            "root_pid": root["pid"],
            "started_at": main.get("created") or root.get("created"),
            "workers": _descendant_count(procs, main["pid"]),
            "pids": sorted(in_group),
            "external": external,
            "params": {k: v for k, v in info.items() if k not in ("type", "dir")},
        }
        _compute_progress(job, dir_path, info, record, now)
        jobs.append(job)

    jobs.sort(key=lambda j: (j["type"], j["name"] or ""))
    return {"jobs": jobs, "degraded": False, "scanned_at": now,
            "by_run": {j["name"]: j for j in jobs
                       if j["type"] == "train" and j.get("name")},
            "by_encode": {j["name"]: j for j in jobs
                          if j["type"] == "encode" and j.get("name")}}
