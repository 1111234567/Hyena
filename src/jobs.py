"""作业控制：训练 / 编码（词表训练沿用同一协议）。

控制台与作业进程通过工作目录内的文件通信（不共享生命周期）：

- 启动：控制台建工作目录并以游离进程方式启动（脱离控制台与父子生命周期；
  控制台重启不影响作业）；训练作业另写 intent.json；
- 记录：job.json 均由作业进程自身写入（pid / argv / 参数快照 / source 标记）
  ——供状态推导与强制终止；控制台不再代写；
- 停止：训练写入 stop.flag（步边界响应）；编码类作业直接强杀（可续算）；
- 强杀：依据 job.json 记录的 pid（终止前校验进程创建时间，防 pid 复用误杀）。

本模块只依赖标准库与 src.config / src.experiment（均不依赖 torch）。
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .config import derive
from .experiment import STOP_FLAG_NAME, plan_run_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 已启动进程句柄（避免 Popen 析构时对运行中进程发出警告；下次启动时清理已退出项）
_SPAWNED: list[subprocess.Popen] = []


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------

def default_python(project_root: str | Path | None = None) -> str:
    """默认训练解释器：优先项目 venv，回退当前解释器。"""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    venv_python = root / ".venv" / "Scripts" / "python.exe"
    return str(venv_python) if venv_python.is_file() else sys.executable


def start_training(intent: dict, *, runs_dir: str | Path, device: str = "auto",
                   max_steps: int | None = None, python: str | None = None,
                   project_root: str | Path | None = None,
                   spawn=None) -> Path:
    """校验意图 → 建 run 目录 → 写 intent.json → 启动训练进程；返回 run 目录。

    校验失败抛 ConfigError（config.derive）/ ValueError（参数）；
    spawn 可注入（测试用）；缺省用 spawn_detached。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT

    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device 仅支持 auto / cpu / cuda，得到 {device!r}")
    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps 必须是 >= 1 的整数（或省略）")

    cfg = derive(intent)                      # 校验失败抛 ConfigError
    if not cfg.name:
        raise ValueError("训练名不能为空")
    if any(c in cfg.name for c in '\\/:*?"<>|'):
        raise ValueError(f"训练名包含非法字符：{cfg.name!r}")

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = _create_run_dir(runs_dir, cfg.name)

    intent_path = run_dir / "intent.json"
    intent_path.write_text(json.dumps(intent, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")

    cmd = [
        python or default_python(root),
        "-m", "src.train",
        "--config", str(intent_path),
        "--run-dir", str(run_dir),
        "--device", device,
    ]
    if max_steps is not None:
        cmd += ["--max-steps", str(max_steps)]

    (spawn or spawn_detached)(cmd, cwd=str(root), log_path=run_dir / "launch.log")
    return run_dir


def _create_run_dir(runs_dir: Path, name: str) -> Path:
    """原子创建新的 run 目录（plan + mkdir，冲突时重试）。"""
    for _ in range(64):
        run_dir = plan_run_dir(runs_dir, name)
        try:
            run_dir.mkdir(parents=True)
            return run_dir
        except FileExistsError:
            continue
    raise RuntimeError(f"无法为 {name!r} 分配唯一的 run 目录名")


def spawn_detached(cmd: list[str], *, cwd: str, log_path: Path) -> subprocess.Popen:
    """启动游离进程：脱离控制台与父子生命周期；输出重定向到 launch.log。

    注入 MT_SOURCE=console 环境标记：作业进程写 job.json 时据此标注启动
    来源（缺席 → external——手工 / 脚本启动）。
    """
    _SPAWNED[:] = [p for p in _SPAWNED if p.poll() is None]
    with open(log_path, "ab") as log_fh:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                       | subprocess.CREATE_NEW_PROCESS_GROUP)
        env = {**os.environ, "MT_SOURCE": "console"}
        proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL,
                                stdout=log_fh, stderr=subprocess.STDOUT,
                                env=env, **kwargs)
    _SPAWNED.append(proc)
    return proc


# ---------------------------------------------------------------------------
# 停止
# ---------------------------------------------------------------------------

def request_stop(run_dir: str | Path) -> None:
    """写入停止请求标记（训练进程在步边界响应；幂等）。"""
    path = Path(run_dir) / STOP_FLAG_NAME
    path.write_text(json.dumps({"requested_at": time.time()}, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def force_kill(run_dir: str | Path) -> dict:
    """强制终止该 run 的训练进程（依据 job.json 记录的 pid）。

    返回 {"ok": True} 或 {"ok": False, "error": ...}。
    Windows 下终止前校验进程创建时间，防 pid 被系统复用后误杀无关进程。
    """
    run_dir = Path(run_dir)
    info = read_job_info(run_dir)
    pid = info.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return {"ok": False, "error": "job.json 缺少有效 pid（无法定位进程）"}
    started_at = info.get("started_at")
    if not isinstance(started_at, (int, float)):
        started_at = None

    if sys.platform == "win32":
        return _force_kill_windows(pid, started_at)
    try:
        os.kill(pid, signal.SIGTERM)
        return {"ok": True}
    except ProcessLookupError:
        return {"ok": False, "error": f"进程 {pid} 不存在"}
    except PermissionError:
        return {"ok": False, "error": f"无权终止进程 {pid}"}


def kill_pid_tree(pid: int, created_at: float | None = None) -> dict:
    """终止进程树（供进程发现路径使用——作业无 job.json 记录时）。

    返回 {"ok": True} 或 {"ok": False, "error": ...}。
    Windows 下先校验创建时间，防 pid 被系统复用后误杀无关进程。
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return {"ok": False, "error": "无效 pid"}
    if sys.platform == "win32":
        return _force_kill_windows(pid, created_at)
    try:
        os.kill(pid, signal.SIGTERM)
        return {"ok": True}
    except ProcessLookupError:
        return {"ok": False, "error": f"进程 {pid} 不存在"}
    except PermissionError:
        return {"ok": False, "error": f"无权终止进程 {pid}"}


def read_job_info(run_dir: str | Path) -> dict:
    """读取工作目录内的 job.json（不存在或损坏时返回空字典）。"""
    path = Path(run_dir) / "job.json"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _force_kill_windows(pid: int, started_at: float | None) -> dict:
    """强制终止进程树（taskkill /T）；先校验进程身份防 pid 复用误杀。

    Windows 下杀「进程树」而非单进程：编码等作业会派生 multiprocessing
    子进程，只杀主进程会留下继续运行的孤儿。
    """
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME))
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return {"ok": False, "error": f"无法打开进程 {pid}（可能已退出）"}
    try:
        if started_at is not None:
            created = wintypes.FILETIME()
            exit_t = wintypes.FILETIME()
            kernel_t = wintypes.FILETIME()
            user_t = wintypes.FILETIME()
            if kernel32.GetProcessTimes(handle, ctypes.byref(created),
                                        ctypes.byref(exit_t), ctypes.byref(kernel_t),
                                        ctypes.byref(user_t)):
                created_epoch = (((created.dwHighDateTime << 32) | created.dwLowDateTime)
                                 / 1e7 - 11644473600.0)
                if created_epoch > started_at + 60.0:
                    return {"ok": False,
                            "error": "进程身份校验失败（pid 可能已被系统复用），已拒绝终止"}
        last_err = ""
        for attempt in range(2):
            proc = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                  capture_output=True, text=True)
            if proc.returncode == 0:
                return {"ok": True}
            last_err = (proc.stderr or proc.stdout or "").strip()
            time.sleep(0.35)
            if not _is_process_alive_windows(pid, None):
                # taskkill error + main process gone => treat as stopped
                return {"ok": True}
        return {"ok": False, "error": f"taskkill 失败：{last_err}"}
    finally:
        kernel32.CloseHandle(handle)


# ---------------------------------------------------------------------------
# 作业发现（状态推导）
# ---------------------------------------------------------------------------

def is_process_alive(pid: int, started_at: float | None = None) -> bool:
    """判断进程是否存活；提供 started_at 时要求进程创建时间与之匹配（防 pid 复用）。

    匹配容差 120 秒：控制台在 spawn 之后写记录，进程真实创建时间略早于记录时刻。
    """
    if sys.platform == "win32":
        return _is_process_alive_windows(pid, started_at)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_process_alive_windows(pid: int, started_at: float | None) -> bool:
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE,
                                            ctypes.POINTER(wintypes.DWORD))
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME))
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return False
    try:
        # 进程已终止但句柄未关闭（僵尸态）时 OpenProcess 仍会成功，
        # 必须用退出码区分：STILL_ACTIVE 才是在运行。
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        if code.value != STILL_ACTIVE:
            return False
        if started_at is not None:
            created = wintypes.FILETIME()
            exit_t = wintypes.FILETIME()
            kernel_t = wintypes.FILETIME()
            user_t = wintypes.FILETIME()
            ok = kernel32.GetProcessTimes(handle, ctypes.byref(created),
                                          ctypes.byref(exit_t),
                                          ctypes.byref(kernel_t),
                                          ctypes.byref(user_t))
            if ok:
                created_epoch = (((created.dwHighDateTime << 32) | created.dwLowDateTime)
                                 / 1e7 - 11644473600.0)
                if abs(created_epoch - started_at) > 120.0:
                    return False       # 创建时间不匹配：pid 已被系统复用
        return True
    finally:
        kernel32.CloseHandle(handle)


def wait_process_exit(pid: int, started_at: float | None = None) -> bool:
    """句柄等待进程退出（无轮询）；返回 True=已退出 / 不存在，False=等待失败。

    机制：OpenProcess(SYNCHRONIZE | QUERY_LIMITED) → 创建时间校验（不匹配 =
    pid 已复用、原进程早已退出，立即返回）→ WaitForSingleObject(INFINITE)。
    句柄一经打开即锁定该内核对象——pid 之后被系统复用不影响等待目标。
    """
    if sys.platform != "win32":
        # 非 Windows 兜底（本机单平台使用；保守轮询）
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
            time.sleep(1.0)
    import ctypes
    from ctypes import wintypes

    SYNCHRONIZE = 0x00100000
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    WAIT_OBJECT_0 = 0x0
    INFINITE = 0xFFFFFFFF

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME),
                                         ctypes.POINTER(wintypes.FILETIME))
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(
        SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return True                    # 进程不存在（已退出）
    try:
        if started_at is not None:
            created = wintypes.FILETIME()
            exit_t = wintypes.FILETIME()
            kernel_t = wintypes.FILETIME()
            user_t = wintypes.FILETIME()
            ok = kernel32.GetProcessTimes(handle, ctypes.byref(created),
                                          ctypes.byref(exit_t),
                                          ctypes.byref(kernel_t),
                                          ctypes.byref(user_t))
            if ok:
                created_epoch = (((created.dwHighDateTime << 32)
                                  | created.dwLowDateTime)
                                 / 1e7 - 11644473600.0)
                if abs(created_epoch - started_at) > 120.0:
                    return True        # pid 已复用：原进程早已退出
        rc = kernel32.WaitForSingleObject(handle, INFINITE)
        return rc == WAIT_OBJECT_0
    finally:
        kernel32.CloseHandle(handle)


class ProcessWaiter:
    """进程退出等待器（鸭子类型兼容 Popen.wait——有 .wait() 即可）。

    由 pid 重开句柄等待（供控制台重启后的继承条目 / 外部训练感知使用）。
    """

    def __init__(self, pid: int, started_at: float | None = None):
        self.pid = pid
        self.started_at = started_at

    def wait(self) -> None:
        wait_process_exit(self.pid, self.started_at)


def run_process_alive(run_dir: str | Path) -> bool:
    """run 目录的 job.json 记录的进程是否存活（~毫秒级；不扫进程表）。

    job.json 由训练进程自身写入（启动阶段）；无记录 / pid 非法 → False。
    创建时间校验由 is_process_alive 承担（防 pid 复用）。
    """
    info = read_job_info(run_dir)
    pid = info.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    started = info.get("started_at")
    started_ok = isinstance(started, (int, float)) and not isinstance(started, bool)
    return is_process_alive(pid, started if started_ok else None)


def active_training_procs(runs_dir: str | Path) -> list[dict]:
    """runs 目录下存活的训练进程列表（逐 run 的 job.json pid 存活检查）。

    返回 [{"name": run 名, "pid": int, "started_at": float | None}, ...]；
    成本为目录遍历 + 微量 ctypes 调用，不依赖进程表扫描。
    """
    base = Path(runs_dir)
    out: list[dict] = []
    if not base.is_dir():
        return out
    for d in base.iterdir():
        if not d.is_dir():
            continue
        info = read_job_info(d)
        pid = info.get("pid")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
            continue
        started = info.get("started_at")
        started_ok = isinstance(started, (int, float)) and not isinstance(started, bool)
        if is_process_alive(pid, started if started_ok else None):
            out.append({"name": d.name, "pid": pid,
                        "started_at": float(started) if started_ok else None})
    return out


def any_active_training(runs_dir: str | Path) -> bool:
    """runs 目录下是否有存活的训练进程（active_training_procs 的布尔形式）。

    覆盖一切经 src.train 启动的训练（训练进程自写 job.json）。
    """
    return bool(active_training_procs(runs_dir))


# ---------------------------------------------------------------------------
# 编码作业启动
# ---------------------------------------------------------------------------

def start_resume(run_dir: str | Path, *, device: str = "auto",
                 python: str | None = None, project_root: str | Path | None = None,
                 spawn=None) -> Path:
    """从最新检查点续训已有 run（游离进程；日志追加至 launch.log）；返回 run 目录。

    前置文件级校验：run 目录含 intent.json 与 checkpoints/step_*.pt；
    与检查点的一致性校验由训练进程（src.train --resume）执行。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    run_dir = Path(run_dir)

    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device 仅支持 auto / cpu / cuda，得到 {device!r}")
    if not (run_dir / "intent.json").is_file():
        raise ValueError(f"续训需要 intent.json：{run_dir}")
    if not any((run_dir / "checkpoints").glob("step_*.pt")):
        raise ValueError(f"续训需要检查点：{run_dir / 'checkpoints'}")

    cmd = [
        python or default_python(root),
        "-m", "src.train",
        "--run-dir", str(run_dir),
        "--resume",
        "--device", device,
    ]
    (spawn or spawn_detached)(cmd, cwd=str(root), log_path=run_dir / "launch.log")
    return run_dir


def start_sample(run_dir: str | Path, *, eval: bool = False,
                 python: str | None = None, project_root: str | Path | None = None,
                 spawn=None) -> Path:
    """从最新检查点采样（可选评估）游离进程；返回 run 目录。

    采样文件 → samples/step_XXXXXX_manual.txt；进程输出 → samples/manual.log（追加）。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    run_dir = Path(run_dir)

    if not (run_dir / "intent.json").is_file():
        raise ValueError(f"采样需要 intent.json：{run_dir}")
    if not any((run_dir / "checkpoints").glob("step_*.pt")):
        raise ValueError(f"采样需要检查点：{run_dir / 'checkpoints'}")

    cmd = [
        python or default_python(root),
        "-m", "src.sample",
        "--run-dir", str(run_dir),
    ]
    if eval:
        cmd += ["--eval"]

    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
    (spawn or spawn_detached)(cmd, cwd=str(root),
                              log_path=run_dir / "samples" / "manual.log")
    return run_dir


def start_encode(*, source: str | Path, out_dir: str | Path, tokenizer_dir: str | Path,
                 limit: int | None = None, workers: int = 8,
                 pin: bool = False, segment_chars: int | None = None,
                 overwrite: bool = False,
                 python: str | None = None, project_root: str | Path | None = None,
                 spawn=None) -> Path:
    """启动编码作业（游离进程）；返回产物目录。

    - source：数据源（jsonl 目录或单文件）；out_dir：产物目录（不存在则创建，
      已存在则续编：tok_encode 自动跳过已完成分片）；
    - limit：只处理前 N 个文件（None = 全部）；workers：并行进程数；
    - pin：逐核绑定（Windows；建议 workers = 逻辑核数）；segment_chars：缓存段级
      清理的段长（缺省由 tok_encode 取默认值）；overwrite：覆盖已有分片；
    - launch.log 由控制台重定向；job.json 由编码进程自写。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    source = Path(source)
    out_dir = Path(out_dir)

    if not source.exists():
        raise ValueError(f"数据源不存在：{source}")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit 必须是 >= 1 的整数（或省略）")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers 必须是 >= 1 的整数")
    if not isinstance(pin, bool):
        raise ValueError("pin 必须是布尔值")
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite 必须是布尔值")
    if segment_chars is not None:
        if (isinstance(segment_chars, bool) or not isinstance(segment_chars, int)
                or segment_chars < 1):
            raise ValueError("segment_chars 必须是 >= 1 的整数（或省略）")

    from .corpus_io import iter_corpus_files

    if source.is_dir():
        total = len(iter_corpus_files(source, recursive=True))
    else:
        total = 1
    if total == 0:
        raise ValueError(f"数据源中没有 .jsonl / .jsonl.gz / .parquet 文件：{source}")

    tokenizer_dir = Path(tokenizer_dir)
    if not (tokenizer_dir / "tokenizer.json").is_file():
        raise ValueError(f"词表目录无效（缺 tokenizer.json）：{tokenizer_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python or default_python(root),
        "-m", "src.tok_encode",
        "--input", str(source),
        "--out", str(out_dir),
        "--tokenizer", str(tokenizer_dir),
        "--workers", str(workers),
    ]
    if limit is not None:
        cmd += ["--limit-files", str(limit)]
    if pin:
        cmd += ["--pin"]
    if segment_chars is not None:
        cmd += ["--segment-chars", str(segment_chars)]
    if overwrite:
        cmd += ["--overwrite"]

    (spawn or spawn_detached)(cmd, cwd=str(root), log_path=out_dir / "launch.log")
    return out_dir


def start_tok_train(*, corpus: str | Path | list[str | Path] | tuple[str | Path, ...],
                    out_dir: str | Path,
                    vocab_size: int = 32768, max_chars: int | None = None,
                    superbpe_transition: int = 0, num_special: int = 1,
                    python: str | None = None, project_root: str | Path | None = None,
                    spawn=None) -> Path:
    """启动词表训练作业（游离进程）；返回词表输出目录。

    - corpus：单路径（目录 / 文件）或多路径列表（生成多个 --corpus 参数）；
    - out_dir：词表输出目录（不存在则创建；已存在则报错——词表训练不支持续算）；
    - vocab_size：词表大小（上限 65536）；max_chars：最多使用的字符数；
    - superbpe_transition：SuperBPE 阶段切换 id（>0 时透传 --superbpe-transition）；
    - num_special：特殊控制词槽数（>1 时透传 --num-special）；
    - launch.log 由控制台重定向；job.json 由词表训练进程自写。
    """
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    if isinstance(corpus, (str, Path)):
        if isinstance(corpus, str) and not corpus.strip():
            raise ValueError("语料路径不能为空")
        corpora = [Path(corpus)]
    elif isinstance(corpus, (list, tuple)):
        if not corpus:
            raise ValueError("语料路径列表不能为空")
        corpora = []
        for item in corpus:
            if not isinstance(item, (str, Path)) or (isinstance(item, str) and not item.strip()):
                raise ValueError(f"非法语料路径：{item!r}")
            corpora.append(Path(item))
    else:
        raise ValueError("corpus 必须是路径字符串或路径列表")
    for p in corpora:
        if not p.exists():
            raise ValueError(f"语料不存在：{p}")
    if (isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
            or vocab_size < 1 or vocab_size > 65536):
        raise ValueError("vocab_size 必须是 [1, 65536] 的整数")
    if max_chars is not None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars 必须是 >= 1 的整数（或省略）")
    if num_special is None:
        num_special = 1
    if isinstance(num_special, bool) or not isinstance(num_special, int) or num_special < 1:
        raise ValueError("num_special 必须是 >= 1 的整数")
    if num_special > 1 and 256 + num_special >= vocab_size:
        raise ValueError("num_special 过大（256 + num_special 必须小于 vocab_size）")
    if superbpe_transition is None:
        superbpe_transition = 0
    if (isinstance(superbpe_transition, bool)
            or not isinstance(superbpe_transition, int)
            or superbpe_transition < 0):
        raise ValueError("superbpe_transition 必须是 >= 0 的整数")
    if superbpe_transition > 0 and (
            superbpe_transition <= 256 or superbpe_transition >= vocab_size - num_special):
        raise ValueError(
            "superbpe_transition 必须满足 256 < superbpe_transition < vocab_size - num_special"
        )

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ValueError(f"词表目录已存在：{out_dir}（换一个名字，或先删除旧目录）")
    out_dir.mkdir(parents=True)

    cmd = [
        python or default_python(root),
        "-m", "src.tok_train",
    ]
    for p in corpora:
        cmd += ["--corpus", str(p)]
    cmd += [
        "--vocab-size", str(vocab_size),
        "--out", str(out_dir),
    ]
    if max_chars is not None:
        cmd += ["--max-chars", str(max_chars)]
    if superbpe_transition > 0:
        cmd += ["--superbpe-transition", str(superbpe_transition)]
    if num_special > 1:
        cmd += ["--num-special", str(num_special)]

    (spawn or spawn_detached)(cmd, cwd=str(root), log_path=out_dir / "launch.log")
    return out_dir


# ---------------------------------------------------------------------------
# 作业聚合扫描
# ---------------------------------------------------------------------------

def list_jobs(*, runs_dir: str | Path, derived_dir: str | Path,
              tokenizer_dir: str | Path) -> list[dict]:
    """聚合扫描三类作业的工作目录（runs / data/derived / assets/tokenizer）。

    每个含 job.json 的目录产生一条记录：type / name / dir / pid / started_at /
    alive（pid 存活且创建时间匹配）/ params（参数快照）。训练作业的 job.json 由
    训练进程写入（无 type 字段 → 视为 train）。返回含全部历史记录；调用方可按
    alive 过滤出活跃作业。
    """
    out: list[dict] = []
    for base, default_type in ((Path(runs_dir), "train"),
                               (Path(derived_dir), "encode"),
                               (Path(tokenizer_dir), "tok_train")):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if not d.is_dir():
                continue
            info = read_job_info(d)
            if not info:
                continue
            pid = info.get("pid")
            started = info.get("started_at")
            started_ok = isinstance(started, (int, float)) and not isinstance(started, bool)
            alive = False
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                alive = is_process_alive(pid, started if started_ok else None)
            out.append({
                "type": info.get("type", default_type),
                "name": d.name,
                "dir": str(d),
                "pid": pid if isinstance(pid, int) and not isinstance(pid, bool) else None,
                "started_at": float(started) if started_ok else None,
                "alive": alive,
                "params": info.get("params") or {},
            })
    return out
