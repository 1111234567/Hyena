"""训练作业控制：启动 / 停止 / 强制终止。

控制台与训练进程通过 run 目录内的文件通信（不共享生命周期）：

- 启动：控制台建 run 目录 + 写 intent.json，以游离进程方式启动训练（脱离控制台
  与父子生命周期；控制台重启不影响训练）；
- 停止：写入 stop.flag，训练循环在步边界响应并收尾；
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
        raise ValueError("实验名不能为空")
    if any(c in cfg.name for c in '\\/:*?"<>|'):
        raise ValueError(f"实验名包含非法字符：{cfg.name!r}")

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


def spawn_detached(cmd: list[str], *, cwd: str, log_path: Path) -> None:
    """启动游离训练进程：脱离控制台与父子生命周期；输出重定向到 launch.log。"""
    _SPAWNED[:] = [p for p in _SPAWNED if p.poll() is None]
    with open(log_path, "ab") as log_fh:
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                       | subprocess.CREATE_NEW_PROCESS_GROUP)
        proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL,
                                stdout=log_fh, stderr=subprocess.STDOUT, **kwargs)
    _SPAWNED.append(proc)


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
    info = _read_job_info(run_dir)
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


def _read_job_info(run_dir: Path) -> dict:
    path = run_dir / "job.json"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def _force_kill_windows(pid: int, started_at: float | None) -> dict:
    import ctypes
    from ctypes import wintypes

    PROCESS_TERMINATE = 0x0001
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
    kernel32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(
        PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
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
        if not kernel32.TerminateProcess(handle, 1):
            return {"ok": False,
                    "error": f"TerminateProcess 失败（错误码 {ctypes.get_last_error()}）"}
        return {"ok": True}
    finally:
        kernel32.CloseHandle(handle)
