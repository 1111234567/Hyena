"""资源监视器：系统与作业级指标采样（Win32 API，ctypes；零依赖）。

请求驱动（惰性）：/api/monitor 被请求时采样一次；CPU 与进程 IO 的速率由前后两次
采样的差分给出（窗口 = 请求间隔；间隔 < min_window_s 时保留旧基线防抖）；无客户端
时不采样。磁盘四域大小按 disk_ttl_s 缓存（60 秒）。

指标：
- CPU：NtQuerySystemInformation(SystemProcessorPerformanceInformation) → 每核忙时占比；
- 内存：GlobalMemoryStatusEx；
- 进程 IO：GetProcessIoCounters（按作业的 pid 集合聚合）→ MB/s；
- 磁盘：四域目录大小（数据集 / 产物 / runs / 词表）+ 盘符余量。
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from ctypes import wintypes
from pathlib import Path

_kernel32 = ctypes.windll.kernel32
_ntdll = ctypes.windll.ntdll

_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION_CLASS = 8


# ---------------------------------------------------------------------------
# Win32 类型与函数声明（句柄 / 宽整型一律显式，防 64 位截断）
# ---------------------------------------------------------------------------

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("IdleTime", ctypes.c_longlong),
        ("KernelTime", ctypes.c_longlong),
        ("UserTime", ctypes.c_longlong),
        ("DpcTime", ctypes.c_longlong),
        ("InterruptTime", ctypes.c_longlong),
        ("InterruptCount", wintypes.ULONG),
    ]


_kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
_kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
_kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_kernel32.OpenProcess.restype = wintypes.HANDLE
_kernel32.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.POINTER(_IO_COUNTERS)]
_kernel32.GetProcessIoCounters.restype = wintypes.BOOL
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL
_kernel32.GetDiskFreeSpaceExW.argtypes = [
    wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_ulonglong),
    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong)]
_kernel32.GetDiskFreeSpaceExW.restype = wintypes.BOOL
_ntdll.NtQuerySystemInformation.argtypes = [
    wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
_ntdll.NtQuerySystemInformation.restype = ctypes.c_long


# ---------------------------------------------------------------------------
# 系统层读取
# ---------------------------------------------------------------------------

def _read_memory() -> dict | None:
    st = _MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if not _kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    used = int(st.ullTotalPhys - st.ullAvailPhys)
    total = int(st.ullTotalPhys)
    return {"used": used, "total": total,
            "percent": (used / total) if total else 0.0}


def _read_cpu_times() -> list[tuple[int, int, int]] | None:
    """每核 (IdleTime, KernelTime, UserTime)（100ns 单位）；失败返回 None。"""
    n = os.cpu_count() or 1
    unit = ctypes.sizeof(_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION)
    size = unit * n
    buf = ctypes.create_string_buffer(size)
    ret = wintypes.ULONG(0)
    status = _ntdll.NtQuerySystemInformation(
        wintypes.ULONG(_SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION_CLASS),
        buf, wintypes.ULONG(size), ctypes.byref(ret))
    if status != 0:
        return None
    out = []
    for i in range(ret.value // unit):
        info = _SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION.from_buffer_copy(buf, i * unit)
        out.append((int(info.IdleTime), int(info.KernelTime), int(info.UserTime)))
    return out


def _read_process_io(pid: int) -> tuple[int, int] | None:
    """进程累计读写字节 (read, write)；进程不存在或无权限返回 None。"""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        counters = _IO_COUNTERS()
        if not _kernel32.GetProcessIoCounters(handle, ctypes.byref(counters)):
            return None
        return (int(counters.ReadTransferCount), int(counters.WriteTransferCount))
    finally:
        _kernel32.CloseHandle(handle)


def _read_disk_free(path: str) -> dict | None:
    free = ctypes.c_ulonglong(0)
    total = ctypes.c_ulonglong(0)
    if not _kernel32.GetDiskFreeSpaceExW(ctypes.c_wchar_p(path), None,
                                         ctypes.byref(total), ctypes.byref(free)):
        return None
    return {"free": int(free.value), "total": int(total.value)}


def _dir_size(path: Path) -> int:
    """目录内文件总字节（递归；扫描失败按 0）。"""
    total = 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


# ---------------------------------------------------------------------------
# 采样器
# ---------------------------------------------------------------------------

class MonitorSampler:
    """惰性采样器：内部保存差分基线（CPU 原始核时间 / 每任务 IO 计数 / 磁盘缓存）。"""

    def __init__(self, *, project_root: Path | None = None,
                 disk_ttl_s: float = 60.0, min_window_s: float = 0.5):
        self.project_root = Path(project_root) if project_root is not None else None
        self.disk_ttl_s = disk_ttl_s
        self.min_window_s = min_window_s
        self._lock = threading.Lock()    # 控制台多线程并发请求：采样状态串行化
        self._cpu_prev: list[tuple[int, int, int]] | None = None
        self._cpu_at = 0.0
        self._cpu_last: dict | None = None
        self._io_prev: dict[tuple, tuple[float, int, int]] = {}
        self._disk_cache: tuple[float, dict] | None = None

    def sample(self, tasks: list[dict], *,
               data_source_paths: list[Path] | None = None) -> dict:
        """采集一次快照（线程安全：控制台多线程并发请求下采样状态串行化）。

        tasks：活跃作业 [{type, name, pids: [int]}]（进程集合由调用方从活动快照提取）。
        """
        with self._lock:
            now = time.time()
            return {
                "ts": now,
                "cpu": self._sample_cpu(now),
                "memory": _read_memory(),
                "tasks": self._sample_tasks(tasks, now),
                "disk": self._sample_disk(now, data_source_paths or []),
            }

    # ---- CPU（两次采样的核时间差分） ----

    def _sample_cpu(self, now: float) -> dict | None:
        cur = _read_cpu_times()
        if cur is None:
            return None
        prev, prev_at = self._cpu_prev, self._cpu_at
        if prev is not None and 0 < (now - prev_at) < self.min_window_s:
            return self._cpu_last              # 间隔过短：复用上次结果（防差分抖动）
        self._cpu_prev, self._cpu_at = cur, now
        if prev is None or len(prev) != len(cur):
            self._cpu_last = {"total": None, "per_core": [], "cores": len(cur)}
            return self._cpu_last
        per_core = []
        for (pi, pk, pu), (ci, ck, cu) in zip(prev, cur):
            d_idle = ci - pi
            d_total = (ck + cu) - (pk + pu)      # KernelTime 含 IdleTime
            if d_total <= 0:
                per_core.append(0.0)
                continue
            busy = d_total - d_idle
            per_core.append(max(0.0, min(1.0, busy / d_total)))
        total = sum(per_core) / len(per_core)
        self._cpu_last = {"total": total, "per_core": per_core, "cores": len(cur)}
        return self._cpu_last

    # ---- 每任务 IO（按 pid 集合聚合的累计计数差分） ----

    def _sample_tasks(self, tasks: list[dict], now: float) -> list[dict]:
        out = []
        live_keys = set()
        for t in tasks:
            jtype = t.get("type")
            name = t.get("name")
            pids = [p for p in (t.get("pids") or []) if isinstance(p, int)]
            key = (jtype, name)
            live_keys.add(key)
            read_total = write_total = 0
            alive = False
            for pid in pids:
                counters = _read_process_io(pid)
                if counters is None:
                    continue
                read_total += counters[0]
                write_total += counters[1]
                alive = True
            rate = {"read_mb_s": None, "write_mb_s": None}
            if alive:
                prev = self._io_prev.get(key)
                if prev is None:
                    self._io_prev[key] = (now, read_total, write_total)
                else:
                    dt = now - prev[0]
                    if dt >= self.min_window_s:
                        rate = {
                            "read_mb_s": max(0.0, (read_total - prev[1]) / dt / 1e6),
                            "write_mb_s": max(0.0, (write_total - prev[2]) / dt / 1e6),
                        }
                        self._io_prev[key] = (now, read_total, write_total)
                    # dt 过短：保留旧基线，本次输出 None
            else:
                self._io_prev.pop(key, None)
            out.append({"type": jtype, "name": name, "pids": len(pids), **rate})
        for key in list(self._io_prev):
            if key not in live_keys:
                del self._io_prev[key]
        return out

    # ---- 磁盘（余量 + 四域大小；按 TTL 缓存） ----

    def _sample_disk(self, now: float, data_source_paths: list[Path]) -> dict:
        if self._disk_cache is not None and (now - self._disk_cache[0]) < self.disk_ttl_s:
            return self._disk_cache[1]
        root = self.project_root or Path.cwd()
        domains = {
            "derived": _dir_size(root / "data" / "derived"),
            "runs": _dir_size(root / "runs"),
            "tokenizers": _dir_size(root / "assets" / "tokenizer"),
            "data_sources": sum(_dir_size(Path(p)) for p in data_source_paths),
        }
        drives = []
        seen = set()
        for p in [root, *data_source_paths]:
            drive = Path(p).drive
            if not drive or drive in seen:
                continue
            seen.add(drive)
            free = _read_disk_free(drive + "\\")
            if free is not None:
                drives.append({"drive": drive, **free})
        data = {"domains": domains, "drives": drives}
        self._disk_cache = (now, data)
        return data
