# -*- coding: utf-8 -*-
"""零第三方依赖 NVRTC + CUDA Driver API 公共运行时。

为 `kda_plus_v4_nvrtc`、`slot_mha_v4_nvrtc`、`fused_ops_nvrtc`、`moe_nvrtc`、`pkm_nvrtc`
提供统一的零外依 NVRTC 编译、SHA-256 原子磁盘缓存（`.cubin` 优先 + `compute_{maj}{min}` `.ptx` 回退）、
64-bit NVIDIA ELF `.cubin` 静态寄存器/溢出解析、CUDA Driver 模块加载与 `cuFuncGetAttribute` 查询、
线程私有零分配 `_LaunchScratch` 缓冲区以及上下文自愈的 `cuLaunchKernel` 发射封装。

工程红线：
- 零第三方依赖（仅标准库 `ctypes` 加载 `nvrtc64_*.dll`/`libnvrtc.so` 与 `nvcuda.dll`/`libcuda.so`）；
- 所有二进制与日志缓冲接口（`nvrtcGetCUBIN`、`nvrtcGetPTX`、`nvrtcGetProgramLog`、`cuModuleLoadData`）
  严格绑定为 `ctypes.c_void_p`；
- 纯 CPU 离线编译路径（`load_nvrtc_only` / `compile_nvrtc_raw` / `compile_nvrtc_cached` / `parse_cubin_elf_metrics`）
  绝不触碰 CUDA Driver 或触发 `cuInit` / CUDA Context 初始化。
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import struct
import tempfile
import threading
from pathlib import Path
from typing import Any, Sequence

import torch

# ---------------------------------------------------------------------------
# CUDA Driver API 常量与进程级单例状态
# ---------------------------------------------------------------------------

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_INIT_LOCK = threading.Lock()
_CUDA_INITIALIZED = False
_NVRTC_LIB: Any = None
_NVRTC_PATH: str | None = None
_NVRTC_VERSION: tuple[int, int] | None = None
_CU_LIB: Any = None
_CU_LAUNCH: Any = None
_CU_CONTEXT = ctypes.c_void_p()
_TLS = threading.local()

_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_L2_SIZE_CACHE: dict[int, int] = {}

_LIVE_ATTRS = frozenset({
    "_NVRTC_LIB",
    "_NVRTC_PATH",
    "_NVRTC_VERSION",
    "_CU_LIB",
    "_CU_LAUNCH",
    "_CU_CONTEXT",
})


def get_nvrtc_path() -> str | None:
    return _NVRTC_PATH


def get_nvrtc_version() -> tuple[int, int] | None:
    return _NVRTC_VERSION


def resolve_live_attr(name: str) -> Any:
    """供消费者模块通过 PEP 562 `__getattr__` 透明暴露实时运行时句柄。"""
    if name in _LIVE_ATTRS:
        return globals()[name]
    raise AttributeError(name)


# ---------------------------------------------------------------------------
# 线程私有零分配 cuLaunchKernel 参数槽缓冲
# ---------------------------------------------------------------------------

class LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲（每次发射前仅原地更新 `.value`）。"""

    __slots__ = ("u64", "i32", "i64", "f32", "ptrs_arr", "u64_addr", "i32_addr", "i64_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(48)]
        self.i32 = [ctypes.c_int32(0) for _ in range(16)]
        self.i64 = [ctypes.c_int64(0) for _ in range(8)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(8)]
        self.ptrs_arr = (ctypes.c_void_p * 64)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]
        self.i64_addr = [ctypes.addressof(x) for x in self.i64]
        self.f32_addr = [ctypes.addressof(x) for x in self.f32]


def get_scratch() -> LaunchScratch:
    sc = getattr(_TLS, "scratch", None)
    if sc is None:
        sc = LaunchScratch()
        _TLS.scratch = sc
    return sc


# ---------------------------------------------------------------------------
# 设备能力 / 架构解析 / Stream 句柄查询
# ---------------------------------------------------------------------------

def device_cap(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def device_sm_count(device: torch.device | int | None = None) -> int:
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = max(1, int(torch.cuda.get_device_properties(idx).multi_processor_count))
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def device_l2_bytes(device: torch.device | int | None = None) -> int:
    if device is None or not torch.cuda.is_available():
        return 32 * 1024 * 1024
    if isinstance(device, int):
        idx = device
    elif device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
    else:
        return 32 * 1024 * 1024
    l2 = _L2_SIZE_CACHE.get(idx)
    if l2 is None:
        l2 = int(getattr(torch.cuda.get_device_properties(idx), "L2_cache_size", 0) or 0)
        if l2 <= 0:
            l2 = 32 * 1024 * 1024
        _L2_SIZE_CACHE[idx] = l2
    return l2


def parse_arch(arch: Any) -> tuple[int, int]:
    if arch is None:
        env = os.environ.get("LOOP_OMNI_NVRTC_ARCH", "").strip()
        if env:
            arch = env
        elif torch.cuda.is_available():
            return torch.cuda.get_device_capability()
        else:
            return (8, 9)
    if isinstance(arch, (tuple, list)) and len(arch) == 2:
        return int(arch[0]), int(arch[1])
    if isinstance(arch, int):
        return arch // 10, arch % 10
    s = str(arch).strip().lower()
    for prefix in ("sm_", "compute_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    if "." in s:
        p = s.split(".", 1)
        return int(p[0]), int(p[1])
    val = int(s)
    return val // 10, val % 10


def current_stream_ptr(device: torch.device | int | None = None) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


# ---------------------------------------------------------------------------
# NVRTC 与 CUDA Driver 动态库加载（二进制缓冲严守 ctypes.c_void_p）
# ---------------------------------------------------------------------------

def find_nvrtc_dll() -> str:
    """定位 `nvrtc64_*.dll` / `libnvrtc.so`（纯文件系统搜索，绝不触碰 CUDA Driver / GPU）。"""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates: list[str] = []
    if os.name == "nt":
        if torch_lib.is_dir():
            candidates.extend(sorted(glob.glob(str(torch_lib / "nvrtc64_*.dll"))))
        cuda_path = os.environ.get("CUDA_PATH", "")
        if cuda_path:
            candidates.extend(
                sorted(glob.glob(str(Path(cuda_path) / "bin" / "**" / "nvrtc64_*.dll"), recursive=True))
            )
        candidates.extend(
            sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\**\nvrtc64_*.dll", recursive=True))
        )
    else:
        if torch_lib.is_dir():
            candidates.extend(sorted(glob.glob(str(torch_lib / "libnvrtc.so*"))))
        candidates.extend(["libnvrtc.so"])

    for p in candidates:
        base = os.path.basename(p).lower()
        if "builtins" in base or "caffe2" in base or ".alt." in base:
            continue
        if Path(p).exists() or os.name != "nt":
            return p
    raise RuntimeError("未找到可用的 NVRTC 动态库（nvrtc64_*.dll / libnvrtc.so）")


def load_nvrtc_only() -> Any:
    """纯 CPU 加载 NVRTC 动态库并绑定精确 ctypes 签名（绝不调用 cuInit / torch.cuda）。"""
    global _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION
    if _NVRTC_LIB is not None:
        return _NVRTC_LIB
    with _INIT_LOCK:
        if _NVRTC_LIB is not None:
            return _NVRTC_LIB
        nvrtc_path = find_nvrtc_dll()
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            nvrtc_dir = str(Path(nvrtc_path).resolve().parent)
            if os.path.isdir(nvrtc_dir):
                os.add_dll_directory(nvrtc_dir)
        nvrtc = ctypes.CDLL(nvrtc_path) if os.name != "nt" else ctypes.WinDLL(nvrtc_path)

        nvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        nvrtc.nvrtcVersion.restype = ctypes.c_int
        nvrtc.nvrtcGetErrorString.argtypes = [ctypes.c_int]
        nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        if hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN"):
            nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
            nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int

        maj, min_ = ctypes.c_int(), ctypes.c_int()
        rc = nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))
        if rc != 0:
            raise RuntimeError(f"nvrtcVersion 调用失败：{rc}")

        _NVRTC_LIB = nvrtc
        _NVRTC_PATH = nvrtc_path
        _NVRTC_VERSION = (maj.value, min_.value)
        return nvrtc


def init_cuda_and_nvrtc() -> tuple[Any, Any]:
    """惰性加载 NVRTC 与 CUDA Driver API 并绑定当前主上下文，返回 `(nvrtc_lib, cu_lib)`。"""
    global _CUDA_INITIALIZED, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return _NVRTC_LIB, _CU_LIB
    nvrtc = load_nvrtc_only()
    with _INIT_LOCK:
        if _CUDA_INITIALIZED:
            return _NVRTC_LIB, _CU_LIB
        cu = ctypes.CDLL("libcuda.so") if os.name != "nt" else ctypes.WinDLL("nvcuda.dll")

        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cu.cuCtxGetCurrent.restype = ctypes.c_int
        cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        cu.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        cu.cuCtxSetCurrent.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        cu.cuModuleUnload.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        cu.cuFuncGetAttribute.restype = ctypes.c_int
        if hasattr(cu, "cuOccupancyMaxActiveBlocksPerMultiprocessor"):
            cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
            ]
            cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int

        rc = cu.cuInit(0)
        if rc != 0:
            raise RuntimeError(f"cuInit 失败：{rc}")

        torch.cuda.init()
        _ = torch.empty(1, device="cuda")
        rc = cu.cuCtxGetCurrent(ctypes.byref(_CU_CONTEXT))
        if rc != 0 or not _CU_CONTEXT.value:
            dev = torch.cuda.current_device()
            rc = cu.cuDevicePrimaryCtxRetain(ctypes.byref(_CU_CONTEXT), dev)
            if rc != 0:
                raise RuntimeError(f"cuDevicePrimaryCtxRetain 失败：{rc}")
            cu.cuCtxSetCurrent(_CU_CONTEXT)

        _CU_LIB = cu
        _CU_LAUNCH = cu.cuLaunchKernel
        _TLS.ctx_bound = True
        _CUDA_INITIALIZED = True
        return nvrtc, cu


def ensure_thread_ctx() -> None:
    """确保当前 OS 线程（含 PyTorch C++ autograd 后台反向线程）已绑定 CUDA Driver 上下文。"""
    if getattr(_TLS, "ctx_bound", False):
        return
    cur = ctypes.c_void_p()
    rc = _CU_LIB.cuCtxGetCurrent(ctypes.byref(cur))
    if rc != 0 or not cur.value:
        rc_set = _CU_LIB.cuCtxSetCurrent(_CU_CONTEXT)
        if rc_set != 0:
            raise RuntimeError(f"cuCtxSetCurrent 失败：{rc_set}")
    _TLS.ctx_bound = True


def nvrtc_available(*, load_dll: bool = True) -> bool:
    """检查当前环境是否支持 NVRTC CUDA 核执行。"""
    if not torch.cuda.is_available():
        return False
    try:
        if load_dll:
            load_nvrtc_only()
        else:
            find_nvrtc_dll()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# NVRTC 编译、SHA-256 原子磁盘缓存与 64-bit ELF .cubin 指标解析
# ---------------------------------------------------------------------------

def cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def parse_cubin_elf_metrics(cubin: bytes) -> dict[str, dict[str, int]]:
    """纯 CPU 解析 64-bit NVIDIA ELF `.cubin`，提取各核 `regs` / `shared_bytes` / `local_spill_bytes`。"""
    if len(cubin) < 64 or cubin[:4] != b"\x7fELF" or cubin[4] != 2:
        return {}
    e_shoff = struct.unpack_from("<Q", cubin, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum:
        return {}

    sections: list[tuple[int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type = struct.unpack_from("<II", cubin, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", cubin, off + 24)
        sh_link, sh_info = struct.unpack_from("<II", cubin, off + 40)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_info))

    str_off = sections[e_shstrndx][2]
    str_sz = sections[e_shstrndx][3]
    shstrtab = cubin[str_off:str_off + str_sz]

    def _sec_name(idx: int) -> str:
        end = shstrtab.find(b"\x00", idx)
        return shstrtab[idx:end].decode("ascii", "replace") if end >= 0 else ""

    sym_names_by_sec: dict[int, dict[int, str]] = {}
    for sec_i, (sh_name, sh_type, sh_offset, sh_size, sh_link, _sh_info) in enumerate(sections):
        if sh_type == 2 or _sec_name(sh_name) == ".symtab":  # SHT_SYMTAB
            if 0 <= sh_link < e_shnum and sh_size >= 24:
                _, _, str_o, str_s, _, _ = sections[sh_link]
                strtab = cubin[str_o:str_o + str_s]
                n_syms = sh_size // 24
                smap: dict[int, str] = {}
                for si in range(n_syms):
                    st_name = struct.unpack_from("<I", cubin, sh_offset + si * 24)[0]
                    end = strtab.find(b"\x00", st_name)
                    smap[si] = strtab[st_name:end].decode("ascii", "replace") if end >= 0 else ""
                sym_names_by_sec[sec_i] = smap

    metrics: dict[str, dict[str, int]] = {}
    for sh_name, _sh_type, sh_offset, sh_size, sh_link, sh_info in sections:
        name = _sec_name(sh_name)
        if name.startswith(".text."):
            kname = name[len(".text."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["regs"] = max(entry["regs"], (sh_info >> 24) & 0xFF)
        elif name.startswith(".nv.shared."):
            kname = name[len(".nv.shared."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["shared_bytes"] = int(sh_size)
        elif name.startswith(".nv.local."):
            kname = name[len(".nv.local."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(sh_size))
        elif name == ".nv.info":
            smap = sym_names_by_sec.get(sh_link, {})
            data = cubin[sh_offset:sh_offset + sh_size]
            pos = 0
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 4:
                    payload = data[pos:pos + val_or_sz]
                    pos += val_or_sz
                    if len(payload) >= 8 and attr in (0x11, 0x12, 0x2F):
                        sym_idx, val = struct.unpack_from("<II", payload, 0)
                        kname = smap.get(sym_idx, "")
                        if kname in metrics or (kname and not kname.startswith("$")):
                            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
                            if attr == 0x2F:
                                entry["regs"] = max(entry["regs"], int(val))
                            else:
                                entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(val))
                elif fmt in (1, 2, 3):
                    pass
                else:
                    break
        elif name.startswith(".nv.info."):
            kname = name[len(".nv.info."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            data = cubin[sh_offset:sh_offset + sh_size]
            pos = 0
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 4:
                    payload = data[pos:pos + val_or_sz]
                    pos += val_or_sz
                    if attr == 0x11 and len(payload) >= 4:
                        frame_sz = struct.unpack_from("<I", payload, 4 if len(payload) >= 8 else 0)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(frame_sz))
                    elif attr == 0x12 and len(payload) >= 8:
                        st_sz = struct.unpack_from("<I", payload, 4)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(st_sz))
                    elif attr == 0x2F and len(payload) >= 8:
                        reg_cnt = struct.unpack_from("<I", payload, 4)[0]
                        entry["regs"] = max(entry["regs"], int(reg_cnt))
                elif fmt in (1, 2, 3):
                    pass
                else:
                    break
    return metrics


def compile_nvrtc_raw(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str = "nvrtc",
    prog_name: str | None = None,
    prefer_cubin: bool = True,
    allow_ptx_fallback: bool = True,
) -> tuple[bytes, str, str]:
    """纯 CPU 调用 NVRTC 编译 CUDA C++ 源码（绝不触碰 GPU / cuInit），返回 `(binary, kind, compile_log)`。"""
    nvrtc = load_nvrtc_only()
    can_cubin = prefer_cubin and hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts: list[tuple[str, list[str]]] = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    if allow_ptx_fallback or not attempts:
        attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    cu_name = (prog_name or f"{tag}_kernel.cu").encode("utf-8")
    src_bytes = source.encode("utf-8")
    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, cu_name, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram ({tag}) 失败：{rc}")
        try:
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_text = ""
            if log_sz.value > 1:
                log_buf = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(log_buf, ctypes.c_void_p))
                log_text = log_buf.value.decode("utf-8", "replace").strip("\x00").strip()

            if rc != 0:
                last_err = (
                    f"{tag}/{kind} 编译失败 ({nvrtc.nvrtcGetErrorString(rc).decode('utf-8', 'replace')}):\n"
                    f"{log_text}"
                )
                continue

            sz = ctypes.c_size_t()
            if kind == "cubin":
                rc = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
                if rc != 0 or sz.value == 0:
                    last_err = f"nvrtcGetCUBINSize 失败：{rc}"
                    continue
                buf = (ctypes.c_ubyte * sz.value)()
                rc = nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p))
                if rc != 0:
                    last_err = f"nvrtcGetCUBIN 失败：{rc}"
                    continue
                return bytes(buf), "cubin", log_text
            else:
                rc = nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
                if rc != 0 or sz.value == 0:
                    last_err = f"nvrtcGetPTXSize 失败：{rc}"
                    continue
                buf = (ctypes.c_ubyte * sz.value)()
                rc = nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p))
                if rc != 0:
                    last_err = f"nvrtcGetPTX 失败：{rc}"
                    continue
                return bytes(buf), "ptx", log_text
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC 编译 ({tag}) 全部失败：\n{last_err}")


def compile_nvrtc_cached(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str,
    cache_prefix: str | None = None,
    key_prefix: str | None = None,
    prog_name: str | None = None,
    prefer_cubin: bool = True,
    allow_ptx_fallback: bool = True,
    use_cache: bool = True,
) -> tuple[bytes, str, bool, str]:
    """纯 CPU NVRTC 编译 + SHA-256 原子磁盘缓存（`.cubin` 优先，自动回退 `compute_{maj}{min}` `.ptx`）。

    返回 `(raw_binary, bin_kind, cache_hit, compile_log)`。
    """
    load_nvrtc_only()
    disable_cache = (not use_cache) or (os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1")

    kp = f"tag={tag}|" if key_prefix is None else key_prefix
    key_payload = (
        f"{kp}nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = cache_dir()
    cp = tag if cache_prefix is None else cache_prefix
    cubin_path = cdir / f"{cp}_{digest}.cubin"
    ptx_path = cdir / f"{cp}_{digest}.ptx"

    if not disable_cache:
        if prefer_cubin and cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True, ""
        if (not prefer_cubin) and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""
        if prefer_cubin and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""

    raw, kind, log_text = compile_nvrtc_raw(
        source,
        sm_major,
        sm_minor,
        flags,
        tag=tag,
        prog_name=prog_name,
        prefer_cubin=prefer_cubin,
        allow_ptx_fallback=allow_ptx_fallback,
    )
    if not disable_cache:
        target_path = cubin_path if kind == "cubin" else ptx_path
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, target_path)
    return raw, kind, False, log_text


# ---------------------------------------------------------------------------
# CUDA Driver 模块加载、`cuFuncGetAttribute` 查询与核发射
# ---------------------------------------------------------------------------

def query_kernel_attrs(fn: ctypes.c_void_p) -> dict[str, int]:
    """查询单个已加载 CUDA 核函数的 `local_spill_bytes` / `regs` / `shared_bytes`。"""
    cu = _CU_LIB
    v = ctypes.c_int()

    def _attr(a: int) -> int:
        cu.cuFuncGetAttribute(ctypes.byref(v), a, fn)
        return int(v.value)

    return {
        "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
        "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
    }


def load_cuda_module(
    raw_bin: bytes,
    bin_kind: str,
    func_names: Sequence[str],
    *,
    tag: str = "nvrtc",
    extra_func_names: Sequence[str] = (),
) -> dict[str, Any]:
    """经 `ctypes.c_void_p` 加载 `.cubin`/`.ptx` 模块并提取全部核函数句柄与属性。"""
    init_cuda_and_nvrtc()
    ensure_thread_ctx()
    cu = _CU_LIB

    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc == 201:
        _TLS.ctx_bound = False
        _ = torch.zeros(1, device=torch.device("cuda", torch.cuda.current_device()))
        ensure_thread_ctx()
        rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData ({tag}/{bin_kind}) 失败：{rc}")

    primary_set = set(func_names)
    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    extra_meta: dict[str, dict[str, int]] = {}
    for name in (*func_names, *extra_func_names):
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction ({tag}/{name}) 失败：{rc}")
        funcs[name] = fn
        attrs = query_kernel_attrs(fn)
        if name in primary_set:
            meta[name] = attrs
        else:
            extra_meta[name] = attrs

    entry: dict[str, Any] = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
    }
    if extra_func_names:
        entry["extra_meta"] = extra_meta
    return entry


def compile_and_load_module(
    source: str,
    func_names: Sequence[str],
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str,
    cache_prefix: str | None = None,
    key_prefix: str | None = None,
    prog_name: str | None = None,
    extra_func_names: Sequence[str] = (),
    include_sm: bool = False,
    include_sm_count: bool = False,
) -> dict[str, Any]:
    """编译（命中磁盘缓存时零编译）并加载 CUDA Driver 模块，返回函数句柄与寄存器/溢出元数据。"""
    init_cuda_and_nvrtc()
    raw_bin, bin_kind, cache_hit, _ = compile_nvrtc_cached(
        source,
        sm_major,
        sm_minor,
        flags,
        tag=tag,
        cache_prefix=cache_prefix,
        key_prefix=key_prefix,
        prog_name=prog_name,
        prefer_cubin=True,
        use_cache=True,
    )
    entry = load_cuda_module(
        raw_bin,
        bin_kind,
        func_names,
        tag=tag,
        extra_func_names=extra_func_names,
    )
    entry["bin_kind"] = bin_kind
    entry["cache_hit"] = cache_hit
    if include_sm:
        entry["sm"] = f"sm_{sm_major}{sm_minor}"
    if include_sm_count:
        entry["sm_count"] = device_sm_count()
    return entry


def launch_raw(
    fn: ctypes.c_void_p,
    gx: int,
    gy: int,
    gz: int,
    bx: int,
    by: int,
    bz: int,
    stream_ptr: int,
    c_params: Any,
    shared_bytes: int = 0,
) -> None:
    """直接发射 `cuLaunchKernel`（含后台 autograd 线程 `rc == 201` 上下文自愈重试）。"""
    if not getattr(_TLS, "ctx_bound", False):
        ensure_thread_ctx()
    rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, c_params, None)
    if rc == 201:
        _TLS.ctx_bound = False
        ensure_thread_ctx()
        rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


def launch_args(
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    spec: tuple[tuple[str, int | float], ...],
    shared_bytes: int = 0,
) -> None:
    """基于线程私有 `LaunchScratch` 的零分配 `cuLaunchKernel` 发射器。

    `spec` 元素为 `('u64'|'i32'|'i64'|'f32', value)`。
    """
    if not getattr(_TLS, "ctx_bound", False):
        ensure_thread_ctx()
    sc = get_scratch()
    iu = ii = il = iff = 0
    ptrs = sc.ptrs_arr
    for idx, (kind, val) in enumerate(spec):
        if kind == "u64":
            sc.u64[iu].value = int(val)
            ptrs[idx] = sc.u64_addr[iu]
            iu += 1
        elif kind == "i32":
            sc.i32[ii].value = int(val)
            ptrs[idx] = sc.i32_addr[ii]
            ii += 1
        elif kind == "i64":
            sc.i64[il].value = int(val)
            ptrs[idx] = sc.i64_addr[il]
            il += 1
        elif kind == "f32":
            sc.f32[iff].value = float(val)
            ptrs[idx] = sc.f32_addr[iff]
            iff += 1
        else:
            raise ValueError(f"未知参数类型：{kind}")
    rc = _CU_LAUNCH(
        fn,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        shared_bytes,
        stream_ptr,
        ptrs,
        None,
    )
    if rc == 201:
        _TLS.ctx_bound = False
        ensure_thread_ctx()
        rc = _CU_LAUNCH(
            fn,
            grid[0], grid[1], grid[2],
            block[0], block[1], block[2],
            shared_bytes,
            stream_ptr,
            ptrs,
            None,
        )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")



# ---------------------------------------------------------------------------
# 线程安全进程内 CUDA Driver 模块池（参考 F:\agi nvrtc_utils.CudaModulePool）
# ---------------------------------------------------------------------------

class CudaModulePool:
    """线程安全的进程内已编译 CUDA Driver 模块与核函数句柄池。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[Any, dict[str, Any]] = {}

    def get_or_compile(
        self,
        key: Any,
        source: str,
        func_names: Sequence[str],
        sm_major: int,
        sm_minor: int,
        flags: list[str],
        *,
        tag: str,
        cache_prefix: str | None = None,
        key_prefix: str | None = None,
        prog_name: str | None = None,
        extra_func_names: Sequence[str] = (),
        include_sm: bool = False,
        include_sm_count: bool = False,
    ) -> dict[str, Any]:
        """按 `key` 获取或编译加载 CUDA 模块（线程安全，命中进程内池时零开销）。"""
        cached = self._entries.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                return cached
            entry = compile_and_load_module(
                source,
                func_names,
                sm_major,
                sm_minor,
                flags,
                tag=tag,
                cache_prefix=cache_prefix,
                key_prefix=key_prefix,
                prog_name=prog_name,
                extra_func_names=extra_func_names,
                include_sm=include_sm,
                include_sm_count=include_sm_count,
            )
            self._entries[key] = entry
            return entry

    def get(self, key: Any, default: Any = None) -> Any:
        return self._entries.get(key, default)

    def keys(self) -> tuple[Any, ...]:
        with self._lock:
            return tuple(self._entries.keys())

    def __contains__(self, key: Any) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self, *, unload: bool = False) -> None:
        """清空进程内模块池；`unload=True` 时同时调用 `cuModuleUnload` 释放驱动模块。"""
        with self._lock:
            if unload and _CU_LIB is not None:
                for entry in self._entries.values():
                    mod = entry.get("module")
                    if mod:
                        try:
                            _CU_LIB.cuModuleUnload(mod)
                        except Exception:
                            pass
            self._entries.clear()


__all__ = [
    "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK",
    "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_NUM_REGS",
    "LaunchScratch",
    "get_scratch",
    "get_nvrtc_path",
    "get_nvrtc_version",
    "resolve_live_attr",
    "device_cap",
    "device_sm_count",
    "device_l2_bytes",
    "parse_arch",
    "current_stream_ptr",
    "find_nvrtc_dll",
    "load_nvrtc_only",
    "init_cuda_and_nvrtc",
    "ensure_thread_ctx",
    "nvrtc_available",
    "cache_dir",
    "parse_cubin_elf_metrics",
    "compile_nvrtc_raw",
    "compile_nvrtc_cached",
    "query_kernel_attrs",
    "load_cuda_module",
    "compile_and_load_module",
    "launch_raw",
    "launch_args",
    "CudaModulePool",
]
