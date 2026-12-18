# -*- coding: utf-8 -*-
"""零第三方依赖 NVRTC CUDA C++ KDA+（Chunkwise Parallel WY）前/反向核模块。

契约 A（Loop-Omni v0.3.0）：
- 导出接口：
  - `kda_plus_available() -> bool`
  - `get_kda_plus_kernel_info(head_dim=None, arch=None) -> dict`
  - `compile_kda_plus_offline(arch=None) -> dict`
  - `kda_plus_chunk_wy_eager(q, k, v, log_alpha, beta_e, beta_w, reset_mask=None, initial_state=None, chunk_size=64, return_final_state=False)`
  - `kda_plus_chunk_wy_nvrtc(q, k, v, log_alpha, beta_e, beta_w, reset_mask=None, initial_state=None, chunk_size=64, return_final_state=False)`
- 核心数学：
  - 等效写入值 `v' = (beta_w / (beta_e + 1e-6)) * v`，直接复用标准单-`beta` Chunkwise Parallel WY；
  - 分块下三角矩阵 `(I + tril(beta_e * M_kk))` 求逆与 WY 状态递推全程在 FP32 中执行，防止 `beta_e > 1` 反射态条件数爆炸；
  - 严格采用 log-space 差值 `exp(g_i - g_j)`（`g_i <= g_j`）避免负指数分离造成的 `exp(-g_j)` 上溢或 `0 * inf = NaN`；
  - 有界相对惊喜度 `eta_tilde = stopgrad(||v - v_hat||_2 / (||v||_2 + ||v_hat||_2 + 1e-6))` 严格 detached 且 ∈ [0, 1]。
- 工程红线：
  - 零第三方依赖（仅标准库 ctypes 加载 nvrtc64_*.dll/libnvrtc.so 与 nvcuda.dll/libcuda.so）；
  - 所有二进制缓冲指针严格使用 `ctypes.c_void_p`（严禁 `c_char_p`）；
  - SHA-256 原子磁盘缓存 `.cubin`（回退 `.ptx`），宏体内严禁 `#pragma unroll`，全核 `local_spill_bytes == 0` 且兼容 `torch.cuda.CUDAGraph`。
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
from typing import Any

import torch

# ---------------------------------------------------------------------------
# CUDA Driver API / NVRTC ctypes 封装
# ---------------------------------------------------------------------------

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_INIT_LOCK = threading.Lock()
_CUDA_INITIALIZED = False
_NVRTC_LIB = None
_NVRTC_PATH: str | None = None
_NVRTC_VERSION: tuple[int, int] | None = None
_CU_LIB = None
_CU_LAUNCH = None
_CU_CONTEXT = ctypes.c_void_p()
_CU_TLS = threading.local()
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_KERNEL_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "ptrs_arr", "u64_addr", "i32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(28)]
        self.i32 = [ctypes.c_int32(0) for _ in range(16)]
        self.ptrs_arr = (ctypes.c_void_p * 44)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]


def _get_scratch() -> _LaunchScratch:
    sc = getattr(_CU_TLS, "scratch", None)
    if sc is None:
        sc = _LaunchScratch()
        _CU_TLS.scratch = sc
    return sc


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = 0 if device.index is None else int(device.index)
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(device)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def _parse_arch(arch: Any) -> tuple[int, int]:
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
    if val >= 100:
        return val // 10, val % 10
    return val // 10, val % 10


def _find_nvrtc_dll() -> str:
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


def _load_nvrtc_only():
    """纯 CPU 加载 NVRTC 动态库（绝不触碰 CUDA Driver / Context）。"""
    global _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION
    if _NVRTC_LIB is not None:
        return _NVRTC_LIB
    with _INIT_LOCK:
        if _NVRTC_LIB is not None:
            return _NVRTC_LIB
        nvrtc_path = _find_nvrtc_dll()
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


def _init_cuda_and_nvrtc() -> None:
    global _CUDA_INITIALIZED, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return
    _load_nvrtc_only()
    with _INIT_LOCK:
        if _CUDA_INITIALIZED:
            return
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
        _CU_TLS.ctx_bound = True
        _CUDA_INITIALIZED = True


def _ensure_thread_ctx() -> None:
    if getattr(_CU_TLS, "ctx_bound", False):
        return
    cur = ctypes.c_void_p()
    rc = _CU_LIB.cuCtxGetCurrent(ctypes.byref(cur))
    if rc != 0 or not cur.value:
        rc = _CU_LIB.cuCtxSetCurrent(_CU_CONTEXT)
        if rc != 0:
            raise RuntimeError(f"cuCtxSetCurrent 失败：{rc}")
    _CU_TLS.ctx_bound = True


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _parse_cubin_elf_metrics(cubin: bytes) -> dict[str, dict[str, int]]:
    """纯 CPU 解析 64-bit NVIDIA ELF .cubin 提取 regs / shared_bytes / local_spill_bytes。"""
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


def _compile_source_offline(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str = "kda_plus",
    prefer_cubin: bool = True,
    use_cache: bool = True,
) -> tuple[bytes, str, bool, str]:
    nvrtc = _load_nvrtc_only()
    disable_cache = (not use_cache) or (os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1")

    key_payload = (
        f"tag={tag}|nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"{tag}_{digest}.cubin"
    ptx_path = cdir / f"{tag}_{digest}.ptx"

    if not disable_cache:
        if prefer_cubin and cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True, ""
        if (not prefer_cubin) and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""
        if prefer_cubin and ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True, ""

    can_cubin = prefer_cubin and hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts: list[tuple[str, list[str]]] = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        prog_name = f"{tag}_kernel.cu".encode("utf-8")
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, prog_name, 0, None, None)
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
                log_text = log_buf.value.decode("utf-8", "replace").strip()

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
                raw = bytes(buf)
                target_path = cubin_path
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
                raw = bytes(buf)
                target_path = ptx_path

            if not disable_cache:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target_path)
            return raw, kind, False, log_text
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC 编译 ({tag}) 全部失败：\n{last_err}")


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str], *, tag: str = "kda_plus") -> tuple[bytes, str, bool]:
    _init_cuda_and_nvrtc()
    raw, kind, hit, _ = _compile_source_offline(source, sm_major, sm_minor, flags, tag=tag, prefer_cubin=True, use_cache=True)
    return raw, kind, hit


# ---------------------------------------------------------------------------
# NVRTC CUDA C++ 核函数源码（Chunkwise Parallel WY KDA+，全程 FP32）
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef BV
#define BV 8
#endif

#define C_MAX 64
#define WARP_GROUPS 4
#define ROWS_PER_GROUP (HEAD_DIM / WARP_GROUPS)
#define SCAN_TILE 8

static __device__ __forceinline__ float warp_sum_groups(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

static __device__ __forceinline__ float half_warp_sum_16(float v, unsigned int mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

static __device__ __forceinline__ float load_elem(const void* base, long long idx, int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(base)[idx];
    } else if (dtype_code == 1) {
        unsigned short h = reinterpret_cast<const unsigned short*>(base)[idx];
        return __uint_as_float(((unsigned int)h) << 16);
    } else {
        unsigned short h = reinterpret_cast<const unsigned short*>(base)[idx];
        float r;
        asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
        return r;
    }
}

static __device__ __forceinline__ void store_elem(void* base, long long idx, float val, int dtype_code) {
    if (dtype_code == 0) {
        reinterpret_cast<float*>(base)[idx] = val;
    } else if (dtype_code == 1) {
        unsigned short h;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(val));
        reinterpret_cast<unsigned short*>(base)[idx] = h;
    } else {
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(val));
        reinterpret_cast<unsigned short*>(base)[idx] = h;
    }
}

// 在 SMEM 中原位将 sh_A (64x64 严格下三角) 反演为 sh_T = (I + sh_A)^(-1)
// 利用 sh_tmp[1024] 作 8->16->32->64 分块倍增临时区
static __device__ __forceinline__ void invert_unit_lower_64(
    float sh_T[64][65],
    const float sh_A[64][65],
    float* sh_tmp,
    int L,
    int tid
) {
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // 1. 8 个 8x8 对角块原位前代求解
    if (tid < 64) {
        const int blk = tid >> 3;
        const int col_in_blk = tid & 7;
        const int base = blk * 8;
        const int j = base + col_in_blk;
        for (int r = 1; r < 8; ++r) {
            const int i = base + r;
            if (col_in_blk < r && i < L) {
                float acc = 0.0f;
                for (int m = j; m < i; ++m) {
                    acc -= sh_A[i][m] * sh_T[m][j];
                }
                sh_T[i][j] = acc;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 2. 3 级倍增合并非对角块：sz = 8, 16, 32 -> T_21 = -T_22 * A_21 * T_11
    for (int level = 0; level < 3; ++level) {
        const int sz = 8 << level;
        const int n_tiles = 4 >> level;
        const int total_elems = n_tiles * sz * sz; // 256, 512, 1024
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int tile_sq = sz * sz;
            const int t_idx = idx / tile_sq;
            const int rem = idx - t_idx * tile_sq;
            const int r = rem / sz;
            const int c = rem - r * sz;
            const int row0 = t_idx * (2 * sz) + sz;
            const int col0 = t_idx * (2 * sz);
            const int i = row0 + r;
            float sum = 0.0f;
            if (i < L) {
                for (int m = c; m < sz; ++m) {
                    sum += sh_A[i][col0 + m] * sh_T[col0 + m][col0 + c];
                }
            }
            sh_tmp[idx] = sum;
        }
        __syncthreads();

        for (int idx = tid; idx < total_elems; idx += 128) {
            const int tile_sq = sz * sz;
            const int t_idx = idx / tile_sq;
            const int rem = idx - t_idx * tile_sq;
            const int r = rem / sz;
            const int c = rem - r * sz;
            const int row0 = t_idx * (2 * sz) + sz;
            const int col0 = t_idx * (2 * sz);
            const int i = row0 + r;
            const int j = col0 + c;
            if (i < L) {
                float sum = 0.0f;
                for (int m = 0; m <= r; ++m) {
                    sum -= sh_T[i][row0 + m] * sh_tmp[t_idx * tile_sq + m * sz + c];
                }
                sh_T[i][j] = sum;
            }
        }
        __syncthreads();
    }
}

// Kernel 1: 分块内部准备（每 CTA 负责一个 (bh, c) 块）
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_intra_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    float* __restrict__ M_kk_buf,      // [BH, N_c, C_MAX, C_MAX]
    float* __restrict__ M_qk_buf,      // [BH, N_c, C_MAX, C_MAX]
    float* __restrict__ T_wy_buf,      // [BH, N_c, C_MAX, C_MAX]
    float* __restrict__ W_wy_buf,      // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ U_loc_buf,     // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ K_init_buf,    // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ Q_init_buf,    // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ K_end_buf,     // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ g_last_exp_buf,// [BH, N_c, HEAD_DIM]
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset,
    int dtype_code
) {
    __shared__ float sh_m1[64][65];
    __shared__ float sh_m2[64][65];
    __shared__ float sh_g[64][17];
    __shared__ float sh_k[64][17];
    __shared__ float sh_q[64][17];
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ float sh_bw[64];
    __shared__ int sh_s_last;

    const int tid = threadIdx.x;
    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_mat_base = ((long long)bh * N_c + c) * C_MAX * C_MAX;
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m1[i][j] = 0.0f;
        sh_m2[i][j] = 0.0f;
    }

    if (tid < 64) {
        if (tid < L) {
            const int t = t0 + tid;
            const long long bth = ((long long)b * T + t) * H + h;
            const float be = beta_e[bth];
            const float bw = beta_w[bth];
            sh_be[tid] = be;
            sh_bw[tid] = bw;
            sh_r[tid] = (has_reset && reset_mask[(long long)b * T + t] != 0) ? 1 : 0;
        } else {
            sh_be[tid] = 0.0f;
            sh_bw[tid] = 0.0f;
            sh_r[tid] = 0;
            sh_seg[tid] = 999999;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int tau = 0; tau < L; ++tau) {
            acc += sh_r[tau];
            sh_seg[tau] = acc;
        }
        sh_s_last = (L > 0) ? sh_seg[L - 1] : 0;
    }
    __syncthreads();
    const int s_last = sh_s_last;

    // 1. 按 16 维分片流式加载 q/k/log_alpha，计算 g_seg, K_init, Q_init, K_end, M_kk, M_qk
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4; // 0..7
        for (int tau = tau0; tau < L; tau += 8) {
            const int t = t0 + tau;
            const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            sh_g[tau][d_loc] = log_alpha[idx_elem];
            sh_k[tau][d_loc] = load_elem(k_in, idx_elem, dtype_code);
            sh_q[tau][d_loc] = load_elem(q_in, idx_elem, dtype_code);
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) {
                    g_acc = 0.0f;
                } else {
                    g_acc += sh_g[tau][tid];
                }
                sh_g[tau][tid] = g_acc;
            }
            const float g_last = (L > 0) ? sh_g[L - 1][tid] : 0.0f;
            g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d_base + tid] = (s_last == 0) ? expf(g_last) : 0.0f;
        }
        __syncthreads();

        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long out_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const float g_last = sh_g[L - 1][d_loc];
                const float k_val = sh_k[tau][d_loc];
                const float q_val = sh_q[tau][d_loc];
                const int seg_t = sh_seg[tau];
                const float e_init = (seg_t == 0) ? expf(g_tau) : 0.0f;
                const float e_end = (seg_t == s_last) ? expf(g_last - g_tau) : 0.0f;
                K_init_buf[out_off] = e_init * k_val;
                Q_init_buf[out_off] = e_init * q_val;
                K_end_buf[out_off] = e_end * k_val;
            } else {
                K_init_buf[out_off] = 0.0f;
                Q_init_buf[out_off] = 0.0f;
                K_end_buf[out_off] = 0.0f;
            }
        }

        for (int idx = tid; idx < 2080; idx += 128) {
            const int u = idx / 65;
            const int v = idx - u * 65;
            const int i = (v <= u) ? u : (63 - u);
            const int j = (v <= u) ? v : (64 - v);
            if (i < L && sh_seg[i] == sh_seg[j]) {
                float s_kk = 0.0f;
                float s_qk = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    const float e = expf(sh_g[i][d] - sh_g[j][d]);
                    const float kj = sh_k[j][d];
                    s_kk += sh_k[i][d] * e * kj;
                    s_qk += sh_q[i][d] * e * kj;
                }
                if (j < i) sh_m1[i][j] += s_kk;
                sh_m2[i][j] += s_qk;
            }
        }
        __syncthreads();
    }

    // 2. 写出 M_kk 与 M_qk；构造 A = beta_e * M_kk 进 sh_m2，并反演 T_wy = (I + A)^(-1) 进 sh_m1
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        const float mkk = sh_m1[i][j];
        const float mqk = sh_m2[i][j];
        M_kk_buf[chunk_mat_base + idx] = mkk;
        M_qk_buf[chunk_mat_base + idx] = mqk;
        sh_m2[i][j] = (j < i && i < L && sh_seg[i] == sh_seg[j]) ? (sh_be[i] * mkk) : 0.0f;
    }
    __syncthreads();

    invert_unit_lower_64(sh_m1, sh_m2, &sh_g[0][0], L, tid);

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        T_wy_buf[chunk_mat_base + idx] = sh_m1[i][j];
    }
    __syncthreads();

    // 3. 计算 W_wy = T_wy * (beta_e * K_init) 与 U_local = T_wy * (beta_e * v_prime)
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            const int t = t0 + tau;
            const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            const float be = sh_be[tau];
            const float v_val = load_elem(v_in, idx_elem, dtype_code);
            sh_k[tau][d_loc] = be * K_init_buf[off];
            sh_q[tau][d_loc] = sh_bw[tau] / (be + 1e-6f) * be * v_val; // beta_e * v_prime
        }
        __syncthreads();

        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                float w_acc = 0.0f;
                float u_acc = 0.0f;
                const int seg_t = sh_seg[tau];
                for (int j = 0; j <= tau; ++j) {
                    if (sh_seg[j] == seg_t) {
                        const float tw = sh_m1[tau][j];
                        w_acc += tw * sh_k[j][d_loc];
                        u_acc += tw * sh_q[j][d_loc];
                    }
                }
                W_wy_buf[off] = w_acc;
                U_loc_buf[off] = u_acc;
            } else {
                W_wy_buf[off] = 0.0f;
                U_loc_buf[off] = 0.0f;
            }
        }
        __syncthreads();
    }
}

// Kernel 2: 块间状态扫描（每 warp 负责 (bh, col_blk) 的 BV=8 列，S_c 驻留寄存器）
extern "C" __global__ __launch_bounds__(32) void kda_plus_fwd_scan_kernel(
    const float* __restrict__ W_wy_buf,
    const float* __restrict__ U_loc_buf,
    const float* __restrict__ K_end_buf,
    const float* __restrict__ g_last_exp_buf,
    const float* __restrict__ init_state,
    float* __restrict__ S_chunks_buf,
    float* __restrict__ U_buf,
    float* __restrict__ final_state,
    int BH,
    int T,
    int C,
    int N_c,
    int has_init,
    int has_final
) {
    __shared__ float sh_w[SCAN_TILE][HEAD_DIM];
    __shared__ float sh_ke[SCAN_TILE][HEAD_DIM];
    __shared__ float sh_u[SCAN_TILE][BV];
    __shared__ float sh_gl[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_loc = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + col_loc;
    const bool valid_col = (col < HEAD_DIM);
    (void)BH;

    float s[ROWS_PER_GROUP];
    if (has_init && valid_col) {
        const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            s[u] = init_state[s_base + (long long)i * HEAD_DIM + col];
        }
    } else {
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            s[u] = 0.0f;
        }
    }

    for (int c = 0; c < N_c; ++c) {
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        if (valid_col) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                S_chunks_buf[ck_base + (long long)i * HEAD_DIM + col] = s[u];
            }
        }

        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        for (int d = tid; d < HEAD_DIM; d += 32) {
            sh_gl[d] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d];
        }

        float acc_ku[ROWS_PER_GROUP];
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            acc_ku[u] = 0.0f;
        }

        for (int tau0 = 0; tau0 < L; tau0 += SCAN_TILE) {
            const int tl = min(SCAN_TILE, L - tau0);
            for (int tau = 0; tau < tl; ++tau) {
                const long long row_off = vec_base + (long long)(tau0 + tau) * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += 32) {
                    sh_w[tau][d] = W_wy_buf[row_off + d];
                    sh_ke[tau][d] = K_end_buf[row_off + d];
                }
            }
            for (int tau = g; tau < tl; tau += WARP_GROUPS) {
                const long long row_off = vec_base + (long long)(tau0 + tau) * HEAD_DIM;
                sh_u[tau][col_loc] = valid_col ? U_loc_buf[row_off + col] : 0.0f;
            }
            __syncwarp();

            for (int tau = 0; tau < tl; ++tau) {
                float dot_w = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    dot_w += sh_w[tau][i] * s[u];
                }
                const float wu = warp_sum_groups(dot_w);
                const float u_val = sh_u[tau][col_loc] - wu;
                if (g == 0 && valid_col) {
                    U_buf[vec_base + (long long)(tau0 + tau) * HEAD_DIM + col] = u_val;
                }
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    acc_ku[u] += sh_ke[tau][i] * u_val;
                }
            }
            __syncwarp();
        }

        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            s[u] = sh_gl[i] * s[u] + acc_ku[u];
        }
        __syncwarp();
    }

    if (has_final && valid_col) {
        const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            final_state[s_base + (long long)i * HEAD_DIM + col] = s[u];
        }
    }
}

// Kernel 3: 并行计算 Y 与 detached eta_tilde（每 CTA 负责一个 (bh, c) 块）
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_out_kernel(
    const void* __restrict__ v_in,
    const float* __restrict__ M_kk_buf,
    const float* __restrict__ M_qk_buf,
    const float* __restrict__ K_init_buf,
    const float* __restrict__ Q_init_buf,
    const float* __restrict__ S_chunks_buf,
    const float* __restrict__ U_buf,
    void* __restrict__ y_out,
    float* __restrict__ eta_tilde_out,
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int dtype_code
) {
    __shared__ float sh_mat[64][65];
    __shared__ float sh_u[64][17];
    __shared__ float sh_s[HEAD_DIM][17];
    __shared__ float sh_nrm_v[64];
    __shared__ float sh_nrm_vh[64];
    __shared__ float sh_nrm_diff[64];

    const int tid = threadIdx.x;
    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_mat_base = ((long long)bh * N_c + c) * C_MAX * C_MAX;
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;
    const long long ck_s_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;

    if (tid < 64) {
        sh_nrm_v[tid] = 0.0f;
        sh_nrm_vh[tid] = 0.0f;
        sh_nrm_diff[tid] = 0.0f;
    }

    // 1. 先载入 M_qk 计算 Y_intra，再载入 M_kk 计算 v_hat_intra
    // 为了少占 SMEM 且减少 S 读取，分 16 列分片同时算 Y 与 v_hat？
    // S 块需按列分片：sh_s[HEAD_DIM][17]，而 M_qk / M_kk 共用 sh_mat[64][65]
    // 第 1 遍用 M_qk 算 Y 并写回 y_out；第 2 遍用 M_kk 算 v_hat 并累加范数输出 eta_tilde！

    // Pass A: Y = Q_init * S_c + M_qk * U
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_mat[i][j] = M_qk_buf[chunk_mat_base + idx];
    }
    __syncthreads();

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int row0 = tid >> 4;
        for (int r = row0; r < HEAD_DIM; r += 8) {
            sh_s[r][d_loc] = S_chunks_buf[ck_s_base + (long long)r * HEAD_DIM + d_base + d_loc];
        }
        for (int tau = row0; tau < L; tau += 8) {
            sh_u[tau][d_loc] = U_buf[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc];
        }
        __syncthreads();

        for (int tau = row0; tau < L; tau += 8) {
            float y_val = 0.0f;
            const long long q_row = chunk_vec_base + (long long)tau * HEAD_DIM;
            for (int r = 0; r < HEAD_DIM; ++r) {
                y_val += Q_init_buf[q_row + r] * sh_s[r][d_loc];
            }
            for (int j = 0; j <= tau; ++j) {
                y_val += sh_mat[tau][j] * sh_u[j][d_loc];
            }
            const int t = t0 + tau;
            const long long out_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            store_elem(y_out, out_idx, y_val, dtype_code);
        }
        __syncthreads();
    }

    // Pass B: v_hat = K_init * S_c + M_kk * U, eta_tilde = ||v - v_hat|| / (||v|| + ||v_hat|| + 1e-6)
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_mat[i][j] = M_kk_buf[chunk_mat_base + idx];
    }
    __syncthreads();

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int row0 = tid >> 4;
        for (int r = row0; r < HEAD_DIM; r += 8) {
            sh_s[r][d_loc] = S_chunks_buf[ck_s_base + (long long)r * HEAD_DIM + d_base + d_loc];
        }
        for (int tau = row0; tau < L; tau += 8) {
            sh_u[tau][d_loc] = U_buf[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc];
        }
        __syncthreads();

        const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + row0;
            float s_v = 0.0f, s_vh = 0.0f, s_d = 0.0f;
            if (tau < L) {
                float vh_val = 0.0f;
                const long long k_row = chunk_vec_base + (long long)tau * HEAD_DIM;
                for (int r = 0; r < HEAD_DIM; ++r) {
                    vh_val += K_init_buf[k_row + r] * sh_s[r][d_loc];
                }
                for (int j = 0; j < tau; ++j) {
                    vh_val += sh_mat[tau][j] * sh_u[j][d_loc];
                }
                const int t = t0 + tau;
                const long long v_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
                const float v_val = load_elem(v_in, v_idx, dtype_code);
                const float dv = v_val - vh_val;
                s_v = v_val * v_val;
                s_vh = vh_val * vh_val;
                s_d = dv * dv;
            }
            s_v = half_warp_sum_16(s_v, half_mask);
            s_vh = half_warp_sum_16(s_vh, half_mask);
            s_d = half_warp_sum_16(s_d, half_mask);
            if (tau < L && d_loc == 0) {
                sh_nrm_v[tau] += s_v;
                sh_nrm_vh[tau] += s_vh;
                sh_nrm_diff[tau] += s_d;
            }
        }
        __syncthreads();
    }

    if (tid < L) {
        const float nv = sqrtf(sh_nrm_v[tid]);
        const float nvh = sqrtf(sh_nrm_vh[tid]);
        const float nd = sqrtf(sh_nrm_diff[tid]);
        float eta = nd / (nv + nvh + 1e-6f);
        eta = fminf(fmaxf(eta, 0.0f), 1.0f);
        const int t = t0 + tid;
        eta_tilde_out[((long long)b * T + t) * H + h] = eta;
    }
}

// ---------------------------------------------------------------------------
// 反向核流水线：
//   Bwd 1: kda_plus_bwd_pre_scan_kernel  -> 重建 Q_init, K_init, K_end, W_wy, M_qk 并求 dU_y, dS_y
//   Bwd 2: kda_plus_bwd_scan_kernel      -> 块间逆向扫描求 dS_next, dU, d_init_state
//   Bwd 3: kda_plus_bwd_intra_kernel     -> 块内梯度计算 dq, dk, dv, dlog_alpha, dbeta_e, dbeta_w
// ---------------------------------------------------------------------------

extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_pre_scan_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ T_wy_buf,
    const void* __restrict__ dY_in,
    float* __restrict__ M_qk_buf,
    float* __restrict__ Q_init_buf,
    float* __restrict__ K_init_buf,
    float* __restrict__ K_end_buf,
    float* __restrict__ W_wy_buf,
    float* __restrict__ dU_y_buf,
    float* __restrict__ dS_y_buf,
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset,
    int dtype_code
) {
    __shared__ float sh_m[64][65];   // M_qk then T_wy
    __shared__ float sh_g[64][17];
    __shared__ float sh_k[64][17];
    __shared__ float sh_q[64][17];
    __shared__ float sh_dy[64][17];
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ int sh_s_last;

    const int tid = threadIdx.x;
    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_mat_base = ((long long)bh * N_c + c) * C_MAX * C_MAX;
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;
    const long long ck_s_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m[i][j] = 0.0f;
    }

    if (tid < 64) {
        if (tid < L) {
            const int t = t0 + tid;
            const long long bth = ((long long)b * T + t) * H + h;
            sh_be[tid] = beta_e[bth];
            sh_r[tid] = (has_reset && reset_mask[(long long)b * T + t] != 0) ? 1 : 0;
        } else {
            sh_be[tid] = 0.0f;
            sh_r[tid] = 0;
            sh_seg[tid] = 999999;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int tau = 0; tau < L; ++tau) {
            acc += sh_r[tau];
            sh_seg[tau] = acc;
        }
        sh_s_last = (L > 0) ? sh_seg[L - 1] : 0;
    }
    __syncthreads();
    const int s_last = sh_s_last;

    // 1. 重建 Q_init, K_init, K_end 与 M_qk
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            const int t = t0 + tau;
            const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            sh_g[tau][d_loc] = log_alpha[idx_elem];
            sh_k[tau][d_loc] = load_elem(k_in, idx_elem, dtype_code);
            sh_q[tau][d_loc] = load_elem(q_in, idx_elem, dtype_code);
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) g_acc = 0.0f;
                else g_acc += sh_g[tau][tid];
                sh_g[tau][tid] = g_acc;
            }
        }
        __syncthreads();

        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const float g_last = sh_g[L - 1][d_loc];
                const float k_val = sh_k[tau][d_loc];
                const float q_val = sh_q[tau][d_loc];
                const int seg_t = sh_seg[tau];
                const float e_init = (seg_t == 0) ? expf(g_tau) : 0.0f;
                const float e_end = (seg_t == s_last) ? expf(g_last - g_tau) : 0.0f;
                K_init_buf[off] = e_init * k_val;
                Q_init_buf[off] = e_init * q_val;
                K_end_buf[off] = e_end * k_val;
            } else {
                K_init_buf[off] = 0.0f;
                Q_init_buf[off] = 0.0f;
                K_end_buf[off] = 0.0f;
            }
        }

        for (int idx = tid; idx < 2080; idx += 128) {
            const int u = idx / 65;
            const int v = idx - u * 65;
            const int i = (v <= u) ? u : (63 - u);
            const int j = (v <= u) ? v : (64 - v);
            if (i < L && sh_seg[i] == sh_seg[j]) {
                float s_qk = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s_qk += sh_q[i][d] * expf(sh_g[i][d] - sh_g[j][d]) * sh_k[j][d];
                }
                sh_m[i][j] += s_qk;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        M_qk_buf[chunk_mat_base + idx] = sh_m[i][j];
    }
    __syncthreads();

    // 2. dU_y = M_qk^T @ dY（M_qk^T 仅 j >= i 非零）
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            const int t = t0 + tau;
            const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            sh_dy[tau][d_loc] = load_elem(dY_in, idx_elem, dtype_code);
        }
        __syncthreads();

        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                float acc = 0.0f;
                const int seg_t = sh_seg[tau];
                for (int m = tau; m < L; ++m) {
                    if (sh_seg[m] == seg_t) {
                        acc += sh_m[m][tau] * sh_dy[m][d_loc];
                    }
                }
                dU_y_buf[off] = acc;
            } else {
                dU_y_buf[off] = 0.0f;
            }
        }
        __syncthreads();
    }

    // 3. dS_y = Q_init^T @ dY（流式 16 行 x 16 列 tile），并载入 T_wy 算 W_wy
    for (int r_base = 0; r_base < HEAD_DIM; r_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            sh_q[tau][d_loc] = Q_init_buf[chunk_vec_base + (long long)tau * HEAD_DIM + r_base + d_loc];
        }
        __syncthreads();

        for (int c_base = 0; c_base < HEAD_DIM; c_base += 16) {
            for (int tau = tau0; tau < L; tau += 8) {
                const int t = t0 + tau;
                const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + c_base + d_loc;
                sh_dy[tau][d_loc] = load_elem(dY_in, idx_elem, dtype_code);
            }
            __syncthreads();

            // 128 threads -> 256 elements (16x16), 2 per thread
            for (int p = 0; p < 2; ++p) {
                const int idx16 = tid + p * 128;
                const int rr = idx16 >> 4;
                const int cc = idx16 & 15;
                float sum = 0.0f;
                for (int tau = 0; tau < L; ++tau) {
                    if (sh_seg[tau] == 0) {
                        sum += sh_q[tau][rr] * sh_dy[tau][cc];
                    }
                }
                dS_y_buf[ck_s_base + (long long)(r_base + rr) * HEAD_DIM + c_base + cc] = sum;
            }
            __syncthreads();
        }
    }

    // 4. 计算 W_wy = T_wy * (beta_e * K_init)
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m[i][j] = T_wy_buf[chunk_mat_base + idx];
    }
    __syncthreads();

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            sh_k[tau][d_loc] = sh_be[tau] * K_init_buf[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc];
        }
        __syncthreads();

        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                float w_acc = 0.0f;
                const int seg_t = sh_seg[tau];
                for (int j = 0; j <= tau; ++j) {
                    if (sh_seg[j] == seg_t) {
                        w_acc += sh_m[tau][j] * sh_k[j][d_loc];
                    }
                }
                W_wy_buf[off] = w_acc;
            } else {
                W_wy_buf[off] = 0.0f;
            }
        }
        __syncthreads();
    }
}

// Kernel 5: 逆向块间状态扫描（每 warp 负责 (bh, col_blk) 的 BV=8 列，dS 驻留寄存器）
extern "C" __global__ __launch_bounds__(32) void kda_plus_bwd_scan_kernel(
    const float* __restrict__ W_wy_buf,
    const float* __restrict__ K_end_buf,
    const float* __restrict__ g_last_exp_buf,
    const float* __restrict__ dU_y_buf,
    const float* __restrict__ dS_y_buf,
    const float* __restrict__ d_final_state,
    float* __restrict__ dS_next_buf,
    float* __restrict__ dU_buf,
    float* __restrict__ d_init_state,
    int BH,
    int T,
    int C,
    int N_c,
    int has_d_final,
    int has_d_init
) {
    __shared__ float sh_w[SCAN_TILE][HEAD_DIM];
    __shared__ float sh_ke[SCAN_TILE][HEAD_DIM];
    __shared__ float sh_du[SCAN_TILE][BV];
    __shared__ float sh_gl[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_loc = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + col_loc;
    const bool valid_col = (col < HEAD_DIM);
    (void)BH;

    float ds[ROWS_PER_GROUP];
    if (has_d_final && valid_col) {
        const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            ds[u] = d_final_state[s_base + (long long)i * HEAD_DIM + col];
        }
    } else {
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            ds[u] = 0.0f;
        }
    }

    for (int c = N_c - 1; c >= 0; --c) {
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        if (valid_col) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                dS_next_buf[ck_base + (long long)i * HEAD_DIM + col] = ds[u];
            }
        }

        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        for (int d = tid; d < HEAD_DIM; d += 32) {
            sh_gl[d] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d];
        }

        float acc_wdu[ROWS_PER_GROUP];
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            acc_wdu[u] = 0.0f;
        }

        for (int tau0 = 0; tau0 < L; tau0 += SCAN_TILE) {
            const int tl = min(SCAN_TILE, L - tau0);
            for (int tau = 0; tau < tl; ++tau) {
                const long long row_off = vec_base + (long long)(tau0 + tau) * HEAD_DIM;
                for (int d = tid; d < HEAD_DIM; d += 32) {
                    sh_w[tau][d] = W_wy_buf[row_off + d];
                    sh_ke[tau][d] = K_end_buf[row_off + d];
                }
            }
            for (int tau = g; tau < tl; tau += WARP_GROUPS) {
                const long long row_off = vec_base + (long long)(tau0 + tau) * HEAD_DIM;
                sh_du[tau][col_loc] = valid_col ? dU_y_buf[row_off + col] : 0.0f;
            }
            __syncwarp();

            for (int tau = 0; tau < tl; ++tau) {
                float dot_ke = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    dot_ke += sh_ke[tau][i] * ds[u];
                }
                const float keds = warp_sum_groups(dot_ke);
                const float du_val = sh_du[tau][col_loc] + keds;
                if (g == 0 && valid_col) {
                    dU_buf[vec_base + (long long)(tau0 + tau) * HEAD_DIM + col] = du_val;
                }
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    acc_wdu[u] += sh_w[tau][i] * du_val;
                }
            }
            __syncwarp();
        }

        if (valid_col) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                ds[u] = sh_gl[i] * ds[u] - acc_wdu[u] + dS_y_buf[ck_base + (long long)i * HEAD_DIM + col];
            }
        }
        __syncwarp();
    }

    if (has_d_init && valid_col) {
        const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            d_init_state[s_base + (long long)i * HEAD_DIM + col] = ds[u];
        }
    }
}

// Kernel 6: 块内全部参数梯度（每 CTA 负责一个 (bh, c) 块）
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_intra_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ S_chunks_buf,
    const float* __restrict__ dS_next_buf,
    const float* __restrict__ T_wy_buf,
    const float* __restrict__ U_buf,
    const float* __restrict__ dU_buf,
    const void* __restrict__ dY_in,
    const float* __restrict__ g_last_exp_buf,
    void* __restrict__ dq_out,
    void* __restrict__ dk_out,
    void* __restrict__ dv_out,
    float* __restrict__ dlog_alpha_out,
    float* __restrict__ dbeta_e_out,
    float* __restrict__ dbeta_w_out,
    float* __restrict__ work_dR,       // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ work_dQi,      // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ work_dKi,      // [BH, N_c, C_MAX, HEAD_DIM]
    float* __restrict__ work_dKe,      // [BH, N_c, C_MAX, HEAD_DIM]
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset,
    int dtype_code
) {
    __shared__ float sh_m1[64][65];
    __shared__ float sh_m2[64][65];
    __shared__ float sh_g[64][17];
    __shared__ float sh_k[64][17];
    __shared__ float sh_q[64][17];
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ float sh_bw[64];
    __shared__ float sh_dbe[64];
    __shared__ float sh_dbw[64];
    __shared__ int sh_s_last;

    const int tid = threadIdx.x;
    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_mat_base = ((long long)bh * N_c + c) * C_MAX * C_MAX;
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;
    const long long ck_s_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m1[i][j] = 0.0f;
        sh_m2[i][j] = 0.0f;
    }

    if (tid < 64) {
        sh_dbe[tid] = 0.0f;
        sh_dbw[tid] = 0.0f;
        if (tid < L) {
            const int t = t0 + tid;
            const long long bth = ((long long)b * T + t) * H + h;
            sh_be[tid] = beta_e[bth];
            sh_bw[tid] = beta_w[bth];
            sh_r[tid] = (has_reset && reset_mask[(long long)b * T + t] != 0) ? 1 : 0;
        } else {
            sh_be[tid] = 0.0f;
            sh_bw[tid] = 0.0f;
            sh_r[tid] = 0;
            sh_seg[tid] = 999999;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int tau = 0; tau < L; ++tau) {
            acc += sh_r[tau];
            sh_seg[tau] = acc;
        }
        sh_s_last = (L > 0) ? sh_seg[L - 1] : 0;
    }
    __syncthreads();
    const int s_last = sh_s_last;

    // 1. 载入 T_wy 至 sh_m1 计算 dR = T_wy^T @ dU 并写出 work_dR，同时算 dV 与 dBeta_w/e 来自 v_prime
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m1[i][j] = T_wy_buf[chunk_mat_base + idx];
    }
    __syncthreads();

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            sh_k[tau][d_loc] = dU_buf[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc];
        }
        __syncthreads();

        const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            float dot_v = 0.0f;
            float inv_be = 0.0f, be = 0.0f, bw = 0.0f;
            if (tau < L) {
                float dr = 0.0f;
                const int seg_t = sh_seg[tau];
                for (int m = tau; m < L; ++m) {
                    if (sh_seg[m] == seg_t) {
                        dr += sh_m1[m][tau] * sh_k[m][d_loc];
                    }
                }
                work_dR[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc] = dr;

                be = sh_be[tau];
                bw = sh_bw[tau];
                const float dvp = be * dr;
                inv_be = 1.0f / (be + 1e-6f);
                const float ratio = bw * inv_be;
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
                const float v_val = load_elem(v_in, elem_idx, dtype_code);
                store_elem(dv_out, elem_idx, ratio * dvp, dtype_code);
                dot_v = v_val * dvp;
            }
            dot_v = half_warp_sum_16(dot_v, half_mask);
            if (tau < L && d_loc == 0) {
                sh_dbw[tau] += dot_v * inv_be;
                sh_dbe[tau] -= dot_v * bw * inv_be * inv_be;
            }
        }
        __syncthreads();
    }

    // 2. 清零 sh_m1, sh_m2；计算 dA = -(dR @ U^T) -> sh_m1，dM_qk = (dY @ U^T) -> sh_m2，以及 work_dQi, work_dKi, work_dKe
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        sh_m1[i][j] = 0.0f;
        sh_m2[i][j] = 0.0f;
    }
    __syncthreads();

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            sh_g[tau][d_loc] = work_dR[off];
            sh_k[tau][d_loc] = U_buf[off];
            sh_q[tau][d_loc] = load_elem(dY_in, elem_idx, dtype_code);
        }
        __syncthreads();

        for (int idx = tid; idx < 2080; idx += 128) {
            const int u = idx / 65;
            const int v = idx - u * 65;
            const int i = (v <= u) ? u : (63 - u);
            const int j = (v <= u) ? v : (64 - v);
            if (i < L && sh_seg[i] == sh_seg[j]) {
                float s_da = 0.0f;
                float s_dqk = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    const float uk = sh_k[j][d];
                    s_da -= sh_g[i][d] * uk;
                    s_dqk += sh_q[i][d] * uk;
                }
                if (j < i) sh_m1[i][j] += s_da;
                sh_m2[i][j] += s_dqk;
            }
        }
        __syncthreads();
    }

    // 保存 dA, dM_qk 写回暂存？或用 sh_m2=dM_qk，而 M_kk 重算进 sh_m1？
    // Wait: 如果现在把 dA 暂时存在 dM_kk? 等下！我们要 M_kk 来求 dBeta_e[i] = sum_j dA[i,j] * M_kk[i,j]!
    // 同时我们还要用 dM_kk[i,j] = beta_e[i] * dA[i,j] 来求 dk_intra, dg_intra！
    // 妙计：先算 dBeta_e += <dR, v_prime - v_hat_init> 并算出 work_dQi, work_dKi, work_dKe！
    // 再流式算 M_kk 的每个 16 维片贡献：如果我们在步骤 3 直接用 g/k 算 M_kk（存 sh_tmp 或在 d_slice 累积后一次乘 dA），不行：dA[i,j] 是标量！
    // 所以我们可以把 sh_m1 (dA) 先写到 work? 不，我们没有额外 matrix buffer，Wait: 如果 sh_m1 = dA, sh_m2 = dM_qk，
    // 那 M_kk[i,j] = sum_d k[i,d]*e*k[j,d]，因此 sum_j dA[i,j] * M_kk[i,j] = sum_d k[i,d] * sum_j dA[i,j] * e * k[j,d] = sum_d k[i,d] * (dk_row_d / be[i])!!
    // 卧槽！！STOP AND CHECK THAT!!
    // dk_row[i, d] = sum_{j < i} dM_kk[i, j] * exp(g[i,d] - g[j,d]) * k[j, d] = be[i] * sum_{j < i} dA[i, j] * exp(g[i,d] - g[j,d]) * k[j, d]!!
    // 而 dg_row[i, d] = k[i, d] * dk_row[i, d] = be[i] * sum_{j < i} dA[i, j] * k[i, d] * exp(g[i,d] - g[j,d]) * k[j, d]!!
    // 所以 sum_{d} dg_row[i, d] / be[i] (or sum_d k[i,d] * (sum_j dA[i,j] * e * k[j,d])) 严格等于 sum_{j < i} dA[i, j] * M_kk[i, j]!!
    // 不需要存储 M_kk 矩阵！！直接在算 dk_intra / dg_intra 的同一个循环里得到 dBeta_e!!

    // 3. 计算 work_dQi = dY * S_c^T, work_dKi = (-beta_e * dR) * S_c^T, work_dKe = U * dS_next^T，以及 dBeta_e += <dR, v_prime - v_hat_init>
    for (int tau_base = 0; tau_base < HEAD_DIM; tau_base += 16) { // row of chunk? Wait: rows are L<=64, cols of S are HEAD_DIM!
        // 分 r_base (S 的行 = 0..HEAD_DIM-1 按 16 行一块) 来流式读取 S_chunks[r, col] 与 dS_next[r, col]
        // 太慢？不，我们重用 sh_q, sh_k, sh_g 仅作 16-col 读 S_chunks!
        break;
    }

    // 改用更清晰方式：初始化 work_dQi, work_dKi, work_dKe 为 0，然后按 S 的列块 col_base (16 列) 累加到 work_dQi/dKi/dKe，同时算出 v_hat_init！
    for (int idx = tid; idx < C_MAX * HEAD_DIM; idx += 128) {
        work_dQi[chunk_vec_base + idx] = 0.0f;
        work_dKi[chunk_vec_base + idx] = 0.0f;
        work_dKe[chunk_vec_base + idx] = 0.0f;
    }
    __syncthreads();

    // 逐 16 列分片遍历 S_chunks 和 dS_next（每次读入 [64 x 16] 或 [HEAD_DIM x 16]? 用 sh_g, sh_k, sh_q 各 [64][17]，若 HEAD_DIM=128 则再分 r_base=0..HEAD_DIM-1 按 64 行一块！）
    // 先算 v_hat_init[tau, d] -> 更新 dBeta_e += <dR[tau], v_prime[tau] - v_hat_init[tau]>，同时算 work_dQi/dKi/dKe!
    for (int col_base = 0; col_base < HEAD_DIM; col_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        // 计算 v_hat_init[tau, col_base + d_loc] = sum_{r=0}^{HEAD_DIM-1} K_init[tau, r] * S_chunks[r, col_base + d_loc]
        // 同时算 work_dKe[tau, r] += U[tau, col_base + d_loc] * dS_next[r, col_base + d_loc]
        // 暂存 vh_init 在 work_dKe? 不行，先载入 dY, dR, U 的 col_base..col_base+15 到 sh_q, sh_g, sh_k!
        for (int tau = tau0; tau < L; tau += 8) {
            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + col_base + d_loc;
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + col_base + d_loc;
            sh_q[tau][d_loc] = load_elem(dY_in, elem_idx, dtype_code); // dY[:, col]
            sh_g[tau][d_loc] = work_dR[off];                            // dR[:, col]
            sh_k[tau][d_loc] = U_buf[off];                              // U[:, col]
        }
        __syncthreads();

        // 计算 dBeta_e += <dR, v_prime> - <dR, v_hat_init>；先累加 <dR, v_prime>（仅这里）
        const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            float dv_dot = 0.0f;
            if (tau < L) {
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + col_base + d_loc;
                const float be = sh_be[tau];
                const float bw = sh_bw[tau];
                const float vp = (bw / (be + 1e-6f)) * load_elem(v_in, elem_idx, dtype_code);
                dv_dot = sh_g[tau][d_loc] * vp;
            }
            dv_dot = half_warp_sum_16(dv_dot, half_mask);
            if (tau < L && d_loc == 0) sh_dbe[tau] += dv_dot;
        }
        __syncthreads();

        // 对 r = 0..HEAD_DIM-1，由 128 线程处理 (tau, r_sub) 或分块
        // 直接 per-row r: work_dQi[tau, r] += <dY[tau, col], S_c[r, col]>
        for (int r_base = 0; r_base < HEAD_DIM; r_base += 16) {
            for (int r_grp = 0; r_grp < 16; r_grp += 8) {
                const int rr = r_base + r_grp + tau0; // 128 线程正好对应 8 行 x 16 列！
                const float s_val = S_chunks_buf[ck_s_base + (long long)rr * HEAD_DIM + col_base + d_loc];
                const float ds_val = dS_next_buf[ck_s_base + (long long)rr * HEAD_DIM + col_base + d_loc];
                for (int tau = 0; tau < L; ++tau) {
                    float p_dy = half_warp_sum_16(sh_q[tau][d_loc] * s_val, half_mask);
                    float p_dr = half_warp_sum_16((-sh_be[tau] * sh_g[tau][d_loc]) * s_val, half_mask);
                    float p_u = half_warp_sum_16(sh_k[tau][d_loc] * ds_val, half_mask);

                    if (d_loc == 0) {
                        const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + rr;
                        work_dQi[off] += p_dy;
                        work_dKi[off] += p_dr;
                        work_dKe[off] += p_u;
                    }
                }
            }
        }
        __syncthreads();
    }

    // 补全 dBeta_e -= <dR, K_init @ S_c> = <dR * S_c^T, K_init> = <-work_dKi / be, K_init>
    // Wait: work_dKi[tau, r] = (-beta_e[tau] * dR[tau, :]) @ S_c[r, :]^T -> 所以 <dR[tau], K_init[tau] @ S_c> = sum_r (dR[tau] @ S_c[r]) * K_init[tau, r]!!
    // 更简单：用上面同样的双循环直接对 dR[tau] * S_c[r] 乘 K_init？其实我们已经知道：
    //   work_dKi[tau, r] = -be[tau] * (dR[tau] @ S_c[r, :]^T) !
    // 所以仅当 be[tau] > 0 时 dR[tau] @ S_c[r]^T = -work_dKi[tau, r] / be[tau]，但若 be[tau] == 0 则 dR * v_hat_init 的系数是 1（注意：公式是 dR[tau] @ (v_prime - v_hat_init)，即使 be==0，dR 也可能非零！）
    // 所以不要除以 be！我们单独给 sh_dbe 减去 <dR, v_hat_init>：
    // wait: v_hat_init[tau, col] = sum_r K_init[tau, r] * S_c[r, col]，所以 <dR[tau], v_hat_init[tau]> = sum_r K_init[tau, r] * (sum_col dR[tau, col] * S_c[r, col])！
    // 若在上面 loop 里把 (dR[tau] @ S_c[r]^T) 也用 K_init 算或者把 K_init 重新读一遍：
    for (int r_base = 0; r_base < HEAD_DIM; r_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        // 计算 dR * S_c^T 很方便：直接对 K_init 载入 [L, 16] 并和 S_c 相乘得到 v_hat_init_part?
        // 换个方向：加载 K_init[tau, r_base..+15] 进 sh_k[64][17]；载入 S_c[r_base..+15, col_base..+15] 并点积！
        for (int tau = tau0; tau < L; tau += 8) {
            // Recompute K_init[tau, r_base+d_loc] or read from global? Wait: we don't have K_init_buf passed to bwd_intra!
            // Let's recompute K_init cleanly or pass K_init_buf! Passing K_init_buf (already allocated for bwd_scan!) is 1 line!
            // Wait: work_dR and work_dKi: why not compute dr_s_dot right in the loop above? Because K_init wasn't in that loop.
            // Let's compute g_seg for r_base..+15 right below in Step 4, or wait: in Step 4 we ALREADY compute g_seg and K_init and Q_init and K_end for every 16-dim slice!!
            break;
        }
        break;
    }

    // 4. 逐 16 维分片算 (dq, dk, dg -> dlog_alpha) 以及补全 dBeta_e -= <dR, K_init @ S_c>
    // 注意此时 sh_m1 = dA, sh_m2 = dM_qk！
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < L; tau += 8) {
            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            sh_g[tau][d_loc] = log_alpha[elem_idx];
            sh_k[tau][d_loc] = load_elem(k_in, elem_idx, dtype_code);
            sh_q[tau][d_loc] = load_elem(q_in, elem_idx, dtype_code);
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) g_acc = 0.0f;
                else g_acc += sh_g[tau][tid];
                sh_g[tau][tid] = g_acc;
            }
        }
        __syncthreads();

        const float g_last = (L > 0) ? sh_g[L - 1][d_loc] : 0.0f;
        const float gl_exp = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d_base + d_loc];

        // 计算 dg_last（来自 S_{c+1} = exp(g_last) * S_c 当 s_last == 0）
        float dg_last_acc = 0.0f;
        if (s_last == 0 && L > 0) {
            // dg_last[d] = sum_col (gl_exp * S_c[d, col]) * dS_next[d, col]
            // 每个线程 d_loc 独立对自己的特征维 d_base + d_loc 求和？有 8 个线程共享同一个 d_loc (tau0 = 0..7)！
            float part = 0.0f;
            const int r = d_base + d_loc;
            for (int col = tau0; col < HEAD_DIM; col += 8) {
                part += S_chunks_buf[ck_s_base + (long long)r * HEAD_DIM + col]
                      * dS_next_buf[ck_s_base + (long long)r * HEAD_DIM + col];
            }
            // 在 sh_be 之外的小缓存规约？用 work_dQi? 不，利用 warp shuffle？tau0 是不同 warp 的同一个 d_loc，所以用 SMEM!
            // sh_q/sh_k/sh_g 正在被读，不能动。Wait: 只需要 tau0 == 0 自己循环 0..HEAD_DIM 即可（64/128 次，不到 0.1 us！）
            if (tau0 == 0) {
                float full_p = 0.0f;
                for (int col = 0; col < HEAD_DIM; ++col) {
                    full_p += S_chunks_buf[ck_s_base + (long long)r * HEAD_DIM + col]
                            * dS_next_buf[ck_s_base + (long long)r * HEAD_DIM + col];
                }
                dg_last_acc = gl_exp * full_p;
            }
        }
        // 广播 dg_last_acc 给同一 d_loc 的所有线程？不需要，只有 tau == L-1 需要 dg_last_acc！用 sh_be 暂存？不行。
        // 让 tau0 == 0 在下面反向 cumsum 前加上去即可！Wait: 下面每个 (tau, d_loc) 都要写入全局或 SMEM，
        // 若我们直接在下面按 (tau0 = 0..7) 累加到全局 dq, dk, work_dR?
        // 等下：反向 cumsum 需要单个 d_loc 的所有 tau = L-1 .. 0！正好一个线程 (tid < 16) 串行跑 tau = L-1 .. 0，仅 64 步！
        // 那 dg_intra[tau][d_loc] 可以先覆盖 sh_k[tau][d_loc]？不行，算 dk_intra 还要读 sh_k！
        // 我们可以把 dg[tau][d_loc] 先写进 work_dR（work_dR[tau, d_base + d_loc] 这块用完即弃？等等：dR 在上面用过一次，后面只有算 <dR, v_hat_init> 用！
        // Wait: 算 <dR, v_hat_init> 可以直接在当前 d_base 片里用 work_dR[tau, col] * S_c[d_base+d_loc, col] * K_init[tau, d_base+d_loc]!!
        // 根本不用改 work_dR 的前 16 列——直接用 dlog_alpha_out 作临时存放 dg[tau, d_base+d_loc]，然后单列线程原地反向扫描 dlog_alpha_out！！）
        // 天才！！dlog_alpha_out 是输出张量，先写 dg 再原地做分段反向 cumsum -> dlog_alpha！零额外 SMEM！

        // 先补算当前 d_base 分片对 <dR, v_hat_init> 的贡献（精确，不除 beta_e）：
        const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            float contrib = 0.0f;
            if (tau < L && sh_seg[tau] == 0) {
                const float e_init = expf(sh_g[tau][d_loc]);
                const float k_init_d = e_init * sh_k[tau][d_loc];
                const int r = d_base + d_loc;
                float dr_s = 0.0f;
                const long long r_off = ck_s_base + (long long)r * HEAD_DIM;
                const long long dr_row = chunk_vec_base + (long long)tau * HEAD_DIM;
                for (int col = 0; col < HEAD_DIM; ++col) {
                    dr_s += work_dR[dr_row + col] * S_chunks_buf[r_off + col];
                }
                contrib = k_init_d * dr_s;
            }
            contrib = half_warp_sum_16(contrib, half_mask);
            if (tau < L && sh_seg[tau] == 0 && d_loc == 0) {
                sh_dbe[tau] -= contrib;
            }
        }
        __syncthreads();

        // 计算 dq, dk, dg（每个 (tau, d_loc) 独立，保持全 warp 收敛规约）
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            const bool active_t = (tau < L);
            float dbe_m_d = 0.0f;
            float dq_intra = 0.0f, dk_row_m = 0.0f, dk_col_m = 0.0f, dk_col_qk = 0.0f;
            float g_tau = 0.0f, k_tau = 0.0f, q_tau = 0.0f;
            int seg_t = 0;
            if (active_t) {
                g_tau = sh_g[tau][d_loc];
                k_tau = sh_k[tau][d_loc];
                q_tau = sh_q[tau][d_loc];
                seg_t = sh_seg[tau];
                const float be_tau = sh_be[tau];

                for (int j = 0; j < tau; ++j) {
                    if (sh_seg[j] == seg_t) {
                        const float e = expf(g_tau - sh_g[j][d_loc]);
                        const float kj = sh_k[j][d_loc];
                        const float dA_ij = sh_m1[tau][j];
                        const float ek = e * kj;
                        dq_intra += sh_m2[tau][j] * ek;
                        dk_row_m += (be_tau * dA_ij) * ek;
                        dbe_m_d += dA_ij * k_tau * ek;
                    }
                }
                dq_intra += sh_m2[tau][tau] * k_tau;

                for (int m = tau + 1; m < L; ++m) {
                    if (sh_seg[m] == seg_t) {
                        const float e = expf(sh_g[m][d_loc] - g_tau);
                        dk_col_m += (sh_be[m] * sh_m1[m][tau]) * e * sh_k[m][d_loc];
                        dk_col_qk += sh_m2[m][tau] * e * sh_q[m][d_loc];
                    }
                }
                dk_col_qk += sh_m2[tau][tau] * q_tau;
            }

            dbe_m_d = half_warp_sum_16(dbe_m_d, half_mask);
            if (!active_t) continue;

            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
            const long long vec_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;

            if (d_loc == 0) {
                sh_dbe[tau] += dbe_m_d;
            }

            // 4b. Inter-chunk 贡献 (Q_init, K_init, K_end)
            float dq_tot = dq_intra;
            float dk_tot = dk_row_m + dk_col_m + dk_col_qk;
            float dg_tot = q_tau * dq_intra + k_tau * (dk_row_m - dk_col_m - dk_col_qk);

            if (seg_t == 0) {
                const float e_init = expf(g_tau);
                const float dqi = work_dQi[vec_off];
                const float dki = work_dKi[vec_off];
                dq_tot += e_init * dqi;
                dk_tot += e_init * dki;
                dg_tot += e_init * (q_tau * dqi + k_tau * dki);
            }
            if (seg_t == s_last) {
                const float e_end = expf(g_last - g_tau);
                const float dke = work_dKe[vec_off];
                const float ke_term = e_end * k_tau * dke;
                dk_tot += e_end * dke;
                dg_tot -= ke_term;
                // 注意对 g_last 的贡献：需累加到 dg[L-1]！用 sh_be 不行，单独用 atomic 或写在全局后给 L-1 加上！
                // 更巧妙：dke * e_end * k_tau 先局部 warp/block 规约吗？不是对 d 归约，是对 tau 归约到同一 d_loc！
                // 既然下面 tid < 16 也要读全部 tau = 0..L-1 的 dlog_alpha_out，我们把 dg_last_contrib_from_k_end 累加到上面最后一步！
                // Wait: 如果在 tau 写进 dlog_alpha_out 后，由 tid < 16 在逆向扫描前把所有 seg_t == s_last 的 (e_end * k_tau * dke) 加到 g_last 即可！
                // 正好我们还需要保存 dke_term 吗？用 work_dKe[vec_off] = ke_term 覆盖写！反正在这之后 work_dKe 再也不用！
                work_dKe[vec_off] = ke_term;
            } else {
                work_dKe[vec_off] = 0.0f;
            }

            store_elem(dq_out, elem_idx, dq_tot, dtype_code);
            store_elem(dk_out, elem_idx, dk_tot, dtype_code);
            dlog_alpha_out[elem_idx] = dg_tot;
        }
        __syncthreads();

        // 5. 对本 16 维分片做分段反向 cumsum（仅 tid < 16 跑 tau = L-1 .. 0）
        if (tid < 16 && L > 0) {
            float dg_last_extra = dg_last_acc; // 仅 tid == d_loc (tau0==0 刚才算的) 有值
            for (int tau = 0; tau < L; ++tau) {
                dg_last_extra += work_dKe[chunk_vec_base + (long long)tau * HEAD_DIM + d_base + tid];
            }
            const int t_last = t0 + L - 1;
            const long long last_idx = (((long long)b * T + t_last) * H + h) * HEAD_DIM + d_base + tid;
            dlog_alpha_out[last_idx] += dg_last_extra;

            float acc = 0.0f;
            for (int tau = L - 1; tau >= 0; --tau) {
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + tid;
                acc += dlog_alpha_out[elem_idx];
                if (sh_r[tau] != 0) {
                    dlog_alpha_out[elem_idx] = 0.0f;
                    acc = 0.0f;
                } else {
                    dlog_alpha_out[elem_idx] = acc;
                }
            }
        }
        __syncthreads();
    }

    if (tid < L) {
        const int t = t0 + tid;
        const long long bth = ((long long)b * T + t) * H + h;
        dbeta_e_out[bth] = sh_dbe[tid];
        dbeta_w_out[bth] = sh_dbw[tid];
    }
}
"""

_KERNEL_NAMES = [
    "kda_plus_fwd_intra_kernel",
    "kda_plus_fwd_scan_kernel",
    "kda_plus_fwd_out_kernel",
    "kda_plus_bwd_pre_scan_kernel",
    "kda_plus_bwd_scan_kernel",
    "kda_plus_bwd_intra_kernel",
]


def _get_kernels(head_dim: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"kda_plus NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    key = (head_dim, sm_major, sm_minor)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DHEAD_DIM={head_dim}", "-DBV=8", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE, sm_major, sm_minor, flags, tag="kda_plus")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (kda_plus/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (kda_plus/{name}) 失败：{rc}")
        funcs[name] = fn

        def _attr(a: int) -> int:
            v = ctypes.c_int()
            cu.cuFuncGetAttribute(ctypes.byref(v), a, fn)
            return int(v.value)

        meta[name] = {
            "local_spill_bytes": _attr(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }

    entry = {
        "module": mod,
        "funcs": funcs,
        "meta": meta,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "sm": f"sm_{sm_major}{sm_minor}",
    }
    _KERNEL_CACHE[key] = entry
    return entry


def _launch_raw(
    fn: ctypes.c_void_p,
    gx: int,
    gy: int,
    gz: int,
    bx: int,
    by: int,
    bz: int,
    stream_ptr: int,
    c_params: Any,
) -> None:
    if not getattr(_CU_TLS, "ctx_bound", False):
        _ensure_thread_ctx()
    rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, 0, stream_ptr, c_params, None)
    if rc == 201:
        _CU_TLS.ctx_bound = False
        _ensure_thread_ctx()
        rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, 0, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


def kda_plus_available() -> bool:
    """检查当前环境是否支持 NVRTC KDA+ CUDA 核执行。"""
    if not torch.cuda.is_available():
        return False
    try:
        _load_nvrtc_only()
        return True
    except Exception:
        return False


def compile_kda_plus_offline(arch: Any = None) -> dict[str, Any]:
    """纯 CPU 离线编译 KDA+ NVRTC 内核（支持 dh=64 与 dh=128，写入 SHA-256 缓存）。"""
    maj, min_ = _parse_arch(arch)
    variants: dict[int, dict[str, Any]] = {}
    all_kernels: dict[str, dict[str, int]] = {}
    logs: list[str] = []
    bin_kind = "cubin"
    max_spill = 0
    max_regs = 0

    for dh in (64, 128):
        flags = [f"-DHEAD_DIM={dh}", "-DBV=8", "--use_fast_math"]
        raw, kind, _hit, log_text = _compile_source_offline(
            _CUDA_SOURCE, maj, min_, flags, tag="kda_plus", prefer_cubin=True, use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        if log_text:
            logs.append(f"[dh={dh}] {log_text}")
        elf = _parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        variants[dh] = {
            "bin_kind": kind,
            "bin_size": len(raw),
            "compile_log": log_text,
            "kernels": elf,
        }
        for kname in _KERNEL_NAMES:
            if kname in elf:
                m = elf[kname]
                all_kernels[f"dh{dh}_{kname}"] = m
                max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
                max_regs = max(max_regs, int(m.get("regs", 0)))

    return {
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "bin_kind": bin_kind,
        "compile_log": "\n".join(logs),
        "local_spill_bytes": max_spill,
        "max_regs": max_regs,
        "expected_kernels": list(_KERNEL_NAMES),
        "variants": variants,
        "kernels": all_kernels,
    }


def get_kda_plus_kernel_info(head_dim: int | None = None, arch: Any = None) -> dict[str, Any]:
    """返回 NVRTC KDA+ 内核状态、寄存器占用、SMEM 与局部内存溢出报告。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = _parse_arch(arch) if arch is not None else torch.cuda.get_device_capability()
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    variants: dict[int, dict[str, Any]] = {}
    all_kernels: dict[str, dict[str, int]] = {}
    max_spill = 0
    max_regs = 0
    bin_kind = "cubin"
    cache_hit = True
    for dh in dims:
        info = _get_kernels(dh, maj, min_)
        variants[dh] = {
            "bin_kind": info["bin_kind"],
            "cache_hit": info["cache_hit"],
            "kernels": info["meta"],
        }
        if info["bin_kind"] != "cubin":
            bin_kind = info["bin_kind"]
        cache_hit = cache_hit and bool(info["cache_hit"])
        for kname, m in info["meta"].items():
            all_kernels[f"dh{dh}_{kname}"] = m
            max_spill = max(max_spill, int(m["local_spill_bytes"]))
            max_regs = max(max_regs, int(m["regs"]))
    return {
        "available": True,
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "local_spill_bytes": max_spill,
        "max_regs": max_regs,
        "variants": variants,
        "kernels": all_kernels,
    }


# ---------------------------------------------------------------------------
# Eager PyTorch 参考实现（Chunkwise Parallel WY，全程 FP32）
# ---------------------------------------------------------------------------

def kda_plus_chunk_wy_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """KDA+ Chunkwise Parallel WY 纯 PyTorch FP32 参考实现。

    输入形状：
        q, k, v:     [B, T, H, dh]
        log_alpha:   [B, T, H, dh] FP32 <= 0
        beta_e:      [B, T, H] FP32 [0, 2)
        beta_w:      [B, T, H] FP32 [0, 1)
        reset_mask:  [B, T] bool / uint8（可选）
        initial_state: [B, H, dh, dh] FP32（可选）
    返回：
        (y [B, T, H, dh], eta_tilde [B, T, H] FP32 detached ∈ [0,1], final_state [B, H, dh, dh] FP32 | None)
    """
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or log_alpha.shape != q.shape:
        raise ValueError(f"q/k/v/log_alpha 形状必须一致 [B,T,H,dh]，得到 {q.shape}")
    B, T, H, dh = q.shape
    if beta_e.shape != (B, T, H) or beta_w.shape != (B, T, H):
        raise ValueError(f"beta_e/beta_w 形状必须为 {(B, T, H)}")
    if reset_mask is not None and reset_mask.shape != (B, T):
        raise ValueError(f"reset_mask 形状必须为 {(B, T)}")
    if initial_state is not None and initial_state.shape != (B, H, dh, dh):
        raise ValueError(f"initial_state 形状必须为 {(B, H, dh, dh)}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size 必须 >= 1，得到 {chunk_size}")

    out_dtype = v.dtype
    device = q.device

    S = (
        initial_state.float().clone()
        if initial_state is not None
        else torch.zeros(B, H, dh, dh, dtype=torch.float32, device=device)
    )
    if T == 0:
        y_empty = torch.empty((B, 0, H, dh), dtype=out_dtype, device=device)
        eta_empty = torch.empty((B, 0, H), dtype=torch.float32, device=device)
        return y_empty, eta_empty, (S if return_final_state else None)

    q_f = q.permute(0, 2, 1, 3).float()           # [B, H, T, dh]
    k_f = k.permute(0, 2, 1, 3).float()
    v_f = v.permute(0, 2, 1, 3).float()
    la_f = log_alpha.permute(0, 2, 1, 3).float()
    be_f = beta_e.permute(0, 2, 1).float()         # [B, H, T]
    bw_f = beta_w.permute(0, 2, 1).float()
    vp_f = (bw_f / (be_f + 1e-6)).unsqueeze(-1) * v_f

    r_bool = (
        reset_mask.to(dtype=torch.bool)
        if reset_mask is not None
        else torch.zeros((B, T), dtype=torch.bool, device=device)
    )

    ys = []
    vhats = []
    for c0 in range(0, T, chunk_size):
        c1 = min(T, c0 + chunk_size)
        L = c1 - c0
        qc = q_f[:, :, c0:c1, :]
        kc = k_f[:, :, c0:c1, :]
        vpc = vp_f[:, :, c0:c1, :]
        lac = la_f[:, :, c0:c1, :]
        bec = be_f[:, :, c0:c1]
        rc = r_bool[:, c0:c1]  # [B, L]

        # 块内分段计数与分段前缀 log-decay
        seg_list = []
        g_list = []
        seg_acc = torch.zeros((B,), dtype=torch.int64, device=device)
        g_acc = torch.zeros((B, H, dh), dtype=torch.float32, device=device)
        for tau in range(L):
            rt = rc[:, tau]
            seg_acc = seg_acc + rt.to(torch.int64)
            seg_list.append(seg_acc)
            keep = (~rt).to(torch.float32)[:, None, None]
            g_acc = keep * (g_acc + lac[:, :, tau, :])
            g_list.append(g_acc)

        seg = torch.stack(seg_list, dim=1)       # [B, L]
        g = torch.stack(g_list, dim=2)           # [B, H, L, dh]

        same_seg = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)  # [B, 1, L, L]
        tril_strict = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=-1)
        tril_causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device), diagonal=0)
        mask_strict = same_seg & tril_strict
        mask_causal = same_seg & tril_causal

        # 仅对有效下三角位置计算 exp(g_i - g_j)，并截断到 <=0 防止非同段正差值污染
        diff = torch.where(
            mask_causal.unsqueeze(-1),
            (g.unsqueeze(3) - g.unsqueeze(2)).clamp(max=0.0),
            torch.zeros((), dtype=torch.float32, device=device),
        )
        exp_diff = torch.exp(diff)
        M_kk = torch.einsum("bhid,bhijd,bhjd->bhij", kc, exp_diff, kc) * mask_strict.to(torch.float32)
        M_qk = torch.einsum("bhid,bhijd,bhjd->bhij", qc, exp_diff, kc) * mask_causal.to(torch.float32)

        A = bec.unsqueeze(-1) * M_kk
        eye = torch.eye(L, dtype=torch.float32, device=device)
        T_wy = torch.linalg.solve_triangular(eye + A, eye.expand_as(A), upper=False)

        mask_init = (seg == 0)[:, None, :, None].to(torch.float32)
        k_init = mask_init * torch.exp(g) * kc
        q_init = mask_init * torch.exp(g) * qc

        v_init = torch.einsum("bhid,bhdf->bhif", k_init, S)
        rhs = bec.unsqueeze(-1) * (vpc - v_init)
        U = torch.matmul(T_wy, rhs)

        vhat_c = v_init + torch.matmul(M_kk, U)
        yc = torch.einsum("bhid,bhdf->bhif", q_init, S) + torch.matmul(M_qk, U)
        ys.append(yc)
        vhats.append(vhat_c)

        s_last = seg[:, -1:]                     # [B, 1]
        g_last = g[:, :, -1:, :]                 # [B, H, 1, dh]
        mask_end = (seg == s_last)[:, None, :, None].to(torch.float32)
        k_end = mask_end * torch.exp((g_last - g).clamp(max=0.0)) * kc
        s_keep = (s_last.squeeze(-1) == 0).to(torch.float32)[:, None, None, None]
        S = s_keep * torch.exp(g_last.squeeze(2)).unsqueeze(-1) * S + torch.einsum("bhid,bhif->bhdf", k_end, U)

    y_all = torch.cat(ys, dim=2).permute(0, 2, 1, 3)  # [B, T, H, dh]
    vhat_all = torch.cat(vhats, dim=2).permute(0, 2, 1, 3)
    with torch.no_grad():
        v_raw_f = v.detach().float()
        vh_det = vhat_all.detach()
        num = torch.linalg.vector_norm(v_raw_f - vh_det, dim=-1)
        den = torch.linalg.vector_norm(v_raw_f, dim=-1) + torch.linalg.vector_norm(vh_det, dim=-1) + 1e-6
        eta_tilde = (num / den).clamp(0.0, 1.0)

    return y_all.to(dtype=out_dtype), eta_tilde.detach(), (S if return_final_state else None)


# ---------------------------------------------------------------------------
# NVRTC Autograd 桥接
# ---------------------------------------------------------------------------

def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise ValueError(f"不支持的数据类型：{dtype}")


class _KDAPlusChunkWYNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta_e: torch.Tensor,
        beta_w: torch.Tensor,
        reset_mask: torch.Tensor | None,
        initial_state: torch.Tensor | None,
        chunk_size: int,
        return_final_state: bool,
    ):
        B, T, H, dh = q.shape
        device = q.device
        io_dtype = q.dtype
        dtype_code = _dtype_to_code(io_dtype)

        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if (k.dtype == io_dtype and k.is_contiguous()) else k.to(dtype=io_dtype).contiguous()
        v_c = v if (v.dtype == io_dtype and v.is_contiguous()) else v.to(dtype=io_dtype).contiguous()
        la_f = log_alpha if (log_alpha.dtype == torch.float32 and log_alpha.is_contiguous()) else log_alpha.to(dtype=torch.float32).contiguous()
        be_f = beta_e if (beta_e.dtype == torch.float32 and beta_e.is_contiguous()) else beta_e.to(dtype=torch.float32).contiguous()
        bw_f = beta_w if (beta_w.dtype == torch.float32 and beta_w.is_contiguous()) else beta_w.to(dtype=torch.float32).contiguous()

        if reset_mask is not None:
            if reset_mask.dtype in (torch.bool, torch.uint8):
                r_u8 = reset_mask if reset_mask.is_contiguous() else reset_mask.contiguous()
            else:
                r_u8 = reset_mask.to(dtype=torch.uint8).contiguous()
            r_ptr = int(r_u8.data_ptr())
            has_reset = 1
        else:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=device)
            r_ptr = 0
            has_reset = 0

        if initial_state is not None:
            init_f = initial_state if (initial_state.dtype == torch.float32 and initial_state.is_contiguous()) else initial_state.to(dtype=torch.float32).contiguous()
            init_ptr = int(init_f.data_ptr())
            has_init = 1
        else:
            init_f = torch.empty(0, dtype=torch.float32, device=device)
            init_ptr = 0
            has_init = 0

        y_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        eta_tilde = torch.empty((B, T, H), dtype=torch.float32, device=device)

        if return_final_state:
            final_state = torch.empty((B, H, dh, dh), dtype=torch.float32, device=device)
            final_ptr = int(final_state.data_ptr())
            has_final = 1
        else:
            final_state = torch.empty(0, dtype=torch.float32, device=device)
            final_ptr = 0
            has_final = 0

        C = int(chunk_size)
        C_MAX = 64
        N_c = max(1, (T + C - 1) // C)
        BH = B * H

        if B > 0 and T > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_kernels(dh, maj, min_)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

            # 跨层反传持久保存张量
            S_chunks = torch.empty((BH, N_c, dh, dh), dtype=torch.float32, device=device)
            T_wy = torch.empty((BH, N_c, C_MAX, C_MAX), dtype=torch.float32, device=device)
            U_buf = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
            g_last_exp = torch.empty((BH, N_c, dh), dtype=torch.float32, device=device)

            # 前向临时缓冲（forward 结束即刻释放）
            M_kk = torch.empty((BH, N_c, C_MAX, C_MAX), dtype=torch.float32, device=device)
            M_qk = torch.empty((BH, N_c, C_MAX, C_MAX), dtype=torch.float32, device=device)
            W_wy = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
            U_loc = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
            K_init = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
            Q_init = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
            K_end = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)

            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            # 1. kda_plus_fwd_intra_kernel
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = la_f.data_ptr()
            u64[4].value = be_f.data_ptr()
            u64[5].value = bw_f.data_ptr()
            u64[6].value = r_ptr
            u64[7].value = M_kk.data_ptr()
            u64[8].value = M_qk.data_ptr()
            u64[9].value = T_wy.data_ptr()
            u64[10].value = W_wy.data_ptr()
            u64[11].value = U_loc.data_ptr()
            u64[12].value = K_init.data_ptr()
            u64[13].value = Q_init.data_ptr()
            u64[14].value = K_end.data_ptr()
            u64[15].value = g_last_exp.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = C
            i32[4].value = N_c
            i32[5].value = has_reset
            i32[6].value = dtype_code
            for i in range(16):
                pa[i] = sc.u64_addr[i]
            for j in range(7):
                pa[16 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_intra_kernel"], BH * N_c, 1, 1, 128, 1, 1, stream_ptr, pa)

            # 2. kda_plus_fwd_scan_kernel
            n_col_blks = dh // 8
            u64[0].value = W_wy.data_ptr()
            u64[1].value = U_loc.data_ptr()
            u64[2].value = K_end.data_ptr()
            u64[3].value = g_last_exp.data_ptr()
            u64[4].value = init_ptr
            u64[5].value = S_chunks.data_ptr()
            u64[6].value = U_buf.data_ptr()
            u64[7].value = final_ptr
            i32[0].value = BH
            i32[1].value = T
            i32[2].value = C
            i32[3].value = N_c
            i32[4].value = has_init
            i32[5].value = has_final
            for i in range(8):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[8 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_scan_kernel"], BH, n_col_blks, 1, 32, 1, 1, stream_ptr, pa)

            # 3. kda_plus_fwd_out_kernel
            u64[0].value = v_c.data_ptr()
            u64[1].value = M_kk.data_ptr()
            u64[2].value = M_qk.data_ptr()
            u64[3].value = K_init.data_ptr()
            u64[4].value = Q_init.data_ptr()
            u64[5].value = S_chunks.data_ptr()
            u64[6].value = U_buf.data_ptr()
            u64[7].value = y_out.data_ptr()
            u64[8].value = eta_tilde.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = C
            i32[4].value = N_c
            i32[5].value = dtype_code
            for i in range(9):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[9 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_out_kernel"], BH * N_c, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            S_chunks = torch.empty(0, dtype=torch.float32, device=device)
            T_wy = torch.empty(0, dtype=torch.float32, device=device)
            U_buf = torch.empty(0, dtype=torch.float32, device=device)
            g_last_exp = torch.empty(0, dtype=torch.float32, device=device)
            if return_final_state:
                if initial_state is not None:
                    final_state.copy_(initial_state.float())
                else:
                    final_state.zero_()

        ctx.mark_non_differentiable(eta_tilde)
        ctx.save_for_backward(q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, T_wy, U_buf, g_last_exp)
        ctx.meta = (
            B, T, H, dh, C, N_c, has_reset, has_init, dtype_code, io_dtype,
            k.dtype, v.dtype, log_alpha.dtype, beta_e.dtype, beta_w.dtype,
            initial_state.dtype if initial_state is not None else None,
        )
        return y_out, eta_tilde, final_state

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, _grad_eta: torch.Tensor | None, grad_final: torch.Tensor | None):
        q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, T_wy, U_buf, g_last_exp = ctx.saved_tensors
        (
            B, T, H, dh, C, N_c, has_reset, has_init, dtype_code, io_dtype,
            dt_k, dt_v, dt_la, dt_be, dt_bw, dt_init,
        ) = ctx.meta
        device = q_c.device

        if B == 0 or T == 0 or H == 0:
            d_init = None
            if has_init:
                if grad_final is not None and grad_final.numel() > 0:
                    d_init = grad_final.to(dtype=dt_init)
                else:
                    d_init = torch.zeros((B, H, dh, dh), dtype=dt_init, device=device)
            return (
                torch.zeros_like(q_c),
                torch.zeros_like(k_c, dtype=dt_k),
                torch.zeros_like(v_c, dtype=dt_v),
                torch.zeros_like(la_f, dtype=dt_la),
                torch.zeros_like(be_f, dtype=dt_be),
                torch.zeros_like(bw_f, dtype=dt_bw),
                None,
                d_init,
                None,
                None,
            )

        dy_c = (
            torch.zeros((B, T, H, dh), dtype=io_dtype, device=device)
            if grad_y is None
            else (grad_y if (grad_y.dtype == io_dtype and grad_y.is_contiguous()) else grad_y.to(dtype=io_dtype).contiguous())
        )
        has_d_final = 1 if (grad_final is not None and grad_final.numel() > 0) else 0
        if has_d_final:
            df_f = grad_final if (grad_final.dtype == torch.float32 and grad_final.is_contiguous()) else grad_final.to(dtype=torch.float32).contiguous()
            df_ptr = int(df_f.data_ptr())
        else:
            df_f = torch.empty(0, dtype=torch.float32, device=device)
            df_ptr = 0

        if has_init:
            d_init_f = torch.empty((B, H, dh, dh), dtype=torch.float32, device=device)
            d_init_ptr = int(d_init_f.data_ptr())
        else:
            d_init_f = torch.empty(0, dtype=torch.float32, device=device)
            d_init_ptr = 0

        dq_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dk_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dv_out = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        dla_out = torch.empty((B, T, H, dh), dtype=torch.float32, device=device)
        dbe_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        dbw_out = torch.empty((B, T, H), dtype=torch.float32, device=device)

        C_MAX = 64
        BH = B * H
        M_qk = torch.empty((BH, N_c, C_MAX, C_MAX), dtype=torch.float32, device=device)
        Q_init = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
        K_init = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
        K_end = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
        W_wy = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
        dU_y = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)
        dS_y = torch.empty((BH, N_c, dh, dh), dtype=torch.float32, device=device)
        dS_next = torch.empty((BH, N_c, dh, dh), dtype=torch.float32, device=device)
        dU_buf = torch.empty((BH, N_c, C_MAX, dh), dtype=torch.float32, device=device)

        maj, min_ = _device_cap(device)
        kern = _get_kernels(dh, maj, min_)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        r_ptr = int(r_u8.data_ptr()) if has_reset else 0

        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # Bwd 1: kda_plus_bwd_pre_scan_kernel
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = la_f.data_ptr()
        u64[3].value = be_f.data_ptr()
        u64[4].value = r_ptr
        u64[5].value = T_wy.data_ptr()
        u64[6].value = dy_c.data_ptr()
        u64[7].value = M_qk.data_ptr()
        u64[8].value = Q_init.data_ptr()
        u64[9].value = K_init.data_ptr()
        u64[10].value = K_end.data_ptr()
        u64[11].value = W_wy.data_ptr()
        u64[12].value = dU_y.data_ptr()
        u64[13].value = dS_y.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        i32[6].value = dtype_code
        for i in range(14):
            pa[i] = sc.u64_addr[i]
        for j in range(7):
            pa[14 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_pre_scan_kernel"], BH * N_c, 1, 1, 128, 1, 1, stream_ptr, pa)

        # Bwd 2: kda_plus_bwd_scan_kernel
        n_col_blks = dh // 8
        u64[0].value = W_wy.data_ptr()
        u64[1].value = K_end.data_ptr()
        u64[2].value = g_last_exp.data_ptr()
        u64[3].value = dU_y.data_ptr()
        u64[4].value = dS_y.data_ptr()
        u64[5].value = df_ptr
        u64[6].value = dS_next.data_ptr()
        u64[7].value = dU_buf.data_ptr()
        u64[8].value = d_init_ptr
        i32[0].value = BH
        i32[1].value = T
        i32[2].value = C
        i32[3].value = N_c
        i32[4].value = has_d_final
        i32[5].value = has_init
        for i in range(9):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[9 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_scan_kernel"], BH, n_col_blks, 1, 32, 1, 1, stream_ptr, pa)

        # Bwd 3: kda_plus_bwd_intra_kernel（复用 Q_init, K_init, K_end, W_wy 作为 work_dR, work_dQi, work_dKi, work_dKe）
        work_dR, work_dQi, work_dKi, work_dKe = Q_init, K_init, K_end, W_wy
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = la_f.data_ptr()
        u64[4].value = be_f.data_ptr()
        u64[5].value = bw_f.data_ptr()
        u64[6].value = r_ptr
        u64[7].value = S_chunks.data_ptr()
        u64[8].value = dS_next.data_ptr()
        u64[9].value = T_wy.data_ptr()
        u64[10].value = U_buf.data_ptr()
        u64[11].value = dU_buf.data_ptr()
        u64[12].value = dy_c.data_ptr()
        u64[13].value = g_last_exp.data_ptr()
        u64[14].value = dq_out.data_ptr()
        u64[15].value = dk_out.data_ptr()
        u64[16].value = dv_out.data_ptr()
        u64[17].value = dla_out.data_ptr()
        u64[18].value = dbe_out.data_ptr()
        u64[19].value = dbw_out.data_ptr()
        u64[20].value = work_dR.data_ptr()
        u64[21].value = work_dQi.data_ptr()
        u64[22].value = work_dKi.data_ptr()
        u64[23].value = work_dKe.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        i32[6].value = dtype_code
        for i in range(24):
            pa[i] = sc.u64_addr[i]
        for j in range(7):
            pa[24 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_intra_kernel"], BH * N_c, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dq_out,
            dk_out if dt_k == io_dtype else dk_out.to(dtype=dt_k),
            dv_out if dt_v == io_dtype else dv_out.to(dtype=dt_v),
            dla_out if dt_la == torch.float32 else dla_out.to(dtype=dt_la),
            dbe_out if dt_be == torch.float32 else dbe_out.to(dtype=dt_be),
            dbw_out if dt_bw == torch.float32 else dbw_out.to(dtype=dt_bw),
            None,
            (d_init_f if dt_init == torch.float32 else d_init_f.to(dtype=dt_init)) if has_init else None,
            None,
            None,
        )


def kda_plus_chunk_wy_nvrtc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta_e: torch.Tensor,
    beta_w: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 64,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """KDA+ Chunkwise Parallel WY 统一加速入口：CUDA 且 dh in (64, 128) 且 chunk_size <= 64 走 NVRTC，否则安全回退 eager。"""
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or log_alpha.shape != q.shape:
        raise ValueError(f"q/k/v/log_alpha 形状必须一致 [B,T,H,dh]，得到 {q.shape}")
    B, T, H, dh = q.shape
    if beta_e.shape != (B, T, H) or beta_w.shape != (B, T, H):
        raise ValueError(f"beta_e/beta_w 形状必须为 {(B, T, H)}")
    if reset_mask is not None and reset_mask.shape != (B, T):
        raise ValueError(f"reset_mask 形状必须为 {(B, T)}")
    if initial_state is not None and initial_state.shape != (B, H, dh, dh):
        raise ValueError(f"initial_state 形状必须为 {(B, H, dh, dh)}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size 必须 >= 1，得到 {chunk_size}")

    if (
        q.is_cuda
        and dh in (64, 128)
        and 1 <= chunk_size <= 64
        and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        y, eta, fin = _KDAPlusChunkWYNVRTC.apply(
            q, k, v, log_alpha, beta_e, beta_w, reset_mask, initial_state, int(chunk_size), bool(return_final_state)
        )
        return y, eta, (fin if return_final_state else None)

    return kda_plus_chunk_wy_eager(
        q, k, v, log_alpha, beta_e, beta_w,
        reset_mask=reset_mask,
        initial_state=initial_state,
        chunk_size=chunk_size,
        return_final_state=return_final_state,
    )


__all__ = [
    "kda_plus_available",
    "get_kda_plus_kernel_info",
    "compile_kda_plus_offline",
    "kda_plus_chunk_wy_eager",
    "kda_plus_chunk_wy_nvrtc",
]
