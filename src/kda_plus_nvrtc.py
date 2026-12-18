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
_BF16_KERNEL_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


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

_BF16_KERNEL_NAMES = [
    "kda_plus_fwd_intra_bf16_kernel",
    "kda_plus_fwd_scan_bf16_kernel",
    "kda_plus_fwd_out_epilogue_bf16_kernel",
    "kda_plus_bwd_pre_scan_bf16_kernel",
    "kda_plus_bwd_scan_bf16_kernel",
    "kda_plus_bwd_intra_bf16_kernel",
]

# ---------------------------------------------------------------------------
# NVRTC CUDA C++ 原生 BF16 Tensor Core 加速核源码
#   - 4-warp (128 线程) mma.sync.aligned.m16n8k16 (FP32 累加) 块间扫描，S_c 常驻寄存器
#   - 16x16 分块枢轴分解消除 94% 块内 expf（严守 g_i - g_p <= 0 与 g_p - g_j <= 0，零溢出）
#   - 块内/块间大 GEMM 交由原生 BF16 cuBLAS torch.bmm / baddbmm，零全局 RMW
#   - 不保存 T_wy，S_chunks / U_buf 以 BF16 跨前反传持久化，显著压低激活显存
# ---------------------------------------------------------------------------

_CUDA_SOURCE_BF16 = r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#define C_MAX 64
#define SCAN_ROWS_PER_WARP (HEAD_DIM / 4)
#define SCAN_TILES_PER_WARP (SCAN_ROWS_PER_WARP / 16)
#define SCAN_D_TILES (HEAD_DIM / 16)
#define SCAN_K_TILES 4

static __device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

static __device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(x));
    return res;
}

static __device__ __forceinline__ unsigned int f32x2_to_bf16x2(float lo, float hi) {
    unsigned int res;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(res) : "f"(hi), "f"(lo));
    return res;
}

static __device__ __forceinline__ float half_warp_sum_16(float v, unsigned int mask) {
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

static __device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
    unsigned int addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr) : "l"(ptr)
    );
    return addr;
}

static __device__ __forceinline__ void cp_async_ca_16(unsigned int dst_smem, const void* src_glb, int src_bytes) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_smem), "l"(src_glb), "r"(src_bytes)
    );
}

static __device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

static __device__ __forceinline__ void cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

static __device__ __forceinline__ void ldmatrix_x4(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void ldmatrix_x2_trans(
    unsigned int &r0, unsigned int &r1,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

static __device__ __forceinline__ int swz_mat_off(int r, int c) {
    return (r * HEAD_DIM) + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}

// 128 线程异步加载 [64, HEAD_DIM] BF16 -> 16B-XOR swizzled SMEM（硬件零填 tau >= L）
static __device__ __forceinline__ void load_chunk_mat_swz_bf16(
    unsigned short* sh,
    const unsigned short* __restrict__ src,
    int L,
    int tid
) {
    const int chunks_per_row = HEAD_DIM >> 3; // 8 or 16
    const int total_chunks = 64 * chunks_per_row;
    const int rows_per_iter = 128 / chunks_per_row;
    for (int base = 0; base < total_chunks; base += 128) {
        const int idx = base + tid;
        const int r = idx / chunks_per_row;
        const int ch = idx - r * chunks_per_row;
        const int c = ch << 3;
        unsigned short* dst = sh + swz_mat_off(r, c);
        const void* gptr = (r < L) ? (const void*)(src + r * HEAD_DIM + c) : (const void*)src;
        cp_async_ca_16(smem_u32(dst), gptr, (r < L) ? 16 : 0);
    }
    (void)rows_per_iter;
}

// 在 SMEM 中原位将 sh_A (64x64 严格下三角) 反演为 sh_T = (I + sh_A)^(-1)（全程 FP32 保条件数）
static __device__ __forceinline__ void invert_unit_lower_64_fp32(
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

    for (int level = 0; level < 3; ++level) {
        const int sz = 8 << level;
        const int n_tiles = 4 >> level;
        const int tile_sq = sz * sz;
        const int total_elems = n_tiles * tile_sq;
        for (int idx = tid; idx < total_elems; idx += 128) {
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

static __device__ __forceinline__ int pair_idx_4(int bi, int bj) {
    return ((bi * (bi - 1)) >> 1) + bj;
}

static __device__ __forceinline__ void pack_b_from_bf16_16(
    unsigned int &b0, unsigned int &b1,
    const unsigned short mat[64][16],
    int k_base,
    int n_base,
    int gid,
    int tig
) {
    const int k0 = k_base + (tig << 1);
    const int k1 = k0 + 8;
    const int col = n_base + gid;
    b0 = ((unsigned int)mat[k0 + 1][col] << 16) | (unsigned int)mat[k0][col];
    b1 = ((unsigned int)mat[k1 + 1][col] << 16) | (unsigned int)mat[k1][col];
}

static __device__ __forceinline__ void pack_a_from_bf16_64(
    unsigned int &a0, unsigned int &a1, unsigned int &a2, unsigned int &a3,
    const unsigned short mat[64][64],
    int r_base,
    int c_base,
    int gid,
    int tig
) {
    const int r0 = r_base + gid;
    const int r1 = r0 + 8;
    const int c0 = c_base + (tig << 1);
    const int c1 = c0 + 8;
    a0 = *reinterpret_cast<const unsigned int*>(&mat[r0][c0]);
    a1 = *reinterpret_cast<const unsigned int*>(&mat[r1][c0]);
    a2 = *reinterpret_cast<const unsigned int*>(&mat[r0][c1]);
    a3 = *reinterpret_cast<const unsigned int*>(&mat[r1][c1]);
}

static __device__ __forceinline__ void pack_a_trans_from_bf16_64(
    unsigned int &a0, unsigned int &a1, unsigned int &a2, unsigned int &a3,
    const unsigned short mat[64][64],
    int r_base,
    int c_base,
    int gid,
    int tig
) {
    // 返回 mat[r_base:r_base+16, c_base:c_base+16]^T 的 [16, 16] A fragment
    const int m0 = r_base + (tig << 1);
    const int m1 = m0 + 8;
    const int j0 = c_base + gid;
    const int j1 = j0 + 8;
    a0 = ((unsigned int)mat[m0 + 1][j0] << 16) | (unsigned int)mat[m0][j0];
    a1 = ((unsigned int)mat[m0 + 1][j1] << 16) | (unsigned int)mat[m0][j1];
    a2 = ((unsigned int)mat[m1 + 1][j0] << 16) | (unsigned int)mat[m1][j0];
    a3 = ((unsigned int)mat[m1 + 1][j1] << 16) | (unsigned int)mat[m1][j1];
}

// ---------------------------------------------------------------------------
// Kernel BF16-1: 分块内部准备（4-warp MMA 算非对角 M_kk/M_qk + FP32 精确 WY 求逆）
//   - 输出 BF16 T_wy (temp), R_k = be * K_init, R_v = be * v'，W_wy/U_loc 交由 cuBLAS bmm
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_intra_bf16_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    unsigned short* __restrict__ M_kk_buf,      // [BH, N_c, 64, 64] BF16
    unsigned short* __restrict__ M_qk_buf,      // [BH, N_c, 64, 64] BF16
    unsigned short* __restrict__ T_wy_buf,      // [BH, N_c, 64, 64] BF16 (temp)
    unsigned short* __restrict__ R_k_buf,       // [BH, N_c, 64, D]  BF16 (be * K_init)
    unsigned short* __restrict__ R_v_buf,       // [BH, N_c, 64, D]  BF16 (be * v')
    unsigned short* __restrict__ K_init_buf,    // [BH, N_c, 64, D]  BF16
    unsigned short* __restrict__ Q_init_buf,    // [BH, N_c, 64, D]  BF16
    unsigned short* __restrict__ K_end_buf,     // [BH, N_c, 64, D]  BF16
    float* __restrict__ g_last_exp_buf,         // [BH, N_c, D]      FP32
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ float sh_m1[64][65];
    __shared__ union {
        struct {
            float sh_g[64][17];
            float sh_k[64][17];
            float sh_q[64][17];
            float sh_elo[64][16];
            float sh_ehi[64][16];
            unsigned short sh_k_hi[64][16];
            float sh_g_start[4][16];
            float sh_g_end[4][16];
            float sh_dec[6][16];
        } p1;
        struct {
            float sh_A[64][65];
            float sh_tmp[1024];
        } inv;
    } smem_u;
    float (*const sh_g)[17] = smem_u.p1.sh_g;
    float (*const sh_k)[17] = smem_u.p1.sh_k;
    float (*const sh_q)[17] = smem_u.p1.sh_q;
    float (*const sh_elo)[16] = smem_u.p1.sh_elo;
    float (*const sh_ehi)[16] = smem_u.p1.sh_ehi;
    unsigned short (*const sh_k_hi)[16] = smem_u.p1.sh_k_hi;
    float (*const sh_g_start)[16] = smem_u.p1.sh_g_start;
    float (*const sh_g_end)[16] = smem_u.p1.sh_g_end;
    float (*const sh_dec)[16] = smem_u.p1.sh_dec;
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ int sh_mono[16];
    __shared__ int sh_s_last;
    __shared__ int sh_n_blks;
    __shared__ int sh_all_mono;
    __shared__ int sh_blk_same[4][4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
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
        sh_m1[idx >> 6][idx & 63] = 0.0f;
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
        const int nb = (L + 15) >> 4;
        sh_n_blks = nb;
        for (int bi = 0; bi < 4; ++bi) {
            for (int bj = 0; bj < 4; ++bj) {
                if (bi > bj && bi < nb) {
                    const int j0 = bj * 16;
                    const int i1 = min(L, bi * 16 + 16) - 1;
                    sh_blk_same[bi][bj] = (sh_seg[j0] == sh_seg[i1]) ? 1 : 0;
                } else {
                    sh_blk_same[bi][bj] = 0;
                }
            }
        }
    }
    __syncthreads();
    const int s_last = sh_s_last;
    const int n_blks = sh_n_blks;

    // 1. 按 16 维分片流式加载 q/k/v/log_alpha，用 4-warp MMA 算非对角 16x16 M_kk/M_qk，写 R_k / R_v
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long out_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                const int t = t0 + tau;
                const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
                const float be = beta_e[((long long)b * T + t) * H + h];
                const float bw = beta_w[((long long)b * T + t) * H + h];
                sh_g[tau][d_loc] = log_alpha[idx_elem];
                sh_k[tau][d_loc] = bf16_to_f32(k_in[idx_elem]);
                sh_q[tau][d_loc] = bf16_to_f32(q_in[idx_elem]);
                R_v_buf[out_off] = f32_to_bf16((bw / (be + 1e-6f)) * be * bf16_to_f32(v_in[idx_elem]));
            } else {
                R_v_buf[out_off] = (unsigned short)0;
            }
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            int mono = 1;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) {
                    g_acc = 0.0f;
                } else {
                    const float la = sh_g[tau][tid];
                    if (la > 0.0f) mono = 0;
                    g_acc += la;
                }
                sh_g[tau][tid] = g_acc;
            }
            sh_mono[tid] = mono;
            for (int bi = 0; bi < n_blks; ++bi) {
                const int s0 = bi * 16;
                const int s1 = min(L, s0 + 16) - 1;
                sh_g_start[bi][tid] = sh_g[s0][tid];
                sh_g_end[bi][tid] = sh_g[s1][tid];
            }
            for (int bi = 1; bi < n_blks; ++bi) {
                for (int bj = 0; bj < bi; ++bj) {
                    sh_dec[pair_idx_4(bi, bj)][tid] = (sh_blk_same[bi][bj] && mono)
                        ? expf(sh_g_start[bi][tid] - sh_g_end[bj][tid]) : 0.0f;
                }
            }
            const float g_last = (L > 0) ? sh_g[L - 1][tid] : 0.0f;
            g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d_base + tid] = (s_last == 0) ? expf(g_last) : 0.0f;
        }
        __syncthreads();
        if (tid == 0) {
            int am = 1;
            for (int d = 0; d < 16; ++d) am &= sh_mono[d];
            sh_all_mono = am;
        }
        __syncthreads();
        const int all_mono = sh_all_mono;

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
                const float ki = e_init * k_val;
                K_init_buf[out_off] = f32_to_bf16(ki);
                Q_init_buf[out_off] = f32_to_bf16(e_init * q_val);
                K_end_buf[out_off] = f32_to_bf16(e_end * k_val);
                R_k_buf[out_off] = f32_to_bf16(sh_be[tau] * ki);
                const int bi = tau >> 4;
                const float elo = expf(g_tau - sh_g_start[bi][d_loc]);
                const float ehi = expf(sh_g_end[bi][d_loc] - g_tau);
                sh_elo[tau][d_loc] = elo;
                sh_ehi[tau][d_loc] = ehi;
                sh_k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
            } else {
                K_init_buf[out_off] = (unsigned short)0;
                Q_init_buf[out_off] = (unsigned short)0;
                K_end_buf[out_off] = (unsigned short)0;
                R_k_buf[out_off] = (unsigned short)0;
                sh_elo[tau][d_loc] = 0.0f;
                sh_ehi[tau][d_loc] = 0.0f;
                sh_k_hi[tau][d_loc] = (unsigned short)0;
            }
        }
        __syncthreads();

        // 1a. 非对角 16x16 块（bi > bj）：4-warp Tensor Core mma.m16n8k16
        for (int p = wid; p < 6; p += 4) {
            const int bi = (p == 0) ? 1 : ((p <= 2) ? 2 : 3);
            if (bi >= n_blks) continue;
            const int bj = (p == 0) ? 0 : ((p <= 2) ? (p - 1) : (p - 3));
            const int i_base = bi * 16;
            const int j_base = bj * 16;
            if (sh_blk_same[bi][bj] != 0 && all_mono != 0) {
                const int r0 = i_base + gid;
                const int r1 = r0 + 8;
                const int d0 = tig << 1;
                const int d1 = d0 + 8;
                const float dec0 = sh_dec[p][d0];
                const float dec1 = sh_dec[p][d0 + 1];
                const float dec2 = sh_dec[p][d1];
                const float dec3 = sh_dec[p][d1 + 1];
                const float er0_0 = sh_elo[r0][d0] * dec0, er0_1 = sh_elo[r0][d0 + 1] * dec1;
                const float er0_2 = sh_elo[r0][d1] * dec2, er0_3 = sh_elo[r0][d1 + 1] * dec3;
                const float er1_0 = sh_elo[r1][d0] * dec0, er1_1 = sh_elo[r1][d0 + 1] * dec1;
                const float er1_2 = sh_elo[r1][d1] * dec2, er1_3 = sh_elo[r1][d1 + 1] * dec3;
                const unsigned int ak0 = f32x2_to_bf16x2(sh_k[r0][d0] * er0_0, sh_k[r0][d0 + 1] * er0_1);
                const unsigned int ak1 = f32x2_to_bf16x2(sh_k[r1][d0] * er1_0, sh_k[r1][d0 + 1] * er1_1);
                const unsigned int ak2 = f32x2_to_bf16x2(sh_k[r0][d1] * er0_2, sh_k[r0][d1 + 1] * er0_3);
                const unsigned int ak3 = f32x2_to_bf16x2(sh_k[r1][d1] * er1_2, sh_k[r1][d1 + 1] * er1_3);
                const unsigned int aq0 = f32x2_to_bf16x2(sh_q[r0][d0] * er0_0, sh_q[r0][d0 + 1] * er0_1);
                const unsigned int aq1 = f32x2_to_bf16x2(sh_q[r1][d0] * er1_0, sh_q[r1][d0 + 1] * er1_1);
                const unsigned int aq2 = f32x2_to_bf16x2(sh_q[r0][d1] * er0_2, sh_q[r0][d1 + 1] * er0_3);
                const unsigned int aq3 = f32x2_to_bf16x2(sh_q[r1][d1] * er1_2, sh_q[r1][d1 + 1] * er1_3);
                #pragma unroll
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const int col = j_base + n_half * 8 + gid;
                    const unsigned int b0 = ((unsigned int)sh_k_hi[col][d0 + 1] << 16) | (unsigned int)sh_k_hi[col][d0];
                    const unsigned int b1 = ((unsigned int)sh_k_hi[col][d1 + 1] << 16) | (unsigned int)sh_k_hi[col][d1];
                    float ck0, ck1, ck2, ck3, cq0, cq1, cq2, cq3;
                    mma_m16n8k16_bf16(ck0, ck1, ck2, ck3, ak0, ak1, ak2, ak3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    mma_m16n8k16_bf16(cq0, cq1, cq2, cq3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    const int c0 = j_base + n_half * 8 + d0;
                    if (r0 < L) {
                        sh_m1[r0][c0] += ck0;
                        sh_m1[r0][c0 + 1] += ck1;
                        sh_m1[c0][r0] += cq0;
                        sh_m1[c0 + 1][r0] += cq1;
                    }
                    if (r1 < L) {
                        sh_m1[r1][c0] += ck2;
                        sh_m1[r1][c0 + 1] += ck3;
                        sh_m1[c0][r1] += cq2;
                        sh_m1[c0 + 1][r1] += cq3;
                    }
                }
            } else {
                const int i_len = min(16, L - i_base);
                for (int idx = lane; idx < 256; idx += 32) {
                    const int ri = idx >> 4;
                    const int cj = idx & 15;
                    if (ri < i_len) {
                        const int i = i_base + ri;
                        const int j = j_base + cj;
                        if (sh_seg[i] == sh_seg[j]) {
                            float s_kk = 0.0f;
                            float s_qk = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                const float e = expf(sh_g[i][d] - sh_g[j][d]);
                                const float kj = sh_k[j][d];
                                s_kk += sh_k[i][d] * e * kj;
                                s_qk += sh_q[i][d] * e * kj;
                            }
                            sh_m1[i][j] += s_kk;
                            sh_m1[j][i] += s_qk;
                        }
                    }
                }
            }
        }

        // 1b. 对角 16x16 下三角块（最多 4 * 136 = 544 对，全 128 线程并行）
        for (int idx = tid; idx < 544; idx += 128) {
            const int blk = idx / 136;
            const int rem = idx - blk * 136;
            const int u = rem / 17;
            const int v = rem - u * 17;
            const int ri = (v <= u) ? u : (15 - u);
            const int cj = (v <= u) ? v : (16 - v);
            const int i = blk * 16 + ri;
            const int j = blk * 16 + cj;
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
                sh_m1[j][i] += s_qk;
            }
        }
        __syncthreads();
    }

    // 2. 写出 BF16 M_kk 与 M_qk；构造 A = beta_e * M_kk，FP32 反演 T_wy 并写出 BF16 T_wy_buf
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        const bool strict = (j < i);
        const float mkk = strict ? sh_m1[i][j] : 0.0f;
        const float mqk = strict ? sh_m1[j][i] : ((j == i) ? sh_m1[i][i] : 0.0f);
        M_kk_buf[chunk_mat_base + idx] = f32_to_bf16(mkk);
        M_qk_buf[chunk_mat_base + idx] = f32_to_bf16(mqk);
        smem_u.inv.sh_A[i][j] = (strict && i < L && sh_seg[i] == sh_seg[j]) ? (sh_be[i] * mkk) : 0.0f;
    }
    __syncthreads();

    invert_unit_lower_64_fp32(sh_m1, smem_u.inv.sh_A, smem_u.inv.sh_tmp, L, tid);

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        T_wy_buf[chunk_mat_base + idx] = f32_to_bf16(sh_m1[i][j]);
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-2: 4-warp (128 线程) BF16 Tensor Core 块间前向扫描（FP32 状态常驻寄存器）
//   grid = (BH, HEAD_DIM / 8), block = 128
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_scan_bf16_kernel(
    const unsigned short* __restrict__ W_wy_buf,   // [BH, N_c, 64, D] BF16
    const unsigned short* __restrict__ K_end_buf,  // [BH, N_c, 64, D] BF16
    const float* __restrict__ g_last_exp_buf,      // [BH, N_c, D]     FP32
    const float* __restrict__ init_state,          // [BH, D, D]       FP32 (optional)
    unsigned short* __restrict__ S_chunks_buf,     // [BH, N_c, D, D]  BF16 (out)
    unsigned short* __restrict__ U_buf,            // [BH, N_c, 64, D] BF16 (in-place: U_loc -> U)
    float* __restrict__ final_state,               // [BH, D, D]       FP32 (optional)
    int BH,
    int T,
    int C,
    int N_c,
    int has_init,
    int has_final
) {
    __shared__ __align__(16) unsigned short sh_W[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_Ke[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_S[HEAD_DIM][8];
    __shared__ __align__(16) unsigned short sh_U[64][8];
    __shared__ float sh_P[4][64][8];
    __shared__ float sh_gl[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int col0 = col_blk * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;
    (void)BH;

    // 寄存器常驻 S_c[:, col0:col0+8]（FP32，ZERO inter-chunk spill）
    float s0[SCAN_TILES_PER_WARP];
    float s1[SCAN_TILES_PER_WARP];
    float s2[SCAN_TILES_PER_WARP];
    float s3[SCAN_TILES_PER_WARP];

    const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
    #pragma unroll
    for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
        const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
        if (has_init) {
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            s0[u] = init_state[s_base + (long long)rh * HEAD_DIM + c0];
            s1[u] = init_state[s_base + (long long)rh * HEAD_DIM + c0 + 1];
            s2[u] = init_state[s_base + (long long)rl * HEAD_DIM + c0];
            s3[u] = init_state[s_base + (long long)rl * HEAD_DIM + c0 + 1];
        } else {
            s0[u] = 0.0f;
            s1[u] = 0.0f;
            s2[u] = 0.0f;
            s3[u] = 0.0f;
        }
    }

    for (int c = 0; c < N_c; ++c) {
        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        // 预取 W_wy[c]
        load_chunk_mat_swz_bf16(sh_W, W_wy_buf + vec_base, L, tid);
        cp_async_commit();

        // 写 S_chunks[c] (BF16) 与 sh_S (BF16)
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            const unsigned int ph = f32x2_to_bf16x2(s0[u], s1[u]);
            const unsigned int pl = f32x2_to_bf16x2(s2[u], s3[u]);
            *reinterpret_cast<unsigned int*>(&S_chunks_buf[ck_base + (long long)rh * HEAD_DIM + c0]) = ph;
            *reinterpret_cast<unsigned int*>(&S_chunks_buf[ck_base + (long long)rl * HEAD_DIM + c0]) = pl;
            *reinterpret_cast<unsigned int*>(&sh_S[rh][tig * 2]) = ph;
            *reinterpret_cast<unsigned int*>(&sh_S[rl][tig * 2]) = pl;
        }
        if (tid < HEAD_DIM) {
            sh_gl[tid] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + tid];
        }

        // 等待 W_wy[c]，并异步预取 K_end[c]（与 Phase 1 重叠！）
        cp_async_wait_0();
        __syncthreads();
        load_chunk_mat_swz_bf16(sh_Ke, K_end_buf + vec_base, L, tid);
        cp_async_commit();

        // Phase 1: P_w = W_wy[:, wid*R:(wid+1)*R] @ S_c[wid*R:(wid+1)*R, :]
        #pragma unroll
        for (int k_tile = 0; k_tile < SCAN_K_TILES; ++k_tile) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const int tau_tile0 = k_tile * 16;
            #pragma unroll
            for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
                const int d_tile = wid * SCAN_TILES_PER_WARP + u;
                const int d_tile0 = d_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                const int rr = tau_tile0 + (sub & 1) * 8 + rin;
                const int cc = d_tile0 + (sub >> 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(sh_W + swz_mat_off(rr, cc)));
                ldmatrix_x2_trans(b0, b1, smem_u32(&sh_S[d_tile0 + ldm_b_row][0]));
                mma_m16n8k16_bf16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1, p0, p1, p2, p3);
            }
            const int prh = tau_tile0 + gid;
            const int prl = prh + 8;
            const int pc0 = tig * 2;
            *reinterpret_cast<float2*>(&sh_P[wid][prh][pc0]) = make_float2(p0, p1);
            *reinterpret_cast<float2*>(&sh_P[wid][prl][pc0]) = make_float2(p2, p3);
        }
        __syncthreads();

        // 规约 U = U_loc - sum_w P_w，写出 BF16 U_buf 与 sh_U（tau >= L 置 0）
        // 64 * 8 = 512 BF16 = 256 个 bf16x2 -> 128 线程每线程处理 2 个 bf16x2
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int pair_idx = tid + p * 128;
            const int tau = pair_idx >> 2;
            const int cc = (pair_idx & 3) << 1;
            unsigned int u_pack = 0u;
            if (tau < L) {
                const float2 p0 = *reinterpret_cast<const float2*>(&sh_P[0][tau][cc]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sh_P[1][tau][cc]);
                const float2 p2 = *reinterpret_cast<const float2*>(&sh_P[2][tau][cc]);
                const float2 p3 = *reinterpret_cast<const float2*>(&sh_P[3][tau][cc]);
                const unsigned int ul_pack = *reinterpret_cast<const unsigned int*>(&U_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]);
                const float u0_in = bf16_to_f32((unsigned short)(ul_pack & 0xffffu));
                const float u1_in = bf16_to_f32((unsigned short)(ul_pack >> 16));
                const float u0 = u0_in - (p0.x + p1.x + p2.x + p3.x);
                const float u1 = u1_in - (p0.y + p1.y + p2.y + p3.y);
                u_pack = f32x2_to_bf16x2(u0, u1);
                *reinterpret_cast<unsigned int*>(&U_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]) = u_pack;
            } else {
                *reinterpret_cast<unsigned int*>(&U_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]) = 0u;
            }
            *reinterpret_cast<unsigned int*>(&sh_U[tau][cc]) = u_pack;
        }

        // 等待 K_end[c] 完成
        cp_async_wait_0();
        __syncthreads();

        // Phase 2: S_c = g_last_exp * S_c + K_end^T @ U
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int d_tile = wid * SCAN_TILES_PER_WARP + u;
            const int d_tile0 = d_tile * 16;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int k_tile = 0; k_tile < SCAN_K_TILES; ++k_tile) {
                const int tau_tile0 = k_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                const int rr = tau_tile0 + (sub & 1) * 8 + rin;
                const int cc = d_tile0 + (sub >> 1) * 8;
                // 转置加载：交换 a1 / a2 以精确匹配 K_end^T [d, tau]
                ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(sh_Ke + swz_mat_off(rr, cc)));
                ldmatrix_x2_trans(b0, b1, smem_u32(&sh_U[tau_tile0 + ldm_b_row][0]));
                mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, acc0, acc1, acc2, acc3);
            }
            const float gl_h = sh_gl[d_tile0 + gid];
            const float gl_l = sh_gl[d_tile0 + gid + 8];
            s0[u] = gl_h * s0[u] + acc0;
            s1[u] = gl_h * s1[u] + acc1;
            s2[u] = gl_l * s2[u] + acc2;
            s3[u] = gl_l * s3[u] + acc3;
        }
        __syncthreads();
    }

    if (has_final) {
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            final_state[s_base + (long long)rh * HEAD_DIM + c0] = s0[u];
            final_state[s_base + (long long)rh * HEAD_DIM + c0 + 1] = s1[u];
            final_state[s_base + (long long)rl * HEAD_DIM + c0] = s2[u];
            final_state[s_base + (long long)rl * HEAD_DIM + c0 + 1] = s3[u];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-3: 写出 Y 并计算 detached eta_tilde（零 SMEM 同步，半 warp 规约）
//   grid = (BH * N_c,), block = 128
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_out_epilogue_bf16_kernel(
    const unsigned short* __restrict__ v_in,      // [B, T, H, D] BF16
    const unsigned short* __restrict__ Y_chk,     // [BH, N_c, 64, D] BF16
    const unsigned short* __restrict__ Vhat_chk,  // [BH, N_c, 64, D] BF16
    unsigned short* __restrict__ y_out,           // [B, T, H, D] BF16
    float* __restrict__ eta_tilde_out,            // [B, T, H] FP32
    int B,
    int T,
    int H,
    int C,
    int N_c
) {
    const int tid = threadIdx.x;
    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

    const int d_loc = tid & 15;
    const int tau_loc = tid >> 4; // 0..7
    const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    constexpr int ELEMS_PER_THREAD = HEAD_DIM / 16; // 4 or 8

    for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
        const int tau = tau_blk + tau_loc;
        float s_v = 0.0f, s_vh = 0.0f, s_d = 0.0f;
        if (tau < L) {
            const int t = t0 + tau;
            const long long bthd = (((long long)b * T + t) * H + h) * HEAD_DIM + d_loc * ELEMS_PER_THREAD;
            const long long chk_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_loc * ELEMS_PER_THREAD;
#if HEAD_DIM == 64
            const uint2 yv = *reinterpret_cast<const uint2*>(&Y_chk[chk_off]);
            const uint2 vv = *reinterpret_cast<const uint2*>(&v_in[bthd]);
            const uint2 vhv = *reinterpret_cast<const uint2*>(&Vhat_chk[chk_off]);
            *reinterpret_cast<uint2*>(&y_out[bthd]) = yv;
            const unsigned int va[2] = {vv.x, vv.y};
            const unsigned int vha[2] = {vhv.x, vhv.y};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float v0 = bf16_to_f32((unsigned short)(va[k] & 0xffffu));
                const float v1 = bf16_to_f32((unsigned short)(va[k] >> 16));
                const float h0 = bf16_to_f32((unsigned short)(vha[k] & 0xffffu));
                const float h1 = bf16_to_f32((unsigned short)(vha[k] >> 16));
                const float d0 = v0 - h0;
                const float d1 = v1 - h1;
                s_v += v0 * v0 + v1 * v1;
                s_vh += h0 * h0 + h1 * h1;
                s_d += d0 * d0 + d1 * d1;
            }
#else
            const uint4 yv = *reinterpret_cast<const uint4*>(&Y_chk[chk_off]);
            const uint4 vv = *reinterpret_cast<const uint4*>(&v_in[bthd]);
            const uint4 vhv = *reinterpret_cast<const uint4*>(&Vhat_chk[chk_off]);
            *reinterpret_cast<uint4*>(&y_out[bthd]) = yv;
            const unsigned int va[4] = {vv.x, vv.y, vv.z, vv.w};
            const unsigned int vha[4] = {vhv.x, vhv.y, vhv.z, vhv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = bf16_to_f32((unsigned short)(va[k] & 0xffffu));
                const float v1 = bf16_to_f32((unsigned short)(va[k] >> 16));
                const float h0 = bf16_to_f32((unsigned short)(vha[k] & 0xffffu));
                const float h1 = bf16_to_f32((unsigned short)(vha[k] >> 16));
                const float d0 = v0 - h0;
                const float d1 = v1 - h1;
                s_v += v0 * v0 + v1 * v1;
                s_vh += h0 * h0 + h1 * h1;
                s_d += d0 * d0 + d1 * d1;
            }
#endif
        }
        s_v = half_warp_sum_16(s_v, half_mask);
        s_vh = half_warp_sum_16(s_vh, half_mask);
        s_d = half_warp_sum_16(s_d, half_mask);
        if (tau < L && d_loc == 0) {
            const float eta = fminf(fmaxf(sqrtf(s_d) / (sqrtf(s_v) + sqrtf(s_vh) + 1e-6f), 0.0f), 1.0f);
            const int t = t0 + tau;
            eta_tilde_out[((long long)b * T + t) * H + h] = eta;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-4: 反向重算 Q_init, K_init, K_end, M_qk, T_wy(FP32求逆), R_k 与 dY_chk
//   4-warp MMA 算非对角 M_kk/M_qk；W_wy/dU_y/dS_y 交由原生 BF16 cuBLAS bmm 完成
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_pre_scan_bf16_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const unsigned char* __restrict__ reset_mask,
    const unsigned short* __restrict__ dY_in,
    unsigned short* __restrict__ M_qk_buf,      // [BH, N_c, 64, 64] BF16
    unsigned short* __restrict__ T_wy_buf,      // [BH, N_c, 64, 64] BF16 (temp)
    unsigned short* __restrict__ Q_init_buf,    // [BH, N_c, 64, D]  BF16
    unsigned short* __restrict__ K_init_buf,    // [BH, N_c, 64, D]  BF16 (be * K_init = R_k)
    unsigned short* __restrict__ K_end_buf,     // [BH, N_c, 64, D]  BF16
    unsigned short* __restrict__ dY_chk_buf,    // [BH, N_c, 64, D]  BF16
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ float sh_m1[64][65];
    __shared__ union {
        struct {
            float sh_g[64][17];
            float sh_k[64][17];
            float sh_q[64][17];
            float sh_elo[64][16];
            float sh_ehi[64][16];
            unsigned short sh_k_hi[64][16];
            float sh_g_start[4][16];
            float sh_g_end[4][16];
            float sh_dec[6][16];
        } p1;
        struct {
            float sh_A[64][65];
            float sh_tmp[1024];
        } inv;
    } smem_u;
    float (*const sh_g)[17] = smem_u.p1.sh_g;
    float (*const sh_k)[17] = smem_u.p1.sh_k;
    float (*const sh_q)[17] = smem_u.p1.sh_q;
    float (*const sh_elo)[16] = smem_u.p1.sh_elo;
    float (*const sh_ehi)[16] = smem_u.p1.sh_ehi;
    unsigned short (*const sh_k_hi)[16] = smem_u.p1.sh_k_hi;
    float (*const sh_g_start)[16] = smem_u.p1.sh_g_start;
    float (*const sh_g_end)[16] = smem_u.p1.sh_g_end;
    float (*const sh_dec)[16] = smem_u.p1.sh_dec;
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ int sh_mono[16];
    __shared__ int sh_s_last;
    __shared__ int sh_n_blks;
    __shared__ int sh_all_mono;
    __shared__ int sh_blk_same[4][4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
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
        sh_m1[idx >> 6][idx & 63] = 0.0f;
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
        const int nb = (L + 15) >> 4;
        sh_n_blks = nb;
        for (int bi = 0; bi < 4; ++bi) {
            for (int bj = 0; bj < 4; ++bj) {
                if (bi > bj && bi < nb) {
                    const int j0 = bj * 16;
                    const int i1 = min(L, bi * 16 + 16) - 1;
                    sh_blk_same[bi][bj] = (sh_seg[j0] == sh_seg[i1]) ? 1 : 0;
                } else {
                    sh_blk_same[bi][bj] = 0;
                }
            }
        }
    }
    __syncthreads();
    const int s_last = sh_s_last;
    const int n_blks = sh_n_blks;

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_loc = tid & 15;
        const int tau0 = tid >> 4;
        for (int tau = tau0; tau < C_MAX; tau += 8) {
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_base + d_loc;
            if (tau < L) {
                const int t = t0 + tau;
                const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
                sh_g[tau][d_loc] = log_alpha[idx_elem];
                sh_k[tau][d_loc] = bf16_to_f32(k_in[idx_elem]);
                sh_q[tau][d_loc] = bf16_to_f32(q_in[idx_elem]);
                dY_chk_buf[off] = dY_in[idx_elem];
            } else {
                dY_chk_buf[off] = (unsigned short)0;
            }
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            int mono = 1;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) {
                    g_acc = 0.0f;
                } else {
                    const float la = sh_g[tau][tid];
                    if (la > 0.0f) mono = 0;
                    g_acc += la;
                }
                sh_g[tau][tid] = g_acc;
            }
            sh_mono[tid] = mono;
            for (int bi = 0; bi < n_blks; ++bi) {
                const int s0 = bi * 16;
                const int s1 = min(L, s0 + 16) - 1;
                sh_g_start[bi][tid] = sh_g[s0][tid];
                sh_g_end[bi][tid] = sh_g[s1][tid];
            }
            for (int bi = 1; bi < n_blks; ++bi) {
                for (int bj = 0; bj < bi; ++bj) {
                    sh_dec[pair_idx_4(bi, bj)][tid] = (sh_blk_same[bi][bj] && mono)
                        ? expf(sh_g_start[bi][tid] - sh_g_end[bj][tid]) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int am = 1;
            for (int d = 0; d < 16; ++d) am &= sh_mono[d];
            sh_all_mono = am;
        }
        __syncthreads();
        const int all_mono = sh_all_mono;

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
                // K_init_buf 直接写 R_k = be * K_init 供 bmm(T_wy, R_k) -> W_wy
                K_init_buf[off] = f32_to_bf16(sh_be[tau] * e_init * k_val);
                Q_init_buf[off] = f32_to_bf16(e_init * q_val);
                K_end_buf[off] = f32_to_bf16(e_end * k_val);
                const int bi = tau >> 4;
                const float elo = expf(g_tau - sh_g_start[bi][d_loc]);
                const float ehi = expf(sh_g_end[bi][d_loc] - g_tau);
                sh_elo[tau][d_loc] = elo;
                sh_ehi[tau][d_loc] = ehi;
                sh_k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
            } else {
                K_init_buf[off] = (unsigned short)0;
                Q_init_buf[off] = (unsigned short)0;
                K_end_buf[off] = (unsigned short)0;
                sh_elo[tau][d_loc] = 0.0f;
                sh_ehi[tau][d_loc] = 0.0f;
                sh_k_hi[tau][d_loc] = (unsigned short)0;
            }
        }
        __syncthreads();

        for (int p = wid; p < 6; p += 4) {
            const int bi = (p == 0) ? 1 : ((p <= 2) ? 2 : 3);
            if (bi >= n_blks) continue;
            const int bj = (p == 0) ? 0 : ((p <= 2) ? (p - 1) : (p - 3));
            const int i_base = bi * 16;
            const int j_base = bj * 16;
            if (sh_blk_same[bi][bj] != 0 && all_mono != 0) {
                const int r0 = i_base + gid;
                const int r1 = r0 + 8;
                const int d0 = tig << 1;
                const int d1 = d0 + 8;
                const float dec0 = sh_dec[p][d0];
                const float dec1 = sh_dec[p][d0 + 1];
                const float dec2 = sh_dec[p][d1];
                const float dec3 = sh_dec[p][d1 + 1];
                const float er0_0 = sh_elo[r0][d0] * dec0, er0_1 = sh_elo[r0][d0 + 1] * dec1;
                const float er0_2 = sh_elo[r0][d1] * dec2, er0_3 = sh_elo[r0][d1 + 1] * dec3;
                const float er1_0 = sh_elo[r1][d0] * dec0, er1_1 = sh_elo[r1][d0 + 1] * dec1;
                const float er1_2 = sh_elo[r1][d1] * dec2, er1_3 = sh_elo[r1][d1 + 1] * dec3;
                const unsigned int ak0 = f32x2_to_bf16x2(sh_k[r0][d0] * er0_0, sh_k[r0][d0 + 1] * er0_1);
                const unsigned int ak1 = f32x2_to_bf16x2(sh_k[r1][d0] * er1_0, sh_k[r1][d0 + 1] * er1_1);
                const unsigned int ak2 = f32x2_to_bf16x2(sh_k[r0][d1] * er0_2, sh_k[r0][d1 + 1] * er0_3);
                const unsigned int ak3 = f32x2_to_bf16x2(sh_k[r1][d1] * er1_2, sh_k[r1][d1 + 1] * er1_3);
                const unsigned int aq0 = f32x2_to_bf16x2(sh_q[r0][d0] * er0_0, sh_q[r0][d0 + 1] * er0_1);
                const unsigned int aq1 = f32x2_to_bf16x2(sh_q[r1][d0] * er1_0, sh_q[r1][d0 + 1] * er1_1);
                const unsigned int aq2 = f32x2_to_bf16x2(sh_q[r0][d1] * er0_2, sh_q[r0][d1 + 1] * er0_3);
                const unsigned int aq3 = f32x2_to_bf16x2(sh_q[r1][d1] * er1_2, sh_q[r1][d1 + 1] * er1_3);
                #pragma unroll
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const int col = j_base + n_half * 8 + gid;
                    const unsigned int b0 = ((unsigned int)sh_k_hi[col][d0 + 1] << 16) | (unsigned int)sh_k_hi[col][d0];
                    const unsigned int b1 = ((unsigned int)sh_k_hi[col][d1 + 1] << 16) | (unsigned int)sh_k_hi[col][d1];
                    float ck0, ck1, ck2, ck3, cq0, cq1, cq2, cq3;
                    mma_m16n8k16_bf16(ck0, ck1, ck2, ck3, ak0, ak1, ak2, ak3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    mma_m16n8k16_bf16(cq0, cq1, cq2, cq3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    const int c0 = j_base + n_half * 8 + d0;
                    if (r0 < L) {
                        sh_m1[r0][c0] += ck0;
                        sh_m1[r0][c0 + 1] += ck1;
                        sh_m1[c0][r0] += cq0;
                        sh_m1[c0 + 1][r0] += cq1;
                    }
                    if (r1 < L) {
                        sh_m1[r1][c0] += ck2;
                        sh_m1[r1][c0 + 1] += ck3;
                        sh_m1[c0][r1] += cq2;
                        sh_m1[c0 + 1][r1] += cq3;
                    }
                }
            } else {
                const int i_len = min(16, L - i_base);
                for (int idx = lane; idx < 256; idx += 32) {
                    const int ri = idx >> 4;
                    const int cj = idx & 15;
                    if (ri < i_len) {
                        const int i = i_base + ri;
                        const int j = j_base + cj;
                        if (sh_seg[i] == sh_seg[j]) {
                            float s_kk = 0.0f;
                            float s_qk = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                const float e = expf(sh_g[i][d] - sh_g[j][d]);
                                const float kj = sh_k[j][d];
                                s_kk += sh_k[i][d] * e * kj;
                                s_qk += sh_q[i][d] * e * kj;
                            }
                            sh_m1[i][j] += s_kk;
                            sh_m1[j][i] += s_qk;
                        }
                    }
                }
            }
        }

        for (int idx = tid; idx < 544; idx += 128) {
            const int blk = idx / 136;
            const int rem = idx - blk * 136;
            const int u = rem / 17;
            const int v = rem - u * 17;
            const int ri = (v <= u) ? u : (15 - u);
            const int cj = (v <= u) ? v : (16 - v);
            const int i = blk * 16 + ri;
            const int j = blk * 16 + cj;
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
                sh_m1[j][i] += s_qk;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        const bool strict = (j < i);
        const float mkk = strict ? sh_m1[i][j] : 0.0f;
        const float mqk = strict ? sh_m1[j][i] : ((j == i) ? sh_m1[i][i] : 0.0f);
        M_qk_buf[chunk_mat_base + idx] = f32_to_bf16(mqk);
        smem_u.inv.sh_A[i][j] = (strict && i < L && sh_seg[i] == sh_seg[j]) ? (sh_be[i] * mkk) : 0.0f;
    }
    __syncthreads();

    invert_unit_lower_64_fp32(sh_m1, smem_u.inv.sh_A, smem_u.inv.sh_tmp, L, tid);

    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        T_wy_buf[chunk_mat_base + idx] = f32_to_bf16(sh_m1[i][j]);
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-5: 4-warp (128 线程) BF16 Tensor Core 逆向块间状态扫描（FP32 dS 常驻寄存器）
//   grid = (BH, HEAD_DIM / 8), block = 128
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_scan_bf16_kernel(
    const unsigned short* __restrict__ W_wy_buf,   // [BH, N_c, 64, D] BF16
    const unsigned short* __restrict__ K_end_buf,  // [BH, N_c, 64, D] BF16
    const float* __restrict__ g_last_exp_buf,      // [BH, N_c, D]     FP32
    const unsigned short* __restrict__ dS_y_buf,   // [BH, N_c, D, D]  BF16
    const float* __restrict__ d_final_state,       // [BH, D, D]       FP32 (optional)
    unsigned short* __restrict__ dS_next_buf,      // [BH, N_c, D, D]  BF16 (out)
    unsigned short* __restrict__ dU_buf,           // [BH, N_c, 64, D] BF16 (in-place: dU_y -> dU)
    float* __restrict__ d_init_state,              // [BH, D, D]       FP32 (optional)
    int BH,
    int T,
    int C,
    int N_c,
    int has_d_final,
    int has_d_init
) {
    __shared__ __align__(16) unsigned short sh_Ke[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_W[64 * HEAD_DIM];
    __shared__ __align__(16) unsigned short sh_dS[HEAD_DIM][8];
    __shared__ __align__(16) unsigned short sh_dU[64][8];
    __shared__ float sh_P[4][64][8];
    __shared__ float sh_gl[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int col0 = col_blk * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;
    (void)BH;

    float ds0[SCAN_TILES_PER_WARP];
    float ds1[SCAN_TILES_PER_WARP];
    float ds2[SCAN_TILES_PER_WARP];
    float ds3[SCAN_TILES_PER_WARP];

    const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;
    #pragma unroll
    for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
        const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
        if (has_d_final) {
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            ds0[u] = d_final_state[s_base + (long long)rh * HEAD_DIM + c0];
            ds1[u] = d_final_state[s_base + (long long)rh * HEAD_DIM + c0 + 1];
            ds2[u] = d_final_state[s_base + (long long)rl * HEAD_DIM + c0];
            ds3[u] = d_final_state[s_base + (long long)rl * HEAD_DIM + c0 + 1];
        } else {
            ds0[u] = 0.0f;
            ds1[u] = 0.0f;
            ds2[u] = 0.0f;
            ds3[u] = 0.0f;
        }
    }

    for (int c = N_c - 1; c >= 0; --c) {
        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        // 预取 K_end[c]
        load_chunk_mat_swz_bf16(sh_Ke, K_end_buf + vec_base, L, tid);
        cp_async_commit();

        // 写 dS_next[c] (BF16) 与 sh_dS (BF16)
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            const unsigned int ph = f32x2_to_bf16x2(ds0[u], ds1[u]);
            const unsigned int pl = f32x2_to_bf16x2(ds2[u], ds3[u]);
            *reinterpret_cast<unsigned int*>(&dS_next_buf[ck_base + (long long)rh * HEAD_DIM + c0]) = ph;
            *reinterpret_cast<unsigned int*>(&dS_next_buf[ck_base + (long long)rl * HEAD_DIM + c0]) = pl;
            *reinterpret_cast<unsigned int*>(&sh_dS[rh][tig * 2]) = ph;
            *reinterpret_cast<unsigned int*>(&sh_dS[rl][tig * 2]) = pl;
        }
        if (tid < HEAD_DIM) {
            sh_gl[tid] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + tid];
        }

        cp_async_wait_0();
        __syncthreads();
        load_chunk_mat_swz_bf16(sh_W, W_wy_buf + vec_base, L, tid);
        cp_async_commit();

        // Phase 1: P_w = K_end[:, wid*R:(wid+1)*R] @ dS[wid*R:(wid+1)*R, :]
        #pragma unroll
        for (int k_tile = 0; k_tile < SCAN_K_TILES; ++k_tile) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const int tau_tile0 = k_tile * 16;
            #pragma unroll
            for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
                const int d_tile = wid * SCAN_TILES_PER_WARP + u;
                const int d_tile0 = d_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                const int rr = tau_tile0 + (sub & 1) * 8 + rin;
                const int cc = d_tile0 + (sub >> 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(sh_Ke + swz_mat_off(rr, cc)));
                ldmatrix_x2_trans(b0, b1, smem_u32(&sh_dS[d_tile0 + ldm_b_row][0]));
                mma_m16n8k16_bf16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1, p0, p1, p2, p3);
            }
            const int prh = tau_tile0 + gid;
            const int prl = prh + 8;
            const int pc0 = tig * 2;
            *reinterpret_cast<float2*>(&sh_P[wid][prh][pc0]) = make_float2(p0, p1);
            *reinterpret_cast<float2*>(&sh_P[wid][prl][pc0]) = make_float2(p2, p3);
        }
        __syncthreads();

        // 规约 dU = dU_y + sum_w P_w，写出 BF16 dU_buf 与 sh_dU（tau >= L 置 0）
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int pair_idx = tid + p * 128;
            const int tau = pair_idx >> 2;
            const int cc = (pair_idx & 3) << 1;
            unsigned int u_pack = 0u;
            if (tau < L) {
                const float2 p0 = *reinterpret_cast<const float2*>(&sh_P[0][tau][cc]);
                const float2 p1 = *reinterpret_cast<const float2*>(&sh_P[1][tau][cc]);
                const float2 p2 = *reinterpret_cast<const float2*>(&sh_P[2][tau][cc]);
                const float2 p3 = *reinterpret_cast<const float2*>(&sh_P[3][tau][cc]);
                const unsigned int ul_pack = *reinterpret_cast<const unsigned int*>(&dU_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]);
                const float u0_in = bf16_to_f32((unsigned short)(ul_pack & 0xffffu));
                const float u1_in = bf16_to_f32((unsigned short)(ul_pack >> 16));
                const float u0 = u0_in + (p0.x + p1.x + p2.x + p3.x);
                const float u1 = u1_in + (p0.y + p1.y + p2.y + p3.y);
                u_pack = f32x2_to_bf16x2(u0, u1);
                *reinterpret_cast<unsigned int*>(&dU_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]) = u_pack;
            } else {
                *reinterpret_cast<unsigned int*>(&dU_buf[vec_base + (long long)tau * HEAD_DIM + col0 + cc]) = 0u;
            }
            *reinterpret_cast<unsigned int*>(&sh_dU[tau][cc]) = u_pack;
        }

        cp_async_wait_0();
        __syncthreads();

        // Phase 2: dS = g_last_exp * dS - W_wy^T @ dU + dS_y
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int d_tile = wid * SCAN_TILES_PER_WARP + u;
            const int d_tile0 = d_tile * 16;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int k_tile = 0; k_tile < SCAN_K_TILES; ++k_tile) {
                const int tau_tile0 = k_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                const int rr = tau_tile0 + (sub & 1) * 8 + rin;
                const int cc = d_tile0 + (sub >> 1) * 8;
                ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(sh_W + swz_mat_off(rr, cc)));
                ldmatrix_x2_trans(b0, b1, smem_u32(&sh_dU[tau_tile0 + ldm_b_row][0]));
                mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, acc0, acc1, acc2, acc3);
            }
            const int rh = d_tile0 + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            const unsigned int dyh = *reinterpret_cast<const unsigned int*>(&dS_y_buf[ck_base + (long long)rh * HEAD_DIM + c0]);
            const unsigned int dyl = *reinterpret_cast<const unsigned int*>(&dS_y_buf[ck_base + (long long)rl * HEAD_DIM + c0]);
            const float gl_h = sh_gl[rh];
            const float gl_l = sh_gl[rl];
            ds0[u] = gl_h * ds0[u] - acc0 + bf16_to_f32((unsigned short)(dyh & 0xffffu));
            ds1[u] = gl_h * ds1[u] - acc1 + bf16_to_f32((unsigned short)(dyh >> 16));
            ds2[u] = gl_l * ds2[u] - acc2 + bf16_to_f32((unsigned short)(dyl & 0xffffu));
            ds3[u] = gl_l * ds3[u] - acc3 + bf16_to_f32((unsigned short)(dyl >> 16));
        }
        __syncthreads();
    }

    if (has_d_init) {
        #pragma unroll
        for (int u = 0; u < SCAN_TILES_PER_WARP; ++u) {
            const int r_base = (wid * SCAN_TILES_PER_WARP + u) * 16;
            const int rh = r_base + gid;
            const int rl = rh + 8;
            const int c0 = col0 + tig * 2;
            d_init_state[s_base + (long long)rh * HEAD_DIM + c0] = ds0[u];
            d_init_state[s_base + (long long)rh * HEAD_DIM + c0 + 1] = ds1[u];
            d_init_state[s_base + (long long)rl * HEAD_DIM + c0] = ds2[u];
            d_init_state[s_base + (long long)rl * HEAD_DIM + c0 + 1] = ds3[u];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-6: 块内全部参数梯度（4-warp 均衡 Tensor Core mma.m16n8k16 非对角块 + cuBLAS bmm）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_intra_bf16_kernel(
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    const unsigned short* __restrict__ S_chunks_buf,  // [BH, N_c, D, D]  BF16
    const unsigned short* __restrict__ dS_next_buf,   // [BH, N_c, D, D]  BF16
    const unsigned short* __restrict__ dR_buf,        // [BH, N_c, 64, D] BF16
    const unsigned short* __restrict__ dA_mat_buf,    // [BH, N_c, 64, 64] BF16 (dR @ U^T, 核内取负)
    const unsigned short* __restrict__ dMqk_buf,      // [BH, N_c, 64, 64] BF16 (dY @ U^T)
    const unsigned short* __restrict__ dQi_buf,       // [BH, N_c, 64, D] BF16 (dY @ S^T)
    const unsigned short* __restrict__ dKi_raw_buf,   // [BH, N_c, 64, D] BF16 (dR @ S^T, 未乘 -be)
    const unsigned short* __restrict__ dKe_buf,       // [BH, N_c, 64, D] BF16 (U @ dS_next^T)
    const float* __restrict__ g_last_exp_buf,         // [BH, N_c, D]     FP32
    unsigned short* __restrict__ dq_out,
    unsigned short* __restrict__ dk_out,
    unsigned short* __restrict__ dv_out,
    float* __restrict__ dlog_alpha_out,
    float* __restrict__ dbeta_e_out,
    float* __restrict__ dbeta_w_out,
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ __align__(16) unsigned short sh_dA[64][64];
    __shared__ __align__(16) unsigned short sh_dMqk[64][64];
    __shared__ float sh_g[64][16];
    __shared__ float sh_k[64][16];
    __shared__ float sh_q[64][16];
    __shared__ union {
        struct {
            unsigned short sh_elo[64][16];
            unsigned short sh_ehi[64][16];
        } off;
        float sh_alpha[64][16];
    } alpha_u;
    unsigned short (*const sh_elo)[16] = alpha_u.off.sh_elo;
    unsigned short (*const sh_ehi)[16] = alpha_u.off.sh_ehi;
    float (*const sh_alpha)[16] = alpha_u.sh_alpha;
    __shared__ unsigned short sh_row_dq[48][16];
    __shared__ unsigned short sh_row_da[48][16];
    __shared__ unsigned short sh_col_da[48][16];
    __shared__ unsigned short sh_col_dq[48][16];
    __shared__ union {
        struct {
            unsigned short k_hi[64][16];
            unsigned short k_lo_be[64][16];
            unsigned short q_lo[64][16];
        } mma_in;
        float ke_term[64][16];
    } work_u;
    __shared__ float sh_g_start[4][16];
    __shared__ float sh_g_end[4][16];
    __shared__ float sh_dec[6][16];
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];
    __shared__ float sh_be[64];
    __shared__ float sh_bw[64];
    __shared__ float sh_dbe[64];
    __shared__ float sh_dbw[64];
    __shared__ int sh_mono[16];
    __shared__ int sh_s_last;
    __shared__ int sh_n_blks;
    __shared__ int sh_all_mono;
    __shared__ int sh_blk_same[4][4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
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

    for (int idx4 = tid; idx4 < 512; idx4 += 128) {
        const int i = idx4 >> 3;
        const int j = (idx4 & 7) << 3;
        *reinterpret_cast<uint4*>(&sh_dA[i][j]) = *reinterpret_cast<const uint4*>(&dA_mat_buf[chunk_mat_base + i * 64 + j]);
        *reinterpret_cast<uint4*>(&sh_dMqk[i][j]) = *reinterpret_cast<const uint4*>(&dMqk_buf[chunk_mat_base + i * 64 + j]);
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
        const int nb = (L + 15) >> 4;
        sh_n_blks = nb;
        for (int bi = 0; bi < 4; ++bi) {
            for (int bj = 0; bj < 4; ++bj) {
                if (bi > bj && bi < nb) {
                    const int j0 = bj * 16;
                    const int i1 = min(L, bi * 16 + 16) - 1;
                    sh_blk_same[bi][bj] = (sh_seg[j0] == sh_seg[i1]) ? 1 : 0;
                } else {
                    sh_blk_same[bi][bj] = 0;
                }
            }
        }
    }
    __syncthreads();
    const int s_last = sh_s_last;
    const int n_blks = sh_n_blks;

    const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int d_loc = tid & 15;
    const int tau0 = tid >> 4;

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_glb = d_base + d_loc;

        // 将本 16 维 log_alpha 暂存寄存器，待 MMA 结束后写入 alpha_u.sh_alpha（零额外 SMEM）
        float my_la[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
                const float la_v = log_alpha[elem_idx];
                my_la[s] = la_v;
                sh_g[tau][d_loc] = la_v;
                sh_k[tau][d_loc] = bf16_to_f32(k_in[elem_idx]);
                sh_q[tau][d_loc] = bf16_to_f32(q_in[elem_idx]);
            } else {
                my_la[s] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < 16) {
            float g_acc = 0.0f;
            int mono = 1;
            for (int tau = 0; tau < L; ++tau) {
                if (sh_r[tau] != 0) {
                    g_acc = 0.0f;
                } else {
                    const float la = sh_g[tau][tid];
                    if (la > 0.0f) mono = 0;
                    g_acc += la;
                }
                sh_g[tau][tid] = g_acc;
            }
            sh_mono[tid] = mono;
            for (int bi = 0; bi < n_blks; ++bi) {
                const int s0 = bi * 16;
                const int s1 = min(L, s0 + 16) - 1;
                sh_g_start[bi][tid] = sh_g[s0][tid];
                sh_g_end[bi][tid] = sh_g[s1][tid];
            }
            for (int bi = 1; bi < n_blks; ++bi) {
                for (int bj = 0; bj < bi; ++bj) {
                    sh_dec[pair_idx_4(bi, bj)][tid] = (sh_blk_same[bi][bj] && mono)
                        ? expf(sh_g_start[bi][tid] - sh_g_end[bj][tid]) : 0.0f;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int am = 1;
            for (int d = 0; d < 16; ++d) am &= sh_mono[d];
            sh_all_mono = am;
        }
        __syncthreads();
        const int all_mono = sh_all_mono;

        const float g_last = (L > 0) ? sh_g[L - 1][d_loc] : 0.0f;
        const float gl_exp = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d_glb];

        // 预计算 k_hi, k_lo_be, q_lo, sh_elo, sh_ehi 并融合 dv, dbeta_w, dbeta_e(vp + v_hat_init)
        for (int tau_blk = 0; tau_blk < C_MAX; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            float dbw_c = 0.0f;
            float dbe_c = 0.0f;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const int bi = tau >> 4;
                const float elo = expf(g_tau - sh_g_start[bi][d_loc]);
                const float ehi = expf(sh_g_end[bi][d_loc] - g_tau);
                const float k_val = sh_k[tau][d_loc];
                const float q_val = sh_q[tau][d_loc];
                const float be = sh_be[tau];
                const float bw = sh_bw[tau];
                sh_elo[tau][d_loc] = f32_to_bf16(elo);
                sh_ehi[tau][d_loc] = f32_to_bf16(ehi);
                work_u.mma_in.k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
                work_u.mma_in.k_lo_be[tau][d_loc] = f32_to_bf16(be * elo * k_val);
                work_u.mma_in.q_lo[tau][d_loc] = f32_to_bf16(elo * q_val);

                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
                const long long vec_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_glb;
                const float dr = bf16_to_f32(dR_buf[vec_off]);
                const float v_val = bf16_to_f32(v_in[elem_idx]);
                const float inv_be = 1.0f / (be + 1e-6f);
                const float ratio = bw * inv_be;
                const float dvp = be * dr;
                dv_out[elem_idx] = f32_to_bf16(ratio * dvp);
                dbw_c = v_val * dvp * inv_be;
                dbe_c = (dr * v_val) * (ratio * inv_be * 1e-6f);
                if (sh_seg[tau] == 0) {
                    const float k_init_d = expf(g_tau) * k_val;
                    const float dki_raw = bf16_to_f32(dKi_raw_buf[vec_off]);
                    dbe_c -= k_init_d * dki_raw;
                }
            } else {
                sh_elo[tau][d_loc] = (unsigned short)0;
                sh_ehi[tau][d_loc] = (unsigned short)0;
                work_u.mma_in.k_hi[tau][d_loc] = (unsigned short)0;
                work_u.mma_in.k_lo_be[tau][d_loc] = (unsigned short)0;
                work_u.mma_in.q_lo[tau][d_loc] = (unsigned short)0;
            }
            dbw_c = half_warp_sum_16(dbw_c, half_mask);
            dbe_c = half_warp_sum_16(dbe_c, half_mask);
            if (tau < L && d_loc == 0) {
                sh_dbw[tau] += dbw_c;
                sh_dbe[tau] += dbe_c;
            }
        }
        __syncthreads();

        // 4-warp 均衡 Tensor Core mma.m16n8k16 非对角 16x16 块
        {
            const int d0 = tig << 1;
            const int d1 = d0 + 8;
            if (wid == 0) {
                // Row bi = 3, bj = 0, 1, 2 -> sh_row_dq/da[32:48]
                float rdq0 = 0.0f, rdq1 = 0.0f, rdq2 = 0.0f, rdq3 = 0.0f;
                float rdq4 = 0.0f, rdq5 = 0.0f, rdq6 = 0.0f, rdq7 = 0.0f;
                float rda0 = 0.0f, rda1 = 0.0f, rda2 = 0.0f, rda3 = 0.0f;
                float rda4 = 0.0f, rda5 = 0.0f, rda6 = 0.0f, rda7 = 0.0f;
                if (n_blks > 3 && all_mono != 0) {
                    const int r_top = 48 + gid;
                    const int r_bot = r_top + 8;
                    #pragma unroll
                    for (int bj = 0; bj < 3; ++bj) {
                        if (sh_blk_same[3][bj] != 0) {
                            const int p = pair_idx_4(3, bj);
                            const float dc0 = sh_dec[p][d0], dc1 = sh_dec[p][d0 + 1];
                            const float dc2 = sh_dec[p][d1], dc3 = sh_dec[p][d1 + 1];
                            const float f0 = bf16_to_f32(sh_elo[r_top][d0]) * dc0;
                            const float f1 = bf16_to_f32(sh_elo[r_top][d0 + 1]) * dc1;
                            const float f2 = bf16_to_f32(sh_elo[r_bot][d0]) * dc0;
                            const float f3 = bf16_to_f32(sh_elo[r_bot][d0 + 1]) * dc1;
                            const float f4 = bf16_to_f32(sh_elo[r_top][d1]) * dc2;
                            const float f5 = bf16_to_f32(sh_elo[r_top][d1 + 1]) * dc3;
                            const float f6 = bf16_to_f32(sh_elo[r_bot][d1]) * dc2;
                            const float f7 = bf16_to_f32(sh_elo[r_bot][d1 + 1]) * dc3;
                            unsigned int aq0, aq1, aq2, aq3, aa0, aa1, aa2, aa3, b0, b1;
                            pack_a_from_bf16_64(aq0, aq1, aq2, aq3, sh_dMqk, 48, bj * 16, gid, tig);
                            pack_a_from_bf16_64(aa0, aa1, aa2, aa3, sh_dA, 48, bj * 16, gid, tig);
                            float t0, t1, t2, t3;
                            pack_b_from_bf16_16(b0, b1, work_u.mma_in.k_hi, bj * 16, 0, gid, tig);
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rdq0 += t0 * f0; rdq1 += t1 * f1; rdq2 += t2 * f2; rdq3 += t3 * f3;
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rda0 -= t0 * f0; rda1 -= t1 * f1; rda2 -= t2 * f2; rda3 -= t3 * f3;
                            pack_b_from_bf16_16(b0, b1, work_u.mma_in.k_hi, bj * 16, 8, gid, tig);
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rdq4 += t0 * f4; rdq5 += t1 * f5; rdq6 += t2 * f6; rdq7 += t3 * f7;
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rda4 -= t0 * f4; rda5 -= t1 * f5; rda6 -= t2 * f6; rda7 -= t3 * f7;
                        }
                    }
                }
                const int wr0 = 32 + gid, wr1 = wr0 + 8;
                *reinterpret_cast<unsigned int*>(&sh_row_dq[wr0][d0]) = f32x2_to_bf16x2(rdq0, rdq1);
                *reinterpret_cast<unsigned int*>(&sh_row_dq[wr1][d0]) = f32x2_to_bf16x2(rdq2, rdq3);
                *reinterpret_cast<unsigned int*>(&sh_row_dq[wr0][d1]) = f32x2_to_bf16x2(rdq4, rdq5);
                *reinterpret_cast<unsigned int*>(&sh_row_dq[wr1][d1]) = f32x2_to_bf16x2(rdq6, rdq7);
                *reinterpret_cast<unsigned int*>(&sh_row_da[wr0][d0]) = f32x2_to_bf16x2(rda0, rda1);
                *reinterpret_cast<unsigned int*>(&sh_row_da[wr1][d0]) = f32x2_to_bf16x2(rda2, rda3);
                *reinterpret_cast<unsigned int*>(&sh_row_da[wr0][d1]) = f32x2_to_bf16x2(rda4, rda5);
                *reinterpret_cast<unsigned int*>(&sh_row_da[wr1][d1]) = f32x2_to_bf16x2(rda6, rda7);
            } else if (wid == 1) {
                // Row bi = 2 (bj = 0, 1) -> [16:32], Row bi = 1 (bj = 0) -> [0:16]
                #pragma unroll
                for (int bi = 1; bi <= 2; ++bi) {
                    float rdq0 = 0.0f, rdq1 = 0.0f, rdq2 = 0.0f, rdq3 = 0.0f;
                    float rdq4 = 0.0f, rdq5 = 0.0f, rdq6 = 0.0f, rdq7 = 0.0f;
                    float rda0 = 0.0f, rda1 = 0.0f, rda2 = 0.0f, rda3 = 0.0f;
                    float rda4 = 0.0f, rda5 = 0.0f, rda6 = 0.0f, rda7 = 0.0f;
                    if (n_blks > bi && all_mono != 0) {
                        const int r_top = bi * 16 + gid;
                        const int r_bot = r_top + 8;
                        for (int bj = 0; bj < bi; ++bj) {
                            if (sh_blk_same[bi][bj] != 0) {
                                const int p = pair_idx_4(bi, bj);
                                const float dc0 = sh_dec[p][d0], dc1 = sh_dec[p][d0 + 1];
                                const float dc2 = sh_dec[p][d1], dc3 = sh_dec[p][d1 + 1];
                                const float f0 = bf16_to_f32(sh_elo[r_top][d0]) * dc0;
                                const float f1 = bf16_to_f32(sh_elo[r_top][d0 + 1]) * dc1;
                                const float f2 = bf16_to_f32(sh_elo[r_bot][d0]) * dc0;
                                const float f3 = bf16_to_f32(sh_elo[r_bot][d0 + 1]) * dc1;
                                const float f4 = bf16_to_f32(sh_elo[r_top][d1]) * dc2;
                                const float f5 = bf16_to_f32(sh_elo[r_top][d1 + 1]) * dc3;
                                const float f6 = bf16_to_f32(sh_elo[r_bot][d1]) * dc2;
                                const float f7 = bf16_to_f32(sh_elo[r_bot][d1 + 1]) * dc3;
                                unsigned int aq0, aq1, aq2, aq3, aa0, aa1, aa2, aa3, b0, b1;
                                pack_a_from_bf16_64(aq0, aq1, aq2, aq3, sh_dMqk, bi * 16, bj * 16, gid, tig);
                                pack_a_from_bf16_64(aa0, aa1, aa2, aa3, sh_dA, bi * 16, bj * 16, gid, tig);
                                float t0, t1, t2, t3;
                                pack_b_from_bf16_16(b0, b1, work_u.mma_in.k_hi, bj * 16, 0, gid, tig);
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rdq0 += t0 * f0; rdq1 += t1 * f1; rdq2 += t2 * f2; rdq3 += t3 * f3;
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rda0 -= t0 * f0; rda1 -= t1 * f1; rda2 -= t2 * f2; rda3 -= t3 * f3;
                                pack_b_from_bf16_16(b0, b1, work_u.mma_in.k_hi, bj * 16, 8, gid, tig);
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rdq4 += t0 * f4; rdq5 += t1 * f5; rdq6 += t2 * f6; rdq7 += t3 * f7;
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rda4 -= t0 * f4; rda5 -= t1 * f5; rda6 -= t2 * f6; rda7 -= t3 * f7;
                            }
                        }
                    }
                    const int wr0 = (bi - 1) * 16 + gid, wr1 = wr0 + 8;
                    *reinterpret_cast<unsigned int*>(&sh_row_dq[wr0][d0]) = f32x2_to_bf16x2(rdq0, rdq1);
                    *reinterpret_cast<unsigned int*>(&sh_row_dq[wr1][d0]) = f32x2_to_bf16x2(rdq2, rdq3);
                    *reinterpret_cast<unsigned int*>(&sh_row_dq[wr0][d1]) = f32x2_to_bf16x2(rdq4, rdq5);
                    *reinterpret_cast<unsigned int*>(&sh_row_dq[wr1][d1]) = f32x2_to_bf16x2(rdq6, rdq7);
                    *reinterpret_cast<unsigned int*>(&sh_row_da[wr0][d0]) = f32x2_to_bf16x2(rda0, rda1);
                    *reinterpret_cast<unsigned int*>(&sh_row_da[wr1][d0]) = f32x2_to_bf16x2(rda2, rda3);
                    *reinterpret_cast<unsigned int*>(&sh_row_da[wr0][d1]) = f32x2_to_bf16x2(rda4, rda5);
                    *reinterpret_cast<unsigned int*>(&sh_row_da[wr1][d1]) = f32x2_to_bf16x2(rda6, rda7);
                }
            } else if (wid == 2) {
                // Col bj = 0, bi = 1, 2, 3 -> sh_col_da/dq[0:16]
                float cdm0 = 0.0f, cdm1 = 0.0f, cdm2 = 0.0f, cdm3 = 0.0f;
                float cdm4 = 0.0f, cdm5 = 0.0f, cdm6 = 0.0f, cdm7 = 0.0f;
                float cdq0 = 0.0f, cdq1 = 0.0f, cdq2 = 0.0f, cdq3 = 0.0f;
                float cdq4 = 0.0f, cdq5 = 0.0f, cdq6 = 0.0f, cdq7 = 0.0f;
                if (all_mono != 0) {
                    const int j_top = gid;
                    const int j_bot = gid + 8;
                    #pragma unroll
                    for (int bi = 1; bi < 4; ++bi) {
                        if (bi < n_blks && sh_blk_same[bi][0] != 0) {
                            const int p = pair_idx_4(bi, 0);
                            const float dc0 = sh_dec[p][d0], dc1 = sh_dec[p][d0 + 1];
                            const float dc2 = sh_dec[p][d1], dc3 = sh_dec[p][d1 + 1];
                            const float f0 = bf16_to_f32(sh_ehi[j_top][d0]) * dc0;
                            const float f1 = bf16_to_f32(sh_ehi[j_top][d0 + 1]) * dc1;
                            const float f2 = bf16_to_f32(sh_ehi[j_bot][d0]) * dc0;
                            const float f3 = bf16_to_f32(sh_ehi[j_bot][d0 + 1]) * dc1;
                            const float f4 = bf16_to_f32(sh_ehi[j_top][d1]) * dc2;
                            const float f5 = bf16_to_f32(sh_ehi[j_top][d1 + 1]) * dc3;
                            const float f6 = bf16_to_f32(sh_ehi[j_bot][d1]) * dc2;
                            const float f7 = bf16_to_f32(sh_ehi[j_bot][d1 + 1]) * dc3;
                            unsigned int aa0, aa1, aa2, aa3, aq0, aq1, aq2, aq3, bk0, bk1, bq0, bq1;
                            pack_a_trans_from_bf16_64(aa0, aa1, aa2, aa3, sh_dA, bi * 16, 0, gid, tig);
                            pack_a_trans_from_bf16_64(aq0, aq1, aq2, aq3, sh_dMqk, bi * 16, 0, gid, tig);
                            float t0, t1, t2, t3;
                            pack_b_from_bf16_16(bk0, bk1, work_u.mma_in.k_lo_be, bi * 16, 0, gid, tig);
                            pack_b_from_bf16_16(bq0, bq1, work_u.mma_in.q_lo, bi * 16, 0, gid, tig);
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdm0 -= t0 * f0; cdm1 -= t1 * f1; cdm2 -= t2 * f2; cdm3 -= t3 * f3;
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdq0 += t0 * f0; cdq1 += t1 * f1; cdq2 += t2 * f2; cdq3 += t3 * f3;
                            pack_b_from_bf16_16(bk0, bk1, work_u.mma_in.k_lo_be, bi * 16, 8, gid, tig);
                            pack_b_from_bf16_16(bq0, bq1, work_u.mma_in.q_lo, bi * 16, 8, gid, tig);
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdm4 -= t0 * f4; cdm5 -= t1 * f5; cdm6 -= t2 * f6; cdm7 -= t3 * f7;
                            mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdq4 += t0 * f4; cdq5 += t1 * f5; cdq6 += t2 * f6; cdq7 += t3 * f7;
                        }
                    }
                }
                const int wr0 = gid, wr1 = gid + 8;
                *reinterpret_cast<unsigned int*>(&sh_col_da[wr0][d0]) = f32x2_to_bf16x2(cdm0, cdm1);
                *reinterpret_cast<unsigned int*>(&sh_col_da[wr1][d0]) = f32x2_to_bf16x2(cdm2, cdm3);
                *reinterpret_cast<unsigned int*>(&sh_col_da[wr0][d1]) = f32x2_to_bf16x2(cdm4, cdm5);
                *reinterpret_cast<unsigned int*>(&sh_col_da[wr1][d1]) = f32x2_to_bf16x2(cdm6, cdm7);
                *reinterpret_cast<unsigned int*>(&sh_col_dq[wr0][d0]) = f32x2_to_bf16x2(cdq0, cdq1);
                *reinterpret_cast<unsigned int*>(&sh_col_dq[wr1][d0]) = f32x2_to_bf16x2(cdq2, cdq3);
                *reinterpret_cast<unsigned int*>(&sh_col_dq[wr0][d1]) = f32x2_to_bf16x2(cdq4, cdq5);
                *reinterpret_cast<unsigned int*>(&sh_col_dq[wr1][d1]) = f32x2_to_bf16x2(cdq6, cdq7);
            } else {
                // Col bj = 1 (bi = 2, 3) -> [16:32], Col bj = 2 (bi = 3) -> [32:48]
                #pragma unroll
                for (int bj = 1; bj <= 2; ++bj) {
                    float cdm0 = 0.0f, cdm1 = 0.0f, cdm2 = 0.0f, cdm3 = 0.0f;
                    float cdm4 = 0.0f, cdm5 = 0.0f, cdm6 = 0.0f, cdm7 = 0.0f;
                    float cdq0 = 0.0f, cdq1 = 0.0f, cdq2 = 0.0f, cdq3 = 0.0f;
                    float cdq4 = 0.0f, cdq5 = 0.0f, cdq6 = 0.0f, cdq7 = 0.0f;
                    if (all_mono != 0) {
                        const int j_top = bj * 16 + gid;
                        const int j_bot = j_top + 8;
                        for (int bi = bj + 1; bi < 4; ++bi) {
                            if (bi < n_blks && sh_blk_same[bi][bj] != 0) {
                                const int p = pair_idx_4(bi, bj);
                                const float dc0 = sh_dec[p][d0], dc1 = sh_dec[p][d0 + 1];
                                const float dc2 = sh_dec[p][d1], dc3 = sh_dec[p][d1 + 1];
                                const float f0 = bf16_to_f32(sh_ehi[j_top][d0]) * dc0;
                                const float f1 = bf16_to_f32(sh_ehi[j_top][d0 + 1]) * dc1;
                                const float f2 = bf16_to_f32(sh_ehi[j_bot][d0]) * dc0;
                                const float f3 = bf16_to_f32(sh_ehi[j_bot][d0 + 1]) * dc1;
                                const float f4 = bf16_to_f32(sh_ehi[j_top][d1]) * dc2;
                                const float f5 = bf16_to_f32(sh_ehi[j_top][d1 + 1]) * dc3;
                                const float f6 = bf16_to_f32(sh_ehi[j_bot][d1]) * dc2;
                                const float f7 = bf16_to_f32(sh_ehi[j_bot][d1 + 1]) * dc3;
                                unsigned int aa0, aa1, aa2, aa3, aq0, aq1, aq2, aq3, bk0, bk1, bq0, bq1;
                                pack_a_trans_from_bf16_64(aa0, aa1, aa2, aa3, sh_dA, bi * 16, bj * 16, gid, tig);
                                pack_a_trans_from_bf16_64(aq0, aq1, aq2, aq3, sh_dMqk, bi * 16, bj * 16, gid, tig);
                                float t0, t1, t2, t3;
                                pack_b_from_bf16_16(bk0, bk1, work_u.mma_in.k_lo_be, bi * 16, 0, gid, tig);
                                pack_b_from_bf16_16(bq0, bq1, work_u.mma_in.q_lo, bi * 16, 0, gid, tig);
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdm0 -= t0 * f0; cdm1 -= t1 * f1; cdm2 -= t2 * f2; cdm3 -= t3 * f3;
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdq0 += t0 * f0; cdq1 += t1 * f1; cdq2 += t2 * f2; cdq3 += t3 * f3;
                                pack_b_from_bf16_16(bk0, bk1, work_u.mma_in.k_lo_be, bi * 16, 8, gid, tig);
                                pack_b_from_bf16_16(bq0, bq1, work_u.mma_in.q_lo, bi * 16, 8, gid, tig);
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdm4 -= t0 * f4; cdm5 -= t1 * f5; cdm6 -= t2 * f6; cdm7 -= t3 * f7;
                                mma_m16n8k16_bf16(t0, t1, t2, t3, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdq4 += t0 * f4; cdq5 += t1 * f5; cdq6 += t2 * f6; cdq7 += t3 * f7;
                            }
                        }
                    }
                    const int wr0 = bj * 16 + gid, wr1 = wr0 + 8;
                    *reinterpret_cast<unsigned int*>(&sh_col_da[wr0][d0]) = f32x2_to_bf16x2(cdm0, cdm1);
                    *reinterpret_cast<unsigned int*>(&sh_col_da[wr1][d0]) = f32x2_to_bf16x2(cdm2, cdm3);
                    *reinterpret_cast<unsigned int*>(&sh_col_da[wr0][d1]) = f32x2_to_bf16x2(cdm4, cdm5);
                    *reinterpret_cast<unsigned int*>(&sh_col_da[wr1][d1]) = f32x2_to_bf16x2(cdm6, cdm7);
                    *reinterpret_cast<unsigned int*>(&sh_col_dq[wr0][d0]) = f32x2_to_bf16x2(cdq0, cdq1);
                    *reinterpret_cast<unsigned int*>(&sh_col_dq[wr1][d0]) = f32x2_to_bf16x2(cdq2, cdq3);
                    *reinterpret_cast<unsigned int*>(&sh_col_dq[wr0][d1]) = f32x2_to_bf16x2(cdq4, cdq5);
                    *reinterpret_cast<unsigned int*>(&sh_col_dq[wr1][d1]) = f32x2_to_bf16x2(cdq6, cdq7);
                }
            }
        }
        __syncthreads();
        // MMA 已用完 sh_elo/sh_ehi，复写精确 FP32 sh_alpha（零额外 SMEM、零内层 expf）
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                sh_alpha[tau][d_loc] = (sh_r[tau] != 0) ? 0.0f : expf(my_la[s]);
            }
        }
        __syncthreads();

        // 计算 dq, dk, dg（MMA 非对角结果 + 对角 16x16 块 sh_alpha 递推 + reset 回退）
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            const bool active_t = (tau < L);
            float dbe_m_d = 0.0f;
            float dq_intra = 0.0f, dk_row_m = 0.0f, dk_col_m = 0.0f, dk_col_qk = 0.0f;
            float g_tau = 0.0f, k_tau = 0.0f, q_tau = 0.0f, be_tau = 0.0f;
            int seg_t = 0;

            if (active_t) {
                g_tau = sh_g[tau][d_loc];
                k_tau = sh_k[tau][d_loc];
                q_tau = sh_q[tau][d_loc];
                be_tau = sh_be[tau];
                seg_t = sh_seg[tau];
                const int my_blk = tau >> 4;

                if (my_blk > 0) {
                    dq_intra += bf16_to_f32(sh_row_dq[tau - 16][d_loc]);
                    const float da_r = bf16_to_f32(sh_row_da[tau - 16][d_loc]);
                    dk_row_m += be_tau * da_r;
                    dbe_m_d += k_tau * da_r;
                }
                if (my_blk < 3) {
                    dk_col_m += bf16_to_f32(sh_col_da[tau][d_loc]);
                    dk_col_qk += bf16_to_f32(sh_col_dq[tau][d_loc]);
                }

                // 仅对跨段或非单调块走标量精确 expf 回退（正常块完全跳过）
                for (int bj = 0; bj < my_blk; ++bj) {
                    if (sh_blk_same[my_blk][bj] == 0 || all_mono == 0) {
                        const int j0 = bj * 16;
                        for (int j = j0; j < j0 + 16; ++j) {
                            if (sh_seg[j] == seg_t) {
                                const float ek = expf(g_tau - sh_g[j][d_loc]) * sh_k[j][d_loc];
                                const float dA_ij = -bf16_to_f32(sh_dA[tau][j]);
                                dq_intra += bf16_to_f32(sh_dMqk[tau][j]) * ek;
                                dk_row_m += (be_tau * dA_ij) * ek;
                                dbe_m_d += dA_ij * k_tau * ek;
                            }
                        }
                    }
                }
                for (int bi = my_blk + 1; bi < n_blks; ++bi) {
                    if (sh_blk_same[bi][my_blk] == 0 || all_mono == 0) {
                        const int m0 = bi * 16;
                        const int m1 = min(L, m0 + 16);
                        for (int m = m0; m < m1; ++m) {
                            if (sh_seg[m] == seg_t) {
                                const float e = expf(sh_g[m][d_loc] - g_tau);
                                const float dA_mj = -bf16_to_f32(sh_dA[m][tau]);
                                dk_col_m += (sh_be[m] * dA_mj) * e * sh_k[m][d_loc];
                                dk_col_qk += bf16_to_f32(sh_dMqk[m][tau]) * e * sh_q[m][d_loc];
                            }
                        }
                    }
                }

                // 对角 16x16 块（精确 FP32 sh_alpha 递推，零内层 expf）
                const int d_j0 = my_blk * 16;
                {
                    float e_row = (sh_r[tau] != 0) ? 0.0f : sh_alpha[tau][d_loc];
                    for (int j = tau - 1; j >= d_j0; --j) {
                        if (e_row == 0.0f) break;
                        const float ek = e_row * sh_k[j][d_loc];
                        const float dA_ij = -bf16_to_f32(sh_dA[tau][j]);
                        dq_intra += bf16_to_f32(sh_dMqk[tau][j]) * ek;
                        dk_row_m += (be_tau * dA_ij) * ek;
                        dbe_m_d += dA_ij * k_tau * ek;
                        if (sh_r[j] != 0) break;
                        e_row *= sh_alpha[j][d_loc];
                    }
                }
                const float mqk_diag = bf16_to_f32(sh_dMqk[tau][tau]);
                dq_intra += mqk_diag * k_tau;

                const int d_m1 = min(L, d_j0 + 16);
                {
                    float e_col = 1.0f;
                    for (int m = tau + 1; m < d_m1; ++m) {
                        if (sh_r[m] != 0) break;
                        e_col *= sh_alpha[m][d_loc];
                        if (e_col == 0.0f) break;
                        const float dA_mj = -bf16_to_f32(sh_dA[m][tau]);
                        dk_col_m += (sh_be[m] * dA_mj) * e_col * sh_k[m][d_loc];
                        dk_col_qk += bf16_to_f32(sh_dMqk[m][tau]) * e_col * sh_q[m][d_loc];
                    }
                }
                dk_col_qk += mqk_diag * q_tau;
            }

            dbe_m_d = half_warp_sum_16(dbe_m_d, half_mask);
            if (!active_t) continue;

            if (d_loc == 0) {
                sh_dbe[tau] += dbe_m_d;
            }

            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
            const long long vec_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_glb;

            float dq_tot = dq_intra;
            float dk_tot = dk_row_m + dk_col_m + dk_col_qk;
            float dg_tot = q_tau * dq_intra + k_tau * (dk_row_m - dk_col_m - dk_col_qk);

            if (seg_t == 0) {
                const float e_init = expf(g_tau);
                const float dqi = bf16_to_f32(dQi_buf[vec_off]);
                const float dki = -be_tau * bf16_to_f32(dKi_raw_buf[vec_off]);
                dq_tot += e_init * dqi;
                dk_tot += e_init * dki;
                dg_tot += e_init * (q_tau * dqi + k_tau * dki);
            }
            if (seg_t == s_last) {
                const float e_end = expf(g_last - g_tau);
                const float dke = bf16_to_f32(dKe_buf[vec_off]);
                const float ke_term = e_end * k_tau * dke;
                dk_tot += e_end * dke;
                dg_tot -= ke_term;
                work_u.ke_term[tau][d_loc] = ke_term;
            } else {
                work_u.ke_term[tau][d_loc] = 0.0f;
            }

            dq_out[elem_idx] = f32_to_bf16(dq_tot);
            dk_out[elem_idx] = f32_to_bf16(dk_tot);
            dlog_alpha_out[elem_idx] = dg_tot;
        }
        __syncthreads();

        if (tid < 16 && L > 0) {
            float dg_last_extra = 0.0f;
            if (s_last == 0) {
                const long long r_off = ck_s_base + (long long)d_glb * HEAD_DIM;
                float full_p = 0.0f;
                for (int col = 0; col < HEAD_DIM; ++col) {
                    full_p += bf16_to_f32(S_chunks_buf[r_off + col]) * bf16_to_f32(dS_next_buf[r_off + col]);
                }
                dg_last_extra = gl_exp * full_p;
            }
            for (int tau = 0; tau < L; ++tau) {
                dg_last_extra += work_u.ke_term[tau][tid];
            }
            const int t_last = t0 + L - 1;
            const long long last_idx = (((long long)b * T + t_last) * H + h) * HEAD_DIM + d_glb;
            dlog_alpha_out[last_idx] += dg_last_extra;

            float acc = 0.0f;
            for (int tau = L - 1; tau >= 0; --tau) {
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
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


def _get_bf16_kernels(head_dim: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"kda_plus BF16 NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    key = (head_dim, sm_major, sm_minor)
    cached = _BF16_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DHEAD_DIM={head_dim}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE_BF16, sm_major, sm_minor, flags, tag="kda_plus_bf16")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (kda_plus_bf16/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _BF16_KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (kda_plus_bf16/{name}) 失败：{rc}")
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
    _BF16_KERNEL_CACHE[key] = entry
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

    all_bf16_kernels: dict[str, dict[str, int]] = {}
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
        flags_bf16 = [f"-DHEAD_DIM={dh}", "--use_fast_math"]
        raw_bf16, kind_bf16, _hit_bf16, log_bf16 = _compile_source_offline(
            _CUDA_SOURCE_BF16, maj, min_, flags_bf16, tag="kda_plus_bf16", prefer_cubin=True, use_cache=True,
        )
        if kind_bf16 != "cubin":
            bin_kind = kind_bf16
        if log_bf16:
            logs.append(f"[dh={dh} bf16] {log_bf16}")
        elf_bf16 = _parse_cubin_elf_metrics(raw_bf16) if kind_bf16 == "cubin" else {}
        variants[dh] = {
            "bin_kind": kind,
            "bin_size": len(raw),
            "compile_log": log_text,
            "kernels": elf,
            "bf16_bin_kind": kind_bf16,
            "bf16_bin_size": len(raw_bf16),
            "bf16_compile_log": log_bf16,
            "bf16_kernels": elf_bf16,
        }
        for kname in _KERNEL_NAMES:
            if kname in elf:
                m = elf[kname]
                all_kernels[f"dh{dh}_{kname}"] = m
                max_spill = max(max_spill, int(m.get("local_spill_bytes", 0)))
                max_regs = max(max_regs, int(m.get("regs", 0)))
        for kname in _BF16_KERNEL_NAMES:
            if kname in elf_bf16:
                m = elf_bf16[kname]
                all_bf16_kernels[f"dh{dh}_{kname}"] = m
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
        "expected_bf16_kernels": list(_BF16_KERNEL_NAMES),
        "variants": variants,
        "kernels": all_kernels,
        "bf16_kernels": all_bf16_kernels,
    }


def get_kda_plus_kernel_info(head_dim: int | None = None, arch: Any = None) -> dict[str, Any]:
    """返回 NVRTC KDA+ 内核状态、寄存器占用、SMEM 与局部内存溢出报告。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = _parse_arch(arch) if arch is not None else torch.cuda.get_device_capability()
    dims = (64, 128) if head_dim is None else (int(head_dim),)
    variants: dict[int, dict[str, Any]] = {}
    all_kernels: dict[str, dict[str, int]] = {}
    all_bf16_kernels: dict[str, dict[str, int]] = {}
    max_spill = 0
    max_regs = 0
    bin_kind = "cubin"
    cache_hit = True
    for dh in dims:
        info = _get_kernels(dh, maj, min_)
        info_bf16 = _get_bf16_kernels(dh, maj, min_)
        variants[dh] = {
            "bin_kind": info["bin_kind"],
            "cache_hit": info["cache_hit"],
            "kernels": info["meta"],
            "bf16_bin_kind": info_bf16["bin_kind"],
            "bf16_cache_hit": info_bf16["cache_hit"],
            "bf16_kernels": info_bf16["meta"],
        }
        if info["bin_kind"] != "cubin":
            bin_kind = info["bin_kind"]
        if info_bf16["bin_kind"] != "cubin":
            bin_kind = info_bf16["bin_kind"]
        cache_hit = cache_hit and bool(info["cache_hit"]) and bool(info_bf16["cache_hit"])
        for kname, m in info["meta"].items():
            all_kernels[f"dh{dh}_{kname}"] = m
            max_spill = max(max_spill, int(m["local_spill_bytes"]))
            max_regs = max(max_regs, int(m["regs"]))
        for kname, m in info_bf16["meta"].items():
            all_bf16_kernels[f"dh{dh}_{kname}"] = m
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
        "bf16_kernels": all_bf16_kernels,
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
    detach_final_state: bool = False,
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
        s_out = (S.detach() if detach_final_state else S) if return_final_state else None
        return y_empty, eta_empty, s_out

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

    s_out = (S.detach() if detach_final_state else S) if return_final_state else None
    return y_all.to(dtype=out_dtype), eta_tilde.detach(), s_out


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
        detach_final_state: bool = False,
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


class _KDAPlusChunkWYBF16NVRTC(torch.autograd.Function):
    """原生 BF16 Tensor Core (mma.m16n8k16) + cuBLAS bmm 加速路径。
    save_for_backward 不保存 T_wy（反向重算），S_chunks 与 U_buf 以 BF16 存储显著压低显存。
    """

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
        detach_final_state: bool = False,
    ):
        B, T, H, dh = q.shape
        device = q.device
        bf16 = torch.bfloat16

        q_c = q if (q.dtype == bf16 and q.is_contiguous()) else q.to(dtype=bf16).contiguous()
        k_c = k if (k.dtype == bf16 and k.is_contiguous()) else k.to(dtype=bf16).contiguous()
        v_c = v if (v.dtype == bf16 and v.is_contiguous()) else v.to(dtype=bf16).contiguous()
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

        y_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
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
        N = BH * N_c

        if B > 0 and T > 0 and H > 0:
            maj, min_ = _device_cap(device)
            kern = _get_bf16_kernels(dh, maj, min_)
            funcs = kern["funcs"]
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)

            # 跨前反传持久化缓冲（BF16，且不保存 T_wy）
            S_chunks = torch.empty((N, dh, dh), dtype=bf16, device=device)
            g_last_exp = torch.empty((N, dh), dtype=torch.float32, device=device)

            # 前向临时缓冲（用毕即释放；T_wy 不保存进 save_for_backward）
            M_kk = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
            M_qk = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
            T_wy = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
            R_k = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            R_v = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            K_init = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            Q_init = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            K_end = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)

            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            # 1. kda_plus_fwd_intra_bf16_kernel (4-warp MMA 算 M_kk/M_qk + FP32 求逆 T_wy)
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
            u64[10].value = R_k.data_ptr()
            u64[11].value = R_v.data_ptr()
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
            for i in range(16):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[16 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_intra_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)

            # cuBLAS BF16 bmm: W_wy = T_wy @ R_k, U_buf = T_wy @ R_v (释放 T_wy, R_k, R_v!)
            W_wy = torch.bmm(T_wy, R_k)
            del R_k
            U_buf = torch.bmm(T_wy, R_v)
            del R_v, T_wy

            # 2. kda_plus_fwd_scan_bf16_kernel (4-warp Tensor Core, U_buf 原位覆写)
            n_col_blks = dh // 8
            u64[0].value = W_wy.data_ptr()
            u64[1].value = K_end.data_ptr()
            u64[2].value = g_last_exp.data_ptr()
            u64[3].value = init_ptr
            u64[4].value = S_chunks.data_ptr()
            u64[5].value = U_buf.data_ptr()
            u64[6].value = final_ptr
            i32[0].value = BH
            i32[1].value = T
            i32[2].value = C
            i32[3].value = N_c
            i32[4].value = has_init
            i32[5].value = has_final
            for i in range(7):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[7 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_scan_bf16_kernel"], BH, n_col_blks, 1, 128, 1, 1, stream_ptr, pa)

            # 释放 scan 临时缓冲后再分配 bmm 输出（进一步压低前向峰值显存）
            del W_wy, K_end

            # 3. 原生 BF16 cuBLAS bmm/baddbmm 计算 Y_chk 与 Vhat_chk
            Y_chk = torch.bmm(M_qk, U_buf)
            del M_qk
            Y_chk.baddbmm_(Q_init, S_chunks)
            del Q_init

            Vhat_chk = torch.bmm(M_kk, U_buf)
            del M_kk
            Vhat_chk.baddbmm_(K_init, S_chunks)
            del K_init

            # 4. kda_plus_fwd_out_epilogue_bf16_kernel (写出 y_out 与 detached eta_tilde)
            u64[0].value = v_c.data_ptr()
            u64[1].value = Y_chk.data_ptr()
            u64[2].value = Vhat_chk.data_ptr()
            u64[3].value = y_out.data_ptr()
            u64[4].value = eta_tilde.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = C
            i32[4].value = N_c
            for i in range(5):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[5 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_out_epilogue_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
            del Y_chk, Vhat_chk
        else:
            S_chunks = torch.empty(0, dtype=bf16, device=device)
            U_buf = torch.empty(0, dtype=bf16, device=device)
            g_last_exp = torch.empty(0, dtype=torch.float32, device=device)
            if return_final_state:
                if initial_state is not None:
                    final_state.copy_(initial_state.float())
                else:
                    final_state.zero_()

        ctx.mark_non_differentiable(eta_tilde)
        if detach_final_state or not return_final_state:
            ctx.mark_non_differentiable(final_state)
        ctx.save_for_backward(q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, U_buf, g_last_exp)
        ctx.meta = (
            B, T, H, dh, C, N_c, has_reset, has_init, bool(detach_final_state),
            k.dtype, v.dtype, log_alpha.dtype, beta_e.dtype, beta_w.dtype,
            initial_state.dtype if initial_state is not None else None,
        )
        return y_out, eta_tilde, final_state

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, _grad_eta: torch.Tensor | None, grad_final: torch.Tensor | None):
        q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, U_buf, g_last_exp = ctx.saved_tensors
        (
            B, T, H, dh, C, N_c, has_reset, has_init, detach_final_state,
            dt_k, dt_v, dt_la, dt_be, dt_bw, dt_init,
        ) = ctx.meta
        device = q_c.device
        bf16 = torch.bfloat16

        if B == 0 or T == 0 or H == 0:
            d_init = None
            if has_init:
                if (not detach_final_state) and grad_final is not None and grad_final.numel() > 0:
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
                None,
            )

        dy_c = (
            torch.zeros((B, T, H, dh), dtype=bf16, device=device)
            if grad_y is None
            else (grad_y if (grad_y.dtype == bf16 and grad_y.is_contiguous()) else grad_y.to(dtype=bf16).contiguous())
        )
        has_d_final = 1 if ((not detach_final_state) and grad_final is not None and grad_final.numel() > 0) else 0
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

        C_MAX = 64
        BH = B * H
        N = BH * N_c

        maj, min_ = _device_cap(device)
        kern = _get_bf16_kernels(dh, maj, min_)
        funcs = kern["funcs"]
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        r_ptr = int(r_u8.data_ptr()) if has_reset else 0

        M_qk = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
        T_wy = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
        Q_init = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        K_init = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        K_end = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        dY_chk = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)

        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # Bwd 1: kda_plus_bwd_pre_scan_bf16_kernel (K_init 存放 R_k = be * K_init)
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = la_f.data_ptr()
        u64[3].value = be_f.data_ptr()
        u64[4].value = r_ptr
        u64[5].value = dy_c.data_ptr()
        u64[6].value = M_qk.data_ptr()
        u64[7].value = T_wy.data_ptr()
        u64[8].value = Q_init.data_ptr()
        u64[9].value = K_init.data_ptr()
        u64[10].value = K_end.data_ptr()
        u64[11].value = dY_chk.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        for i in range(12):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[12 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_pre_scan_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
        del dy_c

        # cuBLAS BF16 bmm: W_wy = T_wy @ R_k, dU_y = M_qk^T @ dY_chk, dS_y = Q_init^T @ dY_chk
        W_wy = torch.bmm(T_wy, K_init)
        del K_init
        dU_buf = torch.bmm(M_qk.transpose(-1, -2), dY_chk)
        del M_qk
        dS_y = torch.bmm(Q_init.transpose(-1, -2), dY_chk)
        del Q_init

        # Bwd 2: kda_plus_bwd_scan_bf16_kernel (4-warp Tensor Core, dU_buf 原位覆写)
        dS_next = torch.empty((N, dh, dh), dtype=bf16, device=device)
        n_col_blks = dh // 8
        u64[0].value = W_wy.data_ptr()
        u64[1].value = K_end.data_ptr()
        u64[2].value = g_last_exp.data_ptr()
        u64[3].value = dS_y.data_ptr()
        u64[4].value = df_ptr
        u64[5].value = dS_next.data_ptr()
        u64[6].value = dU_buf.data_ptr()
        u64[7].value = d_init_ptr
        i32[0].value = BH
        i32[1].value = T
        i32[2].value = C
        i32[3].value = N_c
        i32[4].value = has_d_final
        i32[5].value = has_init
        for i in range(8):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[8 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_scan_bf16_kernel"], BH, n_col_blks, 1, 128, 1, 1, stream_ptr, pa)
        del W_wy, K_end, dS_y

        # Bwd 3: 原生 BF16 cuBLAS bmm 预计算全部块内矩阵乘
        dR = torch.bmm(T_wy.transpose(-1, -2), dU_buf)
        del T_wy, dU_buf
        dA_mat = torch.bmm(dR, U_buf.transpose(-1, -2))
        dMqk = torch.bmm(dY_chk, U_buf.transpose(-1, -2))
        dQi = torch.bmm(dY_chk, S_chunks.transpose(-1, -2))
        del dY_chk
        dKi_raw = torch.bmm(dR, S_chunks.transpose(-1, -2))
        dKe = torch.bmm(U_buf, dS_next.transpose(-1, -2))
        if has_d_final:
            # 当调用方传入 FP32 grad_final 时，仅对最后一块 (1/N_c) 用精确 FP32 修正 dKe
            u_last = U_buf[N_c - 1::N_c].float()
            dke_last = torch.bmm(u_last, df_f.view(BH, dh, dh).transpose(-1, -2)).to(bf16)
            dKe[N_c - 1::N_c] = dke_last

        dq_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dk_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dv_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dla_out = torch.empty((B, T, H, dh), dtype=torch.float32, device=device)
        dbe_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        dbw_out = torch.empty((B, T, H), dtype=torch.float32, device=device)

        # Bwd 4: kda_plus_bwd_intra_bf16_kernel
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = la_f.data_ptr()
        u64[4].value = be_f.data_ptr()
        u64[5].value = bw_f.data_ptr()
        u64[6].value = r_ptr
        u64[7].value = S_chunks.data_ptr()
        u64[8].value = dS_next.data_ptr()
        u64[9].value = dR.data_ptr()
        u64[10].value = dA_mat.data_ptr()
        u64[11].value = dMqk.data_ptr()
        u64[12].value = dQi.data_ptr()
        u64[13].value = dKi_raw.data_ptr()
        u64[14].value = dKe.data_ptr()
        u64[15].value = g_last_exp.data_ptr()
        u64[16].value = dq_out.data_ptr()
        u64[17].value = dk_out.data_ptr()
        u64[18].value = dv_out.data_ptr()
        u64[19].value = dla_out.data_ptr()
        u64[20].value = dbe_out.data_ptr()
        u64[21].value = dbw_out.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        for i in range(22):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[22 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_intra_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
        del dS_next, dR, dA_mat, dMqk, dQi, dKi_raw, dKe

        return (
            dq_out,
            dk_out if dt_k == bf16 else dk_out.to(dtype=dt_k),
            dv_out if dt_v == bf16 else dv_out.to(dtype=dt_v),
            dla_out if dt_la == torch.float32 else dla_out.to(dtype=dt_la),
            dbe_out if dt_be == torch.float32 else dbe_out.to(dtype=dt_be),
            dbw_out if dt_bw == torch.float32 else dbw_out.to(dtype=dt_bw),
            None,
            (d_init_f if dt_init == torch.float32 else d_init_f.to(dtype=dt_init)) if has_init else None,
            None,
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
    detach_final_state: bool = False,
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
        if q.dtype == torch.bfloat16 and (detach_final_state or not (return_final_state and torch.is_grad_enabled())):
            y, eta, fin = _KDAPlusChunkWYBF16NVRTC.apply(
                q, k, v, log_alpha, beta_e, beta_w, reset_mask, initial_state,
                int(chunk_size), bool(return_final_state), bool(detach_final_state),
            )
        else:
            # FP32 / FP16，以及需要反传 FP32 grad_final 的 return_final_state=True 路径保持全 FP32 状态精度
            y, eta, fin = _KDAPlusChunkWYNVRTC.apply(
                q, k, v, log_alpha, beta_e, beta_w, reset_mask, initial_state, int(chunk_size), bool(return_final_state)
            )
        if not return_final_state:
            return y, eta, None
        return y, eta, (fin.detach() if detach_final_state else fin)

    return kda_plus_chunk_wy_eager(
        q, k, v, log_alpha, beta_e, beta_w,
        reset_mask=reset_mask,
        initial_state=initial_state,
        chunk_size=chunk_size,
        return_final_state=return_final_state,
        detach_final_state=detach_final_state,
    )


__all__ = [
    "kda_plus_available",
    "get_kda_plus_kernel_info",
    "compile_kda_plus_offline",
    "kda_plus_chunk_wy_eager",
    "kda_plus_chunk_wy_nvrtc",
]
