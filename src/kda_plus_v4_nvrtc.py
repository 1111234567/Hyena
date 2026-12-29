# -*- coding: utf-8 -*-
"""零第三方依赖 NVRTC CUDA C++ Loop-Omni v0.4.0 KDA+（Chunkwise Parallel WY + 掩码因果 DWConv+L2Norm）核模块。

契约 A-v4（Loop-Omni v0.4.0）：
- 导出接口：
  - `kda_plus_v4_available() -> bool`
  - `get_kda_plus_v4_kernel_info(head_dim=None, arch=None) -> dict`
  - `compile_kda_plus_v4_offline(arch=None) -> dict`
  - `kda_plus_chunk_wy_v4_eager(q, k, v, log_alpha, beta_e, beta_w, reset_mask=None, initial_state=None, chunk_size=64, return_final_state=False, detach_final_state=False)`
  - `kda_plus_chunk_wy_v4_nvrtc(q, k, v, log_alpha, beta_e, beta_w, reset_mask=None, initial_state=None, chunk_size=64, return_final_state=False, detach_final_state=False)`
  - `fused_kda_qkv_dwconv_l2norm_v4_eager(qkv_proj, q_conv, k_conv, v_conv, reset_mask, q_zero_mask=None, m_fwd_mask=None, H=8, dh=64, dwconv_state=None, return_final_conv_state=False, *, eps=1e-6)`
  - `fused_kda_qkv_dwconv_l2norm_v4(qkv_proj, q_conv, k_conv, v_conv, reset_mask, q_zero_mask=None, m_fwd_mask=None, H=8, dh=64, dwconv_state=None, return_final_conv_state=False, *, eps=1e-6, force_eager=False)`
- 核心数学升级：
  1. KDA+ WY 块右端直接构造 `rhs = beta_w * v - beta_e * v_init`（彻底根治 `beta_e = beta_w = 0` 探索位写梯度归零 Bug）；
  2. 融合 `k=4` 因果深度卷积 + `m_fwd` 探索位隔离 (`y_t = dwconv(u * m_fwd) + w_self * (u * (1 - m_fwd))`) + 文档边界 `reset_mask` 抽头屏蔽 + `SiLU` + Q/K L2Norm + 流式 `dwconv_state [B, 3*D, 3]`（`T=1` 增量解码严格数值等价）。
- 工程红线：
  - 零第三方依赖（仅 ctypes 加载 nvrtc64_*.dll/libnvrtc.so 与 nvcuda.dll/libcuda.so）；
  - 所有二进制缓冲指针严格使用 `ctypes.c_void_p`；
  - SHA-256 原子磁盘缓存 `.cubin`（回退 `.ptx`），宏体内严禁 `#pragma unroll`，全核 `local_spill_bytes == 0`。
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
_DWCONV_KERNEL_CACHE: dict[tuple[int, int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "f32", "ptrs_arr", "u64_addr", "i32_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(28)]
        self.i32 = [ctypes.c_int32(0) for _ in range(16)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 48)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]
        self.f32_addr = [ctypes.addressof(x) for x in self.f32]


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
    tag: str = "kda_plus_v4",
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


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str], *, tag: str = "kda_plus_v4") -> tuple[bytes, str, bool]:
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
            sh_q[tau][d_loc] = sh_bw[tau] * v_val; // v0.4.0 direct beta_w * v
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
                (void)be;
                (void)inv_be;
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_base + d_loc;
                const float v_val = load_elem(v_in, elem_idx, dtype_code);
                store_elem(dv_out, elem_idx, bw * dr, dtype_code);
                dot_v = v_val * dr;
            }
            dot_v = half_warp_sum_16(dot_v, half_mask);
            if (tau < L && d_loc == 0) {
                sh_dbw[tau] += dot_v;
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

        // v0.4.0 direct rhs = bw*v - be*v_init: no <dR, v_prime> term in dBeta_e
        const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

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
    "kda_plus_fwd_out_bf16_kernel",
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

static __device__ __forceinline__ void ldmatrix_x2(
    unsigned int &r0, unsigned int &r1,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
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

static __device__ __forceinline__ int swz_64_off(int r, int c) {
    return (r * 64) + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}

static __device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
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

// 在 SMEM 中原位反演 unit lower triangular 矩阵：
//   入参 sh_T[i][j] (j < i) 存放严格下三角 M_kk[i][j]；
//   将 A[i][j] = be[i] * M_kk[i][j] 打包入严格上三角 sh_T[j][i]（省去整张 16.6 KiB sh_A!）；
//   返回 sh_T[i][j] (j <= i) 为精确 FP32 的 T_wy = (I + A)^(-1)。
static __device__ __forceinline__ void invert_unit_lower_64_inplace_fp32(
    float sh_T[64][65],
    const float sh_be[64],
    const int sh_seg[64],
    float* sh_tmp,
    int L,
    int tid
) {
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        if (j < i) {
            const float a = (i < L && sh_seg[i] == sh_seg[j]) ? (sh_be[i] * sh_T[i][j]) : 0.0f;
            sh_T[j][i] = a;
            sh_T[i][j] = 0.0f;
        } else if (j == i) {
            sh_T[i][i] = 1.0f;
        }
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
                    acc -= sh_T[m][i] * sh_T[m][j];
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
                    sum += sh_T[col0 + m][i] * sh_T[col0 + m][col0 + c];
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

// ---------------------------------------------------------------------------
// Kernel BF16-1: 融合前向块内准备 + 片上 Tensor Core WY 求解
//   - 仅算 M_kk（无需 q_in / M_qk / Q_init / K_init!），上三角打包 sh_A 省 16.6 KiB SMEM
//   - 对角 16x16 块走 zero-expf alpha 递推（reset/non-mono 精确回退）
//   - 原位 FP32 求逆 T_wy 后直接在 SMEM 上用 ldmatrix + mma.m16n8k16 计算:
//       W_wy = T_wy @ R_k,   U_loc = T_wy @ R_v
//   - 彻底消除 M_kk, M_qk, T_wy, R_k, R_v, K_init, Q_init 共 7 张 HBM 缓冲与 2 次 cuBLAS bmm
// ---------------------------------------------------------------------------
#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 4) void kda_plus_fwd_intra_bf16_kernel(
#else
extern "C" __global__ __launch_bounds__(128, 2) void kda_plus_fwd_intra_bf16_kernel(
#endif
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    unsigned short* __restrict__ W_wy_buf,      // [BH, N_c, 64, D] BF16 (out)
    unsigned short* __restrict__ U_buf,         // [BH, N_c, 64, D] BF16 (out: U_loc)
    unsigned short* __restrict__ K_end_buf,     // [BH, N_c, 64, D] BF16 (out)
    float* __restrict__ g_last_exp_buf,         // [BH, N_c, D]     FP32 (out)
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ float sh_m1[64][65];
    __shared__ __align__(16) unsigned short sh_Rk[64 * 64];
    __shared__ __align__(16) unsigned short sh_Rv[64 * 64];
    __shared__ union {
        struct {
            float sh_g[64][17];
            unsigned short sh_k[64][16];
            struct {
                unsigned short sh_elo[64][16];
                unsigned short sh_k_hi[64][16];
            } off;
            float sh_g_start[4][16];
            float sh_g_end[4][16];
            float sh_dec[6][16];
        } p1;
        struct {
            float sh_tmp[1024];
        } inv;
        struct {
            unsigned short sh_T_bf16[64 * 64];
        } gemm;
    } smem_u;
    float (*const sh_g)[17] = smem_u.p1.sh_g;
    unsigned short (*const sh_k)[16] = smem_u.p1.sh_k;
    unsigned short (*const sh_elo)[16] = smem_u.p1.off.sh_elo;
    unsigned short (*const sh_k_hi)[16] = smem_u.p1.off.sh_k_hi;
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
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;

    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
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
    const int d_loc = tid & 15;
    const int tau0 = tid >> 4;

    // 1. 按 16 维分片流式加载 k/v/log_alpha，计算 M_kk（严格下三角），写 K_end / g_last_exp，缓存前 64 列 R_k / R_v
#if HEAD_DIM == 128
    #pragma unroll 1
#endif
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_glb = d_base + d_loc;
#if HEAD_DIM == 64
        #pragma unroll
#else
        #pragma unroll 2
#endif
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                const int t = t0 + tau;
                const long long bth = ((long long)b * T + t) * H + h;
                const long long idx_elem = bth * HEAD_DIM + d_glb;
                sh_g[tau][d_loc] = log_alpha[idx_elem];
                sh_k[tau][d_loc] = k_in[idx_elem];
                if (d_base < 64) {
                    const float be = sh_be[tau];
                    const float bw = beta_w[bth];
                    const float rv = bw * bf16_to_f32(v_in[idx_elem]);
                    sh_Rv[swz_64_off(tau, d_glb)] = f32_to_bf16(rv);
                }
            } else {
                sh_k[tau][d_loc] = (unsigned short)0;
                if (d_base < 64) {
                    sh_Rv[swz_64_off(tau, d_glb)] = (unsigned short)0;
                }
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

        const float g_last = (L > 0) ? sh_g[L - 1][d_loc] : 0.0f;
#if HEAD_DIM == 64
        #pragma unroll
#else
        #pragma unroll 2
#endif
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            const long long out_off = chunk_vec_base + (long long)tau * HEAD_DIM + d_glb;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const float k_val = bf16_to_f32(sh_k[tau][d_loc]);
                const int seg_t = sh_seg[tau];
                const float e_end = (seg_t == s_last) ? expf(g_last - g_tau) : 0.0f;
                K_end_buf[out_off] = f32_to_bf16(e_end * k_val);
                if (d_base < 64) {
                    const float e_init = (seg_t == 0) ? expf(g_tau) : 0.0f;
                    sh_Rk[swz_64_off(tau, d_glb)] = f32_to_bf16(sh_be[tau] * e_init * k_val);
                }
                const int bi = tau >> 4;
                const float elo = expf(g_tau - sh_g_start[bi][d_loc]);
                const float ehi = expf(sh_g_end[bi][d_loc] - g_tau);
                sh_elo[tau][d_loc] = f32_to_bf16(elo);
                sh_k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
            } else {
                K_end_buf[out_off] = (unsigned short)0;
                if (d_base < 64) {
                    sh_Rk[swz_64_off(tau, d_glb)] = (unsigned short)0;
                }
                sh_elo[tau][d_loc] = (unsigned short)0;
                sh_k_hi[tau][d_loc] = (unsigned short)0;
            }
        }
        __syncthreads();

        // 1a. 非对角 16x16 块（bi > bj）：4-warp Tensor Core mma.m16n8k16（仅算 M_kk！）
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
                const float dec0 = sh_dec[p][d0], dec1 = sh_dec[p][d0 + 1];
                const float dec2 = sh_dec[p][d1], dec3 = sh_dec[p][d1 + 1];
                const unsigned int ak0 = f32x2_to_bf16x2(
                    bf16_to_f32(sh_k[r0][d0]) * bf16_to_f32(sh_elo[r0][d0]) * dec0,
                    bf16_to_f32(sh_k[r0][d0 + 1]) * bf16_to_f32(sh_elo[r0][d0 + 1]) * dec1);
                const unsigned int ak1 = f32x2_to_bf16x2(
                    bf16_to_f32(sh_k[r1][d0]) * bf16_to_f32(sh_elo[r1][d0]) * dec0,
                    bf16_to_f32(sh_k[r1][d0 + 1]) * bf16_to_f32(sh_elo[r1][d0 + 1]) * dec1);
                const unsigned int ak2 = f32x2_to_bf16x2(
                    bf16_to_f32(sh_k[r0][d1]) * bf16_to_f32(sh_elo[r0][d1]) * dec2,
                    bf16_to_f32(sh_k[r0][d1 + 1]) * bf16_to_f32(sh_elo[r0][d1 + 1]) * dec3);
                const unsigned int ak3 = f32x2_to_bf16x2(
                    bf16_to_f32(sh_k[r1][d1]) * bf16_to_f32(sh_elo[r1][d1]) * dec2,
                    bf16_to_f32(sh_k[r1][d1 + 1]) * bf16_to_f32(sh_elo[r1][d1 + 1]) * dec3);
                #pragma unroll
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const int col = j_base + n_half * 8 + gid;
                    const unsigned int b0 = ((unsigned int)sh_k_hi[col][d0 + 1] << 16) | (unsigned int)sh_k_hi[col][d0];
                    const unsigned int b1 = ((unsigned int)sh_k_hi[col][d1 + 1] << 16) | (unsigned int)sh_k_hi[col][d1];
                    float ck0, ck1, ck2, ck3;
                    mma_m16n8k16_bf16(ck0, ck1, ck2, ck3, ak0, ak1, ak2, ak3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                    const int c0 = j_base + n_half * 8 + d0;
                    if (r0 < L) {
                        sh_m1[r0][c0] += ck0;
                        sh_m1[r0][c0 + 1] += ck1;
                    }
                    if (r1 < L) {
                        sh_m1[r1][c0] += ck2;
                        sh_m1[r1][c0 + 1] += ck3;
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
                            #pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                const float e = expf(fminf(sh_g[i][d] - sh_g[j][d], 0.0f));
                                s_kk += bf16_to_f32(sh_k[i][d]) * e * bf16_to_f32(sh_k[j][d]);
                            }
                            sh_m1[i][j] += s_kk;
                        }
                    }
                }
            }
        }
        __syncthreads();

        // 1b. 对角 16x16 严格下三角块：mono 时走 8x8 split (4x MMA 矩形 + 224 对并行三角，0 shfl!)
        if (all_mono != 0) {
            {
                const int b0 = wid * 16;
                const int mid = b0 + 7;
                if (b0 + 8 < L) {
                    const int i_base = b0 + 8;
                    if (sh_seg[b0] == sh_seg[min(L - 1, b0 + 15)]) {
                        const int r0 = i_base + gid;
                        const int rl = min(L - 1, r0);
                        const int d0 = tig << 1;
                        const int d1 = d0 + 8;
                        const float gm0 = sh_g[mid][d0], gm1 = sh_g[mid][d0 + 1];
                        const float gm2 = sh_g[mid][d1], gm3 = sh_g[mid][d1 + 1];
                        const unsigned int ak0 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[rl][d0]) * expf(sh_g[rl][d0] - gm0),
                            bf16_to_f32(sh_k[rl][d0 + 1]) * expf(sh_g[rl][d0 + 1] - gm1));
                        const unsigned int ak2 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[rl][d1]) * expf(sh_g[rl][d1] - gm2),
                            bf16_to_f32(sh_k[rl][d1 + 1]) * expf(sh_g[rl][d1 + 1] - gm3));
                        const int col = b0 + gid;
                        const unsigned int b_0 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[col][d0]) * expf(gm0 - sh_g[col][d0]),
                            bf16_to_f32(sh_k[col][d0 + 1]) * expf(gm1 - sh_g[col][d0 + 1]));
                        const unsigned int b_1 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[col][d1]) * expf(gm2 - sh_g[col][d1]),
                            bf16_to_f32(sh_k[col][d1 + 1]) * expf(gm3 - sh_g[col][d1 + 1]));
                        float ck0, ck1, ck2, ck3;
                        mma_m16n8k16_bf16(ck0, ck1, ck2, ck3, ak0, 0u, ak2, 0u, b_0, b_1, 0.0f, 0.0f, 0.0f, 0.0f);
                        if (r0 < L) {
                            sh_m1[r0][b0 + d0] += ck0;
                            sh_m1[r0][b0 + d0 + 1] += ck1;
                        }
                    } else {
                        for (int idx = lane; idx < 64; idx += 32) {
                            const int i = i_base + (idx >> 3);
                            const int j = b0 + (idx & 7);
                            if (i < L && sh_seg[i] == sh_seg[j]) {
                                float s_kk = 0.0f;
                                #pragma unroll
                                for (int d = 0; d < 16; ++d) {
                                    s_kk += bf16_to_f32(sh_k[i][d]) * expf(sh_g[i][d] - sh_g[j][d]) * bf16_to_f32(sh_k[j][d]);
                                }
                                sh_m1[i][j] += s_kk;
                            }
                        }
                    }
                }
            }
            for (int idx = tid; idx < 224; idx += 128) {
                const int blk8 = idx / 28;
                const int rem = idx - blk8 * 28;
                const int u = rem / 7;
                const int v = rem - u * 7;
                const int ri = (v < u) ? u : (7 - u);
                const int cj = (v < u) ? v : (v - u);
                const int i = blk8 * 8 + ri;
                const int j = blk8 * 8 + cj;
                if (i < L && sh_seg[i] == sh_seg[j]) {
                    float s_kk = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        s_kk += bf16_to_f32(sh_k[i][d]) * expf(sh_g[i][d] - sh_g[j][d]) * bf16_to_f32(sh_k[j][d]);
                    }
                    sh_m1[i][j] += s_kk;
                }
            }
        } else {
            // 非单调回退（严格匹配 eager clamp(max=0.0)）
            for (int idx = tid; idx < 480; idx += 128) {
                const int blk = idx / 120;
                const int rem = idx - blk * 120;
                const int u = rem / 15;
                const int v = rem - u * 15;
                const int ri = (v < u) ? u : (15 - u);
                const int cj = (v < u) ? v : (v - u);
                const int i = blk * 16 + ri;
                const int j = blk * 16 + cj;
                if (i < L && sh_seg[i] == sh_seg[j]) {
                    float s_kk = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        const float e = expf(fminf(sh_g[i][d] - sh_g[j][d], 0.0f));
                        s_kk += bf16_to_f32(sh_k[i][d]) * e * bf16_to_f32(sh_k[j][d]);
                    }
                    sh_m1[i][j] += s_kk;
                }
            }
        }
        __syncthreads();
    }

    // 2. 上三角打包 sh_A + 原位 FP32 求逆 T_wy = (I + A)^(-1)
    invert_unit_lower_64_inplace_fp32(sh_m1, sh_be, sh_seg, smem_u.inv.sh_tmp, L, tid);

    // 3. 将 T_wy 严格下三角 + 单位对角转存 16B-XOR swizzled BF16 sh_T_bf16
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        smem_u.gemm.sh_T_bf16[swz_64_off(i, j)] = (j <= i) ? f32_to_bf16(sh_m1[i][j]) : (unsigned short)0;
    }
    __syncthreads();

    // 4. 片上 Tensor Core 计算 W_wy = T_wy @ R_k 与 U_loc = T_wy @ R_v（每 warp 负责 16 列，k_tile <= m_tile）
#if HEAD_DIM == 128
    #pragma unroll 1
#endif
    for (int col_half = 0; col_half < (HEAD_DIM / 64); ++col_half) {
#if HEAD_DIM == 128
        if (col_half == 1) {
            // dh=128 第二半 64 列：用 sh_m1 低 64*17? 直接借用 sh_m1 (此时 sh_T 已转存 sh_T_bf16!) 重算 R_k / R_v
            __syncthreads();
            #pragma unroll 1
            for (int d_base = 64; d_base < 128; d_base += 16) {
                const int d_loc64 = d_base - 64 + d_loc;
                const int d_glb = d_base + d_loc;
                #pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int tau = s * 8 + tau0;
                    if (tau < L) {
                        const int t = t0 + tau;
                        const long long bth = ((long long)b * T + t) * H + h;
                        const long long idx_elem = bth * HEAD_DIM + d_glb;
                        sh_m1[tau][d_loc] = log_alpha[idx_elem];
                        const float be = sh_be[tau];
                        const float bw = beta_w[bth];
                        sh_Rv[swz_64_off(tau, d_loc64)] = f32_to_bf16(bw * bf16_to_f32(v_in[idx_elem]));
                        sh_Rk[swz_64_off(tau, d_loc64)] = k_in[idx_elem];
                    } else {
                        sh_Rv[swz_64_off(tau, d_loc64)] = (unsigned short)0;
                        sh_Rk[swz_64_off(tau, d_loc64)] = (unsigned short)0;
                    }
                }
                __syncthreads();
                if (tid < 16) {
                    float g_acc = 0.0f;
                    for (int tau = 0; tau < L; ++tau) {
                        g_acc = (sh_r[tau] != 0) ? 0.0f : (g_acc + sh_m1[tau][tid]);
                        sh_m1[tau][tid] = g_acc;
                    }
                }
                __syncthreads();
                #pragma unroll 1
                for (int s = 0; s < 8; ++s) {
                    const int tau = s * 8 + tau0;
                    if (tau < L) {
                        const float kv = bf16_to_f32(sh_Rk[swz_64_off(tau, d_loc64)]);
                        const float e_init = (sh_seg[tau] == 0) ? expf(sh_m1[tau][d_loc]) : 0.0f;
                        sh_Rk[swz_64_off(tau, d_loc64)] = f32_to_bf16(sh_be[tau] * e_init * kv);
                    }
                }
                __syncthreads();
            }
        }
#endif
        const int col_w = wid * 16;
        const int c0 = col_half * 64 + col_w + tig * 2;
        const int c1 = c0 + 8;
#if HEAD_DIM == 64
        #pragma unroll
        for (int m_tile = 0; m_tile < 4; ++m_tile) {
            const int r_tile0 = m_tile * 16;
            float wk0 = 0.0f, wk1 = 0.0f, wk2 = 0.0f, wk3 = 0.0f;
            float wk4 = 0.0f, wk5 = 0.0f, wk6 = 0.0f, wk7 = 0.0f;
            float uv0 = 0.0f, uv1 = 0.0f, uv2 = 0.0f, uv3 = 0.0f;
            float uv4 = 0.0f, uv5 = 0.0f, uv6 = 0.0f, uv7 = 0.0f;
            for (int k_tile = 0; k_tile <= m_tile; ++k_tile) {
                const int k_tile0 = k_tile * 16;
                unsigned int a0, a1, a2, a3, bk0, bk1, bv0, bv1;
                const int rr = r_tile0 + (sub & 1) * 8 + rin;
                const int cc = k_tile0 + (sub >> 1) * 8;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32(smem_u.gemm.sh_T_bf16 + swz_64_off(rr, cc)));
                ldmatrix_x2_trans(bk0, bk1, smem_u32(sh_Rk + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                ldmatrix_x2_trans(bv0, bv1, smem_u32(sh_Rv + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                mma_m16n8k16_bf16(wk0, wk1, wk2, wk3, a0, a1, a2, a3, bk0, bk1, wk0, wk1, wk2, wk3);
                mma_m16n8k16_bf16(uv0, uv1, uv2, uv3, a0, a1, a2, a3, bv0, bv1, uv0, uv1, uv2, uv3);
                ldmatrix_x2_trans(bk0, bk1, smem_u32(sh_Rk + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                ldmatrix_x2_trans(bv0, bv1, smem_u32(sh_Rv + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                mma_m16n8k16_bf16(wk4, wk5, wk6, wk7, a0, a1, a2, a3, bk0, bk1, wk4, wk5, wk6, wk7);
                mma_m16n8k16_bf16(uv4, uv5, uv6, uv7, a0, a1, a2, a3, bv0, bv1, uv4, uv5, uv6, uv7);
            }
            const int rh = r_tile0 + gid;
            const int rl = rh + 8;
            if (rh < L) {
                const long long row_off = chunk_vec_base + (long long)rh * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = f32x2_to_bf16x2(wk0, wk1);
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = f32x2_to_bf16x2(wk4, wk5);
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c0]) = f32x2_to_bf16x2(uv0, uv1);
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c1]) = f32x2_to_bf16x2(uv4, uv5);
            } else {
                const long long row_off = chunk_vec_base + (long long)rh * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = 0u;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = 0u;
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c0]) = 0u;
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c1]) = 0u;
            }
            if (rl < L) {
                const long long row_off = chunk_vec_base + (long long)rl * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = f32x2_to_bf16x2(wk2, wk3);
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = f32x2_to_bf16x2(wk6, wk7);
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c0]) = f32x2_to_bf16x2(uv2, uv3);
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c1]) = f32x2_to_bf16x2(uv6, uv7);
            } else {
                const long long row_off = chunk_vec_base + (long long)rl * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = 0u;
                *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = 0u;
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c0]) = 0u;
                *reinterpret_cast<unsigned int*>(&U_buf[row_off + c1]) = 0u;
            }
        }
#else
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            unsigned short* const sh_R = (pass == 0) ? sh_Rk : sh_Rv;
            unsigned short* const out_buf = (pass == 0) ? W_wy_buf : U_buf;
            #pragma unroll 1
            for (int m_tile = 0; m_tile < 4; ++m_tile) {
                const int r_tile0 = m_tile * 16;
                float a_0 = 0.0f, a_1 = 0.0f, a_2 = 0.0f, a_3 = 0.0f;
                float a_4 = 0.0f, a_5 = 0.0f, a_6 = 0.0f, a_7 = 0.0f;
                #pragma unroll 1
                for (int k_tile = 0; k_tile <= m_tile; ++k_tile) {
                    const int k_tile0 = k_tile * 16;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    const int rr = r_tile0 + (sub & 1) * 8 + rin;
                    const int cc = k_tile0 + (sub >> 1) * 8;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(smem_u.gemm.sh_T_bf16 + swz_64_off(rr, cc)));
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_R + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                    mma_m16n8k16_bf16(a_0, a_1, a_2, a_3, a0, a1, a2, a3, b0, b1, a_0, a_1, a_2, a_3);
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_R + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                    mma_m16n8k16_bf16(a_4, a_5, a_6, a_7, a0, a1, a2, a3, b0, b1, a_4, a_5, a_6, a_7);
                }
                const int rh = r_tile0 + gid;
                const int rl = rh + 8;
                const long long row_off_h = chunk_vec_base + (long long)rh * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&out_buf[row_off_h + c0]) = (rh < L) ? f32x2_to_bf16x2(a_0, a_1) : 0u;
                *reinterpret_cast<unsigned int*>(&out_buf[row_off_h + c1]) = (rh < L) ? f32x2_to_bf16x2(a_4, a_5) : 0u;
                const long long row_off_l = chunk_vec_base + (long long)rl * HEAD_DIM;
                *reinterpret_cast<unsigned int*>(&out_buf[row_off_l + c0]) = (rl < L) ? f32x2_to_bf16x2(a_2, a_3) : 0u;
                *reinterpret_cast<unsigned int*>(&out_buf[row_off_l + c1]) = (rl < L) ? f32x2_to_bf16x2(a_6, a_7) : 0u;
            }
        }
#endif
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

    const int col_blk = blockIdx.x;
    const int bh = blockIdx.y;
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

    if (N_c > 0) {
        load_chunk_mat_swz_bf16(sh_W, W_wy_buf + (long long)bh * N_c * C_MAX * HEAD_DIM, min(C, T), tid);
        cp_async_commit();
    }
    for (int c = 0; c < N_c; ++c) {
        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        // 写 S_chunks[c] (BF16) 与 sh_S (BF16)，与 W_wy[c] 预取重叠！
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

        // 等待 W_wy[c]，并异步预取 K_end[c]（与 Phase 1 重叠！）
        cp_async_wait_0();
        __syncthreads();
        if (tid < HEAD_DIM) {
            sh_gl[tid] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + tid];
        }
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

        // sh_W 已读完：立即预取 W_wy[c+1]，与 Reduce + Phase 2 全程重叠！
        if (c + 1 < N_c) {
            load_chunk_mat_swz_bf16(sh_W, W_wy_buf + ((long long)bh * N_c + c + 1) * C_MAX * HEAD_DIM, min(C, T - (c + 1) * C), tid);
            cp_async_commit();
        }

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

        // 等待 K_end[c] 完成（保持 W_wy[c+1] 在途！）
        if (c + 1 < N_c) {
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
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
// Kernel BF16-3: 融合前向输出核（4 子块 16x16 状态递推 H_bi + 片上 TC + 内联 eta_tilde）
//   - 彻底消除 M_kk, M_qk, Q_init, K_init, Y_chk, Vhat_chk 6 张 HBM 缓冲与 4 次 cuBLAS bmm/baddbmm
//   - 对 4 个 16-token 子块维护 H_bi ∈ R^{D×D}（4 warp 各持 16 列，零跨 warp 归约！）：
//       H <- dec_in * H
//       Y_bi = Q_lo @ H + M_qk_diag @ U_bi
//       Vhat_bi = K_lo @ H + M_kk_diag @ U_bi
//       H <- dec_blk * H + K_hi^T @ U_bi
//   - grid = (BH * N_c,), block = 128
// ---------------------------------------------------------------------------
#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 4) void kda_plus_fwd_out_bf16_kernel(
#else
extern "C" __global__ __launch_bounds__(128) void kda_plus_fwd_out_bf16_kernel(
#endif
    const unsigned short* __restrict__ q_in,        // [B, T, H, D]     BF16
    const unsigned short* __restrict__ k_in,        // [B, T, H, D]     BF16
    const unsigned short* __restrict__ v_in,        // [B, T, H, D]     BF16
    const float* __restrict__ log_alpha,            // [B, T, H, D]     FP32
    const unsigned char* __restrict__ reset_mask,   // [B, T]           U8 (opt)
    const unsigned short* __restrict__ S_chunks_buf,// [BH, N_c, D, D]  BF16
    const unsigned short* __restrict__ U_buf,       // [BH, N_c, 64, D] BF16
    unsigned short* __restrict__ y_out,             // [B, T, H, D]     BF16
    float* __restrict__ eta_tilde_out,              // [B, T, H]        FP32
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ __align__(16) unsigned short sh_H[HEAD_DIM * 64];
    __shared__ __align__(16) unsigned short sh_U[16 * 64];
    __shared__ __align__(16) unsigned short sh_Q[16 * 64];
    __shared__ __align__(16) unsigned short sh_K[16 * 64];
    __shared__ __align__(16) unsigned short sh_Khi[16 * 64];
    __shared__ float sh_g[16][64];
    __shared__ __align__(16) unsigned short sh_Mkk[16][16];
    __shared__ __align__(16) unsigned short sh_Mqk[16][16];
    __shared__ float sh_red[4][16][3];
#if HEAD_DIM == 128
    __shared__ float sh_Mkk_f[16][16];
    __shared__ float sh_Mqk_f[16][16];
    __shared__ float sh_norms[64][3];
    __shared__ __align__(16) unsigned short sh_Mkk_cache[4][16][16];
    __shared__ __align__(16) unsigned short sh_Mqk_cache[4][16][16];
#endif
    __shared__ float sh_dec_in[64];
    __shared__ float sh_dec_blk[64];
    __shared__ int sh_seg[64];
    __shared__ int sh_r[64];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;
    const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    const int bh = blockIdx.x / N_c;
    const int c = blockIdx.x - bh * N_c;
    const int b = bh / H;
    const int h = bh - b * H;
    (void)B;

    const int t0 = c * C;
    const int L = min(C, T - t0);
    const long long chunk_vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;
    const long long ck_s_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;

    if (tid < 64) {
        if (tid < L) {
            const int t = t0 + tid;
            sh_r[tid] = (has_reset && reset_mask[(long long)b * T + t] != 0) ? 1 : 0;
        } else {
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
    }
    __syncthreads();

    // 删除冗余的 log_alpha 全局预扫描：改为在 d_half 加载时顺便检测（零额外 HBM 读！）
    int saw_pos_la = 0;
    const int n_blks = (L + 15) >> 4;
    const int col_w = wid * 16;
    const int d_loc = tid & 15;
    const int tau_loc = tid >> 4; // 0..7

    for (int col_half = 0; col_half < (HEAD_DIM / 64); ++col_half) {
        const int col_off = col_half * 64;
        // 1. 初始化 H_0 = S_chunks[c][:, col_off:col_off+64]
#if HEAD_DIM == 64
        float h0[4], h1[4], h2[4], h3[4], h4[4], h5[4], h6[4], h7[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int rh = u * 16 + gid;
            const int rl = rh + 8;
            const int c0 = col_w + tig * 2;
            const int c1 = c0 + 8;
            const unsigned int s0h = *reinterpret_cast<const unsigned int*>(&S_chunks_buf[ck_s_base + (long long)rh * 64 + c0]);
            const unsigned int s0l = *reinterpret_cast<const unsigned int*>(&S_chunks_buf[ck_s_base + (long long)rl * 64 + c0]);
            const unsigned int s1h = *reinterpret_cast<const unsigned int*>(&S_chunks_buf[ck_s_base + (long long)rh * 64 + c1]);
            const unsigned int s1l = *reinterpret_cast<const unsigned int*>(&S_chunks_buf[ck_s_base + (long long)rl * 64 + c1]);
            h0[u] = bf16_to_f32((unsigned short)(s0h & 0xffffu));
            h1[u] = bf16_to_f32((unsigned short)(s0h >> 16));
            h2[u] = bf16_to_f32((unsigned short)(s0l & 0xffffu));
            h3[u] = bf16_to_f32((unsigned short)(s0l >> 16));
            h4[u] = bf16_to_f32((unsigned short)(s1h & 0xffffu));
            h5[u] = bf16_to_f32((unsigned short)(s1h >> 16));
            h6[u] = bf16_to_f32((unsigned short)(s1l & 0xffffu));
            h7[u] = bf16_to_f32((unsigned short)(s1l >> 16));
        }
#else
        // dh=128: 将 H 驻留 16B-XOR swizzled sh_H[128*64] BF16，彻底避免 64 regs/thread 溢出！
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            cp_async_ca_16(
                smem_u32(sh_H + swz_64_off(r, c8)),
                (const void*)(S_chunks_buf + ck_s_base + (long long)r * 128 + col_off + c8),
                16
            );
        }
        cp_async_commit();
        cp_async_wait_0();
        __syncthreads();
#endif

        for (int bi = 0; bi < n_blks; ++bi) {
            const int s0 = bi * 16;
            const int len_bi = min(16, L - s0);
            const int s1 = s0 + len_bi - 1;
            const int seg_s0 = sh_seg[s0];
            const int seg_s1 = sh_seg[s1];
            const bool need_diag = (col_half == 0);

            // 异步预取 U_bi[16, 64]（与下方 prefix sum + Q_lo/K_lo @ H 完全重叠！）
            {
                const int r = tid >> 3;
                const int c8 = (tid & 7) << 3;
                const void* gptr = (r < len_bi)
                    ? (const void*)(U_buf + chunk_vec_base + (long long)(s0 + r) * HEAD_DIM + col_off + c8)
                    : (const void*)U_buf;
                cp_async_ca_16(smem_u32(sh_U + swz_64_off(r, c8)), gptr, (r < len_bi) ? 16 : 0);
                cp_async_commit();
            }

            if (need_diag) {
                for (int idx = tid; idx < 256; idx += 128) {
#if HEAD_DIM == 64
                    sh_Mkk[idx >> 4][idx & 15] = (unsigned short)0;
                    sh_Mqk[idx >> 4][idx & 15] = (unsigned short)0;
#else
                    sh_Mkk_f[idx >> 4][idx & 15] = 0.0f;
                    sh_Mqk_f[idx >> 4][idx & 15] = 0.0f;
#endif
                }
            }
            __syncthreads();

            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
            float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f, vh3 = 0.0f;
            float vh4 = 0.0f, vh5 = 0.0f, vh6 = 0.0f, vh7 = 0.0f;

            for (int d_half = 0; d_half < (HEAD_DIM / 64); ++d_half) {
                const int d_off = d_half * 64;
                int loc_pos = 0;
                // 加载本 16x64 切片的 raw log_alpha, q, k（顺便置 loc_pos，零额外 HBM 读！）
                for (int idx = tid; idx < 1024; idx += 128) {
                    const int r = idx >> 6;
                    const int d = idx & 63;
                    if (r < len_bi) {
                        const long long bthd = (((long long)b * T + t0 + s0 + r) * H + h) * HEAD_DIM + d_off + d;
                        const float la_v = log_alpha[bthd];
                        if (sh_r[s0 + r] == 0 && la_v > 0.0f) loc_pos = 1;
                        sh_g[r][d] = la_v;
                        sh_Q[swz_64_off(r, d)] = q_in[bthd];
                        sh_K[swz_64_off(r, d)] = k_in[bthd];
                    } else {
                        sh_g[r][d] = 0.0f;
                        sh_Q[swz_64_off(r, d)] = (unsigned short)0;
                        sh_K[swz_64_off(r, d)] = (unsigned short)0;
                    }
                }
                if (__syncthreads_or(loc_pos)) {
                    saw_pos_la = 1;
                    break;
                }

                // 1) 64 线程并行 prefix sum（sh_g[r][d] = g[s0+r] - g[s0]）
                if (tid < 64) {
                    const int d = tid;
                    sh_dec_in[d] = (sh_r[s0] != 0) ? 0.0f : expf(sh_g[0][d]);
                    float g_acc = 0.0f;
                    sh_g[0][d] = 0.0f;
                    for (int r = 1; r < len_bi; ++r) {
                        g_acc = (sh_r[s0 + r] != 0) ? 0.0f : (g_acc + sh_g[r][d]);
                        sh_g[r][d] = g_acc;
                    }
                    sh_dec_blk[d] = (seg_s0 == seg_s1) ? expf(sh_g[len_bi - 1][d]) : 0.0f;
                }
                __syncthreads();

    // 3) 4 个 16x16 对角块 (仅 col_half == 0): 1 个 8x8 矩形 (MMA) + 2 个 8x8 严格三角 (56 对 x 2 线程/对 = 112 线程, 1 iter!) + 16 对角 (0 expf!)
                if (need_diag) {
                    // 下左 8x8 矩形 i in [8,16), j in [0,8)
                    if (len_bi > 8 && wid == 0) {
                        if (seg_s0 == seg_s1) {
                            const int r0 = 8 + gid;
                            const int rl = min(len_bi - 1, r0);
                            const int col = gid;
                            // 4 个 16-dim k_tile (0..63), mid = 7
                            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                            float qcc0 = 0.0f, qcc1 = 0.0f, qcc2 = 0.0f, qcc3 = 0.0f;
                            #pragma unroll
                            for (int kt = 0; kt < 4; ++kt) {
                                const int d0 = kt * 16 + (tig << 1);
                                const int d1 = d0 + 8;
                                const float gm0 = sh_g[7][d0], gm1 = sh_g[7][d0 + 1];
                                const float gm2 = sh_g[7][d1], gm3 = sh_g[7][d1 + 1];
                                const float er0 = expf(sh_g[rl][d0] - gm0), er1 = expf(sh_g[rl][d0 + 1] - gm1);
                                const float er2 = expf(sh_g[rl][d1] - gm2), er3 = expf(sh_g[rl][d1 + 1] - gm3);
                                const unsigned int ak0 = f32x2_to_bf16x2(bf16_to_f32(sh_K[swz_64_off(rl, d0)]) * er0, bf16_to_f32(sh_K[swz_64_off(rl, d0 + 1)]) * er1);
                                const unsigned int ak2 = f32x2_to_bf16x2(bf16_to_f32(sh_K[swz_64_off(rl, d1)]) * er2, bf16_to_f32(sh_K[swz_64_off(rl, d1 + 1)]) * er3);
                                const unsigned int aq0 = f32x2_to_bf16x2(bf16_to_f32(sh_Q[swz_64_off(rl, d0)]) * er0, bf16_to_f32(sh_Q[swz_64_off(rl, d0 + 1)]) * er1);
                                const unsigned int aq2 = f32x2_to_bf16x2(bf16_to_f32(sh_Q[swz_64_off(rl, d1)]) * er2, bf16_to_f32(sh_Q[swz_64_off(rl, d1 + 1)]) * er3);
                                const unsigned int b_0 = f32x2_to_bf16x2(bf16_to_f32(sh_K[swz_64_off(col, d0)]) * expf(gm0 - sh_g[col][d0]), bf16_to_f32(sh_K[swz_64_off(col, d0 + 1)]) * expf(gm1 - sh_g[col][d0 + 1]));
                                const unsigned int b_1 = f32x2_to_bf16x2(bf16_to_f32(sh_K[swz_64_off(col, d1)]) * expf(gm2 - sh_g[col][d1]), bf16_to_f32(sh_K[swz_64_off(col, d1 + 1)]) * expf(gm3 - sh_g[col][d1 + 1]));
                                mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, ak0, 0u, ak2, 0u, b_0, b_1, acc0, acc1, acc2, acc3);
                                mma_m16n8k16_bf16(qcc0, qcc1, qcc2, qcc3, aq0, 0u, aq2, 0u, b_0, b_1, qcc0, qcc1, qcc2, qcc3);
                            }
                            if (r0 < len_bi) {
                                const int c0 = tig << 1;
#if HEAD_DIM == 64
                                sh_Mkk[r0][c0] = f32_to_bf16(acc0); sh_Mkk[r0][c0 + 1] = f32_to_bf16(acc1);
                                sh_Mqk[r0][c0] = f32_to_bf16(qcc0); sh_Mqk[r0][c0 + 1] = f32_to_bf16(qcc1);
#else
                                sh_Mkk_f[r0][c0] += acc0; sh_Mkk_f[r0][c0 + 1] += acc1;
                                sh_Mqk_f[r0][c0] += qcc0; sh_Mqk_f[r0][c0 + 1] += qcc1;
#endif
                            }
                        } else {
                            for (int idx = lane; idx < 64; idx += 32) {
                                const int ri = 8 + (idx >> 3);
                                const int cj = idx & 7;
                                if (ri < len_bi && sh_seg[s0 + ri] == sh_seg[s0 + cj]) {
                                    float s_kk = 0.0f, s_qk = 0.0f;
                                    #pragma unroll 8
                                    for (int d = 0; d < 64; ++d) {
                                        const float e = expf(sh_g[ri][d] - sh_g[cj][d]);
                                        const float kj = bf16_to_f32(sh_K[swz_64_off(cj, d)]);
                                        s_kk += bf16_to_f32(sh_K[swz_64_off(ri, d)]) * e * kj;
                                        s_qk += bf16_to_f32(sh_Q[swz_64_off(ri, d)]) * e * kj;
                                    }
#if HEAD_DIM == 64
                                    sh_Mkk[ri][cj] = f32_to_bf16(s_kk);
                                    sh_Mqk[ri][cj] = f32_to_bf16(s_qk);
#else
                                    sh_Mkk_f[ri][cj] += s_kk;
                                    sh_Mqk_f[ri][cj] += s_qk;
#endif
                                }
                            }
                        }
                    }
                    // 2 个 8x8 严格下三角 (56 对，112 线程 -> 1 iter! 32 维/线程 -> 规约写)
                    if (tid < 112) {
                        const int pid = tid >> 1;   // 0..55
                        const int half_d = tid & 1; // 0: d=0..31, 1: d=32..63
                        const int blk8 = pid / 28;  // 0..1
                        const int rem = pid - blk8 * 28;
                        const int u = rem / 7;
                        const int v = rem - u * 7;
                        const int ri = blk8 * 8 + ((v < u) ? u : (7 - u));
                        const int cj = blk8 * 8 + ((v < u) ? v : (v - u));
                        float s_kk = 0.0f, s_qk = 0.0f;
                        if (ri < len_bi && sh_seg[s0 + ri] == sh_seg[s0 + cj]) {
                            const int d_s = half_d * 32;
                            #pragma unroll 8
                            for (int d = d_s; d < d_s + 32; ++d) {
                                const float e = expf(sh_g[ri][d] - sh_g[cj][d]);
                                const float kj = bf16_to_f32(sh_K[swz_64_off(cj, d)]);
                                s_kk += bf16_to_f32(sh_K[swz_64_off(ri, d)]) * e * kj;
                                s_qk += bf16_to_f32(sh_Q[swz_64_off(ri, d)]) * e * kj;
                            }
                        }
                        const unsigned int m_shfl = (tid < 96) ? 0xffffffffu : 0x0000ffffu;
                        s_kk += __shfl_xor_sync(m_shfl, s_kk, 1);
                        s_qk += __shfl_xor_sync(m_shfl, s_qk, 1);
                        if (half_d == 0 && ri < len_bi && sh_seg[s0 + ri] == sh_seg[s0 + cj]) {
#if HEAD_DIM == 64
                            sh_Mkk[ri][cj] = f32_to_bf16(s_kk);
                            sh_Mqk[ri][cj] = f32_to_bf16(s_qk);
#else
                            sh_Mkk_f[ri][cj] += s_kk;
                            sh_Mqk_f[ri][cj] += s_qk;
#endif
                        }
                    } else if (tid < 128) {
                        const int ri = tid - 112; // 16 线程处理 16 对角点（0 expf!）
                        if (ri < len_bi) {
                            float s_qk = 0.0f;
                            #pragma unroll 8
                            for (int d = 0; d < 64; ++d) {
                                s_qk += bf16_to_f32(sh_Q[swz_64_off(ri, d)]) * bf16_to_f32(sh_K[swz_64_off(ri, d)]);
                            }
#if HEAD_DIM == 64
                            sh_Mqk[ri][ri] = f32_to_bf16(s_qk);
#else
                            sh_Mqk_f[ri][ri] += s_qk;
#endif
                        }
                    }
                    __syncthreads();
                }

                // 3) 构造 Q_lo, K_lo, K_hi（此时 sh_Q/sh_K 为原值）
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = s * 8 + tau_loc;
                    const bool active = (r < len_bi);
                    const int seg_r = active ? sh_seg[s0 + r] : -1;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int d = d_loc + q * 16;
                        const float g_end = sh_g[len_bi - 1][d];
                        const float gr = sh_g[r][d];
                        const float qv = bf16_to_f32(sh_Q[swz_64_off(r, d)]);
                        const float kv = bf16_to_f32(sh_K[swz_64_off(r, d)]);
                        const float elo = (active && seg_r == seg_s0) ? expf(gr) : 0.0f;
                        const float ehi = (active && seg_r == seg_s1) ? expf(g_end - gr) : 0.0f;
                        sh_Q[swz_64_off(r, d)] = f32_to_bf16(elo * qv);
                        sh_K[swz_64_off(r, d)] = f32_to_bf16(elo * kv);
                        sh_Khi[swz_64_off(r, d)] = f32_to_bf16(ehi * kv);
                    }
                }
                __syncthreads();

                // 4) H[d_off:d_off+64, col_w:col_w+16] *= dec_in 并写入 sh_H（每 warp 独立列，仅需 __syncwarp!）
#if HEAD_DIM == 64
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int rh = u * 16 + gid;
                    const int rl = rh + 8;
                    const float di_h = sh_dec_in[rh];
                    const float di_l = sh_dec_in[rl];
                    h0[u] *= di_h; h1[u] *= di_h; h2[u] *= di_l; h3[u] *= di_l;
                    h4[u] *= di_h; h5[u] *= di_h; h6[u] *= di_l; h7[u] *= di_l;
                    const int c0 = col_w + tig * 2;
                    const int c1 = c0 + 8;
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c0)]) = f32x2_to_bf16x2(h0[u], h1[u]);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c0)]) = f32x2_to_bf16x2(h2[u], h3[u]);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c1)]) = f32x2_to_bf16x2(h4[u], h5[u]);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c1)]) = f32x2_to_bf16x2(h6[u], h7[u]);
                }
                __syncwarp();
#else
                for (int u = 0; u < 4; ++u) {
                    const int rh = d_off + u * 16 + gid;
                    const int rl = rh + 8;
                    const float di_h = sh_dec_in[u * 16 + gid];
                    const float di_l = sh_dec_in[u * 16 + gid + 8];
                    const int c0 = col_w + tig * 2;
                    const int c1 = c0 + 8;
                    const unsigned int p0h = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rh, c0)]);
                    const unsigned int p0l = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rl, c0)]);
                    const unsigned int p1h = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rh, c1)]);
                    const unsigned int p1l = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rl, c1)]);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c0)]) = f32x2_to_bf16x2(
                        bf16_to_f32((unsigned short)(p0h & 0xffffu)) * di_h,
                        bf16_to_f32((unsigned short)(p0h >> 16)) * di_h);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c0)]) = f32x2_to_bf16x2(
                        bf16_to_f32((unsigned short)(p0l & 0xffffu)) * di_l,
                        bf16_to_f32((unsigned short)(p0l >> 16)) * di_l);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c1)]) = f32x2_to_bf16x2(
                        bf16_to_f32((unsigned short)(p1h & 0xffffu)) * di_h,
                        bf16_to_f32((unsigned short)(p1h >> 16)) * di_h);
                    *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c1)]) = f32x2_to_bf16x2(
                        bf16_to_f32((unsigned short)(p1l & 0xffffu)) * di_l,
                        bf16_to_f32((unsigned short)(p1l >> 16)) * di_l);
                }
                __syncwarp();
#endif

                // 5) Y_bi += Q_lo @ H_slice,  Vhat_bi += K_lo @ H_slice（与 cp.async U_bi 重叠！）
                #pragma unroll
                for (int k_tile = 0; k_tile < 4; ++k_tile) {
                    const int k0 = k_tile * 16;
                    const int rr = (sub & 1) * 8 + rin;
                    const int cc = k0 + (sub >> 1) * 8;
                    unsigned int aq0, aq1, aq2, aq3, ak0, ak1, ak2, ak3, b0, b1;
                    ldmatrix_x4(aq0, aq1, aq2, aq3, smem_u32(sh_Q + swz_64_off(rr, cc)));
                    ldmatrix_x4(ak0, ak1, ak2, ak3, smem_u32(sh_K + swz_64_off(rr, cc)));
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_H + swz_64_off(d_off + k0 + ldm_b_row, col_w)));
                    mma_m16n8k16_bf16(y0, y1, y2, y3, aq0, aq1, aq2, aq3, b0, b1, y0, y1, y2, y3);
                    mma_m16n8k16_bf16(vh0, vh1, vh2, vh3, ak0, ak1, ak2, ak3, b0, b1, vh0, vh1, vh2, vh3);
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_H + swz_64_off(d_off + k0 + ldm_b_row, col_w + 8)));
                    mma_m16n8k16_bf16(y4, y5, y6, y7, aq0, aq1, aq2, aq3, b0, b1, y4, y5, y6, y7);
                    mma_m16n8k16_bf16(vh4, vh5, vh6, vh7, ak0, ak1, ak2, ak3, b0, b1, vh4, vh5, vh6, vh7);
                }

                // 6) 若还有后续子块，更新 H_slice = dec_blk * H_slice + K_hi^T @ U_bi
                if (d_half == 0) {
                    cp_async_wait_0();
                    __syncthreads();
                }
                if (bi + 1 < n_blks) {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int r0 = u * 16;
                        const int rr = (sub & 1) * 8 + rin;
                        const int cc = r0 + (sub >> 1) * 8;
                        unsigned int a0, a1, a2, a3, b0, b1, b2, b3;
                        ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(sh_Khi + swz_64_off(rr, cc)));
                        ldmatrix_x2_trans(b0, b1, smem_u32(sh_U + swz_64_off(ldm_b_row, col_w)));
                        ldmatrix_x2_trans(b2, b3, smem_u32(sh_U + swz_64_off(ldm_b_row, col_w + 8)));
                        const float db_h = sh_dec_blk[r0 + gid];
                        const float db_l = sh_dec_blk[r0 + gid + 8];
#if HEAD_DIM == 64
                        h0[u] *= db_h; h1[u] *= db_h; h2[u] *= db_l; h3[u] *= db_l;
                        h4[u] *= db_h; h5[u] *= db_h; h6[u] *= db_l; h7[u] *= db_l;
                        mma_m16n8k16_bf16(h0[u], h1[u], h2[u], h3[u], a0, a1, a2, a3, b0, b1, h0[u], h1[u], h2[u], h3[u]);
                        mma_m16n8k16_bf16(h4[u], h5[u], h6[u], h7[u], a0, a1, a2, a3, b2, b3, h4[u], h5[u], h6[u], h7[u]);
#else
                        const int rh = d_off + r0 + gid;
                        const int rl = rh + 8;
                        const int c0 = col_w + tig * 2;
                        const int c1 = c0 + 8;
                        const unsigned int p0h = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rh, c0)]);
                        const unsigned int p0l = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rl, c0)]);
                        const unsigned int p1h = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rh, c1)]);
                        const unsigned int p1l = *reinterpret_cast<const unsigned int*>(&sh_H[swz_64_off(rl, c1)]);
                        float t0 = bf16_to_f32((unsigned short)(p0h & 0xffffu)) * db_h;
                        float t1 = bf16_to_f32((unsigned short)(p0h >> 16)) * db_h;
                        float t2 = bf16_to_f32((unsigned short)(p0l & 0xffffu)) * db_l;
                        float t3 = bf16_to_f32((unsigned short)(p0l >> 16)) * db_l;
                        float t4 = bf16_to_f32((unsigned short)(p1h & 0xffffu)) * db_h;
                        float t5 = bf16_to_f32((unsigned short)(p1h >> 16)) * db_h;
                        float t6 = bf16_to_f32((unsigned short)(p1l & 0xffffu)) * db_l;
                        float t7 = bf16_to_f32((unsigned short)(p1l >> 16)) * db_l;
                        mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1, t0, t1, t2, t3);
                        mma_m16n8k16_bf16(t4, t5, t6, t7, a0, a1, a2, a3, b2, b3, t4, t5, t6, t7);
                        *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c0)]) = f32x2_to_bf16x2(t0, t1);
                        *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c0)]) = f32x2_to_bf16x2(t2, t3);
                        *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rh, c1)]) = f32x2_to_bf16x2(t4, t5);
                        *reinterpret_cast<unsigned int*>(&sh_H[swz_64_off(rl, c1)]) = f32x2_to_bf16x2(t6, t7);
#endif
                    }
                }
#if HEAD_DIM == 128
                __syncthreads();
#endif
            }

            if (saw_pos_la) {
                cp_async_wait_0();
                break;
            }
            // 7) 叠加对角块 M_qk_diag @ U_bi 与 M_kk_diag @ U_bi
#if HEAD_DIM == 128
            if (col_half == 0) {
                for (int idx = tid; idx < 256; idx += 128) {
                    const int r = idx >> 4, cc = idx & 15;
                    const unsigned short mk = f32_to_bf16(sh_Mkk_f[r][cc]);
                    const unsigned short mq = f32_to_bf16(sh_Mqk_f[r][cc]);
                    sh_Mkk[r][cc] = mk;
                    sh_Mqk[r][cc] = mq;
                    sh_Mkk_cache[bi][r][cc] = mk;
                    sh_Mqk_cache[bi][r][cc] = mq;
                }
            } else {
                for (int idx = tid; idx < 256; idx += 128) {
                    const int r = idx >> 4, cc = idx & 15;
                    sh_Mkk[r][cc] = sh_Mkk_cache[bi][r][cc];
                    sh_Mqk[r][cc] = sh_Mqk_cache[bi][r][cc];
                }
            }
            __syncthreads();
#endif
            {
                const int rr = (sub & 1) * 8 + rin;
                const int cc = (sub >> 1) * 8;
                unsigned int amq0, amq1, amq2, amq3, amk0, amk1, amk2, amk3, b0, b1;
                ldmatrix_x4(amq0, amq1, amq2, amq3, smem_u32(&sh_Mqk[rr][cc]));
                ldmatrix_x4(amk0, amk1, amk2, amk3, smem_u32(&sh_Mkk[rr][cc]));
                ldmatrix_x2_trans(b0, b1, smem_u32(sh_U + swz_64_off(ldm_b_row, col_w)));
                mma_m16n8k16_bf16(y0, y1, y2, y3, amq0, amq1, amq2, amq3, b0, b1, y0, y1, y2, y3);
                mma_m16n8k16_bf16(vh0, vh1, vh2, vh3, amk0, amk1, amk2, amk3, b0, b1, vh0, vh1, vh2, vh3);
                ldmatrix_x2_trans(b0, b1, smem_u32(sh_U + swz_64_off(ldm_b_row, col_w + 8)));
                mma_m16n8k16_bf16(y4, y5, y6, y7, amq0, amq1, amq2, amq3, b0, b1, y4, y5, y6, y7);
                mma_m16n8k16_bf16(vh4, vh5, vh6, vh7, amk0, amk1, amk2, amk3, b0, b1, vh4, vh5, vh6, vh7);
            }

            // 8) 写出 y_out（BF16）并内联归约 detached eta_tilde（FP32）
            {
                const int rh = gid;
                const int rl = gid + 8;
                const int c0 = col_off + col_w + tig * 2;
                const int c1 = c0 + 8;
                float svh = 0.0f, shh = 0.0f, sdh = 0.0f;
                float svl = 0.0f, shl = 0.0f, sdl = 0.0f;
                if (rh < len_bi) {
                    const long long row_bthd = (((long long)b * T + t0 + s0 + rh) * H + h) * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&y_out[row_bthd + c0]) = f32x2_to_bf16x2(y0, y1);
                    *reinterpret_cast<unsigned int*>(&y_out[row_bthd + c1]) = f32x2_to_bf16x2(y4, y5);
                    const unsigned int v0p = *reinterpret_cast<const unsigned int*>(&v_in[row_bthd + c0]);
                    const unsigned int v1p = *reinterpret_cast<const unsigned int*>(&v_in[row_bthd + c1]);
                    const float v0 = bf16_to_f32((unsigned short)(v0p & 0xffffu));
                    const float v1 = bf16_to_f32((unsigned short)(v0p >> 16));
                    const float v2 = bf16_to_f32((unsigned short)(v1p & 0xffffu));
                    const float v3 = bf16_to_f32((unsigned short)(v1p >> 16));
                    const float d0 = v0 - vh0, d1 = v1 - vh1, d2 = v2 - vh4, d3 = v3 - vh5;
                    svh = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    shh = vh0 * vh0 + vh1 * vh1 + vh4 * vh4 + vh5 * vh5;
                    sdh = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                }
                if (rl < len_bi) {
                    const long long row_bthd = (((long long)b * T + t0 + s0 + rl) * H + h) * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&y_out[row_bthd + c0]) = f32x2_to_bf16x2(y2, y3);
                    *reinterpret_cast<unsigned int*>(&y_out[row_bthd + c1]) = f32x2_to_bf16x2(y6, y7);
                    const unsigned int v0p = *reinterpret_cast<const unsigned int*>(&v_in[row_bthd + c0]);
                    const unsigned int v1p = *reinterpret_cast<const unsigned int*>(&v_in[row_bthd + c1]);
                    const float v0 = bf16_to_f32((unsigned short)(v0p & 0xffffu));
                    const float v1 = bf16_to_f32((unsigned short)(v0p >> 16));
                    const float v2 = bf16_to_f32((unsigned short)(v1p & 0xffffu));
                    const float v3 = bf16_to_f32((unsigned short)(v1p >> 16));
                    const float d0 = v0 - vh2, d1 = v1 - vh3, d2 = v2 - vh6, d3 = v3 - vh7;
                    svl = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                    shl = vh2 * vh2 + vh3 * vh3 + vh6 * vh6 + vh7 * vh7;
                    sdl = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                }
                svh += __shfl_xor_sync(0xffffffffu, svh, 1); svh += __shfl_xor_sync(0xffffffffu, svh, 2);
                shh += __shfl_xor_sync(0xffffffffu, shh, 1); shh += __shfl_xor_sync(0xffffffffu, shh, 2);
                sdh += __shfl_xor_sync(0xffffffffu, sdh, 1); sdh += __shfl_xor_sync(0xffffffffu, sdh, 2);
                svl += __shfl_xor_sync(0xffffffffu, svl, 1); svl += __shfl_xor_sync(0xffffffffu, svl, 2);
                shl += __shfl_xor_sync(0xffffffffu, shl, 1); shl += __shfl_xor_sync(0xffffffffu, shl, 2);
                sdl += __shfl_xor_sync(0xffffffffu, sdl, 1); sdl += __shfl_xor_sync(0xffffffffu, sdl, 2);
                if (tig == 0) {
                    sh_red[wid][rh][0] = svh; sh_red[wid][rh][1] = shh; sh_red[wid][rh][2] = sdh;
                    sh_red[wid][rl][0] = svl; sh_red[wid][rl][1] = shl; sh_red[wid][rl][2] = sdl;
                }
            }
            __syncthreads();
            if (tid < len_bi) {
                float sv = sh_red[0][tid][0] + sh_red[1][tid][0] + sh_red[2][tid][0] + sh_red[3][tid][0];
                float shv = sh_red[0][tid][1] + sh_red[1][tid][1] + sh_red[2][tid][1] + sh_red[3][tid][1];
                float sd = sh_red[0][tid][2] + sh_red[1][tid][2] + sh_red[2][tid][2] + sh_red[3][tid][2];
#if HEAD_DIM == 128
                if (col_half == 0) {
                    sh_norms[s0 + tid][0] = sv;
                    sh_norms[s0 + tid][1] = shv;
                    sh_norms[s0 + tid][2] = sd;
                } else {
                    sv += sh_norms[s0 + tid][0];
                    shv += sh_norms[s0 + tid][1];
                    sd += sh_norms[s0 + tid][2];
                    eta_tilde_out[((long long)b * T + t0 + s0 + tid) * H + h] =
                        fminf(fmaxf(sqrtf(sd) / (sqrtf(sv) + sqrtf(shv) + 1e-6f), 0.0f), 1.0f);
                }
#else
                eta_tilde_out[((long long)b * T + t0 + s0 + tid) * H + h] =
                    fminf(fmaxf(sqrtf(sd) / (sqrtf(sv) + sqrtf(shv) + 1e-6f), 0.0f), 1.0f);
#endif
            }
            __syncthreads();
        }
        if (saw_pos_la) break;
    }

    if (saw_pos_la) {
        // 罕见非单调回退（检测到任意 log_alpha > 0 时严格匹配 eager clamp(max=0.0)）
        const int d_loc_f = tid & 15;
        const int tau_loc_f = tid >> 4;
        constexpr int EPT = HEAD_DIM / 16;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau_loc_f;
            float s_v = 0.0f, s_vh = 0.0f, s_d = 0.0f;
            if (tau < L) {
                const int t_i = t0 + tau;
                const int seg_i = sh_seg[tau];
                const long long bthd_i = (((long long)b * T + t_i) * H + h) * HEAD_DIM;
                float y_i[EPT], vh_i[EPT], v_i[EPT];
                #pragma unroll
                for (int e = 0; e < EPT; ++e) {
                    const int d = d_loc_f * EPT + e;
                    v_i[e] = bf16_to_f32(v_in[bthd_i + d]);
                    y_i[e] = 0.0f;
                    vh_i[e] = 0.0f;
                    if (seg_i == 0) {
                        float sy = 0.0f, sv = 0.0f;
                        for (int r = 0; r < HEAD_DIM; ++r) {
                            const float sc = bf16_to_f32(S_chunks_buf[ck_s_base + (long long)r * HEAD_DIM + d]);
                            float gr = 0.0f;
                            for (int m = 0; m <= tau; ++m) {
                                if (sh_r[m] != 0) gr = 0.0f;
                                else gr += log_alpha[(((long long)b * T + t0 + m) * H + h) * HEAD_DIM + r];
                            }
                            const float er = expf(gr);
                            sy += er * bf16_to_f32(q_in[bthd_i + r]) * sc;
                            sv += er * bf16_to_f32(k_in[bthd_i + r]) * sc;
                        }
                        y_i[e] = sy;
                        vh_i[e] = sv;
                    }
                }
                for (int j = 0; j <= tau; ++j) {
                    if (sh_seg[j] != seg_i) continue;
                    const int t_j = t0 + j;
                    const long long bthd_j = (((long long)b * T + t_j) * H + h) * HEAD_DIM;
                    float mkk = 0.0f, mqk = 0.0f;
                    for (int r = 0; r < HEAD_DIM; ++r) {
                        float gi = 0.0f, gj = 0.0f;
                        for (int m = 0; m <= tau; ++m) {
                            if (sh_r[m] != 0) gi = 0.0f;
                            else gi += log_alpha[(((long long)b * T + t0 + m) * H + h) * HEAD_DIM + r];
                            if (m <= j) gj = gi;
                        }
                        const float ed = expf(fminf(gi - gj, 0.0f));
                        const float kr = bf16_to_f32(k_in[bthd_j + r]);
                        mqk += bf16_to_f32(q_in[bthd_i + r]) * ed * kr;
                        if (j < tau) mkk += bf16_to_f32(k_in[bthd_i + r]) * ed * kr;
                    }
                    const long long u_off = chunk_vec_base + (long long)j * HEAD_DIM + d_loc_f * EPT;
                    #pragma unroll
                    for (int e = 0; e < EPT; ++e) {
                        const float uv = bf16_to_f32(U_buf[u_off + e]);
                        y_i[e] += mqk * uv;
                        vh_i[e] += mkk * uv;
                    }
                }
                #pragma unroll
                for (int e = 0; e < EPT; ++e) {
                    const int d = d_loc_f * EPT + e;
                    y_out[bthd_i + d] = f32_to_bf16(y_i[e]);
                    const float df = v_i[e] - vh_i[e];
                    s_v += v_i[e] * v_i[e];
                    s_vh += vh_i[e] * vh_i[e];
                    s_d += df * df;
                }
            }
            s_v = half_warp_sum_16(s_v, half_mask);
            s_vh = half_warp_sum_16(s_vh, half_mask);
            s_d = half_warp_sum_16(s_d, half_mask);
            if (tau < L && d_loc_f == 0) {
                eta_tilde_out[((long long)b * T + t0 + tau) * H + h] =
                    fminf(fmaxf(sqrtf(s_d) / (sqrtf(s_v) + sqrtf(s_vh) + 1e-6f), 0.0f), 1.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel BF16-4: 融合反向 pre-scan（片上 TC 算 W_wy, dU_y, dS_y；消除 4 张 HBM 缓冲与 3 次 bmm）
//   - 仅写出: T_wy_buf, W_wy_buf, K_end_buf, dU_buf (= M_qk^T @ dY), dS_y_buf (= Q_init^T @ dY)
//   - 彻底消除: M_qk_buf, Q_init_buf, K_init_buf, dY_chk_buf
//   - SMEM <= 47.0 KiB 静态（dh=64 与 dh=128 均适用！）
// ---------------------------------------------------------------------------
#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 4) void kda_plus_bwd_pre_scan_bf16_kernel(
#else
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_pre_scan_bf16_kernel(
#endif
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const unsigned char* __restrict__ reset_mask,
    const unsigned short* __restrict__ dY_in,
    unsigned short* __restrict__ T_wy_buf,      // [BH, N_c, 64, 64] BF16 (out)
    unsigned short* __restrict__ W_wy_buf,      // [BH, N_c, 64, D]  BF16 (out)
    unsigned short* __restrict__ K_end_buf,     // [BH, N_c, 64, D]  BF16 (out)
    unsigned short* __restrict__ dU_buf,        // [BH, N_c, 64, D]  BF16 (out: dU_y)
    unsigned short* __restrict__ dS_y_buf,      // [BH, N_c, D, D]   BF16 (out: dS_y)
    int B,
    int T,
    int H,
    int C,
    int N_c,
    int has_reset
) {
    __shared__ __align__(16) unsigned char sh_m1_raw[64 * 65 * 4]; // 16,640 B: sh_m1 FP32 -> (sh_T_bf16 | sh_dY)
    __shared__ __align__(16) unsigned short sh_Rk[64 * 64];        // 8,192 B (swz_64_off)
    __shared__ __align__(16) unsigned short sh_Qi[64 * 64];        // 8,192 B (swz_64_off)
    __shared__ union {
        struct {
            float sh_g[64][17];               // 4,352 B
            unsigned short sh_k[64][16];      // 2,048 B
            unsigned short sh_q[64][16];      // 2,048 B
            unsigned short sh_elo[64][16];    // 2,048 B
            unsigned short sh_k_hi[64][16];   // 2,048 B
            float sh_g_start[4][16];          // 256 B
            float sh_g_end[4][16];            // 256 B
            float sh_dec[6][16];              // 384 B
        } p1;                                 // 13,440 B
        struct {
            unsigned short sh_Mqk[64 * 64];   // 8,192 B (swz_64_off)
            float sh_tmp[1024];               // 4,096 B
        } inv;                                // 12,288 B
        struct {
            unsigned short sh_Mqk[64 * 64];   // 8,192 B (swz_64_off)
            unsigned short sh_scr[64 * 32];   // 4,096 B
        } gemm;                               // 12,288 B
    } smem_u;

    float (*const sh_m1)[65] = reinterpret_cast<float (*)[65]>(sh_m1_raw);
    unsigned short* const sh_T_bf16 = reinterpret_cast<unsigned short*>(sh_m1_raw);
    unsigned short* const sh_dY = reinterpret_cast<unsigned short*>(sh_m1_raw + 8192);
    float (*const sh_g)[17] = smem_u.p1.sh_g;
    unsigned short (*const sh_k)[16] = smem_u.p1.sh_k;
    unsigned short (*const sh_q)[16] = smem_u.p1.sh_q;
    unsigned short (*const sh_elo)[16] = smem_u.p1.sh_elo;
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
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;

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
    const int d_loc = tid & 15;
    const int tau0 = tid >> 4;

    // 1. 按 16 维分片流式加载 q/k/log_alpha，计算 M_kk (strict lower) 与 M_qk (upper of sh_m1)
    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_glb = d_base + d_loc;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                const int t = t0 + tau;
                const long long idx_elem = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
                sh_g[tau][d_loc] = log_alpha[idx_elem];
                sh_k[tau][d_loc] = k_in[idx_elem];
                sh_q[tau][d_loc] = q_in[idx_elem];
            } else {
                sh_k[tau][d_loc] = (unsigned short)0;
                sh_q[tau][d_loc] = (unsigned short)0;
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
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            const long long off = chunk_vec_base + (long long)tau * HEAD_DIM + d_glb;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const float k_val = bf16_to_f32(sh_k[tau][d_loc]);
                const float q_val = bf16_to_f32(sh_q[tau][d_loc]);
                const int seg_t = sh_seg[tau];
                const float e_end = (seg_t == s_last) ? expf(g_last - g_tau) : 0.0f;
                K_end_buf[off] = f32_to_bf16(e_end * k_val);
                if (d_base < 64) {
                    const float e_init = (seg_t == 0) ? expf(g_tau) : 0.0f;
                    sh_Rk[swz_64_off(tau, d_glb)] = f32_to_bf16(sh_be[tau] * e_init * k_val);
                    sh_Qi[swz_64_off(tau, d_glb)] = f32_to_bf16(e_init * q_val);
                }
                const int bi = tau >> 4;
                const float elo = expf(g_tau - sh_g_start[bi][d_loc]);
                const float ehi = expf(sh_g_end[bi][d_loc] - g_tau);
                sh_elo[tau][d_loc] = f32_to_bf16(elo);
                sh_k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
            } else {
                K_end_buf[off] = (unsigned short)0;
                if (d_base < 64) {
                    sh_Rk[swz_64_off(tau, d_glb)] = (unsigned short)0;
                    sh_Qi[swz_64_off(tau, d_glb)] = (unsigned short)0;
                }
                sh_elo[tau][d_loc] = (unsigned short)0;
                sh_k_hi[tau][d_loc] = (unsigned short)0;
            }
        }
        __syncthreads();

        // 1a. 非对角 16x16 块（bi > bj）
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
                const float dec0 = sh_dec[p][d0], dec1 = sh_dec[p][d0 + 1];
                const float dec2 = sh_dec[p][d1], dec3 = sh_dec[p][d1 + 1];
                const float er0_0 = bf16_to_f32(sh_elo[r0][d0]) * dec0, er0_1 = bf16_to_f32(sh_elo[r0][d0 + 1]) * dec1;
                const float er0_2 = bf16_to_f32(sh_elo[r0][d1]) * dec2, er0_3 = bf16_to_f32(sh_elo[r0][d1 + 1]) * dec3;
                const float er1_0 = bf16_to_f32(sh_elo[r1][d0]) * dec0, er1_1 = bf16_to_f32(sh_elo[r1][d0 + 1]) * dec1;
                const float er1_2 = bf16_to_f32(sh_elo[r1][d1]) * dec2, er1_3 = bf16_to_f32(sh_elo[r1][d1 + 1]) * dec3;
                const unsigned int ak0 = f32x2_to_bf16x2(bf16_to_f32(sh_k[r0][d0]) * er0_0, bf16_to_f32(sh_k[r0][d0 + 1]) * er0_1);
                const unsigned int ak1 = f32x2_to_bf16x2(bf16_to_f32(sh_k[r1][d0]) * er1_0, bf16_to_f32(sh_k[r1][d0 + 1]) * er1_1);
                const unsigned int ak2 = f32x2_to_bf16x2(bf16_to_f32(sh_k[r0][d1]) * er0_2, bf16_to_f32(sh_k[r0][d1 + 1]) * er0_3);
                const unsigned int ak3 = f32x2_to_bf16x2(bf16_to_f32(sh_k[r1][d1]) * er1_2, bf16_to_f32(sh_k[r1][d1 + 1]) * er1_3);
                const unsigned int aq0 = f32x2_to_bf16x2(bf16_to_f32(sh_q[r0][d0]) * er0_0, bf16_to_f32(sh_q[r0][d0 + 1]) * er0_1);
                const unsigned int aq1 = f32x2_to_bf16x2(bf16_to_f32(sh_q[r1][d0]) * er1_0, bf16_to_f32(sh_q[r1][d0 + 1]) * er1_1);
                const unsigned int aq2 = f32x2_to_bf16x2(bf16_to_f32(sh_q[r0][d1]) * er0_2, bf16_to_f32(sh_q[r0][d1 + 1]) * er0_3);
                const unsigned int aq3 = f32x2_to_bf16x2(bf16_to_f32(sh_q[r1][d1]) * er1_2, bf16_to_f32(sh_q[r1][d1 + 1]) * er1_3);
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
                        sh_m1[r0][c0] += ck0; sh_m1[r0][c0 + 1] += ck1;
                        sh_m1[c0][r0] += cq0; sh_m1[c0 + 1][r0] += cq1;
                    }
                    if (r1 < L) {
                        sh_m1[r1][c0] += ck2; sh_m1[r1][c0 + 1] += ck3;
                        sh_m1[c0][r1] += cq2; sh_m1[c0 + 1][r1] += cq3;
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
                            float s_kk = 0.0f, s_qk = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < 16; ++d) {
                                const float e = expf(fminf(sh_g[i][d] - sh_g[j][d], 0.0f));
                                const float kj = bf16_to_f32(sh_k[j][d]);
                                s_kk += bf16_to_f32(sh_k[i][d]) * e * kj;
                                s_qk += bf16_to_f32(sh_q[i][d]) * e * kj;
                            }
                            sh_m1[i][j] += s_kk;
                            sh_m1[j][i] += s_qk;
                        }
                    }
                }
            }
        }

        // 1b. 对角 16x16 块：mono 时走 8x8 split (4x MMA 矩形 + 224 严格对 + 64 对角 0-expf!)
        if (all_mono != 0) {
            {
                const int b0 = wid * 16;
                const int mid = b0 + 7;
                if (b0 + 8 < L) {
                    const int i_base = b0 + 8;
                    if (sh_seg[b0] == sh_seg[min(L - 1, b0 + 15)]) {
                        const int r0 = i_base + gid;
                        const int rl = min(L - 1, r0);
                        const int d0 = tig << 1;
                        const int d1 = d0 + 8;
                        const float gm0 = sh_g[mid][d0], gm1 = sh_g[mid][d0 + 1];
                        const float gm2 = sh_g[mid][d1], gm3 = sh_g[mid][d1 + 1];
                        const float e_r0 = expf(sh_g[rl][d0] - gm0), e_r1 = expf(sh_g[rl][d0 + 1] - gm1);
                        const float e_r2 = expf(sh_g[rl][d1] - gm2), e_r3 = expf(sh_g[rl][d1 + 1] - gm3);
                        const unsigned int ak0 = f32x2_to_bf16x2(bf16_to_f32(sh_k[rl][d0]) * e_r0, bf16_to_f32(sh_k[rl][d0 + 1]) * e_r1);
                        const unsigned int ak2 = f32x2_to_bf16x2(bf16_to_f32(sh_k[rl][d1]) * e_r2, bf16_to_f32(sh_k[rl][d1 + 1]) * e_r3);
                        const unsigned int aq0 = f32x2_to_bf16x2(bf16_to_f32(sh_q[rl][d0]) * e_r0, bf16_to_f32(sh_q[rl][d0 + 1]) * e_r1);
                        const unsigned int aq2 = f32x2_to_bf16x2(bf16_to_f32(sh_q[rl][d1]) * e_r2, bf16_to_f32(sh_q[rl][d1 + 1]) * e_r3);
                        const int col = b0 + gid;
                        const unsigned int b_0 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[col][d0]) * expf(gm0 - sh_g[col][d0]),
                            bf16_to_f32(sh_k[col][d0 + 1]) * expf(gm1 - sh_g[col][d0 + 1]));
                        const unsigned int b_1 = f32x2_to_bf16x2(
                            bf16_to_f32(sh_k[col][d1]) * expf(gm2 - sh_g[col][d1]),
                            bf16_to_f32(sh_k[col][d1 + 1]) * expf(gm3 - sh_g[col][d1 + 1]));
                        float ck0, ck1, ck2, ck3, cq0, cq1, cq2, cq3;
                        mma_m16n8k16_bf16(ck0, ck1, ck2, ck3, ak0, 0u, ak2, 0u, b_0, b_1, 0.0f, 0.0f, 0.0f, 0.0f);
                        mma_m16n8k16_bf16(cq0, cq1, cq2, cq3, aq0, 0u, aq2, 0u, b_0, b_1, 0.0f, 0.0f, 0.0f, 0.0f);
                        if (r0 < L) {
                            sh_m1[r0][b0 + d0] += ck0; sh_m1[r0][b0 + d0 + 1] += ck1;
                            sh_m1[b0 + d0][r0] += cq0; sh_m1[b0 + d0 + 1][r0] += cq1;
                        }
                    } else {
                        for (int idx = lane; idx < 64; idx += 32) {
                            const int i = i_base + (idx >> 3);
                            const int j = b0 + (idx & 7);
                            if (i < L && sh_seg[i] == sh_seg[j]) {
                                float s_kk = 0.0f, s_qk = 0.0f;
                                #pragma unroll
                                for (int d = 0; d < 16; ++d) {
                                    const float e = expf(sh_g[i][d] - sh_g[j][d]);
                                    const float kj = bf16_to_f32(sh_k[j][d]);
                                    s_kk += bf16_to_f32(sh_k[i][d]) * e * kj;
                                    s_qk += bf16_to_f32(sh_q[i][d]) * e * kj;
                                }
                                sh_m1[i][j] += s_kk;
                                sh_m1[j][i] += s_qk;
                            }
                        }
                    }
                }
            }
            for (int idx = tid; idx < 224; idx += 128) {
                const int blk8 = idx / 28;
                const int rem = idx - blk8 * 28;
                const int u = rem / 7;
                const int v = rem - u * 7;
                const int ri = (v < u) ? u : (7 - u);
                const int cj = (v < u) ? v : (v - u);
                const int i = blk8 * 8 + ri;
                const int j = blk8 * 8 + cj;
                if (i < L && sh_seg[i] == sh_seg[j]) {
                    float s_kk = 0.0f, s_qk = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        const float e = expf(sh_g[i][d] - sh_g[j][d]);
                        const float kj = bf16_to_f32(sh_k[j][d]);
                        s_kk += bf16_to_f32(sh_k[i][d]) * e * kj;
                        s_qk += bf16_to_f32(sh_q[i][d]) * e * kj;
                    }
                    sh_m1[i][j] += s_kk;
                    sh_m1[j][i] += s_qk;
                }
            }
            if (tid < 64 && tid < L) {
                float s_qk = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s_qk += bf16_to_f32(sh_q[tid][d]) * bf16_to_f32(sh_k[tid][d]);
                }
                sh_m1[tid][tid] += s_qk;
            }
        } else {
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
                    float s_kk = 0.0f, s_qk = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        const float e = expf(fminf(sh_g[i][d] - sh_g[j][d], 0.0f));
                        const float kj = bf16_to_f32(sh_k[j][d]);
                        s_kk += bf16_to_f32(sh_k[i][d]) * e * kj;
                        s_qk += bf16_to_f32(sh_q[i][d]) * e * kj;
                    }
                    if (j < i) sh_m1[i][j] += s_kk;
                    sh_m1[j][i] += s_qk;
                }
            }
        }
        __syncthreads();
    }

    // 2. 将 M_qk 拷贝到 smem_u.inv.sh_Mqk (BF16 swz_64_off)，然后原位将 sh_m1 反演为 T_wy
    for (int idx = tid; idx < 4096; idx += 128) {
        const int i = idx >> 6;
        const int j = idx & 63;
        const float mqk = (j <= i) ? sh_m1[j][i] : 0.0f;
        smem_u.inv.sh_Mqk[swz_64_off(i, j)] = f32_to_bf16(mqk);
    }
    __syncthreads();

    invert_unit_lower_64_inplace_fp32(sh_m1, sh_be, sh_seg, smem_u.inv.sh_tmp, L, tid);

    // 3. 将精确 FP32 T_wy 严格下三角 + 单位对角暂存 16 个 uint32 寄存器，写出 T_wy_buf 并覆写 sh_m1 为 sh_T_bf16 | sh_dY
    unsigned int my_t[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 256 + tid * 2;
        const int i = idx >> 6;
        const int j = idx & 63;
        const float t0_v = (j <= i) ? sh_m1[i][j] : 0.0f;
        const float t1_v = (j + 1 <= i) ? sh_m1[i][j + 1] : 0.0f;
        const unsigned int pk = f32x2_to_bf16x2(t0_v, t1_v);
        my_t[p] = pk;
        *reinterpret_cast<unsigned int*>(&T_wy_buf[chunk_mat_base + idx]) = pk;
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const int idx = p * 256 + tid * 2;
        const int i = idx >> 6;
        const int j = idx & 63;
        *reinterpret_cast<unsigned int*>(&sh_T_bf16[swz_64_off(i, j)]) = my_t[p];
    }
    __syncthreads();

    // 4. 片上 Tensor Core 算 W_wy = T_wy @ R_k, dU_y = M_qk^T @ dY, dS_y = Q_init^T @ dY
    const int col_w = wid * 16;
    for (int col_half = 0; col_half < (HEAD_DIM / 64); ++col_half) {
#if HEAD_DIM == 128
        if (col_half == 1) {
            // 第二半 64 列：用 sh_dY (8K) + smem_u.gemm.sh_scr (4K) 重建 R_k / Q_init [64, 64]
            __syncthreads();
            float* const sh_g_tmp = reinterpret_cast<float*>(smem_u.gemm.sh_scr); // 64*16 = 4096 B
            for (int d_base = 64; d_base < 128; d_base += 16) {
                const int d_loc64 = d_base - 64 + d_loc;
                const int d_glb = d_base + d_loc;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int tau = s * 8 + tau0;
                    if (tau < L) {
                        const long long idx_elem = (((long long)b * T + t0 + tau) * H + h) * HEAD_DIM + d_glb;
                        sh_g_tmp[tau * 16 + d_loc] = log_alpha[idx_elem];
                        sh_Rk[swz_64_off(tau, d_loc64)] = k_in[idx_elem];
                        sh_Qi[swz_64_off(tau, d_loc64)] = q_in[idx_elem];
                    } else {
                        sh_Rk[swz_64_off(tau, d_loc64)] = (unsigned short)0;
                        sh_Qi[swz_64_off(tau, d_loc64)] = (unsigned short)0;
                    }
                }
                __syncthreads();
                if (tid < 16) {
                    float g_acc = 0.0f;
                    for (int tau = 0; tau < L; ++tau) {
                        g_acc = (sh_r[tau] != 0) ? 0.0f : (g_acc + sh_g_tmp[tau * 16 + tid]);
                        sh_g_tmp[tau * 16 + tid] = g_acc;
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const int tau = s * 8 + tau0;
                    if (tau < L) {
                        const float e_init = (sh_seg[tau] == 0) ? expf(sh_g_tmp[tau * 16 + d_loc]) : 0.0f;
                        const float kv = bf16_to_f32(sh_Rk[swz_64_off(tau, d_loc64)]);
                        const float qv = bf16_to_f32(sh_Qi[swz_64_off(tau, d_loc64)]);
                        sh_Rk[swz_64_off(tau, d_loc64)] = f32_to_bf16(sh_be[tau] * e_init * kv);
                        sh_Qi[swz_64_off(tau, d_loc64)] = f32_to_bf16(e_init * qv);
                    }
                }
                __syncthreads();
            }
        }
#endif
        // 4a. W_wy[:, col_half*64:+64] = T_wy @ R_k (k_tile <= m_tile)
        {
            const int c0 = col_half * 64 + col_w + tig * 2;
            const int c1 = c0 + 8;
            #pragma unroll
            for (int m_tile = 0; m_tile < 4; ++m_tile) {
                const int r_tile0 = m_tile * 16;
                float wk0 = 0.0f, wk1 = 0.0f, wk2 = 0.0f, wk3 = 0.0f;
                float wk4 = 0.0f, wk5 = 0.0f, wk6 = 0.0f, wk7 = 0.0f;
                for (int k_tile = 0; k_tile <= m_tile; ++k_tile) {
                    const int k_tile0 = k_tile * 16;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    const int rr = r_tile0 + (sub & 1) * 8 + rin;
                    const int cc = k_tile0 + (sub >> 1) * 8;
                    ldmatrix_x4(a0, a1, a2, a3, smem_u32(sh_T_bf16 + swz_64_off(rr, cc)));
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_Rk + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                    mma_m16n8k16_bf16(wk0, wk1, wk2, wk3, a0, a1, a2, a3, b0, b1, wk0, wk1, wk2, wk3);
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_Rk + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                    mma_m16n8k16_bf16(wk4, wk5, wk6, wk7, a0, a1, a2, a3, b0, b1, wk4, wk5, wk6, wk7);
                }
                const int rh = r_tile0 + gid;
                const int rl = rh + 8;
                if (rh < L) {
                    const long long row_off = chunk_vec_base + (long long)rh * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = f32x2_to_bf16x2(wk0, wk1);
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = f32x2_to_bf16x2(wk4, wk5);
                } else {
                    const long long row_off = chunk_vec_base + (long long)rh * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = 0u;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = 0u;
                }
                if (rl < L) {
                    const long long row_off = chunk_vec_base + (long long)rl * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = f32x2_to_bf16x2(wk2, wk3);
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = f32x2_to_bf16x2(wk6, wk7);
                } else {
                    const long long row_off = chunk_vec_base + (long long)rl * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c0]) = 0u;
                    *reinterpret_cast<unsigned int*>(&W_wy_buf[row_off + c1]) = 0u;
                }
            }
        }

        // 4b. 流式加载 dY_in[:, dy_half*64:+64] -> sh_dY，计算 dU_y (仅 col_half==0!) 与 dS_y
        for (int dy_half = 0; dy_half < (HEAD_DIM / 64); ++dy_half) {
            const int dy_off = dy_half * 64;
            for (int idx = tid; idx < 512; idx += 128) {
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                const void* gptr = (r < L)
                    ? (const void*)(dY_in + (((long long)b * T + t0 + r) * H + h) * HEAD_DIM + dy_off + c8)
                    : (const void*)dY_in;
                cp_async_ca_16(smem_u32(sh_dY + swz_64_off(r, c8)), gptr, (r < L) ? 16 : 0);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();

            const int c0 = dy_off + col_w + tig * 2;
            const int c1 = c0 + 8;
            // dU_y = M_qk^T @ dY (k_tile >= m_tile!) — 仅在 col_half == 0 计算一次
            if (col_half == 0) {
                #pragma unroll
                for (int m_tile = 0; m_tile < 4; ++m_tile) {
                    const int r_tile0 = m_tile * 16;
                    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
                    float du4 = 0.0f, du5 = 0.0f, du6 = 0.0f, du7 = 0.0f;
                    for (int k_tile = m_tile; k_tile < 4; ++k_tile) {
                        const int k_tile0 = k_tile * 16;
                        unsigned int a0, a1, a2, a3, b0, b1;
                        const int rr = k_tile0 + (sub & 1) * 8 + rin;
                        const int cc = r_tile0 + (sub >> 1) * 8;
                        ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(smem_u.gemm.sh_Mqk + swz_64_off(rr, cc)));
                        ldmatrix_x2_trans(b0, b1, smem_u32(sh_dY + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                        mma_m16n8k16_bf16(du0, du1, du2, du3, a0, a1, a2, a3, b0, b1, du0, du1, du2, du3);
                        ldmatrix_x2_trans(b0, b1, smem_u32(sh_dY + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                        mma_m16n8k16_bf16(du4, du5, du6, du7, a0, a1, a2, a3, b0, b1, du4, du5, du6, du7);
                    }
                    const int rh = r_tile0 + gid;
                    const int rl = rh + 8;
                    const long long row_h = chunk_vec_base + (long long)rh * HEAD_DIM;
                    const long long row_l = chunk_vec_base + (long long)rl * HEAD_DIM;
                    *reinterpret_cast<unsigned int*>(&dU_buf[row_h + c0]) = (rh < L) ? f32x2_to_bf16x2(du0, du1) : 0u;
                    *reinterpret_cast<unsigned int*>(&dU_buf[row_h + c1]) = (rh < L) ? f32x2_to_bf16x2(du4, du5) : 0u;
                    *reinterpret_cast<unsigned int*>(&dU_buf[row_l + c0]) = (rl < L) ? f32x2_to_bf16x2(du2, du3) : 0u;
                    *reinterpret_cast<unsigned int*>(&dU_buf[row_l + c1]) = (rl < L) ? f32x2_to_bf16x2(du6, du7) : 0u;
                }
            }

            // dS_y[col_half*64:+64, dy_half*64:+64] = Q_init^T @ dY
            #pragma unroll
            for (int m_tile = 0; m_tile < 4; ++m_tile) {
                const int r_tile0 = m_tile * 16;
                float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
                float ds4 = 0.0f, ds5 = 0.0f, ds6 = 0.0f, ds7 = 0.0f;
                #pragma unroll
                for (int k_tile = 0; k_tile < 4; ++k_tile) {
                    const int k_tile0 = k_tile * 16;
                    unsigned int a0, a1, a2, a3, b0, b1;
                    const int rr = k_tile0 + (sub & 1) * 8 + rin;
                    const int cc = r_tile0 + (sub >> 1) * 8;
                    ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(sh_Qi + swz_64_off(rr, cc)));
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_dY + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                    mma_m16n8k16_bf16(ds0, ds1, ds2, ds3, a0, a1, a2, a3, b0, b1, ds0, ds1, ds2, ds3);
                    ldmatrix_x2_trans(b0, b1, smem_u32(sh_dY + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                    mma_m16n8k16_bf16(ds4, ds5, ds6, ds7, a0, a1, a2, a3, b0, b1, ds4, ds5, ds6, ds7);
                }
                const int rh = col_half * 64 + r_tile0 + gid;
                const int rl = rh + 8;
                *reinterpret_cast<unsigned int*>(&dS_y_buf[ck_s_base + (long long)rh * HEAD_DIM + c0]) = f32x2_to_bf16x2(ds0, ds1);
                *reinterpret_cast<unsigned int*>(&dS_y_buf[ck_s_base + (long long)rh * HEAD_DIM + c1]) = f32x2_to_bf16x2(ds4, ds5);
                *reinterpret_cast<unsigned int*>(&dS_y_buf[ck_s_base + (long long)rl * HEAD_DIM + c0]) = f32x2_to_bf16x2(ds2, ds3);
                *reinterpret_cast<unsigned int*>(&dS_y_buf[ck_s_base + (long long)rl * HEAD_DIM + c1]) = f32x2_to_bf16x2(ds6, ds7);
            }
            __syncthreads();
        }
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

    const int col_blk = blockIdx.x;
    const int bh = blockIdx.y;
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

    if (N_c > 0) {
        const int c_last = N_c - 1;
        load_chunk_mat_swz_bf16(sh_Ke, K_end_buf + ((long long)bh * N_c + c_last) * C_MAX * HEAD_DIM, min(C, T - c_last * C), tid);
        cp_async_commit();
    }
    for (int c = N_c - 1; c >= 0; --c) {
        const int t0 = c * C;
        const int L = min(C, T - t0);
        const long long ck_base = ((long long)bh * N_c + c) * HEAD_DIM * HEAD_DIM;
        const long long vec_base = ((long long)bh * N_c + c) * C_MAX * HEAD_DIM;

        // 写 dS_next[c] (BF16) 与 sh_dS (BF16)，与 K_end[c] 预取重叠！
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

        cp_async_wait_0();
        __syncthreads();
        if (tid < HEAD_DIM) {
            sh_gl[tid] = g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + tid];
        }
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

        // sh_Ke 已读完：立即预取 K_end[c-1]，与 Reduce + Phase 2 全程重叠！
        if (c > 0) {
            load_chunk_mat_swz_bf16(sh_Ke, K_end_buf + ((long long)bh * N_c + c - 1) * C_MAX * HEAD_DIM, min(C, T - (c - 1) * C), tid);
            cp_async_commit();
        }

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

        if (c > 0) {
            cp_async_wait_1();
        } else {
            cp_async_wait_0();
        }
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
// Kernel BF16-6: 融合反向块内梯度核（片上 TC 算全部 6 个矩阵乘: dR, dA, dMqk, dQi, dKi_raw, dKe）
//   - 彻底消除 6 次 cuBLAS bmm 与 7 张 [N,64,64] HBM 缓冲 (dR, dA_mat, dMqk, dQi, dKi_raw, dKe, dY_chk)
//   - SMEM <= 48 KiB 静态（dh=64 与 dh=128 均适用，0B local spill！）
//   - ldmatrix_x4 / ldmatrix_x4_trans / ldmatrix_x2 替代标量 pack，SMEM 内逆序前缀和消除 dla 全局 RMW
// ---------------------------------------------------------------------------
#if HEAD_DIM == 64
extern "C" __global__ __launch_bounds__(128, 4) void kda_plus_bwd_intra_bf16_kernel(
#else
extern "C" __global__ __launch_bounds__(128) void kda_plus_bwd_intra_bf16_kernel(
#endif
    const unsigned short* __restrict__ q_in,
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_e,
    const float* __restrict__ beta_w,
    const unsigned char* __restrict__ reset_mask,
    const unsigned short* __restrict__ dY_in,
    const unsigned short* __restrict__ T_wy_buf,      // [BH, N_c, 64, 64] BF16
    const unsigned short* __restrict__ U_buf,         // [BH, N_c, 64, D]  BF16
    const unsigned short* __restrict__ dU_buf,        // [BH, N_c, 64, D]  BF16
    const unsigned short* __restrict__ S_chunks_buf,  // [BH, N_c, D, D]   BF16
    const unsigned short* __restrict__ dS_next_buf,   // [BH, N_c, D, D]   BF16
    const float* __restrict__ d_final_state,          // [BH, D, D]        FP32 (optional)
    const float* __restrict__ g_last_exp_buf,         // [BH, N_c, D]      FP32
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
    int has_reset,
    int has_d_final
) {
    __shared__ __align__(16) unsigned short sh_dA[64 * 64];     // 8,192 B (swz_64_off)
    __shared__ __align__(16) unsigned short sh_dMqk[64 * 64];   // 8,192 B (swz_64_off)
    __shared__ __align__(16) union {
        struct {
            unsigned short tile0[64 * 64];    // 8,192 B (T_wy / dY / dR)
            unsigned short tile1[64 * 64];    // 8,192 B (dU / U)
            unsigned short tile2[64 * 64];    // 8,192 B (dR_tmp / S_sl+dS_sl)
        } s0;                                 // 24,576 B
        struct {
            float sh_g[64][16];               // 4,096 B
            unsigned short sh_k[64][16];      // 2,048 B
            unsigned short sh_q[64][16];      // 2,048 B
            union {
                struct {
                    unsigned short sh_elo[64][16];
                    unsigned short sh_ehi[64][16];
                } off;
                float sh_alpha[64][16];
            } alpha_u;                        // 4,096 B
            union {
                unsigned short sh_dR_sl[64][16]; // 2,048 B (alive only during dv/dbw/dbe loop)
                struct {
                    unsigned short sh_row_dq[48][16];
                    unsigned short sh_row_da[48][16];
                } r;                          // 3,072 B
            } row_u;                          // 3,072 B
            unsigned short sh_col_da[48][16]; // 1,536 B
            unsigned short sh_col_dq[48][16]; // 1,536 B
            // 2. 非对角 dg_tot 用寄存器累加 ke_sum，并直接写 SMEM sh_dg (取消 8x 展开压低寄存器!)
            union {
                struct {
                    unsigned short k_hi[48][16];    // 1,536 B (only bj = 0,1,2)
                    unsigned short k_lo_be[48][16]; // 1,536 B (only bi = 1,2,3 -> tau-16)
                    unsigned short q_lo[48][16];    // 1,536 B (only bi = 1,2,3 -> tau-16)
                } mma_in;
                float sh_dg[64][16];                // 4,096 B (in-SMEM reverse cumsum!)
            } work_u;                               // 4,608 B
            struct {
                unsigned short sh_dQi[64][16]; // 2,048 B
                unsigned short sh_dKi[64][16]; // 2,048 B
                unsigned short sh_dKe[64][16]; // 2,048 B
            } mats;                            // 6,144 B
        } p1;                                 // 29,184 B
    } smem_u;                                 // total: 16384 + 29184 = 45,568 B!

    __shared__ float sh_dg_extra[16];
    __shared__ float sh_dec[6][16];
    __shared__ float sh_be[64];
    __shared__ float sh_bw[64];
    __shared__ float sh_dbe[64];
    __shared__ float sh_dbw[64];
    __shared__ unsigned char sh_seg[64];
    __shared__ unsigned char sh_r[64];
    __shared__ unsigned char sh_mono[16];
    __shared__ unsigned char sh_blk_same[4][4];
    __shared__ unsigned char sh_blk_rst[4];
    __shared__ float sh_qsum[4][16];
    __shared__ unsigned char sh_qrst[4];
    __shared__ int sh_s_last;
    __shared__ int sh_n_blks;
    __shared__ int sh_all_mono;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int sub = lane >> 3;
    const int rin = lane & 7;
    const int ldm_b_row = lane & 15;
    const int b_ldm_n = lane & 7;
    const int b_ldm_k = ((lane >> 3) & 1) * 8;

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
    const long long s_bh_base = (long long)bh * HEAD_DIM * HEAD_DIM;
    const int use_df = (has_d_final != 0 && c == N_c - 1) ? 1 : 0;
    const int col_w = wid * 16;

    // -----------------------------------------------------------------------
    // Step 0: 片上 Tensor Core 计算 dR = T_wy^T @ dU, dA = dR @ U^T, dMqk = dY @ U^T
    //   dh=64 时将完整 dR[64,64] BF16 常驻 16 个 uint32 寄存器 dR_reg[16]（零 HBM 回写！）
    // -----------------------------------------------------------------------
    unsigned int dR_reg[16];
#if HEAD_DIM == 128
    for (int idx = tid; idx < 4096; idx += 128) {
        sh_dA[idx] = (unsigned short)0;
        sh_dMqk[idx] = (unsigned short)0;
    }
    __syncthreads();
#endif
    for (int col_half = 0; col_half < (HEAD_DIM / 64); ++col_half) {
        const int f_off = col_half * 64;
        // 0a. 加载 T_wy -> tile0, dU[:, f_off:+64] -> tile1（同时初始化 sh_be/sh_bw/sh_r 于 col_half==0）
        for (int idx = tid; idx < 512; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            cp_async_ca_16(smem_u32(smem_u.s0.tile0 + swz_64_off(r, c8)),
                           (const void*)(T_wy_buf + chunk_mat_base + r * 64 + c8), 16);
            cp_async_ca_16(smem_u32(smem_u.s0.tile1 + swz_64_off(r, c8)),
                           (const void*)(dU_buf + chunk_vec_base + (long long)r * HEAD_DIM + f_off + c8), 16);
        }
        cp_async_commit();
        if (col_half == 0 && tid < 64) {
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
                sh_seg[tid] = 255;
            }
        }
        cp_async_wait_0();
        __syncthreads();

        // 0b. dR_half = T_wy^T @ dU_half (k_tile >= m_tile!) -> dR_reg + tile2
        #pragma unroll
        for (int m_tile = 0; m_tile < 4; ++m_tile) {
            const int r_tile0 = m_tile * 16;
            float dr0 = 0.0f, dr1 = 0.0f, dr2 = 0.0f, dr3 = 0.0f;
            float dr4 = 0.0f, dr5 = 0.0f, dr6 = 0.0f, dr7 = 0.0f;
            for (int k_tile = m_tile; k_tile < 4; ++k_tile) {
                const int k_tile0 = k_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                const int rr = k_tile0 + (sub & 1) * 8 + rin;
                const int cc = r_tile0 + (sub >> 1) * 8;
                ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(smem_u.s0.tile0 + swz_64_off(rr, cc)));
                ldmatrix_x2_trans(b0, b1, smem_u32(smem_u.s0.tile1 + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                mma_m16n8k16_bf16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, b0, b1, dr0, dr1, dr2, dr3);
                ldmatrix_x2_trans(b0, b1, smem_u32(smem_u.s0.tile1 + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                mma_m16n8k16_bf16(dr4, dr5, dr6, dr7, a0, a1, a2, a3, b0, b1, dr4, dr5, dr6, dr7);
            }
            const unsigned int p0 = f32x2_to_bf16x2(dr0, dr1);
            const unsigned int p1 = f32x2_to_bf16x2(dr2, dr3);
            const unsigned int p2 = f32x2_to_bf16x2(dr4, dr5);
            const unsigned int p3 = f32x2_to_bf16x2(dr6, dr7);
#if HEAD_DIM == 64
            dR_reg[m_tile * 4 + 0] = p0;
            dR_reg[m_tile * 4 + 1] = p1;
            dR_reg[m_tile * 4 + 2] = p2;
            dR_reg[m_tile * 4 + 3] = p3;
#else
            (void)dR_reg;
#endif
            const int rh = r_tile0 + gid;
            const int rl = rh + 8;
            const int c0 = col_w + tig * 2;
            const int c1 = c0 + 8;
            *reinterpret_cast<unsigned int*>(&smem_u.s0.tile2[swz_64_off(rh, c0)]) = p0;
            *reinterpret_cast<unsigned int*>(&smem_u.s0.tile2[swz_64_off(rl, c0)]) = p1;
            *reinterpret_cast<unsigned int*>(&smem_u.s0.tile2[swz_64_off(rh, c1)]) = p2;
            *reinterpret_cast<unsigned int*>(&smem_u.s0.tile2[swz_64_off(rl, c1)]) = p3;
        }
        __syncthreads();

        // 0c. 加载 U_half -> tile0, dY_half -> tile1
        for (int idx = tid; idx < 512; idx += 128) {
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            cp_async_ca_16(smem_u32(smem_u.s0.tile0 + swz_64_off(r, c8)),
                           (const void*)(U_buf + chunk_vec_base + (long long)r * HEAD_DIM + f_off + c8), 16);
            const void* gy_ptr = (r < L)
                ? (const void*)(dY_in + (((long long)b * T + t0 + r) * H + h) * HEAD_DIM + f_off + c8)
                : (const void*)dY_in;
            cp_async_ca_16(smem_u32(smem_u.s0.tile1 + swz_64_off(r, c8)), gy_ptr, (r < L) ? 16 : 0);
        }
        cp_async_commit();
        cp_async_wait_0();
        __syncthreads();

        // 0d. sh_dA += dR @ U^T, sh_dMqk += dY @ U^T (仅计算下三角 m_tile >= wid!)
        for (int m_tile = wid; m_tile < 4; ++m_tile) {
            const int r_tile0 = m_tile * 16;
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float da4 = 0.0f, da5 = 0.0f, da6 = 0.0f, da7 = 0.0f;
            float dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f, dq3 = 0.0f;
            float dq4 = 0.0f, dq5 = 0.0f, dq6 = 0.0f, dq7 = 0.0f;
            #pragma unroll
            for (int k_tile = 0; k_tile < 4; ++k_tile) {
                const int k0 = k_tile * 16;
                const int rr = r_tile0 + (sub & 1) * 8 + rin;
                const int cc = k0 + (sub >> 1) * 8;
                unsigned int ar0, ar1, ar2, ar3, ay0, ay1, ay2, ay3, b0, b1;
                ldmatrix_x4(ar0, ar1, ar2, ar3, smem_u32(smem_u.s0.tile2 + swz_64_off(rr, cc)));
                ldmatrix_x4(ay0, ay1, ay2, ay3, smem_u32(smem_u.s0.tile1 + swz_64_off(rr, cc)));
                ldmatrix_x2(b0, b1, smem_u32(smem_u.s0.tile0 + swz_64_off(col_w + b_ldm_n, k0 + b_ldm_k)));
                mma_m16n8k16_bf16(da0, da1, da2, da3, ar0, ar1, ar2, ar3, b0, b1, da0, da1, da2, da3);
                mma_m16n8k16_bf16(dq0, dq1, dq2, dq3, ay0, ay1, ay2, ay3, b0, b1, dq0, dq1, dq2, dq3);
                ldmatrix_x2(b0, b1, smem_u32(smem_u.s0.tile0 + swz_64_off(col_w + 8 + b_ldm_n, k0 + b_ldm_k)));
                mma_m16n8k16_bf16(da4, da5, da6, da7, ar0, ar1, ar2, ar3, b0, b1, da4, da5, da6, da7);
                mma_m16n8k16_bf16(dq4, dq5, dq6, dq7, ay0, ay1, ay2, ay3, b0, b1, dq4, dq5, dq6, dq7);
            }
            const int rh = r_tile0 + gid;
            const int rl = rh + 8;
            const int c0 = col_w + tig * 2;
            const int c1 = c0 + 8;
#if HEAD_DIM == 64
            *reinterpret_cast<unsigned int*>(&sh_dA[swz_64_off(rh, c0)]) = f32x2_to_bf16x2(da0, da1);
            *reinterpret_cast<unsigned int*>(&sh_dA[swz_64_off(rh, c1)]) = f32x2_to_bf16x2(da4, da5);
            *reinterpret_cast<unsigned int*>(&sh_dA[swz_64_off(rl, c0)]) = f32x2_to_bf16x2(da2, da3);
            *reinterpret_cast<unsigned int*>(&sh_dA[swz_64_off(rl, c1)]) = f32x2_to_bf16x2(da6, da7);
            *reinterpret_cast<unsigned int*>(&sh_dMqk[swz_64_off(rh, c0)]) = f32x2_to_bf16x2(dq0, dq1);
            *reinterpret_cast<unsigned int*>(&sh_dMqk[swz_64_off(rh, c1)]) = f32x2_to_bf16x2(dq4, dq5);
            *reinterpret_cast<unsigned int*>(&sh_dMqk[swz_64_off(rl, c0)]) = f32x2_to_bf16x2(dq2, dq3);
            *reinterpret_cast<unsigned int*>(&sh_dMqk[swz_64_off(rl, c1)]) = f32x2_to_bf16x2(dq6, dq7);
#else
            auto add_bf16x2 = [](unsigned short* ptr, float lo, float hi) {
                const unsigned int old = *reinterpret_cast<const unsigned int*>(ptr);
                const float o0 = bf16_to_f32((unsigned short)(old & 0xffffu));
                const float o1 = bf16_to_f32((unsigned short)(old >> 16));
                *reinterpret_cast<unsigned int*>(ptr) = f32x2_to_bf16x2(o0 + lo, o1 + hi);
            };
            add_bf16x2(&sh_dA[swz_64_off(rh, c0)], da0, da1);
            add_bf16x2(&sh_dA[swz_64_off(rh, c1)], da4, da5);
            add_bf16x2(&sh_dA[swz_64_off(rl, c0)], da2, da3);
            add_bf16x2(&sh_dA[swz_64_off(rl, c1)], da6, da7);
            add_bf16x2(&sh_dMqk[swz_64_off(rh, c0)], dq0, dq1);
            add_bf16x2(&sh_dMqk[swz_64_off(rh, c1)], dq4, dq5);
            add_bf16x2(&sh_dMqk[swz_64_off(rl, c0)], dq2, dq3);
            add_bf16x2(&sh_dMqk[swz_64_off(rl, c1)], dq6, dq7);
#endif
        }
        __syncthreads();
    }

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
            unsigned char br = 0;
            const int r0 = bi * 16;
            const int r1 = min(L, r0 + 16);
            for (int tau = r0; tau < r1; ++tau) br |= sh_r[tau];
            sh_blk_rst[bi] = br;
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

    float (*const sh_g)[16] = smem_u.p1.sh_g;
    unsigned short (*const sh_k)[16] = smem_u.p1.sh_k;
    unsigned short (*const sh_q)[16] = smem_u.p1.sh_q;
    unsigned short (*const sh_elo)[16] = smem_u.p1.alpha_u.off.sh_elo;
    unsigned short (*const sh_ehi)[16] = smem_u.p1.alpha_u.off.sh_ehi;
    float (*const sh_alpha)[16] = smem_u.p1.alpha_u.sh_alpha;
    unsigned short (*const sh_dR_sl)[16] = smem_u.p1.row_u.sh_dR_sl;
    unsigned short (*const sh_row_dq)[16] = smem_u.p1.row_u.r.sh_row_dq;
    unsigned short (*const sh_row_da)[16] = smem_u.p1.row_u.r.sh_row_da;
    unsigned short (*const sh_col_da)[16] = smem_u.p1.sh_col_da;
    unsigned short (*const sh_col_dq)[16] = smem_u.p1.sh_col_dq;
    unsigned short (*const sh_dQi)[16] = smem_u.p1.mats.sh_dQi;
    unsigned short (*const sh_dKi)[16] = smem_u.p1.mats.sh_dKi;
    unsigned short (*const sh_dKe)[16] = smem_u.p1.mats.sh_dKe;
    float (*const sh_dg)[16] = smem_u.p1.work_u.sh_dg;

    for (int d_base = 0; d_base < HEAD_DIM; d_base += 16) {
        const int d_glb = d_base + d_loc;

        // -------------------------------------------------------------------
        // Step A: 用 smem_u.s0 (24 KiB) 临时算本 16 列切片的 dQi, dKi_raw, dKe, dg_extra 与 dR_sl
        //   每 warp 负责 m_tile = wid (16 行 × 16 列)，结果 24 寄存器零 FP32 SMEM 累加！
        // -------------------------------------------------------------------
        {
            float dqi0 = 0.0f, dqi1 = 0.0f, dqi2 = 0.0f, dqi3 = 0.0f;
            float dqi4 = 0.0f, dqi5 = 0.0f, dqi6 = 0.0f, dqi7 = 0.0f;
            float dki0 = 0.0f, dki1 = 0.0f, dki2 = 0.0f, dki3 = 0.0f;
            float dki4 = 0.0f, dki5 = 0.0f, dki6 = 0.0f, dki7 = 0.0f;
            float dke0 = 0.0f, dke1 = 0.0f, dke2 = 0.0f, dke3 = 0.0f;
            float dke4 = 0.0f, dke5 = 0.0f, dke6 = 0.0f, dke7 = 0.0f;
            float my_full_p = 0.0f;
            unsigned short* const sh_S_sl = smem_u.s0.tile2;          // [16, 64] (2,048 B)
            unsigned short* const sh_dS_sl = smem_u.s0.tile2 + 1024;  // [16, 64] (2,048 B)

            for (int f_half = 0; f_half < (HEAD_DIM / 64); ++f_half) {
                const int f_off = f_half * 64;
                // A1. 加载 S_chunks[d_base:+16, f_off:+64], dS_next[...], dY[:, f_off:+64], U[:, f_off:+64]
                {
                    const int r = tid >> 3;
                    const int c8 = (tid & 7) << 3;
                    cp_async_ca_16(smem_u32(sh_S_sl + swz_64_off(r, c8)),
                                   (const void*)(S_chunks_buf + ck_s_base + (long long)(d_base + r) * HEAD_DIM + f_off + c8), 16);
                    if (!use_df) {
                        cp_async_ca_16(smem_u32(sh_dS_sl + swz_64_off(r, c8)),
                                       (const void*)(dS_next_buf + ck_s_base + (long long)(d_base + r) * HEAD_DIM + f_off + c8), 16);
                    } else {
                        const long long base_f = s_bh_base + (long long)(d_base + r) * HEAD_DIM + f_off + c8;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sh_dS_sl[swz_64_off(r, c8 + j)] = f32_to_bf16(d_final_state[base_f + j]);
                        }
                    }
                }
                for (int idx = tid; idx < 512; idx += 128) {
                    const int r = idx >> 3;
                    const int c8 = (idx & 7) << 3;
                    const void* gy_ptr = (r < L)
                        ? (const void*)(dY_in + (((long long)b * T + t0 + r) * H + h) * HEAD_DIM + f_off + c8)
                        : (const void*)dY_in;
                    cp_async_ca_16(smem_u32(smem_u.s0.tile0 + swz_64_off(r, c8)), gy_ptr, (r < L) ? 16 : 0);
                    cp_async_ca_16(smem_u32(smem_u.s0.tile1 + swz_64_off(r, c8)),
                                   (const void*)(U_buf + chunk_vec_base + (long long)r * HEAD_DIM + f_off + c8), 16);
                }
                cp_async_commit();
                cp_async_wait_0();
                __syncthreads();

                // A2. 累计 dg_last_extra (16 行 × 8 线程/行)
                if (s_last == 0) {
                    const int row_p = tid >> 3; // 0..15
                    const int c8 = (tid & 7) << 3;
                    float acc_p = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int off_swz = swz_64_off(row_p, c8 + j);
                        acc_p += bf16_to_f32(sh_S_sl[off_swz]) * bf16_to_f32(sh_dS_sl[off_swz]);
                    }
                    acc_p += __shfl_xor_sync(0xffffffffu, acc_p, 4);
                    acc_p += __shfl_xor_sync(0xffffffffu, acc_p, 2);
                    acc_p += __shfl_xor_sync(0xffffffffu, acc_p, 1);
                    if ((tid & 7) == 0) my_full_p += acc_p;
                }

                // A3. warp wid 算 m_tile = wid 的 dQi += dY @ S_sl^T; dKe += U @ dS_sl^T (use_df 时改为精确 FP32!)
                const int m0 = wid * 16;
                if (!use_df) {
                    #pragma unroll
                    for (int k_tile = 0; k_tile < 4; ++k_tile) {
                        const int k0 = k_tile * 16;
                        const int rr = m0 + (sub & 1) * 8 + rin;
                        const int cc = k0 + (sub >> 1) * 8;
                        unsigned int ay0, ay1, ay2, ay3, au0, au1, au2, au3, bs0, bs1, bd0, bd1;
                        ldmatrix_x4(ay0, ay1, ay2, ay3, smem_u32(smem_u.s0.tile0 + swz_64_off(rr, cc)));
                        ldmatrix_x4(au0, au1, au2, au3, smem_u32(smem_u.s0.tile1 + swz_64_off(rr, cc)));
                        ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(b_ldm_n, k0 + b_ldm_k)));
                        ldmatrix_x2(bd0, bd1, smem_u32(sh_dS_sl + swz_64_off(b_ldm_n, k0 + b_ldm_k)));
                        mma_m16n8k16_bf16(dqi0, dqi1, dqi2, dqi3, ay0, ay1, ay2, ay3, bs0, bs1, dqi0, dqi1, dqi2, dqi3);
                        mma_m16n8k16_bf16(dke0, dke1, dke2, dke3, au0, au1, au2, au3, bd0, bd1, dke0, dke1, dke2, dke3);
                        ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(8 + b_ldm_n, k0 + b_ldm_k)));
                        ldmatrix_x2(bd0, bd1, smem_u32(sh_dS_sl + swz_64_off(8 + b_ldm_n, k0 + b_ldm_k)));
                        mma_m16n8k16_bf16(dqi4, dqi5, dqi6, dqi7, ay0, ay1, ay2, ay3, bs0, bs1, dqi4, dqi5, dqi6, dqi7);
                        mma_m16n8k16_bf16(dke4, dke5, dke6, dke7, au0, au1, au2, au3, bd0, bd1, dke4, dke5, dke6, dke7);
                    }
                } else {
                    #pragma unroll
                    for (int k_tile = 0; k_tile < 4; ++k_tile) {
                        const int k0 = k_tile * 16;
                        const int rr = m0 + (sub & 1) * 8 + rin;
                        const int cc = k0 + (sub >> 1) * 8;
                        unsigned int ay0, ay1, ay2, ay3, bs0, bs1;
                        ldmatrix_x4(ay0, ay1, ay2, ay3, smem_u32(smem_u.s0.tile0 + swz_64_off(rr, cc)));
                        ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(b_ldm_n, k0 + b_ldm_k)));
                        mma_m16n8k16_bf16(dqi0, dqi1, dqi2, dqi3, ay0, ay1, ay2, ay3, bs0, bs1, dqi0, dqi1, dqi2, dqi3);
                        ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(8 + b_ldm_n, k0 + b_ldm_k)));
                        mma_m16n8k16_bf16(dqi4, dqi5, dqi6, dqi7, ay0, ay1, ay2, ay3, bs0, bs1, dqi4, dqi5, dqi6, dqi7);
                    }
                    // 精确 FP32 dKe[m0:+16, 0:16]（仅在 has_d_final && c == N_c-1 触发，正常训练零开销！）
                    const int rh_ = m0 + gid, rl_ = rh_ + 8, c0_ = tig * 2, c1_ = c0_ + 8;
                    for (int f = 0; f < 64; ++f) {
                        const float u_h = bf16_to_f32(smem_u.s0.tile1[swz_64_off(rh_, f)]);
                        const float u_l = bf16_to_f32(smem_u.s0.tile1[swz_64_off(rl_, f)]);
                        const float df0 = d_final_state[s_bh_base + (long long)(d_base + c0_) * HEAD_DIM + f_off + f];
                        const float df1 = d_final_state[s_bh_base + (long long)(d_base + c0_ + 1) * HEAD_DIM + f_off + f];
                        const float df2 = d_final_state[s_bh_base + (long long)(d_base + c1_) * HEAD_DIM + f_off + f];
                        const float df3 = d_final_state[s_bh_base + (long long)(d_base + c1_ + 1) * HEAD_DIM + f_off + f];
                        dke0 += u_h * df0; dke1 += u_h * df1; dke4 += u_h * df2; dke5 += u_h * df3;
                        dke2 += u_l * df0; dke3 += u_l * df1; dke6 += u_l * df2; dke7 += u_l * df3;
                    }
                }
                __syncthreads();

                // A4. 准备 dR_f 进 tile0（dh=64 直接从 dR_reg 写；dh=128 从 T_wy^T @ dU_f 计算）
#if HEAD_DIM == 64
                #pragma unroll
                for (int m_tile = 0; m_tile < 4; ++m_tile) {
                    const int rh = m_tile * 16 + gid;
                    const int rl = rh + 8;
                    const int c0 = col_w + tig * 2;
                    const int c1 = c0 + 8;
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rh, c0)]) = dR_reg[m_tile * 4 + 0];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rl, c0)]) = dR_reg[m_tile * 4 + 1];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rh, c1)]) = dR_reg[m_tile * 4 + 2];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rl, c1)]) = dR_reg[m_tile * 4 + 3];
                }
                __syncthreads();
#else
                for (int idx = tid; idx < 512; idx += 128) {
                    const int r = idx >> 3;
                    const int c8 = (idx & 7) << 3;
                    cp_async_ca_16(smem_u32(smem_u.s0.tile0 + swz_64_off(r, c8)),
                                   (const void*)(T_wy_buf + chunk_mat_base + r * 64 + c8), 16);
                    cp_async_ca_16(smem_u32(smem_u.s0.tile1 + swz_64_off(r, c8)),
                                   (const void*)(dU_buf + chunk_vec_base + (long long)r * HEAD_DIM + f_off + c8), 16);
                }
                cp_async_commit();
                cp_async_wait_0();
                __syncthreads();
                unsigned int drf[16];
                #pragma unroll
                for (int m_tile = 0; m_tile < 4; ++m_tile) {
                    const int r_tile0 = m_tile * 16;
                    float dr0 = 0.0f, dr1 = 0.0f, dr2 = 0.0f, dr3 = 0.0f;
                    float dr4 = 0.0f, dr5 = 0.0f, dr6 = 0.0f, dr7 = 0.0f;
                    for (int k_tile = m_tile; k_tile < 4; ++k_tile) {
                        const int k_tile0 = k_tile * 16;
                        unsigned int a0, a1, a2, a3, b0, b1;
                        const int rr = k_tile0 + (sub & 1) * 8 + rin;
                        const int cc = r_tile0 + (sub >> 1) * 8;
                        ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(smem_u.s0.tile0 + swz_64_off(rr, cc)));
                        ldmatrix_x2_trans(b0, b1, smem_u32(smem_u.s0.tile1 + swz_64_off(k_tile0 + ldm_b_row, col_w)));
                        mma_m16n8k16_bf16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, b0, b1, dr0, dr1, dr2, dr3);
                        ldmatrix_x2_trans(b0, b1, smem_u32(smem_u.s0.tile1 + swz_64_off(k_tile0 + ldm_b_row, col_w + 8)));
                        mma_m16n8k16_bf16(dr4, dr5, dr6, dr7, a0, a1, a2, a3, b0, b1, dr4, dr5, dr6, dr7);
                    }
                    drf[m_tile * 4 + 0] = f32x2_to_bf16x2(dr0, dr1);
                    drf[m_tile * 4 + 1] = f32x2_to_bf16x2(dr2, dr3);
                    drf[m_tile * 4 + 2] = f32x2_to_bf16x2(dr4, dr5);
                    drf[m_tile * 4 + 3] = f32x2_to_bf16x2(dr6, dr7);
                }
                __syncthreads();
                #pragma unroll
                for (int m_tile = 0; m_tile < 4; ++m_tile) {
                    const int rh = m_tile * 16 + gid;
                    const int rl = rh + 8;
                    const int c0 = col_w + tig * 2;
                    const int c1 = c0 + 8;
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rh, c0)]) = drf[m_tile * 4 + 0];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rl, c0)]) = drf[m_tile * 4 + 1];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rh, c1)]) = drf[m_tile * 4 + 2];
                    *reinterpret_cast<unsigned int*>(&smem_u.s0.tile0[swz_64_off(rl, c1)]) = drf[m_tile * 4 + 3];
                }
                __syncthreads();
#endif

                // A5. warp wid 算 m_tile = wid 的 dKi_raw += dR_f @ S_sl^T
                #pragma unroll
                for (int k_tile = 0; k_tile < 4; ++k_tile) {
                    const int k0 = k_tile * 16;
                    const int rr = m0 + (sub & 1) * 8 + rin;
                    const int cc = k0 + (sub >> 1) * 8;
                    unsigned int ar0, ar1, ar2, ar3, bs0, bs1;
                    ldmatrix_x4(ar0, ar1, ar2, ar3, smem_u32(smem_u.s0.tile0 + swz_64_off(rr, cc)));
                    ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(b_ldm_n, k0 + b_ldm_k)));
                    mma_m16n8k16_bf16(dki0, dki1, dki2, dki3, ar0, ar1, ar2, ar3, bs0, bs1, dki0, dki1, dki2, dki3);
                    ldmatrix_x2(bs0, bs1, smem_u32(sh_S_sl + swz_64_off(8 + b_ldm_n, k0 + b_ldm_k)));
                    mma_m16n8k16_bf16(dki4, dki5, dki6, dki7, ar0, ar1, ar2, ar3, bs0, bs1, dki4, dki5, dki6, dki7);
                }
                __syncthreads();

                // A6. 将本 d_base 切片对应的 dR_sl[64][16] 暂存入 sh_dR_sl（必须等 tile0 读完，注意 row_u 别名 tile0!）
                //     改为先存在 dR_reg（dh=64）或直接写入 sh_dR_sl 在 s0 阶段结束之后！
            }

            // 注意：先将 dQi/dKi/dKe 与 sh_dg_extra 暂存到各自寄存器，等 __syncthreads() 后再写入 smem_u.p1 (避免与 smem_u.s0 冲突!)
            // 实际上 smem_u.p1.d_u 处于 byte offset 24576..30720，与 smem_u.s0 (0..24576) 100% 不重叠！！
            // 双重确认：sh_g(4096)+sh_k(2048)+sh_q(2048)+alpha_u(4096)+row_u(3072)+col_da(1536)+col_dq(1536)+work_u(4608) = 23,040 B!
            // 而 d_u 位于 offset 23,040..29,184，注意 smem_u.s0 占 0..24,576，所以必须先 __syncthreads()!
            __syncthreads();
            {
                const int rh = wid * 16 + gid;
                const int rl = rh + 8;
                const int c0 = tig * 2;
                const int c1 = c0 + 8;
                *reinterpret_cast<unsigned int*>(&sh_dQi[rh][c0]) = f32x2_to_bf16x2(dqi0, dqi1);
                *reinterpret_cast<unsigned int*>(&sh_dQi[rh][c1]) = f32x2_to_bf16x2(dqi4, dqi5);
                *reinterpret_cast<unsigned int*>(&sh_dQi[rl][c0]) = f32x2_to_bf16x2(dqi2, dqi3);
                *reinterpret_cast<unsigned int*>(&sh_dQi[rl][c1]) = f32x2_to_bf16x2(dqi6, dqi7);
                *reinterpret_cast<unsigned int*>(&sh_dKi[rh][c0]) = f32x2_to_bf16x2(dki0, dki1);
                *reinterpret_cast<unsigned int*>(&sh_dKi[rh][c1]) = f32x2_to_bf16x2(dki4, dki5);
                *reinterpret_cast<unsigned int*>(&sh_dKi[rl][c0]) = f32x2_to_bf16x2(dki2, dki3);
                *reinterpret_cast<unsigned int*>(&sh_dKi[rl][c1]) = f32x2_to_bf16x2(dki6, dki7);
                *reinterpret_cast<unsigned int*>(&sh_dKe[rh][c0]) = f32x2_to_bf16x2(dke0, dke1);
                *reinterpret_cast<unsigned int*>(&sh_dKe[rh][c1]) = f32x2_to_bf16x2(dke4, dke5);
                *reinterpret_cast<unsigned int*>(&sh_dKe[rl][c0]) = f32x2_to_bf16x2(dke2, dke3);
                *reinterpret_cast<unsigned int*>(&sh_dKe[rl][c1]) = f32x2_to_bf16x2(dke6, dke7);
            }
            if ((tid & 7) == 0) {
                sh_dg_extra[tid >> 3] = (s_last == 0)
                    ? (g_last_exp_buf[((long long)bh * N_c + c) * HEAD_DIM + d_base + (tid >> 3)] * my_full_p)
                    : 0.0f;
            }
            __syncthreads();
        }

        // 将 dR_sl[64][16] 写入 sh_dR_sl (row_u 现已安全归属 smem_u.p1!)
#if HEAD_DIM == 64
        if (wid == (d_base >> 4)) {
            #pragma unroll
            for (int m_tile = 0; m_tile < 4; ++m_tile) {
                const int rh = m_tile * 16 + gid;
                const int rl = rh + 8;
                const int c0 = tig * 2;
                const int c1 = c0 + 8;
                *reinterpret_cast<unsigned int*>(&sh_dR_sl[rh][c0]) = dR_reg[m_tile * 4 + 0];
                *reinterpret_cast<unsigned int*>(&sh_dR_sl[rl][c0]) = dR_reg[m_tile * 4 + 1];
                *reinterpret_cast<unsigned int*>(&sh_dR_sl[rh][c1]) = dR_reg[m_tile * 4 + 2];
                *reinterpret_cast<unsigned int*>(&sh_dR_sl[rl][c1]) = dR_reg[m_tile * 4 + 3];
            }
        }
        __syncthreads();
#else
        // dh=128: 由 T_wy^T @ dU[:, d_base:+16] 直接算 64x16 -> sh_dR_sl (复用 sh_g/sh_k/sh_q 暂存 T_wy/dU!)
        {
            unsigned short* const tmp_T = reinterpret_cast<unsigned short*>(smem_u.s0.tile0); // 8K
            unsigned short* const tmp_dU = reinterpret_cast<unsigned short*>(smem_u.s0.tile1); // 2K
            for (int idx = tid; idx < 512; idx += 128) {
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                cp_async_ca_16(smem_u32(tmp_T + swz_64_off(r, c8)),
                               (const void*)(T_wy_buf + chunk_mat_base + r * 64 + c8), 16);
            }
            if (tid < 128) {
                const int r = tid >> 1;
                const int c8 = (tid & 1) << 3;
                cp_async_ca_16(smem_u32(&tmp_dU[r * 16 + c8]),
                               (const void*)(dU_buf + chunk_vec_base + (long long)r * HEAD_DIM + d_base + c8), 16);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();
            // 4 warps 各负责 1 个 m_tile = wid (16 rows x 16 cols)
            const int m0 = wid * 16;
            float dr0 = 0.0f, dr1 = 0.0f, dr2 = 0.0f, dr3 = 0.0f;
            float dr4 = 0.0f, dr5 = 0.0f, dr6 = 0.0f, dr7 = 0.0f;
            for (int k_tile = wid; k_tile < 4; ++k_tile) {
                const int k0 = k_tile * 16;
                unsigned int a0, a1, a2, a3, b0, b1;
                ldmatrix_x4_trans(a0, a2, a1, a3, smem_u32(tmp_T + swz_64_off(k0 + (sub & 1) * 8 + rin, m0 + (sub >> 1) * 8)));
                ldmatrix_x2_trans(b0, b1, smem_u32(&tmp_dU[(k0 + ldm_b_row) * 16]));
                mma_m16n8k16_bf16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, b0, b1, dr0, dr1, dr2, dr3);
                ldmatrix_x2_trans(b0, b1, smem_u32(&tmp_dU[(k0 + ldm_b_row) * 16 + 8]));
                mma_m16n8k16_bf16(dr4, dr5, dr6, dr7, a0, a1, a2, a3, b0, b1, dr4, dr5, dr6, dr7);
            }
            __syncthreads();
            const int rh = m0 + gid, rl = rh + 8, c0 = tig * 2, c1 = c0 + 8;
            *reinterpret_cast<unsigned int*>(&sh_dR_sl[rh][c0]) = f32x2_to_bf16x2(dr0, dr1);
            *reinterpret_cast<unsigned int*>(&sh_dR_sl[rh][c1]) = f32x2_to_bf16x2(dr4, dr5);
            *reinterpret_cast<unsigned int*>(&sh_dR_sl[rl][c0]) = f32x2_to_bf16x2(dr2, dr3);
            *reinterpret_cast<unsigned int*>(&sh_dR_sl[rl][c1]) = f32x2_to_bf16x2(dr6, dr7);
            __syncthreads();
        }
#endif

        // -------------------------------------------------------------------
        // Step B: 原块内梯度逻辑（升级 BF16 sh_k/sh_q + ldmatrix swizzled sh_dA/sh_dMqk + SMEM 逆序前缀和）
        // -------------------------------------------------------------------
        float my_la[8];
        if (tid < 16) sh_mono[tid] = 1;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
                const float la_v = log_alpha[elem_idx];
                my_la[s] = la_v;
                sh_g[tau][d_loc] = la_v;
                sh_k[tau][d_loc] = k_in[elem_idx];
                sh_q[tau][d_loc] = q_in[elem_idx];
            } else {
                my_la[s] = 0.0f;
            }
        }
        __syncthreads();

        // 4-way 并行分段前缀和 (tid < 64: 4 组 × 16 列，16 步代替 64 步!)
        if (tid < 64) {
            const int q_id = tid >> 4;
            const int col = tid & 15;
            const int r0 = q_id * 16;
            const int r1 = min(L, r0 + 16);
            float g_acc = 0.0f;
            int mono = 1;
            unsigned char q_has_r = 0;
            if (!has_reset) {
                for (int tau = r0; tau < r1; ++tau) {
                    const float la = sh_g[tau][col];
                    if (la > 0.0f) mono = 0;
                    g_acc += la;
                    sh_g[tau][col] = g_acc;
                }
            } else {
                for (int tau = r0; tau < r1; ++tau) {
                    if (sh_r[tau] != 0) {
                        g_acc = 0.0f;
                        q_has_r = 1;
                    } else {
                        const float la = sh_g[tau][col];
                        if (la > 0.0f) mono = 0;
                        g_acc += la;
                    }
                    sh_g[tau][col] = g_acc;
                }
            }
            sh_qsum[q_id][col] = g_acc;
            if (col == 0) sh_qrst[q_id] = q_has_r;
            if (!mono) sh_mono[col] = 0;
        }
        __syncthreads();
        if (tid < 64) {
            const int q_id = tid >> 4;
            const int col = tid & 15;
            const int r0 = q_id * 16;
            const int r1 = min(L, r0 + 16);
            if (!has_reset) {
                float off_q = 0.0f;
                for (int pq = 0; pq < q_id; ++pq) off_q += sh_qsum[pq][col];
                if (q_id > 0) {
                    for (int tau = r0; tau < r1; ++tau) sh_g[tau][col] += off_q;
                }
            } else if (q_id > 0) {
                float off_q = 0.0f;
                for (int pq = q_id - 1; pq >= 0; --pq) {
                    off_q += sh_qsum[pq][col];
                    if (sh_qrst[pq] != 0) break;
                }
                for (int tau = r0; tau < r1; ++tau) {
                    if (sh_r[tau] != 0) break;
                    sh_g[tau][col] += off_q;
                }
            }
        }
        __syncthreads();
        if (tid < 96) {
            const int p_id = tid >> 4; // 0..5
            const int col = tid & 15;
            const int bi = (p_id == 0) ? 1 : ((p_id <= 2) ? 2 : 3);
            const int bj = (p_id == 0) ? 0 : ((p_id <= 2) ? (p_id - 1) : (p_id - 3));
            if (bi < n_blks) {
                const float g_s = sh_g[bi * 16][col];
                const float g_e = sh_g[bj * 16 + 15][col];
                sh_dec[p_id][col] = (sh_blk_same[bi][bj] && sh_mono[col]) ? expf(g_s - g_e) : 0.0f;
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

        // 预计算 k_hi[0:48], k_lo_be[0:48], q_lo[0:48], sh_elo, sh_ehi 并融合 dv, dbeta_w, dbeta_e(vp + v_hat_init)
        for (int tau_blk = 0; tau_blk < C_MAX; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            float dbw_c = 0.0f;
            float dbe_c = 0.0f;
            if (tau < L) {
                const float g_tau = sh_g[tau][d_loc];
                const int bi = tau >> 4;
                const int s0_bi = bi * 16;
                const int s1_bi = min(L, s0_bi + 16) - 1;
                const float elo = expf(g_tau - sh_g[s0_bi][d_loc]);
                const float ehi = expf(sh_g[s1_bi][d_loc] - g_tau);
                const float k_val = bf16_to_f32(sh_k[tau][d_loc]);
                const float q_val = bf16_to_f32(sh_q[tau][d_loc]);
                const float be = sh_be[tau];
                const float bw = sh_bw[tau];
                sh_elo[tau][d_loc] = f32_to_bf16(elo);
                sh_ehi[tau][d_loc] = f32_to_bf16(ehi);
                if (tau < 48) smem_u.p1.work_u.mma_in.k_hi[tau][d_loc] = f32_to_bf16(ehi * k_val);
                if (tau >= 16) {
                    smem_u.p1.work_u.mma_in.k_lo_be[tau - 16][d_loc] = f32_to_bf16(be * elo * k_val);
                    smem_u.p1.work_u.mma_in.q_lo[tau - 16][d_loc] = f32_to_bf16(elo * q_val);
                }

                const int t = t0 + tau;
                const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
                const float dr = bf16_to_f32(sh_dR_sl[tau][d_loc]);
                const float v_val = bf16_to_f32(v_in[elem_idx]);
                dv_out[elem_idx] = f32_to_bf16(bw * dr);
                dbw_c = v_val * dr;
                dbe_c = 0.0f;
                if (sh_seg[tau] == 0) {
                    const float k_init_d = expf(g_tau) * k_val;
                    const float dki_raw = bf16_to_f32(sh_dKi[tau][d_loc]);
                    dbe_c -= k_init_d * dki_raw;
                }
            } else {
                sh_elo[tau][d_loc] = (unsigned short)0;
                sh_ehi[tau][d_loc] = (unsigned short)0;
                if (tau < 48) smem_u.p1.work_u.mma_in.k_hi[tau][d_loc] = (unsigned short)0;
                if (tau >= 16) {
                    smem_u.p1.work_u.mma_in.k_lo_be[tau - 16][d_loc] = (unsigned short)0;
                    smem_u.p1.work_u.mma_in.q_lo[tau - 16][d_loc] = (unsigned short)0;
                }
            }
            dbw_c = half_warp_sum_16(dbw_c, half_mask);
            dbe_c = half_warp_sum_16(dbe_c, half_mask);
            if (tau < L && d_loc == 0) {
                sh_dbw[tau] += dbw_c;
                sh_dbe[tau] += dbe_c;
            }
        }
        __syncthreads();

        // 4-warp 均衡 Tensor Core mma.m16n8k16 非对角 16x16 块（全部升级 ldmatrix!）
        // 注意: sh_dR_sl 此刻已死，可安全覆写 sh_row_dq / sh_row_da!
        {
            const int d0 = tig << 1;
            const int d1 = d0 + 8;
            if (wid == 0) {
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
                            const int rr = 48 + (sub & 1) * 8 + rin;
                            const int cc = bj * 16 + (sub >> 1) * 8;
                            unsigned int aq0, aq1, aq2, aq3, aa0, aa1, aa2, aa3, b0, b1;
                            ldmatrix_x4(aq0, aq1, aq2, aq3, smem_u32(sh_dMqk + swz_64_off(rr, cc)));
                            ldmatrix_x4(aa0, aa1, aa2, aa3, smem_u32(sh_dA + swz_64_off(rr, cc)));
                            float t0_, t1_, t2_, t3_;
                            ldmatrix_x2_trans(b0, b1, smem_u32(&smem_u.p1.work_u.mma_in.k_hi[bj * 16 + ldm_b_row][0]));
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rdq0 += t0_ * f0; rdq1 += t1_ * f1; rdq2 += t2_ * f2; rdq3 += t3_ * f3;
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rda0 -= t0_ * f0; rda1 -= t1_ * f1; rda2 -= t2_ * f2; rda3 -= t3_ * f3;
                            ldmatrix_x2_trans(b0, b1, smem_u32(&smem_u.p1.work_u.mma_in.k_hi[bj * 16 + ldm_b_row][8]));
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rdq4 += t0_ * f4; rdq5 += t1_ * f5; rdq6 += t2_ * f6; rdq7 += t3_ * f7;
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                            rda4 -= t0_ * f4; rda5 -= t1_ * f5; rda6 -= t2_ * f6; rda7 -= t3_ * f7;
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
                                const int rr = bi * 16 + (sub & 1) * 8 + rin;
                                const int cc = bj * 16 + (sub >> 1) * 8;
                                unsigned int aq0, aq1, aq2, aq3, aa0, aa1, aa2, aa3, b0, b1;
                                ldmatrix_x4(aq0, aq1, aq2, aq3, smem_u32(sh_dMqk + swz_64_off(rr, cc)));
                                ldmatrix_x4(aa0, aa1, aa2, aa3, smem_u32(sh_dA + swz_64_off(rr, cc)));
                                float t0_, t1_, t2_, t3_;
                                ldmatrix_x2_trans(b0, b1, smem_u32(&smem_u.p1.work_u.mma_in.k_hi[bj * 16 + ldm_b_row][0]));
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rdq0 += t0_ * f0; rdq1 += t1_ * f1; rdq2 += t2_ * f2; rdq3 += t3_ * f3;
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rda0 -= t0_ * f0; rda1 -= t1_ * f1; rda2 -= t2_ * f2; rda3 -= t3_ * f3;
                                ldmatrix_x2_trans(b0, b1, smem_u32(&smem_u.p1.work_u.mma_in.k_hi[bj * 16 + ldm_b_row][8]));
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rdq4 += t0_ * f4; rdq5 += t1_ * f5; rdq6 += t2_ * f6; rdq7 += t3_ * f7;
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f);
                                rda4 -= t0_ * f4; rda5 -= t1_ * f5; rda6 -= t2_ * f6; rda7 -= t3_ * f7;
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
                            const int rr = bi * 16 + (sub & 1) * 8 + rin;
                            const int cc = (sub >> 1) * 8;
                            unsigned int aa0, aa1, aa2, aa3, aq0, aq1, aq2, aq3, bk0, bk1, bq0, bq1;
                            ldmatrix_x4_trans(aa0, aa2, aa1, aa3, smem_u32(sh_dA + swz_64_off(rr, cc)));
                            ldmatrix_x4_trans(aq0, aq2, aq1, aq3, smem_u32(sh_dMqk + swz_64_off(rr, cc)));
                            float t0_, t1_, t2_, t3_;
                            ldmatrix_x2_trans(bk0, bk1, smem_u32(&smem_u.p1.work_u.mma_in.k_lo_be[(bi - 1) * 16 + ldm_b_row][0]));
                            ldmatrix_x2_trans(bq0, bq1, smem_u32(&smem_u.p1.work_u.mma_in.q_lo[(bi - 1) * 16 + ldm_b_row][0]));
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdm0 -= t0_ * f0; cdm1 -= t1_ * f1; cdm2 -= t2_ * f2; cdm3 -= t3_ * f3;
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdq0 += t0_ * f0; cdq1 += t1_ * f1; cdq2 += t2_ * f2; cdq3 += t3_ * f3;
                            ldmatrix_x2_trans(bk0, bk1, smem_u32(&smem_u.p1.work_u.mma_in.k_lo_be[(bi - 1) * 16 + ldm_b_row][8]));
                            ldmatrix_x2_trans(bq0, bq1, smem_u32(&smem_u.p1.work_u.mma_in.q_lo[(bi - 1) * 16 + ldm_b_row][8]));
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdm4 -= t0_ * f4; cdm5 -= t1_ * f5; cdm6 -= t2_ * f6; cdm7 -= t3_ * f7;
                            mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                            cdq4 += t0_ * f4; cdq5 += t1_ * f5; cdq6 += t2_ * f6; cdq7 += t3_ * f7;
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
                                const int rr = bi * 16 + (sub & 1) * 8 + rin;
                                const int cc = bj * 16 + (sub >> 1) * 8;
                                unsigned int aa0, aa1, aa2, aa3, aq0, aq1, aq2, aq3, bk0, bk1, bq0, bq1;
                                ldmatrix_x4_trans(aa0, aa2, aa1, aa3, smem_u32(sh_dA + swz_64_off(rr, cc)));
                                ldmatrix_x4_trans(aq0, aq2, aq1, aq3, smem_u32(sh_dMqk + swz_64_off(rr, cc)));
                                float t0_, t1_, t2_, t3_;
                                ldmatrix_x2_trans(bk0, bk1, smem_u32(&smem_u.p1.work_u.mma_in.k_lo_be[(bi - 1) * 16 + ldm_b_row][0]));
                                ldmatrix_x2_trans(bq0, bq1, smem_u32(&smem_u.p1.work_u.mma_in.q_lo[(bi - 1) * 16 + ldm_b_row][0]));
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdm0 -= t0_ * f0; cdm1 -= t1_ * f1; cdm2 -= t2_ * f2; cdm3 -= t3_ * f3;
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdq0 += t0_ * f0; cdq1 += t1_ * f1; cdq2 += t2_ * f2; cdq3 += t3_ * f3;
                                ldmatrix_x2_trans(bk0, bk1, smem_u32(&smem_u.p1.work_u.mma_in.k_lo_be[(bi - 1) * 16 + ldm_b_row][8]));
                                ldmatrix_x2_trans(bq0, bq1, smem_u32(&smem_u.p1.work_u.mma_in.q_lo[(bi - 1) * 16 + ldm_b_row][8]));
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aa0, aa1, aa2, aa3, bk0, bk1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdm4 -= t0_ * f4; cdm5 -= t1_ * f5; cdm6 -= t2_ * f6; cdm7 -= t3_ * f7;
                                mma_m16n8k16_bf16(t0_, t1_, t2_, t3_, aq0, aq1, aq2, aq3, bq0, bq1, 0.0f, 0.0f, 0.0f, 0.0f);
                                cdq4 += t0_ * f4; cdq5 += t1_ * f5; cdq6 += t2_ * f6; cdq7 += t3_ * f7;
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

        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tau = s * 8 + tau0;
            if (tau < L) {
                sh_alpha[tau][d_loc] = (sh_r[tau] != 0) ? 0.0f : expf(my_la[s]);
            }
        }
        __syncthreads();

        // 计算 dq, dk, 并直接将 dg_tot 写入 sh_dg（覆盖已死亡的 work_u.mma_in），不展开 tau_blk 压低寄存器！
        float my_ke_sum = 0.0f;
        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            const bool active_t = (tau < L);
            float dbe_m_d = 0.0f;
            float dq_intra = 0.0f, dk_row_m = 0.0f, dk_col_m = 0.0f, dk_col_qk = 0.0f;
            float g_tau = 0.0f, k_tau = 0.0f, q_tau = 0.0f, be_tau = 0.0f;
            int seg_t = 0;

            if (active_t) {
                g_tau = sh_g[tau][d_loc];
                k_tau = bf16_to_f32(sh_k[tau][d_loc]);
                q_tau = bf16_to_f32(sh_q[tau][d_loc]);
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

                for (int bj = 0; bj < my_blk; ++bj) {
                    if (sh_blk_same[my_blk][bj] == 0 || all_mono == 0) {
                        const int j0 = bj * 16;
                        for (int j = j0; j < j0 + 16; ++j) {
                            if (sh_seg[j] == seg_t) {
                                const float ek = expf(fminf(g_tau - sh_g[j][d_loc], 0.0f)) * bf16_to_f32(sh_k[j][d_loc]);
                                const float dA_ij = -bf16_to_f32(sh_dA[swz_64_off(tau, j)]);
                                dq_intra += bf16_to_f32(sh_dMqk[swz_64_off(tau, j)]) * ek;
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
                                const float e = expf(fminf(sh_g[m][d_loc] - g_tau, 0.0f));
                                const float dA_mj = -bf16_to_f32(sh_dA[swz_64_off(m, tau)]);
                                dk_col_m += (sh_be[m] * dA_mj) * e * bf16_to_f32(sh_k[m][d_loc]);
                                dk_col_qk += bf16_to_f32(sh_dMqk[swz_64_off(m, tau)]) * e * bf16_to_f32(sh_q[m][d_loc]);
                            }
                        }
                    }
                }

                // 对角 16x16 块（精确 FP32 sh_alpha 递推，零内层 expf，因子外提 be_tau/k_tau）
                const int d_j0 = my_blk * 16;
                const int d_m1 = min(L, d_j0 + 16);
                const float mqk_diag = bf16_to_f32(sh_dMqk[swz_64_off(tau, tau)]);
                if (!has_reset || sh_blk_rst[my_blk] == 0) {
                    float e_row = sh_alpha[tau][d_loc];
                    float da_ek_sum = 0.0f;
                    const int row_base = (tau & 7) << 3;
                    for (int j = tau - 1; j >= d_j0; --j) {
                        const float ek = e_row * bf16_to_f32(sh_k[j][d_loc]);
                        const int off_swz = (((j >> 3) << 3) ^ row_base) | (j & 7);
                        dq_intra += bf16_to_f32(sh_dMqk[tau * 64 + off_swz]) * ek;
                        da_ek_sum -= bf16_to_f32(sh_dA[tau * 64 + off_swz]) * ek;
                        e_row *= sh_alpha[j][d_loc];
                    }
                    dk_row_m += be_tau * da_ek_sum;
                    dbe_m_d += k_tau * da_ek_sum;
                    dq_intra += mqk_diag * k_tau;

                    float e_col = 1.0f;
                    const int tau_hi = (tau >> 3) << 3;
                    const int tau_lo = tau & 7;
                    for (int m = tau + 1; m < d_m1; ++m) {
                        e_col *= sh_alpha[m][d_loc];
                        const int off_swz = (tau_hi ^ ((m & 7) << 3)) | tau_lo;
                        const float dA_mj = -bf16_to_f32(sh_dA[m * 64 + off_swz]);
                        dk_col_m += (sh_be[m] * dA_mj) * e_col * bf16_to_f32(sh_k[m][d_loc]);
                        dk_col_qk += bf16_to_f32(sh_dMqk[m * 64 + off_swz]) * e_col * bf16_to_f32(sh_q[m][d_loc]);
                    }
                    dk_col_qk += mqk_diag * q_tau;
                } else {
                    float e_row = (sh_r[tau] != 0) ? 0.0f : sh_alpha[tau][d_loc];
                    float da_ek_sum = 0.0f;
                    for (int j = tau - 1; j >= d_j0; --j) {
                        if (e_row == 0.0f) break;
                        const float ek = e_row * bf16_to_f32(sh_k[j][d_loc]);
                        dq_intra += bf16_to_f32(sh_dMqk[swz_64_off(tau, j)]) * ek;
                        da_ek_sum -= bf16_to_f32(sh_dA[swz_64_off(tau, j)]) * ek;
                        if (sh_r[j] != 0) break;
                        e_row *= sh_alpha[j][d_loc];
                    }
                    dk_row_m += be_tau * da_ek_sum;
                    dbe_m_d += k_tau * da_ek_sum;
                    dq_intra += mqk_diag * k_tau;

                    float e_col = 1.0f;
                    for (int m = tau + 1; m < d_m1; ++m) {
                        if (sh_r[m] != 0) break;
                        e_col *= sh_alpha[m][d_loc];
                        if (e_col == 0.0f) break;
                        const float dA_mj = -bf16_to_f32(sh_dA[swz_64_off(m, tau)]);
                        dk_col_m += (sh_be[m] * dA_mj) * e_col * bf16_to_f32(sh_k[m][d_loc]);
                        dk_col_qk += bf16_to_f32(sh_dMqk[swz_64_off(m, tau)]) * e_col * bf16_to_f32(sh_q[m][d_loc]);
                    }
                    dk_col_qk += mqk_diag * q_tau;
                }
            }

            dbe_m_d = half_warp_sum_16(dbe_m_d, half_mask);
            if (!active_t) continue;
            if (d_loc == 0) {
                sh_dbe[tau] += dbe_m_d;
            }

            const int t = t0 + tau;
            const long long elem_idx = (((long long)b * T + t) * H + h) * HEAD_DIM + d_glb;
            float dq_tot = dq_intra;
            float dk_tot = dk_row_m + dk_col_m + dk_col_qk;
            float dg_tot = q_tau * dq_intra + k_tau * (dk_row_m - dk_col_m - dk_col_qk);

            if (seg_t == 0) {
                const float e_init = expf(g_tau);
                const float dqi = bf16_to_f32(sh_dQi[tau][d_loc]);
                const float dki = -be_tau * bf16_to_f32(sh_dKi[tau][d_loc]);
                dq_tot += e_init * dqi;
                dk_tot += e_init * dki;
                dg_tot += e_init * (q_tau * dqi + k_tau * dki);
            }
            if (seg_t == s_last) {
                const float e_end = expf(g_last - g_tau);
                const float dke = bf16_to_f32(sh_dKe[tau][d_loc]);
                const float ke_term = e_end * k_tau * dke;
                dk_tot += e_end * dke;
                dg_tot -= ke_term;
                my_ke_sum += ke_term;
            }
            dq_out[elem_idx] = f32_to_bf16(dq_tot);
            dk_out[elem_idx] = f32_to_bf16(dk_tot);
            sh_dg[tau][d_loc] = dg_tot;
        }
        if (my_ke_sum != 0.0f) {
            atomicAdd(&sh_dg_extra[d_loc], my_ke_sum);
        }
        __syncthreads();

        // 4-way 并行逆序分段前缀和 (tid < 64)
        if (tid < 16 && L > 0) {
            sh_dg[L - 1][tid] += sh_dg_extra[tid];
        }
        __syncthreads();
        if (tid < 64 && L > 0) {
            const int q_id = tid >> 4;
            const int col = tid & 15;
            const int r0 = q_id * 16;
            const int r1 = min(L, r0 + 16);
            float acc = 0.0f;
            if (!has_reset) {
                for (int tau = r1 - 1; tau >= r0; --tau) {
                    acc += sh_dg[tau][col];
                    sh_dg[tau][col] = acc;
                }
            } else {
                for (int tau = r1 - 1; tau >= r0; --tau) {
                    acc += sh_dg[tau][col];
                    if (sh_r[tau] != 0) {
                        sh_dg[tau][col] = 0.0f;
                        acc = 0.0f;
                    } else {
                        sh_dg[tau][col] = acc;
                    }
                }
            }
            sh_qsum[q_id][col] = acc;
        }
        __syncthreads();
        if (tid < 48 && L > 0) {
            const int q_id = tid >> 4; // 0..2
            const int col = tid & 15;
            const int r0 = q_id * 16;
            const int r1 = min(L, r0 + 16);
            if (r0 < r1) {
                float off_q = 0.0f;
                for (int nq = q_id + 1; nq < n_blks; ++nq) {
                    off_q += sh_qsum[nq][col];
                    if (has_reset && sh_blk_rst[nq] != 0) break;
                }
                if (!has_reset) {
                    for (int tau = r1 - 1; tau >= r0; --tau) sh_dg[tau][col] += off_q;
                } else {
                    for (int tau = r1 - 1; tau >= r0; --tau) {
                        if (sh_r[tau] != 0) break;
                        sh_dg[tau][col] += off_q;
                    }
                }
            }
        }
        __syncthreads();

        for (int tau_blk = 0; tau_blk < L; tau_blk += 8) {
            const int tau = tau_blk + tau0;
            if (tau < L) {
                const long long elem_idx = (((long long)b * T + t0 + tau) * H + h) * HEAD_DIM + d_glb;
                dlog_alpha_out[elem_idx] = sh_dg[tau][d_loc];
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
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE, sm_major, sm_minor, flags, tag="kda_plus_v4")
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
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE_BF16, sm_major, sm_minor, flags, tag="kda_plus_v4_bf16")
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


def kda_plus_v4_available() -> bool:
    """检查当前环境是否支持 NVRTC KDA+ CUDA 核执行。"""
    if not torch.cuda.is_available():
        return False
    try:
        _load_nvrtc_only()
        return True
    except Exception:
        return False


def compile_kda_plus_v4_offline(arch: Any = None) -> dict[str, Any]:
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
            _CUDA_SOURCE, maj, min_, flags, tag="kda_plus_v4", prefer_cubin=True, use_cache=True,
        )
        if kind != "cubin":
            bin_kind = kind
        if log_text:
            logs.append(f"[dh={dh}] {log_text}")
        elf = _parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
        flags_bf16 = [f"-DHEAD_DIM={dh}", "--use_fast_math"]
        raw_bf16, kind_bf16, _hit_bf16, log_bf16 = _compile_source_offline(
            _CUDA_SOURCE_BF16, maj, min_, flags_bf16, tag="kda_plus_v4_bf16", prefer_cubin=True, use_cache=True,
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


def get_kda_plus_v4_kernel_info(head_dim: int | None = None, arch: Any = None) -> dict[str, Any]:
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
        for use_bf16, tag_dt in ((0, "fp32"), (1, "bf16")):
            info_dw = _get_dwconv_v4_kernels(dh, use_bf16, maj, min_)
            if info_dw["bin_kind"] != "cubin":
                bin_kind = info_dw["bin_kind"]
            cache_hit = cache_hit and bool(info_dw["cache_hit"])
            for kname, m in info_dw["meta"].items():
                all_kernels[f"dh{dh}_{tag_dt}_{kname}"] = m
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

def kda_plus_chunk_wy_v4_eager(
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
    # v0.4.0: direct rhs = bw*v - be*v_init (no vp_f)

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
        vc = v_f[:, :, c0:c1, :]
        bwc = bw_f[:, :, c0:c1]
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
        rhs = bwc.unsqueeze(-1) * vc - bec.unsqueeze(-1) * v_init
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
        if detach_final_state or not return_final_state:
            ctx.mark_non_differentiable(final_state)
        ctx.save_for_backward(q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, T_wy, U_buf, g_last_exp)
        ctx.meta = (
            B, T, H, dh, C, N_c, has_reset, has_init, bool(detach_final_state), dtype_code, io_dtype,
            k.dtype, v.dtype, log_alpha.dtype, beta_e.dtype, beta_w.dtype,
            initial_state.dtype if initial_state is not None else None,
        )
        return y_out, eta_tilde, final_state

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor, _grad_eta: torch.Tensor | None, grad_final: torch.Tensor | None):
        q_c, k_c, v_c, la_f, be_f, bw_f, r_u8, S_chunks, T_wy, U_buf, g_last_exp = ctx.saved_tensors
        (
            B, T, H, dh, C, N_c, has_reset, has_init, detach_final_state, dtype_code, io_dtype,
            dt_k, dt_v, dt_la, dt_be, dt_bw, dt_init,
        ) = ctx.meta
        device = q_c.device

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
            torch.zeros((B, T, H, dh), dtype=io_dtype, device=device)
            if grad_y is None
            else (grad_y if (grad_y.dtype == io_dtype and grad_y.is_contiguous()) else grad_y.to(dtype=io_dtype).contiguous())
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
            U_buf = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            g_last_exp = torch.empty((N, dh), dtype=torch.float32, device=device)

            # 前向临时缓冲（已消除 M_kk, M_qk, T_wy, R_k, R_v, K_init, Q_init, Y_chk, Vhat_chk 共 9 张!）
            W_wy = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
            K_end = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)

            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

            # 1. kda_plus_fwd_intra_bf16_kernel (融合 M_kk + FP32 WY 求逆 + 片上 TC 算 W_wy/U_loc，0 bmm)
            u64[0].value = k_c.data_ptr()
            u64[1].value = v_c.data_ptr()
            u64[2].value = la_f.data_ptr()
            u64[3].value = be_f.data_ptr()
            u64[4].value = bw_f.data_ptr()
            u64[5].value = r_ptr
            u64[6].value = W_wy.data_ptr()
            u64[7].value = U_buf.data_ptr()
            u64[8].value = K_end.data_ptr()
            u64[9].value = g_last_exp.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = C
            i32[4].value = N_c
            i32[5].value = has_reset
            for i in range(10):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[10 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_intra_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)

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
            _launch_raw(funcs["kda_plus_fwd_scan_bf16_kernel"], n_col_blks, BH, 1, 128, 1, 1, stream_ptr, pa)
            del W_wy, K_end

            # 3. kda_plus_fwd_out_bf16_kernel (4 子块状态递推 H_bi + 片上 TC + 内联 eta_tilde，0 bmm)
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = la_f.data_ptr()
            u64[4].value = r_ptr
            u64[5].value = S_chunks.data_ptr()
            u64[6].value = U_buf.data_ptr()
            u64[7].value = y_out.data_ptr()
            u64[8].value = eta_tilde.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            i32[3].value = C
            i32[4].value = N_c
            i32[5].value = has_reset
            for i in range(9):
                pa[i] = sc.u64_addr[i]
            for j in range(6):
                pa[9 + j] = sc.i32_addr[j]
            _launch_raw(funcs["kda_plus_fwd_out_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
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

        # Bwd 1: kda_plus_bwd_pre_scan_bf16_kernel (融合 W_wy, dU_y, dS_y；0 bmm，消除 M_qk/Q_init/K_init/dY_chk!)
        T_wy = torch.empty((N, C_MAX, C_MAX), dtype=bf16, device=device)
        W_wy = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        K_end = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        dU_buf = torch.empty((N, C_MAX, dh), dtype=bf16, device=device)
        dS_y = torch.empty((N, dh, dh), dtype=bf16, device=device)

        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = la_f.data_ptr()
        u64[3].value = be_f.data_ptr()
        u64[4].value = r_ptr
        u64[5].value = dy_c.data_ptr()
        u64[6].value = T_wy.data_ptr()
        u64[7].value = W_wy.data_ptr()
        u64[8].value = K_end.data_ptr()
        u64[9].value = dU_buf.data_ptr()
        u64[10].value = dS_y.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        for i in range(11):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[11 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_pre_scan_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)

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
        _launch_raw(funcs["kda_plus_bwd_scan_bf16_kernel"], n_col_blks, BH, 1, 128, 1, 1, stream_ptr, pa)
        del W_wy, K_end, dS_y

        # Bwd 3: kda_plus_bwd_intra_bf16_kernel (片上 TC 融合全部 6 次 bmm，消除 7 张 HBM 缓冲!)
        dq_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dk_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dv_out = torch.empty((B, T, H, dh), dtype=bf16, device=device)
        dla_out = torch.empty((B, T, H, dh), dtype=torch.float32, device=device)
        dbe_out = torch.empty((B, T, H), dtype=torch.float32, device=device)
        dbw_out = torch.empty((B, T, H), dtype=torch.float32, device=device)

        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = la_f.data_ptr()
        u64[4].value = be_f.data_ptr()
        u64[5].value = bw_f.data_ptr()
        u64[6].value = r_ptr
        u64[7].value = dy_c.data_ptr()
        u64[8].value = T_wy.data_ptr()
        u64[9].value = U_buf.data_ptr()
        u64[10].value = dU_buf.data_ptr()
        u64[11].value = S_chunks.data_ptr()
        u64[12].value = dS_next.data_ptr()
        u64[13].value = df_ptr
        u64[14].value = g_last_exp.data_ptr()
        u64[15].value = dq_out.data_ptr()
        u64[16].value = dk_out.data_ptr()
        u64[17].value = dv_out.data_ptr()
        u64[18].value = dla_out.data_ptr()
        u64[19].value = dbe_out.data_ptr()
        u64[20].value = dbw_out.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = C
        i32[4].value = N_c
        i32[5].value = has_reset
        i32[6].value = has_d_final
        for i in range(21):
            pa[i] = sc.u64_addr[i]
        for j in range(7):
            pa[21 + j] = sc.i32_addr[j]
        _launch_raw(funcs["kda_plus_bwd_intra_bf16_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
        del dy_c, T_wy, dU_buf, dS_next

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


def kda_plus_chunk_wy_v4_nvrtc(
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
                q, k, v, log_alpha, beta_e, beta_w, reset_mask, initial_state,
                int(chunk_size), bool(return_final_state), bool(detach_final_state),
            )
        if not return_final_state:
            return y, eta, None
        return y, eta, (fin.detach() if detach_final_state else fin)

    return kda_plus_chunk_wy_v4_eager(
        q, k, v, log_alpha, beta_e, beta_w,
        reset_mask=reset_mask,
        initial_state=initial_state,
        chunk_size=chunk_size,
        return_final_state=return_final_state,
        detach_final_state=detach_final_state,
    )




# ---------------------------------------------------------------------------
# NVRTC CUDA C++ 核函数源码：v0.4.0 融合 m_fwd 掩码因果 k=4 DWConv + SiLU + Q/K L2Norm + 流式尾态
# ---------------------------------------------------------------------------

_QKV_DWCONV_V4_CUDA_SOURCE = r"""
#ifndef KDA_DH
#define KDA_DH 64
#endif

static __device__ __forceinline__ float kq_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

static __device__ __forceinline__ unsigned short kq_f32_to_bf16(float x) {
#if __CUDA_ARCH__ >= 800
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
#else
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    unsigned int bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (unsigned short)((u + bias) >> 16);
#endif
}

#if USE_BF16
typedef unsigned short scalar_t;
static __device__ __forceinline__ float kq_load(const scalar_t* p) {
    return kq_bf16_to_f32(*p);
}
static __device__ __forceinline__ void kq_store(scalar_t* p, float v) {
    *p = kq_f32_to_bf16(v);
}
#else
typedef float scalar_t;
static __device__ __forceinline__ float kq_load(const scalar_t* p) {
    return *p;
}
static __device__ __forceinline__ void kq_store(scalar_t* p, float v) {
    *p = v;
}
#endif

static __device__ __forceinline__ float kq_silu_fwd(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return u / (1.0f + e);
    } else {
        const float e = expf(u);
        return (u * e) / (1.0f + e);
    }
}

static __device__ __forceinline__ float kq_silu_bwd(float u, float dy) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        const float inv = 1.0f / (1.0f + e);
        return dy * inv * (1.0f + u * e * inv);
    } else {
        const float e = expf(u);
        const float inv = 1.0f / (1.0f + e);
        const float sig = e * inv;
        return dy * sig * (1.0f + u * inv);
    }
}

static __device__ __forceinline__ float kq_block_sum_f32(float v, float* sh_red, int tid) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((tid & 31) == 0) sh_red[tid >> 5] = v;
    __syncthreads();
#if KDA_DH == 64
    const float tot = sh_red[0] + sh_red[1];
#else
    const float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
#endif
    __syncthreads();
    return tot;
}

extern "C" __global__ __launch_bounds__(KDA_DH) void kda_v4_qkv_dwconv_l2norm_fwd_kernel(
    const scalar_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const unsigned char* __restrict__ reset_mask,
    const unsigned char* __restrict__ q_zero_mask,
    const unsigned char* __restrict__ m_fwd_mask,
    const scalar_t* __restrict__ conv_state_in,
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    scalar_t* __restrict__ v_out,
    scalar_t* __restrict__ conv_state_out,
    int B,
    int T,
    int H,
    int tiles_per_b,
    int has_reset,
    int has_qzero,
    int has_mfwd,
    int has_state,
    int return_state,
    float eps
) {
    __shared__ float sh_red[KDA_DH / 32];
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int bt_idx = blockIdx.x;
    const int b = bt_idx / tiles_per_b;
    const int tile_idx = bt_idx - b * tiles_per_b;
    if (b >= B || h >= H) return;

    const int D = H * KDA_DH;
    const int d = h * KDA_DH + tid;
    const int t0 = tile_idx * 32;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;
    const long long r_base = (long long)b * T;
    const long long qkv_stride = (long long)3 * D;

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float* wp = (s == 0) ? qw : ((s == 1) ? kw : vw);
        const float w0 = wp[d * 4 + 0];
        const float w1 = wp[d * 4 + 1];
        const float w2 = wp[d * 4 + 2];
        const float w3 = wp[d * 4 + 3];
        scalar_t* dst = (s == 0) ? q_out : ((s == 1) ? k_out : v_out);
        const long long s_off = (long long)s * D + d;
        const long long st_base = ((long long)b * 3 * D + s_off) * 3;
        const bool do_qz = (s == 0) && (has_qzero != 0);

        float x_m3 = 0.0f, x_m2 = 0.0f, x_m1 = 0.0f;
        if (t0 >= 3) {
            const long long p = r_base + (t0 - 3);
            const bool z = (do_qz && q_zero_mask[p]) || (has_mfwd && m_fwd_mask[p] == 0);
            x_m3 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m3 = kq_load(conv_state_in + st_base + 0);
        }
        if (t0 >= 2) {
            const long long p = r_base + (t0 - 2);
            const bool z = (do_qz && q_zero_mask[p]) || (has_mfwd && m_fwd_mask[p] == 0);
            x_m2 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m2 = kq_load(conv_state_in + st_base + 1);
        }
        if (t0 >= 1) {
            const long long p = r_base + (t0 - 1);
            const bool z = (do_qz && q_zero_mask[p]) || (has_mfwd && m_fwd_mask[p] == 0);
            x_m1 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m1 = kq_load(conv_state_in + st_base + 2);
        }

        unsigned char r_m2 = (has_reset && t0 >= 2) ? (reset_mask[r_base + (t0 - 2)] != 0) : 0;
        unsigned char r_m1 = (has_reset && t0 >= 1) ? (reset_mask[r_base + (t0 - 1)] != 0) : 0;

        for (int t = t0; t < t1; ++t) {
            const long long bt = r_base + t;
            const float x_cur = (do_qz && q_zero_mask[bt]) ? 0.0f : kq_load(qkv + bt * qkv_stride + s_off);
            const unsigned char mf_cur = has_mfwd ? (m_fwd_mask[bt] != 0) : 1;
            const float x_past_cur = mf_cur ? x_cur : 0.0f;
            const unsigned char r_cur = has_reset ? (reset_mask[bt] != 0) : 0;

            const bool m1 = (has_state || t >= 1) && (r_cur == 0);
            const bool m2 = m1 && (has_state || t >= 2) && (r_m1 == 0);
            const bool m3 = m2 && (has_state || t >= 3) && (r_m2 == 0);

            // y_t = dwconv(u * m_fwd) + w_self * (u * (1 - m_fwd))
            //     = w3 * x_cur + m1*w2*x_past[t-1] + m2*w1*x_past[t-2] + m3*w0*x_past[t-3]
            float u = w3 * x_cur;
            if (m1) u += w2 * x_m1;
            if (m2) u += w1 * x_m2;
            if (m3) u += w0 * x_m3;

            const float y = kq_silu_fwd(u);
            const long long o_off = bt * D + d;
            if (s < 2) {
                const float sq = kq_block_sum_f32(y * y, sh_red, tid);
                const float inv = 1.0f / fmaxf(sqrtf(sq), eps);
                kq_store(dst + o_off, y * inv);
            } else {
                kq_store(dst + o_off, y);
            }

            x_m3 = x_m2;
            x_m2 = x_m1;
            x_m1 = x_past_cur;
            r_m2 = r_m1;
            r_m1 = r_cur;
        }

        if (return_state && tile_idx == tiles_per_b - 1) {
            const float s2 = x_m1;
            const float s1 = (r_m1 == 0) ? x_m2 : 0.0f;
            const float s0 = (r_m1 == 0 && r_m2 == 0) ? x_m3 : 0.0f;
            kq_store(conv_state_out + st_base + 0, s0);
            kq_store(conv_state_out + st_base + 1, s1);
            kq_store(conv_state_out + st_base + 2, s2);
        }
    }
}

extern "C" __global__ __launch_bounds__(KDA_DH, 4) void kda_v4_qkv_dwconv_l2norm_bwd_kernel(
    const scalar_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const unsigned char* __restrict__ reset_mask,
    const unsigned char* __restrict__ q_zero_mask,
    const unsigned char* __restrict__ m_fwd_mask,
    const scalar_t* __restrict__ conv_state_in,
    const scalar_t* __restrict__ dq_out,
    const scalar_t* __restrict__ dk_out,
    const scalar_t* __restrict__ dv_out,
    const scalar_t* __restrict__ d_conv_state_out,
    scalar_t* __restrict__ dqkv,
    scalar_t* __restrict__ d_conv_state_in,
    float* __restrict__ dw_part,
    int B,
    int T,
    int H,
    int tiles_per_b,
    int has_reset,
    int has_qzero,
    int has_mfwd,
    int has_state,
    int has_dstate_out,
    int need_dstate_in,
    float eps
) {
    __shared__ float sh_red[KDA_DH / 32];
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int bt_idx = blockIdx.x;
    const int b = bt_idx / tiles_per_b;
    const int tile_idx = bt_idx - b * tiles_per_b;
    if (b >= B || h >= H) return;

    const int D = H * KDA_DH;
    const int d = h * KDA_DH + tid;
    const int n_bt = B * tiles_per_b;
    const int t0 = tile_idx * 64;
    const int t1 = (t0 + 64 < T) ? (t0 + 64) : T;
    const int t_end = (t1 + 3 < T) ? (t1 + 3) : T;
    const long long r_base = (long long)b * T;
    const long long qkv_stride = (long long)3 * D;

    #pragma unroll 1
    for (int s = 0; s < 3; ++s) {
        const float* wp = (s == 0) ? qw : ((s == 1) ? kw : vw);
        const float w0 = wp[d * 4 + 0];
        const float w1 = wp[d * 4 + 1];
        const float w2 = wp[d * 4 + 2];
        const float w3 = wp[d * 4 + 3];
        const scalar_t* dy_src = (s == 0) ? dq_out : ((s == 1) ? dk_out : dv_out);
        const long long s_off = (long long)s * D + d;
        const long long st_base = ((long long)b * 3 * D + s_off) * 3;
        const bool do_qz = (s == 0) && (has_qzero != 0);

        float x_m3 = 0.0f, x_m2 = 0.0f, x_m1 = 0.0f;
        unsigned int mfb = 7u; // bit0=mf_m1, bit1=mf_m2, bit2=mf_m3
        if (t0 >= 3) {
            const long long p = r_base + (t0 - 3);
            const unsigned int mf3 = has_mfwd ? (unsigned int)(m_fwd_mask[p] != 0) : 1u;
            mfb = (mfb & ~4u) | (mf3 << 2);
            const bool z = (do_qz && q_zero_mask[p]) || (mf3 == 0u);
            x_m3 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m3 = kq_load(conv_state_in + st_base + 0);
        }
        if (t0 >= 2) {
            const long long p = r_base + (t0 - 2);
            const unsigned int mf2 = has_mfwd ? (unsigned int)(m_fwd_mask[p] != 0) : 1u;
            mfb = (mfb & ~2u) | (mf2 << 1);
            const bool z = (do_qz && q_zero_mask[p]) || (mf2 == 0u);
            x_m2 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m2 = kq_load(conv_state_in + st_base + 1);
        }
        if (t0 >= 1) {
            const long long p = r_base + (t0 - 1);
            const unsigned int mf1 = has_mfwd ? (unsigned int)(m_fwd_mask[p] != 0) : 1u;
            mfb = (mfb & ~1u) | mf1;
            const bool z = (do_qz && q_zero_mask[p]) || (mf1 == 0u);
            x_m1 = z ? 0.0f : kq_load(qkv + p * qkv_stride + s_off);
        } else if (has_state) {
            x_m1 = kq_load(conv_state_in + st_base + 2);
        }
        unsigned int rb = 0u; // bit0=r_m1, bit1=r_m2
        if (has_reset && t0 >= 2 && reset_mask[r_base + (t0 - 2)] != 0) rb |= 2u;
        if (has_reset && t0 >= 1 && reset_mask[r_base + (t0 - 1)] != 0) rb |= 1u;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;

        for (int t = t0; t < t_end; ++t) {
            const long long bt = r_base + t;
            const float x_cur = (do_qz && q_zero_mask[bt]) ? 0.0f : kq_load(qkv + bt * qkv_stride + s_off);
            const unsigned int mf_cur = has_mfwd ? (unsigned int)(m_fwd_mask[bt] != 0) : 1u;
            const float x_past_cur = mf_cur ? x_cur : 0.0f;
            const unsigned int r_cur = has_reset ? (unsigned int)(reset_mask[bt] != 0) : 0u;

            const bool m1 = (has_state || t >= 1) && (r_cur == 0u);
            const bool m2 = m1 && (has_state || t >= 2) && ((rb & 1u) == 0u);
            const bool m3 = m2 && (has_state || t >= 3) && ((rb & 2u) == 0u);

            float u = w3 * x_cur;
            if (m1) u += w2 * x_m1;
            if (m2) u += w1 * x_m2;
            if (m3) u += w0 * x_m3;

            const float dy_t = kq_load(dy_src + bt * D + d);
            float dy_raw;
            if (s < 2) {
                const float y = kq_silu_fwd(u);
                const float sq = kq_block_sum_f32(y * y, sh_red, tid);
                const float norm = sqrtf(sq);
                const float inv = 1.0f / fmaxf(norm, eps);
                const float y_n = y * inv;
                const float dot = kq_block_sum_f32(y_n * dy_t, sh_red, tid);
                dy_raw = (norm > eps) ? (inv * (dy_t - y_n * dot)) : (dy_t * inv);
            } else {
                dy_raw = dy_t;
            }
            const float du = kq_silu_bwd(u, dy_raw);

            if (t < t1) {
                if (m3) dw0 += du * x_m3;
                if (m2) dw1 += du * x_m2;
                if (m1) dw2 += du * x_m1;
                dw3 += du * x_cur;
            }

            const float acc_cur = w3 * du;
            if (m1 && (mfb & 1u)) acc2 += w2 * du;
            if (m2 && (mfb & 2u)) acc1 += w1 * du;
            if (m3 && (mfb & 4u)) acc0 += w0 * du;

            const int pe = t - 3;
            if (pe >= t0 && pe < t1) {
                const long long p_bt = r_base + pe;
                const float v_emit = (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc0;
                kq_store(dqkv + p_bt * qkv_stride + s_off, v_emit);
            } else if (need_dstate_in && tile_idx == 0 && pe >= -3 && pe < 0) {
                kq_store(d_conv_state_in + st_base + (pe + 3), acc0);
            }

            acc0 = acc1;
            acc1 = acc2;
            acc2 = acc_cur;
            x_m3 = x_m2;
            x_m2 = x_m1;
            x_m1 = x_past_cur;
            mfb = ((mfb << 1) | mf_cur) & 7u;
            rb = ((rb << 1) | r_cur) & 3u;
        }

        if (has_dstate_out && t_end == T) {
            if ((rb & 3u) == 0u && (mfb & 4u)) acc0 += kq_load(d_conv_state_out + st_base + 0);
            if ((rb & 1u) == 0u && (mfb & 2u)) acc1 += kq_load(d_conv_state_out + st_base + 1);
            if (mfb & 1u) acc2 += kq_load(d_conv_state_out + st_base + 2);
        }

        const int p0 = t_end - 3;
        if (p0 >= t0 && p0 < t1) {
            const long long p_bt = r_base + p0;
            kq_store(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc0);
        } else if (need_dstate_in && tile_idx == 0 && p0 >= -3 && p0 < 0) {
            kq_store(d_conv_state_in + st_base + (p0 + 3), acc0);
        }

        const int p1 = t_end - 2;
        if (p1 >= t0 && p1 < t1) {
            const long long p_bt = r_base + p1;
            kq_store(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc1);
        } else if (need_dstate_in && tile_idx == 0 && p1 >= -3 && p1 < 0) {
            kq_store(d_conv_state_in + st_base + (p1 + 3), acc1);
        }

        const int p2 = t_end - 1;
        if (p2 >= t0 && p2 < t1) {
            const long long p_bt = r_base + p2;
            kq_store(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc2);
        } else if (need_dstate_in && tile_idx == 0 && p2 >= -3 && p2 < 0) {
            kq_store(d_conv_state_in + st_base + (p2 + 3), acc2);
        }

        const long long wp_off = (((long long)s * n_bt + bt_idx) * D + d) * 4;
        dw_part[wp_off + 0] = dw0;
        dw_part[wp_off + 1] = dw1;
        dw_part[wp_off + 2] = dw2;
        dw_part[wp_off + 3] = dw3;
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_v4_qkv_dw_reduce_kernel(
    const float* __restrict__ dw_part,
    float* __restrict__ dqw,
    float* __restrict__ dkw,
    float* __restrict__ dvw,
    int n_bt,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 3 * D * 4;
    if (idx >= total) return;
    const int s = idx / (D * 4);
    const int rem = idx - s * (D * 4);
    const int d = rem >> 2;
    const int tap = rem & 3;
    const long long base = (long long)s * n_bt * D * 4 + (long long)d * 4 + tap;
    const long long step = (long long)D * 4;
    float acc = 0.0f;
    for (int t = 0; t < n_bt; ++t) {
        acc += dw_part[base + (long long)t * step];
    }
    float* dst = (s == 0) ? dqw : ((s == 1) ? dkw : dvw);
    dst[(long long)d * 4 + tap] = acc;
}
"""

_DWCONV_KERNEL_NAMES = (
    "kda_v4_qkv_dwconv_l2norm_fwd_kernel",
    "kda_v4_qkv_dwconv_l2norm_bwd_kernel",
    "kda_v4_qkv_dw_reduce_kernel",
)


def _get_dwconv_v4_kernels(head_dim: int, use_bf16: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"kda_v4_qkv_dwconv_l2norm NVRTC 仅支持 head_dim in (64, 128)，得到 {head_dim}")
    key = (head_dim, use_bf16, sm_major, sm_minor)
    cached = _DWCONV_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DKDA_DH={head_dim}", f"-DUSE_BF16={use_bf16}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(
        _QKV_DWCONV_V4_CUDA_SOURCE, sm_major, sm_minor, flags, tag="kda_qkv_dwconv_v4",
    )
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (kda_qkv_dwconv_v4/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _DWCONV_KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (kda_qkv_dwconv_v4/{name}) 失败：{rc}")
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
    _DWCONV_KERNEL_CACHE[key] = entry
    return entry


def _normalize_mask_bt(mask: torch.Tensor | None, B: int, T: int, name: str) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask
    if m.ndim == 3 and m.shape[-1] == 1:
        m = m.squeeze(-1)
    if m.shape != (B, T):
        raise ValueError(f"{name} 形状必须为 {(B, T)}（或 {(B, T, 1)}），得到 {tuple(mask.shape)}")
    if m.is_floating_point():
        return (m > 0.5).to(dtype=torch.uint8).contiguous()
    if m.dtype == torch.bool:
        return m.to(dtype=torch.uint8).contiguous()
    return (m != 0).to(dtype=torch.uint8).contiguous()


def fused_kda_qkv_dwconv_l2norm_v4_eager(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor | None,
    q_zero_mask: torch.Tensor | None = None,
    m_fwd_mask: torch.Tensor | None = None,
    H: int = 8,
    dh: int = 64,
    dwconv_state: torch.Tensor | None = None,
    return_final_conv_state: bool = False,
    *,
    eps: float = 1e-6,
):
    """v0.4.0 KDA+ Q/K/V 掩码因果 k=4 DWConv + SiLU + L2Norm + 流式尾态纯 PyTorch 参考实现。"""
    if qkv_proj.ndim != 3:
        raise ValueError(f"qkv_proj 必须为 3D [B, T, 3*D]，得到 {tuple(qkv_proj.shape)}")
    B, T, three_d = qkv_proj.shape
    D = int(H) * int(dh)
    if three_d != 3 * D:
        raise ValueError(f"qkv_proj 尾维 {three_d} != 3*H*dh ({3 * D})")
    device = qkv_proj.device
    io_dtype = qkv_proj.dtype

    if dwconv_state is not None and dwconv_state.shape != (B, 3 * D, 3):
        raise ValueError(f"dwconv_state 形状必须为 {(B, 3 * D, 3)}，得到 {tuple(dwconv_state.shape)}")

    if B == 0 or T == 0:
        q_e = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        k_e = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        v_e = torch.empty((B, T, H, dh), dtype=io_dtype, device=device)
        if not return_final_conv_state:
            return q_e, k_e, v_e
        st_e = (
            dwconv_state.to(dtype=io_dtype).clone()
            if dwconv_state is not None
            else torch.zeros((B, 3 * D, 3), dtype=io_dtype, device=device)
        )
        return q_e, k_e, v_e, st_e

    r_u8 = _normalize_mask_bt(reset_mask, B, T, "reset_mask")
    qz_u8 = _normalize_mask_bt(q_zero_mask, B, T, "q_zero_mask")
    mf_u8 = _normalize_mask_bt(m_fwd_mask, B, T, "m_fwd_mask")

    r_b = r_u8.bool() if r_u8 is not None else torch.zeros((B, T), dtype=torch.bool, device=device)
    mf_f = mf_u8.float().unsqueeze(-1) if mf_u8 is not None else torch.ones((B, T, 1), dtype=torch.float32, device=device)

    x_f = qkv_proj.float()
    if qz_u8 is not None:
        q_keep = (~qz_u8.bool()).float().unsqueeze(-1)
        x_q = x_f[:, :, :D] * q_keep
        x_kv = x_f[:, :, D:]
        x_eff = torch.cat([x_q, x_kv], dim=-1)
    else:
        x_eff = x_f

    x_past = x_eff * mf_f
    if dwconv_state is not None:
        st_f = dwconv_state.float().transpose(1, 2)  # [B, 3, 3D] -> [t-3, t-2, t-1]
        has_state = True
    else:
        st_f = torch.zeros((B, 3, 3 * D), dtype=torch.float32, device=device)
        has_state = False

    hist = torch.cat([st_f, x_past], dim=1)  # [B, T + 3, 3D]
    x_m1 = hist[:, 2:T + 2, :]
    x_m2 = hist[:, 1:T + 1, :]
    x_m3 = hist[:, 0:T, :]

    r_pad = torch.cat([torch.zeros((B, 2), dtype=torch.bool, device=device), r_b], dim=1)
    r_cur = r_pad[:, 2:T + 2]
    r_m1 = r_pad[:, 1:T + 1]
    r_m2 = r_pad[:, 0:T]

    t_idx = torch.arange(T, device=device).unsqueeze(0)
    if has_state:
        m1 = ~r_cur
        m2 = m1 & (~r_m1)
        m3 = m2 & (~r_m2)
    else:
        m1 = (t_idx >= 1) & (~r_cur)
        m2 = m1 & (t_idx >= 2) & (~r_m1)
        m3 = m2 & (t_idx >= 3) & (~r_m2)

    w_all = torch.cat([q_conv.reshape(D, 4), k_conv.reshape(D, 4), v_conv.reshape(D, 4)], dim=0).float()
    w0 = w_all[:, 0].view(1, 1, 3 * D)
    w1 = w_all[:, 1].view(1, 1, 3 * D)
    w2 = w_all[:, 2].view(1, 1, 3 * D)
    w3 = w_all[:, 3].view(1, 1, 3 * D)

    u = (
        w3 * x_eff
        + w2 * x_m1 * m1.float().unsqueeze(-1)
        + w1 * x_m2 * m2.float().unsqueeze(-1)
        + w0 * x_m3 * m3.float().unsqueeze(-1)
    )
    y = torch.nn.functional.silu(u)
    yq, yk, yv = y.split(D, dim=-1)
    q_4d = torch.nn.functional.normalize(yq.view(B, T, H, dh), dim=-1, eps=eps).to(dtype=io_dtype)
    k_4d = torch.nn.functional.normalize(yk.view(B, T, H, dh), dim=-1, eps=eps).to(dtype=io_dtype)
    v_4d = yv.view(B, T, H, dh).to(dtype=io_dtype)

    if not return_final_conv_state:
        return q_4d, k_4d, v_4d

    r_last1 = r_pad[:, -1]
    r_last2 = r_pad[:, -2]
    s2 = hist[:, -1, :]
    s1 = hist[:, -2, :] * (~r_last1).float().unsqueeze(-1)
    s0 = hist[:, -3, :] * ((~r_last1) & (~r_last2)).float().unsqueeze(-1)
    final_state = torch.stack([s0, s1, s2], dim=-1).to(dtype=io_dtype)
    return q_4d, k_4d, v_4d, final_state


class _FusedKDAQKVDWConvL2NormV4NVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv_proj: torch.Tensor,
        q_conv: torch.Tensor,
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        reset_mask: torch.Tensor | None,
        q_zero_mask: torch.Tensor | None,
        m_fwd_mask: torch.Tensor | None,
        dwconv_state: torch.Tensor | None,
        n_head: int,
        head_dim: int,
        return_final_conv_state: bool,
        eps: float,
    ):
        B, T, _ = qkv_proj.shape
        D = n_head * head_dim
        dtype = qkv_proj.dtype
        dev = qkv_proj.device
        use_bf16 = 1 if dtype == torch.bfloat16 else 0

        qkv_c = qkv_proj if qkv_proj.is_contiguous() else qkv_proj.contiguous()
        qw_c = q_conv.reshape(D, 4).float().contiguous()
        kw_c = k_conv.reshape(D, 4).float().contiguous()
        vw_c = v_conv.reshape(D, 4).float().contiguous()
        r_u8 = _normalize_mask_bt(reset_mask, B, T, "reset_mask")
        qz_u8 = _normalize_mask_bt(q_zero_mask, B, T, "q_zero_mask")
        mf_u8 = _normalize_mask_bt(m_fwd_mask, B, T, "m_fwd_mask")

        has_r = 1 if r_u8 is not None else 0
        has_qz = 1 if qz_u8 is not None else 0
        has_mf = 1 if mf_u8 is not None else 0
        if not has_r:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        if not has_qz:
            qz_u8 = torch.empty(0, dtype=torch.uint8, device=dev)
        if not has_mf:
            mf_u8 = torch.empty(0, dtype=torch.uint8, device=dev)

        has_st = 1 if dwconv_state is not None else 0
        if has_st:
            if dwconv_state.shape != (B, 3 * D, 3):
                raise ValueError(f"dwconv_state 形状必须为 {(B, 3 * D, 3)}，得到 {tuple(dwconv_state.shape)}")
            st_in = dwconv_state if (dwconv_state.dtype == dtype and dwconv_state.is_contiguous()) else dwconv_state.to(dtype=dtype).contiguous()
            st_in_ptr = int(st_in.data_ptr())
            st_dt = dwconv_state.dtype
        else:
            st_in = torch.empty(0, dtype=dtype, device=dev)
            st_in_ptr = 0
            st_dt = None

        q_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        k_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        v_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        if return_final_conv_state:
            st_out = torch.empty((B, 3 * D, 3), dtype=dtype, device=dev)
            st_out_ptr = int(st_out.data_ptr())
        else:
            st_out = torch.empty(0, dtype=dtype, device=dev)
            st_out_ptr = 0

        if B > 0 and T > 0:
            maj, min_ = _device_cap(dev)
            mod = _get_dwconv_v4_kernels(head_dim, use_bf16, maj, min_)
            fn = mod["funcs"]["kda_v4_qkv_dwconv_l2norm_fwd_kernel"]
            tiles_per_b = (T + 31) // 32
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = qkv_c.data_ptr()
            u64[1].value = qw_c.data_ptr()
            u64[2].value = kw_c.data_ptr()
            u64[3].value = vw_c.data_ptr()
            u64[4].value = int(r_u8.data_ptr()) if has_r else 0
            u64[5].value = int(qz_u8.data_ptr()) if has_qz else 0
            u64[6].value = int(mf_u8.data_ptr()) if has_mf else 0
            u64[7].value = st_in_ptr
            u64[8].value = q_out.data_ptr()
            u64[9].value = k_out.data_ptr()
            u64[10].value = v_out.data_ptr()
            u64[11].value = st_out_ptr
            i32[0].value = B
            i32[1].value = T
            i32[2].value = n_head
            i32[3].value = tiles_per_b
            i32[4].value = has_r
            i32[5].value = has_qz
            i32[6].value = has_mf
            i32[7].value = has_st
            i32[8].value = 1 if return_final_conv_state else 0
            f32[0].value = float(eps)
            for idx in range(12):
                pa[idx] = sc.u64_addr[idx]
            for idx in range(9):
                pa[12 + idx] = sc.i32_addr[idx]
            pa[21] = sc.f32_addr[0]
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            _launch_raw(fn, B * tiles_per_b, n_head, 1, head_dim, 1, 1, stream_ptr, pa)
        elif return_final_conv_state:
            if has_st:
                st_out.copy_(st_in)
            else:
                st_out.zero_()

        ctx.save_for_backward(qkv_c, qw_c, kw_c, vw_c, r_u8, qz_u8, mf_u8, st_in)
        ctx.meta = (
            B, T, n_head, head_dim, use_bf16, float(eps),
            has_r, has_qz, has_mf, has_st, bool(return_final_conv_state),
            q_conv.shape, k_conv.shape, v_conv.shape,
            q_conv.dtype, k_conv.dtype, v_conv.dtype, st_dt,
        )
        return q_out, k_out, v_out, st_out

    @staticmethod
    def backward(ctx, dq_out, dk_out, dv_out, d_st_out):
        qkv_c, qw_c, kw_c, vw_c, r_u8, qz_u8, mf_u8, st_in = ctx.saved_tensors
        (
            B, T, n_head, head_dim, use_bf16, eps,
            has_r, has_qz, has_mf, has_st, ret_st,
            q_sh, k_sh, v_sh, q_dt, k_dt, v_dt, st_dt,
        ) = ctx.meta
        D = n_head * head_dim
        dtype = qkv_c.dtype
        dev = qkv_c.device

        need_dstate_in = 1 if (has_st and ctx.needs_input_grad[7]) else 0
        if B == 0 or T == 0:
            d_st_in = None
            if need_dstate_in:
                if ret_st and d_st_out is not None and d_st_out.numel() > 0:
                    d_st_in = d_st_out.to(dtype=st_dt)
                else:
                    d_st_in = torch.zeros((B, 3 * D, 3), dtype=st_dt, device=dev)
            return (
                torch.zeros_like(qkv_c),
                torch.zeros(q_sh, dtype=q_dt, device=dev),
                torch.zeros(k_sh, dtype=k_dt, device=dev),
                torch.zeros(v_sh, dtype=v_dt, device=dev),
                None, None, None, d_st_in, None, None, None, None,
            )

        dq_c = torch.zeros((B, T, n_head, head_dim), dtype=dtype, device=dev) if dq_out is None else (
            dq_out if (dq_out.dtype == dtype and dq_out.is_contiguous()) else dq_out.to(dtype=dtype).contiguous()
        )
        dk_c = torch.zeros((B, T, n_head, head_dim), dtype=dtype, device=dev) if dk_out is None else (
            dk_out if (dk_out.dtype == dtype and dk_out.is_contiguous()) else dk_out.to(dtype=dtype).contiguous()
        )
        dv_c = torch.zeros((B, T, n_head, head_dim), dtype=dtype, device=dev) if dv_out is None else (
            dv_out if (dv_out.dtype == dtype and dv_out.is_contiguous()) else dv_out.to(dtype=dtype).contiguous()
        )
        has_dstate_out = 1 if (ret_st and d_st_out is not None and d_st_out.numel() > 0) else 0
        if has_dstate_out:
            dsto_c = d_st_out if (d_st_out.dtype == dtype and d_st_out.is_contiguous()) else d_st_out.to(dtype=dtype).contiguous()
            dsto_ptr = int(dsto_c.data_ptr())
        else:
            dsto_c = torch.empty(0, dtype=dtype, device=dev)
            dsto_ptr = 0

        dqkv = torch.empty_like(qkv_c)
        if need_dstate_in:
            dsti = torch.zeros((B, 3 * D, 3), dtype=dtype, device=dev)
            dsti_ptr = int(dsti.data_ptr())
        else:
            dsti = torch.empty(0, dtype=dtype, device=dev)
            dsti_ptr = 0

        tiles_per_b = (T + 63) // 64
        n_bt = B * tiles_per_b
        dw_part = torch.empty((3, n_bt, D, 4), dtype=torch.float32, device=dev)
        dqw = torch.empty((D, 4), dtype=torch.float32, device=dev)
        dkw = torch.empty((D, 4), dtype=torch.float32, device=dev)
        dvw = torch.empty((D, 4), dtype=torch.float32, device=dev)

        maj, min_ = _device_cap(dev)
        mod = _get_dwconv_v4_kernels(head_dim, use_bf16, maj, min_)
        fn_bwd = mod["funcs"]["kda_v4_qkv_dwconv_l2norm_bwd_kernel"]
        fn_red = mod["funcs"]["kda_v4_qkv_dw_reduce_kernel"]
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)

        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = qkv_c.data_ptr()
        u64[1].value = qw_c.data_ptr()
        u64[2].value = kw_c.data_ptr()
        u64[3].value = vw_c.data_ptr()
        u64[4].value = int(r_u8.data_ptr()) if has_r else 0
        u64[5].value = int(qz_u8.data_ptr()) if has_qz else 0
        u64[6].value = int(mf_u8.data_ptr()) if has_mf else 0
        u64[7].value = int(st_in.data_ptr()) if has_st else 0
        u64[8].value = dq_c.data_ptr()
        u64[9].value = dk_c.data_ptr()
        u64[10].value = dv_c.data_ptr()
        u64[11].value = dsto_ptr
        u64[12].value = dqkv.data_ptr()
        u64[13].value = dsti_ptr
        u64[14].value = dw_part.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = n_head
        i32[3].value = tiles_per_b
        i32[4].value = has_r
        i32[5].value = has_qz
        i32[6].value = has_mf
        i32[7].value = has_st
        i32[8].value = has_dstate_out
        i32[9].value = need_dstate_in
        f32[0].value = eps
        for idx in range(15):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(10):
            pa[15 + idx] = sc.i32_addr[idx]
        pa[25] = sc.f32_addr[0]
        _launch_raw(fn_bwd, n_bt, n_head, 1, head_dim, 1, 1, stream_ptr, pa)

        u64[0].value = dw_part.data_ptr()
        u64[1].value = dqw.data_ptr()
        u64[2].value = dkw.data_ptr()
        u64[3].value = dvw.data_ptr()
        i32[0].value = n_bt
        i32[1].value = D
        for idx in range(4):
            pa[idx] = sc.u64_addr[idx]
        pa[4] = sc.i32_addr[0]
        pa[5] = sc.i32_addr[1]
        grid_r = (3 * D * 4 + 127) // 128
        _launch_raw(fn_red, grid_r, 1, 1, 128, 1, 1, stream_ptr, pa)

        dqw_o = dqw.reshape(q_sh)
        dkw_o = dkw.reshape(k_sh)
        dvw_o = dvw.reshape(v_sh)
        if q_dt != torch.float32:
            dqw_o = dqw_o.to(dtype=q_dt)
        if k_dt != torch.float32:
            dkw_o = dkw_o.to(dtype=k_dt)
        if v_dt != torch.float32:
            dvw_o = dvw_o.to(dtype=v_dt)
        d_st_in_out = None
        if need_dstate_in:
            d_st_in_out = dsti if dsti.dtype == st_dt else dsti.to(dtype=st_dt)
        return dqkv, dqw_o, dkw_o, dvw_o, None, None, None, d_st_in_out, None, None, None, None


def fused_kda_qkv_dwconv_l2norm_v4(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor | None,
    q_zero_mask: torch.Tensor | None = None,
    m_fwd_mask: torch.Tensor | None = None,
    H: int = 8,
    dh: int = 64,
    dwconv_state: torch.Tensor | None = None,
    return_final_conv_state: bool = False,
    *,
    eps: float = 1e-6,
    force_eager: bool = False,
):
    """v0.4.0 融合 KDA+ q/k/v 切片、q_zero_mask、m_fwd 隔离因果 k=4 DWConv+SiLU、Q/K L2Norm 与流式尾态。"""
    if (
        (not force_eager)
        and int(dh) in (64, 128)
        and qkv_proj.is_cuda
        and qkv_proj.dtype in (torch.bfloat16, torch.float32)
        and (reset_mask is None or reset_mask.is_cuda)
        and (q_zero_mask is None or q_zero_mask.is_cuda)
        and (m_fwd_mask is None or m_fwd_mask.is_cuda)
        and (dwconv_state is None or dwconv_state.is_cuda)
    ):
        q_o, k_o, v_o, st_o = _FusedKDAQKVDWConvL2NormV4NVRTC.apply(
            qkv_proj, q_conv, k_conv, v_conv,
            reset_mask, q_zero_mask, m_fwd_mask, dwconv_state,
            int(H), int(dh), bool(return_final_conv_state), float(eps),
        )
        if return_final_conv_state:
            return q_o, k_o, v_o, st_o
        return q_o, k_o, v_o
    return fused_kda_qkv_dwconv_l2norm_v4_eager(
        qkv_proj, q_conv, k_conv, v_conv,
        reset_mask, q_zero_mask=q_zero_mask, m_fwd_mask=m_fwd_mask,
        H=int(H), dh=int(dh), dwconv_state=dwconv_state,
        return_final_conv_state=bool(return_final_conv_state), eps=float(eps),
    )


__all__ = [
    "kda_plus_v4_available",
    "get_kda_plus_v4_kernel_info",
    "compile_kda_plus_v4_offline",
    "kda_plus_chunk_wy_v4_eager",
    "kda_plus_chunk_wy_v4_nvrtc",
    "fused_kda_qkv_dwconv_l2norm_v4_eager",
    "fused_kda_qkv_dwconv_l2norm_v4",
]

