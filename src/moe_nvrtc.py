# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ MoE 内核 v2：
- P0-1: 零原子稳定计数排序/重排/反重排（__match_any_sync 计数排序 + uint4 向量化 gather/unpermute，
        消除 64-bit argsort 与 6.3M 次/调用 BF16 全局原子加）
- P0-2: TensorCore Grouped BF16 GEMM v2（16B-XOR 混淆 SMEM + ldmatrix[.trans] 彻底消除 8/16-way
        bank 冲突、2-stage cp.async 异步双缓冲、dw 确定性 Split-K、可选 BF16 影子权重直读、
        双分支 Gate+Up+SwiGLU 融合前/反向核与 _LaunchScratch 零分配参数发射）
- P1-3: 融合 FP32 Router + Top-2 + 6× 稀疏反向核（整张 W_router 常驻 SMEM，零 cat/.float() 中间张量）
- P1-4: Shared FFN 打包单 GEMM（复用 _FusedSwiGLUPackedNVRTC）与 persistent=False BF16 权重影子刷新

工程红线：
- 零第三方运行时依赖：仅标准库 ctypes 加载 nvrtc64_*.dll / libnvrtc.so 与 nvcuda.dll / libcuda.so；
- 原生 sm_{major}{minor} .cubin 编译与 SHA-256 原子磁盘缓存（回退 .ptx），所有二进制缓冲严格 ctypes.c_void_p；
- 宏体内严禁 #pragma unroll；全部核 0B local spill、0 次 DtoH 同步、100% 兼容 torch.cuda.CUDAGraph；
- 100% 保持既有公开接口向后兼容与 checkpoint --resume 零差异（影子权重全部 persistent=False）。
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
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# CUDA Driver API / NVRTC ctypes 封装 + _LaunchScratch 零分配发射缓冲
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
_MODULE_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲（每次发射仅原地更新 .value）。"""

    __slots__ = ("u64", "i32", "i64", "f32", "ptrs_arr", "u64_addr", "i32_addr", "i64_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(14)]
        self.i32 = [ctypes.c_int32(0) for _ in range(12)]
        self.i64 = [ctypes.c_int64(0) for _ in range(4)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 20)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]
        self.i64_addr = [ctypes.addressof(x) for x in self.i64]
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


def _find_nvrtc_dll() -> str:
    """定位 nvrtc64_*.dll / libnvrtc.so（纯文件查找，绝不触碰 CUDA Driver / GPU）。"""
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
    """仅加载 NVRTC 动态库并绑定签名（纯 CPU，不加载 nvcuda.dll、不调用 cuInit / torch.cuda）。"""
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
    """惰性加载 NVRTC 与 CUDA Driver API，二进制缓冲严格绑定 ctypes.c_void_p。"""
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


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_source_nvrtc_raw(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    allow_ptx_fallback: bool = True,
) -> tuple[bytes, str, str]:
    """纯 CPU 调用 NVRTC 编译 CUDA C++ 源码（不触碰 GPU / cuInit），返回 (binary, kind, compile_log)。"""
    nvrtc = _load_nvrtc_only()
    can_cubin = hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts: list[tuple[str, list[str]]] = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    if allow_ptx_fallback or not attempts:
        attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"moe_kernel.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram 失败：{rc}")
        try:
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(log_buf, ctypes.c_void_p))
            log_text = log_buf.value.decode("utf-8", "replace").strip("\x00").strip()
            if rc != 0:
                last_err = (
                    f"{kind} 编译失败 ({nvrtc.nvrtcGetErrorString(rc).decode('utf-8', 'replace')}):\n"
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

    raise RuntimeError(f"NVRTC MoE 编译全部失败：\n{last_err}")


def _parse_cubin_elf_metrics(cubin: bytes) -> dict[str, dict[str, int]]:
    """纯 CPU 解析 NVIDIA 64-bit ELF .cubin，提取各核寄存器数、SMEM 与局部栈帧溢出字节数。"""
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

    metrics: dict[str, dict[str, int]] = {}
    for sh_name, _sh_type, sh_offset, sh_size, _sh_link, sh_info in sections:
        name = _sec_name(sh_name)
        if name.startswith(".text."):
            kname = name[len(".text."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["regs"] = (sh_info >> 24) & 0xFF
        elif name.startswith(".nv.shared."):
            kname = name[len(".nv.shared."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["shared_bytes"] = int(sh_size)
        elif name.startswith(".nv.local."):
            kname = name[len(".nv.local."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(sh_size))
        elif name.startswith(".nv.info."):
            kname = name[len(".nv.info."):]
            entry = metrics.setdefault(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
            data = cubin[sh_offset:sh_offset + sh_size]
            pos = 0
            while pos + 4 <= len(data):
                fmt, attr, val_or_sz = struct.unpack_from("<BBH", data, pos)
                pos += 4
                if fmt == 4:  # EIFMT_SVAL (size in val_or_sz)
                    payload = data[pos:pos + val_or_sz]
                    pos += val_or_sz
                    # EIATTR_FRAME_SIZE = 0x11 (4B frame size), EIATTR_CRS_STACK_SIZE = 0x1e
                    if attr == 0x11 and len(payload) >= 4:
                        frame_sz = struct.unpack_from("<I", payload, 0)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(frame_sz))
                    # EIATTR_MIN_STACK_SIZE = 0x12 (4B sym_idx + 4B stack_size)
                    elif attr == 0x12 and len(payload) >= 8:
                        st_sz = struct.unpack_from("<I", payload, 4)[0]
                        entry["local_spill_bytes"] = max(entry["local_spill_bytes"], int(st_sz))
                elif fmt == 3:  # EIFMT_HVAL (2B inline)
                    pass
                elif fmt == 2:  # EIFMT_BVAL (1B inline)
                    pass
                elif fmt == 1:  # EIFMT_NVAL (no payload)
                    pass
                else:
                    break
    return metrics


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str]) -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（失败时回退 .ptx），带原子 SHA-256 磁盘缓存。"""
    _load_nvrtc_only()
    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1"

    key_payload = (
        f"nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"moe_v2_{digest}.cubin"
    ptx_path = cdir / f"moe_v2_{digest}.ptx"

    if not disable_cache:
        if cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True
        if ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True

    raw, kind, _log = _compile_source_nvrtc_raw(source, sm_major, sm_minor, flags)
    target_path = cubin_path if kind == "cubin" else ptx_path
    if not disable_cache:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, target_path)
    return raw, kind, False


# ---------------------------------------------------------------------------
# 零头文件 NVRTC CUDA C++ 核函数源码（v2）
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r"""
#define BM 64
#define BN 64
#define BK 32

// ---------------------------------------------------------------------------
// 基础内联 PTX 工具（零头文件，严禁在宏体内使用 #pragma unroll）
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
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

static __device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::);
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

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// 16B-XOR 零 bank 冲突 SMEM 混淆索引（已纯 CPU 逐 lane 数学验证 32/32 bank 零冲突）
// - sh_row[64][32] (4 KB): 行主序 [64, 32]，chunk = c >> 3 (0..3), c_swz = chunk ^ ((r >> 1) & 3)
// - sh_tr[32][64]  (4 KB): 行主序 [32, 64]，chunk = c >> 3 (0..7), c_swz = chunk ^ (r & 7)
//   配合硬件 ldmatrix.m8n8.x4.trans 零转置读取，彻底消除旧 load_tile_trans_32x64 8/16-way 冲突！
// ---------------------------------------------------------------------------

static __device__ __forceinline__ int swz_row_off(int r, int c) {
    const int chunk = c >> 3;
    return (r << 5) + (((chunk ^ ((r >> 1) & 3)) << 3) | (c & 7));
}

static __device__ __forceinline__ int swz_tr_off(int r, int c) {
    const int chunk = c >> 3;
    return (r << 6) + (((chunk ^ (r & 7)) << 3) | (c & 7));
}

// 128 线程异步加载 [64, 32] BF16 -> swizzled sh[2048]
static __device__ __forceinline__ void load_row_64x32_bf16_128t(
    unsigned short* sh,
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 2;         // 0..31
    const int c0 = (tid & 3) * 8;    // 0, 8, 16, 24
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 7) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 32;
        const int r_glb = row_start + r_loc;
        unsigned short* dst = sh + swz_row_off(r_loc, c0);
        if (vec_ok) {
            const void* gptr = (r_glb < row_end)
                ? (const void*)(src + (long long)r_glb * total_cols + col_start + c0)
                : (const void*)src;
            cp_async_ca_16(smem_u32(dst), gptr, (r_glb < row_end) ? 16 : 0);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                dst[j] = (r_glb < row_end && c_glb < total_cols)
                    ? src[(long long)r_glb * total_cols + c_glb]
                    : (unsigned short)0;
            }
        }
    }
}

// 256 线程异步加载 [64, 32] BF16 -> swizzled sh[2048]（每线程单条指令）
static __device__ __forceinline__ void load_row_64x32_bf16_256t(
    unsigned short* sh,
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r_loc = tid >> 2;      // 0..63
    const int c0 = (tid & 3) * 8;    // 0, 8, 16, 24
    const int r_glb = row_start + r_loc;
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 7) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);
    unsigned short* dst = sh + swz_row_off(r_loc, c0);
    if (vec_ok) {
        const void* gptr = (r_glb < row_end)
            ? (const void*)(src + (long long)r_glb * total_cols + col_start + c0)
            : (const void*)src;
        cp_async_ca_16(smem_u32(dst), gptr, (r_glb < row_end) ? 16 : 0);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c_glb = col_start + c0 + j;
            dst[j] = (r_glb < row_end && c_glb < total_cols)
                ? src[(long long)r_glb * total_cols + c_glb]
                : (unsigned short)0;
        }
    }
}

// 128 线程异步加载 [32, 64] BF16 行主序 -> swizzled sh[2048]（零手动转置、零 bank 冲突）
static __device__ __forceinline__ void load_tr_32x64_bf16_128t(
    unsigned short* sh,
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 3;         // 0..15
    const int c0 = (tid & 7) * 8;    // 0, 8, ..., 56
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 7) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 16;
        const int r_glb = row_start + r_loc;
        unsigned short* dst = sh + swz_tr_off(r_loc, c0);
        if (vec_ok) {
            const void* gptr = (r_glb < row_end)
                ? (const void*)(src + (long long)r_glb * total_cols + col_start + c0)
                : (const void*)src;
            cp_async_ca_16(smem_u32(dst), gptr, (r_glb < row_end) ? 16 : 0);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                dst[j] = (r_glb < row_end && c_glb < total_cols)
                    ? src[(long long)r_glb * total_cols + c_glb]
                    : (unsigned short)0;
            }
        }
    }
}

// 256 线程异步加载 [32, 64] BF16 行主序 -> swizzled sh[2048]
static __device__ __forceinline__ void load_tr_32x64_bf16_256t(
    unsigned short* sh,
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r_loc = tid >> 3;      // 0..31
    const int c0 = (tid & 7) * 8;    // 0, 8, ..., 56
    const int r_glb = row_start + r_loc;
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 7) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);
    unsigned short* dst = sh + swz_tr_off(r_loc, c0);
    if (vec_ok) {
        const void* gptr = (r_glb < row_end)
            ? (const void*)(src + (long long)r_glb * total_cols + col_start + c0)
            : (const void*)src;
        cp_async_ca_16(smem_u32(dst), gptr, (r_glb < row_end) ? 16 : 0);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c_glb = col_start + c0 + j;
            dst[j] = (r_glb < row_end && c_glb < total_cols)
                ? src[(long long)r_glb * total_cols + c_glb]
                : (unsigned short)0;
        }
    }
}

// 128 线程加载 FP32 [64, 32] -> BF16 swizzled sh[2048]
static __device__ __forceinline__ void load_row_64x32_f32_128t(
    unsigned short* sh,
    const float* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 2;
    const int c0 = (tid & 3) * 8;
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 3) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 32;
        const int r_glb = row_start + r_loc;
        unsigned short* dst = sh + swz_row_off(r_loc, c0);
        if (vec_ok) {
            uint4 packed;
            if (r_glb < row_end) {
                const float* row_p = src + (long long)r_glb * total_cols + col_start + c0;
                const float4 v0 = *reinterpret_cast<const float4*>(row_p);
                const float4 v1 = *reinterpret_cast<const float4*>(row_p + 4);
                packed.x = f32x2_to_bf16x2(v0.x, v0.y);
                packed.y = f32x2_to_bf16x2(v0.z, v0.w);
                packed.z = f32x2_to_bf16x2(v1.x, v1.y);
                packed.w = f32x2_to_bf16x2(v1.z, v1.w);
            } else {
                packed = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(dst) = packed;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                dst[j] = (r_glb < row_end && c_glb < total_cols)
                    ? f32_to_bf16(src[(long long)r_glb * total_cols + c_glb])
                    : (unsigned short)0;
            }
        }
    }
}

// 256 线程加载 FP32 [64, 32] -> BF16 swizzled sh[2048]
static __device__ __forceinline__ void load_row_64x32_f32_256t(
    unsigned short* sh,
    const float* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r_loc = tid >> 2;
    const int c0 = (tid & 3) * 8;
    const int r_glb = row_start + r_loc;
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 3) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);
    unsigned short* dst = sh + swz_row_off(r_loc, c0);
    if (vec_ok) {
        uint4 packed;
        if (r_glb < row_end) {
            const float* row_p = src + (long long)r_glb * total_cols + col_start + c0;
            const float4 v0 = *reinterpret_cast<const float4*>(row_p);
            const float4 v1 = *reinterpret_cast<const float4*>(row_p + 4);
            packed.x = f32x2_to_bf16x2(v0.x, v0.y);
            packed.y = f32x2_to_bf16x2(v0.z, v0.w);
            packed.z = f32x2_to_bf16x2(v1.x, v1.y);
            packed.w = f32x2_to_bf16x2(v1.z, v1.w);
        } else {
            packed = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(dst) = packed;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c_glb = col_start + c0 + j;
            dst[j] = (r_glb < row_end && c_glb < total_cols)
                ? f32_to_bf16(src[(long long)r_glb * total_cols + c_glb])
                : (unsigned short)0;
        }
    }
}

// 128 线程加载 FP32 [32, 64] 行主序 -> BF16 swizzled sh[2048]（128-bit uint4 零 bank 冲突写，配合 ldmatrix.trans！）
static __device__ __forceinline__ void load_tr_32x64_f32_128t(
    unsigned short* sh,
    const float* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 3;
    const int c0 = (tid & 7) * 8;
    const bool aligned = ((((unsigned long long)src) & 15ULL) == 0ULL) && ((total_cols & 3) == 0);
    const bool vec_ok = aligned && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 16;
        const int r_glb = row_start + r_loc;
        unsigned short* dst = sh + swz_tr_off(r_loc, c0);
        if (vec_ok) {
            uint4 packed;
            if (r_glb < row_end) {
                const float* row_p = src + (long long)r_glb * total_cols + col_start + c0;
                const float4 v0 = *reinterpret_cast<const float4*>(row_p);
                const float4 v1 = *reinterpret_cast<const float4*>(row_p + 4);
                packed.x = f32x2_to_bf16x2(v0.x, v0.y);
                packed.y = f32x2_to_bf16x2(v0.z, v0.w);
                packed.z = f32x2_to_bf16x2(v1.x, v1.y);
                packed.w = f32x2_to_bf16x2(v1.z, v1.w);
            } else {
                packed = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(dst) = packed;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                dst[j] = (r_glb < row_end && c_glb < total_cols)
                    ? f32_to_bf16(src[(long long)r_glb * total_cols + c_glb])
                    : (unsigned short)0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-level ldmatrix[.trans] + TensorCore MMA（4-warp 128t 与 8-warp 256t 双模式）
// ---------------------------------------------------------------------------

// 4-warp NT: A in sh_row[64][32], B in sh_row[64][32]
static __device__ __forceinline__ void mma_k32_nt_128t(
    float acc[2][4][4],
    const unsigned short* sh_A,
    const unsigned short* sh_B,
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int a0[2], a1[2], a2[2], a3[2];
        unsigned int b0[4], b1[4];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = warp_m * 32 + mi * 16 + (lane & 15);
            const int c = k_off + ((lane >> 4) << 3);
            ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], smem_u32(sh_A + swz_row_off(r, c)));
        }
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int r = warp_n * 32 + nb * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int c = k_off + (((lane >> 3) & 1) << 3);
            ldmatrix_x4(b0[nb * 2], b1[nb * 2], b0[nb * 2 + 1], b1[nb * 2 + 1], smem_u32(sh_B + swz_row_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k16_bf16(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi],
                    b0[ni], b1[ni],
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                );
            }
        }
    }
}

// 4-warp NN: dY in sh_row[64][32], B in sh_tr[32][64] (ldmatrix.trans!)
static __device__ __forceinline__ void mma_k32_nn_128t(
    float acc[2][4][4],
    const unsigned short* sh_A,
    const unsigned short* sh_B,
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int a0[2], a1[2], a2[2], a3[2];
        unsigned int b0[4], b1[4];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = warp_m * 32 + mi * 16 + (lane & 15);
            const int c = k_off + ((lane >> 4) << 3);
            ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], smem_u32(sh_A + swz_row_off(r, c)));
        }
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int r = k_off + (lane & 15);
            const int c = warp_n * 32 + nb * 16 + ((lane >> 4) << 3);
            ldmatrix_x4_trans(b0[nb * 2], b1[nb * 2], b0[nb * 2 + 1], b1[nb * 2 + 1], smem_u32(sh_B + swz_tr_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k16_bf16(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi],
                    b0[ni], b1[ni],
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                );
            }
        }
    }
}

// 4-warp DW: dY in sh_tr[32][64], A in sh_tr[32][64] (双 ldmatrix.trans 零 bank 冲突!)
static __device__ __forceinline__ void mma_k32_dw_128t(
    float acc[2][4][4],
    const unsigned short* sh_A,
    const unsigned short* sh_B,
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int a0[2], a1[2], a2[2], a3[2];
        unsigned int b0[4], b1[4];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = k_off + ((lane >> 4) << 3) + (lane & 7);
            const int c = warp_m * 32 + mi * 16 + (((lane >> 3) & 1) << 3);
            ldmatrix_x4_trans(a0[mi], a1[mi], a2[mi], a3[mi], smem_u32(sh_A + swz_tr_off(r, c)));
        }
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const int r = k_off + (lane & 15);
            const int c = warp_n * 32 + nb * 16 + ((lane >> 4) << 3);
            ldmatrix_x4_trans(b0[nb * 2], b1[nb * 2], b0[nb * 2 + 1], b1[nb * 2 + 1], smem_u32(sh_B + swz_tr_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k16_bf16(
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi],
                    b0[ni], b1[ni],
                    acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]
                );
            }
        }
    }
}

// 8-warp (256t) 双分支 NT: 单次读取 sh_A，同时累加 acc_g[2][2][4] 与 acc_u[2][2][4]（总仅 32 regs/线程 -> 0B spill!）
static __device__ __forceinline__ void mma_k32_dual_nt_256t(
    float acc_g[2][2][4],
    float acc_u[2][2][4],
    const unsigned short* sh_A,
    const unsigned short* sh_Bg,
    const unsigned short* sh_Bu,
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int a0[2], a1[2], a2[2], a3[2];
        unsigned int bg0[2], bg1[2], bu0[2], bu1[2];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = warp_m * 32 + mi * 16 + (lane & 15);
            const int c = k_off + ((lane >> 4) << 3);
            ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], smem_u32(sh_A + swz_row_off(r, c)));
        }
        {
            const int r = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7);
            const int c = k_off + (((lane >> 3) & 1) << 3);
            ldmatrix_x4(bg0[0], bg1[0], bg0[1], bg1[1], smem_u32(sh_Bg + swz_row_off(r, c)));
            ldmatrix_x4(bu0[0], bu1[0], bu0[1], bu1[1], smem_u32(sh_Bu + swz_row_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                mma_m16n8k16_bf16(
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi],
                    bg0[ni], bg1[ni],
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3]
                );
                mma_m16n8k16_bf16(
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
                    a0[mi], a1[mi], a2[mi], a3[mi],
                    bu0[ni], bu1[ni],
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3]
                );
            }
        }
    }
}

// 8-warp (256t) 双分支 DW: 单次加载 sh_B (A=xe)，同步算 dBg = dG^T @ A 与 dBu = dU^T @ A
static __device__ __forceinline__ void mma_k32_dual_dw_256t(
    float acc_g[2][2][4],
    float acc_u[2][2][4],
    const unsigned short* sh_dG,
    const unsigned short* sh_dU,
    const unsigned short* sh_B,
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int ag0[2], ag1[2], ag2[2], ag3[2];
        unsigned int au0[2], au1[2], au2[2], au3[2];
        unsigned int b0[2], b1[2];

        {
            const int r = k_off + (lane & 15);
            const int c = warp_n * 16 + ((lane >> 4) << 3);
            ldmatrix_x4_trans(b0[0], b1[0], b0[1], b1[1], smem_u32(sh_B + swz_tr_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r = k_off + ((lane >> 4) << 3) + (lane & 7);
            const int c = warp_m * 32 + mi * 16 + (((lane >> 3) & 1) << 3);
            ldmatrix_x4_trans(ag0[mi], ag1[mi], ag2[mi], ag3[mi], smem_u32(sh_dG + swz_tr_off(r, c)));
            ldmatrix_x4_trans(au0[mi], au1[mi], au2[mi], au3[mi], smem_u32(sh_dU + swz_tr_off(r, c)));
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                mma_m16n8k16_bf16(
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
                    ag0[mi], ag1[mi], ag2[mi], ag3[mi],
                    b0[ni], b1[ni],
                    acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3]
                );
                mma_m16n8k16_bf16(
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
                    au0[mi], au1[mi], au2[mi], au3[mi],
                    b0[ni], b1[ni],
                    acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 输出写出辅助（BF16 / FP32 / 融合 SwiGLU Epilogue）
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void store_tile_bf16(
    unsigned short* __restrict__ out,
    const float acc[2][4][4],
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    const bool even_cols = ((total_cols & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_start + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = col_start + warp_n * 32 + ni * 8 + 2 * t;
            if (even_cols && (c0 + 1 < total_cols)) {
                if (r0 < row_end) {
                    *reinterpret_cast<unsigned int*>(out + (long long)r0 * total_cols + c0) =
                        f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r1 < row_end) {
                    *reinterpret_cast<unsigned int*>(out + (long long)r1 * total_cols + c0) =
                        f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            } else {
                if (r0 < row_end) {
                    if (c0 < total_cols) out[(long long)r0 * total_cols + c0] = f32_to_bf16(acc[mi][ni][0]);
                    if (c0 + 1 < total_cols) out[(long long)r0 * total_cols + c0 + 1] = f32_to_bf16(acc[mi][ni][1]);
                }
                if (r1 < row_end) {
                    if (c0 < total_cols) out[(long long)r1 * total_cols + c0] = f32_to_bf16(acc[mi][ni][2]);
                    if (c0 + 1 < total_cols) out[(long long)r1 * total_cols + c0 + 1] = f32_to_bf16(acc[mi][ni][3]);
                }
            }
        }
    }
}

static __device__ __forceinline__ void store_tile_f32(
    float* __restrict__ out,
    const float acc[2][4][4],
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int warp_m,
    int warp_n,
    int g,
    int t,
    int accum
) {
    const bool even_cols = ((total_cols & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_start + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = col_start + warp_n * 32 + ni * 8 + 2 * t;
            if (even_cols && (c0 + 1 < total_cols)) {
                if (r0 < row_end) {
                    float2* p = reinterpret_cast<float2*>(out + (long long)r0 * total_cols + c0);
                    if (accum) {
                        float2 prev = *p;
                        *p = make_float2(prev.x + acc[mi][ni][0], prev.y + acc[mi][ni][1]);
                    } else {
                        *p = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    }
                }
                if (r1 < row_end) {
                    float2* p = reinterpret_cast<float2*>(out + (long long)r1 * total_cols + c0);
                    if (accum) {
                        float2 prev = *p;
                        *p = make_float2(prev.x + acc[mi][ni][2], prev.y + acc[mi][ni][3]);
                    } else {
                        *p = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            } else {
                if (r0 < row_end) {
                    if (c0 < total_cols) {
                        if (accum) out[(long long)r0 * total_cols + c0] += acc[mi][ni][0];
                        else out[(long long)r0 * total_cols + c0] = acc[mi][ni][0];
                    }
                    if (c0 + 1 < total_cols) {
                        if (accum) out[(long long)r0 * total_cols + c0 + 1] += acc[mi][ni][1];
                        else out[(long long)r0 * total_cols + c0 + 1] = acc[mi][ni][1];
                    }
                }
                if (r1 < row_end) {
                    if (c0 < total_cols) {
                        if (accum) out[(long long)r1 * total_cols + c0] += acc[mi][ni][2];
                        else out[(long long)r1 * total_cols + c0] = acc[mi][ni][2];
                    }
                    if (c0 + 1 < total_cols) {
                        if (accum) out[(long long)r1 * total_cols + c0 + 1] += acc[mi][ni][3];
                        else out[(long long)r1 * total_cols + c0 + 1] = acc[mi][ni][3];
                    }
                }
            }
        }
    }
}

static __device__ __forceinline__ void store_tile_f32_256t(
    float* __restrict__ out,
    const float acc[2][2][4],
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int warp_m,
    int warp_n,
    int g,
    int t,
    int accum
) {
    const bool even_cols = ((total_cols & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_start + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = col_start + warp_n * 16 + ni * 8 + 2 * t;
            if (even_cols && (c0 + 1 < total_cols)) {
                if (r0 < row_end) {
                    float2* p = reinterpret_cast<float2*>(out + (long long)r0 * total_cols + c0);
                    if (accum) {
                        float2 prev = *p;
                        *p = make_float2(prev.x + acc[mi][ni][0], prev.y + acc[mi][ni][1]);
                    } else {
                        *p = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    }
                }
                if (r1 < row_end) {
                    float2* p = reinterpret_cast<float2*>(out + (long long)r1 * total_cols + c0);
                    if (accum) {
                        float2 prev = *p;
                        *p = make_float2(prev.x + acc[mi][ni][2], prev.y + acc[mi][ni][3]);
                    } else {
                        *p = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            } else {
                if (r0 < row_end) {
                    if (c0 < total_cols) {
                        if (accum) out[(long long)r0 * total_cols + c0] += acc[mi][ni][0];
                        else out[(long long)r0 * total_cols + c0] = acc[mi][ni][0];
                    }
                    if (c0 + 1 < total_cols) {
                        if (accum) out[(long long)r0 * total_cols + c0 + 1] += acc[mi][ni][1];
                        else out[(long long)r0 * total_cols + c0 + 1] = acc[mi][ni][1];
                    }
                }
                if (r1 < row_end) {
                    if (c0 < total_cols) {
                        if (accum) out[(long long)r1 * total_cols + c0] += acc[mi][ni][2];
                        else out[(long long)r1 * total_cols + c0] = acc[mi][ni][2];
                    }
                    if (c0 + 1 < total_cols) {
                        if (accum) out[(long long)r1 * total_cols + c0 + 1] += acc[mi][ni][3];
                        else out[(long long)r1 * total_cols + c0 + 1] = acc[mi][ni][3];
                    }
                }
            }
        }
    }
}

static __device__ __forceinline__ void store_dual_swiglu_256t(
    unsigned short* __restrict__ G_out,
    unsigned short* __restrict__ U_out,
    unsigned short* __restrict__ H_out,
    const float acc_g[2][2][4],
    const float acc_u[2][2][4],
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    const bool even_cols = ((total_cols & 1) == 0);
    const bool save_gu = (G_out != nullptr) && (U_out != nullptr);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_start + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = col_start + warp_n * 16 + ni * 8 + 2 * t;
            const float h0 = silu_f32(acc_g[mi][ni][0]) * acc_u[mi][ni][0];
            const float h1 = silu_f32(acc_g[mi][ni][1]) * acc_u[mi][ni][1];
            const float h2 = silu_f32(acc_g[mi][ni][2]) * acc_u[mi][ni][2];
            const float h3 = silu_f32(acc_g[mi][ni][3]) * acc_u[mi][ni][3];
            if (even_cols && (c0 + 1 < total_cols)) {
                if (r0 < row_end) {
                    const long long idx0 = (long long)r0 * total_cols + c0;
                    *reinterpret_cast<unsigned int*>(H_out + idx0) = f32x2_to_bf16x2(h0, h1);
                    if (save_gu) {
                        *reinterpret_cast<unsigned int*>(G_out + idx0) = f32x2_to_bf16x2(acc_g[mi][ni][0], acc_g[mi][ni][1]);
                        *reinterpret_cast<unsigned int*>(U_out + idx0) = f32x2_to_bf16x2(acc_u[mi][ni][0], acc_u[mi][ni][1]);
                    }
                }
                if (r1 < row_end) {
                    const long long idx1 = (long long)r1 * total_cols + c0;
                    *reinterpret_cast<unsigned int*>(H_out + idx1) = f32x2_to_bf16x2(h2, h3);
                    if (save_gu) {
                        *reinterpret_cast<unsigned int*>(G_out + idx1) = f32x2_to_bf16x2(acc_g[mi][ni][2], acc_g[mi][ni][3]);
                        *reinterpret_cast<unsigned int*>(U_out + idx1) = f32x2_to_bf16x2(acc_u[mi][ni][2], acc_u[mi][ni][3]);
                    }
                }
            } else {
                if (r0 < row_end) {
                    const long long base0 = (long long)r0 * total_cols + c0;
                    if (c0 < total_cols) {
                        H_out[base0] = f32_to_bf16(h0);
                        if (save_gu) { G_out[base0] = f32_to_bf16(acc_g[mi][ni][0]); U_out[base0] = f32_to_bf16(acc_u[mi][ni][0]); }
                    }
                    if (c0 + 1 < total_cols) {
                        H_out[base0 + 1] = f32_to_bf16(h1);
                        if (save_gu) { G_out[base0 + 1] = f32_to_bf16(acc_g[mi][ni][1]); U_out[base0 + 1] = f32_to_bf16(acc_u[mi][ni][1]); }
                    }
                }
                if (r1 < row_end) {
                    const long long base1 = (long long)r1 * total_cols + c0;
                    if (c0 < total_cols) {
                        H_out[base1] = f32_to_bf16(h2);
                        if (save_gu) { G_out[base1] = f32_to_bf16(acc_g[mi][ni][2]); U_out[base1] = f32_to_bf16(acc_u[mi][ni][2]); }
                    }
                    if (c0 + 1 < total_cols) {
                        H_out[base1 + 1] = f32_to_bf16(h3);
                        if (save_gu) { G_out[base1 + 1] = f32_to_bf16(acc_g[mi][ni][3]); U_out[base1 + 1] = f32_to_bf16(acc_u[mi][ni][3]); }
                    }
                }
            }
        }
    }
}

static __device__ __forceinline__ void store_swiglu_bwd_epilogue_128t(
    const unsigned short* __restrict__ G_in,
    const unsigned short* __restrict__ U_in,
    unsigned short* __restrict__ dG_out,
    unsigned short* __restrict__ dU_out,
    const float acc_dh[2][4][4],
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    const bool even_cols = ((total_cols & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = row_start + warp_m * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = col_start + warp_n * 32 + ni * 8 + 2 * t;
            if (even_cols && (c0 + 1 < total_cols)) {
                if (r0 < row_end) {
                    const long long idx0 = (long long)r0 * total_cols + c0;
                    const unsigned int g2 = *reinterpret_cast<const unsigned int*>(G_in + idx0);
                    const unsigned int u2 = *reinterpret_cast<const unsigned int*>(U_in + idx0);
                    const float gv0 = bf16_to_f32((unsigned short)(g2 & 0xffffu));
                    const float gv1 = bf16_to_f32((unsigned short)(g2 >> 16));
                    const float uv0 = bf16_to_f32((unsigned short)(u2 & 0xffffu));
                    const float uv1 = bf16_to_f32((unsigned short)(u2 >> 16));
                    const float s0 = 1.0f / (1.0f + expf(-gv0));
                    const float s1 = 1.0f / (1.0f + expf(-gv1));
                    const float dy0 = acc_dh[mi][ni][0];
                    const float dy1 = acc_dh[mi][ni][1];
                    *reinterpret_cast<unsigned int*>(dG_out + idx0) = f32x2_to_bf16x2(
                        dy0 * uv0 * s0 * (1.0f + gv0 * (1.0f - s0)),
                        dy1 * uv1 * s1 * (1.0f + gv1 * (1.0f - s1))
                    );
                    *reinterpret_cast<unsigned int*>(dU_out + idx0) = f32x2_to_bf16x2(
                        dy0 * gv0 * s0,
                        dy1 * gv1 * s1
                    );
                }
                if (r1 < row_end) {
                    const long long idx1 = (long long)r1 * total_cols + c0;
                    const unsigned int g2 = *reinterpret_cast<const unsigned int*>(G_in + idx1);
                    const unsigned int u2 = *reinterpret_cast<const unsigned int*>(U_in + idx1);
                    const float gv0 = bf16_to_f32((unsigned short)(g2 & 0xffffu));
                    const float gv1 = bf16_to_f32((unsigned short)(g2 >> 16));
                    const float uv0 = bf16_to_f32((unsigned short)(u2 & 0xffffu));
                    const float uv1 = bf16_to_f32((unsigned short)(u2 >> 16));
                    const float s0 = 1.0f / (1.0f + expf(-gv0));
                    const float s1 = 1.0f / (1.0f + expf(-gv1));
                    const float dy0 = acc_dh[mi][ni][2];
                    const float dy1 = acc_dh[mi][ni][3];
                    *reinterpret_cast<unsigned int*>(dG_out + idx1) = f32x2_to_bf16x2(
                        dy0 * uv0 * s0 * (1.0f + gv0 * (1.0f - s0)),
                        dy1 * uv1 * s1 * (1.0f + gv1 * (1.0f - s1))
                    );
                    *reinterpret_cast<unsigned int*>(dU_out + idx1) = f32x2_to_bf16x2(
                        dy0 * gv0 * s0,
                        dy1 * gv1 * s1
                    );
                }
            } else {
                if (r0 < row_end) {
                    const long long base0 = (long long)r0 * total_cols + c0;
                    if (c0 < total_cols) {
                        const float gv = bf16_to_f32(G_in[base0]);
                        const float uv = bf16_to_f32(U_in[base0]);
                        const float s = 1.0f / (1.0f + expf(-gv));
                        const float dy = acc_dh[mi][ni][0];
                        dG_out[base0] = f32_to_bf16(dy * uv * s * (1.0f + gv * (1.0f - s)));
                        dU_out[base0] = f32_to_bf16(dy * gv * s);
                    }
                    if (c0 + 1 < total_cols) {
                        const float gv = bf16_to_f32(G_in[base0 + 1]);
                        const float uv = bf16_to_f32(U_in[base0 + 1]);
                        const float s = 1.0f / (1.0f + expf(-gv));
                        const float dy = acc_dh[mi][ni][1];
                        dG_out[base0 + 1] = f32_to_bf16(dy * uv * s * (1.0f + gv * (1.0f - s)));
                        dU_out[base0 + 1] = f32_to_bf16(dy * gv * s);
                    }
                }
                if (r1 < row_end) {
                    const long long base1 = (long long)r1 * total_cols + c0;
                    if (c0 < total_cols) {
                        const float gv = bf16_to_f32(G_in[base1]);
                        const float uv = bf16_to_f32(U_in[base1]);
                        const float s = 1.0f / (1.0f + expf(-gv));
                        const float dy = acc_dh[mi][ni][2];
                        dG_out[base1] = f32_to_bf16(dy * uv * s * (1.0f + gv * (1.0f - s)));
                        dU_out[base1] = f32_to_bf16(dy * gv * s);
                    }
                    if (c0 + 1 < total_cols) {
                        const float gv = bf16_to_f32(G_in[base1 + 1]);
                        const float uv = bf16_to_f32(U_in[base1 + 1]);
                        const float s = 1.0f / (1.0f + expf(-gv));
                        const float dy = acc_dh[mi][ni][3];
                        dG_out[base1 + 1] = f32_to_bf16(dy * uv * s * (1.0f + gv * (1.0f - s)));
                        dU_out[base1 + 1] = f32_to_bf16(dy * gv * s);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1a) Forward NT (BF16 权重直读, 2-stage cp.async + ldmatrix)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_nt_bf16_kernel(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const int* __restrict__ offs,
    unsigned short* __restrict__ Y,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BN * BK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BN - 1) / BN;
    const int n_iters = (K + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * n_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const unsigned short* Be = B + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / n_tiles;
            const int n_tile = local_t - m_tile * n_tiles;
            const int m0 = m_start + m_tile * BM;
            const int n0 = n_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], A, m0, m_end, 0, K, tid);
                load_row_64x32_bf16_128t(sh_B[0], Be, n0, N, 0, K, tid);
                cp_async_commit();
                for (int ki = 0; ki < n_iters; ++ki) {
                    const int cur = ki & 1;
                    const int nxt = cur ^ 1;
                    if (ki + 1 < n_iters) {
                        const int k_nxt = (ki + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], A, m0, m_end, k_nxt, K, tid);
                        load_row_64x32_bf16_128t(sh_B[nxt], Be, n0, N, k_nxt, K, tid);
                        cp_async_commit();
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nt_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(Y, acc, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 1b) Forward NT (FP32 主权重直读, 2-stage A cp.async + ldmatrix)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_nt_bf16_w32_kernel(
    const unsigned short* __restrict__ A,
    const float* __restrict__ B,
    const int* __restrict__ offs,
    unsigned short* __restrict__ Y,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BN * BK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BN - 1) / BN;
    const int n_iters = (K + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * n_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const float* Be = B + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / n_tiles;
            const int n_tile = local_t - m_tile * n_tiles;
            const int m0 = m_start + m_tile * BM;
            const int n0 = n_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], A, m0, m_end, 0, K, tid);
                cp_async_commit();
                load_row_64x32_f32_128t(sh_B[0], Be, n0, N, 0, K, tid);
                for (int ki = 0; ki < n_iters; ++ki) {
                    const int cur = ki & 1;
                    const int nxt = cur ^ 1;
                    if (ki + 1 < n_iters) {
                        const int k_nxt = (ki + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], A, m0, m_end, k_nxt, K, tid);
                        cp_async_commit();
                        load_row_64x32_f32_128t(sh_B[nxt], Be, n0, N, k_nxt, K, tid);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nt_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(Y, acc, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 1c/1d) Forward Dual Gate+Up+SwiGLU（8-warp 256t，单次读 A，寄存器内直接 SwiGLU，0B spill）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void grouped_gemm_dual_swiglu_fwd_bf16_kernel(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ Bg,
    const unsigned short* __restrict__ Bu,
    const int* __restrict__ offs,
    unsigned short* __restrict__ G_out,
    unsigned short* __restrict__ U_out,
    unsigned short* __restrict__ H_out,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_Bg[2][BN * BK];
    __shared__ unsigned short sh_Bu[2][BN * BK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 2;  // 0..1
    const int warp_n = warp_id & 3;   // 0..3

    const int n_tiles = (N + BN - 1) / BN;
    const int n_iters = (K + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * n_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const unsigned short* Bge = Bg + (long long)e * N * K;
        const unsigned short* Bue = Bu + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / n_tiles;
            const int n_tile = local_t - m_tile * n_tiles;
            const int m0 = m_start + m_tile * BM;
            const int n0 = n_tile * BN;

            float acc_g[2][2][4];
            float acc_u[2][2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
                    acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
                    acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
                    acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_256t(sh_A[0], A, m0, m_end, 0, K, tid);
                load_row_64x32_bf16_256t(sh_Bg[0], Bge, n0, N, 0, K, tid);
                load_row_64x32_bf16_256t(sh_Bu[0], Bue, n0, N, 0, K, tid);
                cp_async_commit();
                for (int ki = 0; ki < n_iters; ++ki) {
                    const int cur = ki & 1;
                    const int nxt = cur ^ 1;
                    if (ki + 1 < n_iters) {
                        const int k_nxt = (ki + 1) * BK;
                        load_row_64x32_bf16_256t(sh_A[nxt], A, m0, m_end, k_nxt, K, tid);
                        load_row_64x32_bf16_256t(sh_Bg[nxt], Bge, n0, N, k_nxt, K, tid);
                        load_row_64x32_bf16_256t(sh_Bu[nxt], Bue, n0, N, k_nxt, K, tid);
                        cp_async_commit();
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_dual_nt_256t(acc_g, acc_u, sh_A[cur], sh_Bg[cur], sh_Bu[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_dual_swiglu_256t(G_out, U_out, H_out, acc_g, acc_u, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void grouped_gemm_dual_swiglu_fwd_w32_kernel(
    const unsigned short* __restrict__ A,
    const float* __restrict__ Bg,
    const float* __restrict__ Bu,
    const int* __restrict__ offs,
    unsigned short* __restrict__ G_out,
    unsigned short* __restrict__ U_out,
    unsigned short* __restrict__ H_out,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_Bg[2][BN * BK];
    __shared__ unsigned short sh_Bu[2][BN * BK];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;

    const int n_tiles = (N + BN - 1) / BN;
    const int n_iters = (K + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * n_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const float* Bge = Bg + (long long)e * N * K;
        const float* Bue = Bu + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / n_tiles;
            const int n_tile = local_t - m_tile * n_tiles;
            const int m0 = m_start + m_tile * BM;
            const int n0 = n_tile * BN;

            float acc_g[2][2][4];
            float acc_u[2][2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
                    acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
                    acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
                    acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_256t(sh_A[0], A, m0, m_end, 0, K, tid);
                cp_async_commit();
                load_row_64x32_f32_256t(sh_Bg[0], Bge, n0, N, 0, K, tid);
                load_row_64x32_f32_256t(sh_Bu[0], Bue, n0, N, 0, K, tid);
                for (int ki = 0; ki < n_iters; ++ki) {
                    const int cur = ki & 1;
                    const int nxt = cur ^ 1;
                    if (ki + 1 < n_iters) {
                        const int k_nxt = (ki + 1) * BK;
                        load_row_64x32_bf16_256t(sh_A[nxt], A, m0, m_end, k_nxt, K, tid);
                        cp_async_commit();
                        load_row_64x32_f32_256t(sh_Bg[nxt], Bge, n0, N, k_nxt, K, tid);
                        load_row_64x32_f32_256t(sh_Bu[nxt], Bue, n0, N, k_nxt, K, tid);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_dual_nt_256t(acc_g, acc_u, sh_A[cur], sh_Bg[cur], sh_Bu[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_dual_swiglu_256t(G_out, U_out, H_out, acc_g, acc_u, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 2a/2b) Backward dA NN: dA = dY @ B（零 bank 冲突 sh_tr + ldmatrix.trans + 2-stage）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_nn_bf16_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ B,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dA,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    const int n_iters = (N + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const unsigned short* Be = B + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dY, m0, m_end, 0, N, tid);
                load_tr_32x64_bf16_128t(sh_B[0], Be, 0, N, k0, K, tid);
                cp_async_commit();
                for (int ni_k = 0; ni_k < n_iters; ++ni_k) {
                    const int cur = ni_k & 1;
                    const int nxt = cur ^ 1;
                    if (ni_k + 1 < n_iters) {
                        const int n_nxt = (ni_k + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], dY, m0, m_end, n_nxt, N, tid);
                        load_tr_32x64_bf16_128t(sh_B[nxt], Be, n_nxt, N, k0, K, tid);
                        cp_async_commit();
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_nn_bf16_w32_kernel(
    const unsigned short* __restrict__ dY,
    const float* __restrict__ B,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dA,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    const int n_iters = (N + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const float* Be = B + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dY, m0, m_end, 0, N, tid);
                cp_async_commit();
                load_tr_32x64_f32_128t(sh_B[0], Be, 0, N, k0, K, tid);
                for (int ni_k = 0; ni_k < n_iters; ++ni_k) {
                    const int cur = ni_k & 1;
                    const int nxt = cur ^ 1;
                    if (ni_k + 1 < n_iters) {
                        const int n_nxt = (ni_k + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], dY, m0, m_end, n_nxt, N, tid);
                        cp_async_commit();
                        load_tr_32x64_f32_128t(sh_B[nxt], Be, n_nxt, N, k0, K, tid);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 2c/2d) Backward w_down dA + SwiGLU bwd 融合核（直接从寄存器 dh 产出 dG, dU，零 dh 缓冲！）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_down_da_swiglu_bwd_bf16_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ B_down,
    const unsigned short* __restrict__ G_in,
    const unsigned short* __restrict__ U_in,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dG_out,
    unsigned short* __restrict__ dU_out,
    int E,
    int D_model,
    int D_routed
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (D_routed + BN - 1) / BN;
    const int n_iters = (D_model + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const unsigned short* Be = B_down + (long long)e * D_model * D_routed;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dY, m0, m_end, 0, D_model, tid);
                load_tr_32x64_bf16_128t(sh_B[0], Be, 0, D_model, k0, D_routed, tid);
                cp_async_commit();
                for (int ni_k = 0; ni_k < n_iters; ++ni_k) {
                    const int cur = ni_k & 1;
                    const int nxt = cur ^ 1;
                    if (ni_k + 1 < n_iters) {
                        const int n_nxt = (ni_k + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], dY, m0, m_end, n_nxt, D_model, tid);
                        load_tr_32x64_bf16_128t(sh_B[nxt], Be, n_nxt, D_model, k0, D_routed, tid);
                        cp_async_commit();
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_swiglu_bwd_epilogue_128t(G_in, U_in, dG_out, dU_out, acc, m0, m_end, k0, D_routed, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_down_da_swiglu_bwd_w32_kernel(
    const unsigned short* __restrict__ dY,
    const float* __restrict__ B_down,
    const unsigned short* __restrict__ G_in,
    const unsigned short* __restrict__ U_in,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dG_out,
    unsigned short* __restrict__ dU_out,
    int E,
    int D_model,
    int D_routed
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (D_routed + BN - 1) / BN;
    const int n_iters = (D_model + BK - 1) / BK;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const float* Be = B_down + (long long)e * D_model * D_routed;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (n_iters > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dY, m0, m_end, 0, D_model, tid);
                cp_async_commit();
                load_tr_32x64_f32_128t(sh_B[0], Be, 0, D_model, k0, D_routed, tid);
                for (int ni_k = 0; ni_k < n_iters; ++ni_k) {
                    const int cur = ni_k & 1;
                    const int nxt = cur ^ 1;
                    if (ni_k + 1 < n_iters) {
                        const int n_nxt = (ni_k + 1) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], dY, m0, m_end, n_nxt, D_model, tid);
                        cp_async_commit();
                        load_tr_32x64_f32_128t(sh_B[nxt], Be, n_nxt, D_model, k0, D_routed, tid);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_swiglu_bwd_epilogue_128t(G_in, U_in, dG_out, dU_out, acc, m0, m_end, k0, D_routed, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 2e/2f) Backward Dual dA: dA = dG @ Bg + dU @ Bu（同累加器融合，消除 dxe_2 与 dxe1+dxe2！）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dual_nn_bf16_kernel(
    const unsigned short* __restrict__ dG,
    const unsigned short* __restrict__ Bg,
    const unsigned short* __restrict__ dU,
    const unsigned short* __restrict__ Bu,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dA,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    const int n_iters = (N + BK - 1) / BK;
    const int total_steps = 2 * n_iters;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const unsigned short* Bge = Bg + (long long)e * N * K;
        const unsigned short* Bue = Bu + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (total_steps > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dG, m0, m_end, 0, N, tid);
                load_tr_32x64_bf16_128t(sh_B[0], Bge, 0, N, k0, K, tid);
                cp_async_commit();
                for (int st = 0; st < total_steps; ++st) {
                    const int cur = st & 1;
                    const int nxt = cur ^ 1;
                    if (st + 1 < total_steps) {
                        const int s_nxt = st + 1;
                        const bool is_u = (s_nxt >= n_iters);
                        const int n_nxt = (is_u ? (s_nxt - n_iters) : s_nxt) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], is_u ? dU : dG, m0, m_end, n_nxt, N, tid);
                        load_tr_32x64_bf16_128t(sh_B[nxt], is_u ? Bue : Bge, n_nxt, N, k0, K, tid);
                        cp_async_commit();
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dual_nn_bf16_w32_kernel(
    const unsigned short* __restrict__ dG,
    const float* __restrict__ Bg,
    const unsigned short* __restrict__ dU,
    const float* __restrict__ Bu,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dA,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BM * BK];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    const int n_iters = (N + BK - 1) / BK;
    const int total_steps = 2 * n_iters;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) continue;
        const int e_m_tiles = (m_len + BM - 1) / BM;
        const int e_tiles = e_m_tiles * k_tiles;
        if (tile_id >= tile_base + e_tiles) {
            tile_base += e_tiles;
            continue;
        }
        const float* Bge = Bg + (long long)e * N * K;
        const float* Bue = Bu + (long long)e * N * K;

        while (tile_id < tile_base + e_tiles) {
            const int local_t = tile_id - tile_base;
            const int m_tile = local_t / k_tiles;
            const int k_tile = local_t - m_tile * k_tiles;
            const int m0 = m_start + m_tile * BM;
            const int k0 = k_tile * BN;

            float acc[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
                }
            }

            if (total_steps > 0) {
                load_row_64x32_bf16_128t(sh_A[0], dG, m0, m_end, 0, N, tid);
                cp_async_commit();
                load_tr_32x64_f32_128t(sh_B[0], Bge, 0, N, k0, K, tid);
                for (int st = 0; st < total_steps; ++st) {
                    const int cur = st & 1;
                    const int nxt = cur ^ 1;
                    if (st + 1 < total_steps) {
                        const int s_nxt = st + 1;
                        const bool is_u = (s_nxt >= n_iters);
                        const int n_nxt = (is_u ? (s_nxt - n_iters) : s_nxt) * BK;
                        load_row_64x32_bf16_128t(sh_A[nxt], is_u ? dU : dG, m0, m_end, n_nxt, N, tid);
                        cp_async_commit();
                        load_tr_32x64_f32_128t(sh_B[nxt], is_u ? Bue : Bge, n_nxt, N, k0, K, tid);
                        cp_async_wait_1();
                    } else {
                        cp_async_wait_0();
                    }
                    __syncthreads();
                    mma_k32_nn_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                    __syncthreads();
                }
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 3a/3b) Backward dB (支持 Split-K，双 ldmatrix.trans 彻底消除 16-way bank 冲突！)
//        split_k == 1 时直接写 dB[E,N,K]；split_k > 1 时写 partial[split_k, E, N, K] 再归约
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dw_f32_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ A,
    const int* __restrict__ offs,
    float* __restrict__ dB_out,
    int E,
    int N,
    int K,
    int split_k,
    int accum
) {
    __shared__ unsigned short sh_A[2][BK * BM];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BM - 1) / BM;
    const int k_tiles = (K + BN - 1) / BN;
    const int tiles_per_e = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_e * split_k;
    const long long plane_elems = (long long)E * N * K;
    const int eff_accum = (split_k == 1) ? accum : 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int sk = tile_id % split_k;
        const int base_t = tile_id / split_k;
        const int e = base_t / tiles_per_e;
        const int rem = base_t - e * tiles_per_e;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * BM;
        const int k0 = k_tile * BN;

        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;

        int c_start = m_start;
        int c_end = m_end;
        if (split_k > 1 && m_len > 0) {
            const int chunk = (((m_len + split_k - 1) / split_k) + BK - 1) & ~(BK - 1);
            c_start = m_start + sk * chunk;
            if (c_start > m_end) c_start = m_end;
            c_end = c_start + chunk;
            if (c_end > m_end) c_end = m_end;
        }

        const int c_len = c_end - c_start;
        if (eff_accum != 0 && c_len == 0) continue;

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
            }
        }

        const int n_iters = (c_len > 0) ? ((c_len + BK - 1) / BK) : 0;
        if (n_iters > 0) {
            load_tr_32x64_bf16_128t(sh_A[0], dY, c_start, c_end, n0, N, tid);
            load_tr_32x64_bf16_128t(sh_B[0], A, c_start, c_end, k0, K, tid);
            cp_async_commit();
            for (int mi_k = 0; mi_k < n_iters; ++mi_k) {
                const int cur = mi_k & 1;
                const int nxt = cur ^ 1;
                if (mi_k + 1 < n_iters) {
                    const int m_nxt = c_start + (mi_k + 1) * BK;
                    load_tr_32x64_bf16_128t(sh_A[nxt], dY, m_nxt, c_end, n0, N, tid);
                    load_tr_32x64_bf16_128t(sh_B[nxt], A, m_nxt, c_end, k0, K, tid);
                    cp_async_commit();
                    cp_async_wait_1();
                } else {
                    cp_async_wait_0();
                }
                __syncthreads();
                mma_k32_dw_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                __syncthreads();
            }
        }

        float* dBe = dB_out + (long long)sk * plane_elems + (long long)e * N * K;
        store_tile_f32(dBe, acc, n0, N, k0, K, warp_m, warp_n, g, t, eff_accum);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dw_bf16_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ A,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dB,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[2][BK * BM];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BM - 1) / BM;
    const int k_tiles = (K + BN - 1) / BN;
    const int tiles_per_e = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_e;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int e = tile_id / tiles_per_e;
        const int rem = tile_id - e * tiles_per_e;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * BM;
        const int k0 = k_tile * BN;

        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
            }
        }

        const int n_iters = (m_len > 0) ? ((m_len + BK - 1) / BK) : 0;
        if (n_iters > 0) {
            load_tr_32x64_bf16_128t(sh_A[0], dY, m_start, m_end, n0, N, tid);
            load_tr_32x64_bf16_128t(sh_B[0], A, m_start, m_end, k0, K, tid);
            cp_async_commit();
            for (int mi_k = 0; mi_k < n_iters; ++mi_k) {
                const int cur = mi_k & 1;
                const int nxt = cur ^ 1;
                if (mi_k + 1 < n_iters) {
                    const int m_nxt = m_start + (mi_k + 1) * BK;
                    load_tr_32x64_bf16_128t(sh_A[nxt], dY, m_nxt, m_end, n0, N, tid);
                    load_tr_32x64_bf16_128t(sh_B[nxt], A, m_nxt, m_end, k0, K, tid);
                    cp_async_commit();
                    cp_async_wait_1();
                } else {
                    cp_async_wait_0();
                }
                __syncthreads();
                mma_k32_dw_128t(acc, sh_A[cur], sh_B[cur], warp_m, warp_n, lane);
                __syncthreads();
            }
        }

        unsigned short* dBe = dB + (long long)e * N * K;
        store_tile_bf16(dBe, acc, n0, N, k0, K, warp_m, warp_n, g, t);
    }
}

// ---------------------------------------------------------------------------
// 3c) Backward Dual dB (Split-K, 8-warp 256t): 单次读 A 同步算 dB_gate 与 dB_up!
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void grouped_gemm_dual_dw_f32_kernel(
    const unsigned short* __restrict__ dG,
    const unsigned short* __restrict__ dU,
    const unsigned short* __restrict__ A,
    const int* __restrict__ offs,
    float* __restrict__ dBg_out,
    float* __restrict__ dBu_out,
    int E,
    int N,
    int K,
    int split_k,
    int accum
) {
    __shared__ unsigned short sh_dG[2][BK * BM];
    __shared__ unsigned short sh_dU[2][BK * BM];
    __shared__ unsigned short sh_B[2][BK * BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 2;
    const int warp_n = warp_id & 3;

    const int n_tiles = (N + BM - 1) / BM;
    const int k_tiles = (K + BN - 1) / BN;
    const int tiles_per_e = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_e * split_k;
    const long long plane_elems = (long long)E * N * K;
    const int eff_accum = (split_k == 1) ? accum : 0;

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int sk = tile_id % split_k;
        const int base_t = tile_id / split_k;
        const int e = base_t / tiles_per_e;
        const int rem = base_t - e * tiles_per_e;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * BM;
        const int k0 = k_tile * BN;

        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;

        int c_start = m_start;
        int c_end = m_end;
        if (split_k > 1 && m_len > 0) {
            const int chunk = (((m_len + split_k - 1) / split_k) + BK - 1) & ~(BK - 1);
            c_start = m_start + sk * chunk;
            if (c_start > m_end) c_start = m_end;
            c_end = c_start + chunk;
            if (c_end > m_end) c_end = m_end;
        }

        const int c_len = c_end - c_start;
        if (eff_accum != 0 && c_len == 0) continue;

        float acc_g[2][2][4];
        float acc_u[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                acc_g[mi][ni][0] = 0.0f; acc_g[mi][ni][1] = 0.0f;
                acc_g[mi][ni][2] = 0.0f; acc_g[mi][ni][3] = 0.0f;
                acc_u[mi][ni][0] = 0.0f; acc_u[mi][ni][1] = 0.0f;
                acc_u[mi][ni][2] = 0.0f; acc_u[mi][ni][3] = 0.0f;
            }
        }

        const int n_iters = (c_len > 0) ? ((c_len + BK - 1) / BK) : 0;
        if (n_iters > 0) {
            load_tr_32x64_bf16_256t(sh_dG[0], dG, c_start, c_end, n0, N, tid);
            load_tr_32x64_bf16_256t(sh_dU[0], dU, c_start, c_end, n0, N, tid);
            load_tr_32x64_bf16_256t(sh_B[0], A, c_start, c_end, k0, K, tid);
            cp_async_commit();
            for (int mi_k = 0; mi_k < n_iters; ++mi_k) {
                const int cur = mi_k & 1;
                const int nxt = cur ^ 1;
                if (mi_k + 1 < n_iters) {
                    const int m_nxt = c_start + (mi_k + 1) * BK;
                    load_tr_32x64_bf16_256t(sh_dG[nxt], dG, m_nxt, c_end, n0, N, tid);
                    load_tr_32x64_bf16_256t(sh_dU[nxt], dU, m_nxt, c_end, n0, N, tid);
                    load_tr_32x64_bf16_256t(sh_B[nxt], A, m_nxt, c_end, k0, K, tid);
                    cp_async_commit();
                    cp_async_wait_1();
                } else {
                    cp_async_wait_0();
                }
                __syncthreads();
                mma_k32_dual_dw_256t(acc_g, acc_u, sh_dG[cur], sh_dU[cur], sh_B[cur], warp_m, warp_n, lane);
                __syncthreads();
            }
        }

        const long long dst_off = (long long)sk * plane_elems + (long long)e * N * K;
        store_tile_f32_256t(dBg_out + dst_off, acc_g, n0, N, k0, K, warp_m, warp_n, g, t, eff_accum);
        store_tile_f32_256t(dBu_out + dst_off, acc_u, n0, N, k0, K, warp_m, warp_n, g, t, eff_accum);
    }
}

// ---------------------------------------------------------------------------
// 3d) 确定性 Split-K 规约核（支持 FP32 与 BF16 输出及原地累加）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void splitk_reduce_f32_kernel(
    const float* __restrict__ partial,
    float* __restrict__ out,
    long long plane_elems,
    int split_k,
    int accum
) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < plane_elems; idx += stride) {
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += partial[(long long)sk * plane_elems + idx];
        }
        out[idx] = accum ? (out[idx] + acc) : acc;
    }
}

extern "C" __global__ __launch_bounds__(256) void splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    unsigned short* __restrict__ out,
    long long plane_elems,
    int split_k,
    int accum
) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < plane_elems; idx += stride) {
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += partial[(long long)sk * plane_elems + idx];
        }
        out[idx] = accum ? f32_to_bf16(bf16_to_f32(out[idx]) + acc) : f32_to_bf16(acc);
    }
}

// ---------------------------------------------------------------------------
// 4) 融合 SwiGLU 前/反向核（保持 100% 向后兼容 packed & pair）
// ---------------------------------------------------------------------------
static __device__ __forceinline__ unsigned int swiglu_bf16x2_fwd(unsigned int g2, unsigned int u2) {
    const float g0 = bf16_to_f32((unsigned short)(g2 & 0xffffu));
    const float g1 = bf16_to_f32((unsigned short)(g2 >> 16));
    const float u0 = bf16_to_f32((unsigned short)(u2 & 0xffffu));
    const float u1 = bf16_to_f32((unsigned short)(u2 >> 16));
    return f32x2_to_bf16x2(silu_f32(g0) * u0, silu_f32(g1) * u1);
}

static __device__ __forceinline__ void swiglu_bf16x2_bwd(
    unsigned int g2, unsigned int u2, unsigned int dy2,
    unsigned int &dg2, unsigned int &du2
) {
    const float g0 = bf16_to_f32((unsigned short)(g2 & 0xffffu));
    const float g1 = bf16_to_f32((unsigned short)(g2 >> 16));
    const float u0 = bf16_to_f32((unsigned short)(u2 & 0xffffu));
    const float u1 = bf16_to_f32((unsigned short)(u2 >> 16));
    const float dy0 = bf16_to_f32((unsigned short)(dy2 & 0xffffu));
    const float dy1 = bf16_to_f32((unsigned short)(dy2 >> 16));
    const float s0 = 1.0f / (1.0f + expf(-g0));
    const float s1 = 1.0f / (1.0f + expf(-g1));
    dg2 = f32x2_to_bf16x2(
        dy0 * u0 * s0 * (1.0f + g0 * (1.0f - s0)),
        dy1 * u1 * s1 * (1.0f + g1 * (1.0f - s1))
    );
    du2 = f32x2_to_bf16x2(dy0 * g0 * s0, dy1 * g1 * s1);
}

extern "C" __global__ __launch_bounds__(256) void fused_swiglu_fwd_bf16_kernel(
    const unsigned short* __restrict__ gate_ptr,
    const unsigned short* __restrict__ up_ptr,
    unsigned short* __restrict__ out_ptr,
    long long rows,
    int D,
    int packed
) {
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const long long total8 = rows * (long long)D8;
        const long long stride = (long long)gridDim.x * blockDim.x;
        const uint4* g4 = reinterpret_cast<const uint4*>(gate_ptr);
        uint4* o4 = reinterpret_cast<uint4*>(out_ptr);
        if (!packed) {
            const uint4* u4 = reinterpret_cast<const uint4*>(up_ptr);
            for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
                const uint4 gv = g4[idx];
                const uint4 uv = u4[idx];
                uint4 ov;
                ov.x = swiglu_bf16x2_fwd(gv.x, uv.x);
                ov.y = swiglu_bf16x2_fwd(gv.y, uv.y);
                ov.z = swiglu_bf16x2_fwd(gv.z, uv.z);
                ov.w = swiglu_bf16x2_fwd(gv.w, uv.w);
                o4[idx] = ov;
            }
        } else {
            const uint4* u4 = g4 + D8;
            const long long row_stride8 = (long long)(2 * D8);
            for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
                const long long r = idx / D8;
                const int c = (int)(idx - r * D8);
                const long long off = r * row_stride8 + c;
                const uint4 gv = g4[off];
                const uint4 uv = u4[off];
                uint4 ov;
                ov.x = swiglu_bf16x2_fwd(gv.x, uv.x);
                ov.y = swiglu_bf16x2_fwd(gv.y, uv.y);
                ov.z = swiglu_bf16x2_fwd(gv.z, uv.z);
                ov.w = swiglu_bf16x2_fwd(gv.w, uv.w);
                o4[idx] = ov;
            }
        }
        return;
    }

    const long long total = rows * (long long)D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long row_stride = packed ? (long long)(2 * D) : (long long)D;
    const unsigned short* up_base = packed ? (gate_ptr + D) : up_ptr;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long long off = packed ? ((idx / D) * row_stride + (idx % D)) : idx;
        const float g = bf16_to_f32(gate_ptr[off]);
        const float u = bf16_to_f32(up_base[off]);
        out_ptr[idx] = f32_to_bf16(silu_f32(g) * u);
    }
}

extern "C" __global__ __launch_bounds__(256) void fused_swiglu_bwd_bf16_kernel(
    const unsigned short* __restrict__ gate_ptr,
    const unsigned short* __restrict__ up_ptr,
    const unsigned short* __restrict__ dout_ptr,
    unsigned short* __restrict__ dgate_ptr,
    unsigned short* __restrict__ dup_ptr,
    long long rows,
    int D,
    int packed
) {
    if ((D & 7) == 0) {
        const int D8 = D >> 3;
        const long long total8 = rows * (long long)D8;
        const long long stride = (long long)gridDim.x * blockDim.x;
        const uint4* g4 = reinterpret_cast<const uint4*>(gate_ptr);
        const uint4* dy4 = reinterpret_cast<const uint4*>(dout_ptr);
        uint4* dg4 = reinterpret_cast<uint4*>(dgate_ptr);
        if (!packed) {
            const uint4* u4 = reinterpret_cast<const uint4*>(up_ptr);
            uint4* du4 = reinterpret_cast<uint4*>(dup_ptr);
            for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
                const uint4 gv = g4[idx];
                const uint4 uv = u4[idx];
                const uint4 dyv = dy4[idx];
                uint4 dgv, duv;
                swiglu_bf16x2_bwd(gv.x, uv.x, dyv.x, dgv.x, duv.x);
                swiglu_bf16x2_bwd(gv.y, uv.y, dyv.y, dgv.y, duv.y);
                swiglu_bf16x2_bwd(gv.z, uv.z, dyv.z, dgv.z, duv.z);
                swiglu_bf16x2_bwd(gv.w, uv.w, dyv.w, dgv.w, duv.w);
                dg4[idx] = dgv;
                du4[idx] = duv;
            }
        } else {
            const uint4* u4 = g4 + D8;
            uint4* du4 = dg4 + D8;
            const long long row_stride8 = (long long)(2 * D8);
            for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
                const long long r = idx / D8;
                const int c = (int)(idx - r * D8);
                const long long off = r * row_stride8 + c;
                const uint4 gv = g4[off];
                const uint4 uv = u4[off];
                const uint4 dyv = dy4[idx];
                uint4 dgv, duv;
                swiglu_bf16x2_bwd(gv.x, uv.x, dyv.x, dgv.x, duv.x);
                swiglu_bf16x2_bwd(gv.y, uv.y, dyv.y, dgv.y, duv.y);
                swiglu_bf16x2_bwd(gv.z, uv.z, dyv.z, dgv.z, duv.z);
                swiglu_bf16x2_bwd(gv.w, uv.w, dyv.w, dgv.w, duv.w);
                dg4[off] = dgv;
                du4[off] = duv;
            }
        }
        return;
    }

    const long long total = rows * (long long)D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long row_stride = packed ? (long long)(2 * D) : (long long)D;
    const unsigned short* up_base = packed ? (gate_ptr + D) : up_ptr;
    unsigned short* dup_base = packed ? (dgate_ptr + D) : dup_ptr;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long long off = packed ? ((idx / D) * row_stride + (idx % D)) : idx;
        const float g = bf16_to_f32(gate_ptr[off]);
        const float u = bf16_to_f32(up_base[off]);
        const float dy = bf16_to_f32(dout_ptr[idx]);
        const float sig = 1.0f / (1.0f + expf(-g));
        const float silu_g = g * sig;
        dgate_ptr[off] = f32_to_bf16(dy * u * sig * (1.0f + g * (1.0f - sig)));
        dup_base[off] = f32_to_bf16(dy * silu_g);
    }
}

extern "C" __global__ __launch_bounds__(256) void fused_swiglu_fwd_f32_kernel(
    const float* __restrict__ gate_ptr,
    const float* __restrict__ up_ptr,
    float* __restrict__ out_ptr,
    long long rows,
    int D,
    int packed
) {
    const long long total = rows * (long long)D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long row_stride = packed ? (long long)(2 * D) : (long long)D;
    const float* up_base = packed ? (gate_ptr + D) : up_ptr;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long long r = idx / D;
        const int c = (int)(idx - r * D);
        const long long off = r * row_stride + c;
        out_ptr[idx] = silu_f32(gate_ptr[off]) * up_base[off];
    }
}

extern "C" __global__ __launch_bounds__(256) void fused_swiglu_bwd_f32_kernel(
    const float* __restrict__ gate_ptr,
    const float* __restrict__ up_ptr,
    const float* __restrict__ dout_ptr,
    float* __restrict__ dgate_ptr,
    float* __restrict__ dup_ptr,
    long long rows,
    int D,
    int packed
) {
    const long long total = rows * (long long)D;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long row_stride = packed ? (long long)(2 * D) : (long long)D;
    const float* up_base = packed ? (gate_ptr + D) : up_ptr;
    float* dup_base = packed ? (dgate_ptr + D) : dup_ptr;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const long long r = idx / D;
        const int c = (int)(idx - r * D);
        const long long off = r * row_stride + c;
        const float g = gate_ptr[off];
        const float u = up_base[off];
        const float dy = dout_ptr[idx];
        const float sig = 1.0f / (1.0f + expf(-g));
        const float silu_g = g * sig;
        dgate_ptr[off] = dy * u * sig * (1.0f + g * (1.0f - sig));
        dup_base[off] = dy * silu_g;
    }
}

// ---------------------------------------------------------------------------
// 5) P0-1 零原子稳定计数排序 + 向量化重排 / 反重排（消除 argsort 与 6.3M 次 BF16 原子加）
// ---------------------------------------------------------------------------

#define MAX_FAST_EXPERTS 64

extern "C" __global__ __launch_bounds__(256) void moe_count_chunks_kernel(
    const int* __restrict__ flat_idx,
    int* __restrict__ chunk_hist,
    int M,
    int E,
    int chunk_sz
) {
    __shared__ int sh_hist[MAX_FAST_EXPERTS];
    const int tid = threadIdx.x;
    if (tid < E) sh_hist[tid] = 0;
    __syncthreads();

    const int start = blockIdx.x * chunk_sz;
    int end = start + chunk_sz;
    if (end > M) end = M;
    for (int pos = start + tid; pos < end; pos += 256) {
        const int e = flat_idx[pos];
        if ((unsigned int)e < (unsigned int)E) {
            atomicAdd(&sh_hist[e], 1);
        }
    }
    __syncthreads();

    if (tid < E) {
        chunk_hist[blockIdx.x * E + tid] = sh_hist[tid];
    }
}

extern "C" __global__ __launch_bounds__(64) void moe_scan_chunks_kernel(
    const int* __restrict__ chunk_hist,
    int* __restrict__ chunk_off,
    int* __restrict__ offs_i32,
    long long* __restrict__ counts_i64,
    long long* __restrict__ step_counts,
    long long* __restrict__ window_counts,
    int num_chunks,
    int E
) {
    __shared__ int sh_cnt[MAX_FAST_EXPERTS];
    __shared__ int sh_base[MAX_FAST_EXPERTS];
    const int e = threadIdx.x;
    if (e < E) {
        int acc = 0;
        for (int c = 0; c < num_chunks; ++c) {
            chunk_off[c * E + e] = acc;
            acc += chunk_hist[c * E + e];
        }
        sh_cnt[e] = acc;
    }
    __syncthreads();

    if (e == 0) {
        int run = 0;
        for (int i = 0; i < E; ++i) {
            const int cnt = sh_cnt[i];
            sh_base[i] = run;
            run += cnt;
            offs_i32[i] = run;
            if (counts_i64 != nullptr) counts_i64[i] = (long long)cnt;
            if (step_counts != nullptr) step_counts[i] += (long long)cnt;
            if (window_counts != nullptr) window_counts[i] += (long long)cnt;
        }
    }
    __syncthreads();

    if (e < E) {
        const int b = sh_base[e];
        for (int c = 0; c < num_chunks; ++c) {
            chunk_off[c * E + e] += b;
        }
    }
}

// 严格稳定计数排序散射核（__match_any_sync 硬件级 warp 稳定排名，100% 逐位等价 argsort(stable=True)）
extern "C" __global__ __launch_bounds__(256) void fused_moe_count_sort_gather_kernel(
    const int* __restrict__ flat_idx,
    const int* __restrict__ chunk_off,
    int* __restrict__ inv_order,
    int* __restrict__ tok_ord,
    int M,
    int E,
    int topk,
    int chunk_sz
) {
    __shared__ int sh_base[MAX_FAST_EXPERTS];
    __shared__ int sh_wcnt[8][MAX_FAST_EXPERTS];
    __shared__ int sh_wbase[8][MAX_FAST_EXPERTS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int cid = blockIdx.x;

    if (tid < E) {
        sh_base[tid] = chunk_off[cid * E + tid];
    }
    __syncthreads();

    const int start = cid * chunk_sz;
    int end = start + chunk_sz;
    if (end > M) end = M;

    for (int sub = start; sub < end; sub += 256) {
        // 清零 8 * E 计数表（256 线程并行，每线程至多清 2 项）
        for (int idx = tid; idx < 8 * E; idx += 256) {
            sh_wcnt[idx / E][idx % E] = 0;
        }
        __syncthreads();

        const int pos = sub + tid;
        const int ev = (pos < end) ? flat_idx[pos] : -1;
        const unsigned int same_mask = __match_any_sync(0xffffffffu, ev);
        const unsigned int lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int lane_rank = __popc(same_mask & lower_mask);
        if (ev >= 0 && ev < E && lane_rank == 0) {
            sh_wcnt[warp_id][ev] = __popc(same_mask);
        }
        __syncthreads();

        if (tid < E) {
            int cur = sh_base[tid];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sh_wbase[w][tid] = cur;
                cur += sh_wcnt[w][tid];
            }
            sh_base[tid] = cur;
        }
        __syncthreads();

        if (ev >= 0 && ev < E) {
            const int dst = sh_wbase[warp_id][ev] + lane_rank;
            inv_order[pos] = dst;
            tok_ord[dst] = pos / topk;
        }
        __syncthreads();
    }
}

// 128-bit uint4 向量化按 tok_ord 聚集 xe[M, D] = x_flat[tok_ord]
extern "C" __global__ __launch_bounds__(256) void moe_gather_xe_bf16_kernel(
    const unsigned short* __restrict__ x_flat,
    const int* __restrict__ tok_ord,
    unsigned short* __restrict__ xe_out,
    int M,
    int D
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool vec_ok = ((D & 7) == 0);

    for (int row = blockIdx.x * warps_per_blk + warp_id; row < M; row += row_stride) {
        const int tok = tok_ord[row];
        const unsigned short* src = x_flat + (long long)tok * D;
        unsigned short* dst = xe_out + (long long)row * D;
        if (vec_ok) {
            const int D8 = D >> 3;
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (int c = lane; c < D8; c += 32) {
                d4[c] = s4[c];
            }
        } else {
            for (int c = lane; c < D; c += 32) {
                dst[c] = src[c];
            }
        }
    }
}

// 零原子向量化反重排 + 权重缩放 + 可选融合 y_shared 加法（支持 topk=2 特化与任意 topk）
extern "C" __global__ __launch_bounds__(256) void fused_moe_unpermute_add_fwd_kernel(
    const unsigned short* __restrict__ out_ord,
    const float* __restrict__ weights,
    const int* __restrict__ inv_order,
    const unsigned short* __restrict__ y_shared,
    unsigned short* __restrict__ y_out,
    int N,
    int D,
    int topk
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool vec_ok = ((D & 7) == 0);
    const bool has_shared = (y_shared != nullptr);

    for (int tok = blockIdx.x * warps_per_blk + warp_id; tok < N; tok += row_stride) {
        unsigned short* dst = y_out + (long long)tok * D;
        const unsigned short* sh_row = has_shared ? (y_shared + (long long)tok * D) : nullptr;

        if (vec_ok && topk == 2) {
            const int i0 = inv_order[tok * 2 + 0];
            const int i1 = inv_order[tok * 2 + 1];
            const float w0 = weights[tok * 2 + 0];
            const float w1 = weights[tok * 2 + 1];
            const uint4* p0 = reinterpret_cast<const uint4*>(out_ord + (long long)i0 * D);
            const uint4* p1 = reinterpret_cast<const uint4*>(out_ord + (long long)i1 * D);
            const uint4* ps = has_shared ? reinterpret_cast<const uint4*>(sh_row) : nullptr;
            uint4* pd = reinterpret_cast<uint4*>(dst);
            const int D8 = D >> 3;
            for (int c = lane; c < D8; c += 32) {
                const uint4 v0 = p0[c];
                const uint4 v1 = p1[c];
                uint4 vs = has_shared ? ps[c] : make_uint4(0u, 0u, 0u, 0u);
                uint4 vo;
                #define FUSE_PAIR(FIELD) \
                    { \
                        float a0 = w0 * bf16_to_f32((unsigned short)(v0.FIELD & 0xffffu)) + w1 * bf16_to_f32((unsigned short)(v1.FIELD & 0xffffu)); \
                        float a1 = w0 * bf16_to_f32((unsigned short)(v0.FIELD >> 16))      + w1 * bf16_to_f32((unsigned short)(v1.FIELD >> 16)); \
                        if (has_shared) { \
                            a0 += bf16_to_f32((unsigned short)(vs.FIELD & 0xffffu)); \
                            a1 += bf16_to_f32((unsigned short)(vs.FIELD >> 16)); \
                        } \
                        vo.FIELD = f32x2_to_bf16x2(a0, a1); \
                    }
                FUSE_PAIR(x)
                FUSE_PAIR(y)
                FUSE_PAIR(z)
                FUSE_PAIR(w)
                #undef FUSE_PAIR
                pd[c] = vo;
            }
        } else {
            for (int c = lane; c < D; c += 32) {
                float acc = has_shared ? bf16_to_f32(sh_row[c]) : 0.0f;
                for (int s = 0; s < topk; ++s) {
                    const int ord = inv_order[tok * topk + s];
                    const float ws = weights[tok * topk + s];
                    acc += ws * bf16_to_f32(out_ord[(long long)ord * D + c]);
                }
                dst[c] = f32_to_bf16(acc);
            }
        }
    }
}

// 零原子反重排反向核：单遍读 dy_out，同时写出 d_out_ord 与 warp-reduce 产出 d_weights
extern "C" __global__ __launch_bounds__(256) void fused_moe_unpermute_bwd_kernel(
    const unsigned short* __restrict__ dy_out,
    const unsigned short* __restrict__ out_ord,
    const float* __restrict__ weights,
    const int* __restrict__ inv_order,
    unsigned short* __restrict__ d_out_ord,
    float* __restrict__ d_weights,
    int N,
    int D,
    int topk
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool vec_ok = ((D & 7) == 0);

    for (int tok = blockIdx.x * warps_per_blk + warp_id; tok < N; tok += row_stride) {
        const unsigned short* dy_row = dy_out + (long long)tok * D;

        if (vec_ok && topk == 2) {
            const int i0 = inv_order[tok * 2 + 0];
            const int i1 = inv_order[tok * 2 + 1];
            const float w0 = weights[tok * 2 + 0];
            const float w1 = weights[tok * 2 + 1];
            const uint4* pdy = reinterpret_cast<const uint4*>(dy_row);
            const uint4* po0 = reinterpret_cast<const uint4*>(out_ord + (long long)i0 * D);
            const uint4* po1 = reinterpret_cast<const uint4*>(out_ord + (long long)i1 * D);
            uint4* pd0 = reinterpret_cast<uint4*>(d_out_ord + (long long)i0 * D);
            uint4* pd1 = reinterpret_cast<uint4*>(d_out_ord + (long long)i1 * D);
            const int D8 = D >> 3;
            float dot0 = 0.0f;
            float dot1 = 0.0f;
            for (int c = lane; c < D8; c += 32) {
                const uint4 dyv = pdy[c];
                const uint4 o0v = po0[c];
                const uint4 o1v = po1[c];
                uint4 g0v, g1v;
                #define BWD_PAIR(FIELD) \
                    { \
                        const float dy_lo = bf16_to_f32((unsigned short)(dyv.FIELD & 0xffffu)); \
                        const float dy_hi = bf16_to_f32((unsigned short)(dyv.FIELD >> 16)); \
                        g0v.FIELD = f32x2_to_bf16x2(dy_lo * w0, dy_hi * w0); \
                        g1v.FIELD = f32x2_to_bf16x2(dy_lo * w1, dy_hi * w1); \
                        dot0 += dy_lo * bf16_to_f32((unsigned short)(o0v.FIELD & 0xffffu)) + dy_hi * bf16_to_f32((unsigned short)(o0v.FIELD >> 16)); \
                        dot1 += dy_lo * bf16_to_f32((unsigned short)(o1v.FIELD & 0xffffu)) + dy_hi * bf16_to_f32((unsigned short)(o1v.FIELD >> 16)); \
                    }
                BWD_PAIR(x)
                BWD_PAIR(y)
                BWD_PAIR(z)
                BWD_PAIR(w)
                #undef BWD_PAIR
                pd0[c] = g0v;
                pd1[c] = g1v;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
                dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
            }
            if (lane == 0) {
                d_weights[tok * 2 + 0] = dot0;
                d_weights[tok * 2 + 1] = dot1;
            }
        } else {
            for (int s = 0; s < topk; ++s) {
                const int ord = inv_order[tok * topk + s];
                const float ws = weights[tok * topk + s];
                const unsigned short* orow = out_ord + (long long)ord * D;
                unsigned short* drow = d_out_ord + (long long)ord * D;
                float dot = 0.0f;
                for (int c = lane; c < D; c += 32) {
                    const float dy = bf16_to_f32(dy_row[c]);
                    drow[c] = f32_to_bf16(dy * ws);
                    dot += dy * bf16_to_f32(orow[c]);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                if (lane == 0) {
                    d_weights[tok * topk + s] = dot;
                }
            }
        }
    }
}

// 零原子 gather 反向核：dx_flat[i] = sum_{s=0..k-1} d_xe[inv_order[i, s]]（FP32 确定性累加）
extern "C" __global__ __launch_bounds__(256) void fused_moe_gather_bwd_kernel(
    const unsigned short* __restrict__ d_xe,
    const int* __restrict__ inv_order,
    unsigned short* __restrict__ dx_flat,
    int N,
    int D,
    int topk
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_blk = blockDim.x >> 5;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool vec_ok = ((D & 7) == 0);

    for (int tok = blockIdx.x * warps_per_blk + warp_id; tok < N; tok += row_stride) {
        unsigned short* dst = dx_flat + (long long)tok * D;
        if (vec_ok && topk == 2) {
            const int i0 = inv_order[tok * 2 + 0];
            const int i1 = inv_order[tok * 2 + 1];
            const uint4* p0 = reinterpret_cast<const uint4*>(d_xe + (long long)i0 * D);
            const uint4* p1 = reinterpret_cast<const uint4*>(d_xe + (long long)i1 * D);
            uint4* pd = reinterpret_cast<uint4*>(dst);
            const int D8 = D >> 3;
            for (int c = lane; c < D8; c += 32) {
                const uint4 v0 = p0[c];
                const uint4 v1 = p1[c];
                uint4 vo;
                vo.x = f32x2_to_bf16x2(
                    bf16_to_f32((unsigned short)(v0.x & 0xffffu)) + bf16_to_f32((unsigned short)(v1.x & 0xffffu)),
                    bf16_to_f32((unsigned short)(v0.x >> 16))      + bf16_to_f32((unsigned short)(v1.x >> 16))
                );
                vo.y = f32x2_to_bf16x2(
                    bf16_to_f32((unsigned short)(v0.y & 0xffffu)) + bf16_to_f32((unsigned short)(v1.y & 0xffffu)),
                    bf16_to_f32((unsigned short)(v0.y >> 16))      + bf16_to_f32((unsigned short)(v1.y >> 16))
                );
                vo.z = f32x2_to_bf16x2(
                    bf16_to_f32((unsigned short)(v0.z & 0xffffu)) + bf16_to_f32((unsigned short)(v1.z & 0xffffu)),
                    bf16_to_f32((unsigned short)(v0.z >> 16))      + bf16_to_f32((unsigned short)(v1.z >> 16))
                );
                vo.w = f32x2_to_bf16x2(
                    bf16_to_f32((unsigned short)(v0.w & 0xffffu)) + bf16_to_f32((unsigned short)(v1.w & 0xffffu)),
                    bf16_to_f32((unsigned short)(v0.w >> 16))      + bf16_to_f32((unsigned short)(v1.w >> 16))
                );
                pd[c] = vo;
            }
        } else {
            for (int c = lane; c < D; c += 32) {
                float acc = 0.0f;
                for (int s = 0; s < topk; ++s) {
                    const int ord = inv_order[tok * topk + s];
                    acc += bf16_to_f32(d_xe[(long long)ord * D + c]);
                }
                dst[c] = f32_to_bf16(acc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6) P1-3 融合 FP32 Router + Top-2 + 6× 稀疏反向核（W_router 常驻 SMEM 32 KB）
// ---------------------------------------------------------------------------

#define ROUTER_MAX_W_ELEMS 8192
#define ROUTER_MAX_E 32

extern "C" __global__ __launch_bounds__(256, 2) void fused_router_topk2_fwd_kernel(
    const unsigned short* __restrict__ x_flat,
    const unsigned short* __restrict__ delta_flat,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int* __restrict__ topk_idx,
    float* __restrict__ weights_out,
    float* __restrict__ raw_sig_out,
    int N,
    int D,
    int D_in,
    int E,
    int unnorm_gate
) {
    __shared__ float sh_W[ROUTER_MAX_W_ELEMS];
    __shared__ float sh_bias[ROUTER_MAX_E];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_w = E * D_in;

    for (int i = tid; i < total_w; i += 256) {
        sh_W[i] = weight[i];
    }
    if (tid < E) {
        sh_bias[tid] = bias[tid];
    }
    __syncthreads();

    const int warps_per_blk = 8;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool has_delta = (delta_flat != nullptr) && (D_in >= 2 * D);
    const bool fast_d256 = (D <= 256) && ((D & 7) == 0);

    for (int tok = blockIdx.x * warps_per_blk + warp_id; tok < N; tok += row_stride) {
        const unsigned short* xrow = x_flat + (long long)tok * D;
        const unsigned short* drow = has_delta ? (delta_flat + (long long)tok * D) : nullptr;

        float best_s0 = -3.4e38f;
        float best_s1 = -3.4e38f;
        float best_r0 = 0.0f;
        float best_r1 = 0.0f;
        int best_i0 = 0;
        int best_i1 = 1;

        if (fast_d256) {
            const int c0 = lane * 8;
            const bool active = (c0 < D);
            float xv[8];
            float dv[8];
            if (active) {
                const uint4 xq = *reinterpret_cast<const uint4*>(xrow + c0);
                xv[0] = bf16_to_f32((unsigned short)(xq.x & 0xffffu));
                xv[1] = bf16_to_f32((unsigned short)(xq.x >> 16));
                xv[2] = bf16_to_f32((unsigned short)(xq.y & 0xffffu));
                xv[3] = bf16_to_f32((unsigned short)(xq.y >> 16));
                xv[4] = bf16_to_f32((unsigned short)(xq.z & 0xffffu));
                xv[5] = bf16_to_f32((unsigned short)(xq.z >> 16));
                xv[6] = bf16_to_f32((unsigned short)(xq.w & 0xffffu));
                xv[7] = bf16_to_f32((unsigned short)(xq.w >> 16));
                if (has_delta) {
                    const uint4 dq = *reinterpret_cast<const uint4*>(drow + c0);
                    dv[0] = bf16_to_f32((unsigned short)(dq.x & 0xffffu));
                    dv[1] = bf16_to_f32((unsigned short)(dq.x >> 16));
                    dv[2] = bf16_to_f32((unsigned short)(dq.y & 0xffffu));
                    dv[3] = bf16_to_f32((unsigned short)(dq.y >> 16));
                    dv[4] = bf16_to_f32((unsigned short)(dq.z & 0xffffu));
                    dv[5] = bf16_to_f32((unsigned short)(dq.z >> 16));
                    dv[6] = bf16_to_f32((unsigned short)(dq.w & 0xffffu));
                    dv[7] = bf16_to_f32((unsigned short)(dq.w >> 16));
                }
            }
            for (int e = 0; e < E; ++e) {
                float p = 0.0f;
                if (active) {
                    const float* w_e = sh_W + e * D_in + c0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) p += xv[j] * w_e[j];
                    if (has_delta) {
                        const float* wd_e = sh_W + e * D_in + D + c0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) p += dv[j] * wd_e[j];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    p += __shfl_xor_sync(0xffffffffu, p, off);
                }
                const float raw_e = 1.0f / (1.0f + expf(-p));
                const float sel_e = raw_e + sh_bias[e];
                if (sel_e > best_s0) {
                    best_s1 = best_s0; best_i1 = best_i0; best_r1 = best_r0;
                    best_s0 = sel_e;   best_i0 = e;       best_r0 = raw_e;
                } else if (sel_e > best_s1) {
                    best_s1 = sel_e;   best_i1 = e;       best_r1 = raw_e;
                }
            }
        } else {
            for (int e = 0; e < E; ++e) {
                float p = 0.0f;
                const float* w_e = sh_W + e * D_in;
                for (int c = lane; c < D; c += 32) {
                    p += bf16_to_f32(xrow[c]) * w_e[c];
                    if (has_delta) {
                        p += bf16_to_f32(drow[c]) * w_e[D + c];
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    p += __shfl_xor_sync(0xffffffffu, p, off);
                }
                const float raw_e = 1.0f / (1.0f + expf(-p));
                const float sel_e = raw_e + sh_bias[e];
                if (sel_e > best_s0) {
                    best_s1 = best_s0; best_i1 = best_i0; best_r1 = best_r0;
                    best_s0 = sel_e;   best_i0 = e;       best_r0 = raw_e;
                } else if (sel_e > best_s1) {
                    best_s1 = sel_e;   best_i1 = e;       best_r1 = raw_e;
                }
            }
        }

        if (lane == 0) {
            topk_idx[tok * 2 + 0] = best_i0;
            topk_idx[tok * 2 + 1] = best_i1;
            raw_sig_out[tok * 2 + 0] = best_r0;
            raw_sig_out[tok * 2 + 1] = best_r1;
            if (unnorm_gate) {
                weights_out[tok * 2 + 0] = best_r0;
                weights_out[tok * 2 + 1] = best_r1;
            } else {
                const float inv = 1.0f / (best_r0 + best_r1 + 1e-6f);
                weights_out[tok * 2 + 0] = best_r0 * inv;
                weights_out[tok * 2 + 1] = best_r1 * inv;
            }
        }
    }
}

static __device__ __forceinline__ void router_topk2_logit_grads(
    const float* __restrict__ d_weights,
    const float* __restrict__ d_raw_sig,
    const float* __restrict__ raw_sig,
    int tok,
    int unnorm_gate,
    float &g0,
    float &g1
) {
    const float r0 = raw_sig[tok * 2 + 0];
    const float r1 = raw_sig[tok * 2 + 1];
    const float dw0 = (d_weights != nullptr) ? d_weights[tok * 2 + 0] : 0.0f;
    const float dw1 = (d_weights != nullptr) ? d_weights[tok * 2 + 1] : 0.0f;
    const float dr0_in = (d_raw_sig != nullptr) ? d_raw_sig[tok * 2 + 0] : 0.0f;
    const float dr1_in = (d_raw_sig != nullptr) ? d_raw_sig[tok * 2 + 1] : 0.0f;
    float dr0, dr1;
    if (unnorm_gate) {
        dr0 = dw0 + dr0_in;
        dr1 = dw1 + dr1_in;
    } else {
        const float inv_d = 1.0f / (r0 + r1 + 1e-6f);
        const float dot_wr = dw0 * r0 + dw1 * r1;
        dr0 = (dw0 - dot_wr * inv_d) * inv_d + dr0_in;
        dr1 = (dw1 - dot_wr * inv_d) * inv_d + dr1_in;
    }
    g0 = dr0 * r0 * (1.0f - r0);
    g1 = dr1 * r1 * (1.0f - r1);
}

// 6× 稀疏反向 dx & ddelta：仅乘 idx0 与 idx1 两行权重，直接写 BF16，消除 8 MB FP32 dr_in！
extern "C" __global__ __launch_bounds__(256, 2) void fused_router_topk2_bwd_dx_kernel(
    const int* __restrict__ topk_idx,
    const float* __restrict__ raw_sig,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_raw_sig,
    const float* __restrict__ weight,
    unsigned short* __restrict__ dx_flat,
    unsigned short* __restrict__ ddelta_flat,
    int N,
    int D,
    int D_in,
    int E,
    int unnorm_gate
) {
    __shared__ float sh_W[ROUTER_MAX_W_ELEMS];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int total_w = E * D_in;

    for (int i = tid; i < total_w; i += 256) {
        sh_W[i] = weight[i];
    }
    __syncthreads();

    const int warps_per_blk = 8;
    const int row_stride = gridDim.x * warps_per_blk;
    const bool want_dx = (dx_flat != nullptr);
    const bool want_dd = (ddelta_flat != nullptr) && (D_in >= 2 * D);
    const bool vec_ok = ((D & 7) == 0);

    for (int tok = blockIdx.x * warps_per_blk + warp_id; tok < N; tok += row_stride) {
        const int i0 = topk_idx[tok * 2 + 0];
        const int i1 = topk_idx[tok * 2 + 1];
        float g0, g1;
        router_topk2_logit_grads(d_weights, d_raw_sig, raw_sig, tok, unnorm_gate, g0, g1);

        const float* w0 = sh_W + i0 * D_in;
        const float* w1 = sh_W + i1 * D_in;

        if (vec_ok) {
            const int D8 = D >> 3;
            uint4* dx4 = want_dx ? reinterpret_cast<uint4*>(dx_flat + (long long)tok * D) : nullptr;
            uint4* dd4 = want_dd ? reinterpret_cast<uint4*>(ddelta_flat + (long long)tok * D) : nullptr;
            for (int c8 = lane; c8 < D8; c8 += 32) {
                const int c = c8 << 3;
                if (want_dx) {
                    uint4 vo;
                    vo.x = f32x2_to_bf16x2(g0 * w0[c + 0] + g1 * w1[c + 0], g0 * w0[c + 1] + g1 * w1[c + 1]);
                    vo.y = f32x2_to_bf16x2(g0 * w0[c + 2] + g1 * w1[c + 2], g0 * w0[c + 3] + g1 * w1[c + 3]);
                    vo.z = f32x2_to_bf16x2(g0 * w0[c + 4] + g1 * w1[c + 4], g0 * w0[c + 5] + g1 * w1[c + 5]);
                    vo.w = f32x2_to_bf16x2(g0 * w0[c + 6] + g1 * w1[c + 6], g0 * w0[c + 7] + g1 * w1[c + 7]);
                    dx4[c8] = vo;
                }
                if (want_dd) {
                    const int cd = D + c;
                    uint4 vo;
                    vo.x = f32x2_to_bf16x2(g0 * w0[cd + 0] + g1 * w1[cd + 0], g0 * w0[cd + 1] + g1 * w1[cd + 1]);
                    vo.y = f32x2_to_bf16x2(g0 * w0[cd + 2] + g1 * w1[cd + 2], g0 * w0[cd + 3] + g1 * w1[cd + 3]);
                    vo.z = f32x2_to_bf16x2(g0 * w0[cd + 4] + g1 * w1[cd + 4], g0 * w0[cd + 5] + g1 * w1[cd + 5]);
                    vo.w = f32x2_to_bf16x2(g0 * w0[cd + 6] + g1 * w1[cd + 6], g0 * w0[cd + 7] + g1 * w1[cd + 7]);
                    dd4[c8] = vo;
                }
            }
        } else {
            unsigned short* dx_row = want_dx ? (dx_flat + (long long)tok * D) : nullptr;
            unsigned short* dd_row = want_dd ? (ddelta_flat + (long long)tok * D) : nullptr;
            for (int c = lane; c < D; c += 32) {
                if (want_dx) dx_row[c] = f32_to_bf16(g0 * w0[c] + g1 * w1[c]);
                if (want_dd) dd_row[c] = f32_to_bf16(g0 * w0[D + c] + g1 * w1[D + c]);
            }
        }
    }
}

// 6× 稀疏反向 dW_router：仅在 idx0==e || idx1==e 时读取 x/delta，83% token 零分化直接跳过！
extern "C" __global__ __launch_bounds__(256) void fused_router_topk2_bwd_dw_kernel(
    const unsigned short* __restrict__ x_flat,
    const unsigned short* __restrict__ delta_flat,
    const int* __restrict__ topk_idx,
    const float* __restrict__ raw_sig,
    const float* __restrict__ d_weights,
    const float* __restrict__ d_raw_sig,
    float* __restrict__ dW_out,
    int N,
    int D,
    int D_in,
    int E,
    int unnorm_gate,
    int split_n
) {
    __shared__ float sh_red[4][64];

    const int tid = threadIdx.x;
    const int col_local = tid & 63;    // 0..63
    const int n_grp = tid >> 6;        // 0..3

    const int c_blocks = (D_in + 63) >> 6;
    const int tiles_per_sn = E * c_blocks;
    const int total_tiles = tiles_per_sn * split_n;
    const long long plane_elems = (long long)E * D_in;
    const bool has_delta = (delta_flat != nullptr) && (D_in >= 2 * D);

    for (int tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const int sn = tile_id / tiles_per_sn;
        const int rem = tile_id - sn * tiles_per_sn;
        const int e_id = rem / c_blocks;
        const int c_blk = rem - e_id * c_blocks;
        const int c = c_blk * 64 + col_local;

        const int chunk = (N + split_n - 1) / split_n;
        int n_start = sn * chunk;
        if (n_start > N) n_start = N;
        int n_end = n_start + chunk;
        if (n_end > N) n_end = N;

        float acc = 0.0f;
        const bool col_valid = (c < D_in) && ((c < D) || has_delta);
        for (int tok = n_start + n_grp; tok < n_end; tok += 4) {
            const int i0 = topk_idx[tok * 2 + 0];
            const int i1 = topk_idx[tok * 2 + 1];
            if (i0 == e_id || i1 == e_id) {
                float g0, g1;
                router_topk2_logit_grads(d_weights, d_raw_sig, raw_sig, tok, unnorm_gate, g0, g1);
                float g_use = (i0 == e_id) ? g0 : 0.0f;
                if (i1 == e_id) g_use += g1;
                if (col_valid) {
                    const float v = (c < D)
                        ? bf16_to_f32(x_flat[(long long)tok * D + c])
                        : bf16_to_f32(delta_flat[(long long)tok * D + (c - D)]);
                    acc += g_use * v;
                }
            }
        }

        sh_red[n_grp][col_local] = acc;
        __syncthreads();

        if (n_grp == 0 && c < D_in) {
            const float sum = sh_red[0][col_local] + sh_red[1][col_local]
                            + sh_red[2][col_local] + sh_red[3][col_local];
            dW_out[(long long)sn * plane_elems + (long long)e_id * D_in + c] = sum;
        }
        __syncthreads();
    }
}
"""

_KERNEL_NAMES = (
    "grouped_gemm_nt_bf16_kernel",
    "grouped_gemm_nt_bf16_w32_kernel",
    "grouped_gemm_dual_swiglu_fwd_bf16_kernel",
    "grouped_gemm_dual_swiglu_fwd_w32_kernel",
    "grouped_gemm_nn_bf16_kernel",
    "grouped_gemm_nn_bf16_w32_kernel",
    "grouped_gemm_down_da_swiglu_bwd_bf16_kernel",
    "grouped_gemm_down_da_swiglu_bwd_w32_kernel",
    "grouped_gemm_dual_nn_bf16_kernel",
    "grouped_gemm_dual_nn_bf16_w32_kernel",
    "grouped_gemm_dw_f32_kernel",
    "grouped_gemm_dw_bf16_kernel",
    "grouped_gemm_dual_dw_f32_kernel",
    "splitk_reduce_f32_kernel",
    "splitk_reduce_bf16_kernel",
    "fused_swiglu_fwd_bf16_kernel",
    "fused_swiglu_bwd_bf16_kernel",
    "fused_swiglu_fwd_f32_kernel",
    "fused_swiglu_bwd_f32_kernel",
    "moe_count_chunks_kernel",
    "moe_scan_chunks_kernel",
    "fused_moe_count_sort_gather_kernel",
    "moe_gather_xe_bf16_kernel",
    "fused_moe_unpermute_add_fwd_kernel",
    "fused_moe_unpermute_bwd_kernel",
    "fused_moe_gather_bwd_kernel",
    "fused_router_topk2_fwd_kernel",
    "fused_router_topk2_bwd_dx_kernel",
    "fused_router_topk2_bwd_dw_kernel",
)


def compile_moe_nvrtc_offline(
    sm_major: int = 8,
    sm_minor: int = 9,
    *,
    flags: list[str] | None = None,
) -> dict[str, Any]:
    """纯 CPU 离线 NVRTC 编译门禁（绝不调用 cuInit / torch.cuda），返回编译产物与 .cubin ELF 溢出指标。"""
    compile_flags = ["--use_fast_math"] if flags is None else list(flags)
    raw, kind, log_text = _compile_source_nvrtc_raw(
        _CUDA_SOURCE, sm_major, sm_minor, compile_flags, allow_ptx_fallback=False
    )
    elf_metrics = _parse_cubin_elf_metrics(raw) if kind == "cubin" else {}
    return {
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{sm_major}{sm_minor}",
        "bin_kind": kind,
        "bin_size": len(raw),
        "compile_log": log_text,
        "expected_kernels": list(_KERNEL_NAMES),
        "kernels": elf_metrics,
    }


def _get_module(sm_major: int, sm_minor: int) -> dict[str, Any]:
    key = (sm_major, sm_minor)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached

    _init_cuda_and_nvrtc()
    flags = ["--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE, sm_major, sm_minor, flags)

    _ensure_thread_ctx()
    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData 失败 ({bin_kind}): {rc}")

    def _attr(fn, attr):
        val = ctypes.c_int()
        cu.cuFuncGetAttribute(ctypes.byref(val), attr, fn)
        return int(val.value)

    fns: dict[str, ctypes.c_void_p] = {}
    metrics: dict[str, dict[str, int]] = {}
    for name in _KERNEL_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("ascii"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction({name}) 失败：{rc}")
        fns[name] = fn
        metrics[name] = {
            "local_spill_bytes": _attr(fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
            "regs": _attr(fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
            "shared_bytes": _attr(fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        }

    sm_count = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    entry = {
        "module": mod,
        "fns": fns,
        "metrics": metrics,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "sm_count": sm_count,
    }
    _MODULE_CACHE[key] = entry
    return entry


def get_moe_kernel_info() -> dict[str, Any]:
    """返回已加载 NVRTC MoE 核函数的架构、缓存命中、寄存器与本地溢出指标。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = torch.cuda.get_device_capability()
    if (maj, min_) < (8, 0):
        return {"available": False, "sm": f"sm_{maj}{min_}", "reason": "TensorCore BF16 MMA 需要 sm_80+"}
    entry = _get_module(maj, min_)
    return {
        "available": True,
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "sm_count": entry["sm_count"],
        "bin_kind": entry["bin_kind"],
        "cache_hit": entry["cache_hit"],
        "kernels": entry["metrics"],
    }


def _ensure_thread_ctx() -> None:
    """确保当前线程（含 PyTorch C++ autograd 工作线程）已绑定 CUDA Driver 上下文。"""
    if getattr(_CU_TLS, "ctx_bound", False):
        return
    cur = ctypes.c_void_p()
    rc = _CU_LIB.cuCtxGetCurrent(ctypes.byref(cur))
    if rc != 0 or not cur.value:
        rc = _CU_LIB.cuCtxSetCurrent(_CU_CONTEXT)
        if rc != 0:
            raise RuntimeError(f"cuCtxSetCurrent 失败：{rc}")
    _CU_TLS.ctx_bound = True


def _launch_args(
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    spec: tuple[tuple[str, int | float], ...],
) -> None:
    """基于 _LaunchScratch 的零分配 cuLaunchKernel 发射器。spec 元素为 ('u64'|'i32'|'i64'|'f32', value)。"""
    _ensure_thread_ctx()
    sc = _get_scratch()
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
        0,
        ctypes.c_void_p(stream_ptr),
        ptrs,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


def _choose_dw_split_k(E: int, N: int, K: int, M_total: int, sm_count: int) -> int:
    """纯静态整型启发式选择 dw Split-K（100% CUDAGraph 安全，专门解决 v0.2.1 d_routed=128 仅 96 CTA 欠占用）。"""
    if M_total <= 0 or E <= 0 or N <= 0 or K <= 0:
        return 1
    n_tiles = (N + 63) // 64
    k_tiles = (K + 63) // 64
    base_tiles = E * n_tiles * k_tiles
    avg_m = M_total // E
    if avg_m < 256 or base_tiles >= sm_count * 4:
        return 1
    # Core (E=12, N=128, K=256 -> 96 tiles, avg_m=683) -> split_k=4 (384 tiles, 2.82 waves)
    # PC   (E=8,  N=256, K=256 -> 128 tiles, avg_m=1024) -> split_k=2 (256 tiles, 1.88 waves)
    if base_tiles <= sm_count * 3:
        return min(4, max(2, avg_m // 160))
    return 2


def _valid_bf16_shadow(shadow: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor | None:
    if (
        shadow is not None
        and shadow.is_cuda
        and shadow.dtype == torch.bfloat16
        and shadow.device == ref.device
        and shadow.shape == ref.shape
    ):
        return shadow.contiguous()
    return None


# ---------------------------------------------------------------------------
# 1. 零 DtoH 专家计数与偏移（替代 torch.bincount，100% 向后兼容）
# ---------------------------------------------------------------------------

def expert_counts_and_offsets(
    expert_ids: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算专家计数 counts[E] (int64) 与独占结束偏移 offs[E] (int32)，0 次 DtoH 同步。"""
    E = int(num_experts)
    if E <= 0:
        raise ValueError(f"num_experts 必须 > 0，得到 {num_experts}")
    idx = expert_ids.reshape(-1)
    if (
        idx.is_cuda
        and E <= 64
        and _device_cap(idx.device) >= (8, 0)
    ):
        M = int(idx.numel())
        counts = torch.zeros(E, dtype=torch.int64, device=idx.device)
        offs = torch.zeros(E, dtype=torch.int32, device=idx.device)
        if M == 0:
            return counts, offs
        idx_i32 = idx.contiguous() if idx.dtype == torch.int32 else idx.to(dtype=torch.int32).contiguous()
        maj, min_ = _device_cap(idx.device)
        mod = _get_module(maj, min_)
        chunk_sz = max(256, (((M + 127) // 128) + 255) & ~255)
        num_chunks = (M + chunk_sz - 1) // chunk_sz
        chunk_hist = torch.empty((num_chunks, E), dtype=torch.int32, device=idx.device)
        chunk_off = torch.empty((num_chunks, E), dtype=torch.int32, device=idx.device)
        stream_ptr = int(torch.cuda.current_stream(idx.device).cuda_stream)
        _launch_args(
            mod["fns"]["moe_count_chunks_kernel"],
            (num_chunks, 1, 1),
            (256, 1, 1),
            stream_ptr,
            (
                ("u64", idx_i32.data_ptr()),
                ("u64", chunk_hist.data_ptr()),
                ("i32", M),
                ("i32", E),
                ("i32", chunk_sz),
            ),
        )
        _launch_args(
            mod["fns"]["moe_scan_chunks_kernel"],
            (1, 1, 1),
            (64, 1, 1),
            stream_ptr,
            (
                ("u64", chunk_hist.data_ptr()),
                ("u64", chunk_off.data_ptr()),
                ("u64", offs.data_ptr()),
                ("u64", counts.data_ptr()),
                ("u64", 0),
                ("u64", 0),
                ("i32", num_chunks),
                ("i32", E),
            ),
        )
        return counts, offs

    if idx.dtype != torch.int64:
        idx = idx.to(dtype=torch.int64)
    counts = torch.zeros(E, dtype=torch.int64, device=idx.device)
    if idx.numel() > 0:
        ones = torch.ones_like(idx, dtype=torch.int64)
        counts.scatter_add_(0, idx, ones)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return counts, offs


# ---------------------------------------------------------------------------
# 2. Grouped BF16 GEMM v2（零 bank 冲突 ldmatrix[.trans] + 2-stage + Split-K + 可选 BF16 影子）
# ---------------------------------------------------------------------------

def grouped_bf16_gemm_eager(
    A: torch.Tensor,
    B: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """纯 PyTorch 参考实现：Y[start_e:end_e] = A[start_e:end_e] @ B[e].T。"""
    M_total, K = A.shape
    E, N, K_b = B.shape
    if K != K_b:
        raise ValueError(f"A 与 B 的 K 维不匹配：{K} vs {K_b}")
    if offs.shape != (E,):
        raise ValueError(f"offs 形状必须为 ({E},)，得到 {tuple(offs.shape)}")
    if M_total == 0:
        return A.new_zeros((0, N)) + (A.sum() * 0.0 + B.sum() * 0.0).to(dtype=A.dtype)

    offs_list = offs.to(dtype=torch.int64).tolist()
    outs: list[torch.Tensor] = []
    start = 0
    for e in range(E):
        end = offs_list[e]
        if end > start:
            w_e = B[e].to(dtype=A.dtype)
            outs.append(F.linear(A[start:end], w_e))
        else:
            outs.append((B[e].sum() * 0.0).to(dtype=A.dtype).expand(0, N))
        start = end
    return torch.cat(outs, dim=0)


def _launch_grouped_dw(
    mod: dict[str, Any],
    dY_c: torch.Tensor,
    A_c: torch.Tensor,
    offs_i32: torch.Tensor,
    out_dtype: torch.dtype,
    E: int,
    N: int,
    K: int,
    stream_ptr: int,
    *,
    out_buf: torch.Tensor | None = None,
    accum: bool = False,
) -> torch.Tensor:
    M_total = int(A_c.size(0))
    n_tiles = (N + 63) // 64
    k_tiles = (K + 63) // 64
    split_k = _choose_dw_split_k(E, N, K, M_total, mod["sm_count"])
    total_w_tiles = max(1, E * n_tiles * k_tiles * split_k)
    grid_w = min(total_w_tiles, mod["sm_count"] * 8)
    accum_i = 1 if accum else 0
    reuse_ok = (
        out_buf is not None
        and out_buf.shape == (E, N, K)
        and out_buf.dtype == out_dtype
        and out_buf.is_contiguous()
    )

    if split_k == 1 and out_dtype == torch.bfloat16:
        dB = out_buf if (reuse_ok and not accum) else torch.empty((E, N, K), dtype=torch.bfloat16, device=A_c.device)
        _launch_args(
            mod["fns"]["grouped_gemm_dw_bf16_kernel"],
            (grid_w, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", dY_c.data_ptr()),
                ("u64", A_c.data_ptr()),
                ("u64", offs_i32.data_ptr()),
                ("u64", dB.data_ptr()),
                ("i32", E),
                ("i32", N),
                ("i32", K),
            ),
        )
        if reuse_ok and accum:
            out_buf.add_(dB)
            return out_buf
        return dB

    if split_k == 1:
        if reuse_ok and out_dtype == torch.float32:
            dB = out_buf
            eff_accum = accum_i
        else:
            dB = torch.empty((E, N, K), dtype=torch.float32, device=A_c.device)
            eff_accum = 0
        _launch_args(
            mod["fns"]["grouped_gemm_dw_f32_kernel"],
            (grid_w, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", dY_c.data_ptr()),
                ("u64", A_c.data_ptr()),
                ("u64", offs_i32.data_ptr()),
                ("u64", dB.data_ptr()),
                ("i32", E),
                ("i32", N),
                ("i32", K),
                ("i32", 1),
                ("i32", eff_accum),
            ),
        )
        return dB if dB.dtype == out_dtype else dB.to(dtype=out_dtype)

    partial = torch.empty((split_k, E, N, K), dtype=torch.float32, device=A_c.device)
    _launch_args(
        mod["fns"]["grouped_gemm_dw_f32_kernel"],
        (grid_w, 1, 1),
        (128, 1, 1),
        stream_ptr,
        (
            ("u64", dY_c.data_ptr()),
            ("u64", A_c.data_ptr()),
            ("u64", offs_i32.data_ptr()),
            ("u64", partial.data_ptr()),
            ("i32", E),
            ("i32", N),
            ("i32", K),
            ("i32", split_k),
            ("i32", 0),
        ),
    )
    plane_elems = E * N * K
    grid_r = max(1, min((plane_elems + 255) // 256, mod["sm_count"] * 16))
    if out_dtype == torch.bfloat16:
        dB = out_buf if reuse_ok else torch.empty((E, N, K), dtype=torch.bfloat16, device=A_c.device)
        _launch_args(
            mod["fns"]["splitk_reduce_bf16_kernel"],
            (grid_r, 1, 1),
            (256, 1, 1),
            stream_ptr,
            (
                ("u64", partial.data_ptr()),
                ("u64", dB.data_ptr()),
                ("i64", plane_elems),
                ("i32", split_k),
                ("i32", accum_i if reuse_ok else 0),
            ),
        )
        return dB

    if reuse_ok and out_dtype == torch.float32:
        dB = out_buf
        eff_accum = accum_i
    else:
        dB = torch.empty((E, N, K), dtype=torch.float32, device=A_c.device)
        eff_accum = 0
    _launch_args(
        mod["fns"]["splitk_reduce_f32_kernel"],
        (grid_r, 1, 1),
        (256, 1, 1),
        stream_ptr,
        (
            ("u64", partial.data_ptr()),
            ("u64", dB.data_ptr()),
            ("i64", plane_elems),
            ("i32", split_k),
            ("i32", eff_accum),
        ),
    )
    return dB if dB.dtype == out_dtype else dB.to(dtype=out_dtype)


class _GroupedBF16GemmNVRTC(torch.autograd.Function):
    """零 DtoH NVRTC TensorCore Grouped BF16 GEMM v2 Autograd 桥接（支持可选 BF16 权重影子）。"""

    @staticmethod
    def forward(
        ctx,
        A: torch.Tensor,
        B: torch.Tensor,
        offs: torch.Tensor,
        B_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M_total, K = A.shape
        E, N, _ = B.shape
        maj, min_ = _device_cap(A.device)
        mod = _get_module(maj, min_)

        A_c = A.contiguous()
        B_shadow = _valid_bf16_shadow(B_bf16, B)
        B_read = B_shadow if B_shadow is not None else B.contiguous()
        offs_i32 = offs.contiguous() if offs.dtype == torch.int32 else offs.to(dtype=torch.int32).contiguous()

        Y = torch.empty((M_total, N), dtype=torch.bfloat16, device=A.device)

        if M_total > 0 and N > 0 and K > 0 and E > 0:
            n_tiles = (N + 63) // 64
            max_m_tiles = (M_total // 64) + E
            max_tiles = max(1, max_m_tiles * n_tiles)
            grid_x = min(max_tiles, mod["sm_count"] * 8)
            stream_ptr = int(torch.cuda.current_stream(A.device).cuda_stream)
            fn_name = (
                "grouped_gemm_nt_bf16_w32_kernel"
                if B_read.dtype == torch.float32
                else "grouped_gemm_nt_bf16_kernel"
            )
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (128, 1, 1),
                stream_ptr,
                (
                    ("u64", A_c.data_ptr()),
                    ("u64", B_read.data_ptr()),
                    ("u64", offs_i32.data_ptr()),
                    ("u64", Y.data_ptr()),
                    ("i32", E),
                    ("i32", N),
                    ("i32", K),
                ),
            )

        ctx.save_for_backward(A_c, B_read, offs_i32)
        ctx.meta = (E, N, K, maj, min_, B.dtype)
        return Y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        A_c, B_read, offs_i32 = ctx.saved_tensors
        E, N, K, maj, min_, b_orig_dtype = ctx.meta
        M_total = A_c.size(0)
        need_da = ctx.needs_input_grad[0]
        need_db = ctx.needs_input_grad[1]

        if M_total == 0 or N == 0 or K == 0 or E == 0:
            dA = torch.zeros_like(A_c) if need_da else None
            dB = torch.zeros((E, N, K), dtype=b_orig_dtype, device=A_c.device) if need_db else None
            return dA, dB, None, None

        mod = _get_module(maj, min_)
        dY_c = dY.contiguous() if dY.dtype == torch.bfloat16 else dY.to(dtype=torch.bfloat16).contiguous()
        stream_ptr = int(torch.cuda.current_stream(A_c.device).cuda_stream)

        dA = None
        if need_da:
            dA = torch.empty((M_total, K), dtype=torch.bfloat16, device=A_c.device)
            k_tiles = (K + 63) // 64
            max_m_tiles = (M_total // 64) + E
            max_tiles = max(1, max_m_tiles * k_tiles)
            grid_x = min(max_tiles, mod["sm_count"] * 8)
            fn_da = (
                "grouped_gemm_nn_bf16_w32_kernel"
                if B_read.dtype == torch.float32
                else "grouped_gemm_nn_bf16_kernel"
            )
            _launch_args(
                mod["fns"][fn_da],
                (grid_x, 1, 1),
                (128, 1, 1),
                stream_ptr,
                (
                    ("u64", dY_c.data_ptr()),
                    ("u64", B_read.data_ptr()),
                    ("u64", offs_i32.data_ptr()),
                    ("u64", dA.data_ptr()),
                    ("i32", E),
                    ("i32", N),
                    ("i32", K),
                ),
            )

        dB = None
        if need_db:
            dB = _launch_grouped_dw(mod, dY_c, A_c, offs_i32, b_orig_dtype, E, N, K, stream_ptr)

        return dA, dB, None, None


def grouped_bf16_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    offs: torch.Tensor,
    *,
    force_eager: bool = False,
    B_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """分组矩阵乘统一入口：CUDA (sm_80+) BF16 走 NVRTC TensorCore v2，否则回退纯 PyTorch。"""
    if A.ndim != 2:
        raise ValueError(f"A 必须为 2D [M_total, K]，得到 {tuple(A.shape)}")
    if B.ndim != 3:
        raise ValueError(f"B 必须为 3D [E, N, K]，得到 {tuple(B.shape)}")
    if A.size(1) != B.size(2):
        raise ValueError(f"A.size(1) 必须等于 B.size(2)：{A.size(1)} vs {B.size(2)}")
    if offs.ndim != 1 or offs.size(0) != B.size(0):
        raise ValueError(f"offs 形状必须为 ({B.size(0)},)，得到 {tuple(offs.shape)}")

    if (
        not force_eager
        and A.is_cuda
        and B.is_cuda
        and offs.is_cuda
        and A.dtype == torch.bfloat16
        and B.dtype in (torch.bfloat16, torch.float32)
        and _device_cap(A.device) >= (8, 0)
    ):
        return _GroupedBF16GemmNVRTC.apply(A, B, offs, B_bf16)

    return grouped_bf16_gemm_eager(A, B, offs)


# ---------------------------------------------------------------------------
# 3. 融合 SwiGLU（保持 100% 向后兼容 packed & pair）
# ---------------------------------------------------------------------------

class _FusedSwiGLUPackedNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate_up.shape
        D = orig_shape[-1] // 2
        rows = gate_up.numel() // orig_shape[-1]
        gu_c = gate_up.contiguous()
        out = torch.empty((*orig_shape[:-1], D), dtype=gu_c.dtype, device=gu_c.device)

        maj, min_ = _device_cap(gu_c.device)
        if rows > 0 and D > 0:
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_fwd_bf16_kernel" if gu_c.dtype == torch.bfloat16 else "fused_swiglu_fwd_f32_kernel"
            work = (rows * (D >> 3)) if (gu_c.dtype == torch.bfloat16 and (D & 7) == 0) else (rows * D)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(gu_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", gu_c.data_ptr()),
                    ("u64", 0),
                    ("u64", out.data_ptr()),
                    ("i64", rows),
                    ("i32", D),
                    ("i32", 1),
                ),
            )

        ctx.save_for_backward(gu_c)
        ctx.meta = (rows, D, maj, min_)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gu_c,) = ctx.saved_tensors
        rows, D, maj, min_ = ctx.meta
        dgu = torch.empty_like(gu_c)
        if rows > 0 and D > 0:
            dout_c = dout.contiguous().to(dtype=gu_c.dtype)
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_bwd_bf16_kernel" if gu_c.dtype == torch.bfloat16 else "fused_swiglu_bwd_f32_kernel"
            work = (rows * (D >> 3)) if (gu_c.dtype == torch.bfloat16 and (D & 7) == 0) else (rows * D)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(gu_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", gu_c.data_ptr()),
                    ("u64", 0),
                    ("u64", dout_c.data_ptr()),
                    ("u64", dgu.data_ptr()),
                    ("u64", 0),
                    ("i64", rows),
                    ("i32", D),
                    ("i32", 1),
                ),
            )
        return dgu


class _FusedSwiGLUPairNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        orig_shape = gate.shape
        D = orig_shape[-1]
        rows = gate.numel() // D if D > 0 else 0
        g_c = gate.contiguous()
        u_c = up.contiguous().to(dtype=g_c.dtype)
        out = torch.empty(orig_shape, dtype=g_c.dtype, device=g_c.device)

        maj, min_ = _device_cap(g_c.device)
        if rows > 0 and D > 0:
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_fwd_bf16_kernel" if g_c.dtype == torch.bfloat16 else "fused_swiglu_fwd_f32_kernel"
            work = (rows * (D >> 3)) if (g_c.dtype == torch.bfloat16 and (D & 7) == 0) else (rows * D)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(g_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", g_c.data_ptr()),
                    ("u64", u_c.data_ptr()),
                    ("u64", out.data_ptr()),
                    ("i64", rows),
                    ("i32", D),
                    ("i32", 0),
                ),
            )

        ctx.save_for_backward(g_c, u_c)
        ctx.meta = (rows, D, maj, min_, up.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        rows, D, maj, min_, up_dtype = ctx.meta
        dg = torch.empty_like(g_c)
        du = torch.empty_like(u_c)
        if rows > 0 and D > 0:
            dout_c = dout.contiguous().to(dtype=g_c.dtype)
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_bwd_bf16_kernel" if g_c.dtype == torch.bfloat16 else "fused_swiglu_bwd_f32_kernel"
            work = (rows * (D >> 3)) if (g_c.dtype == torch.bfloat16 and (D & 7) == 0) else (rows * D)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(g_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", g_c.data_ptr()),
                    ("u64", u_c.data_ptr()),
                    ("u64", dout_c.data_ptr()),
                    ("u64", dg.data_ptr()),
                    ("u64", du.data_ptr()),
                    ("i64", rows),
                    ("i32", D),
                    ("i32", 0),
                ),
            )
        return dg, du.to(dtype=up_dtype)


def fused_swiglu(
    gate_up: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 SwiGLU：计算 silu(gate) * up（支持 packed [..., 2*D] 或分离 (gate, up) 两种调用）。"""
    if up is None:
        if gate_up.ndim < 1 or (gate_up.size(-1) % 2) != 0:
            raise ValueError(f"fused_swiglu(gate_up) 末维必须为偶数，得到 {tuple(gate_up.shape)}")
        if (
            not force_eager
            and gate_up.is_cuda
            and gate_up.dtype in (torch.bfloat16, torch.float32)
            and _device_cap(gate_up.device) >= (8, 0)
        ):
            return _FusedSwiGLUPackedNVRTC.apply(gate_up)
        g, u = gate_up.chunk(2, dim=-1)
        return F.silu(g) * u

    if gate_up.shape != up.shape:
        raise ValueError(f"gate 与 up 形状必须一致：{tuple(gate_up.shape)} vs {tuple(up.shape)}")
    if (
        not force_eager
        and gate_up.is_cuda
        and up.is_cuda
        and gate_up.dtype in (torch.bfloat16, torch.float32)
        and _device_cap(gate_up.device) >= (8, 0)
    ):
        return _FusedSwiGLUPairNVRTC.apply(gate_up, up)
    return F.silu(gate_up) * up


# ---------------------------------------------------------------------------
# 4. 融合双分支 Grouped SwiGLU（4 核->2 核前向，8 核->4 核反向，支持 BF16 权重影子）
# ---------------------------------------------------------------------------

def _grouped_swiglu_core_fwd(
    mod: dict[str, Any],
    xe_c: torch.Tensor,
    offs_i32: torch.Tensor,
    wg_read: torch.Tensor,
    wu_read: torch.Tensor,
    wd_read: torch.Tensor,
    E: int,
    d_r: int,
    d_m: int,
    stream_ptr: int,
    *,
    save_gu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    M_total = int(xe_c.size(0))
    H = torch.empty((M_total, d_r), dtype=torch.bfloat16, device=xe_c.device)
    G = torch.empty((M_total, d_r), dtype=torch.bfloat16, device=xe_c.device) if save_gu else None
    U = torch.empty((M_total, d_r), dtype=torch.bfloat16, device=xe_c.device) if save_gu else None
    Y = torch.empty((M_total, d_m), dtype=torch.bfloat16, device=xe_c.device)

    if M_total > 0 and d_r > 0 and d_m > 0 and E > 0:
        max_m_tiles = (M_total // 64) + E
        n_tiles_r = (d_r + 63) // 64
        grid_gu = min(max(1, max_m_tiles * n_tiles_r), mod["sm_count"] * 8)

        use_bf16_gu = (wg_read.dtype == torch.bfloat16 and wu_read.dtype == torch.bfloat16)
        if use_bf16_gu:
            fn_gu = mod["fns"]["grouped_gemm_dual_swiglu_fwd_bf16_kernel"]
            wg_use, wu_use = wg_read, wu_read
        else:
            fn_gu = mod["fns"]["grouped_gemm_dual_swiglu_fwd_w32_kernel"]
            wg_use = wg_read if wg_read.dtype == torch.float32 else wg_read.float().contiguous()
            wu_use = wu_read if wu_read.dtype == torch.float32 else wu_read.float().contiguous()

        _launch_args(
            fn_gu,
            (grid_gu, 1, 1),
            (256, 1, 1),
            stream_ptr,
            (
                ("u64", xe_c.data_ptr()),
                ("u64", wg_use.data_ptr()),
                ("u64", wu_use.data_ptr()),
                ("u64", offs_i32.data_ptr()),
                ("u64", G.data_ptr() if G is not None else 0),
                ("u64", U.data_ptr() if U is not None else 0),
                ("u64", H.data_ptr()),
                ("i32", E),
                ("i32", d_r),
                ("i32", d_m),
            ),
        )

        n_tiles_m = (d_m + 63) // 64
        grid_dn = min(max(1, max_m_tiles * n_tiles_m), mod["sm_count"] * 8)
        fn_dn = (
            mod["fns"]["grouped_gemm_nt_bf16_w32_kernel"]
            if wd_read.dtype == torch.float32
            else mod["fns"]["grouped_gemm_nt_bf16_kernel"]
        )
        _launch_args(
            fn_dn,
            (grid_dn, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", H.data_ptr()),
                ("u64", wd_read.data_ptr()),
                ("u64", offs_i32.data_ptr()),
                ("u64", Y.data_ptr()),
                ("i32", E),
                ("i32", d_m),
                ("i32", d_r),
            ),
        )

    return Y, G, U, H


def _grouped_swiglu_core_bwd(
    mod: dict[str, Any],
    dY_c: torch.Tensor,
    xe_c: torch.Tensor,
    G: torch.Tensor,
    U: torch.Tensor,
    H: torch.Tensor,
    offs_i32: torch.Tensor,
    wg_read: torch.Tensor,
    wu_read: torch.Tensor,
    wd_read: torch.Tensor,
    wg_orig_dtype: torch.dtype,
    wu_orig_dtype: torch.dtype,
    wd_orig_dtype: torch.dtype,
    E: int,
    d_r: int,
    d_m: int,
    need_dx: bool,
    need_dgw: bool,
    need_duw: bool,
    need_ddw: bool,
    stream_ptr: int,
    *,
    out_wg: torch.Tensor | None = None,
    out_wu: torch.Tensor | None = None,
    out_wd: torch.Tensor | None = None,
    accum: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    M_total = int(xe_c.size(0))
    if M_total == 0 or d_r == 0 or d_m == 0 or E == 0:
        d_xe = torch.zeros_like(xe_c) if need_dx else None
        d_wg = (out_wg if (accum and out_wg is not None) else torch.zeros((E, d_r, d_m), dtype=wg_orig_dtype, device=xe_c.device)) if need_dgw else None
        d_wu = (out_wu if (accum and out_wu is not None) else torch.zeros((E, d_r, d_m), dtype=wu_orig_dtype, device=xe_c.device)) if need_duw else None
        d_wd = (out_wd if (accum and out_wd is not None) else torch.zeros((E, d_m, d_r), dtype=wd_orig_dtype, device=xe_c.device)) if need_ddw else None
        return d_xe, d_wg, d_wu, d_wd

    # 1) d_w_down (Split-K, optional in-place accum)
    d_wd = (
        _launch_grouped_dw(
            mod, dY_c, H, offs_i32, wd_orig_dtype, E, d_m, d_r, stream_ptr,
            out_buf=out_wd, accum=accum,
        )
        if need_ddw
        else None
    )

    need_upper = need_dx or need_dgw or need_duw
    if not need_upper:
        return None, None, None, d_wd

    # 2) 融合 w_down dA + SwiGLU bwd -> 直接产出 dG, dU（零 dh 中间缓冲！）
    dG = torch.empty((M_total, d_r), dtype=torch.bfloat16, device=xe_c.device)
    dU = torch.empty((M_total, d_r), dtype=torch.bfloat16, device=xe_c.device)
    max_m_tiles = (M_total // 64) + E
    k_tiles_r = (d_r + 63) // 64
    grid_dn_da = min(max(1, max_m_tiles * k_tiles_r), mod["sm_count"] * 8)
    fn_dn_da = (
        mod["fns"]["grouped_gemm_down_da_swiglu_bwd_w32_kernel"]
        if wd_read.dtype == torch.float32
        else mod["fns"]["grouped_gemm_down_da_swiglu_bwd_bf16_kernel"]
    )
    _launch_args(
        fn_dn_da,
        (grid_dn_da, 1, 1),
        (128, 1, 1),
        stream_ptr,
        (
            ("u64", dY_c.data_ptr()),
            ("u64", wd_read.data_ptr()),
            ("u64", G.data_ptr()),
            ("u64", U.data_ptr()),
            ("u64", offs_i32.data_ptr()),
            ("u64", dG.data_ptr()),
            ("u64", dU.data_ptr()),
            ("i32", E),
            ("i32", d_m),
            ("i32", d_r),
        ),
    )

    # 3) 融合 Dual dA: d_xe = dG @ Bg + dU @ Bu（消除 dxe_2 与 dxe1+dxe2！）
    d_xe = None
    if need_dx:
        d_xe = torch.empty((M_total, d_m), dtype=torch.bfloat16, device=xe_c.device)
        k_tiles_m = (d_m + 63) // 64
        grid_da = min(max(1, max_m_tiles * k_tiles_m), mod["sm_count"] * 8)
        use_bf16_gu = (wg_read.dtype == torch.bfloat16 and wu_read.dtype == torch.bfloat16)
        if use_bf16_gu:
            fn_dual_da = mod["fns"]["grouped_gemm_dual_nn_bf16_kernel"]
            wg_use, wu_use = wg_read, wu_read
        else:
            fn_dual_da = mod["fns"]["grouped_gemm_dual_nn_bf16_w32_kernel"]
            wg_use = wg_read if wg_read.dtype == torch.float32 else wg_read.float().contiguous()
            wu_use = wu_read if wu_read.dtype == torch.float32 else wu_read.float().contiguous()
        _launch_args(
            fn_dual_da,
            (grid_da, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", dG.data_ptr()),
                ("u64", wg_use.data_ptr()),
                ("u64", dU.data_ptr()),
                ("u64", wu_use.data_ptr()),
                ("u64", offs_i32.data_ptr()),
                ("u64", d_xe.data_ptr()),
                ("i32", E),
                ("i32", d_r),
                ("i32", d_m),
            ),
        )

    # 4) 融合 Dual dB (Split-K): 单次加载 xe 同步算 d_wg 与 d_wu!
    d_wg = None
    d_wu = None
    if need_dgw and need_duw:
        n_tiles = (d_r + 63) // 64
        k_tiles = (d_m + 63) // 64
        split_k = _choose_dw_split_k(E, d_r, d_m, M_total, mod["sm_count"])
        total_w_tiles = max(1, E * n_tiles * k_tiles * split_k)
        grid_w = min(total_w_tiles, mod["sm_count"] * 8)
        if split_k == 1:
            reuse_g = (
                out_wg is not None
                and out_wg.shape == (E, d_r, d_m)
                and out_wg.dtype == torch.float32
                and wg_orig_dtype == torch.float32
                and out_wg.is_contiguous()
            )
            reuse_u = (
                out_wu is not None
                and out_wu.shape == (E, d_r, d_m)
                and out_wu.dtype == torch.float32
                and wu_orig_dtype == torch.float32
                and out_wu.is_contiguous()
            )
            if reuse_g and reuse_u:
                d_wg_f, d_wu_f = out_wg, out_wu
                eff_accum = 1 if accum else 0
            else:
                d_wg_f = torch.empty((E, d_r, d_m), dtype=torch.float32, device=xe_c.device)
                d_wu_f = torch.empty((E, d_r, d_m), dtype=torch.float32, device=xe_c.device)
                eff_accum = 0
            _launch_args(
                mod["fns"]["grouped_gemm_dual_dw_f32_kernel"],
                (grid_w, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", dG.data_ptr()),
                    ("u64", dU.data_ptr()),
                    ("u64", xe_c.data_ptr()),
                    ("u64", offs_i32.data_ptr()),
                    ("u64", d_wg_f.data_ptr()),
                    ("u64", d_wu_f.data_ptr()),
                    ("i32", E),
                    ("i32", d_r),
                    ("i32", d_m),
                    ("i32", 1),
                    ("i32", eff_accum),
                ),
            )
            if (not reuse_g) and out_wg is not None and accum and wg_orig_dtype == out_wg.dtype:
                d_wg = out_wg.add_(d_wg_f if wg_orig_dtype == torch.float32 else d_wg_f.to(dtype=wg_orig_dtype))
            else:
                d_wg = d_wg_f if wg_orig_dtype == torch.float32 else d_wg_f.to(dtype=wg_orig_dtype)
            if (not reuse_u) and out_wu is not None and accum and wu_orig_dtype == out_wu.dtype:
                d_wu = out_wu.add_(d_wu_f if wu_orig_dtype == torch.float32 else d_wu_f.to(dtype=wu_orig_dtype))
            else:
                d_wu = d_wu_f if wu_orig_dtype == torch.float32 else d_wu_f.to(dtype=wu_orig_dtype)
        else:
            p_g = torch.empty((split_k, E, d_r, d_m), dtype=torch.float32, device=xe_c.device)
            p_u = torch.empty((split_k, E, d_r, d_m), dtype=torch.float32, device=xe_c.device)
            _launch_args(
                mod["fns"]["grouped_gemm_dual_dw_f32_kernel"],
                (grid_w, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", dG.data_ptr()),
                    ("u64", dU.data_ptr()),
                    ("u64", xe_c.data_ptr()),
                    ("u64", offs_i32.data_ptr()),
                    ("u64", p_g.data_ptr()),
                    ("u64", p_u.data_ptr()),
                    ("i32", E),
                    ("i32", d_r),
                    ("i32", d_m),
                    ("i32", split_k),
                    ("i32", 0),
                ),
            )
            plane_elems = E * d_r * d_m
            grid_r = max(1, min((plane_elems + 255) // 256, mod["sm_count"] * 16))
            accum_i = 1 if accum else 0
            for part_buf, orig_dt, is_g, o_buf in ((p_g, wg_orig_dtype, True, out_wg), (p_u, wu_orig_dtype, False, out_wu)):
                reuse_ok = (
                    o_buf is not None
                    and o_buf.shape == (E, d_r, d_m)
                    and o_buf.dtype == orig_dt
                    and o_buf.is_contiguous()
                )
                if orig_dt == torch.bfloat16:
                    out_b = o_buf if reuse_ok else torch.empty((E, d_r, d_m), dtype=torch.bfloat16, device=xe_c.device)
                    _launch_args(
                        mod["fns"]["splitk_reduce_bf16_kernel"],
                        (grid_r, 1, 1),
                        (256, 1, 1),
                        stream_ptr,
                        (
                            ("u64", part_buf.data_ptr()),
                            ("u64", out_b.data_ptr()),
                            ("i64", plane_elems),
                            ("i32", split_k),
                            ("i32", accum_i if reuse_ok else 0),
                        ),
                    )
                else:
                    use_ob = reuse_ok and orig_dt == torch.float32
                    out_b = o_buf if use_ob else torch.empty((E, d_r, d_m), dtype=torch.float32, device=xe_c.device)
                    _launch_args(
                        mod["fns"]["splitk_reduce_f32_kernel"],
                        (grid_r, 1, 1),
                        (256, 1, 1),
                        stream_ptr,
                        (
                            ("u64", part_buf.data_ptr()),
                            ("u64", out_b.data_ptr()),
                            ("i64", plane_elems),
                            ("i32", split_k),
                            ("i32", accum_i if use_ob else 0),
                        ),
                    )
                    if out_b.dtype != orig_dt:
                        out_b = out_b.to(dtype=orig_dt)
                if is_g:
                    d_wg = out_b
                else:
                    d_wu = out_b
    else:
        if need_dgw:
            d_wg = _launch_grouped_dw(
                mod, dG, xe_c, offs_i32, wg_orig_dtype, E, d_r, d_m, stream_ptr,
                out_buf=out_wg, accum=accum,
            )
        if need_duw:
            d_wu = _launch_grouped_dw(
                mod, dU, xe_c, offs_i32, wu_orig_dtype, E, d_r, d_m, stream_ptr,
                out_buf=out_wu, accum=accum,
            )

    return d_xe, d_wg, d_wu, d_wd


class _GroupedSwiGLUFusedNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        xe: torch.Tensor,
        offs: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        w_gate_bf16: torch.Tensor | None = None,
        w_up_bf16: torch.Tensor | None = None,
        w_down_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        E, d_r, d_m = w_gate.shape
        maj, min_ = _device_cap(xe.device)
        mod = _get_module(maj, min_)
        xe_c = xe.contiguous()
        offs_i32 = offs.contiguous() if offs.dtype == torch.int32 else offs.to(dtype=torch.int32).contiguous()

        wg_s = _valid_bf16_shadow(w_gate_bf16, w_gate)
        wu_s = _valid_bf16_shadow(w_up_bf16, w_up)
        wd_s = _valid_bf16_shadow(w_down_bf16, w_down)
        wg_read = wg_s if wg_s is not None else w_gate.contiguous()
        wu_read = wu_s if wu_s is not None else w_up.contiguous()
        wd_read = wd_s if wd_s is not None else w_down.contiguous()

        stream_ptr = int(torch.cuda.current_stream(xe.device).cuda_stream)
        Y, G, U, H = _grouped_swiglu_core_fwd(
            mod, xe_c, offs_i32, wg_read, wu_read, wd_read, E, d_r, d_m, stream_ptr, save_gu=True
        )
        assert G is not None and U is not None
        ctx.save_for_backward(xe_c, G, U, H, offs_i32, wg_read, wu_read, wd_read)
        ctx.meta = (E, d_r, d_m, maj, min_, w_gate.dtype, w_up.dtype, w_down.dtype)
        return Y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        xe_c, G, U, H, offs_i32, wg_read, wu_read, wd_read = ctx.saved_tensors
        E, d_r, d_m, maj, min_, wg_dt, wu_dt, wd_dt = ctx.meta
        mod = _get_module(maj, min_)
        dY_c = dY.contiguous() if dY.dtype == torch.bfloat16 else dY.to(dtype=torch.bfloat16).contiguous()
        stream_ptr = int(torch.cuda.current_stream(xe_c.device).cuda_stream)

        d_xe, d_wg, d_wu, d_wd = _grouped_swiglu_core_bwd(
            mod,
            dY_c,
            xe_c,
            G,
            U,
            H,
            offs_i32,
            wg_read,
            wu_read,
            wd_read,
            wg_dt,
            wu_dt,
            wd_dt,
            E,
            d_r,
            d_m,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4],
            stream_ptr,
        )
        return d_xe, None, d_wg, d_wu, d_wd, None, None, None


def grouped_swiglu_nvrtc(
    xe: torch.Tensor,
    offs: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    force_eager: bool = False,
    w_gate_bf16: torch.Tensor | None = None,
    w_up_bf16: torch.Tensor | None = None,
    w_down_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """按专家排序后的完整 MoE SwiGLU（v2 融合双分支核，0 DtoH、CUDAGraph 兼容、100% 向后兼容）。"""
    if (
        not force_eager
        and xe.is_cuda
        and offs.is_cuda
        and w_gate.is_cuda
        and w_up.is_cuda
        and w_down.is_cuda
        and xe.dtype == torch.bfloat16
        and w_gate.dtype in (torch.bfloat16, torch.float32)
        and w_up.dtype in (torch.bfloat16, torch.float32)
        and w_down.dtype in (torch.bfloat16, torch.float32)
        and _device_cap(xe.device) >= (8, 0)
    ):
        return _GroupedSwiGLUFusedNVRTC.apply(
            xe, offs, w_gate, w_up, w_down, w_gate_bf16, w_up_bf16, w_down_bf16
        )

    g = grouped_bf16_gemm(xe, w_gate, offs, force_eager=force_eager, B_bf16=w_gate_bf16)
    u = grouped_bf16_gemm(xe, w_up, offs, force_eager=force_eager, B_bf16=w_up_bf16)
    h = fused_swiglu(g, u, force_eager=force_eager)
    return grouped_bf16_gemm(h, w_down, offs, force_eager=force_eager, B_bf16=w_down_bf16)


# ---------------------------------------------------------------------------
# 5. P0-1 全链路零原子计数排序 + 向量化重排 + Grouped SwiGLU + 零原子反重排/融合 y_shared
# ---------------------------------------------------------------------------

def _fused_moe_dispatch_swiglu_eager(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    n_experts: int,
    *,
    y_shared: torch.Tensor | None = None,
    step_counts: torch.Tensor | None = None,
    window_counts: torch.Tensor | None = None,
    record_stats: bool = False,
) -> torch.Tensor:
    """纯 PyTorch 数学等价参考实现（CPU / 通用回退，严格对齐 IsoExpMoE.forward 语义）。"""
    N, d = x_flat.shape
    topk = int(topk_idx.size(1))
    flat_idx = topk_idx.reshape(-1)
    flat_w = weights.reshape(-1)
    tok_idx = torch.arange(N, device=x_flat.device, dtype=torch.long).repeat_interleave(topk)

    counts, offs = expert_counts_and_offsets(flat_idx, n_experts)
    if record_stats and torch.is_grad_enabled():
        if step_counts is not None:
            step_counts.add_(counts.to(dtype=step_counts.dtype))
        if window_counts is not None:
            window_counts.add_(counts.to(dtype=window_counts.dtype))

    order = torch.argsort(flat_idx.to(dtype=torch.long), stable=True)
    tok_ord = tok_idx[order]
    w_ord = flat_w[order]
    xe = x_flat[tok_ord]

    g = grouped_bf16_gemm_eager(xe, w_gate, offs)
    u = grouped_bf16_gemm_eager(xe, w_up, offs)
    h = F.silu(g) * u
    out_ord = grouped_bf16_gemm_eager(h, w_down, offs)

    out_weighted = (out_ord.float() * w_ord.float().unsqueeze(-1)).to(dtype=x_flat.dtype)
    y_routed = torch.zeros_like(x_flat)
    if N > 0 and topk > 0:
        y_routed.index_add_(0, tok_ord, out_weighted)
    else:
        y_routed = y_routed + (out_weighted.sum() * 0.0).to(dtype=x_flat.dtype)

    if y_shared is not None:
        return y_shared + y_routed
    return y_routed


class _FusedMoEDispatchSwiGLUNVRTC(torch.autograd.Function):
    """P0-1 + P0-2 全链路零原子 MoE Dispatch + Grouped SwiGLU + Unpermute Autograd Function。"""

    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,
        topk_idx: torch.Tensor,
        weights: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        y_shared: torch.Tensor | None,
        w_gate_bf16: torch.Tensor | None,
        w_up_bf16: torch.Tensor | None,
        w_down_bf16: torch.Tensor | None,
        step_counts: torch.Tensor | None,
        window_counts: torch.Tensor | None,
        n_experts: int,
        record_stats: bool,
        dw_accum: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        N, d_m = x_flat.shape
        topk = int(topk_idx.size(1))
        M = N * topk
        E, d_r, _ = w_gate.shape
        maj, min_ = _device_cap(x_flat.device)
        mod = _get_module(maj, min_)
        stream_ptr = int(torch.cuda.current_stream(x_flat.device).cuda_stream)

        x_c = x_flat.contiguous()
        idx_i32 = topk_idx.contiguous() if topk_idx.dtype == torch.int32 else topk_idx.to(dtype=torch.int32).contiguous()
        w_f32 = weights.contiguous() if weights.dtype == torch.float32 else weights.to(dtype=torch.float32).contiguous()
        y_sh_c = y_shared.contiguous() if y_shared is not None else None

        wg_s = _valid_bf16_shadow(w_gate_bf16, w_gate)
        wu_s = _valid_bf16_shadow(w_up_bf16, w_up)
        wd_s = _valid_bf16_shadow(w_down_bf16, w_down)
        wg_read = wg_s if wg_s is not None else w_gate.contiguous()
        wu_read = wu_s if wu_s is not None else w_up.contiguous()
        wd_read = wd_s if wd_s is not None else w_down.contiguous()

        offs_i32 = torch.zeros(E, dtype=torch.int32, device=x_flat.device)
        inv_order = torch.empty((N, topk), dtype=torch.int32, device=x_flat.device)
        tok_ord = torch.empty((M,), dtype=torch.int32, device=x_flat.device)
        xe = torch.empty((M, d_m), dtype=torch.bfloat16, device=x_flat.device)

        if M > 0:
            # 1) 分块直方图 -> 扫描（含可选 _step_counts/_window_counts 更新）-> __match_any_sync 稳定散射
            chunk_sz = max(256, (((M + 127) // 128) + 255) & ~255)
            num_chunks = (M + chunk_sz - 1) // chunk_sz
            chunk_hist = torch.empty((num_chunks, E), dtype=torch.int32, device=x_flat.device)
            chunk_off = torch.empty((num_chunks, E), dtype=torch.int32, device=x_flat.device)

            _launch_args(
                mod["fns"]["moe_count_chunks_kernel"],
                (num_chunks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", idx_i32.data_ptr()),
                    ("u64", chunk_hist.data_ptr()),
                    ("i32", M),
                    ("i32", E),
                    ("i32", chunk_sz),
                ),
            )
            step_ptr = (
                step_counts.data_ptr()
                if (record_stats and step_counts is not None and step_counts.dtype == torch.int64)
                else 0
            )
            win_ptr = (
                window_counts.data_ptr()
                if (record_stats and window_counts is not None and window_counts.dtype == torch.int64)
                else 0
            )
            _launch_args(
                mod["fns"]["moe_scan_chunks_kernel"],
                (1, 1, 1),
                (64, 1, 1),
                stream_ptr,
                (
                    ("u64", chunk_hist.data_ptr()),
                    ("u64", chunk_off.data_ptr()),
                    ("u64", offs_i32.data_ptr()),
                    ("u64", 0),
                    ("u64", step_ptr),
                    ("u64", win_ptr),
                    ("i32", num_chunks),
                    ("i32", E),
                ),
            )
            _launch_args(
                mod["fns"]["fused_moe_count_sort_gather_kernel"],
                (num_chunks, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", idx_i32.data_ptr()),
                    ("u64", chunk_off.data_ptr()),
                    ("u64", inv_order.data_ptr()),
                    ("u64", tok_ord.data_ptr()),
                    ("i32", M),
                    ("i32", E),
                    ("i32", topk),
                    ("i32", chunk_sz),
                ),
            )
            # 2) 128-bit 向量化 gather xe = x_flat[tok_ord]
            grid_g = max(1, min((M + 7) // 8, mod["sm_count"] * 16))
            _launch_args(
                mod["fns"]["moe_gather_xe_bf16_kernel"],
                (grid_g, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", x_c.data_ptr()),
                    ("u64", tok_ord.data_ptr()),
                    ("u64", xe.data_ptr()),
                    ("i32", M),
                    ("i32", d_m),
                ),
            )

        # 3) 双分支融合 Grouped SwiGLU（4 核 -> 2 核）
        out_ord, G, U, H = _grouped_swiglu_core_fwd(
            mod, xe, offs_i32, wg_read, wu_read, wd_read, E, d_r, d_m, stream_ptr, save_gu=True
        )
        assert G is not None and U is not None

        # 4) 零原子向量化反重排 + 权重缩放 + 可选 y_shared 融合加法
        y_out = torch.empty((N, d_m), dtype=torch.bfloat16, device=x_flat.device)
        if N > 0:
            grid_u = max(1, min((N + 7) // 8, mod["sm_count"] * 16))
            _launch_args(
                mod["fns"]["fused_moe_unpermute_add_fwd_kernel"],
                (grid_u, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", out_ord.data_ptr()),
                    ("u64", w_f32.data_ptr()),
                    ("u64", inv_order.data_ptr()),
                    ("u64", y_sh_c.data_ptr() if y_sh_c is not None else 0),
                    ("u64", y_out.data_ptr()),
                    ("i32", N),
                    ("i32", d_m),
                    ("i32", topk),
                ),
            )

        ctx.save_for_backward(xe, G, U, H, out_ord, w_f32, inv_order, offs_i32, wg_read, wu_read, wd_read)
        ctx.meta = (
            N, topk, E, d_r, d_m, maj, min_,
            weights.dtype, w_gate.dtype, w_up.dtype, w_down.dtype,
            y_shared is not None,
        )
        ctx.dw_accum = dw_accum
        return y_out

    @staticmethod
    def backward(ctx, dy_out: torch.Tensor):
        xe, G, U, H, out_ord, w_f32, inv_order, offs_i32, wg_read, wu_read, wd_read = ctx.saved_tensors
        (
            N, topk, E, d_r, d_m, maj, min_,
            w_orig_dtype, wg_dt, wu_dt, wd_dt,
            has_y_shared,
        ) = ctx.meta

        need_dx = ctx.needs_input_grad[0]
        need_dw_tok = ctx.needs_input_grad[2]
        need_dgw = ctx.needs_input_grad[3]
        need_duw = ctx.needs_input_grad[4]
        need_ddw = ctx.needs_input_grad[5]
        need_dy_shared = has_y_shared and ctx.needs_input_grad[6]

        dw_accum = getattr(ctx, "dw_accum", None)
        use_accum = (dw_accum is not None and need_dgw and need_duw and need_ddw)
        if use_accum:
            is_first = dw_accum.get("g") is None
            rem = int(dw_accum.get("remaining", 1)) - 1
            dw_accum["remaining"] = rem
            out_wg_arg = None if is_first else dw_accum["g"]
            out_wu_arg = None if is_first else dw_accum["u"]
            out_wd_arg = None if is_first else dw_accum["d"]
            accum_flag = not is_first
        else:
            is_first = True
            rem = 0
            out_wg_arg = out_wu_arg = out_wd_arg = None
            accum_flag = False

        M = N * topk
        dy_c = dy_out.contiguous() if dy_out.dtype == torch.bfloat16 else dy_out.to(dtype=torch.bfloat16).contiguous()
        d_y_shared = dy_out if need_dy_shared else None

        if N == 0 or M == 0:
            d_x = torch.zeros((N, d_m), dtype=torch.bfloat16, device=xe.device) if need_dx else None
            d_w = torch.zeros((N, topk), dtype=w_orig_dtype, device=xe.device) if need_dw_tok else None
            d_wg = (out_wg_arg if (accum_flag and out_wg_arg is not None) else torch.zeros((E, d_r, d_m), dtype=wg_dt, device=xe.device)) if need_dgw else None
            d_wu = (out_wu_arg if (accum_flag and out_wu_arg is not None) else torch.zeros((E, d_r, d_m), dtype=wu_dt, device=xe.device)) if need_duw else None
            d_wd = (out_wd_arg if (accum_flag and out_wd_arg is not None) else torch.zeros((E, d_m, d_r), dtype=wd_dt, device=xe.device)) if need_ddw else None
            if use_accum:
                if rem > 0:
                    dw_accum["g"], dw_accum["u"], dw_accum["d"] = d_wg, d_wu, d_wd
                    d_wg = d_wu = d_wd = None
                else:
                    dw_accum["g"] = dw_accum["u"] = dw_accum["d"] = None
            return d_x, None, d_w, d_wg, d_wu, d_wd, d_y_shared, None, None, None, None, None, None, None, None

        mod = _get_module(maj, min_)
        stream_ptr = int(torch.cuda.current_stream(xe.device).cuda_stream)

        # 1) 零原子反重排反向：单核产出 d_out_ord 与 d_weights
        d_out_ord = torch.empty((M, d_m), dtype=torch.bfloat16, device=xe.device)
        d_weights_f32 = torch.empty((N, topk), dtype=torch.float32, device=xe.device)
        grid_u = max(1, min((N + 7) // 8, mod["sm_count"] * 16))
        _launch_args(
            mod["fns"]["fused_moe_unpermute_bwd_kernel"],
            (grid_u, 1, 1),
            (256, 1, 1),
            stream_ptr,
            (
                ("u64", dy_c.data_ptr()),
                ("u64", out_ord.data_ptr()),
                ("u64", w_f32.data_ptr()),
                ("u64", inv_order.data_ptr()),
                ("u64", d_out_ord.data_ptr()),
                ("u64", d_weights_f32.data_ptr()),
                ("i32", N),
                ("i32", d_m),
                ("i32", topk),
            ),
        )
        d_w = (
            (d_weights_f32 if w_orig_dtype == torch.float32 else d_weights_f32.to(dtype=w_orig_dtype))
            if need_dw_tok
            else None
        )

        # 2) Grouped SwiGLU 融合反向（8 核 -> 4 核，可选原地累加 dW 消除 R 次 aten::add_）
        d_xe, d_wg, d_wu, d_wd = _grouped_swiglu_core_bwd(
            mod,
            d_out_ord,
            xe,
            G,
            U,
            H,
            offs_i32,
            wg_read,
            wu_read,
            wd_read,
            wg_dt,
            wu_dt,
            wd_dt,
            E,
            d_r,
            d_m,
            need_dx,
            need_dgw,
            need_duw,
            need_ddw,
            stream_ptr,
            out_wg=out_wg_arg,
            out_wu=out_wu_arg,
            out_wd=out_wd_arg,
            accum=accum_flag,
        )
        if use_accum:
            if rem > 0:
                dw_accum["g"] = d_wg
                dw_accum["u"] = d_wu
                dw_accum["d"] = d_wd
                d_wg = d_wu = d_wd = None
            else:
                dw_accum["g"] = None
                dw_accum["u"] = None
                dw_accum["d"] = None

        # 3) 零原子 gather 反向：dx_flat[i] = sum_s d_xe[inv_order[i, s]]
        d_x = None
        if need_dx:
            assert d_xe is not None
            d_x = torch.empty((N, d_m), dtype=torch.bfloat16, device=xe.device)
            _launch_args(
                mod["fns"]["fused_moe_gather_bwd_kernel"],
                (grid_u, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", d_xe.data_ptr()),
                    ("u64", inv_order.data_ptr()),
                    ("u64", d_x.data_ptr()),
                    ("i32", N),
                    ("i32", d_m),
                    ("i32", topk),
                ),
            )

        return d_x, None, d_w, d_wg, d_wu, d_wd, d_y_shared, None, None, None, None, None, None, None, None


def fused_moe_dispatch_swiglu_nvrtc(
    x_flat: torch.Tensor,
    topk_idx: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    n_experts: int,
    *,
    y_shared: torch.Tensor | None = None,
    w_gate_bf16: torch.Tensor | None = None,
    w_up_bf16: torch.Tensor | None = None,
    w_down_bf16: torch.Tensor | None = None,
    step_counts: torch.Tensor | None = None,
    window_counts: torch.Tensor | None = None,
    record_stats: bool = False,
    dw_accum: dict[str, Any] | None = None,
    force_eager: bool = False,
) -> torch.Tensor:
    """P0-1+P0-2 全链路零原子 MoE（计数排序 + gather + 双分支 Grouped SwiGLU + 零原子反重排/可选 y_shared 融合）。"""
    E = int(n_experts)
    if x_flat.ndim != 2:
        raise ValueError(f"x_flat 必须为 2D [N, d]，得到 {tuple(x_flat.shape)}")
    if topk_idx.ndim != 2 or weights.ndim != 2 or topk_idx.shape != weights.shape:
        raise ValueError(f"topk_idx 与 weights 必须为同形 2D [N, k]：{tuple(topk_idx.shape)} vs {tuple(weights.shape)}")
    if topk_idx.size(0) != x_flat.size(0):
        raise ValueError(f"topk_idx 行数与 x_flat 不一致：{topk_idx.size(0)} vs {x_flat.size(0)}")
    if w_gate.shape[0] != E or w_up.shape[0] != E or w_down.shape[0] != E:
        raise ValueError(f"权重专家数与 n_experts={E} 不匹配")
    if y_shared is not None and y_shared.shape != x_flat.shape:
        raise ValueError(f"y_shared 形状必须匹配 x_flat：{tuple(y_shared.shape)} vs {tuple(x_flat.shape)}")

    if (
        not force_eager
        and E <= 64
        and x_flat.is_cuda
        and topk_idx.is_cuda
        and weights.is_cuda
        and w_gate.is_cuda
        and w_up.is_cuda
        and w_down.is_cuda
        and (y_shared is None or (y_shared.is_cuda and y_shared.dtype == torch.bfloat16))
        and x_flat.dtype == torch.bfloat16
        and w_gate.dtype in (torch.bfloat16, torch.float32)
        and w_up.dtype in (torch.bfloat16, torch.float32)
        and w_down.dtype in (torch.bfloat16, torch.float32)
        and _device_cap(x_flat.device) >= (8, 0)
    ):
        return _FusedMoEDispatchSwiGLUNVRTC.apply(
            x_flat,
            topk_idx,
            weights,
            w_gate,
            w_up,
            w_down,
            y_shared,
            w_gate_bf16,
            w_up_bf16,
            w_down_bf16,
            step_counts,
            window_counts,
            E,
            bool(record_stats and torch.is_grad_enabled()),
            dw_accum,
        )

    return _fused_moe_dispatch_swiglu_eager(
        x_flat,
        topk_idx,
        weights,
        w_gate,
        w_up,
        w_down,
        E,
        y_shared=y_shared,
        step_counts=step_counts,
        window_counts=window_counts,
        record_stats=record_stats,
    )


# ---------------------------------------------------------------------------
# 6. P1-3 融合 FP32 Router + Top-2 + 6× 稀疏反向（W_router 常驻 SMEM）
# ---------------------------------------------------------------------------

def _fused_moe_router_topk_eager(
    x_flat: torch.Tensor,
    delta_flat: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = 2,
    unnorm_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """纯 PyTorch FP32 Router 精确参考实现（1:1 匹配 IsoExpMoE.forward:637-657）。"""
    N, d = x_flat.shape
    d_in = int(weight.size(1))
    if d_in == 2 * d:
        if delta_flat is None:
            r_in = torch.cat([x_flat.float(), torch.zeros((N, d), dtype=torch.float32, device=x_flat.device)], dim=-1)
        else:
            r_in = torch.cat([x_flat.float(), delta_flat.float()], dim=-1)
    elif d_in == d:
        r_in = x_flat.float()
    else:
        raise ValueError(f"router weight 输入维 {d_in} 必须等于 d ({d}) 或 2*d ({2*d})")

    logits = F.linear(r_in, weight.float())  # [N, E] FP32
    raw_scores = torch.sigmoid(logits)
    sel_scores = raw_scores + bias.float().unsqueeze(0)
    _, topk_idx_i64 = sel_scores.topk(topk, dim=-1, sorted=True)
    raw_sig = raw_scores.gather(-1, topk_idx_i64)
    weights = raw_sig if unnorm_gate else raw_sig / (raw_sig.sum(dim=-1, keepdim=True) + 1e-6)
    return topk_idx_i64.to(dtype=torch.int32), weights, raw_sig


class _FusedMoERouterTop2NVRTC(torch.autograd.Function):
    """P1-3 融合 FP32 Router + Top-2 前向 + 6× 稀疏反向 Autograd Function。"""

    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,
        delta_flat: torch.Tensor | None,
        weight: torch.Tensor,
        bias: torch.Tensor,
        unnorm_gate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N, D = x_flat.shape
        E, D_in = weight.shape
        maj, min_ = _device_cap(x_flat.device)
        mod = _get_module(maj, min_)
        stream_ptr = int(torch.cuda.current_stream(x_flat.device).cuda_stream)

        x_c = x_flat.contiguous()
        d_c = delta_flat.contiguous() if delta_flat is not None else None
        w_f32 = weight.contiguous() if weight.dtype == torch.float32 else weight.float().contiguous()
        b_f32 = bias.contiguous() if bias.dtype == torch.float32 else bias.float().contiguous()

        topk_idx = torch.empty((N, 2), dtype=torch.int32, device=x_flat.device)
        weights_out = torch.empty((N, 2), dtype=torch.float32, device=x_flat.device)
        raw_sig_out = torch.empty((N, 2), dtype=torch.float32, device=x_flat.device)

        if N > 0:
            grid_x = max(1, min((N + 7) // 8, mod["sm_count"] * 12))
            _launch_args(
                mod["fns"]["fused_router_topk2_fwd_kernel"],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", x_c.data_ptr()),
                    ("u64", d_c.data_ptr() if d_c is not None else 0),
                    ("u64", w_f32.data_ptr()),
                    ("u64", b_f32.data_ptr()),
                    ("u64", topk_idx.data_ptr()),
                    ("u64", weights_out.data_ptr()),
                    ("u64", raw_sig_out.data_ptr()),
                    ("i32", N),
                    ("i32", D),
                    ("i32", D_in),
                    ("i32", E),
                    ("i32", 1 if unnorm_gate else 0),
                ),
            )

        ctx.mark_non_differentiable(topk_idx)
        ctx.save_for_backward(
            x_c,
            d_c if d_c is not None else x_c.new_empty((0,)),
            w_f32,
            topk_idx,
            raw_sig_out,
        )
        ctx.meta = (N, D, D_in, E, bool(unnorm_gate), d_c is not None, maj, min_, weight.dtype)
        return topk_idx, weights_out, raw_sig_out

    @staticmethod
    def backward(ctx, _d_idx, d_weights: torch.Tensor | None, d_raw_sig: torch.Tensor | None):
        x_c, d_saved, w_f32, topk_idx, raw_sig = ctx.saved_tensors
        N, D, D_in, E, unnorm_gate, has_delta, maj, min_, w_orig_dtype = ctx.meta
        d_c = d_saved if has_delta else None

        need_dx = ctx.needs_input_grad[0]
        need_dd = has_delta and ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]

        if N == 0 or (d_weights is None and d_raw_sig is None):
            dx = torch.zeros_like(x_c) if need_dx else None
            dd = torch.zeros((N, D), dtype=torch.bfloat16, device=x_c.device) if need_dd else None
            dw = torch.zeros((E, D_in), dtype=w_orig_dtype, device=x_c.device) if need_dw else None
            return dx, dd, dw, None, None

        mod = _get_module(maj, min_)
        stream_ptr = int(torch.cuda.current_stream(x_c.device).cuda_stream)
        dw_t = (
            d_weights.contiguous() if d_weights.dtype == torch.float32 else d_weights.float().contiguous()
        ) if d_weights is not None else None
        dr_t = (
            d_raw_sig.contiguous() if d_raw_sig.dtype == torch.float32 else d_raw_sig.float().contiguous()
        ) if d_raw_sig is not None else None

        dx = None
        dd = None
        if need_dx or need_dd:
            if need_dx:
                dx = torch.empty((N, D), dtype=torch.bfloat16, device=x_c.device)
            if need_dd:
                dd = torch.empty((N, D), dtype=torch.bfloat16, device=x_c.device)
            grid_x = max(1, min((N + 7) // 8, mod["sm_count"] * 12))
            _launch_args(
                mod["fns"]["fused_router_topk2_bwd_dx_kernel"],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", topk_idx.data_ptr()),
                    ("u64", raw_sig.data_ptr()),
                    ("u64", dw_t.data_ptr() if dw_t is not None else 0),
                    ("u64", dr_t.data_ptr() if dr_t is not None else 0),
                    ("u64", w_f32.data_ptr()),
                    ("u64", dx.data_ptr() if dx is not None else 0),
                    ("u64", dd.data_ptr() if dd is not None else 0),
                    ("i32", N),
                    ("i32", D),
                    ("i32", D_in),
                    ("i32", E),
                    ("i32", 1 if unnorm_gate else 0),
                ),
            )

        dw = None
        if need_dw:
            split_n = 4 if N >= 512 else 1
            c_blocks = (D_in + 63) // 64
            total_tiles = max(1, E * c_blocks * split_n)
            grid_dw = min(total_tiles, mod["sm_count"] * 12)
            if split_n == 1:
                dw_f = torch.empty((E, D_in), dtype=torch.float32, device=x_c.device)
                _launch_args(
                    mod["fns"]["fused_router_topk2_bwd_dw_kernel"],
                    (grid_dw, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    (
                        ("u64", x_c.data_ptr()),
                        ("u64", d_c.data_ptr() if d_c is not None else 0),
                        ("u64", topk_idx.data_ptr()),
                        ("u64", raw_sig.data_ptr()),
                        ("u64", dw_t.data_ptr() if dw_t is not None else 0),
                        ("u64", dr_t.data_ptr() if dr_t is not None else 0),
                        ("u64", dw_f.data_ptr()),
                        ("i32", N),
                        ("i32", D),
                        ("i32", D_in),
                        ("i32", E),
                        ("i32", 1 if unnorm_gate else 0),
                        ("i32", 1),
                    ),
                )
            else:
                partial = torch.empty((split_n, E, D_in), dtype=torch.float32, device=x_c.device)
                _launch_args(
                    mod["fns"]["fused_router_topk2_bwd_dw_kernel"],
                    (grid_dw, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    (
                        ("u64", x_c.data_ptr()),
                        ("u64", d_c.data_ptr() if d_c is not None else 0),
                        ("u64", topk_idx.data_ptr()),
                        ("u64", raw_sig.data_ptr()),
                        ("u64", dw_t.data_ptr() if dw_t is not None else 0),
                        ("u64", dr_t.data_ptr() if dr_t is not None else 0),
                        ("u64", partial.data_ptr()),
                        ("i32", N),
                        ("i32", D),
                        ("i32", D_in),
                        ("i32", E),
                        ("i32", 1 if unnorm_gate else 0),
                        ("i32", split_n),
                    ),
                )
                dw_f = torch.empty((E, D_in), dtype=torch.float32, device=x_c.device)
                plane_elems = E * D_in
                grid_r = max(1, min((plane_elems + 255) // 256, mod["sm_count"] * 16))
                _launch_args(
                    mod["fns"]["splitk_reduce_f32_kernel"],
                    (grid_r, 1, 1),
                    (256, 1, 1),
                    stream_ptr,
                    (("u64", partial.data_ptr()), ("u64", dw_f.data_ptr()), ("i64", plane_elems), ("i32", split_n), ("i32", 0)),
                )
            dw = dw_f if w_orig_dtype == torch.float32 else dw_f.to(dtype=w_orig_dtype)

        return dx, dd, dw, None, None


def fused_moe_router_topk_nvrtc(
    x_flat: torch.Tensor,
    delta_flat: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int = 2,
    unnorm_gate: bool = False,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """P1-3 融合 FP32 Router + Top-2 + 6× 稀疏反向，返回 (topk_idx_i32, weights_f32, raw_sig_f32)。"""
    if x_flat.ndim != 2:
        raise ValueError(f"x_flat 必须为 2D [N, d]，得到 {tuple(x_flat.shape)}")
    if weight.ndim != 2 or bias.ndim != 1 or weight.size(0) != bias.size(0):
        raise ValueError(f"weight/bias 形状非法：{tuple(weight.shape)} vs {tuple(bias.shape)}")
    E, d_in = weight.shape
    d = x_flat.size(1)
    if d_in not in (d, 2 * d):
        raise ValueError(f"router weight 输入维 {d_in} 必须为 d={d} 或 2*d={2*d}")
    if delta_flat is not None and delta_flat.shape != x_flat.shape:
        raise ValueError(f"delta_flat 形状必须匹配 x_flat：{tuple(delta_flat.shape)} vs {tuple(x_flat.shape)}")
    if topk < 1 or topk > E:
        raise ValueError(f"topk ({topk}) 必须在 [1, {E}] 范围内")

    if (
        not force_eager
        and topk == 2
        and E <= 32
        and E * d_in <= 8192
        and x_flat.is_cuda
        and weight.is_cuda
        and bias.is_cuda
        and (delta_flat is None or (delta_flat.is_cuda and delta_flat.dtype == torch.bfloat16))
        and x_flat.dtype == torch.bfloat16
        and _device_cap(x_flat.device) >= (8, 0)
    ):
        return _FusedMoERouterTop2NVRTC.apply(x_flat, delta_flat, weight, bias, bool(unnorm_gate))

    return _fused_moe_router_topk_eager(
        x_flat, delta_flat, weight, bias, topk=topk, unnorm_gate=unnorm_gate
    )


# ---------------------------------------------------------------------------
# 7. P1-4 Shared FFN 打包单 GEMM（复用 _FusedSwiGLUPackedNVRTC）+ BF16 权重影子刷新
# ---------------------------------------------------------------------------

class _FusedSharedSwiGLUNVRTC(torch.autograd.Function):
    """Shared FFN 打包单 GEMM（[N, 2*d_s] + _FusedSwiGLUPackedNVRTC），反向独立回写 w_gate/w_up/w_down 梯度。"""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        w_gu_bf16: torch.Tensor | None,
        w_down_bf16: torch.Tensor | None,
    ) -> torch.Tensor:
        N, d_m = x_2d.shape
        d_s = int(w_gate.size(0))
        x_c = x_2d.contiguous()

        if (
            w_gu_bf16 is not None
            and w_gu_bf16.is_cuda
            and w_gu_bf16.dtype == x_c.dtype
            and w_gu_bf16.shape == (2 * d_s, d_m)
        ):
            w_gu = w_gu_bf16
        else:
            w_gu = torch.cat([w_gate.to(dtype=x_c.dtype), w_up.to(dtype=x_c.dtype)], dim=0)

        if (
            w_down_bf16 is not None
            and w_down_bf16.is_cuda
            and w_down_bf16.dtype == x_c.dtype
            and w_down_bf16.shape == (d_m, d_s)
        ):
            w_dn = w_down_bf16
        else:
            w_dn = w_down.to(dtype=x_c.dtype)

        gu = F.linear(x_c, w_gu)  # [N, 2*d_s] 单次 cuBLAS GEMM!

        maj, min_ = _device_cap(x_c.device)
        h = torch.empty((N, d_s), dtype=x_c.dtype, device=x_c.device)
        if N > 0 and d_s > 0:
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_fwd_bf16_kernel" if x_c.dtype == torch.bfloat16 else "fused_swiglu_fwd_f32_kernel"
            work = (N * (d_s >> 3)) if (x_c.dtype == torch.bfloat16 and (d_s & 7) == 0) else (N * d_s)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", gu.data_ptr()),
                    ("u64", 0),
                    ("u64", h.data_ptr()),
                    ("i64", N),
                    ("i32", d_s),
                    ("i32", 1),
                ),
            )

        y = F.linear(h, w_dn)  # [N, d_m]
        ctx.save_for_backward(x_c, gu, h, w_gu, w_dn)
        ctx.meta = (N, d_s, maj, min_, w_gate.dtype, w_up.dtype, w_down.dtype)
        return y

    @staticmethod
    def backward(ctx, dy_2d: torch.Tensor):
        x_c, gu, h, w_gu, w_dn = ctx.saved_tensors
        N, d_s, maj, min_, wg_dt, wu_dt, wd_dt = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dgw = ctx.needs_input_grad[1]
        need_duw = ctx.needs_input_grad[2]
        need_ddw = ctx.needs_input_grad[3]

        dy_c = dy_2d.contiguous() if dy_2d.dtype == x_c.dtype else dy_2d.to(dtype=x_c.dtype).contiguous()

        d_wd = torch.mm(dy_c.t(), h).to(dtype=wd_dt) if need_ddw else None

        if not (need_dx or need_dgw or need_duw):
            return None, None, None, d_wd, None, None

        dh = F.linear(dy_c, w_dn.t())  # [N, d_s]
        dgu = torch.empty_like(gu)
        if N > 0 and d_s > 0:
            mod = _get_module(maj, min_)
            fn_name = "fused_swiglu_bwd_bf16_kernel" if x_c.dtype == torch.bfloat16 else "fused_swiglu_bwd_f32_kernel"
            work = (N * (d_s >> 3)) if (x_c.dtype == torch.bfloat16 and (d_s & 7) == 0) else (N * d_s)
            grid_x = max(1, min((work + 255) // 256, mod["sm_count"] * 16))
            stream_ptr = int(torch.cuda.current_stream(x_c.device).cuda_stream)
            _launch_args(
                mod["fns"][fn_name],
                (grid_x, 1, 1),
                (256, 1, 1),
                stream_ptr,
                (
                    ("u64", gu.data_ptr()),
                    ("u64", 0),
                    ("u64", dh.data_ptr()),
                    ("u64", dgu.data_ptr()),
                    ("u64", 0),
                    ("i64", N),
                    ("i32", d_s),
                    ("i32", 1),
                ),
            )

        # 单次 cuBLAS GEMM 消除 dx_s1 + dx_s2，单次 dw_gu 切分写回 w_gate / w_up
        d_x = F.linear(dgu, w_gu.t()) if need_dx else None
        d_wg = None
        d_wu = None
        if need_dgw and need_duw:
            dw_gu = torch.mm(dgu.t(), x_c)  # [2*d_s, d_m]
            d_wg = dw_gu[:d_s].to(dtype=wg_dt)
            d_wu = dw_gu[d_s:].to(dtype=wu_dt)
        elif need_dgw:
            d_wg = torch.mm(dgu[:, :d_s].t(), x_c).to(dtype=wg_dt)
        elif need_duw:
            d_wu = torch.mm(dgu[:, d_s:].t(), x_c).to(dtype=wu_dt)

        return d_x, d_wg, d_wu, d_wd, None, None


def fused_shared_swiglu_nvrtc(
    x_flat: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    w_gu_bf16: torch.Tensor | None = None,
    w_down_bf16: torch.Tensor | None = None,
    force_eager: bool = False,
) -> torch.Tensor:
    """P1-4 Shared FFN 打包单 GEMM（支持任意 [..., d] 输入，反向精准回写 w_gate/w_up/w_down 各自梯度）。"""
    orig_shape = x_flat.shape
    d = orig_shape[-1]
    x_2d = x_flat.reshape(-1, d)

    if (
        not force_eager
        and x_2d.is_cuda
        and w_gate.is_cuda
        and w_up.is_cuda
        and w_down.is_cuda
        and x_2d.dtype in (torch.bfloat16, torch.float32)
        and _device_cap(x_2d.device) >= (8, 0)
    ):
        y_2d = _FusedSharedSwiGLUNVRTC.apply(x_2d, w_gate, w_up, w_down, w_gu_bf16, w_down_bf16)
        return y_2d.reshape(orig_shape)

    # CPU / 通用等价参考路径
    g = F.linear(x_2d, w_gate.to(dtype=x_2d.dtype))
    u = F.linear(x_2d, w_up.to(dtype=x_2d.dtype))
    h = F.silu(g) * u
    y_2d = F.linear(h, w_down.to(dtype=x_2d.dtype))
    return y_2d.reshape(orig_shape)


def _is_cuda_capturing(device: torch.device) -> bool:
    """检查给定 CUDA 设备当前流是否正处于 CUDAGraph 捕获期（CPU 张量短路返回 False，绝不触碰 CUDA Driver）。"""
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


@torch.no_grad()
def _sync_single_moe_bf16_shadows(moe: nn.Module, *, only_if_stale: bool = False) -> bool:
    """原地刷新单个 MoE 模块的 persistent=False BF16 权重影子缓冲（固定地址，100% 兼容 CUDAGraph & --resume）。

    CUDAGraph 捕获安全门禁：若当前流正处于捕获期且所需影子缓冲尚未就绪（缺失或形状/设备/dtype 不匹配），
    直接返回 False 而绝不在图私有 MemPool 内分配/注册新 buffer，避免 `cg_runner.pause()` 释放池后悬空或钉死池显存。
    """
    has_routed = (
        hasattr(moe, "w_gate")
        and hasattr(moe, "w_up")
        and hasattr(moe, "w_down")
        and isinstance(getattr(moe, "w_gate"), torch.Tensor)
        and getattr(moe, "w_gate").ndim == 3
    )
    has_shared = (
        hasattr(moe, "w_s_gate")
        and hasattr(moe, "w_s_up")
        and hasattr(moe, "w_s_down")
        and hasattr(getattr(moe, "w_s_gate"), "weight")
    )
    if not (has_routed or has_shared):
        return False

    tracked: list[torch.Tensor] = []
    required_specs: list[tuple[str, tuple[int, ...], torch.device]] = []
    if has_routed:
        tracked.extend([moe.w_gate, moe.w_up, moe.w_down])
        for src_name, buf_name in (("w_gate", "_w_gate_bf16"), ("w_up", "_w_up_bf16"), ("w_down", "_w_down_bf16")):
            src_t: torch.Tensor = getattr(moe, src_name)
            required_specs.append((buf_name, tuple(src_t.shape), src_t.device))
    if has_shared:
        wg_w: torch.Tensor = moe.w_s_gate.weight
        wu_w: torch.Tensor = moe.w_s_up.weight
        wd_w: torch.Tensor = moe.w_s_down.weight
        tracked.extend([wg_w, wu_w, wd_w])
        d_s, d_m = wg_w.shape
        required_specs.append(("_w_s_gu_bf16", (2 * d_s, d_m), wg_w.device))
        required_specs.append(("_w_s_down_bf16", tuple(wd_w.shape), wd_w.device))

    if not tracked or not tracked[0].is_floating_point():
        return False

    all_ready = True
    for buf_name, req_shape, req_dev in required_specs:
        buf = getattr(moe, buf_name, None)
        if not (
            isinstance(buf, torch.Tensor)
            and buf.shape == req_shape
            and buf.device == req_dev
            and buf.dtype == torch.bfloat16
        ):
            all_ready = False
            break

    cur_ver = tuple((t._version, str(t.device)) for t in tracked)
    if only_if_stale and all_ready and getattr(moe, "_moe_bf16_shadow_ver", None) == cur_ver:
        return True

    if not all_ready and _is_cuda_capturing(tracked[0].device):
        # 严禁在 CUDAGraph 捕获期内向图私有 MemPool 分配并注册持久绑定到模块的缓冲
        return False

    def _ensure_buf(name: str, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        buf = getattr(moe, name, None)
        if not isinstance(buf, torch.Tensor) or buf.shape != shape or buf.device != device or buf.dtype != torch.bfloat16:
            buf = torch.empty(shape, dtype=torch.bfloat16, device=device)
            moe.register_buffer(name, buf, persistent=False)
        return buf

    if has_routed:
        for src_name, buf_name in (("w_gate", "_w_gate_bf16"), ("w_up", "_w_up_bf16"), ("w_down", "_w_down_bf16")):
            src: torch.Tensor = getattr(moe, src_name)
            dst = _ensure_buf(buf_name, tuple(src.shape), src.device)
            dst.copy_(src)

    if has_shared:
        wg_w = moe.w_s_gate.weight
        wu_w = moe.w_s_up.weight
        wd_w = moe.w_s_down.weight
        d_s, d_m = wg_w.shape
        dst_gu = _ensure_buf("_w_s_gu_bf16", (2 * d_s, d_m), wg_w.device)
        dst_gu[:d_s].copy_(wg_w)
        dst_gu[d_s:].copy_(wu_w)
        dst_dn = _ensure_buf("_w_s_down_bf16", tuple(wd_w.shape), wd_w.device)
        dst_dn.copy_(wd_w)

    moe._moe_bf16_shadow_ver = cur_ver
    return True


@torch.no_grad()
def refresh_moe_bf16_shadows(module: nn.Module) -> int:
    """在 post_step() / load_state_dict() 后原地刷新模块树中所有 MoE 的 persistent=False BF16 权重影子。

    - 所有影子缓冲均以 `persistent=False` 注册，**100% 不改变 checkpoint `state_dict`**（零 `--resume` 风险）；
    - 同形刷新全程原地 `copy_`，固定设备地址，**100% 兼容已捕获的 `torch.cuda.CUDAGraph`**。
    返回已刷新的 MoE 模块数量。
    """
    n_refreshed = 0
    for m in module.modules():
        if _sync_single_moe_bf16_shadows(m, only_if_stale=False):
            n_refreshed += 1
    return n_refreshed


@torch.no_grad()
def ensure_moe_bf16_shadows(moe: nn.Module) -> bool:
    """惰性按需刷新单个 MoE 的 BF16 影子（仅当首次调用或权重 _version/device 变化时执行，供 eager/eval/单测防陈旧）。"""
    return _sync_single_moe_bf16_shadows(moe, only_if_stale=True)
