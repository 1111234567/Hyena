# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ 核心融合算子模块（Wave 1 Core Ops）。

包含三组严格数学等价、零 DtoH 同步、兼容 torch.cuda.CUDAGraph、带纯 PyTorch CPU/非 CUDA
安全回退的前/反向融合算子：
1. `fused_cross_entropy_linear(x, weight, targets, chunk_size=512, ignore_index=-100)`
   - 分块 cuBLAS GEMM 复用单个 `[chunk_size, V]` logits 缓冲 + NVRTC 原地在线 Softmax CE 核
     （FP32 在线 max/sum_exp、计算 loss 并原地覆写 `dLogits = (p - one_hot) * inv_valid`），
     前向阶段即刻完成 `dx` 与 `dW` 累加，消除二次前向 GEMM 与全量 FP32 logits 峰值显存；
   - 全程使用 GPU 标量 `valid_count` / `inv_valid`，零 `.item()` 同步，全 `ignore_index` 时
     安全返回 0 loss 与零梯度。
2. `fused_causal_dwconv_k4_silu(x, weight, bias=None, reset_mask=None)`
   - 严格对齐 `src/loop_omni.py` `KDAAttention._causal_dwconv`（k=4 因果深度卷积 + C3 文档边界
     `reset_mask` 跨文档抽头屏蔽）+ `F.silu` 融合前/反向寄存器滑窗核；
   - 反向核在单次寄存器滑窗中重算 pre-activation `u`、输出 `dx` 并归约确定性分块 `dw`/`db`，
     无需保存中间激活 `u`。
3. `fused_anchor_rmsnorm(x, weight, eps=1e-6, scale=None, shift=None, *, init_scale=1.0)`
   - 严格对齐 `src/loop_omni.py` `AnchorRMSNorm`（有效增益 `init_scale + weight`）与
     `LoopOmniBlock` 可选 AdaLN（`normed * (1 + scale) + shift`）前/反向融合核；
   - 针对 `D in (32, 64, 128, 256)` 走零 SMEM 寄存器常驻 warp-per-row 向量化快路径，任意
     维度走通用零溢出路径，反向使用无原子网格跨步确定性 `dweight` 归约。

工程红线（遵循 nvrtc-cuda-kernel-acceleration 规范）：
- 零第三方依赖（严禁 cupy/triton/pycuda），仅使用标准库 ctypes 加载 nvrtc64_*.dll 与 nvcuda.dll；
- 所有二进制缓冲接口（nvrtcGetCUBIN / nvrtcGetPTX / cuModuleLoadData）严格声明为 ctypes.c_void_p；
- 原生 sm_{major}{minor} .cubin 编译 + 自动 .ptx 回退 + SHA-256 原子磁盘缓存；
- 禁止在 #define 宏体内使用 #pragma unroll；条件寄存器声明用 #if 严格隔离；
- 全部热点核函数 local_spill_bytes == 0，并在当前 PyTorch CUDA stream 上零拷贝发射。
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# CUDA Driver API / NVRTC ctypes 封装（与 kda_nvrtc 同规范、独立自包含）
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
_TLS = threading.local()

_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_MODULE_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲（每次发射前仅原地更新 .value）。"""

    __slots__ = ("u64", "i32", "i64", "f32", "ptrs_arr", "u64_addr", "i32_addr", "i64_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(10)]
        self.i32 = [ctypes.c_int32(0) for _ in range(10)]
        self.i64 = [ctypes.c_int64(0) for _ in range(2)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 16)()
        self.u64_addr = [ctypes.addressof(x) for x in self.u64]
        self.i32_addr = [ctypes.addressof(x) for x in self.i32]
        self.i64_addr = [ctypes.addressof(x) for x in self.i64]
        self.f32_addr = [ctypes.addressof(x) for x in self.f32]


def _get_scratch() -> _LaunchScratch:
    sc = getattr(_TLS, "scratch", None)
    if sc is None:
        sc = _LaunchScratch()
        _TLS.scratch = sc
    return sc


def _find_nvrtc_dll() -> str:
    """定位 nvrtc64_*.dll / libnvrtc.so（优先 PyTorch 内置 CUDA，其次系统 CUDA_PATH）。"""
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


def _init_cuda_and_nvrtc() -> None:
    """惰性加载 NVRTC 与 CUDA Driver API，绑定精确 ctypes 签名（防 c_char_p 截断）。"""
    global _CUDA_INITIALIZED, _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return
    with _INIT_LOCK:
        if _CUDA_INITIALIZED:
            return

        nvrtc_path = _find_nvrtc_dll()
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            nvrtc_dir = str(Path(nvrtc_path).resolve().parent)
            if os.path.isdir(nvrtc_dir):
                os.add_dll_directory(nvrtc_dir)
        nvrtc = ctypes.CDLL(nvrtc_path) if os.name != "nt" else ctypes.WinDLL(nvrtc_path)
        cu = ctypes.CDLL("libcuda.so") if os.name != "nt" else ctypes.WinDLL("nvcuda.dll")

        # NVRTC 签名（二进制缓冲一律 c_void_p）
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

        # CUDA Driver API 签名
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

        maj, min_ = ctypes.c_int(), ctypes.c_int()
        rc = nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))
        if rc != 0:
            raise RuntimeError(f"nvrtcVersion 调用失败：{rc}")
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

        _NVRTC_LIB = nvrtc
        _NVRTC_PATH = nvrtc_path
        _NVRTC_VERSION = (maj.value, min_.value)
        _CU_LIB = cu
        _CU_LAUNCH = cu.cuLaunchKernel
        _CUDA_INITIALIZED = True


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_with_cache(
    tag: str,
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
) -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（失败自动回退 .ptx），带 SHA-256 原子磁盘缓存。"""
    _init_cuda_and_nvrtc()
    nvrtc = _NVRTC_LIB
    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1"

    key_payload = (
        f"tag={tag}|nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"fused_{tag}_{digest}.cubin"
    ptx_path = cdir / f"fused_{tag}_{digest}.ptx"

    if not disable_cache:
        if cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True
        if ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True

    can_cubin = hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts: list[tuple[str, list[str]]] = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        prog_name = f"fused_{tag}.cu".encode("utf-8")
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, prog_name, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram ({tag}) 失败：{rc}")
        try:
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(log_buf, ctypes.c_void_p))
                last_err = (
                    f"{tag}/{kind} 编译失败 ({nvrtc.nvrtcGetErrorString(rc).decode('utf-8', 'replace')}):\n"
                    f"{log_buf.value.decode('utf-8', 'replace')}"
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
            return raw, kind, False
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC 编译 ({tag}) 全部失败：\n{last_err}")


def _load_module(
    tag: str,
    source: str,
    func_names: list[str],
    dtype_code: int,
    sm_major: int,
    sm_minor: int,
    extra_flags: list[str] | None = None,
) -> dict[str, Any]:
    key = (tag, dtype_code, sm_major, sm_minor)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DUSE_BF16={dtype_code}", "--use_fast_math"]
    if extra_flags:
        flags.extend(extra_flags)
    raw_bin, bin_kind, cache_hit = _compile_with_cache(tag, source, sm_major, sm_minor, flags)

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData ({tag}/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in func_names:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction ({tag}/{name}) 失败：{rc}")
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
    }
    _MODULE_CACHE[key] = entry
    return entry


def _ensure_thread_ctx() -> None:
    """确保当前 OS 线程（含 PyTorch Autograd 后台反向线程）已绑定 CUDA Driver 上下文。"""
    if getattr(_TLS, "ctx_bound", False):
        return
    cur = ctypes.c_void_p()
    rc = _CU_LIB.cuCtxGetCurrent(ctypes.byref(cur))
    if rc != 0 or not cur.value:
        rc_set = _CU_LIB.cuCtxSetCurrent(_CU_CONTEXT)
        if rc_set != 0:
            raise RuntimeError(f"cuCtxSetCurrent 失败：{rc_set}")
    _TLS.ctx_bound = True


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
    shared_bytes: int = 0,
) -> None:
    if not getattr(_TLS, "ctx_bound", False):
        _ensure_thread_ctx()
    rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, c_params, None)
    if rc == 201:  # CUDA_ERROR_INVALID_CONTEXT（新线程/上下文切换防御重试）
        _TLS.ctx_bound = False
        _ensure_thread_ctx()
        rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


# ---------------------------------------------------------------------------
# 零头文件 BF16/FP32 公共设备工具片段
# ---------------------------------------------------------------------------

_COMMON_CUDA_HEADER = r"""
typedef unsigned long long uptr_t;

static __device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

static __device__ __forceinline__ unsigned short f32_to_bf16(float x) {
#if __CUDA_ARCH__ >= 800
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
#else
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (unsigned short)((u + bias) >> 16);
#endif
}

static __device__ __forceinline__ unsigned int pack_bf16x2(float f0, float f1) {
#if __CUDA_ARCH__ >= 800
    unsigned int out;
    // PTX cvt.rn.bf16x2.f32 d, a, b: a -> high 16 bits, b -> low 16 bits
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(f1), "f"(f0));
    return out;
#else
    unsigned int lo = (unsigned int)f32_to_bf16(f0);
    unsigned int hi = (unsigned int)f32_to_bf16(f1);
    return lo | (hi << 16);
#endif
}

static __device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

#if USE_BF16
typedef unsigned short scalar_t;
static __device__ __forceinline__ float load_scalar(const scalar_t* p) {
    return bf16_to_f32(*p);
}
static __device__ __forceinline__ void store_scalar(scalar_t* p, float v) {
    *p = f32_to_bf16(v);
}
#else
typedef float scalar_t;
static __device__ __forceinline__ float load_scalar(const scalar_t* p) {
    return *p;
}
static __device__ __forceinline__ void store_scalar(scalar_t* p, float v) {
    *p = v;
}
#endif
"""

# ---------------------------------------------------------------------------
# 1. NVRTC 原地在线 Softmax Cross-Entropy 核源码
# ---------------------------------------------------------------------------

_CE_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ void online_combine(
    float& m1, float& d1, float m2, float d2
) {
    if (d2 == 0.0f) return;
    if (d1 == 0.0f) {
        m1 = m2;
        d1 = d2;
        return;
    }
    if (m2 > m1) {
        d1 = d1 * expf(m1 - m2) + d2;
        m1 = m2;
    } else {
        d1 = d1 + d2 * expf(m2 - m1);
    }
}

static __device__ __forceinline__ void warp_online_reduce(float& m, float& d) {
    float om, od;
    om = __shfl_xor_sync(0xffffffffu, m, 16);
    od = __shfl_xor_sync(0xffffffffu, d, 16);
    online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 8);
    od = __shfl_xor_sync(0xffffffffu, d, 8);
    online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 4);
    od = __shfl_xor_sync(0xffffffffu, d, 4);
    online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 2);
    od = __shfl_xor_sync(0xffffffffu, d, 2);
    online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 1);
    od = __shfl_xor_sync(0xffffffffu, d, 1);
    online_combine(m, d, om, od);
}

extern "C" __global__ __launch_bounds__(256) void ce_online_inplace_kernel(
    scalar_t* __restrict__ logits,
    const long long* __restrict__ targets,
    const float* __restrict__ inv_valid_ptr,
    float* __restrict__ row_losses,
    int M,
    int V,
    long long ignore_index,
    int compute_grad
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    scalar_t* row_ptr = logits + (long long)row * V;
    const long long t = targets[row];

    // 忽略位或越界保护：loss=0，若需反传则原地清零 dLogits
    if (t == ignore_index || t < 0 || t >= (long long)V) {
        if (tid == 0) {
            row_losses[row] = 0.0f;
        }
        if (compute_grad) {
#if USE_BF16
            const bool vec8 = ((V & 7) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
            if (vec8) {
                uint4* p4 = reinterpret_cast<uint4*>(row_ptr);
                const int n4 = V >> 3;
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int i = tid; i < n4; i += 256) {
                    p4[i] = z;
                }
            } else {
                for (int i = tid; i < V; i += 256) {
                    row_ptr[i] = (unsigned short)0u;
                }
            }
#else
            const bool vec4 = ((V & 3) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
            if (vec4) {
                float4* p4 = reinterpret_cast<float4*>(row_ptr);
                const int n4 = V >> 2;
                const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int i = tid; i < n4; i += 256) {
                    p4[i] = z;
                }
            } else {
                for (int i = tid; i < V; i += 256) {
                    row_ptr[i] = 0.0f;
                }
            }
#endif
        }
        return;
    }

    __shared__ float sh_m[8];
    __shared__ float sh_d[8];
    __shared__ float sh_row_max;
    __shared__ float sh_inv_sum;

    // Pass 1：在线扫描本行 max 与 sum_exp（全程 FP32 累加）
    float m_t = -3.402823466e+38f;
    float d_t = 0.0f;

#if USE_BF16
    const bool vec8 = ((V & 7) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec8) {
        const uint4* p4 = reinterpret_cast<const uint4*>(row_ptr);
        const int n4 = V >> 3;
        for (int i = tid; i < n4; i += 256) {
            const uint4 v = p4[i];
            const float x0 = __uint_as_float(v.x << 16);
            const float x1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(v.y << 16);
            const float x3 = __uint_as_float(v.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(v.z << 16);
            const float x5 = __uint_as_float(v.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(v.w << 16);
            const float x7 = __uint_as_float(v.w & 0xFFFF0000u);

            const float m8 = fmaxf(
                fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))
            );
            const float d8 =
                expf(x0 - m8) + expf(x1 - m8) + expf(x2 - m8) + expf(x3 - m8) +
                expf(x4 - m8) + expf(x5 - m8) + expf(x6 - m8) + expf(x7 - m8);
            online_combine(m_t, d_t, m8, d8);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float x = load_scalar(row_ptr + i);
            online_combine(m_t, d_t, x, 1.0f);
        }
    }
#else
    const bool vec4 = ((V & 3) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec4) {
        const float4* p4 = reinterpret_cast<const float4*>(row_ptr);
        const int n4 = V >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 v = p4[i];
            const float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            const float d4 = expf(v.x - m4) + expf(v.y - m4) + expf(v.z - m4) + expf(v.w - m4);
            online_combine(m_t, d_t, m4, d4);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float x = row_ptr[i];
            online_combine(m_t, d_t, x, 1.0f);
        }
    }
#endif

    // Warp 内在线归约
    warp_online_reduce(m_t, d_t);
    if (lane == 0) {
        sh_m[warp] = m_t;
        sh_d[warp] = d_t;
    }
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? sh_m[lane] : -3.402823466e+38f;
        float bd = (lane < 8) ? sh_d[lane] : 0.0f;
        float om, od;
        om = __shfl_xor_sync(0xffffffffu, bm, 4);
        od = __shfl_xor_sync(0xffffffffu, bd, 4);
        online_combine(bm, bd, om, od);
        om = __shfl_xor_sync(0xffffffffu, bm, 2);
        od = __shfl_xor_sync(0xffffffffu, bd, 2);
        online_combine(bm, bd, om, od);
        om = __shfl_xor_sync(0xffffffffu, bm, 1);
        od = __shfl_xor_sync(0xffffffffu, bd, 1);
        online_combine(bm, bd, om, od);
        if (lane == 0) {
            const float z_t = load_scalar(row_ptr + t);
            row_losses[row] = logf(bd) - (z_t - bm);
            sh_row_max = bm;
            sh_inv_sum = 1.0f / bd;
        }
    }
    __syncthreads();

    if (!compute_grad) return;

    // Pass 2：L2 命中重读并原地覆写 dLogits = (p - one_hot(t)) * inv_valid
    const float row_max = sh_row_max;
    const float inv_sum = sh_inv_sum;
    const float scale = inv_valid_ptr[0];
    const int ti = (int)t;

#if USE_BF16
    if (vec8) {
        uint4* p4 = reinterpret_cast<uint4*>(row_ptr);
        const int n4 = V >> 3;
        for (int i = tid; i < n4; i += 256) {
            const int base = i << 3;
            const uint4 v = p4[i];
            const float x0 = __uint_as_float(v.x << 16);
            const float x1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(v.y << 16);
            const float x3 = __uint_as_float(v.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(v.z << 16);
            const float x5 = __uint_as_float(v.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(v.w << 16);
            const float x7 = __uint_as_float(v.w & 0xFFFF0000u);

            const float g0 = (expf(x0 - row_max) * inv_sum - ((base + 0 == ti) ? 1.0f : 0.0f)) * scale;
            const float g1 = (expf(x1 - row_max) * inv_sum - ((base + 1 == ti) ? 1.0f : 0.0f)) * scale;
            const float g2 = (expf(x2 - row_max) * inv_sum - ((base + 2 == ti) ? 1.0f : 0.0f)) * scale;
            const float g3 = (expf(x3 - row_max) * inv_sum - ((base + 3 == ti) ? 1.0f : 0.0f)) * scale;
            const float g4 = (expf(x4 - row_max) * inv_sum - ((base + 4 == ti) ? 1.0f : 0.0f)) * scale;
            const float g5 = (expf(x5 - row_max) * inv_sum - ((base + 5 == ti) ? 1.0f : 0.0f)) * scale;
            const float g6 = (expf(x6 - row_max) * inv_sum - ((base + 6 == ti) ? 1.0f : 0.0f)) * scale;
            const float g7 = (expf(x7 - row_max) * inv_sum - ((base + 7 == ti) ? 1.0f : 0.0f)) * scale;

            uint4 outv;
            outv.x = pack_bf16x2(g0, g1);
            outv.y = pack_bf16x2(g2, g3);
            outv.z = pack_bf16x2(g4, g5);
            outv.w = pack_bf16x2(g6, g7);
            p4[i] = outv;
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float x = load_scalar(row_ptr + i);
            const float p = expf(x - row_max) * inv_sum;
            const float g = (p - ((i == ti) ? 1.0f : 0.0f)) * scale;
            store_scalar(row_ptr + i, g);
        }
    }
#else
    if (vec4) {
        float4* p4 = reinterpret_cast<float4*>(row_ptr);
        const int n4 = V >> 2;
        for (int i = tid; i < n4; i += 256) {
            const int base = i << 2;
            const float4 v = p4[i];
            float4 outv;
            outv.x = (expf(v.x - row_max) * inv_sum - ((base + 0 == ti) ? 1.0f : 0.0f)) * scale;
            outv.y = (expf(v.y - row_max) * inv_sum - ((base + 1 == ti) ? 1.0f : 0.0f)) * scale;
            outv.z = (expf(v.z - row_max) * inv_sum - ((base + 2 == ti) ? 1.0f : 0.0f)) * scale;
            outv.w = (expf(v.w - row_max) * inv_sum - ((base + 3 == ti) ? 1.0f : 0.0f)) * scale;
            p4[i] = outv;
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float x = row_ptr[i];
            const float p = expf(x - row_max) * inv_sum;
            row_ptr[i] = (p - ((i == ti) ? 1.0f : 0.0f)) * scale;
        }
    }
#endif
}
"""

# ---------------------------------------------------------------------------
# 2. NVRTC 融合因果 Depthwise Conv (k=4, C3 reset_mask) + SiLU 前/反向核源码
# ---------------------------------------------------------------------------

_DWCONV_TILE_T = 32
_DWCONV_BD = 64

_DWCONV_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ float silu_fwd_f32(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return u / (1.0f + e);
    } else {
        const float e = expf(u);
        return (u * e) / (1.0f + e);
    }
}

static __device__ __forceinline__ float silu_bwd_f32(float u, float dy) {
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

extern "C" __global__ __launch_bounds__(64) void dwconv_k4_silu_fwd_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ reset_mask,
    scalar_t* __restrict__ out,
    int B,
    int T,
    int D,
    int tiles_per_b,
    int has_bias,
    int has_reset
) {
    const int d = blockIdx.y * 64 + threadIdx.x;
    if (d >= D) return;

    const int bt = blockIdx.x;
    const int b = bt / tiles_per_b;
    const int tile_idx = bt - b * tiles_per_b;
    if (b >= B) return;

    const int t0 = tile_idx * 32;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;

    const float w0 = w[d * 4 + 0];
    const float w1 = w[d * 4 + 1];
    const float w2 = w[d * 4 + 2];
    const float w3 = w[d * 4 + 3];
    const float bv = has_bias ? bias[d] : 0.0f;

    const long long x_b_base = (long long)b * T * D + d;
    const long long r_b_base = (long long)b * T;

    // 预载 3 步左侧 halo 到寄存器（零 SMEM）
    float x_m3 = (t0 >= 3) ? load_scalar(x + x_b_base + (long long)(t0 - 3) * D) : 0.0f;
    float x_m2 = (t0 >= 2) ? load_scalar(x + x_b_base + (long long)(t0 - 2) * D) : 0.0f;
    float x_m1 = (t0 >= 1) ? load_scalar(x + x_b_base + (long long)(t0 - 1) * D) : 0.0f;

    unsigned char r_m2 = (has_reset && t0 >= 2) ? (reset_mask[r_b_base + (t0 - 2)] != 0) : 0;
    unsigned char r_m1 = (has_reset && t0 >= 1) ? (reset_mask[r_b_base + (t0 - 1)] != 0) : 0;

    for (int t = t0; t < t1; ++t) {
        const float x_cur = load_scalar(x + x_b_base + (long long)t * D);
        const unsigned char r_cur = has_reset ? (reset_mask[r_b_base + t] != 0) : 0;

        const bool m1 = (t >= 1) && (r_cur == 0);
        const bool m2 = m1 && (t >= 2) && (r_m1 == 0);
        const bool m3 = m2 && (t >= 3) && (r_m2 == 0);

        float u = w3 * x_cur + bv;
        if (m1) u += w2 * x_m1;
        if (m2) u += w1 * x_m2;
        if (m3) u += w0 * x_m3;

        store_scalar(out + x_b_base + (long long)t * D, silu_fwd_f32(u));

        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
        r_m2 = r_m1;
        r_m1 = r_cur;
    }
}

extern "C" __global__ __launch_bounds__(64) void dwconv_k4_silu_bwd_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ reset_mask,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    float* __restrict__ dw_part,
    int B,
    int T,
    int D,
    int tiles_per_b,
    int has_bias,
    int has_reset,
    int need_dx,
    int need_dw_or_db
) {
    const int d = blockIdx.y * 64 + threadIdx.x;
    if (d >= D) return;

    const int bt = blockIdx.x;
    const int b = bt / tiles_per_b;
    const int tile_idx = bt - b * tiles_per_b;
    if (b >= B) return;

    const int t0 = tile_idx * 32;
    const int t1 = (t0 + 32 < T) ? (t0 + 32) : T;
    // dx[t1 - 1] 受 du[t1], du[t1 + 1], du[t1 + 2] 影响，向前多扫最多 3 步
    const int t_end = (need_dx && (t1 + 3 < T)) ? (t1 + 3) : (need_dx ? T : t1);

    const float w0 = w[d * 4 + 0];
    const float w1 = w[d * 4 + 1];
    const float w2 = w[d * 4 + 2];
    const float w3 = w[d * 4 + 3];
    const float bv = has_bias ? bias[d] : 0.0f;

    const long long x_b_base = (long long)b * T * D + d;
    const long long r_b_base = (long long)b * T;

    float x_m3 = (t0 >= 3) ? load_scalar(x + x_b_base + (long long)(t0 - 3) * D) : 0.0f;
    float x_m2 = (t0 >= 2) ? load_scalar(x + x_b_base + (long long)(t0 - 2) * D) : 0.0f;
    float x_m1 = (t0 >= 1) ? load_scalar(x + x_b_base + (long long)(t0 - 1) * D) : 0.0f;

    unsigned char r_m2 = (has_reset && t0 >= 2) ? (reset_mask[r_b_base + (t0 - 2)] != 0) : 0;
    unsigned char r_m1 = (has_reset && t0 >= 1) ? (reset_mask[r_b_base + (t0 - 1)] != 0) : 0;

    float dx_m3 = 0.0f;
    float dx_m2 = 0.0f;
    float dx_m1 = 0.0f;

    float acc_w0 = 0.0f;
    float acc_w1 = 0.0f;
    float acc_w2 = 0.0f;
    float acc_w3 = 0.0f;
    float acc_b = 0.0f;

    for (int t = t0; t < t_end; ++t) {
        const float x_cur = load_scalar(x + x_b_base + (long long)t * D);
        const float dy_cur = load_scalar(dy + x_b_base + (long long)t * D);
        const unsigned char r_cur = has_reset ? (reset_mask[r_b_base + t] != 0) : 0;

        const bool m1 = (t >= 1) && (r_cur == 0);
        const bool m2 = m1 && (t >= 2) && (r_m1 == 0);
        const bool m3 = m2 && (t >= 3) && (r_m2 == 0);

        float u = w3 * x_cur + bv;
        if (m1) u += w2 * x_m1;
        if (m2) u += w1 * x_m2;
        if (m3) u += w0 * x_m3;

        const float du = silu_bwd_f32(u, dy_cur);

        if (need_dw_or_db && t < t1) {
            acc_w3 += du * x_cur;
            if (m1) acc_w2 += du * x_m1;
            if (m2) acc_w1 += du * x_m2;
            if (m3) acc_w0 += du * x_m3;
            if (has_bias) acc_b += du;
        }

        if (need_dx) {
            const float dx_new = du * w3;
            if (m1) dx_m1 += du * w2;
            if (m2) dx_m2 += du * w1;
            if (m3) dx_m3 += du * w0;

            const int out_t = t - 3;
            if (out_t >= t0 && out_t < t1) {
                store_scalar(dx + x_b_base + (long long)out_t * D, dx_m3);
            }
            dx_m3 = dx_m2;
            dx_m2 = dx_m1;
            dx_m1 = dx_new;
        }

        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
        r_m2 = r_m1;
        r_m1 = r_cur;
    }

    if (need_dx) {
        const int o3 = t_end - 3;
        const int o2 = t_end - 2;
        const int o1 = t_end - 1;
        if (o3 >= t0 && o3 < t1) {
            store_scalar(dx + x_b_base + (long long)o3 * D, dx_m3);
        }
        if (o2 >= t0 && o2 < t1) {
            store_scalar(dx + x_b_base + (long long)o2 * D, dx_m2);
        }
        if (o1 >= t0 && o1 < t1) {
            store_scalar(dx + x_b_base + (long long)o1 * D, dx_m1);
        }
    }

    if (need_dw_or_db) {
        const int stride_p = has_bias ? 5 : 4;
        float* p_out = dw_part + ((long long)bt * D + d) * stride_p;
        p_out[0] = acc_w0;
        p_out[1] = acc_w1;
        p_out[2] = acc_w2;
        p_out[3] = acc_w3;
        if (has_bias) {
            p_out[4] = acc_b;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dwconv_reduce_part_kernel(
    const float* __restrict__ part,
    float* __restrict__ out,
    int M,
    int K
) {
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= K) return;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        acc += part[(long long)m * K + k];
    }
    out[k] = acc;
}
"""

# ---------------------------------------------------------------------------
# 3. NVRTC 融合 AnchorRMSNorm (+ 可选 AdaLN) 前/反向核源码
# ---------------------------------------------------------------------------

_RMSNORM_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// 专用寄存器常驻快路径：D == 256（50M 主干标准隐维；1 warp / row, 4 warps / block, 0 SMEM）
extern "C" __global__ __launch_bounds__(128) void rmsnorm_fwd_d256_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const scalar_t* __restrict__ shift,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd,
    int N,
    float eps,
    float init_scale,
    int has_scale,
    int has_shift
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    const int col = lane * 8;

    float x0, x1, x2, x3, x4, x5, x6, x7;
#if USE_BF16
    const uint4 xv = reinterpret_cast<const uint4*>(x + base)[lane];
    x0 = __uint_as_float(xv.x << 16);
    x1 = __uint_as_float(xv.x & 0xFFFF0000u);
    x2 = __uint_as_float(xv.y << 16);
    x3 = __uint_as_float(xv.y & 0xFFFF0000u);
    x4 = __uint_as_float(xv.z << 16);
    x5 = __uint_as_float(xv.z & 0xFFFF0000u);
    x6 = __uint_as_float(xv.w << 16);
    x7 = __uint_as_float(xv.w & 0xFFFF0000u);
#else
    const float4 xv0 = reinterpret_cast<const float4*>(x + base)[lane * 2];
    const float4 xv1 = reinterpret_cast<const float4*>(x + base)[lane * 2 + 1];
    x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
    x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;
#endif

    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
             + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 256.0f) + eps);
    if (lane == 0) {
        rstd[row] = r;
    }

    const float4 wv0 = reinterpret_cast<const float4*>(w)[lane * 2];
    const float4 wv1 = reinterpret_cast<const float4*>(w)[lane * 2 + 1];
    float y0 = x0 * r * (init_scale + wv0.x);
    float y1 = x1 * r * (init_scale + wv0.y);
    float y2 = x2 * r * (init_scale + wv0.z);
    float y3 = x3 * r * (init_scale + wv0.w);
    float y4 = x4 * r * (init_scale + wv1.x);
    float y5 = x5 * r * (init_scale + wv1.y);
    float y6 = x6 * r * (init_scale + wv1.z);
    float y7 = x7 * r * (init_scale + wv1.w);

    if (has_scale) {
#if USE_BF16
        const uint4 sv = reinterpret_cast<const uint4*>(scale + base)[lane];
        y0 *= (1.0f + __uint_as_float(sv.x << 16));
        y1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
        y2 *= (1.0f + __uint_as_float(sv.y << 16));
        y3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
        y4 *= (1.0f + __uint_as_float(sv.z << 16));
        y5 *= (1.0f + __uint_as_float(sv.z & 0xFFFF0000u));
        y6 *= (1.0f + __uint_as_float(sv.w << 16));
        y7 *= (1.0f + __uint_as_float(sv.w & 0xFFFF0000u));
#else
        const float4 sv0 = reinterpret_cast<const float4*>(scale + base)[lane * 2];
        const float4 sv1 = reinterpret_cast<const float4*>(scale + base)[lane * 2 + 1];
        y0 *= (1.0f + sv0.x); y1 *= (1.0f + sv0.y); y2 *= (1.0f + sv0.z); y3 *= (1.0f + sv0.w);
        y4 *= (1.0f + sv1.x); y5 *= (1.0f + sv1.y); y6 *= (1.0f + sv1.z); y7 *= (1.0f + sv1.w);
#endif
    }
    if (has_shift) {
#if USE_BF16
        const uint4 bv = reinterpret_cast<const uint4*>(shift + base)[lane];
        y0 += __uint_as_float(bv.x << 16);
        y1 += __uint_as_float(bv.x & 0xFFFF0000u);
        y2 += __uint_as_float(bv.y << 16);
        y3 += __uint_as_float(bv.y & 0xFFFF0000u);
        y4 += __uint_as_float(bv.z << 16);
        y5 += __uint_as_float(bv.z & 0xFFFF0000u);
        y6 += __uint_as_float(bv.w << 16);
        y7 += __uint_as_float(bv.w & 0xFFFF0000u);
#else
        const float4 bv0 = reinterpret_cast<const float4*>(shift + base)[lane * 2];
        const float4 bv1 = reinterpret_cast<const float4*>(shift + base)[lane * 2 + 1];
        y0 += bv0.x; y1 += bv0.y; y2 += bv0.z; y3 += bv0.w;
        y4 += bv1.x; y5 += bv1.y; y6 += bv1.z; y7 += bv1.w;
#endif
    }
    (void)col;

#if USE_BF16
    uint4 ov;
    ov.x = pack_bf16x2(y0, y1);
    ov.y = pack_bf16x2(y2, y3);
    ov.z = pack_bf16x2(y4, y5);
    ov.w = pack_bf16x2(y6, y7);
    reinterpret_cast<uint4*>(out + base)[lane] = ov;
#else
    reinterpret_cast<float4*>(out + base)[lane * 2] = make_float4(y0, y1, y2, y3);
    reinterpret_cast<float4*>(out + base)[lane * 2 + 1] = make_float4(y4, y5, y6, y7);
#endif
}

// 通用前向核：1 warp / row (D <= 256) 或 1 block (256 threads) / row (任意 D)
extern "C" __global__ __launch_bounds__(128) void rmsnorm_fwd_warp_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const scalar_t* __restrict__ shift,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd,
    int N,
    int D,
    float eps,
    float init_scale,
    int has_scale,
    int has_shift
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const scalar_t* x_row = x + (long long)row * D;
    scalar_t* o_row = out + (long long)row * D;
    const scalar_t* s_row = has_scale ? (scale + (long long)row * D) : nullptr;
    const scalar_t* b_row = has_shift ? (shift + (long long)row * D) : nullptr;

    float sq = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(x_row + i);
        sq += xv * xv;
    }
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq / (float)D + eps);
    if (lane == 0) {
        rstd[row] = r;
    }

    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(x_row + i);
        float y = xv * r * (init_scale + w[i]);
        if (has_scale) y *= (1.0f + load_scalar(s_row + i));
        if (has_shift) y += load_scalar(b_row + i);
        store_scalar(o_row + i, y);
    }
}

extern "C" __global__ __launch_bounds__(256) void rmsnorm_fwd_block_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const scalar_t* __restrict__ shift,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd,
    int N,
    int D,
    float eps,
    float init_scale,
    int has_scale,
    int has_shift
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const scalar_t* x_row = x + (long long)row * D;
    scalar_t* o_row = out + (long long)row * D;
    const scalar_t* s_row = has_scale ? (scale + (long long)row * D) : nullptr;
    const scalar_t* b_row = has_shift ? (shift + (long long)row * D) : nullptr;

    __shared__ float sh_sum[8];
    __shared__ float sh_r;

    float sq = 0.0f;
#if USE_BF16
    const bool vec8 = ((D & 7) == 0) && ((((uptr_t)x_row) & 15u) == 0u);
    if (vec8) {
        const uint4* xp = reinterpret_cast<const uint4*>(x_row);
        const int n4 = D >> 3;
        for (int i = tid; i < n4; i += 256) {
            const uint4 v = xp[i];
            const float x0 = __uint_as_float(v.x << 16);
            const float x1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float x2 = __uint_as_float(v.y << 16);
            const float x3 = __uint_as_float(v.y & 0xFFFF0000u);
            const float x4 = __uint_as_float(v.z << 16);
            const float x5 = __uint_as_float(v.z & 0xFFFF0000u);
            const float x6 = __uint_as_float(v.w << 16);
            const float x7 = __uint_as_float(v.w & 0xFFFF0000u);
            sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            const float xv = load_scalar(x_row + i);
            sq += xv * xv;
        }
    }
#else
    for (int i = tid; i < D; i += 256) {
        const float xv = x_row[i];
        sq += xv * xv;
    }
#endif

    sq = warp_sum_f32(sq);
    if (lane == 0) sh_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sh_sum[lane] : 0.0f;
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) {
            const float r = rsqrtf(tot / (float)D + eps);
            sh_r = r;
            rstd[row] = r;
        }
    }
    __syncthreads();
    const float r = sh_r;

    for (int i = tid; i < D; i += 256) {
        const float xv = load_scalar(x_row + i);
        float y = xv * r * (init_scale + w[i]);
        if (has_scale) y *= (1.0f + load_scalar(s_row + i));
        if (has_shift) y += load_scalar(b_row + i);
        store_scalar(o_row + i, y);
    }
}

// 反向核 1：D <= 256 网格跨步确定性归约（每线程 1 通道，w 与 dw_acc 全程常驻寄存器，0B spill）
extern "C" __global__ __launch_bounds__(256) void rmsnorm_bwd_small_d_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    float* __restrict__ dw_part,
    scalar_t* __restrict__ dscale,
    int N,
    int D,
    float init_scale,
    int has_scale,
    int need_dx,
    int need_dw,
    int need_dscale
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const bool active = (tid < D);

    const float gw = active ? (init_scale + w[tid]) : 0.0f;
    float dw_acc = 0.0f;
    const float inv_D = 1.0f / (float)D;

    __shared__ float sh_dot[8];
    __shared__ float sh_mean;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long off = (long long)row * D + tid;
        const float r = rstd[row];
        const float xv = active ? load_scalar(x + off) : 0.0f;
        const float dyv = active ? load_scalar(dy + off) : 0.0f;
        const float x_hat = xv * r;

        float m = dyv;
        if (has_scale) {
            const float sv = active ? load_scalar(scale + off) : 0.0f;
            if (need_dscale && active) {
                store_scalar(dscale + off, dyv * x_hat * gw);
            }
            m = dyv * (1.0f + sv);
        }

        if (need_dw && active) {
            dw_acc += m * x_hat;
        }

        if (need_dx) {
            const float v = m * gw;
            float dsum = warp_sum_f32(active ? (v * x_hat) : 0.0f);
            float mean_dot;
            if (n_warps == 1) {
                mean_dot = dsum * inv_D;
            } else {
                if (lane == 0) sh_dot[warp] = dsum;
                __syncthreads();
                if (warp == 0) {
                    float tot = (lane < n_warps) ? sh_dot[lane] : 0.0f;
                    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
                    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
                    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
                    if (lane == 0) sh_mean = tot * inv_D;
                }
                __syncthreads();
                mean_dot = sh_mean;
            }
            if (active) {
                store_scalar(dx + off, r * (v - x_hat * mean_dot));
            }
        }
    }

    if (need_dw && active) {
        dw_part[(long long)blockIdx.x * D + tid] = dw_acc;
    }
}

// 反向核 2：任意大维度 D > 256 网格跨步确定性归约（0B spill，dw_part 按 blockIdx.x 私有累加零原子）
extern "C" __global__ __launch_bounds__(256) void rmsnorm_bwd_large_d_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    float* __restrict__ dw_part,
    scalar_t* __restrict__ dscale,
    int N,
    int D,
    float init_scale,
    int has_scale,
    int need_dx,
    int need_dw,
    int need_dscale
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_D = 1.0f / (float)D;

    float* dw_blk = need_dw ? (dw_part + (long long)blockIdx.x * D) : nullptr;
    if (need_dw) {
        for (int i = tid; i < D; i += 256) {
            dw_blk[i] = 0.0f;
        }
    }

    __shared__ float sh_dot[8];
    __shared__ float sh_mean;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long base = (long long)row * D;
        const float r = rstd[row];

        // Pass 1：求 mean_j(v_j * x_hat_j)，同时完成 dscale 与 dw_blk 私有累加
        float dsum = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float xv = load_scalar(x + base + i);
            const float dyv = load_scalar(dy + base + i);
            const float x_hat = xv * r;
            const float gw = init_scale + w[i];

            float m = dyv;
            if (has_scale) {
                const float sv = load_scalar(scale + base + i);
                if (need_dscale) {
                    store_scalar(dscale + base + i, dyv * x_hat * gw);
                }
                m = dyv * (1.0f + sv);
            }
            if (need_dw) {
                dw_blk[i] += m * x_hat;
            }
            if (need_dx) {
                dsum += (m * gw) * x_hat;
            }
        }

        if (need_dx) {
            dsum = warp_sum_f32(dsum);
            if (lane == 0) sh_dot[warp] = dsum;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? sh_dot[lane] : 0.0f;
                tot += __shfl_xor_sync(0xffffffffu, tot, 4);
                tot += __shfl_xor_sync(0xffffffffu, tot, 2);
                tot += __shfl_xor_sync(0xffffffffu, tot, 1);
                if (lane == 0) sh_mean = tot * inv_D;
            }
            __syncthreads();
            const float mean_dot = sh_mean;

            // Pass 2：写 dx（L1/L2 命中）
            for (int i = tid; i < D; i += 256) {
                const float xv = load_scalar(x + base + i);
                const float dyv = load_scalar(dy + base + i);
                const float x_hat = xv * r;
                const float gw = init_scale + w[i];
                float m = dyv;
                if (has_scale) {
                    m = dyv * (1.0f + load_scalar(scale + base + i));
                }
                store_scalar(dx + base + i, r * (m * gw - x_hat * mean_dot));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void rmsnorm_reduce_part_kernel(
    const float* __restrict__ part,
    float* __restrict__ out,
    int M,
    int K
) {
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= K) return;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        acc += part[(long long)m * K + k];
    }
    out[k] = acc;
}
"""


# ---------------------------------------------------------------------------
# 模块加载与核指标查询接口
# ---------------------------------------------------------------------------

def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float32:
        return 0
    raise ValueError(f"NVRTC 融合核仅支持 bfloat16 / float32，得到 {dtype}")


def _get_ce_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "ce_online",
        _CE_CUDA_SOURCE,
        ["ce_online_inplace_kernel"],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_dwconv_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "dwconv_k4_silu",
        _DWCONV_CUDA_SOURCE,
        ["dwconv_k4_silu_fwd_kernel", "dwconv_k4_silu_bwd_kernel", "dwconv_reduce_part_kernel"],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_rmsnorm_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "anchor_rmsnorm",
        _RMSNORM_CUDA_SOURCE,
        [
            "rmsnorm_fwd_d256_kernel",
            "rmsnorm_fwd_warp_kernel",
            "rmsnorm_fwd_block_kernel",
            "rmsnorm_bwd_small_d_kernel",
            "rmsnorm_bwd_large_d_kernel",
            "rmsnorm_reduce_part_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def get_fused_ops_kernel_info(dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """加载并返回全部核心融合 NVRTC 核的寄存器、共享内存、本地溢出与缓存状态。"""
    if not torch.cuda.is_available():
        return {"available": False}
    dev = torch.device("cuda", torch.cuda.current_device())
    maj, min_ = _device_cap(dev)
    ce_m = _get_ce_module(dtype, dev)
    dw_m = _get_dwconv_module(dtype, dev)
    rn_m = _get_rmsnorm_module(dtype, dev)
    kernels: dict[str, dict[str, Any]] = {}
    for mod in (ce_m, dw_m, rn_m):
        for kname, km in mod["meta"].items():
            kernels[kname] = {
                **km,
                "bin_kind": mod["bin_kind"],
                "cache_hit": mod["cache_hit"],
            }
    return {
        "available": True,
        "dtype": str(dtype),
        "sm": f"sm_{maj}{min_}",
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "kernels": kernels,
        "max_local_spill_bytes": max(k["local_spill_bytes"] for k in kernels.values()),
    }


# ---------------------------------------------------------------------------
# 1. fused_cross_entropy_linear（纯 PyTorch 回退 + NVRTC 原地在线 Softmax）
# ---------------------------------------------------------------------------

def _cross_entropy_linear_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
) -> torch.Tensor:
    """纯 PyTorch 分块 Linear+CE 参考实现（0 DtoH、支持任意 ignore_index 与全忽略零损失）。"""
    D = x.shape[-1]
    x_2d = x.reshape(-1, D)
    t_1d = targets.reshape(-1).to(dtype=torch.long)
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    N = x_2d.shape[0]
    if N == 0:
        return (x_2d.sum() * 0.0 + weight.sum() * 0.0).to(dtype=acc_dtype)

    valid_mask = t_1d != int(ignore_index)
    valid_count = valid_mask.sum()
    zero = torch.zeros((), dtype=acc_dtype, device=x.device)
    inv_valid = torch.where(
        valid_count > 0,
        1.0 / valid_count.clamp_min(1).to(dtype=acc_dtype),
        zero,
    )

    w_comp = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    total = zero
    cs = max(1, int(chunk_size))
    for start in range(0, N, cs):
        xc = x_2d[start:start + cs]
        tc = t_1d[start:start + cs]
        vc = valid_mask[start:start + cs]
        logits_c = F.linear(xc, w_comp).to(dtype=acc_dtype)
        # 将 ignore_index 临时置 0 避免 cross_entropy 在边界产生 NaN，再乘 valid_mask
        tc_safe = torch.where(vc, tc, torch.zeros_like(tc))
        ce = F.cross_entropy(logits_c, tc_safe, reduction="none")
        total = total + (ce * vc.to(dtype=acc_dtype)).sum()
    return total * inv_valid


class _FusedCrossEntropyLinearNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        V = weight.shape[0]
        x_2d = x.reshape(-1, D).contiguous()
        t_1d = targets.reshape(-1).to(dtype=torch.int64).contiguous()
        N = x_2d.shape[0]
        device = x.device
        dtype = x.dtype

        if N == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            gx = torch.zeros(orig_shape, dtype=dtype, device=device) if need_dx else None
            gw = torch.zeros_like(weight) if need_dw else None
            ctx.save_for_backward(gx, gw)
            ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype)
            return zero

        cs = max(1, min(int(chunk_size), N))
        mod = _get_ce_module(dtype, device)
        ce_fn = mod["funcs"]["ce_online_inplace_kernel"]

        # 纯 GPU 计算有效 token 计数与倒数（零 DtoH 同步，支持 CUDAGraph）
        valid_count = (t_1d != int(ignore_index)).sum()
        zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
        inv_valid = torch.where(
            valid_count > 0,
            1.0 / valid_count.clamp_min(1).to(dtype=torch.float32),
            zero_f32,
        )

        w_comp = weight.contiguous() if weight.dtype == dtype else weight.to(dtype=dtype).contiguous()
        w_comp_t = w_comp.t()

        # 复用单个 [cs, V] 缓冲：前向 logits 与原地覆写的 dLogits 共享同一显存
        logits_buf = torch.empty((cs, V), dtype=dtype, device=device)
        row_losses = torch.empty((cs,), dtype=torch.float32, device=device)
        total_loss = torch.zeros((), dtype=torch.float32, device=device)

        compute_grad = 1 if (need_dx or need_dw) else 0
        grad_x = torch.empty((N, D), dtype=dtype, device=device) if need_dx else None

        same_w_dtype = (weight.dtype == dtype)
        single_chunk = (N <= cs)
        if need_dw:
            if same_w_dtype:
                grad_weight = torch.empty((V, D), dtype=weight.dtype, device=device)
                dw_tmp = None
            elif single_chunk:
                grad_weight = None
                dw_tmp = torch.empty((V, D), dtype=dtype, device=device)
            else:
                grad_weight = torch.zeros((V, D), dtype=weight.dtype, device=device)
                dw_tmp = torch.empty((V, D), dtype=dtype, device=device)
        else:
            grad_weight = None
            dw_tmp = None

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        inv_ptr = inv_valid.data_ptr()
        rl_ptr = row_losses.data_ptr()
        sc = _get_scratch()
        u64 = sc.u64
        i32 = sc.i32
        i64 = sc.i64
        pa = sc.ptrs_arr
        u64[2].value = inv_ptr
        u64[3].value = rl_ptr
        i32[1].value = V
        i64[0].value = int(ignore_index)
        i32[2].value = compute_grad
        pa[0] = sc.u64_addr[0]
        pa[1] = sc.u64_addr[1]
        pa[2] = sc.u64_addr[2]
        pa[3] = sc.u64_addr[3]
        pa[4] = sc.i32_addr[0]
        pa[5] = sc.i32_addr[1]
        pa[6] = sc.i64_addr[0]
        pa[7] = sc.i32_addr[2]

        for chunk_idx, start in enumerate(range(0, N, cs)):
            end = min(N, start + cs)
            m = end - start
            xc = x_2d[start:end]
            tc = t_1d[start:end]
            logits_c = logits_buf[:m]

            # 1) cuBLAS GEMM: logits_c = xc @ w_comp.T
            torch.mm(xc, w_comp_t, out=logits_c)

            # 2) NVRTC 原地在线 Softmax CE：求 row_losses 并原地写 dLogits -> logits_c
            u64[0].value = logits_c.data_ptr()
            u64[1].value = tc.data_ptr()
            i32[0].value = m
            _launch_raw(ce_fn, m, 1, 1, 256, 1, 1, stream_ptr, pa)

            # 3) 确定性标量累加（无 atomicAdd 竞争）
            total_loss.add_(row_losses[:m].sum())

            # 4) 立即消费 L2 热点 dLogits 计算 dx 与累加 dW
            if need_dx:
                torch.mm(logits_c, w_comp, out=grad_x[start:end])
            if need_dw:
                if same_w_dtype:
                    if chunk_idx == 0:
                        torch.mm(logits_c.t(), xc, out=grad_weight)
                    else:
                        grad_weight.addmm_(logits_c.t(), xc)
                elif single_chunk:
                    torch.mm(logits_c.t(), xc, out=dw_tmp)
                    grad_weight = dw_tmp.to(dtype=weight.dtype)
                else:
                    torch.mm(logits_c.t(), xc, out=dw_tmp)
                    grad_weight.add_(dw_tmp)

        loss = total_loss * inv_valid
        ctx.save_for_backward(grad_x, grad_weight)
        ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_x_saved, grad_w_saved = ctx.saved_tensors
        need_dx, need_dw, orig_shape, x_dtype, w_dtype = ctx.flags

        gx = None
        gw = None
        if need_dx and ctx.needs_input_grad[0]:
            gx = (grad_x_saved * grad_out.to(dtype=x_dtype)).view(orig_shape)
        if need_dw and ctx.needs_input_grad[1]:
            gw = grad_w_saved * grad_out.to(dtype=w_dtype)
        return gx, gw, None, None, None, None, None


def fused_cross_entropy_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """分块 cuBLAS + NVRTC 原地在线 Softmax 线性交叉熵损失（reduction='mean'）。

    参数：
        x:            [..., D] 隐状态（推荐 BF16/FP32）
        weight:       [V, D] LM Head 权重（FP32 或与 x 同精度）
        targets:      [...] 目标 token 索引（int64）
        chunk_size:   位置维分块大小（默认 512，峰值显存压至 ~225 MiB @ V=65536）
        ignore_index: 忽略目标 ID（默认 -100；若全批均被忽略安全返回 0.0 与零梯度）
        force_eager:  强制走纯 PyTorch 参考实现（对照/调试用）
    返回：
        FP32 标量交叉熵均值损失。
    """
    if weight.ndim != 2:
        raise ValueError(f"weight 必须为 2D [V, D]，得到 {tuple(weight.shape)}")
    if x.ndim < 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"x 末维 {x.shape[-1]} 与 weight 列数 {weight.shape[1]} 不匹配")
    if targets.numel() != x.numel() // x.shape[-1]:
        raise ValueError(
            f"targets 元素数 {targets.numel()} 与 x 位置数 {x.numel() // x.shape[-1]} 不匹配"
        )
    if int(chunk_size) < 1:
        raise ValueError(f"chunk_size 必须 >= 1，得到 {chunk_size}")

    if (
        not force_eager
        and x.is_cuda
        and weight.is_cuda
        and targets.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype in (torch.bfloat16, torch.float32)
    ):
        grad_enabled = torch.is_grad_enabled()
        need_dx = bool(grad_enabled and x.requires_grad)
        need_dw = bool(grad_enabled and weight.requires_grad)
        return _FusedCrossEntropyLinearNVRTC.apply(
            x, weight, targets, int(chunk_size), int(ignore_index), need_dx, need_dw
        )

    return _cross_entropy_linear_eager(
        x, weight, targets, chunk_size=int(chunk_size), ignore_index=int(ignore_index)
    )


# ---------------------------------------------------------------------------
# 2. fused_causal_dwconv_k4_silu（纯 PyTorch 回退 + NVRTC 寄存器滑窗融合核）
# ---------------------------------------------------------------------------

def _causal_dwconv_k4_silu_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """精确对齐 src/loop_omni.py KDAAttention._causal_dwconv(k=4, C3) + F.silu。"""
    _, T, D = x.shape
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight  # [D, 4]
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(dtype=acc_dtype)
    wf = w2d.to(dtype=acc_dtype)
    if T == 0:
        return torch.empty_like(x)

    if reset_mask is None:
        xp = F.pad(xf.transpose(1, 2), (3, 0))
        y = F.conv1d(
            xp,
            wf.unsqueeze(1),
            bias=(bias.to(dtype=acc_dtype) if bias is not None else None),
            groups=D,
        ).transpose(1, 2)
        return F.silu(y).to(dtype=x.dtype)

    r = reset_mask.to(dtype=torch.bool)
    y = xf * wf[:, 3].view(1, 1, D)
    if T > 1:
        k1 = ~r[:, 1:]
        t1 = xf[:, :-1] * k1.unsqueeze(-1).to(dtype=acc_dtype) * wf[:, 2].view(1, 1, D)
        y = y + F.pad(t1, (0, 0, 1, 0))
        if T > 2:
            k2 = k1[:, 1:] & (~r[:, 1:-1])
            t2 = xf[:, :-2] * k2.unsqueeze(-1).to(dtype=acc_dtype) * wf[:, 1].view(1, 1, D)
            y = y + F.pad(t2, (0, 0, 2, 0))
            if T > 3:
                k3 = k2[:, 1:] & (~r[:, 1:-2])
                t3 = xf[:, :-3] * k3.unsqueeze(-1).to(dtype=acc_dtype) * wf[:, 0].view(1, 1, D)
                y = y + F.pad(t3, (0, 0, 3, 0))
    if bias is not None:
        y = y + bias.to(dtype=acc_dtype).view(1, 1, D)
    return F.silu(y).to(dtype=x.dtype)


class _FusedCausalDWConvK4SiLUNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        device = x.device
        x_dtype = x.dtype
        w_shape = weight.shape
        w_dtype = weight.dtype
        b_dtype = bias.dtype if bias is not None else None

        x_c = x if x.is_contiguous() else x.contiguous()
        if w_dtype == torch.float32 and weight.is_contiguous():
            w_f = weight
        else:
            w_f = (weight.squeeze(1) if weight.ndim == 3 else weight).to(dtype=torch.float32).contiguous()

        has_bias = 1 if bias is not None else 0
        if has_bias:
            b_f = bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.to(dtype=torch.float32).contiguous()
            b_ptr = b_f.data_ptr()
        else:
            b_f = None
            b_ptr = 0

        # torch.bool 与 uint8 在 CUDA 内存上均为 1B/elem（0 或 1），零拷贝直传指针！
        has_reset = 1 if reset_mask is not None else 0
        if has_reset:
            if reset_mask.dtype in (torch.bool, torch.uint8):
                r_u8 = reset_mask if reset_mask.is_contiguous() else reset_mask.contiguous()
            else:
                r_u8 = reset_mask.to(dtype=torch.uint8).contiguous()
            r_ptr = r_u8.data_ptr()
        else:
            r_u8 = None
            r_ptr = 0

        out = torch.empty_like(x_c)
        if B > 0 and T > 0 and D > 0:
            mod = _get_dwconv_module(x_dtype, device)
            fwd_fn = mod["funcs"]["dwconv_k4_silu_fwd_kernel"]
            tiles_per_b = (T + _DWCONV_TILE_T - 1) // _DWCONV_TILE_T
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = x_c.data_ptr()
            u64[1].value = w_f.data_ptr()
            u64[2].value = b_ptr
            u64[3].value = r_ptr
            u64[4].value = out.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = D
            i32[3].value = tiles_per_b
            i32[4].value = has_bias
            i32[5].value = has_reset
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.u64_addr[2]
            pa[3] = sc.u64_addr[3]
            pa[4] = sc.u64_addr[4]
            pa[5] = sc.i32_addr[0]
            pa[6] = sc.i32_addr[1]
            pa[7] = sc.i32_addr[2]
            pa[8] = sc.i32_addr[3]
            pa[9] = sc.i32_addr[4]
            pa[10] = sc.i32_addr[5]
            _launch_raw(
                fwd_fn,
                B * tiles_per_b, (D + _DWCONV_BD - 1) // _DWCONV_BD, 1,
                _DWCONV_BD, 1, 1,
                stream_ptr, pa,
            )

        ctx.save_for_backward(x_c, w_f, b_f, r_u8)
        ctx.meta = (B, T, D, x_dtype, w_shape, w_dtype, b_dtype, has_bias, has_reset)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_f, b_f, r_u8 = ctx.saved_tensors
        B, T, D, x_dtype, w_shape, w_dtype, b_dtype, has_bias, has_reset = ctx.meta
        device = x_c.device

        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bool(has_bias and ctx.needs_input_grad[2])
        need_dw_or_db = need_dw or need_db

        if B == 0 or T == 0 or D == 0:
            gx = torch.zeros_like(x_c) if need_dx else None
            gw = torch.zeros(w_shape, dtype=w_dtype, device=device) if need_dw else None
            gb = torch.zeros((D,), dtype=b_dtype, device=device) if need_db else None
            return gx, gw, gb, None

        dy_c = grad_out if (grad_out.dtype == x_dtype and grad_out.is_contiguous()) else grad_out.to(dtype=x_dtype).contiguous()
        dx = torch.empty_like(x_c) if need_dx else None
        tiles_per_b = (T + _DWCONV_TILE_T - 1) // _DWCONV_TILE_T
        total_tiles = B * tiles_per_b
        stride_p = 5 if has_bias else 4
        dw_part = (
            torch.empty((total_tiles, D, stride_p), dtype=torch.float32, device=device)
            if need_dw_or_db
            else None
        )

        mod = _get_dwconv_module(x_dtype, device)
        bwd_fn = mod["funcs"]["dwconv_k4_silu_bwd_kernel"]
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = x_c.data_ptr()
        u64[1].value = w_f.data_ptr()
        u64[2].value = b_f.data_ptr() if has_bias else 0
        u64[3].value = r_u8.data_ptr() if has_reset else 0
        u64[4].value = dy_c.data_ptr()
        u64[5].value = dx.data_ptr() if need_dx else 0
        u64[6].value = dw_part.data_ptr() if need_dw_or_db else 0
        i32[0].value = B
        i32[1].value = T
        i32[2].value = D
        i32[3].value = tiles_per_b
        i32[4].value = has_bias
        i32[5].value = has_reset
        i32[6].value = 1 if need_dx else 0
        i32[7].value = 1 if need_dw_or_db else 0
        pa[0] = sc.u64_addr[0]
        pa[1] = sc.u64_addr[1]
        pa[2] = sc.u64_addr[2]
        pa[3] = sc.u64_addr[3]
        pa[4] = sc.u64_addr[4]
        pa[5] = sc.u64_addr[5]
        pa[6] = sc.u64_addr[6]
        pa[7] = sc.i32_addr[0]
        pa[8] = sc.i32_addr[1]
        pa[9] = sc.i32_addr[2]
        pa[10] = sc.i32_addr[3]
        pa[11] = sc.i32_addr[4]
        pa[12] = sc.i32_addr[5]
        pa[13] = sc.i32_addr[6]
        pa[14] = sc.i32_addr[7]
        _launch_raw(
            bwd_fn,
            total_tiles, (D + _DWCONV_BD - 1) // _DWCONV_BD, 1,
            _DWCONV_BD, 1, 1,
            stream_ptr, pa,
        )

        gx = dx
        gw = None
        gb = None
        if need_dw_or_db:
            if total_tiles == 1:
                reduced = dw_part.squeeze(0)
            elif total_tiles <= 256:
                K = D * stride_p
                red_out = (
                    torch.empty(w_shape, dtype=torch.float32, device=device)
                    if (not has_bias and need_dw)
                    else torch.empty((D, stride_p), dtype=torch.float32, device=device)
                )
                u64[0].value = dw_part.data_ptr()
                u64[1].value = red_out.data_ptr()
                i32[0].value = total_tiles
                i32[1].value = K
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.i32_addr[0]
                pa[3] = sc.i32_addr[1]
                _launch_raw(
                    mod["funcs"]["dwconv_reduce_part_kernel"],
                    (K + 255) >> 8, 1, 1,
                    256, 1, 1,
                    stream_ptr, pa,
                )
                if not has_bias and need_dw:
                    gw = red_out if w_dtype == torch.float32 else red_out.to(dtype=w_dtype)
                    return gx, gw, None, None
                reduced = red_out
            else:
                reduced = dw_part.sum(dim=0)
            if need_dw:
                gw_t = reduced if not has_bias else reduced[:, :4]
                if gw_t.shape != w_shape:
                    gw_t = gw_t.reshape(w_shape)
                gw = gw_t if w_dtype == torch.float32 else gw_t.to(dtype=w_dtype)
            if need_db:
                gb_t = reduced[:, 4]
                gb = gb_t if b_dtype == torch.float32 else gb_t.to(dtype=b_dtype)
        return gx, gw, gb, None


def fused_causal_dwconv_k4_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合因果 k=4 Depthwise Conv（支持 C3 文档 reset_mask）+ SiLU 激活。

    参数：
        x:          [B, T, D] 输入序列（BF16 / FP32）
        weight:     [D, 1, 4] 或 [D, 4] 卷积核权重（tap 3 作用于 t，tap 0 作用于 t-3）
        bias:       [D] 可选偏置
        reset_mask: [B, T] 可选文档边界掩码（非零/True 处屏蔽所有跨文档左侧抽头）
        force_eager: 强制使用纯 PyTorch 参考实现
    返回：
        [B, T, D] 与 x 同精度输出张量。
    """
    if x.ndim != 3:
        raise ValueError(f"x 必须为 3D [B, T, D]，得到 {tuple(x.shape)}")
    B, T, D = x.shape
    if weight.ndim == 3:
        if weight.shape != (D, 1, 4):
            raise ValueError(f"3D weight 形状必须为 ({D}, 1, 4)，得到 {tuple(weight.shape)}")
    elif weight.ndim == 2:
        if weight.shape != (D, 4):
            raise ValueError(f"2D weight 形状必须为 ({D}, 4)，得到 {tuple(weight.shape)}")
    else:
        raise ValueError(f"weight 必须为 [D, 1, 4] 或 [D, 4]，得到 {tuple(weight.shape)}")
    if bias is not None and bias.shape != (D,):
        raise ValueError(f"bias 形状必须为 ({D},)，得到 {tuple(bias.shape)}")
    if reset_mask is not None and reset_mask.shape != (B, T):
        raise ValueError(f"reset_mask 形状必须为 ({B}, {T})，得到 {tuple(reset_mask.shape)}")

    if (
        not force_eager
        and x.is_cuda
        and weight.is_cuda
        and (bias is None or bias.is_cuda)
        and (reset_mask is None or reset_mask.is_cuda)
        and x.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedCausalDWConvK4SiLUNVRTC.apply(x, weight, bias, reset_mask)

    return _causal_dwconv_k4_silu_eager(x, weight, bias=bias, reset_mask=reset_mask)


# ---------------------------------------------------------------------------
# 3. fused_anchor_rmsnorm（纯 PyTorch 回退 + NVRTC AnchorRMSNorm(+AdaLN) 核）
# ---------------------------------------------------------------------------

def _reduce_to_shape(grad: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """将全展平梯度按广播规则归约回原始参数/条件张量形状。"""
    if tuple(grad.shape) == target_shape:
        return grad
    g = grad
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    reduce_dims = [i for i, (gs, ts) in enumerate(zip(g.shape, target_shape)) if ts == 1 and gs != 1]
    if reduce_dims:
        g = g.sum(dim=reduce_dims, keepdim=True)
    return g


def _anchor_rmsnorm_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    init_scale: float = 1.0,
) -> torch.Tensor:
    """精确对齐 src/loop_omni.py AnchorRMSNorm + 可选 AdaLN 调制。"""
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(dtype=acc_dtype)
    rms_inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    y = xf * rms_inv * (float(init_scale) + weight.to(dtype=acc_dtype))
    if scale is not None:
        y = y * (1.0 + scale.to(dtype=acc_dtype))
    if shift is not None:
        y = y + shift.to(dtype=acc_dtype)
    return y.to(dtype=x.dtype)


class _FusedAnchorRMSNormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        scale: torch.Tensor | None,
        shift: torch.Tensor | None,
        init_scale: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        N = x.numel() // D
        device = x.device
        x_dtype = x.dtype
        w_dtype = weight.dtype

        x_c = x if x.is_contiguous() else x.contiguous()
        w_f = weight if (w_dtype == torch.float32 and weight.is_contiguous()) else weight.to(dtype=torch.float32).contiguous()

        has_scale = 1 if scale is not None else 0
        if has_scale:
            scale_shape = tuple(scale.shape)
            scale_dtype = scale.dtype
            if scale_shape == orig_shape and scale_dtype == x_dtype and scale.is_contiguous():
                scale_c = scale
            else:
                scale_c = scale.expand(orig_shape).to(dtype=x_dtype).contiguous()
            scale_ptr = scale_c.data_ptr()
        else:
            scale_shape = None
            scale_dtype = None
            scale_c = None
            scale_ptr = 0

        has_shift = 1 if shift is not None else 0
        if has_shift:
            shift_shape = tuple(shift.shape)
            shift_dtype = shift.dtype
            if shift_shape == orig_shape and shift_dtype == x_dtype and shift.is_contiguous():
                shift_c = shift
            else:
                shift_c = shift.expand(orig_shape).to(dtype=x_dtype).contiguous()
            shift_ptr = shift_c.data_ptr()
        else:
            shift_shape = None
            shift_dtype = None
            shift_ptr = 0

        out = torch.empty_like(x_c)
        rstd = torch.empty((N,), dtype=torch.float32, device=device)

        if N > 0 and D > 0:
            mod = _get_rmsnorm_module(x_dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            x_ptr = x_c.data_ptr()
            w_ptr = w_f.data_ptr()
            o_ptr = out.data_ptr()
            r_ptr = rstd.data_ptr()

            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = x_ptr
            u64[1].value = w_ptr
            u64[2].value = scale_ptr
            u64[3].value = shift_ptr
            u64[4].value = o_ptr
            u64[5].value = r_ptr
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.u64_addr[2]
            pa[3] = sc.u64_addr[3]
            pa[4] = sc.u64_addr[4]
            pa[5] = sc.u64_addr[5]

            aligned_16 = (
                (x_ptr & 15) == 0
                and (w_ptr & 15) == 0
                and (o_ptr & 15) == 0
                and (not has_scale or (scale_ptr & 15) == 0)
                and (not has_shift or (shift_ptr & 15) == 0)
            )
            if D == 256 and aligned_16:
                fwd_fn = mod["funcs"]["rmsnorm_fwd_d256_kernel"]
                i32[0].value = N
                f32[0].value = float(eps)
                f32[1].value = float(init_scale)
                i32[1].value = has_scale
                i32[2].value = has_shift
                pa[6] = sc.i32_addr[0]
                pa[7] = sc.f32_addr[0]
                pa[8] = sc.f32_addr[1]
                pa[9] = sc.i32_addr[1]
                pa[10] = sc.i32_addr[2]
                _launch_raw(fwd_fn, (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                i32[0].value = N
                i32[1].value = D
                f32[0].value = float(eps)
                f32[1].value = float(init_scale)
                i32[2].value = has_scale
                i32[3].value = has_shift
                pa[6] = sc.i32_addr[0]
                pa[7] = sc.i32_addr[1]
                pa[8] = sc.f32_addr[0]
                pa[9] = sc.f32_addr[1]
                pa[10] = sc.i32_addr[2]
                pa[11] = sc.i32_addr[3]
                if D <= 256:
                    fwd_fn = mod["funcs"]["rmsnorm_fwd_warp_kernel"]
                    _launch_raw(fwd_fn, (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
                else:
                    fwd_fn = mod["funcs"]["rmsnorm_fwd_block_kernel"]
                    _launch_raw(fwd_fn, N, 1, 1, 256, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(x_c, w_f, scale_c, rstd)
        ctx.meta = (
            orig_shape, N, D, x_dtype, w_dtype, float(init_scale),
            has_scale, scale_shape, scale_dtype,
            has_shift, shift_shape, shift_dtype,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_f, scale_c, rstd = ctx.saved_tensors
        (
            orig_shape, N, D, x_dtype, w_dtype, init_scale,
            has_scale, scale_shape, scale_dtype,
            has_shift, shift_shape, shift_dtype,
        ) = ctx.meta
        device = x_c.device

        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_dscale = bool(has_scale and ctx.needs_input_grad[3])
        need_dshift = bool(has_shift and ctx.needs_input_grad[4])

        if N == 0 or D == 0:
            gx = torch.zeros(orig_shape, dtype=x_dtype, device=device) if need_dx else None
            gw = torch.zeros((D,), dtype=w_dtype, device=device) if need_dw else None
            gs = torch.zeros(scale_shape, dtype=scale_dtype, device=device) if need_dscale else None
            gb = torch.zeros(shift_shape, dtype=shift_dtype, device=device) if need_dshift else None
            return gx, gw, None, gs, gb, None

        dy_c = grad_out if (grad_out.dtype == x_dtype and grad_out.is_contiguous()) else grad_out.to(dtype=x_dtype).contiguous()

        g_shift = None
        if need_dshift:
            if shift_shape == tuple(orig_shape):
                g_shift = grad_out if grad_out.dtype == shift_dtype else grad_out.to(dtype=shift_dtype)
            else:
                g_shift = _reduce_to_shape(grad_out.float(), shift_shape).to(dtype=shift_dtype)

        if not (need_dx or need_dw or need_dscale):
            return None, None, None, None, g_shift, None

        dx = torch.empty_like(x_c) if need_dx else None
        dscale = torch.empty_like(x_c) if need_dscale else None

        n_blocks = min(N, 68)
        dw_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dw else None

        mod = _get_rmsnorm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = x_c.data_ptr()
        u64[1].value = w_f.data_ptr()
        u64[2].value = scale_c.data_ptr() if has_scale else 0
        u64[3].value = rstd.data_ptr()
        u64[4].value = dy_c.data_ptr()
        u64[5].value = dx.data_ptr() if need_dx else 0
        u64[6].value = dw_part.data_ptr() if need_dw else 0
        u64[7].value = dscale.data_ptr() if need_dscale else 0
        i32[0].value = N
        i32[1].value = D
        f32[0].value = init_scale
        i32[2].value = has_scale
        i32[3].value = 1 if need_dx else 0
        i32[4].value = 1 if need_dw else 0
        i32[5].value = 1 if need_dscale else 0
        pa[0] = sc.u64_addr[0]
        pa[1] = sc.u64_addr[1]
        pa[2] = sc.u64_addr[2]
        pa[3] = sc.u64_addr[3]
        pa[4] = sc.u64_addr[4]
        pa[5] = sc.u64_addr[5]
        pa[6] = sc.u64_addr[6]
        pa[7] = sc.u64_addr[7]
        pa[8] = sc.i32_addr[0]
        pa[9] = sc.i32_addr[1]
        pa[10] = sc.f32_addr[0]
        pa[11] = sc.i32_addr[2]
        pa[12] = sc.i32_addr[3]
        pa[13] = sc.i32_addr[4]
        pa[14] = sc.i32_addr[5]

        if D <= 256:
            bwd_fn = mod["funcs"]["rmsnorm_bwd_small_d_kernel"]
            block_x = 32 if D <= 32 else (64 if D <= 64 else (128 if D <= 128 else 256))
            _launch_raw(bwd_fn, n_blocks, 1, 1, block_x, 1, 1, stream_ptr, pa)
        else:
            bwd_fn = mod["funcs"]["rmsnorm_bwd_large_d_kernel"]
            _launch_raw(bwd_fn, n_blocks, 1, 1, 256, 1, 1, stream_ptr, pa)

        gx = dx
        gw = None
        if need_dw:
            if n_blocks == 1:
                gw_f = dw_part.squeeze(0)
            else:
                gw_f = torch.empty((D,), dtype=torch.float32, device=device)
                u64[0].value = dw_part.data_ptr()
                u64[1].value = gw_f.data_ptr()
                i32[0].value = n_blocks
                i32[1].value = D
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.i32_addr[0]
                pa[3] = sc.i32_addr[1]
                _launch_raw(
                    mod["funcs"]["rmsnorm_reduce_part_kernel"],
                    (D + 255) >> 8, 1, 1,
                    256, 1, 1,
                    stream_ptr, pa,
                )
            gw = gw_f if w_dtype == torch.float32 else gw_f.to(dtype=w_dtype)

        g_scale = None
        if need_dscale:
            if scale_shape == tuple(orig_shape):
                g_scale = dscale if scale_dtype == x_dtype else dscale.to(dtype=scale_dtype)
            else:
                g_scale = _reduce_to_shape(dscale.float(), scale_shape).to(dtype=scale_dtype)

        return gx, gw, None, g_scale, g_shift, None


def fused_anchor_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    *,
    init_scale: float = 1.0,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 AnchorRMSNorm + 可选 AdaLN 子层调制（零 DtoH、CUDAGraph 兼容）。

    精确公式（对齐 src/loop_omni.py AnchorRMSNorm & LoopOmniBlock）：
        normed = x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * (init_scale + weight)
        out = normed * (1 + scale) + shift    （scale / shift 可独立为 None）

    参数：
        x:          [..., D] 输入张量（BF16 / FP32）
        weight:     [D] 零初始化锚定偏移权重（通常 FP32）
        eps:        数值稳定项（默认 1e-6）
        scale:      可选 AdaLN 乘法调制（通常与 x 同形，支持广播）
        shift:      可选 AdaLN 加法调制（通常与 x 同形，支持广播）
        init_scale: 锚定基准尺度（默认 1.0；PostNorm 可传 beta_dl）
        force_eager: 强制走纯 PyTorch 参考实现
    返回：
        与 x 同形状、同精度的归一化输出张量。
    """
    if x.ndim < 1:
        raise ValueError(f"x 至少为 1D，得到 {tuple(x.shape)}")
    D = x.shape[-1]
    if weight.shape != (D,):
        raise ValueError(f"weight 形状必须为 ({D},)，得到 {tuple(weight.shape)}")

    if (
        not force_eager
        and x.is_cuda
        and weight.is_cuda
        and (scale is None or scale.is_cuda)
        and (shift is None or shift.is_cuda)
        and x.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedAnchorRMSNormNVRTC.apply(
            x, weight, float(eps), scale, shift, float(init_scale)
        )

    return _anchor_rmsnorm_eager(
        x, weight, eps=float(eps), scale=scale, shift=shift, init_scale=float(init_scale)
    )


__all__ = [
    "fused_cross_entropy_linear",
    "fused_causal_dwconv_k4_silu",
    "fused_anchor_rmsnorm",
    "get_fused_ops_kernel_info",
]
