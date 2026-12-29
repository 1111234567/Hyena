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
_SM_COUNT_CACHE: dict[int, int] = {}
_L2_SIZE_CACHE: dict[int, int] = {}
_MODULE_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲（每次发射前仅原地更新 .value）。"""

    __slots__ = ("u64", "i32", "i64", "f32", "ptrs_arr", "u64_addr", "i32_addr", "i64_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(16)]
        self.i32 = [ctypes.c_int32(0) for _ in range(12)]
        self.i64 = [ctypes.c_int64(0) for _ in range(4)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(8)]
        self.ptrs_arr = (ctypes.c_void_p * 24)()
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


def _init_nvrtc_only() -> None:
    """纯 CPU 加载 NVRTC 编译器动态库（绝不调用 cuInit / torch.cuda，供离线 sm_89 编译门禁复用）。"""
    global _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION
    if _NVRTC_LIB is not None:
        return
    with _INIT_LOCK:
        if _NVRTC_LIB is not None:
            return
        nvrtc_path = _find_nvrtc_dll()
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            nvrtc_dir = str(Path(nvrtc_path).resolve().parent)
            if os.path.isdir(nvrtc_dir):
                os.add_dll_directory(nvrtc_dir)
        nvrtc = ctypes.CDLL(nvrtc_path) if os.name != "nt" else ctypes.WinDLL(nvrtc_path)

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

        maj, min_ = ctypes.c_int(), ctypes.c_int()
        rc = nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))
        if rc != 0:
            raise RuntimeError(f"nvrtcVersion 调用失败：{rc}")

        _NVRTC_LIB = nvrtc
        _NVRTC_PATH = nvrtc_path
        _NVRTC_VERSION = (maj.value, min_.value)


def _init_cuda_and_nvrtc() -> None:
    """惰性加载 NVRTC 与 CUDA Driver API，绑定精确 ctypes 签名（防 c_char_p 截断）。"""
    global _CUDA_INITIALIZED, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return
    _init_nvrtc_only()
    with _INIT_LOCK:
        if _CUDA_INITIALIZED:
            return

        cu = ctypes.CDLL("libcuda.so") if os.name != "nt" else ctypes.WinDLL("nvcuda.dll")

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
        _CUDA_INITIALIZED = True


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(idx)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cnt = _SM_COUNT_CACHE.get(idx)
    if cnt is None:
        cnt = max(1, int(torch.cuda.get_device_properties(idx).multi_processor_count))
        _SM_COUNT_CACHE[idx] = cnt
    return cnt


def _device_l2_bytes(device: torch.device | int | None) -> int:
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
    *,
    offline: bool = False,
) -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（失败自动回退 .ptx），带 SHA-256 原子磁盘缓存。"""
    if offline:
        _init_nvrtc_only()
    else:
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
    if rc == 201:
        # PyTorch C++ autograd worker 线程首次触发 backward 内核加载时，驱动上下文可能尚未绑定至当前线程
        _ = torch.zeros(1, device=torch.device("cuda", torch.cuda.current_device()))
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
    __shared__ float sh_lse;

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
            const float lse = bm + logf(bd);
            row_losses[row] = lse - z_t;
            sh_lse = lse;
        }
    }
    __syncthreads();

    if (!compute_grad) return;

    // Pass 2：L2 命中重读并原地覆写 dLogits = (exp(x - lse) - one_hot(t)) * scale
    const float lse = sh_lse;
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

            const float g0 = (expf(x0 - lse) - ((base + 0 == ti) ? 1.0f : 0.0f)) * scale;
            const float g1 = (expf(x1 - lse) - ((base + 1 == ti) ? 1.0f : 0.0f)) * scale;
            const float g2 = (expf(x2 - lse) - ((base + 2 == ti) ? 1.0f : 0.0f)) * scale;
            const float g3 = (expf(x3 - lse) - ((base + 3 == ti) ? 1.0f : 0.0f)) * scale;
            const float g4 = (expf(x4 - lse) - ((base + 4 == ti) ? 1.0f : 0.0f)) * scale;
            const float g5 = (expf(x5 - lse) - ((base + 5 == ti) ? 1.0f : 0.0f)) * scale;
            const float g6 = (expf(x6 - lse) - ((base + 6 == ti) ? 1.0f : 0.0f)) * scale;
            const float g7 = (expf(x7 - lse) - ((base + 7 == ti) ? 1.0f : 0.0f)) * scale;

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
            const float g = (expf(x - lse) - ((i == ti) ? 1.0f : 0.0f)) * scale;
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
            outv.x = (expf(v.x - lse) - ((base + 0 == ti) ? 1.0f : 0.0f)) * scale;
            outv.y = (expf(v.y - lse) - ((base + 1 == ti) ? 1.0f : 0.0f)) * scale;
            outv.z = (expf(v.z - lse) - ((base + 2 == ti) ? 1.0f : 0.0f)) * scale;
            outv.w = (expf(v.w - lse) - ((base + 3 == ti) ? 1.0f : 0.0f)) * scale;
            p4[i] = outv;
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const float x = row_ptr[i];
            row_ptr[i] = (expf(x - lse) - ((i == ti) ? 1.0f : 0.0f)) * scale;
        }
    }
#endif
}
"""

_CE_VOCAB_TILE_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ void vt_online_combine(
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

static __device__ __forceinline__ void vt_warp_online_reduce(float& m, float& d) {
    float om, od;
    om = __shfl_xor_sync(0xffffffffu, m, 16);
    od = __shfl_xor_sync(0xffffffffu, d, 16);
    vt_online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 8);
    od = __shfl_xor_sync(0xffffffffu, d, 8);
    vt_online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 4);
    od = __shfl_xor_sync(0xffffffffu, d, 4);
    vt_online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 2);
    od = __shfl_xor_sync(0xffffffffu, d, 2);
    vt_online_combine(m, d, om, od);
    om = __shfl_xor_sync(0xffffffffu, m, 1);
    od = __shfl_xor_sync(0xffffffffu, d, 1);
    vt_online_combine(m, d, om, od);
}

// Vocab-Tiled Pass 1：1 warp/row, 4 warps/block (128 threads), 0 SMEM, L2 常驻在线 LSE
extern "C" __global__ __launch_bounds__(128) void ce_vocab_lse_kernel(
    const scalar_t* __restrict__ logits_tile,
    const long long* __restrict__ targets,
    float* __restrict__ row_m,
    float* __restrict__ row_d,
    float* __restrict__ row_zt,
    float* __restrict__ row_lse,
    float* __restrict__ row_losses,
    int N,
    int V,
    int v0,
    int vl,
    long long ignore_index,
    int is_first_tile,
    int is_last_tile
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long t = targets[row];
    if (t == ignore_index || t < 0 || t >= (long long)V) {
        if (is_last_tile && lane == 0) {
            row_lse[row] = 0.0f;
            row_losses[row] = 0.0f;
        }
        return;
    }

    const scalar_t* row_ptr = logits_tile + (long long)row * vl;
    float zt_local = 0.0f;
    const bool hit_t = (t >= (long long)v0 && t < (long long)(v0 + vl));
    if (lane == 0 && hit_t) {
        zt_local = load_scalar(row_ptr + (int)(t - (long long)v0));
        row_zt[row] = zt_local;
    }

    float m_t = -3.402823466e+38f;
    float d_t = 0.0f;

#if USE_BF16
    const bool vec8 = ((vl & 7) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec8) {
        const uint4* p4 = reinterpret_cast<const uint4*>(row_ptr);
        const int n4 = vl >> 3;
        for (int i = lane; i < n4; i += 32) {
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
            vt_online_combine(m_t, d_t, m8, d8);
        }
    } else {
        for (int i = lane; i < vl; i += 32) {
            vt_online_combine(m_t, d_t, load_scalar(row_ptr + i), 1.0f);
        }
    }
#else
    const bool vec4 = ((vl & 3) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec4) {
        const float4* p4 = reinterpret_cast<const float4*>(row_ptr);
        const int n4 = vl >> 2;
        for (int i = lane; i < n4; i += 32) {
            const float4 v = p4[i];
            const float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            const float d4 = expf(v.x - m4) + expf(v.y - m4) + expf(v.z - m4) + expf(v.w - m4);
            vt_online_combine(m_t, d_t, m4, d4);
        }
    } else {
        for (int i = lane; i < vl; i += 32) {
            vt_online_combine(m_t, d_t, row_ptr[i], 1.0f);
        }
    }
#endif

    vt_warp_online_reduce(m_t, d_t);
    if (lane == 0) {
        if (!is_first_tile) {
            vt_online_combine(m_t, d_t, row_m[row], row_d[row]);
        }
        if (is_last_tile) {
            const float lse = m_t + logf(d_t);
            row_lse[row] = lse;
            const float zt = hit_t ? zt_local : row_zt[row];
            row_losses[row] = lse - zt;
        } else {
            row_m[row] = m_t;
            row_d[row] = d_t;
        }
    }
}

// Vocab-Tiled Pass 2：单遍原地覆写 dLogits_tile = (exp(x - lse) - one_hot) * scale（L2 常驻 0 SMEM）
extern "C" __global__ __launch_bounds__(128) void ce_vocab_bwd_inplace_kernel(
    scalar_t* __restrict__ logits_tile,
    const long long* __restrict__ targets,
    const float* __restrict__ row_lse,
    const float* __restrict__ inv_valid_ptr,
    int N,
    int V,
    int v0,
    int vl,
    long long ignore_index
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    scalar_t* row_ptr = logits_tile + (long long)row * vl;
    const long long t = targets[row];

    if (t == ignore_index || t < 0 || t >= (long long)V) {
#if USE_BF16
        const bool vec8 = ((vl & 7) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
        if (vec8) {
            uint4* p4 = reinterpret_cast<uint4*>(row_ptr);
            const int n4 = vl >> 3;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int i = lane; i < n4; i += 32) {
                p4[i] = z;
            }
        } else {
            for (int i = lane; i < vl; i += 32) {
                row_ptr[i] = (unsigned short)0u;
            }
        }
#else
        const bool vec4 = ((vl & 3) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
        if (vec4) {
            float4* p4 = reinterpret_cast<float4*>(row_ptr);
            const int n4 = vl >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = lane; i < n4; i += 32) {
                p4[i] = z;
            }
        } else {
            for (int i = lane; i < vl; i += 32) {
                row_ptr[i] = 0.0f;
            }
        }
#endif
        return;
    }

    const float lse = row_lse[row];
    const float scale = inv_valid_ptr[0];
    const int local_t = (t >= (long long)v0 && t < (long long)(v0 + vl)) ? (int)(t - (long long)v0) : -1;

#if USE_BF16
    const bool vec8 = ((vl & 7) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec8) {
        uint4* p4 = reinterpret_cast<uint4*>(row_ptr);
        const int n4 = vl >> 3;
        for (int i = lane; i < n4; i += 32) {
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

            const float g0 = (expf(x0 - lse) - ((base + 0 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g1 = (expf(x1 - lse) - ((base + 1 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g2 = (expf(x2 - lse) - ((base + 2 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g3 = (expf(x3 - lse) - ((base + 3 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g4 = (expf(x4 - lse) - ((base + 4 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g5 = (expf(x5 - lse) - ((base + 5 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g6 = (expf(x6 - lse) - ((base + 6 == local_t) ? 1.0f : 0.0f)) * scale;
            const float g7 = (expf(x7 - lse) - ((base + 7 == local_t) ? 1.0f : 0.0f)) * scale;

            uint4 outv;
            outv.x = pack_bf16x2(g0, g1);
            outv.y = pack_bf16x2(g2, g3);
            outv.z = pack_bf16x2(g4, g5);
            outv.w = pack_bf16x2(g6, g7);
            p4[i] = outv;
        }
    } else {
        for (int i = lane; i < vl; i += 32) {
            const float x = load_scalar(row_ptr + i);
            const float g = (expf(x - lse) - ((i == local_t) ? 1.0f : 0.0f)) * scale;
            store_scalar(row_ptr + i, g);
        }
    }
#else
    const bool vec4 = ((vl & 3) == 0) && ((((uptr_t)row_ptr) & 15u) == 0u);
    if (vec4) {
        float4* p4 = reinterpret_cast<float4*>(row_ptr);
        const int n4 = vl >> 2;
        for (int i = lane; i < n4; i += 32) {
            const int base = i << 2;
            const float4 v = p4[i];
            float4 outv;
            outv.x = (expf(v.x - lse) - ((base + 0 == local_t) ? 1.0f : 0.0f)) * scale;
            outv.y = (expf(v.y - lse) - ((base + 1 == local_t) ? 1.0f : 0.0f)) * scale;
            outv.z = (expf(v.z - lse) - ((base + 2 == local_t) ? 1.0f : 0.0f)) * scale;
            outv.w = (expf(v.w - lse) - ((base + 3 == local_t) ? 1.0f : 0.0f)) * scale;
            p4[i] = outv;
        }
    } else {
        for (int i = lane; i < vl; i += 32) {
            const float x = row_ptr[i];
            row_ptr[i] = (expf(x - lse) - ((i == local_t) ? 1.0f : 0.0f)) * scale;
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

#if USE_BF16
    const bool vec8_out = vec8
        && ((((uptr_t)w) & 15u) == 0u)
        && ((((uptr_t)o_row) & 15u) == 0u)
        && (!has_scale || ((((uptr_t)s_row) & 15u) == 0u))
        && (!has_shift || ((((uptr_t)b_row) & 15u) == 0u));
    if (vec8_out) {
        const uint4* xp = reinterpret_cast<const uint4*>(x_row);
        uint4* op = reinterpret_cast<uint4*>(o_row);
        const int n4 = D >> 3;
        for (int i = tid; i < n4; i += 256) {
            const uint4 xv = xp[i];
            const float4 w0 = reinterpret_cast<const float4*>(w)[i * 2];
            const float4 w1 = reinterpret_cast<const float4*>(w)[i * 2 + 1];
            float y0 = __uint_as_float(xv.x << 16) * r * (init_scale + w0.x);
            float y1 = __uint_as_float(xv.x & 0xFFFF0000u) * r * (init_scale + w0.y);
            float y2 = __uint_as_float(xv.y << 16) * r * (init_scale + w0.z);
            float y3 = __uint_as_float(xv.y & 0xFFFF0000u) * r * (init_scale + w0.w);
            float y4 = __uint_as_float(xv.z << 16) * r * (init_scale + w1.x);
            float y5 = __uint_as_float(xv.z & 0xFFFF0000u) * r * (init_scale + w1.y);
            float y6 = __uint_as_float(xv.w << 16) * r * (init_scale + w1.z);
            float y7 = __uint_as_float(xv.w & 0xFFFF0000u) * r * (init_scale + w1.w);
            if (has_scale) {
                const uint4 sv = reinterpret_cast<const uint4*>(s_row)[i];
                y0 *= (1.0f + __uint_as_float(sv.x << 16));
                y1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
                y2 *= (1.0f + __uint_as_float(sv.y << 16));
                y3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
                y4 *= (1.0f + __uint_as_float(sv.z << 16));
                y5 *= (1.0f + __uint_as_float(sv.z & 0xFFFF0000u));
                y6 *= (1.0f + __uint_as_float(sv.w << 16));
                y7 *= (1.0f + __uint_as_float(sv.w & 0xFFFF0000u));
            }
            if (has_shift) {
                const uint4 bv = reinterpret_cast<const uint4*>(b_row)[i];
                y0 += __uint_as_float(bv.x << 16);
                y1 += __uint_as_float(bv.x & 0xFFFF0000u);
                y2 += __uint_as_float(bv.y << 16);
                y3 += __uint_as_float(bv.y & 0xFFFF0000u);
                y4 += __uint_as_float(bv.z << 16);
                y5 += __uint_as_float(bv.z & 0xFFFF0000u);
                y6 += __uint_as_float(bv.w << 16);
                y7 += __uint_as_float(bv.w & 0xFFFF0000u);
            }
            uint4 ov;
            ov.x = pack_bf16x2(y0, y1);
            ov.y = pack_bf16x2(y2, y3);
            ov.z = pack_bf16x2(y4, y5);
            ov.w = pack_bf16x2(y6, y7);
            op[i] = ov;
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            const float xv = load_scalar(x_row + i);
            float y = xv * r * (init_scale + w[i]);
            if (has_scale) y *= (1.0f + load_scalar(s_row + i));
            if (has_shift) y += load_scalar(b_row + i);
            store_scalar(o_row + i, y);
        }
    }
#else
    const bool vec4 = ((D & 3) == 0)
        && ((((uptr_t)x_row) & 15u) == 0u)
        && ((((uptr_t)w) & 15u) == 0u)
        && ((((uptr_t)o_row) & 15u) == 0u)
        && (!has_scale || ((((uptr_t)s_row) & 15u) == 0u))
        && (!has_shift || ((((uptr_t)b_row) & 15u) == 0u));
    if (vec4) {
        const float4* xp = reinterpret_cast<const float4*>(x_row);
        const float4* wp = reinterpret_cast<const float4*>(w);
        float4* op = reinterpret_cast<float4*>(o_row);
        const int n4 = D >> 2;
        for (int i = tid; i < n4; i += 256) {
            const float4 xv = xp[i];
            const float4 wv = wp[i];
            float y0 = xv.x * r * (init_scale + wv.x);
            float y1 = xv.y * r * (init_scale + wv.y);
            float y2 = xv.z * r * (init_scale + wv.z);
            float y3 = xv.w * r * (init_scale + wv.w);
            if (has_scale) {
                const float4 sv = reinterpret_cast<const float4*>(s_row)[i];
                y0 *= (1.0f + sv.x); y1 *= (1.0f + sv.y);
                y2 *= (1.0f + sv.z); y3 *= (1.0f + sv.w);
            }
            if (has_shift) {
                const float4 bv = reinterpret_cast<const float4*>(b_row)[i];
                y0 += bv.x; y1 += bv.y; y2 += bv.z; y3 += bv.w;
            }
            op[i] = make_float4(y0, y1, y2, y3);
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            const float xv = load_scalar(x_row + i);
            float y = xv * r * (init_scale + w[i]);
            if (has_scale) y *= (1.0f + load_scalar(s_row + i));
            if (has_shift) y += load_scalar(b_row + i);
            store_scalar(o_row + i, y);
        }
    }
#endif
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

// 反向核 2：任意大维度 D > 256 向量化 uint4/float4 + SMEM 无冲突 dw 归约 + warp-shuffle（0B spill）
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

    __shared__ float sh_dot[8];
    __shared__ float sh_mean;
    __shared__ float sh_dw[2048];

    const bool use_sh_dw = (need_dw && D <= 2048);
    float* dw_blk = need_dw ? (dw_part + (long long)blockIdx.x * D) : nullptr;
    if (use_sh_dw) {
        for (int i = tid; i < D; i += 256) {
            sh_dw[i] = 0.0f;
        }
    } else if (need_dw) {
        for (int i = tid; i < D; i += 256) {
            dw_blk[i] = 0.0f;
        }
    }

#if USE_BF16
    const bool vec_ok = ((D & 7) == 0)
        && ((((uptr_t)x) & 15u) == 0u)
        && ((((uptr_t)w) & 15u) == 0u)
        && ((((uptr_t)dy) & 15u) == 0u)
        && (!has_scale || ((((uptr_t)scale) & 15u) == 0u))
        && (!need_dx || ((((uptr_t)dx) & 15u) == 0u))
        && (!need_dscale || ((((uptr_t)dscale) & 15u) == 0u));
    const int n4 = D >> 3;
#else
    const bool vec_ok = ((D & 3) == 0)
        && ((((uptr_t)x) & 15u) == 0u)
        && ((((uptr_t)w) & 15u) == 0u)
        && ((((uptr_t)dy) & 15u) == 0u)
        && (!has_scale || ((((uptr_t)scale) & 15u) == 0u))
        && (!need_dx || ((((uptr_t)dx) & 15u) == 0u))
        && (!need_dscale || ((((uptr_t)dscale) & 15u) == 0u));
    const int n4 = D >> 2;
#endif

    if (vec_ok) {
        const float4* wp = reinterpret_cast<const float4*>(w);
        for (int row = blockIdx.x; row < N; row += gridDim.x) {
            const long long base = (long long)row * D;
            const float r = rstd[row];
            float dsum = 0.0f;
#if USE_BF16
            const uint4* xp = reinterpret_cast<const uint4*>(x + base);
            const uint4* dyp = reinterpret_cast<const uint4*>(dy + base);
            const uint4* sp = has_scale ? reinterpret_cast<const uint4*>(scale + base) : nullptr;
            uint4* dsp = (has_scale && need_dscale) ? reinterpret_cast<uint4*>(dscale + base) : nullptr;
            for (int i = tid; i < n4; i += 256) {
                const uint4 xv = xp[i];
                const uint4 dv = dyp[i];
                const float4 w0 = wp[i * 2];
                const float4 w1 = wp[i * 2 + 1];
                const float xh0 = __uint_as_float(xv.x << 16) * r;
                const float xh1 = __uint_as_float(xv.x & 0xFFFF0000u) * r;
                const float xh2 = __uint_as_float(xv.y << 16) * r;
                const float xh3 = __uint_as_float(xv.y & 0xFFFF0000u) * r;
                const float xh4 = __uint_as_float(xv.z << 16) * r;
                const float xh5 = __uint_as_float(xv.z & 0xFFFF0000u) * r;
                const float xh6 = __uint_as_float(xv.w << 16) * r;
                const float xh7 = __uint_as_float(xv.w & 0xFFFF0000u) * r;
                const float dy0 = __uint_as_float(dv.x << 16);
                const float dy1 = __uint_as_float(dv.x & 0xFFFF0000u);
                const float dy2 = __uint_as_float(dv.y << 16);
                const float dy3 = __uint_as_float(dv.y & 0xFFFF0000u);
                const float dy4 = __uint_as_float(dv.z << 16);
                const float dy5 = __uint_as_float(dv.z & 0xFFFF0000u);
                const float dy6 = __uint_as_float(dv.w << 16);
                const float dy7 = __uint_as_float(dv.w & 0xFFFF0000u);
                const float gw0 = init_scale + w0.x, gw1 = init_scale + w0.y;
                const float gw2 = init_scale + w0.z, gw3 = init_scale + w0.w;
                const float gw4 = init_scale + w1.x, gw5 = init_scale + w1.y;
                const float gw6 = init_scale + w1.z, gw7 = init_scale + w1.w;

                float m0 = dy0, m1 = dy1, m2 = dy2, m3 = dy3;
                float m4 = dy4, m5 = dy5, m6 = dy6, m7 = dy7;
                if (has_scale) {
                    const uint4 sv = sp[i];
                    if (need_dscale) {
                        uint4 dsv;
                        dsv.x = pack_bf16x2(dy0 * xh0 * gw0, dy1 * xh1 * gw1);
                        dsv.y = pack_bf16x2(dy2 * xh2 * gw2, dy3 * xh3 * gw3);
                        dsv.z = pack_bf16x2(dy4 * xh4 * gw4, dy5 * xh5 * gw5);
                        dsv.w = pack_bf16x2(dy6 * xh6 * gw6, dy7 * xh7 * gw7);
                        dsp[i] = dsv;
                    }
                    m0 *= (1.0f + __uint_as_float(sv.x << 16));
                    m1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
                    m2 *= (1.0f + __uint_as_float(sv.y << 16));
                    m3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
                    m4 *= (1.0f + __uint_as_float(sv.z << 16));
                    m5 *= (1.0f + __uint_as_float(sv.z & 0xFFFF0000u));
                    m6 *= (1.0f + __uint_as_float(sv.w << 16));
                    m7 *= (1.0f + __uint_as_float(sv.w & 0xFFFF0000u));
                }
                if (use_sh_dw) {
                    sh_dw[0 * n4 + i] += m0 * xh0;
                    sh_dw[1 * n4 + i] += m1 * xh1;
                    sh_dw[2 * n4 + i] += m2 * xh2;
                    sh_dw[3 * n4 + i] += m3 * xh3;
                    sh_dw[4 * n4 + i] += m4 * xh4;
                    sh_dw[5 * n4 + i] += m5 * xh5;
                    sh_dw[6 * n4 + i] += m6 * xh6;
                    sh_dw[7 * n4 + i] += m7 * xh7;
                } else if (need_dw) {
                    const int col = i << 3;
                    dw_blk[col + 0] += m0 * xh0; dw_blk[col + 1] += m1 * xh1;
                    dw_blk[col + 2] += m2 * xh2; dw_blk[col + 3] += m3 * xh3;
                    dw_blk[col + 4] += m4 * xh4; dw_blk[col + 5] += m5 * xh5;
                    dw_blk[col + 6] += m6 * xh6; dw_blk[col + 7] += m7 * xh7;
                }
                if (need_dx) {
                    dsum += (m0 * gw0) * xh0 + (m1 * gw1) * xh1
                          + (m2 * gw2) * xh2 + (m3 * gw3) * xh3
                          + (m4 * gw4) * xh4 + (m5 * gw5) * xh5
                          + (m6 * gw6) * xh6 + (m7 * gw7) * xh7;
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
                uint4* dxp = reinterpret_cast<uint4*>(dx + base);
                for (int i = tid; i < n4; i += 256) {
                    const uint4 xv = xp[i];
                    const uint4 dv = dyp[i];
                    const float4 w0 = wp[i * 2];
                    const float4 w1 = wp[i * 2 + 1];
                    const float xh0 = __uint_as_float(xv.x << 16) * r;
                    const float xh1 = __uint_as_float(xv.x & 0xFFFF0000u) * r;
                    const float xh2 = __uint_as_float(xv.y << 16) * r;
                    const float xh3 = __uint_as_float(xv.y & 0xFFFF0000u) * r;
                    const float xh4 = __uint_as_float(xv.z << 16) * r;
                    const float xh5 = __uint_as_float(xv.z & 0xFFFF0000u) * r;
                    const float xh6 = __uint_as_float(xv.w << 16) * r;
                    const float xh7 = __uint_as_float(xv.w & 0xFFFF0000u) * r;
                    float m0 = __uint_as_float(dv.x << 16);
                    float m1 = __uint_as_float(dv.x & 0xFFFF0000u);
                    float m2 = __uint_as_float(dv.y << 16);
                    float m3 = __uint_as_float(dv.y & 0xFFFF0000u);
                    float m4 = __uint_as_float(dv.z << 16);
                    float m5 = __uint_as_float(dv.z & 0xFFFF0000u);
                    float m6 = __uint_as_float(dv.w << 16);
                    float m7 = __uint_as_float(dv.w & 0xFFFF0000u);
                    if (has_scale) {
                        const uint4 sv = sp[i];
                        m0 *= (1.0f + __uint_as_float(sv.x << 16));
                        m1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
                        m2 *= (1.0f + __uint_as_float(sv.y << 16));
                        m3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
                        m4 *= (1.0f + __uint_as_float(sv.z << 16));
                        m5 *= (1.0f + __uint_as_float(sv.z & 0xFFFF0000u));
                        m6 *= (1.0f + __uint_as_float(sv.w << 16));
                        m7 *= (1.0f + __uint_as_float(sv.w & 0xFFFF0000u));
                    }
                    uint4 ov;
                    ov.x = pack_bf16x2(r * (m0 * (init_scale + w0.x) - xh0 * mean_dot),
                                       r * (m1 * (init_scale + w0.y) - xh1 * mean_dot));
                    ov.y = pack_bf16x2(r * (m2 * (init_scale + w0.z) - xh2 * mean_dot),
                                       r * (m3 * (init_scale + w0.w) - xh3 * mean_dot));
                    ov.z = pack_bf16x2(r * (m4 * (init_scale + w1.x) - xh4 * mean_dot),
                                       r * (m5 * (init_scale + w1.y) - xh5 * mean_dot));
                    ov.w = pack_bf16x2(r * (m6 * (init_scale + w1.z) - xh6 * mean_dot),
                                       r * (m7 * (init_scale + w1.w) - xh7 * mean_dot));
                    dxp[i] = ov;
                }
            }
#else
            const float4* xp = reinterpret_cast<const float4*>(x + base);
            const float4* dyp = reinterpret_cast<const float4*>(dy + base);
            const float4* sp = has_scale ? reinterpret_cast<const float4*>(scale + base) : nullptr;
            float4* dsp = (has_scale && need_dscale) ? reinterpret_cast<float4*>(dscale + base) : nullptr;
            for (int i = tid; i < n4; i += 256) {
                const float4 xv = xp[i];
                const float4 dv = dyp[i];
                const float4 wv = wp[i];
                const float xh0 = xv.x * r, xh1 = xv.y * r, xh2 = xv.z * r, xh3 = xv.w * r;
                const float gw0 = init_scale + wv.x, gw1 = init_scale + wv.y;
                const float gw2 = init_scale + wv.z, gw3 = init_scale + wv.w;
                float m0 = dv.x, m1 = dv.y, m2 = dv.z, m3 = dv.w;
                if (has_scale) {
                    const float4 sv = sp[i];
                    if (need_dscale) {
                        dsp[i] = make_float4(dv.x * xh0 * gw0, dv.y * xh1 * gw1,
                                             dv.z * xh2 * gw2, dv.w * xh3 * gw3);
                    }
                    m0 *= (1.0f + sv.x); m1 *= (1.0f + sv.y);
                    m2 *= (1.0f + sv.z); m3 *= (1.0f + sv.w);
                }
                if (use_sh_dw) {
                    sh_dw[0 * n4 + i] += m0 * xh0;
                    sh_dw[1 * n4 + i] += m1 * xh1;
                    sh_dw[2 * n4 + i] += m2 * xh2;
                    sh_dw[3 * n4 + i] += m3 * xh3;
                } else if (need_dw) {
                    const int col = i << 2;
                    dw_blk[col + 0] += m0 * xh0; dw_blk[col + 1] += m1 * xh1;
                    dw_blk[col + 2] += m2 * xh2; dw_blk[col + 3] += m3 * xh3;
                }
                if (need_dx) {
                    dsum += (m0 * gw0) * xh0 + (m1 * gw1) * xh1
                          + (m2 * gw2) * xh2 + (m3 * gw3) * xh3;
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
                float4* dxp = reinterpret_cast<float4*>(dx + base);
                for (int i = tid; i < n4; i += 256) {
                    const float4 xv = xp[i];
                    const float4 dv = dyp[i];
                    const float4 wv = wp[i];
                    float m0 = dv.x, m1 = dv.y, m2 = dv.z, m3 = dv.w;
                    if (has_scale) {
                        const float4 sv = sp[i];
                        m0 *= (1.0f + sv.x); m1 *= (1.0f + sv.y);
                        m2 *= (1.0f + sv.z); m3 *= (1.0f + sv.w);
                    }
                    dxp[i] = make_float4(
                        r * (m0 * (init_scale + wv.x) - xv.x * r * mean_dot),
                        r * (m1 * (init_scale + wv.y) - xv.y * r * mean_dot),
                        r * (m2 * (init_scale + wv.z) - xv.z * r * mean_dot),
                        r * (m3 * (init_scale + wv.w) - xv.w * r * mean_dot)
                    );
                }
            }
#endif
        }
        if (use_sh_dw) {
#if USE_BF16
            for (int i = tid; i < n4; i += 256) {
                const int col = i << 3;
                reinterpret_cast<float4*>(dw_blk + col)[0] = make_float4(
                    sh_dw[0 * n4 + i], sh_dw[1 * n4 + i], sh_dw[2 * n4 + i], sh_dw[3 * n4 + i]);
                reinterpret_cast<float4*>(dw_blk + col)[1] = make_float4(
                    sh_dw[4 * n4 + i], sh_dw[5 * n4 + i], sh_dw[6 * n4 + i], sh_dw[7 * n4 + i]);
            }
#else
            for (int i = tid; i < n4; i += 256) {
                const int col = i << 2;
                reinterpret_cast<float4*>(dw_blk + col)[0] = make_float4(
                    sh_dw[0 * n4 + i], sh_dw[1 * n4 + i], sh_dw[2 * n4 + i], sh_dw[3 * n4 + i]);
            }
#endif
        }
    } else {
        for (int row = blockIdx.x; row < N; row += gridDim.x) {
            const long long base = (long long)row * D;
            const float r = rstd[row];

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
                if (use_sh_dw) {
                    sh_dw[i] += m * x_hat;
                } else if (need_dw) {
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
        if (use_sh_dw) {
            for (int i = tid; i < D; i += 256) {
                dw_blk[i] = sh_dw[i];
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
# 3b. NVRTC AnchorRMSNorm v2 快路径（D=128/32 单遍前向 + D=256 零内同步 uint4 反向）
# ---------------------------------------------------------------------------

_RMSNORM_V2_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// 单遍寄存器常驻前向：D == 128 (kv_norm; 1 warp/row, 4 warps/block, 0 SMEM)
extern "C" __global__ __launch_bounds__(128) void rmsnorm_fwd_d128_kernel(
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

    const long long base = (long long)row * 128;
    float x0, x1, x2, x3;
#if USE_BF16
    const uint2 xv = reinterpret_cast<const uint2*>(x + base)[lane];
    x0 = __uint_as_float(xv.x << 16);
    x1 = __uint_as_float(xv.x & 0xFFFF0000u);
    x2 = __uint_as_float(xv.y << 16);
    x3 = __uint_as_float(xv.y & 0xFFFF0000u);
#else
    const float4 xv = reinterpret_cast<const float4*>(x + base)[lane];
    x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
#endif

    float sq = warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float r = rsqrtf(sq * (1.0f / 128.0f) + eps);
    if (lane == 0) {
        rstd[row] = r;
    }

    const float4 wv = reinterpret_cast<const float4*>(w)[lane];
    float y0 = x0 * r * (init_scale + wv.x);
    float y1 = x1 * r * (init_scale + wv.y);
    float y2 = x2 * r * (init_scale + wv.z);
    float y3 = x3 * r * (init_scale + wv.w);

    if (has_scale) {
#if USE_BF16
        const uint2 sv = reinterpret_cast<const uint2*>(scale + base)[lane];
        y0 *= (1.0f + __uint_as_float(sv.x << 16));
        y1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
        y2 *= (1.0f + __uint_as_float(sv.y << 16));
        y3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
#else
        const float4 sv = reinterpret_cast<const float4*>(scale + base)[lane];
        y0 *= (1.0f + sv.x); y1 *= (1.0f + sv.y); y2 *= (1.0f + sv.z); y3 *= (1.0f + sv.w);
#endif
    }
    if (has_shift) {
#if USE_BF16
        const uint2 bv = reinterpret_cast<const uint2*>(shift + base)[lane];
        y0 += __uint_as_float(bv.x << 16);
        y1 += __uint_as_float(bv.x & 0xFFFF0000u);
        y2 += __uint_as_float(bv.y << 16);
        y3 += __uint_as_float(bv.y & 0xFFFF0000u);
#else
        const float4 bv = reinterpret_cast<const float4*>(shift + base)[lane];
        y0 += bv.x; y1 += bv.y; y2 += bv.z; y3 += bv.w;
#endif
    }

#if USE_BF16
    uint2 ov;
    ov.x = pack_bf16x2(y0, y1);
    ov.y = pack_bf16x2(y2, y3);
    reinterpret_cast<uint2*>(out + base)[lane] = ov;
#else
    reinterpret_cast<float4*>(out + base)[lane] = make_float4(y0, y1, y2, y3);
#endif
}

// 单遍寄存器常驻前向：D == 32 (kr_norm; 1 warp/row, 4 warps/block, 0 SMEM)
extern "C" __global__ __launch_bounds__(128) void rmsnorm_fwd_d32_kernel(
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

    const long long idx = (long long)row * 32 + lane;
    const float xv = load_scalar(x + idx);
    const float sq = warp_sum_f32(xv * xv);
    const float r = rsqrtf(sq * (1.0f / 32.0f) + eps);
    if (lane == 0) {
        rstd[row] = r;
    }
    float y = xv * r * (init_scale + w[lane]);
    if (has_scale) y *= (1.0f + load_scalar(scale + idx));
    if (has_shift) y += load_scalar(shift + idx);
    store_scalar(out + idx, y);
}

// 向量化反向快路径：D == 256 (4 warps/block, 1 warp/row, uint4, 行循环内 0 __syncthreads())
extern "C" __global__ __launch_bounds__(128, 4) void rmsnorm_bwd_d256_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    float* __restrict__ dw_part,
    scalar_t* __restrict__ dscale,
    int N,
    float init_scale,
    int has_scale,
    int need_dx,
    int need_dw,
    int need_dscale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4 wv0 = __ldg(reinterpret_cast<const float4*>(w) + lane * 2);
    const float4 wv1 = __ldg(reinterpret_cast<const float4*>(w) + lane * 2 + 1);
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f;

    const int stride_rows = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride_rows) {
        const long long base = (long long)row * 256;
        const float r = rstd[row];

        float x0, x1, x2, x3, x4, x5, x6, x7;
        float dy0, dy1, dy2, dy3, dy4, dy5, dy6, dy7;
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

        const uint4 dv = reinterpret_cast<const uint4*>(dy + base)[lane];
        dy0 = __uint_as_float(dv.x << 16);
        dy1 = __uint_as_float(dv.x & 0xFFFF0000u);
        dy2 = __uint_as_float(dv.y << 16);
        dy3 = __uint_as_float(dv.y & 0xFFFF0000u);
        dy4 = __uint_as_float(dv.z << 16);
        dy5 = __uint_as_float(dv.z & 0xFFFF0000u);
        dy6 = __uint_as_float(dv.w << 16);
        dy7 = __uint_as_float(dv.w & 0xFFFF0000u);
#else
        const float4 xv0 = reinterpret_cast<const float4*>(x + base)[lane * 2];
        const float4 xv1 = reinterpret_cast<const float4*>(x + base)[lane * 2 + 1];
        x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
        x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;

        const float4 dv0 = reinterpret_cast<const float4*>(dy + base)[lane * 2];
        const float4 dv1 = reinterpret_cast<const float4*>(dy + base)[lane * 2 + 1];
        dy0 = dv0.x; dy1 = dv0.y; dy2 = dv0.z; dy3 = dv0.w;
        dy4 = dv1.x; dy5 = dv1.y; dy6 = dv1.z; dy7 = dv1.w;
#endif
        const float xh0 = x0 * r, xh1 = x1 * r, xh2 = x2 * r, xh3 = x3 * r;
        const float xh4 = x4 * r, xh5 = x5 * r, xh6 = x6 * r, xh7 = x7 * r;

        float m0 = dy0, m1 = dy1, m2 = dy2, m3 = dy3;
        float m4 = dy4, m5 = dy5, m6 = dy6, m7 = dy7;

        if (has_scale) {
            float s0, s1, s2, s3, s4, s5, s6, s7;
#if USE_BF16
            const uint4 sv = reinterpret_cast<const uint4*>(scale + base)[lane];
            s0 = __uint_as_float(sv.x << 16);
            s1 = __uint_as_float(sv.x & 0xFFFF0000u);
            s2 = __uint_as_float(sv.y << 16);
            s3 = __uint_as_float(sv.y & 0xFFFF0000u);
            s4 = __uint_as_float(sv.z << 16);
            s5 = __uint_as_float(sv.z & 0xFFFF0000u);
            s6 = __uint_as_float(sv.w << 16);
            s7 = __uint_as_float(sv.w & 0xFFFF0000u);
#else
            const float4 sv0 = reinterpret_cast<const float4*>(scale + base)[lane * 2];
            const float4 sv1 = reinterpret_cast<const float4*>(scale + base)[lane * 2 + 1];
            s0 = sv0.x; s1 = sv0.y; s2 = sv0.z; s3 = sv0.w;
            s4 = sv1.x; s5 = sv1.y; s6 = sv1.z; s7 = sv1.w;
#endif
            if (need_dscale) {
                const float gw0 = init_scale + wv0.x, gw1 = init_scale + wv0.y;
                const float gw2 = init_scale + wv0.z, gw3 = init_scale + wv0.w;
                const float gw4 = init_scale + wv1.x, gw5 = init_scale + wv1.y;
                const float gw6 = init_scale + wv1.z, gw7 = init_scale + wv1.w;
                const float ds0 = dy0 * xh0 * gw0, ds1 = dy1 * xh1 * gw1;
                const float ds2 = dy2 * xh2 * gw2, ds3 = dy3 * xh3 * gw3;
                const float ds4 = dy4 * xh4 * gw4, ds5 = dy5 * xh5 * gw5;
                const float ds6 = dy6 * xh6 * gw6, ds7 = dy7 * xh7 * gw7;
#if USE_BF16
                uint4 dsv;
                dsv.x = pack_bf16x2(ds0, ds1);
                dsv.y = pack_bf16x2(ds2, ds3);
                dsv.z = pack_bf16x2(ds4, ds5);
                dsv.w = pack_bf16x2(ds6, ds7);
                reinterpret_cast<uint4*>(dscale + base)[lane] = dsv;
#else
                reinterpret_cast<float4*>(dscale + base)[lane * 2] = make_float4(ds0, ds1, ds2, ds3);
                reinterpret_cast<float4*>(dscale + base)[lane * 2 + 1] = make_float4(ds4, ds5, ds6, ds7);
#endif
            }
            m0 *= (1.0f + s0); m1 *= (1.0f + s1); m2 *= (1.0f + s2); m3 *= (1.0f + s3);
            m4 *= (1.0f + s4); m5 *= (1.0f + s5); m6 *= (1.0f + s6); m7 *= (1.0f + s7);
        }

        if (need_dw) {
            dw0 += m0 * xh0; dw1 += m1 * xh1; dw2 += m2 * xh2; dw3 += m3 * xh3;
            dw4 += m4 * xh4; dw5 += m5 * xh5; dw6 += m6 * xh6; dw7 += m7 * xh7;
        }

        if (need_dx) {
            const float gw0 = init_scale + wv0.x, gw1 = init_scale + wv0.y;
            const float gw2 = init_scale + wv0.z, gw3 = init_scale + wv0.w;
            const float gw4 = init_scale + wv1.x, gw5 = init_scale + wv1.y;
            const float gw6 = init_scale + wv1.z, gw7 = init_scale + wv1.w;
            const float v0 = m0 * gw0, v1 = m1 * gw1, v2 = m2 * gw2, v3 = m3 * gw3;
            const float v4 = m4 * gw4, v5 = m5 * gw5, v6 = m6 * gw6, v7 = m7 * gw7;
            const float dsum = warp_sum_f32(
                v0 * xh0 + v1 * xh1 + v2 * xh2 + v3 * xh3 +
                v4 * xh4 + v5 * xh5 + v6 * xh6 + v7 * xh7
            );
            const float md = dsum * (1.0f / 256.0f);
            const float gx0 = r * (v0 - xh0 * md), gx1 = r * (v1 - xh1 * md);
            const float gx2 = r * (v2 - xh2 * md), gx3 = r * (v3 - xh3 * md);
            const float gx4 = r * (v4 - xh4 * md), gx5 = r * (v5 - xh5 * md);
            const float gx6 = r * (v6 - xh6 * md), gx7 = r * (v7 - xh7 * md);
#if USE_BF16
            uint4 gxv;
            gxv.x = pack_bf16x2(gx0, gx1);
            gxv.y = pack_bf16x2(gx2, gx3);
            gxv.z = pack_bf16x2(gx4, gx5);
            gxv.w = pack_bf16x2(gx6, gx7);
            reinterpret_cast<uint4*>(dx + base)[lane] = gxv;
#else
            reinterpret_cast<float4*>(dx + base)[lane * 2] = make_float4(gx0, gx1, gx2, gx3);
            reinterpret_cast<float4*>(dx + base)[lane * 2 + 1] = make_float4(gx4, gx5, gx6, gx7);
#endif
        }
    }

    if (need_dw) {
        __shared__ float sh_dw[4][256];
        const int col = lane * 8;
        sh_dw[warp][col + 0] = dw0; sh_dw[warp][col + 1] = dw1;
        sh_dw[warp][col + 2] = dw2; sh_dw[warp][col + 3] = dw3;
        sh_dw[warp][col + 4] = dw4; sh_dw[warp][col + 5] = dw5;
        sh_dw[warp][col + 6] = dw6; sh_dw[warp][col + 7] = dw7;
        __syncthreads();
        if (warp == 0) {
            float* out_row = dw_part + (long long)blockIdx.x * 256 + col;
            out_row[0] = sh_dw[0][col + 0] + sh_dw[1][col + 0] + sh_dw[2][col + 0] + sh_dw[3][col + 0];
            out_row[1] = sh_dw[0][col + 1] + sh_dw[1][col + 1] + sh_dw[2][col + 1] + sh_dw[3][col + 1];
            out_row[2] = sh_dw[0][col + 2] + sh_dw[1][col + 2] + sh_dw[2][col + 2] + sh_dw[3][col + 2];
            out_row[3] = sh_dw[0][col + 3] + sh_dw[1][col + 3] + sh_dw[2][col + 3] + sh_dw[3][col + 3];
            out_row[4] = sh_dw[0][col + 4] + sh_dw[1][col + 4] + sh_dw[2][col + 4] + sh_dw[3][col + 4];
            out_row[5] = sh_dw[0][col + 5] + sh_dw[1][col + 5] + sh_dw[2][col + 5] + sh_dw[3][col + 5];
            out_row[6] = sh_dw[0][col + 6] + sh_dw[1][col + 6] + sh_dw[2][col + 6] + sh_dw[3][col + 6];
            out_row[7] = sh_dw[0][col + 7] + sh_dw[1][col + 7] + sh_dw[2][col + 7] + sh_dw[3][col + 7];
        }
    }
}

// 单遍寄存器常驻前向：D == 512 (v0.3.0 主干标准隐维；1 warp/row, 4 warps/block, 0 SMEM, 0 barrier)
extern "C" __global__ __launch_bounds__(128) void rmsnorm_fwd_d512_kernel(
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

    const long long base = (long long)row * 512;
    float x0, x1, x2, x3, x4, x5, x6, x7;
    float x8, x9, x10, x11, x12, x13, x14, x15;
#if USE_BF16
    const uint4 xv0 = reinterpret_cast<const uint4*>(x + base)[lane];
    const uint4 xv1 = reinterpret_cast<const uint4*>(x + base + 256)[lane];
    x0 = __uint_as_float(xv0.x << 16); x1 = __uint_as_float(xv0.x & 0xFFFF0000u);
    x2 = __uint_as_float(xv0.y << 16); x3 = __uint_as_float(xv0.y & 0xFFFF0000u);
    x4 = __uint_as_float(xv0.z << 16); x5 = __uint_as_float(xv0.z & 0xFFFF0000u);
    x6 = __uint_as_float(xv0.w << 16); x7 = __uint_as_float(xv0.w & 0xFFFF0000u);
    x8 = __uint_as_float(xv1.x << 16); x9 = __uint_as_float(xv1.x & 0xFFFF0000u);
    x10 = __uint_as_float(xv1.y << 16); x11 = __uint_as_float(xv1.y & 0xFFFF0000u);
    x12 = __uint_as_float(xv1.z << 16); x13 = __uint_as_float(xv1.z & 0xFFFF0000u);
    x14 = __uint_as_float(xv1.w << 16); x15 = __uint_as_float(xv1.w & 0xFFFF0000u);
#else
    const float4 xv0 = reinterpret_cast<const float4*>(x + base)[lane * 2];
    const float4 xv1 = reinterpret_cast<const float4*>(x + base)[lane * 2 + 1];
    const float4 xv2 = reinterpret_cast<const float4*>(x + base + 256)[lane * 2];
    const float4 xv3 = reinterpret_cast<const float4*>(x + base + 256)[lane * 2 + 1];
    x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
    x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;
    x8 = xv2.x; x9 = xv2.y; x10 = xv2.z; x11 = xv2.w;
    x12 = xv3.x; x13 = xv3.y; x14 = xv3.z; x15 = xv3.w;
#endif

    float sq = x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7
             + x8*x8 + x9*x9 + x10*x10 + x11*x11 + x12*x12 + x13*x13 + x14*x14 + x15*x15;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 512.0f) + eps);
    if (lane == 0) {
        rstd[row] = r;
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int off = half * 256;
        const float4 wv0 = reinterpret_cast<const float4*>(w + off)[lane * 2];
        const float4 wv1 = reinterpret_cast<const float4*>(w + off)[lane * 2 + 1];
        float y0 = (half == 0 ? x0 : x8) * r * (init_scale + wv0.x);
        float y1 = (half == 0 ? x1 : x9) * r * (init_scale + wv0.y);
        float y2 = (half == 0 ? x2 : x10) * r * (init_scale + wv0.z);
        float y3 = (half == 0 ? x3 : x11) * r * (init_scale + wv0.w);
        float y4 = (half == 0 ? x4 : x12) * r * (init_scale + wv1.x);
        float y5 = (half == 0 ? x5 : x13) * r * (init_scale + wv1.y);
        float y6 = (half == 0 ? x6 : x14) * r * (init_scale + wv1.z);
        float y7 = (half == 0 ? x7 : x15) * r * (init_scale + wv1.w);
        if (has_scale) {
#if USE_BF16
            const uint4 sv = reinterpret_cast<const uint4*>(scale + base + off)[lane];
            y0 *= (1.0f + __uint_as_float(sv.x << 16));
            y1 *= (1.0f + __uint_as_float(sv.x & 0xFFFF0000u));
            y2 *= (1.0f + __uint_as_float(sv.y << 16));
            y3 *= (1.0f + __uint_as_float(sv.y & 0xFFFF0000u));
            y4 *= (1.0f + __uint_as_float(sv.z << 16));
            y5 *= (1.0f + __uint_as_float(sv.z & 0xFFFF0000u));
            y6 *= (1.0f + __uint_as_float(sv.w << 16));
            y7 *= (1.0f + __uint_as_float(sv.w & 0xFFFF0000u));
#else
            const float4 sv0 = reinterpret_cast<const float4*>(scale + base + off)[lane * 2];
            const float4 sv1 = reinterpret_cast<const float4*>(scale + base + off)[lane * 2 + 1];
            y0 *= (1.0f + sv0.x); y1 *= (1.0f + sv0.y); y2 *= (1.0f + sv0.z); y3 *= (1.0f + sv0.w);
            y4 *= (1.0f + sv1.x); y5 *= (1.0f + sv1.y); y6 *= (1.0f + sv1.z); y7 *= (1.0f + sv1.w);
#endif
        }
        if (has_shift) {
#if USE_BF16
            const uint4 bv = reinterpret_cast<const uint4*>(shift + base + off)[lane];
            y0 += __uint_as_float(bv.x << 16);
            y1 += __uint_as_float(bv.x & 0xFFFF0000u);
            y2 += __uint_as_float(bv.y << 16);
            y3 += __uint_as_float(bv.y & 0xFFFF0000u);
            y4 += __uint_as_float(bv.z << 16);
            y5 += __uint_as_float(bv.z & 0xFFFF0000u);
            y6 += __uint_as_float(bv.w << 16);
            y7 += __uint_as_float(bv.w & 0xFFFF0000u);
#else
            const float4 bv0 = reinterpret_cast<const float4*>(shift + base + off)[lane * 2];
            const float4 bv1 = reinterpret_cast<const float4*>(shift + base + off)[lane * 2 + 1];
            y0 += bv0.x; y1 += bv0.y; y2 += bv0.z; y3 += bv0.w;
            y4 += bv1.x; y5 += bv1.y; y6 += bv1.z; y7 += bv1.w;
#endif
        }
#if USE_BF16
        uint4 ov;
        ov.x = pack_bf16x2(y0, y1);
        ov.y = pack_bf16x2(y2, y3);
        ov.z = pack_bf16x2(y4, y5);
        ov.w = pack_bf16x2(y6, y7);
        reinterpret_cast<uint4*>(out + base + off)[lane] = ov;
#else
        reinterpret_cast<float4*>(out + base + off)[lane * 2] = make_float4(y0, y1, y2, y3);
        reinterpret_cast<float4*>(out + base + off)[lane * 2 + 1] = make_float4(y4, y5, y6, y7);
#endif
    }
}

// 向量化单遍反向快路径：D == 512 (2 warps/block = 64 threads/row, uint4/float4, 每线程独占 8 列 dw)
extern "C" __global__ __launch_bounds__(64) void rmsnorm_bwd_d512_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ w,
    const scalar_t* __restrict__ scale,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    float* __restrict__ dw_part,
    scalar_t* __restrict__ dscale,
    int N,
    float init_scale,
    int has_scale,
    int need_dx,
    int need_dw,
    int need_dscale
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 wv0 = reinterpret_cast<const float4*>(w)[tid * 2];
    const float4 wv1 = reinterpret_cast<const float4*>(w)[tid * 2 + 1];
    const float gw0 = init_scale + wv0.x, gw1 = init_scale + wv0.y;
    const float gw2 = init_scale + wv0.z, gw3 = init_scale + wv0.w;
    const float gw4 = init_scale + wv1.x, gw5 = init_scale + wv1.y;
    const float gw6 = init_scale + wv1.z, gw7 = init_scale + wv1.w;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f;

    __shared__ float sh_dot[2][2];

    int iter = 0;
    for (int row = blockIdx.x; row < N; row += gridDim.x, ++iter) {
        const long long base = (long long)row * 512;
        const float r = rstd[row];

        float x0, x1, x2, x3, x4, x5, x6, x7;
        float dy0, dy1, dy2, dy3, dy4, dy5, dy6, dy7;
#if USE_BF16
        const uint4 xv = reinterpret_cast<const uint4*>(x + base)[tid];
        x0 = __uint_as_float(xv.x << 16); x1 = __uint_as_float(xv.x & 0xFFFF0000u);
        x2 = __uint_as_float(xv.y << 16); x3 = __uint_as_float(xv.y & 0xFFFF0000u);
        x4 = __uint_as_float(xv.z << 16); x5 = __uint_as_float(xv.z & 0xFFFF0000u);
        x6 = __uint_as_float(xv.w << 16); x7 = __uint_as_float(xv.w & 0xFFFF0000u);

        const uint4 dv = reinterpret_cast<const uint4*>(dy + base)[tid];
        dy0 = __uint_as_float(dv.x << 16); dy1 = __uint_as_float(dv.x & 0xFFFF0000u);
        dy2 = __uint_as_float(dv.y << 16); dy3 = __uint_as_float(dv.y & 0xFFFF0000u);
        dy4 = __uint_as_float(dv.z << 16); dy5 = __uint_as_float(dv.z & 0xFFFF0000u);
        dy6 = __uint_as_float(dv.w << 16); dy7 = __uint_as_float(dv.w & 0xFFFF0000u);
#else
        const float4 xv0 = reinterpret_cast<const float4*>(x + base)[tid * 2];
        const float4 xv1 = reinterpret_cast<const float4*>(x + base)[tid * 2 + 1];
        x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
        x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;

        const float4 dv0 = reinterpret_cast<const float4*>(dy + base)[tid * 2];
        const float4 dv1 = reinterpret_cast<const float4*>(dy + base)[tid * 2 + 1];
        dy0 = dv0.x; dy1 = dv0.y; dy2 = dv0.z; dy3 = dv0.w;
        dy4 = dv1.x; dy5 = dv1.y; dy6 = dv1.z; dy7 = dv1.w;
#endif
        const float xh0 = x0 * r, xh1 = x1 * r, xh2 = x2 * r, xh3 = x3 * r;
        const float xh4 = x4 * r, xh5 = x5 * r, xh6 = x6 * r, xh7 = x7 * r;

        float m0 = dy0, m1 = dy1, m2 = dy2, m3 = dy3;
        float m4 = dy4, m5 = dy5, m6 = dy6, m7 = dy7;

        if (has_scale) {
            float s0, s1, s2, s3, s4, s5, s6, s7;
#if USE_BF16
            const uint4 sv = reinterpret_cast<const uint4*>(scale + base)[tid];
            s0 = __uint_as_float(sv.x << 16); s1 = __uint_as_float(sv.x & 0xFFFF0000u);
            s2 = __uint_as_float(sv.y << 16); s3 = __uint_as_float(sv.y & 0xFFFF0000u);
            s4 = __uint_as_float(sv.z << 16); s5 = __uint_as_float(sv.z & 0xFFFF0000u);
            s6 = __uint_as_float(sv.w << 16); s7 = __uint_as_float(sv.w & 0xFFFF0000u);
#else
            const float4 sv0 = reinterpret_cast<const float4*>(scale + base)[tid * 2];
            const float4 sv1 = reinterpret_cast<const float4*>(scale + base)[tid * 2 + 1];
            s0 = sv0.x; s1 = sv0.y; s2 = sv0.z; s3 = sv0.w;
            s4 = sv1.x; s5 = sv1.y; s6 = sv1.z; s7 = sv1.w;
#endif
            if (need_dscale) {
                const float ds0 = dy0 * xh0 * gw0, ds1 = dy1 * xh1 * gw1;
                const float ds2 = dy2 * xh2 * gw2, ds3 = dy3 * xh3 * gw3;
                const float ds4 = dy4 * xh4 * gw4, ds5 = dy5 * xh5 * gw5;
                const float ds6 = dy6 * xh6 * gw6, ds7 = dy7 * xh7 * gw7;
#if USE_BF16
                uint4 dsv;
                dsv.x = pack_bf16x2(ds0, ds1); dsv.y = pack_bf16x2(ds2, ds3);
                dsv.z = pack_bf16x2(ds4, ds5); dsv.w = pack_bf16x2(ds6, ds7);
                reinterpret_cast<uint4*>(dscale + base)[tid] = dsv;
#else
                reinterpret_cast<float4*>(dscale + base)[tid * 2] = make_float4(ds0, ds1, ds2, ds3);
                reinterpret_cast<float4*>(dscale + base)[tid * 2 + 1] = make_float4(ds4, ds5, ds6, ds7);
#endif
            }
            m0 *= (1.0f + s0); m1 *= (1.0f + s1); m2 *= (1.0f + s2); m3 *= (1.0f + s3);
            m4 *= (1.0f + s4); m5 *= (1.0f + s5); m6 *= (1.0f + s6); m7 *= (1.0f + s7);
        }

        if (need_dw) {
            dw0 += m0 * xh0; dw1 += m1 * xh1; dw2 += m2 * xh2; dw3 += m3 * xh3;
            dw4 += m4 * xh4; dw5 += m5 * xh5; dw6 += m6 * xh6; dw7 += m7 * xh7;
        }

        if (need_dx) {
            const float v0 = m0 * gw0, v1 = m1 * gw1, v2 = m2 * gw2, v3 = m3 * gw3;
            const float v4 = m4 * gw4, v5 = m5 * gw5, v6 = m6 * gw6, v7 = m7 * gw7;
            float dsum = warp_sum_f32(
                v0 * xh0 + v1 * xh1 + v2 * xh2 + v3 * xh3 +
                v4 * xh4 + v5 * xh5 + v6 * xh6 + v7 * xh7
            );
            const int par = iter & 1;
            if (lane == 0) sh_dot[par][warp] = dsum;
            __syncthreads();
            const float md = (sh_dot[par][0] + sh_dot[par][1]) * (1.0f / 512.0f);
            const float gx0 = r * (v0 - xh0 * md), gx1 = r * (v1 - xh1 * md);
            const float gx2 = r * (v2 - xh2 * md), gx3 = r * (v3 - xh3 * md);
            const float gx4 = r * (v4 - xh4 * md), gx5 = r * (v5 - xh5 * md);
            const float gx6 = r * (v6 - xh6 * md), gx7 = r * (v7 - xh7 * md);
#if USE_BF16
            uint4 gxv;
            gxv.x = pack_bf16x2(gx0, gx1); gxv.y = pack_bf16x2(gx2, gx3);
            gxv.z = pack_bf16x2(gx4, gx5); gxv.w = pack_bf16x2(gx6, gx7);
            reinterpret_cast<uint4*>(dx + base)[tid] = gxv;
#else
            reinterpret_cast<float4*>(dx + base)[tid * 2] = make_float4(gx0, gx1, gx2, gx3);
            reinterpret_cast<float4*>(dx + base)[tid * 2 + 1] = make_float4(gx4, gx5, gx6, gx7);
#endif
        }
    }

    if (need_dw) {
        float* out_row = dw_part + (long long)blockIdx.x * 512;
        reinterpret_cast<float4*>(out_row)[tid * 2] = make_float4(dw0, dw1, dw2, dw3);
        reinterpret_cast<float4*>(out_row)[tid * 2 + 1] = make_float4(dw4, dw5, dw6, dw7);
    }
}
"""

# ---------------------------------------------------------------------------
# 4. Core 胶水融合核（anchor_orth_decay / soft_floor_norm / InfiLoop post_core）
# ---------------------------------------------------------------------------

_CORE_GLUE_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// 4.1 anchor_orth_decay: y = e + decay * (h - (<h,e> / (<e,e> + eps)) * e)
extern "C" __global__ __launch_bounds__(128) void anchor_orth_decay_fwd_d256_kernel(
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ h,
    scalar_t* __restrict__ out,
    int N,
    float decay,
    float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    float e0, e1, e2, e3, e4, e5, e6, e7;
    float h0, h1, h2, h3, h4, h5, h6, h7;
#if USE_BF16
    const uint4 ev = reinterpret_cast<const uint4*>(e + base)[lane];
    e0 = __uint_as_float(ev.x << 16); e1 = __uint_as_float(ev.x & 0xFFFF0000u);
    e2 = __uint_as_float(ev.y << 16); e3 = __uint_as_float(ev.y & 0xFFFF0000u);
    e4 = __uint_as_float(ev.z << 16); e5 = __uint_as_float(ev.z & 0xFFFF0000u);
    e6 = __uint_as_float(ev.w << 16); e7 = __uint_as_float(ev.w & 0xFFFF0000u);
    const uint4 hv = reinterpret_cast<const uint4*>(h + base)[lane];
    h0 = __uint_as_float(hv.x << 16); h1 = __uint_as_float(hv.x & 0xFFFF0000u);
    h2 = __uint_as_float(hv.y << 16); h3 = __uint_as_float(hv.y & 0xFFFF0000u);
    h4 = __uint_as_float(hv.z << 16); h5 = __uint_as_float(hv.z & 0xFFFF0000u);
    h6 = __uint_as_float(hv.w << 16); h7 = __uint_as_float(hv.w & 0xFFFF0000u);
#else
    const float4 ev0 = reinterpret_cast<const float4*>(e + base)[lane * 2];
    const float4 ev1 = reinterpret_cast<const float4*>(e + base)[lane * 2 + 1];
    e0 = ev0.x; e1 = ev0.y; e2 = ev0.z; e3 = ev0.w;
    e4 = ev1.x; e5 = ev1.y; e6 = ev1.z; e7 = ev1.w;
    const float4 hv0 = reinterpret_cast<const float4*>(h + base)[lane * 2];
    const float4 hv1 = reinterpret_cast<const float4*>(h + base)[lane * 2 + 1];
    h0 = hv0.x; h1 = hv0.y; h2 = hv0.z; h3 = hv0.w;
    h4 = hv1.x; h5 = hv1.y; h6 = hv1.z; h7 = hv1.w;
#endif
    const float e2_sum = warp_sum_f32(
        e0*e0 + e1*e1 + e2*e2 + e3*e3 + e4*e4 + e5*e5 + e6*e6 + e7*e7
    ) + eps;
    const float he_sum = warp_sum_f32(
        h0*e0 + h1*e1 + h2*e2 + h3*e3 + h4*e4 + h5*e5 + h6*e6 + h7*e7
    );
    const float proj = he_sum / e2_sum;
    const float c_e = 1.0f - decay * proj;

    const float y0 = c_e * e0 + decay * h0, y1 = c_e * e1 + decay * h1;
    const float y2 = c_e * e2 + decay * h2, y3 = c_e * e3 + decay * h3;
    const float y4 = c_e * e4 + decay * h4, y5 = c_e * e5 + decay * h5;
    const float y6 = c_e * e6 + decay * h6, y7 = c_e * e7 + decay * h7;

#if USE_BF16
    uint4 ov;
    ov.x = pack_bf16x2(y0, y1); ov.y = pack_bf16x2(y2, y3);
    ov.z = pack_bf16x2(y4, y5); ov.w = pack_bf16x2(y6, y7);
    reinterpret_cast<uint4*>(out + base)[lane] = ov;
#else
    reinterpret_cast<float4*>(out + base)[lane * 2] = make_float4(y0, y1, y2, y3);
    reinterpret_cast<float4*>(out + base)[lane * 2 + 1] = make_float4(y4, y5, y6, y7);
#endif
}

extern "C" __global__ __launch_bounds__(128) void anchor_orth_decay_fwd_generic_kernel(
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ h,
    scalar_t* __restrict__ out,
    int N,
    int D,
    float decay,
    float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * D;
    float e2 = 0.0f, he = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float ev = load_scalar(e + base + i);
        const float hv = load_scalar(h + base + i);
        e2 += ev * ev;
        he += hv * ev;
    }
    const float proj = warp_sum_f32(he) / (warp_sum_f32(e2) + eps);
    const float c_e = 1.0f - decay * proj;
    for (int i = lane; i < D; i += 32) {
        const float ev = load_scalar(e + base + i);
        const float hv = load_scalar(h + base + i);
        store_scalar(out + base + i, c_e * ev + decay * hv);
    }
}

extern "C" __global__ __launch_bounds__(128) void anchor_orth_decay_bwd_d256_kernel(
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ de,
    scalar_t* __restrict__ dh,
    int N,
    float decay,
    float eps,
    int need_de,
    int need_dh
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    float e0, e1, e2, e3, e4, e5, e6, e7;
    float h0, h1, h2, h3, h4, h5, h6, h7;
    float g0, g1, g2, g3, g4, g5, g6, g7;
#if USE_BF16
    const uint4 ev = reinterpret_cast<const uint4*>(e + base)[lane];
    e0 = __uint_as_float(ev.x << 16); e1 = __uint_as_float(ev.x & 0xFFFF0000u);
    e2 = __uint_as_float(ev.y << 16); e3 = __uint_as_float(ev.y & 0xFFFF0000u);
    e4 = __uint_as_float(ev.z << 16); e5 = __uint_as_float(ev.z & 0xFFFF0000u);
    e6 = __uint_as_float(ev.w << 16); e7 = __uint_as_float(ev.w & 0xFFFF0000u);
    const uint4 hv = reinterpret_cast<const uint4*>(h + base)[lane];
    h0 = __uint_as_float(hv.x << 16); h1 = __uint_as_float(hv.x & 0xFFFF0000u);
    h2 = __uint_as_float(hv.y << 16); h3 = __uint_as_float(hv.y & 0xFFFF0000u);
    h4 = __uint_as_float(hv.z << 16); h5 = __uint_as_float(hv.z & 0xFFFF0000u);
    h6 = __uint_as_float(hv.w << 16); h7 = __uint_as_float(hv.w & 0xFFFF0000u);
    const uint4 gv = reinterpret_cast<const uint4*>(dy + base)[lane];
    g0 = __uint_as_float(gv.x << 16); g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    g2 = __uint_as_float(gv.y << 16); g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    g4 = __uint_as_float(gv.z << 16); g5 = __uint_as_float(gv.z & 0xFFFF0000u);
    g6 = __uint_as_float(gv.w << 16); g7 = __uint_as_float(gv.w & 0xFFFF0000u);
#else
    const float4 ev0 = reinterpret_cast<const float4*>(e + base)[lane * 2];
    const float4 ev1 = reinterpret_cast<const float4*>(e + base)[lane * 2 + 1];
    e0 = ev0.x; e1 = ev0.y; e2 = ev0.z; e3 = ev0.w;
    e4 = ev1.x; e5 = ev1.y; e6 = ev1.z; e7 = ev1.w;
    const float4 hv0 = reinterpret_cast<const float4*>(h + base)[lane * 2];
    const float4 hv1 = reinterpret_cast<const float4*>(h + base)[lane * 2 + 1];
    h0 = hv0.x; h1 = hv0.y; h2 = hv0.z; h3 = hv0.w;
    h4 = hv1.x; h5 = hv1.y; h6 = hv1.z; h7 = hv1.w;
    const float4 gv0 = reinterpret_cast<const float4*>(dy + base)[lane * 2];
    const float4 gv1 = reinterpret_cast<const float4*>(dy + base)[lane * 2 + 1];
    g0 = gv0.x; g1 = gv0.y; g2 = gv0.z; g3 = gv0.w;
    g4 = gv1.x; g5 = gv1.y; g6 = gv1.z; g7 = gv1.w;
#endif
    const float s = warp_sum_f32(
        e0*e0 + e1*e1 + e2*e2 + e3*e3 + e4*e4 + e5*e5 + e6*e6 + e7*e7
    ) + eps;
    const float inv_s = 1.0f / s;
    const float ge = warp_sum_f32(
        g0*e0 + g1*e1 + g2*e2 + g3*e3 + g4*e4 + g5*e5 + g6*e6 + g7*e7
    );
    const float alpha = decay * ge * inv_s;

    if (need_dh) {
        const float dh0 = decay * g0 - alpha * e0, dh1 = decay * g1 - alpha * e1;
        const float dh2 = decay * g2 - alpha * e2, dh3 = decay * g3 - alpha * e3;
        const float dh4 = decay * g4 - alpha * e4, dh5 = decay * g5 - alpha * e5;
        const float dh6 = decay * g6 - alpha * e6, dh7 = decay * g7 - alpha * e7;
#if USE_BF16
        uint4 dhv;
        dhv.x = pack_bf16x2(dh0, dh1); dhv.y = pack_bf16x2(dh2, dh3);
        dhv.z = pack_bf16x2(dh4, dh5); dhv.w = pack_bf16x2(dh6, dh7);
        reinterpret_cast<uint4*>(dh + base)[lane] = dhv;
#else
        reinterpret_cast<float4*>(dh + base)[lane * 2] = make_float4(dh0, dh1, dh2, dh3);
        reinterpret_cast<float4*>(dh + base)[lane * 2 + 1] = make_float4(dh4, dh5, dh6, dh7);
#endif
    }

    if (need_de) {
        const float he = warp_sum_f32(
            h0*e0 + h1*e1 + h2*e2 + h3*e3 + h4*e4 + h5*e5 + h6*e6 + h7*e7
        );
        const float p = he * inv_s;
        const float c_e = 1.0f - decay * p;
        const float two_p = 2.0f * p;
        const float de0 = c_e * g0 - alpha * (h0 - two_p * e0);
        const float de1 = c_e * g1 - alpha * (h1 - two_p * e1);
        const float de2 = c_e * g2 - alpha * (h2 - two_p * e2);
        const float de3 = c_e * g3 - alpha * (h3 - two_p * e3);
        const float de4 = c_e * g4 - alpha * (h4 - two_p * e4);
        const float de5 = c_e * g5 - alpha * (h5 - two_p * e5);
        const float de6 = c_e * g6 - alpha * (h6 - two_p * e6);
        const float de7 = c_e * g7 - alpha * (h7 - two_p * e7);
#if USE_BF16
        uint4 dev;
        dev.x = pack_bf16x2(de0, de1); dev.y = pack_bf16x2(de2, de3);
        dev.z = pack_bf16x2(de4, de5); dev.w = pack_bf16x2(de6, de7);
        reinterpret_cast<uint4*>(de + base)[lane] = dev;
#else
        reinterpret_cast<float4*>(de + base)[lane * 2] = make_float4(de0, de1, de2, de3);
        reinterpret_cast<float4*>(de + base)[lane * 2 + 1] = make_float4(de4, de5, de6, de7);
#endif
    }
}

extern "C" __global__ __launch_bounds__(128) void anchor_orth_decay_bwd_generic_kernel(
    const scalar_t* __restrict__ e,
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ de,
    scalar_t* __restrict__ dh,
    int N,
    int D,
    float decay,
    float eps,
    int need_de,
    int need_dh
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * D;
    float e2 = 0.0f, he = 0.0f, ge = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float ev = load_scalar(e + base + i);
        const float hv = load_scalar(h + base + i);
        const float gv = load_scalar(dy + base + i);
        e2 += ev * ev;
        he += hv * ev;
        ge += gv * ev;
    }
    const float inv_s = 1.0f / (warp_sum_f32(e2) + eps);
    const float p = warp_sum_f32(he) * inv_s;
    const float alpha = decay * warp_sum_f32(ge) * inv_s;
    const float c_e = 1.0f - decay * p;
    const float two_p = 2.0f * p;

    for (int i = lane; i < D; i += 32) {
        const float ev = load_scalar(e + base + i);
        const float hv = load_scalar(h + base + i);
        const float gv = load_scalar(dy + base + i);
        if (need_dh) {
            store_scalar(dh + base + i, decay * gv - alpha * ev);
        }
        if (need_de) {
            store_scalar(de + base + i, c_e * gv - alpha * (hv - two_p * ev));
        }
    }
}

// 4.2 soft_floor_norm: x = (b ? a - b : a), y = x * rsqrt(mean(x^2) + floor)
extern "C" __global__ __launch_bounds__(128) void soft_floor_norm_fwd_d256_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd,
    int N,
    float floor_sq,
    int has_b
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    float x0, x1, x2, x3, x4, x5, x6, x7;
#if USE_BF16
    const uint4 av = reinterpret_cast<const uint4*>(a + base)[lane];
    x0 = __uint_as_float(av.x << 16); x1 = __uint_as_float(av.x & 0xFFFF0000u);
    x2 = __uint_as_float(av.y << 16); x3 = __uint_as_float(av.y & 0xFFFF0000u);
    x4 = __uint_as_float(av.z << 16); x5 = __uint_as_float(av.z & 0xFFFF0000u);
    x6 = __uint_as_float(av.w << 16); x7 = __uint_as_float(av.w & 0xFFFF0000u);
    if (has_b) {
        const uint4 bv = reinterpret_cast<const uint4*>(b + base)[lane];
        x0 -= __uint_as_float(bv.x << 16); x1 -= __uint_as_float(bv.x & 0xFFFF0000u);
        x2 -= __uint_as_float(bv.y << 16); x3 -= __uint_as_float(bv.y & 0xFFFF0000u);
        x4 -= __uint_as_float(bv.z << 16); x5 -= __uint_as_float(bv.z & 0xFFFF0000u);
        x6 -= __uint_as_float(bv.w << 16); x7 -= __uint_as_float(bv.w & 0xFFFF0000u);
    }
#else
    const float4 av0 = reinterpret_cast<const float4*>(a + base)[lane * 2];
    const float4 av1 = reinterpret_cast<const float4*>(a + base)[lane * 2 + 1];
    x0 = av0.x; x1 = av0.y; x2 = av0.z; x3 = av0.w;
    x4 = av1.x; x5 = av1.y; x6 = av1.z; x7 = av1.w;
    if (has_b) {
        const float4 bv0 = reinterpret_cast<const float4*>(b + base)[lane * 2];
        const float4 bv1 = reinterpret_cast<const float4*>(b + base)[lane * 2 + 1];
        x0 -= bv0.x; x1 -= bv0.y; x2 -= bv0.z; x3 -= bv0.w;
        x4 -= bv1.x; x5 -= bv1.y; x6 -= bv1.z; x7 -= bv1.w;
    }
#endif
    const float sq = warp_sum_f32(
        x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7
    );
    const float r = rsqrtf(sq * (1.0f / 256.0f) + floor_sq);
    if (lane == 0) rstd[row] = r;

#if USE_BF16
    uint4 ov;
    ov.x = pack_bf16x2(x0 * r, x1 * r); ov.y = pack_bf16x2(x2 * r, x3 * r);
    ov.z = pack_bf16x2(x4 * r, x5 * r); ov.w = pack_bf16x2(x6 * r, x7 * r);
    reinterpret_cast<uint4*>(out + base)[lane] = ov;
#else
    reinterpret_cast<float4*>(out + base)[lane * 2] = make_float4(x0*r, x1*r, x2*r, x3*r);
    reinterpret_cast<float4*>(out + base)[lane * 2 + 1] = make_float4(x4*r, x5*r, x6*r, x7*r);
#endif
}

extern "C" __global__ __launch_bounds__(128) void soft_floor_norm_fwd_generic_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd,
    int N,
    int D,
    float floor_sq,
    int has_b
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * D;
    float sq = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(a + base + i) - (has_b ? load_scalar(b + base + i) : 0.0f);
        sq += xv * xv;
    }
    const float r = rsqrtf(warp_sum_f32(sq) / (float)D + floor_sq);
    if (lane == 0) rstd[row] = r;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(a + base + i) - (has_b ? load_scalar(b + base + i) : 0.0f);
        store_scalar(out + base + i, xv * r);
    }
}

extern "C" __global__ __launch_bounds__(128) void soft_floor_norm_bwd_d256_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ da,
    scalar_t* __restrict__ db,
    int N,
    int has_b,
    int need_da,
    int need_db
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    const float r = rstd[row];
    float x0, x1, x2, x3, x4, x5, x6, x7;
    float g0, g1, g2, g3, g4, g5, g6, g7;
#if USE_BF16
    const uint4 av = reinterpret_cast<const uint4*>(a + base)[lane];
    x0 = __uint_as_float(av.x << 16); x1 = __uint_as_float(av.x & 0xFFFF0000u);
    x2 = __uint_as_float(av.y << 16); x3 = __uint_as_float(av.y & 0xFFFF0000u);
    x4 = __uint_as_float(av.z << 16); x5 = __uint_as_float(av.z & 0xFFFF0000u);
    x6 = __uint_as_float(av.w << 16); x7 = __uint_as_float(av.w & 0xFFFF0000u);
    if (has_b) {
        const uint4 bv = reinterpret_cast<const uint4*>(b + base)[lane];
        x0 -= __uint_as_float(bv.x << 16); x1 -= __uint_as_float(bv.x & 0xFFFF0000u);
        x2 -= __uint_as_float(bv.y << 16); x3 -= __uint_as_float(bv.y & 0xFFFF0000u);
        x4 -= __uint_as_float(bv.z << 16); x5 -= __uint_as_float(bv.z & 0xFFFF0000u);
        x6 -= __uint_as_float(bv.w << 16); x7 -= __uint_as_float(bv.w & 0xFFFF0000u);
    }
    const uint4 gv = reinterpret_cast<const uint4*>(dy + base)[lane];
    g0 = __uint_as_float(gv.x << 16); g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    g2 = __uint_as_float(gv.y << 16); g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    g4 = __uint_as_float(gv.z << 16); g5 = __uint_as_float(gv.z & 0xFFFF0000u);
    g6 = __uint_as_float(gv.w << 16); g7 = __uint_as_float(gv.w & 0xFFFF0000u);
#else
    const float4 av0 = reinterpret_cast<const float4*>(a + base)[lane * 2];
    const float4 av1 = reinterpret_cast<const float4*>(a + base)[lane * 2 + 1];
    x0 = av0.x; x1 = av0.y; x2 = av0.z; x3 = av0.w;
    x4 = av1.x; x5 = av1.y; x6 = av1.z; x7 = av1.w;
    if (has_b) {
        const float4 bv0 = reinterpret_cast<const float4*>(b + base)[lane * 2];
        const float4 bv1 = reinterpret_cast<const float4*>(b + base)[lane * 2 + 1];
        x0 -= bv0.x; x1 -= bv0.y; x2 -= bv0.z; x3 -= bv0.w;
        x4 -= bv1.x; x5 -= bv1.y; x6 -= bv1.z; x7 -= bv1.w;
    }
    const float4 gv0 = reinterpret_cast<const float4*>(dy + base)[lane * 2];
    const float4 gv1 = reinterpret_cast<const float4*>(dy + base)[lane * 2 + 1];
    g0 = gv0.x; g1 = gv0.y; g2 = gv0.z; g3 = gv0.w;
    g4 = gv1.x; g5 = gv1.y; g6 = gv1.z; g7 = gv1.w;
#endif
    const float gx = warp_sum_f32(
        g0*x0 + g1*x1 + g2*x2 + g3*x3 + g4*x4 + g5*x5 + g6*x6 + g7*x7
    );
    const float coeff = (r * r * gx) * (1.0f / 256.0f);
    const float dx0 = r * (g0 - coeff * x0), dx1 = r * (g1 - coeff * x1);
    const float dx2 = r * (g2 - coeff * x2), dx3 = r * (g3 - coeff * x3);
    const float dx4 = r * (g4 - coeff * x4), dx5 = r * (g5 - coeff * x5);
    const float dx6 = r * (g6 - coeff * x6), dx7 = r * (g7 - coeff * x7);

    if (need_da) {
#if USE_BF16
        uint4 ov;
        ov.x = pack_bf16x2(dx0, dx1); ov.y = pack_bf16x2(dx2, dx3);
        ov.z = pack_bf16x2(dx4, dx5); ov.w = pack_bf16x2(dx6, dx7);
        reinterpret_cast<uint4*>(da + base)[lane] = ov;
#else
        reinterpret_cast<float4*>(da + base)[lane * 2] = make_float4(dx0, dx1, dx2, dx3);
        reinterpret_cast<float4*>(da + base)[lane * 2 + 1] = make_float4(dx4, dx5, dx6, dx7);
#endif
    }
    if (need_db) {
#if USE_BF16
        uint4 ov;
        ov.x = pack_bf16x2(-dx0, -dx1); ov.y = pack_bf16x2(-dx2, -dx3);
        ov.z = pack_bf16x2(-dx4, -dx5); ov.w = pack_bf16x2(-dx6, -dx7);
        reinterpret_cast<uint4*>(db + base)[lane] = ov;
#else
        reinterpret_cast<float4*>(db + base)[lane * 2] = make_float4(-dx0, -dx1, -dx2, -dx3);
        reinterpret_cast<float4*>(db + base)[lane * 2 + 1] = make_float4(-dx4, -dx5, -dx6, -dx7);
#endif
    }
}

extern "C" __global__ __launch_bounds__(128) void soft_floor_norm_bwd_generic_kernel(
    const scalar_t* __restrict__ a,
    const scalar_t* __restrict__ b,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ da,
    scalar_t* __restrict__ db,
    int N,
    int D,
    int has_b,
    int need_da,
    int need_db
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * D;
    const float r = rstd[row];
    float gx = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(a + base + i) - (has_b ? load_scalar(b + base + i) : 0.0f);
        gx += load_scalar(dy + base + i) * xv;
    }
    const float coeff = (r * r * warp_sum_f32(gx)) / (float)D;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(a + base + i) - (has_b ? load_scalar(b + base + i) : 0.0f);
        const float dxv = r * (load_scalar(dy + base + i) - coeff * xv);
        if (need_da) store_scalar(da + base + i, dxv);
        if (need_db) store_scalar(db + base + i, -dxv);
    }
}

// 4.3 InfiLoop _post_core: infi_norm(z) -> infi_scorer -> tanh/exp -> h_new, delta_h, D_new
extern "C" __global__ __launch_bounds__(128) void infiloop_post_core_fwd_d256_kernel(
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ h,
    const float* __restrict__ D_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ scorer_w,
    const float* __restrict__ scorer_b,
    scalar_t* __restrict__ h_new,
    scalar_t* __restrict__ delta_h,
    float* __restrict__ D_new,
    float* __restrict__ rstd_out,
    float* __restrict__ raw_nb_out,
    float* __restrict__ er_out,
    float* __restrict__ gam_out,
    int N,
    float infi_beta,
    float eps,
    float init_scale,
    int infi_unit_d1,
    int is_first,
    int has_bias
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    float z0, z1, z2, z3, z4, z5, z6, z7;
    float h0, h1, h2, h3, h4, h5, h6, h7;
#if USE_BF16
    const uint4 zv = reinterpret_cast<const uint4*>(z + base)[lane];
    z0 = __uint_as_float(zv.x << 16); z1 = __uint_as_float(zv.x & 0xFFFF0000u);
    z2 = __uint_as_float(zv.y << 16); z3 = __uint_as_float(zv.y & 0xFFFF0000u);
    z4 = __uint_as_float(zv.z << 16); z5 = __uint_as_float(zv.z & 0xFFFF0000u);
    z6 = __uint_as_float(zv.w << 16); z7 = __uint_as_float(zv.w & 0xFFFF0000u);
    const uint4 hv = reinterpret_cast<const uint4*>(h + base)[lane];
    h0 = __uint_as_float(hv.x << 16); h1 = __uint_as_float(hv.x & 0xFFFF0000u);
    h2 = __uint_as_float(hv.y << 16); h3 = __uint_as_float(hv.y & 0xFFFF0000u);
    h4 = __uint_as_float(hv.z << 16); h5 = __uint_as_float(hv.z & 0xFFFF0000u);
    h6 = __uint_as_float(hv.w << 16); h7 = __uint_as_float(hv.w & 0xFFFF0000u);
#else
    const float4 zv0 = reinterpret_cast<const float4*>(z + base)[lane * 2];
    const float4 zv1 = reinterpret_cast<const float4*>(z + base)[lane * 2 + 1];
    z0 = zv0.x; z1 = zv0.y; z2 = zv0.z; z3 = zv0.w;
    z4 = zv1.x; z5 = zv1.y; z6 = zv1.z; z7 = zv1.w;
    const float4 hv0 = reinterpret_cast<const float4*>(h + base)[lane * 2];
    const float4 hv1 = reinterpret_cast<const float4*>(h + base)[lane * 2 + 1];
    h0 = hv0.x; h1 = hv0.y; h2 = hv0.z; h3 = hv0.w;
    h4 = hv1.x; h5 = hv1.y; h6 = hv1.z; h7 = hv1.w;
#endif
    const float sq = warp_sum_f32(
        z0*z0 + z1*z1 + z2*z2 + z3*z3 + z4*z4 + z5*z5 + z6*z6 + z7*z7
    );
    const float r = rsqrtf(sq * (1.0f / 256.0f) + eps);

    const float4 nw0 = reinterpret_cast<const float4*>(norm_w)[lane * 2];
    const float4 nw1 = reinterpret_cast<const float4*>(norm_w)[lane * 2 + 1];
    const float4 sw0 = reinterpret_cast<const float4*>(scorer_w)[lane * 2];
    const float4 sw1 = reinterpret_cast<const float4*>(scorer_w)[lane * 2 + 1];

    const float raw_nb = warp_sum_f32(
        (z0 * r * (init_scale + nw0.x)) * sw0.x + (z1 * r * (init_scale + nw0.y)) * sw0.y +
        (z2 * r * (init_scale + nw0.z)) * sw0.z + (z3 * r * (init_scale + nw0.w)) * sw0.w +
        (z4 * r * (init_scale + nw1.x)) * sw1.x + (z5 * r * (init_scale + nw1.y)) * sw1.y +
        (z6 * r * (init_scale + nw1.z)) * sw1.z + (z7 * r * (init_scale + nw1.w)) * sw1.w
    );
    const float raw_s = raw_nb + (has_bias ? scorer_b[0] : 0.0f);
    const float s_r = infi_unit_d1 ? tanhf(raw_s) : (2.0f * tanhf(0.5f * raw_s));
    const float e_r = expf(s_r);

    float d_new_val, gam;
    if (is_first) {
        d_new_val = infi_unit_d1 ? 1.0f : e_r;
        gam = 1.0f;
    } else {
        d_new_val = infi_beta * D_in[row] + e_r;
        gam = e_r / d_new_val;
    }
    if (lane == 0) {
        D_new[row] = d_new_val;
        rstd_out[row] = r;
        raw_nb_out[row] = raw_nb;
        er_out[row] = e_r;
        gam_out[row] = gam;
    }

    float hn0, hn1, hn2, hn3, hn4, hn5, hn6, hn7;
    if (is_first) {
        hn0 = z0; hn1 = z1; hn2 = z2; hn3 = z3;
        hn4 = z4; hn5 = z5; hn6 = z6; hn7 = z7;
    } else {
        hn0 = h0 + gam * (z0 - h0); hn1 = h1 + gam * (z1 - h1);
        hn2 = h2 + gam * (z2 - h2); hn3 = h3 + gam * (z3 - h3);
        hn4 = h4 + gam * (z4 - h4); hn5 = h5 + gam * (z5 - h5);
        hn6 = h6 + gam * (z6 - h6); hn7 = h7 + gam * (z7 - h7);
    }

#if USE_BF16
    uint4 hnv;
    hnv.x = pack_bf16x2(hn0, hn1); hnv.y = pack_bf16x2(hn2, hn3);
    hnv.z = pack_bf16x2(hn4, hn5); hnv.w = pack_bf16x2(hn6, hn7);
    reinterpret_cast<uint4*>(h_new + base)[lane] = hnv;

    // 对齐 loop_omni: delta_h = h_new - h (h_new 已量化至 bf16)
    const float q0 = __uint_as_float(hnv.x << 16) - h0;
    const float q1 = __uint_as_float(hnv.x & 0xFFFF0000u) - h1;
    const float q2 = __uint_as_float(hnv.y << 16) - h2;
    const float q3 = __uint_as_float(hnv.y & 0xFFFF0000u) - h3;
    const float q4 = __uint_as_float(hnv.z << 16) - h4;
    const float q5 = __uint_as_float(hnv.z & 0xFFFF0000u) - h5;
    const float q6 = __uint_as_float(hnv.w << 16) - h6;
    const float q7 = __uint_as_float(hnv.w & 0xFFFF0000u) - h7;
    uint4 dhv;
    dhv.x = pack_bf16x2(q0, q1); dhv.y = pack_bf16x2(q2, q3);
    dhv.z = pack_bf16x2(q4, q5); dhv.w = pack_bf16x2(q6, q7);
    reinterpret_cast<uint4*>(delta_h + base)[lane] = dhv;
#else
    reinterpret_cast<float4*>(h_new + base)[lane * 2] = make_float4(hn0, hn1, hn2, hn3);
    reinterpret_cast<float4*>(h_new + base)[lane * 2 + 1] = make_float4(hn4, hn5, hn6, hn7);
    reinterpret_cast<float4*>(delta_h + base)[lane * 2] = make_float4(hn0 - h0, hn1 - h1, hn2 - h2, hn3 - h3);
    reinterpret_cast<float4*>(delta_h + base)[lane * 2 + 1] = make_float4(hn4 - h4, hn5 - h5, hn6 - h6, hn7 - h7);
#endif
}

extern "C" __global__ __launch_bounds__(128) void infiloop_post_core_fwd_generic_kernel(
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ h,
    const float* __restrict__ D_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ scorer_w,
    const float* __restrict__ scorer_b,
    scalar_t* __restrict__ h_new,
    scalar_t* __restrict__ delta_h,
    float* __restrict__ D_new,
    float* __restrict__ rstd_out,
    float* __restrict__ raw_nb_out,
    float* __restrict__ er_out,
    float* __restrict__ gam_out,
    int N,
    int D,
    float infi_beta,
    float eps,
    float init_scale,
    int infi_unit_d1,
    int is_first,
    int has_bias
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * D;
    float sq = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float zv = load_scalar(z + base + i);
        sq += zv * zv;
    }
    const float r = rsqrtf(warp_sum_f32(sq) / (float)D + eps);
    float raw_acc = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float zv = load_scalar(z + base + i);
        raw_acc += (zv * r * (init_scale + norm_w[i])) * scorer_w[i];
    }
    const float raw_nb = warp_sum_f32(raw_acc);
    const float raw_s = raw_nb + (has_bias ? scorer_b[0] : 0.0f);
    const float s_r = infi_unit_d1 ? tanhf(raw_s) : (2.0f * tanhf(0.5f * raw_s));
    const float e_r = expf(s_r);

    float d_new_val, gam;
    if (is_first) {
        d_new_val = infi_unit_d1 ? 1.0f : e_r;
        gam = 1.0f;
    } else {
        d_new_val = infi_beta * D_in[row] + e_r;
        gam = e_r / d_new_val;
    }
    if (lane == 0) {
        D_new[row] = d_new_val;
        rstd_out[row] = r;
        raw_nb_out[row] = raw_nb;
        er_out[row] = e_r;
        gam_out[row] = gam;
    }

    for (int i = lane; i < D; i += 32) {
        const float zv = load_scalar(z + base + i);
        const float hv = load_scalar(h + base + i);
        const float hnv = is_first ? zv : (hv + gam * (zv - hv));
#if USE_BF16
        const unsigned short hn_q = f32_to_bf16(hnv);
        h_new[base + i] = hn_q;
        store_scalar(delta_h + base + i, bf16_to_f32(hn_q) - hv);
#else
        h_new[base + i] = hnv;
        delta_h[base + i] = hnv - hv;
#endif
    }
}

extern "C" __global__ __launch_bounds__(128) void infiloop_post_core_bwd_d256_kernel(
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ h,
    const float* __restrict__ norm_w,
    const float* __restrict__ scorer_w,
    const float* __restrict__ scorer_b,
    const float* __restrict__ rstd,
    const float* __restrict__ raw_nb_buf,
    const float* __restrict__ er_buf,
    const float* __restrict__ gam_buf,
    const float* __restrict__ D_new_buf,
    const scalar_t* __restrict__ grad_h_new,
    const scalar_t* __restrict__ grad_delta_h,
    const float* __restrict__ grad_D_new,
    scalar_t* __restrict__ dz,
    scalar_t* __restrict__ dh,
    float* __restrict__ dD_in,
    float* __restrict__ dw_part,
    float* __restrict__ dv_part,
    float* __restrict__ db_part,
    int N,
    float infi_beta,
    float init_scale,
    int infi_unit_d1,
    int is_first,
    int has_bias,
    int flags
) {
    // flags bitmask: 0=has_ghn, 1=has_gdh, 2=has_gD, 3=need_dz, 4=need_dh, 5=need_dD, 6=need_dw, 7=need_dv, 8=need_db
    const int has_ghn = (flags >> 0) & 1;
    const int has_gdh = (flags >> 1) & 1;
    const int has_gD  = (flags >> 2) & 1;
    const int need_dz = (flags >> 3) & 1;
    const int need_dh = (flags >> 4) & 1;
    const int need_dD = (flags >> 5) & 1;
    const int need_dw = (flags >> 6) & 1;
    const int need_dv = (flags >> 7) & 1;
    const int need_db = (flags >> 8) & 1;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4 nw0 = reinterpret_cast<const float4*>(norm_w)[lane * 2];
    const float4 nw1 = reinterpret_cast<const float4*>(norm_w)[lane * 2 + 1];
    const float gw0 = init_scale + nw0.x, gw1 = init_scale + nw0.y;
    const float gw2 = init_scale + nw0.z, gw3 = init_scale + nw0.w;
    const float gw4 = init_scale + nw1.x, gw5 = init_scale + nw1.y;
    const float gw6 = init_scale + nw1.z, gw7 = init_scale + nw1.w;

    const float4 sw0 = reinterpret_cast<const float4*>(scorer_w)[lane * 2];
    const float4 sw1 = reinterpret_cast<const float4*>(scorer_w)[lane * 2 + 1];
    const float v0 = sw0.x, v1 = sw0.y, v2 = sw0.z, v3 = sw0.w;
    const float v4 = sw1.x, v5 = sw1.y, v6 = sw1.z, v7 = sw1.w;

    const float b_val = has_bias ? scorer_b[0] : 0.0f;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f, dv2 = 0.0f, dv3 = 0.0f;
    float dv4 = 0.0f, dv5 = 0.0f, dv6 = 0.0f, dv7 = 0.0f;
    float db_acc = 0.0f;

    const int stride_rows = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride_rows) {
        const long long base = (long long)row * 256;
        float z0, z1, z2, z3, z4, z5, z6, z7;
        float h0, h1, h2, h3, h4, h5, h6, h7;
        float gy0 = 0.0f, gy1 = 0.0f, gy2 = 0.0f, gy3 = 0.0f;
        float gy4 = 0.0f, gy5 = 0.0f, gy6 = 0.0f, gy7 = 0.0f;
        float gd0 = 0.0f, gd1 = 0.0f, gd2 = 0.0f, gd3 = 0.0f;
        float gd4 = 0.0f, gd5 = 0.0f, gd6 = 0.0f, gd7 = 0.0f;
#if USE_BF16
        const uint4 zv = reinterpret_cast<const uint4*>(z + base)[lane];
        z0 = __uint_as_float(zv.x << 16); z1 = __uint_as_float(zv.x & 0xFFFF0000u);
        z2 = __uint_as_float(zv.y << 16); z3 = __uint_as_float(zv.y & 0xFFFF0000u);
        z4 = __uint_as_float(zv.z << 16); z5 = __uint_as_float(zv.z & 0xFFFF0000u);
        z6 = __uint_as_float(zv.w << 16); z7 = __uint_as_float(zv.w & 0xFFFF0000u);
        const uint4 hv = reinterpret_cast<const uint4*>(h + base)[lane];
        h0 = __uint_as_float(hv.x << 16); h1 = __uint_as_float(hv.x & 0xFFFF0000u);
        h2 = __uint_as_float(hv.y << 16); h3 = __uint_as_float(hv.y & 0xFFFF0000u);
        h4 = __uint_as_float(hv.z << 16); h5 = __uint_as_float(hv.z & 0xFFFF0000u);
        h6 = __uint_as_float(hv.w << 16); h7 = __uint_as_float(hv.w & 0xFFFF0000u);
        if (has_ghn) {
            const uint4 gv = reinterpret_cast<const uint4*>(grad_h_new + base)[lane];
            gy0 = __uint_as_float(gv.x << 16); gy1 = __uint_as_float(gv.x & 0xFFFF0000u);
            gy2 = __uint_as_float(gv.y << 16); gy3 = __uint_as_float(gv.y & 0xFFFF0000u);
            gy4 = __uint_as_float(gv.z << 16); gy5 = __uint_as_float(gv.z & 0xFFFF0000u);
            gy6 = __uint_as_float(gv.w << 16); gy7 = __uint_as_float(gv.w & 0xFFFF0000u);
        }
        if (has_gdh) {
            const uint4 dv = reinterpret_cast<const uint4*>(grad_delta_h + base)[lane];
            gd0 = __uint_as_float(dv.x << 16); gd1 = __uint_as_float(dv.x & 0xFFFF0000u);
            gd2 = __uint_as_float(dv.y << 16); gd3 = __uint_as_float(dv.y & 0xFFFF0000u);
            gd4 = __uint_as_float(dv.z << 16); gd5 = __uint_as_float(dv.z & 0xFFFF0000u);
            gd6 = __uint_as_float(dv.w << 16); gd7 = __uint_as_float(dv.w & 0xFFFF0000u);
        }
#else
        const float4 zv0 = reinterpret_cast<const float4*>(z + base)[lane * 2];
        const float4 zv1 = reinterpret_cast<const float4*>(z + base)[lane * 2 + 1];
        z0 = zv0.x; z1 = zv0.y; z2 = zv0.z; z3 = zv0.w;
        z4 = zv1.x; z5 = zv1.y; z6 = zv1.z; z7 = zv1.w;
        const float4 hv0 = reinterpret_cast<const float4*>(h + base)[lane * 2];
        const float4 hv1 = reinterpret_cast<const float4*>(h + base)[lane * 2 + 1];
        h0 = hv0.x; h1 = hv0.y; h2 = hv0.z; h3 = hv0.w;
        h4 = hv1.x; h5 = hv1.y; h6 = hv1.z; h7 = hv1.w;
        if (has_ghn) {
            const float4 gv0 = reinterpret_cast<const float4*>(grad_h_new + base)[lane * 2];
            const float4 gv1 = reinterpret_cast<const float4*>(grad_h_new + base)[lane * 2 + 1];
            gy0 = gv0.x; gy1 = gv0.y; gy2 = gv0.z; gy3 = gv0.w;
            gy4 = gv1.x; gy5 = gv1.y; gy6 = gv1.z; gy7 = gv1.w;
        }
        if (has_gdh) {
            const float4 dv0 = reinterpret_cast<const float4*>(grad_delta_h + base)[lane * 2];
            const float4 dv1 = reinterpret_cast<const float4*>(grad_delta_h + base)[lane * 2 + 1];
            gd0 = dv0.x; gd1 = dv0.y; gd2 = dv0.z; gd3 = dv0.w;
            gd4 = dv1.x; gd5 = dv1.y; gd6 = dv1.z; gd7 = dv1.w;
        }
#endif
        gy0 += gd0; gy1 += gd1; gy2 += gd2; gy3 += gd3;
        gy4 += gd4; gy5 += gd5; gy6 += gd6; gy7 += gd7;

        const float r = rstd[row];
        const float raw_nb = raw_nb_buf[row];
        const float er = er_buf[row];
        const float gam = gam_buf[row];
        const float dnew = D_new_buf[row];
        const float gD = has_gD ? grad_D_new[row] : 0.0f;

        float dgam = 0.0f;
        if (!is_first) {
            dgam = warp_sum_f32(
                gy0 * (z0 - h0) + gy1 * (z1 - h1) + gy2 * (z2 - h2) + gy3 * (z3 - h3) +
                gy4 * (z4 - h4) + gy5 * (z5 - h5) + gy6 * (z6 - h6) + gy7 * (z7 - h7)
            );
        }

        const float raw_s = raw_nb + b_val;
        float ds_draw;
        if (infi_unit_d1) {
            const float sr = tanhf(raw_s);
            ds_draw = 1.0f - sr * sr;
        } else {
            const float tv = tanhf(0.5f * raw_s);
            ds_draw = 1.0f - tv * tv;
        }

        float draw, dD_val, mix_z, mix_h;
        if (is_first) {
            draw = infi_unit_d1 ? 0.0f : (gD * er * ds_draw);
            dD_val = 0.0f;
            mix_z = 1.0f;
            mix_h = 0.0f;
        } else {
            draw = (gD * er + gam * (1.0f - gam) * dgam) * ds_draw;
            dD_val = infi_beta * (gD - (gam / dnew) * dgam);
            mix_z = gam;
            mix_h = 1.0f - gam;
        }

        if (need_dD && lane == 0) dD_in[row] = dD_val;
        if (need_db && lane == 0) db_acc += draw;

        const float zh0 = z0 * r, zh1 = z1 * r, zh2 = z2 * r, zh3 = z3 * r;
        const float zh4 = z4 * r, zh5 = z5 * r, zh6 = z6 * r, zh7 = z7 * r;

        if (need_dw) {
            dw0 += draw * v0 * zh0; dw1 += draw * v1 * zh1;
            dw2 += draw * v2 * zh2; dw3 += draw * v3 * zh3;
            dw4 += draw * v4 * zh4; dw5 += draw * v5 * zh5;
            dw6 += draw * v6 * zh6; dw7 += draw * v7 * zh7;
        }
        if (need_dv) {
            dv0 += draw * zh0 * gw0; dv1 += draw * zh1 * gw1;
            dv2 += draw * zh2 * gw2; dv3 += draw * zh3 * gw3;
            dv4 += draw * zh4 * gw4; dv5 += draw * zh5 * gw5;
            dv6 += draw * zh6 * gw6; dv7 += draw * zh7 * gw7;
        }
        if (need_dz) {
            const float mr = raw_nb * (1.0f / 256.0f);
            const float rd = r * draw;
            const float dz0 = mix_z * gy0 + rd * (v0 * gw0 - zh0 * mr);
            const float dz1 = mix_z * gy1 + rd * (v1 * gw1 - zh1 * mr);
            const float dz2 = mix_z * gy2 + rd * (v2 * gw2 - zh2 * mr);
            const float dz3 = mix_z * gy3 + rd * (v3 * gw3 - zh3 * mr);
            const float dz4 = mix_z * gy4 + rd * (v4 * gw4 - zh4 * mr);
            const float dz5 = mix_z * gy5 + rd * (v5 * gw5 - zh5 * mr);
            const float dz6 = mix_z * gy6 + rd * (v6 * gw6 - zh6 * mr);
            const float dz7 = mix_z * gy7 + rd * (v7 * gw7 - zh7 * mr);
#if USE_BF16
            uint4 dzv;
            dzv.x = pack_bf16x2(dz0, dz1); dzv.y = pack_bf16x2(dz2, dz3);
            dzv.z = pack_bf16x2(dz4, dz5); dzv.w = pack_bf16x2(dz6, dz7);
            reinterpret_cast<uint4*>(dz + base)[lane] = dzv;
#else
            reinterpret_cast<float4*>(dz + base)[lane * 2] = make_float4(dz0, dz1, dz2, dz3);
            reinterpret_cast<float4*>(dz + base)[lane * 2 + 1] = make_float4(dz4, dz5, dz6, dz7);
#endif
        }
        if (need_dh) {
            const float dh0 = mix_h * gy0 - gd0, dh1 = mix_h * gy1 - gd1;
            const float dh2 = mix_h * gy2 - gd2, dh3 = mix_h * gy3 - gd3;
            const float dh4 = mix_h * gy4 - gd4, dh5 = mix_h * gy5 - gd5;
            const float dh6 = mix_h * gy6 - gd6, dh7 = mix_h * gy7 - gd7;
#if USE_BF16
            uint4 dhv;
            dhv.x = pack_bf16x2(dh0, dh1); dhv.y = pack_bf16x2(dh2, dh3);
            dhv.z = pack_bf16x2(dh4, dh5); dhv.w = pack_bf16x2(dh6, dh7);
            reinterpret_cast<uint4*>(dh + base)[lane] = dhv;
#else
            reinterpret_cast<float4*>(dh + base)[lane * 2] = make_float4(dh0, dh1, dh2, dh3);
            reinterpret_cast<float4*>(dh + base)[lane * 2 + 1] = make_float4(dh4, dh5, dh6, dh7);
#endif
        }
    }

    __shared__ float sh_red[4][256];
    const int col = lane * 8;
    if (need_dw) {
        sh_red[warp][col + 0] = dw0; sh_red[warp][col + 1] = dw1;
        sh_red[warp][col + 2] = dw2; sh_red[warp][col + 3] = dw3;
        sh_red[warp][col + 4] = dw4; sh_red[warp][col + 5] = dw5;
        sh_red[warp][col + 6] = dw6; sh_red[warp][col + 7] = dw7;
        __syncthreads();
        if (warp == 0) {
            float* out_w = dw_part + (long long)blockIdx.x * 256 + col;
            out_w[0] = sh_red[0][col + 0] + sh_red[1][col + 0] + sh_red[2][col + 0] + sh_red[3][col + 0];
            out_w[1] = sh_red[0][col + 1] + sh_red[1][col + 1] + sh_red[2][col + 1] + sh_red[3][col + 1];
            out_w[2] = sh_red[0][col + 2] + sh_red[1][col + 2] + sh_red[2][col + 2] + sh_red[3][col + 2];
            out_w[3] = sh_red[0][col + 3] + sh_red[1][col + 3] + sh_red[2][col + 3] + sh_red[3][col + 3];
            out_w[4] = sh_red[0][col + 4] + sh_red[1][col + 4] + sh_red[2][col + 4] + sh_red[3][col + 4];
            out_w[5] = sh_red[0][col + 5] + sh_red[1][col + 5] + sh_red[2][col + 5] + sh_red[3][col + 5];
            out_w[6] = sh_red[0][col + 6] + sh_red[1][col + 6] + sh_red[2][col + 6] + sh_red[3][col + 6];
            out_w[7] = sh_red[0][col + 7] + sh_red[1][col + 7] + sh_red[2][col + 7] + sh_red[3][col + 7];
        }
        __syncthreads();
    }
    if (need_dv) {
        sh_red[warp][col + 0] = dv0; sh_red[warp][col + 1] = dv1;
        sh_red[warp][col + 2] = dv2; sh_red[warp][col + 3] = dv3;
        sh_red[warp][col + 4] = dv4; sh_red[warp][col + 5] = dv5;
        sh_red[warp][col + 6] = dv6; sh_red[warp][col + 7] = dv7;
        __syncthreads();
        if (warp == 0) {
            float* out_v = dv_part + (long long)blockIdx.x * 256 + col;
            out_v[0] = sh_red[0][col + 0] + sh_red[1][col + 0] + sh_red[2][col + 0] + sh_red[3][col + 0];
            out_v[1] = sh_red[0][col + 1] + sh_red[1][col + 1] + sh_red[2][col + 1] + sh_red[3][col + 1];
            out_v[2] = sh_red[0][col + 2] + sh_red[1][col + 2] + sh_red[2][col + 2] + sh_red[3][col + 2];
            out_v[3] = sh_red[0][col + 3] + sh_red[1][col + 3] + sh_red[2][col + 3] + sh_red[3][col + 3];
            out_v[4] = sh_red[0][col + 4] + sh_red[1][col + 4] + sh_red[2][col + 4] + sh_red[3][col + 4];
            out_v[5] = sh_red[0][col + 5] + sh_red[1][col + 5] + sh_red[2][col + 5] + sh_red[3][col + 5];
            out_v[6] = sh_red[0][col + 6] + sh_red[1][col + 6] + sh_red[2][col + 6] + sh_red[3][col + 6];
            out_v[7] = sh_red[0][col + 7] + sh_red[1][col + 7] + sh_red[2][col + 7] + sh_red[3][col + 7];
        }
        __syncthreads();
    }
    if (need_db) {
        if (lane == 0) sh_red[warp][0] = db_acc;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            db_part[blockIdx.x] = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void infiloop_post_core_bwd_generic_kernel(
    const scalar_t* __restrict__ z,
    const scalar_t* __restrict__ h,
    const float* __restrict__ norm_w,
    const float* __restrict__ scorer_w,
    const float* __restrict__ scorer_b,
    const float* __restrict__ rstd,
    const float* __restrict__ raw_nb_buf,
    const float* __restrict__ er_buf,
    const float* __restrict__ gam_buf,
    const float* __restrict__ D_new_buf,
    const scalar_t* __restrict__ grad_h_new,
    const scalar_t* __restrict__ grad_delta_h,
    const float* __restrict__ grad_D_new,
    scalar_t* __restrict__ dz,
    scalar_t* __restrict__ dh,
    float* __restrict__ dD_in,
    float* __restrict__ dw_part,
    float* __restrict__ dv_part,
    float* __restrict__ db_part,
    int N,
    int D,
    float infi_beta,
    float init_scale,
    int infi_unit_d1,
    int is_first,
    int has_bias,
    int flags
) {
    const int has_ghn = (flags >> 0) & 1;
    const int has_gdh = (flags >> 1) & 1;
    const int has_gD  = (flags >> 2) & 1;
    const int need_dz = (flags >> 3) & 1;
    const int need_dh = (flags >> 4) & 1;
    const int need_dD = (flags >> 5) & 1;
    const int need_dw = (flags >> 6) & 1;
    const int need_dv = (flags >> 7) & 1;
    const int need_db = (flags >> 8) & 1;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float b_val = has_bias ? scorer_b[0] : 0.0f;
    const float inv_D = 1.0f / (float)D;

    float* dw_blk = need_dw ? (dw_part + (long long)blockIdx.x * D) : nullptr;
    float* dv_blk = need_dv ? (dv_part + (long long)blockIdx.x * D) : nullptr;
    if (need_dw) {
        for (int i = tid; i < D; i += 256) dw_blk[i] = 0.0f;
    }
    if (need_dv) {
        for (int i = tid; i < D; i += 256) dv_blk[i] = 0.0f;
    }
    float db_acc = 0.0f;
    __shared__ float sh_dot[8];
    __shared__ float sh_dgam;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long base = (long long)row * D;
        const float r = rstd[row];
        const float raw_nb = raw_nb_buf[row];
        const float er = er_buf[row];
        const float gam = gam_buf[row];
        const float dnew = D_new_buf[row];
        const float gD = has_gD ? grad_D_new[row] : 0.0f;

        float dgam = 0.0f;
        if (!is_first) {
            float acc = 0.0f;
            for (int i = tid; i < D; i += 256) {
                const float zv = load_scalar(z + base + i);
                const float hv = load_scalar(h + base + i);
                const float ghn = has_ghn ? load_scalar(grad_h_new + base + i) : 0.0f;
                const float gdh = has_gdh ? load_scalar(grad_delta_h + base + i) : 0.0f;
                acc += (ghn + gdh) * (zv - hv);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) sh_dot[warp] = acc;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 8) ? sh_dot[lane] : 0.0f;
                tot += __shfl_xor_sync(0xffffffffu, tot, 4);
                tot += __shfl_xor_sync(0xffffffffu, tot, 2);
                tot += __shfl_xor_sync(0xffffffffu, tot, 1);
                if (lane == 0) sh_dgam = tot;
            }
            __syncthreads();
            dgam = sh_dgam;
        }

        const float raw_s = raw_nb + b_val;
        float ds_draw;
        if (infi_unit_d1) {
            const float sr = tanhf(raw_s);
            ds_draw = 1.0f - sr * sr;
        } else {
            const float tv = tanhf(0.5f * raw_s);
            ds_draw = 1.0f - tv * tv;
        }

        float draw, dD_val, mix_z, mix_h;
        if (is_first) {
            draw = infi_unit_d1 ? 0.0f : (gD * er * ds_draw);
            dD_val = 0.0f;
            mix_z = 1.0f;
            mix_h = 0.0f;
        } else {
            draw = (gD * er + gam * (1.0f - gam) * dgam) * ds_draw;
            dD_val = infi_beta * (gD - (gam / dnew) * dgam);
            mix_z = gam;
            mix_h = 1.0f - gam;
        }

        if (need_dD && tid == 0) dD_in[row] = dD_val;
        if (need_db && tid == 0) db_acc += draw;

        const float mr = raw_nb * inv_D;
        const float rd = r * draw;
        for (int i = tid; i < D; i += 256) {
            const float zv = load_scalar(z + base + i);
            const float ghn = has_ghn ? load_scalar(grad_h_new + base + i) : 0.0f;
            const float gdh = has_gdh ? load_scalar(grad_delta_h + base + i) : 0.0f;
            const float gy = ghn + gdh;
            const float zh = zv * r;
            const float gw = init_scale + norm_w[i];
            const float sv = scorer_w[i];
            if (need_dw) dw_blk[i] += draw * sv * zh;
            if (need_dv) dv_blk[i] += draw * zh * gw;
            if (need_dz) store_scalar(dz + base + i, mix_z * gy + rd * (sv * gw - zh * mr));
            if (need_dh) store_scalar(dh + base + i, mix_h * gy - gdh);
        }
    }

    if (need_db && tid == 0) {
        db_part[blockIdx.x] = db_acc;
    }
}

extern "C" __global__ __launch_bounds__(256) void infiloop_reduce_part_kernel(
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
# 5. NorMuon 融合优化器核（Momentum+Pack 与 RowVar+Renorm+CWD 零中间落盘）
# ---------------------------------------------------------------------------

_NORMUON_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// 5.1 融合梯度缩放 + 动量更新 + Nesterov + 可选转置打包至 m_cat（消 ms 97.5 MiB 临时张量）
extern "C" __global__ __launch_bounds__(256) void normuon_mom_pack_kernel(
    const uptr_t* __restrict__ g_ptrs,
    const uptr_t* __restrict__ buf_ptrs,
    scalar_t* __restrict__ m_cat,
    const float* __restrict__ grad_scale_ptr,
    int r_dim,
    int c_dim,
    int n_non,
    int n_total,
    float mom
) {
    const int mat_idx = blockIdx.x;
    if (mat_idx >= n_total) return;

    const float* g_mat = reinterpret_cast<const float*>(g_ptrs[mat_idx]);
    float* b_mat = reinterpret_cast<float*>(buf_ptrs[mat_idx]);
    scalar_t* m_out = m_cat + (long long)mat_idx * r_dim * c_dim;
    const float gs = (grad_scale_ptr != nullptr) ? grad_scale_ptr[0] : 1.0f;
    const float one_m = 1.0f - mom;
    const int total = r_dim * c_dim;

    if (mat_idx < n_non) {
        // 非转置 [r_dim, c_dim] -> [r_dim, c_dim]
        for (int idx = threadIdx.x; idx < total; idx += 256) {
            const float g = g_mat[idx] * gs;
            const float b = b_mat[idx];
            const float b_new = (one_m < 0.5f) ? (b + one_m * (g - b)) : (g - mom * (g - b));
            b_mat[idx] = b_new;
            const float m_val = (mom < 0.5f) ? (g + mom * (b_new - g)) : (b_new - one_m * (b_new - g));
            store_scalar(m_out + idx, m_val);
        }
    } else {
        // 源为 [c_dim, r_dim]，线性合并读写 FP32 g/buf，转置写出 BF16 [r_dim, c_dim]
        for (int src_idx = threadIdx.x; src_idx < total; src_idx += 256) {
            const float g = g_mat[src_idx] * gs;
            const float b = b_mat[src_idx];
            const float b_new = (one_m < 0.5f) ? (b + one_m * (g - b)) : (g - mom * (g - b));
            b_mat[src_idx] = b_new;
            const float m_val = (mom < 0.5f) ? (g + mom * (b_new - g)) : (b_new - one_m * (b_new - g));
            const int sr = src_idx / r_dim;
            const int sc = src_idx - sr * r_dim;
            const int dst_idx = sc * c_dim + sr;
            store_scalar(m_out + dst_idx, m_val);
        }
    }
}

// 5.2 融合行方差更新 + 单遍精确 raw/cur_norm + 缩放 + Cautious Weight Decay + FP32 参数步进
// 零 o_f / prod 物化（省 1.90 GB DRAM 与 195 MiB 瞬态显存），1 block/矩阵
extern "C" __global__ __launch_bounds__(256) void normuon_rowvar_renorm_cwd_kernel(
    const scalar_t* __restrict__ o_work,
    float* __restrict__ v_cat,
    const uptr_t* __restrict__ p_ptrs,
    const int* __restrict__ group_idx,
    const float* __restrict__ wds,
    const float* __restrict__ beta2s,
    const float* __restrict__ group_lrs,
    int N,
    int m_dim,
    int n_dim,
    float aspect
) {
    const int mat_idx = blockIdx.x;
    if (mat_idx >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const scalar_t* o_mat = o_work + (long long)mat_idx * m_dim * n_dim;
    float* v_row = v_cat + (long long)mat_idx * m_dim;
    float* p_mat = reinterpret_cast<float*>(p_ptrs[mat_idx]);
    const float lr = group_lrs[group_idx[mat_idx]];
    const float wd = wds[mat_idx];
    const float beta2 = beta2s[mat_idx];
    const float one_m_b2 = 1.0f - beta2;
    const float inv_n = 1.0f / (float)n_dim;

    // Pass 1：行均值平方 + 更新 v_row + 同步累加 raw_sq 与 cur_sq = sum_r (rsq_r / (v_new_r + 1e-10))
    float raw_sq_acc = 0.0f;
    float cur_sq_acc = 0.0f;
    for (int r = warp; r < m_dim; r += 8) {
        const scalar_t* orow = o_mat + (long long)r * n_dim;
        float rsq = 0.0f;
        for (int c = lane; c < n_dim; c += 32) {
            const float ov = load_scalar(orow + c);
            rsq += ov * ov;
        }
        rsq = warp_sum_f32(rsq);
        if (lane == 0) {
            const float row_sq = rsq * inv_n;
            const float v_old = v_row[r];
            const float v_new = v_old + one_m_b2 * (row_sq - v_old);
            v_row[r] = v_new;
            raw_sq_acc += rsq;
            const float inv_std = rsqrtf(v_new + 1e-10f);
            cur_sq_acc += rsq * (inv_std * inv_std);
        }
    }

    __shared__ float sh_raw[8];
    __shared__ float sh_cur[8];
    __shared__ float sh_mat_scale;
    if (lane == 0) {
        sh_raw[warp] = raw_sq_acc;
        sh_cur[warp] = cur_sq_acc;
    }
    __syncthreads();
    if (warp == 0) {
        float tr = (lane < 8) ? sh_raw[lane] : 0.0f;
        float tc = (lane < 8) ? sh_cur[lane] : 0.0f;
        tr += __shfl_xor_sync(0xffffffffu, tr, 4);
        tr += __shfl_xor_sync(0xffffffffu, tr, 2);
        tr += __shfl_xor_sync(0xffffffffu, tr, 1);
        tc += __shfl_xor_sync(0xffffffffu, tc, 4);
        tc += __shfl_xor_sync(0xffffffffu, tc, 2);
        tc += __shfl_xor_sync(0xffffffffu, tc, 1);
        if (lane == 0) {
            const float raw_norm = sqrtf(tr);
            const float cur_norm = fmaxf(sqrtf(tc), 1e-8f);
            sh_mat_scale = (raw_norm / cur_norm) * aspect;
        }
    }
    __syncthreads();

    // Pass 2：直读 L2 热点 o_mat，应用行缩放 + CWD + 原地更新 FP32 参数
    const float mat_scale = sh_mat_scale;
    const float neg_lr = -lr;
    const float neg_lr_wd = -lr * wd;
    const bool apply_wd = (wd > 0.0f);

    for (int r = warp; r < m_dim; r += 8) {
        const float row_scale = mat_scale * rsqrtf(v_row[r] + 1e-10f);
        const scalar_t* orow = o_mat + (long long)r * n_dim;
        float* prow = p_mat + (long long)r * n_dim;
        for (int c = lane; c < n_dim; c += 32) {
            const float u = load_scalar(orow + c) * row_scale;
            float pv = prow[c];
            if (apply_wd && (u * pv) > 0.0f) {
                pv += neg_lr_wd * pv;
            }
            pv += neg_lr * u;
            prow[c] = pv;
        }
    }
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


def _get_ce_vocab_tile_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "ce_vocab_tile",
        _CE_VOCAB_TILE_CUDA_SOURCE,
        ["ce_vocab_lse_kernel", "ce_vocab_bwd_inplace_kernel"],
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


def _get_rmsnorm_v2_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "anchor_rmsnorm_v2",
        _RMSNORM_V2_CUDA_SOURCE,
        [
            "rmsnorm_fwd_d128_kernel",
            "rmsnorm_fwd_d32_kernel",
            "rmsnorm_fwd_d512_kernel",
            "rmsnorm_bwd_d256_kernel",
            "rmsnorm_bwd_d512_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_core_glue_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "core_glue",
        _CORE_GLUE_CUDA_SOURCE,
        [
            "anchor_orth_decay_fwd_d256_kernel",
            "anchor_orth_decay_fwd_generic_kernel",
            "anchor_orth_decay_bwd_d256_kernel",
            "anchor_orth_decay_bwd_generic_kernel",
            "soft_floor_norm_fwd_d256_kernel",
            "soft_floor_norm_fwd_generic_kernel",
            "soft_floor_norm_bwd_d256_kernel",
            "soft_floor_norm_bwd_generic_kernel",
            "infiloop_post_core_fwd_d256_kernel",
            "infiloop_post_core_fwd_generic_kernel",
            "infiloop_post_core_bwd_d256_kernel",
            "infiloop_post_core_bwd_generic_kernel",
            "infiloop_reduce_part_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


_KDA_QKV_NORM_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ float kq_silu_fwd(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return u / (1.0f + e);
    }
    const float e = expf(u);
    return (u * e) / (1.0f + e);
}

static __device__ __forceinline__ float kq_silu_bwd(float u, float dy) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        const float inv = 1.0f / (1.0f + e);
        return dy * inv * (1.0f + u * e * inv);
    }
    const float e = expf(u);
    const float inv = 1.0f / (1.0f + e);
    const float sig = e * inv;
    return dy * sig * (1.0f + u * inv);
}

static __device__ __forceinline__ float block64_sum_f32(float v, float* sh_red, int tid) {
    v = warp_sum_f32(v);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh_red[wid] = v;
    __syncthreads();
    const float tot = sh_red[0] + sh_red[1];
    __syncthreads();
    return tot;
}

extern "C" __global__ __launch_bounds__(64) void kda_qkv_dwconv_l2norm_fwd_dh64_kernel(
    const scalar_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const unsigned char* __restrict__ reset_mask,
    const unsigned char* __restrict__ q_zero_mask,
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    scalar_t* __restrict__ v_out,
    int B,
    int T,
    int H,
    int tiles_per_b,
    int has_reset,
    int has_qzero,
    float eps
) {
    __shared__ float sh_red[2];
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int bt_idx = blockIdx.x;
    const int b = bt_idx / tiles_per_b;
    const int tile_idx = bt_idx - b * tiles_per_b;
    if (b >= B || h >= H) return;

    const int D = H * 64;
    const int d = h * 64 + tid;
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
        const bool do_qz = (s == 0) && (has_qzero != 0);

        float x_m3 = 0.0f, x_m2 = 0.0f, x_m1 = 0.0f;
        if (t0 >= 3) {
            const long long p = r_base + (t0 - 3);
            x_m3 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        if (t0 >= 2) {
            const long long p = r_base + (t0 - 2);
            x_m2 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        if (t0 >= 1) {
            const long long p = r_base + (t0 - 1);
            x_m1 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        unsigned char r_m2 = (has_reset && t0 >= 2) ? (reset_mask[r_base + (t0 - 2)] != 0) : 0;
        unsigned char r_m1 = (has_reset && t0 >= 1) ? (reset_mask[r_base + (t0 - 1)] != 0) : 0;

        for (int t = t0; t < t1; ++t) {
            const long long bt = r_base + t;
            const float x_cur = (do_qz && q_zero_mask[bt]) ? 0.0f : load_scalar(qkv + bt * qkv_stride + s_off);
            const unsigned char r_cur = has_reset ? (reset_mask[bt] != 0) : 0;
            const bool m1 = (t >= 1) && (r_cur == 0);
            const bool m2 = m1 && (t >= 2) && (r_m1 == 0);
            const bool m3 = m2 && (t >= 3) && (r_m2 == 0);

            float u = w3 * x_cur;
            if (m1) u += w2 * x_m1;
            if (m2) u += w1 * x_m2;
            if (m3) u += w0 * x_m3;
            const float y = kq_silu_fwd(u);
            const long long o_off = bt * D + d;
            if (s < 2) {
                const float sq = block64_sum_f32(y * y, sh_red, tid);
                const float inv = 1.0f / fmaxf(sqrtf(sq), eps);
                store_scalar(dst + o_off, y * inv);
            } else {
                store_scalar(dst + o_off, y);
            }
            x_m3 = x_m2; x_m2 = x_m1; x_m1 = x_cur;
            r_m2 = r_m1; r_m1 = r_cur;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void kda_qkv_dwconv_l2norm_bwd_dh64_kernel(
    const scalar_t* __restrict__ qkv,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ vw,
    const unsigned char* __restrict__ reset_mask,
    const unsigned char* __restrict__ q_zero_mask,
    const scalar_t* __restrict__ dq_out,
    const scalar_t* __restrict__ dk_out,
    const scalar_t* __restrict__ dv_out,
    scalar_t* __restrict__ dqkv,
    float* __restrict__ dw_part,
    int B,
    int T,
    int H,
    int tiles_per_b,
    int has_reset,
    int has_qzero,
    float eps
) {
    __shared__ float sh_red[2];
    const int tid = threadIdx.x;
    const int h = blockIdx.y;
    const int bt_idx = blockIdx.x;
    const int b = bt_idx / tiles_per_b;
    const int tile_idx = bt_idx - b * tiles_per_b;
    if (b >= B || h >= H) return;

    const int D = H * 64;
    const int d = h * 64 + tid;
    const int n_bt = B * tiles_per_b;
    const int t0 = tile_idx * 64;
    const int t1 = (t0 + 64 < T) ? (t0 + 64) : T;
    const int t_end = (t1 + 3 < T) ? (t1 + 3) : T;
    const long long r_base = (long long)b * T;
    const long long qkv_stride = (long long)3 * D;

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float* wp = (s == 0) ? qw : ((s == 1) ? kw : vw);
        const float w0 = wp[d * 4 + 0];
        const float w1 = wp[d * 4 + 1];
        const float w2 = wp[d * 4 + 2];
        const float w3 = wp[d * 4 + 3];
        const scalar_t* dy_src = (s == 0) ? dq_out : ((s == 1) ? dk_out : dv_out);
        const long long s_off = (long long)s * D + d;
        const bool do_qz = (s == 0) && (has_qzero != 0);

        float x_m3 = 0.0f, x_m2 = 0.0f, x_m1 = 0.0f;
        if (t0 >= 3) {
            const long long p = r_base + (t0 - 3);
            x_m3 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        if (t0 >= 2) {
            const long long p = r_base + (t0 - 2);
            x_m2 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        if (t0 >= 1) {
            const long long p = r_base + (t0 - 1);
            x_m1 = (do_qz && q_zero_mask[p]) ? 0.0f : load_scalar(qkv + p * qkv_stride + s_off);
        }
        unsigned char r_m2 = (has_reset && t0 >= 2) ? (reset_mask[r_base + (t0 - 2)] != 0) : 0;
        unsigned char r_m1 = (has_reset && t0 >= 1) ? (reset_mask[r_base + (t0 - 1)] != 0) : 0;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;

        for (int t = t0; t < t_end; ++t) {
            const long long bt = r_base + t;
            const float x_cur = (do_qz && q_zero_mask[bt]) ? 0.0f : load_scalar(qkv + bt * qkv_stride + s_off);
            const unsigned char r_cur = has_reset ? (reset_mask[bt] != 0) : 0;
            const bool m1 = (t >= 1) && (r_cur == 0);
            const bool m2 = m1 && (t >= 2) && (r_m1 == 0);
            const bool m3 = m2 && (t >= 3) && (r_m2 == 0);

            float u = w3 * x_cur;
            if (m1) u += w2 * x_m1;
            if (m2) u += w1 * x_m2;
            if (m3) u += w0 * x_m3;
            const float dy_t = load_scalar(dy_src + bt * D + d);
            float dy_raw;
            if (s < 2) {
                const float y = kq_silu_fwd(u);
                const float sq = block64_sum_f32(y * y, sh_red, tid);
                const float norm = sqrtf(sq);
                const float inv = 1.0f / fmaxf(norm, eps);
                const float y_n = y * inv;
                const float dot = block64_sum_f32(y_n * dy_t, sh_red, tid);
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
            if (m1) acc2 += w2 * du;
            if (m2) acc1 += w1 * du;
            if (m3) acc0 += w0 * du;
            const int pe = t - 3;
            if (pe >= t0 && pe < t1) {
                const long long p_bt = r_base + pe;
                const float v_emit = (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc0;
                store_scalar(dqkv + p_bt * qkv_stride + s_off, v_emit);
            }
            acc0 = acc1; acc1 = acc2; acc2 = acc_cur;
            x_m3 = x_m2; x_m2 = x_m1; x_m1 = x_cur;
            r_m2 = r_m1; r_m1 = r_cur;
        }
        const int p0 = t_end - 3;
        if (p0 >= t0 && p0 < t1) {
            const long long p_bt = r_base + p0;
            store_scalar(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc0);
        }
        const int p1 = t_end - 2;
        if (p1 >= t0 && p1 < t1) {
            const long long p_bt = r_base + p1;
            store_scalar(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc1);
        }
        const int p2 = t_end - 1;
        if (p2 >= t0 && p2 < t1) {
            const long long p_bt = r_base + p2;
            store_scalar(dqkv + p_bt * qkv_stride + s_off, (do_qz && q_zero_mask[p_bt]) ? 0.0f : acc2);
        }
        const long long wp_off = (((long long)s * n_bt + bt_idx) * D + d) * 4;
        dw_part[wp_off + 0] = dw0;
        dw_part[wp_off + 1] = dw1;
        dw_part[wp_off + 2] = dw2;
        dw_part[wp_off + 3] = dw3;
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_qkv_dw_reduce_kernel(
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
    dst[rem] = acc;
}
"""

_KDA_GATE_PREP_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ float kg_sig(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(u);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float kg_logsig(float u) {
    if (u >= 0.0f) return -log1pf(expf(-u));
    return u - log1pf(expf(u));
}

static __device__ __forceinline__ float kg_softplus(float u) {
    if (u > 20.0f) return u;
    return log1pf(expf(u));
}

extern "C" __global__ __launch_bounds__(64) void kda_gate_prep_fwd_kernel(
    const scalar_t* __restrict__ a_logits,
    const scalar_t* __restrict__ be_logits,
    const scalar_t* __restrict__ bw_logits,
    const float* __restrict__ a_bias,
    const float* __restrict__ w_dt,
    const float* __restrict__ dt_scale,
    const float* __restrict__ w_n,
    const float* __restrict__ dt_phys,
    const void* __restrict__ dn_skip,
    const float* __restrict__ c_t,
    float* __restrict__ log_alpha,
    float* __restrict__ beta_e,
    float* __restrict__ beta_w,
    int BT,
    int H,
    int dh,
    int has_dt,
    int has_dn,
    int dn_is_i64,
    int has_c
) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= H) return;
    const int D = H * dh;
    const float ds = w_dt[h];
    const float sc_raw = dt_scale[h];
    const float sc_c = (sc_raw < -4.0f) ? -4.0f : ((sc_raw > 4.0f) ? 4.0f : sc_raw);
    const float dt_dec = kg_softplus(ds) * expf(sc_c);
    const float dn_dec = kg_softplus(w_n[h]);

    for (int bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        const float dt = has_dt ? fmaxf(dt_phys[bt], 0.0f) : 0.0f;
        float dn = 1.0f;
        if (has_dn) {
            const float dn_raw = dn_is_i64
                ? (float)(reinterpret_cast<const long long*>(dn_skip)[bt])
                : (reinterpret_cast<const float*>(dn_skip)[bt]);
            dn = fmaxf(dn_raw, 0.0f);
        }
        const float c = has_c ? c_t[bt] : 1.0f;
        const float sub = dt_dec * dt + dn_dec * dn;
        if (tid == 0) {
            const int bth = bt * H + h;
            beta_e[bth] = c * 2.0f * kg_sig(load_scalar(be_logits + bth));
            beta_w[bth] = c * kg_sig(load_scalar(bw_logits + bth));
        }
        const long long base = (long long)bt * D + h * dh;
        for (int i = tid; i < dh; i += 64) {
            const int d = h * dh + i;
            const float u = load_scalar(a_logits + base + i) + a_bias[d];
            const float raw = c * kg_logsig(u) - sub;
            log_alpha[base + i] = (raw < 0.0f) ? raw : 0.0f;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void kda_gate_prep_bwd_kernel(
    const scalar_t* __restrict__ a_logits,
    const scalar_t* __restrict__ be_logits,
    const scalar_t* __restrict__ bw_logits,
    const float* __restrict__ a_bias,
    const float* __restrict__ w_dt,
    const float* __restrict__ dt_scale,
    const float* __restrict__ w_n,
    const float* __restrict__ dt_phys,
    const void* __restrict__ dn_skip,
    const float* __restrict__ c_t,
    const float* __restrict__ d_log_alpha,
    const float* __restrict__ d_be,
    const float* __restrict__ d_bw,
    scalar_t* __restrict__ da_logits,
    scalar_t* __restrict__ dbe_logits,
    scalar_t* __restrict__ dbw_logits,
    float* __restrict__ part_a_bias,
    float* __restrict__ part_w_dt,
    float* __restrict__ part_dt_scale,
    float* __restrict__ part_w_n,
    float* __restrict__ dc_head,
    int BT,
    int H,
    int dh,
    int has_dt,
    int has_dn,
    int dn_is_i64,
    int has_c,
    int need_dc
) {
    __shared__ float sh_red[2];
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int tx = blockIdx.x;
    const int n_tiles = gridDim.x;
    if (h >= H) return;
    const int D = H * dh;
    const float wdt = w_dt[h];
    const float sc_raw = dt_scale[h];
    const float sc_c = (sc_raw < -4.0f) ? -4.0f : ((sc_raw > 4.0f) ? 4.0f : sc_raw);
    const float exp_sc = expf(sc_c);
    const float sp_dt = kg_softplus(wdt);
    const float dt_dec = sp_dt * exp_sc;
    const float sig_wdt = kg_sig(wdt);
    const float sc_alive = (sc_raw >= -4.0f && sc_raw <= 4.0f) ? 1.0f : 0.0f;
    const float wn = w_n[h];
    const float dn_dec = kg_softplus(wn);
    const float sig_wn = kg_sig(wn);

    float acc_wdt = 0.0f;
    float acc_sc = 0.0f;
    float acc_wn = 0.0f;
    float acc_ab0 = 0.0f;
    float acc_ab1 = 0.0f;
    const bool fast_dh64 = (dh == 64);

    for (int bt = tx; bt < BT; bt += n_tiles) {
        const float dt = has_dt ? fmaxf(dt_phys[bt], 0.0f) : 0.0f;
        float dn = 1.0f;
        if (has_dn) {
            const float dn_raw = dn_is_i64
                ? (float)(reinterpret_cast<const long long*>(dn_skip)[bt])
                : (reinterpret_cast<const float*>(dn_skip)[bt]);
            dn = fmaxf(dn_raw, 0.0f);
        }
        const float c = has_c ? c_t[bt] : 1.0f;
        const float sub = dt_dec * dt + dn_dec * dn;
        const int bth = bt * H + h;
        float dc_be_bw = 0.0f;
        if (tid == 0) {
            const float sig_be = kg_sig(load_scalar(be_logits + bth));
            const float sig_bw = kg_sig(load_scalar(bw_logits + bth));
            const float g_be = d_be[bth];
            const float g_bw = d_bw[bth];
            store_scalar(dbe_logits + bth, g_be * c * 2.0f * sig_be * (1.0f - sig_be));
            store_scalar(dbw_logits + bth, g_bw * c * sig_bw * (1.0f - sig_bw));
            dc_be_bw = g_be * 2.0f * sig_be + g_bw * sig_bw;
        }
        float row_draw = 0.0f;
        float row_dc = 0.0f;
        const long long base = (long long)bt * D + h * dh;
        if (fast_dh64) {
            const int d = h * 64 + tid;
            const float u = load_scalar(a_logits + base + tid) + a_bias[d];
            const float la_d = kg_logsig(u);
            const float raw = c * la_d - sub;
            const float d_raw = (raw <= 0.0f) ? d_log_alpha[base + tid] : 0.0f;
            const float du = d_raw * c * kg_sig(-u);
            store_scalar(da_logits + base + tid, du);
            acc_ab0 += du;
            row_draw = d_raw;
            row_dc = d_raw * la_d;
        } else {
            for (int i = tid; i < dh; i += 64) {
                const int d = h * dh + i;
                const float u = load_scalar(a_logits + base + i) + a_bias[d];
                const float la_d = kg_logsig(u);
                const float raw = c * la_d - sub;
                const float d_raw = (raw <= 0.0f) ? d_log_alpha[base + i] : 0.0f;
                const float du = d_raw * c * kg_sig(-u);
                store_scalar(da_logits + base + i, du);
                if (i == tid) acc_ab0 += du;
                else if (i == tid + 64) acc_ab1 += du;
                else part_a_bias[((long long)tx * D + d)] += du;
                row_draw += d_raw;
                row_dc += d_raw * la_d;
            }
        }
        const float sum_draw = warp_sum_f32(row_draw);
        const float sum_dc = need_dc ? warp_sum_f32(row_dc) : 0.0f;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) sh_red[wid] = sum_draw;
        __syncthreads();
        if (tid == 0) {
            const float tot_draw = sh_red[0] + sh_red[1];
            const float neg_dt = -tot_draw * dt;
            acc_wdt += neg_dt * sig_wdt * exp_sc;
            acc_sc += neg_dt * dt_dec * sc_alive;
            acc_wn += -tot_draw * dn * sig_wn;
        }
        __syncthreads();
        if (need_dc) {
            if (lane == 0) sh_red[wid] = sum_dc;
            __syncthreads();
            if (tid == 0) {
                dc_head[bth] = sh_red[0] + sh_red[1] + dc_be_bw;
            }
            __syncthreads();
        }
    }
    if (fast_dh64) {
        part_a_bias[(long long)tx * D + h * 64 + tid] = acc_ab0;
    } else {
        if (tid < dh) part_a_bias[(long long)tx * D + h * dh + tid] = acc_ab0;
        if (tid + 64 < dh) part_a_bias[(long long)tx * D + h * dh + tid + 64] = acc_ab1;
    }
    if (tid == 0) {
        const int idx = tx * H + h;
        part_w_dt[idx] = acc_wdt;
        part_dt_scale[idx] = acc_sc;
        part_w_n[idx] = acc_wn;
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_gate_prep_reduce_kernel(
    const float* __restrict__ part_a_bias,
    const float* __restrict__ part_w_dt,
    const float* __restrict__ part_dt_scale,
    const float* __restrict__ part_w_n,
    const float* __restrict__ dc_head,
    float* __restrict__ da_bias,
    float* __restrict__ dw_dt,
    float* __restrict__ ddt_scale,
    float* __restrict__ dw_n,
    float* __restrict__ dc_t,
    int n_tiles,
    int D,
    int H,
    int BT,
    int need_dc
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D) {
        float acc = 0.0f;
        for (int tx = 0; tx < n_tiles; ++tx) acc += part_a_bias[(long long)tx * D + idx];
        da_bias[idx] = acc;
    }
    if (idx < H) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int tx = 0; tx < n_tiles; ++tx) {
            const int o = tx * H + idx;
            a0 += part_w_dt[o];
            a1 += part_dt_scale[o];
            a2 += part_w_n[o];
        }
        dw_dt[idx] = a0;
        ddt_scale[idx] = a1;
        dw_n[idx] = a2;
    }
    if (need_dc && idx < BT) {
        float acc = 0.0f;
        const long long base = (long long)idx * H;
        for (int h = 0; h < H; ++h) acc += dc_head[base + h];
        dc_t[idx] = acc;
    }
}
"""

_KDA_GATE_PREP_V4_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ float kg4_sig(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(u);
    return e / (1.0f + e);
}

static __device__ __forceinline__ float kg4_softplus(float u) {
    if (u > 20.0f) return u;
    if (u < -20.0f) return expf(u);
    return log1pf(expf(u));
}

extern "C" __global__ __launch_bounds__(64) void kda_gate_prep_v4_fwd_kernel(
    const scalar_t* __restrict__ a_logits,
    const scalar_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ a_bias,
    const float* __restrict__ w_dt,
    const float* __restrict__ dt_scale,
    const float* __restrict__ w_n,
    const float* __restrict__ dt_phys,
    const void* __restrict__ dn_skip,
    const float* __restrict__ c_t,
    float* __restrict__ log_alpha,
    float* __restrict__ beta_out,
    int BT,
    int H,
    int dh,
    int has_dt,
    int has_dn,
    int dn_is_i64,
    int has_c
) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= H) return;
    const int D = H * dh;
    const float al_raw = a_log[h];
    const float al_c = (al_raw < -6.0f) ? -6.0f : ((al_raw > 6.0f) ? 6.0f : al_raw);
    const float A = expf(al_c);
    const float sc_raw = dt_scale[h];
    const float sc_c = (sc_raw < -4.0f) ? -4.0f : ((sc_raw > 4.0f) ? 4.0f : sc_raw);
    const float dt_dec = kg4_softplus(w_dt[h]) * expf(sc_c);
    const float dn_dec = kg4_softplus(w_n[h]);

    for (int bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        const float dt = has_dt ? fmaxf(dt_phys[bt], 0.0f) : 0.0f;
        float dn_extra = 0.0f;
        if (has_dn) {
            const float dn_raw = dn_is_i64
                ? (float)(reinterpret_cast<const long long*>(dn_skip)[bt])
                : (reinterpret_cast<const float*>(dn_skip)[bt]);
            dn_extra = fmaxf(dn_raw - 1.0f, 0.0f);
        }
        const float c = has_c ? c_t[bt] : 1.0f;
        const float sub = dt_dec * dt + dn_dec * dn_extra;
        if (tid == 0) {
            const int bth = bt * H + h;
            beta_out[bth] = c * kg4_sig(load_scalar(beta_logits + bth));
        }
        const long long base = (long long)bt * D + h * dh;
        const float c_pos = (c >= 0.0f) ? c : 0.0f;
        for (int i = tid; i < dh; i += 64) {
            const int d = h * dh + i;
            const float u = load_scalar(a_logits + base + i) + a_bias[d];
            log_alpha[base + i] = c_pos * (-A * kg4_softplus(u) - sub);
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void kda_gate_prep_v4_bwd_kernel(
    const scalar_t* __restrict__ a_logits,
    const scalar_t* __restrict__ beta_logits,
    const float* __restrict__ a_log,
    const float* __restrict__ a_bias,
    const float* __restrict__ w_dt,
    const float* __restrict__ dt_scale,
    const float* __restrict__ w_n,
    const float* __restrict__ dt_phys,
    const void* __restrict__ dn_skip,
    const float* __restrict__ c_t,
    const float* __restrict__ d_log_alpha,
    const float* __restrict__ d_beta,
    scalar_t* __restrict__ da_logits,
    scalar_t* __restrict__ dbeta_logits,
    float* __restrict__ part_a_log,
    float* __restrict__ part_a_bias,
    float* __restrict__ part_w_dt,
    float* __restrict__ part_dt_scale,
    float* __restrict__ part_w_n,
    float* __restrict__ dc_head,
    int BT,
    int H,
    int dh,
    int has_dt,
    int has_dn,
    int dn_is_i64,
    int has_c,
    int need_dc
) {
    __shared__ float sh_red[6];
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int tx = blockIdx.x;
    const int n_tiles = gridDim.x;
    if (h >= H) return;
    const int D = H * dh;
    const float al_raw = a_log[h];
    const float al_c = (al_raw < -6.0f) ? -6.0f : ((al_raw > 6.0f) ? 6.0f : al_raw);
    const float A = expf(al_c);
    const float al_alive = (al_raw >= -6.0f && al_raw <= 6.0f) ? 1.0f : 0.0f;
    const float wdt = w_dt[h];
    const float sc_raw = dt_scale[h];
    const float sc_c = (sc_raw < -4.0f) ? -4.0f : ((sc_raw > 4.0f) ? 4.0f : sc_raw);
    const float exp_sc = expf(sc_c);
    const float sp_dt = kg4_softplus(wdt);
    const float dt_dec = sp_dt * exp_sc;
    const float sig_wdt = kg4_sig(wdt);
    const float sc_alive = (sc_raw >= -4.0f && sc_raw <= 4.0f) ? 1.0f : 0.0f;
    const float wn = w_n[h];
    const float dn_dec = kg4_softplus(wn);
    const float sig_wn = kg4_sig(wn);

    float acc_alog = 0.0f;
    float acc_wdt = 0.0f;
    float acc_sc = 0.0f;
    float acc_wn = 0.0f;
    float acc_ab0 = 0.0f;
    float acc_ab1 = 0.0f;
    const bool fast_dh64 = (dh == 64);

    for (int bt = tx; bt < BT; bt += n_tiles) {
        const float dt = has_dt ? fmaxf(dt_phys[bt], 0.0f) : 0.0f;
        float dn_extra = 0.0f;
        if (has_dn) {
            const float dn_raw = dn_is_i64
                ? (float)(reinterpret_cast<const long long*>(dn_skip)[bt])
                : (reinterpret_cast<const float*>(dn_skip)[bt]);
            dn_extra = fmaxf(dn_raw - 1.0f, 0.0f);
        }
        const float c = has_c ? c_t[bt] : 1.0f;
        const float sub = dt_dec * dt + dn_dec * dn_extra;
        const int bth = bt * H + h;
        float dc_beta = 0.0f;
        if (tid == 0) {
            const float sig_b = kg4_sig(load_scalar(beta_logits + bth));
            const float g_b = d_beta[bth];
            store_scalar(dbeta_logits + bth, g_b * c * sig_b * (1.0f - sig_b));
            dc_beta = g_b * sig_b;
        }
        float row_draw = 0.0f;
        float row_sp = 0.0f;
        float row_dc = 0.0f;
        const long long base = (long long)bt * D + h * dh;
        const bool c_alive = (c >= 0.0f);
        if (fast_dh64) {
            const int d = h * 64 + tid;
            const float u = load_scalar(a_logits + base + tid) + a_bias[d];
            const float sp = kg4_softplus(u);
            const float la_unit = -A * sp - sub;
            const float d_raw = c_alive ? d_log_alpha[base + tid] : 0.0f;
            const float du = d_raw * (-c * A * kg4_sig(u));
            store_scalar(da_logits + base + tid, du);
            acc_ab0 += du;
            row_draw = d_raw;
            row_sp = d_raw * sp;
            row_dc = d_raw * la_unit;
        } else {
            for (int i = tid; i < dh; i += 64) {
                const int d = h * dh + i;
                const float u = load_scalar(a_logits + base + i) + a_bias[d];
                const float sp = kg4_softplus(u);
                const float la_unit = -A * sp - sub;
                const float d_raw = c_alive ? d_log_alpha[base + i] : 0.0f;
                const float du = d_raw * (-c * A * kg4_sig(u));
                store_scalar(da_logits + base + i, du);
                if (i == tid) acc_ab0 += du;
                else if (i == tid + 64) acc_ab1 += du;
                else part_a_bias[((long long)tx * D + d)] += du;
                row_draw += d_raw;
                row_sp += d_raw * sp;
                row_dc += d_raw * la_unit;
            }
        }
        const float sum_draw = warp_sum_f32(row_draw);
        const float sum_sp = warp_sum_f32(row_sp);
        const float sum_dc = need_dc ? warp_sum_f32(row_dc) : 0.0f;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            sh_red[wid] = sum_draw;
            sh_red[2 + wid] = sum_sp;
            if (need_dc) sh_red[4 + wid] = sum_dc;
        }
        __syncthreads();
        if (tid == 0) {
            const float tot_draw = sh_red[0] + sh_red[1];
            const float tot_sp = sh_red[2] + sh_red[3];
            const float neg_c_draw = -c * tot_draw;
            acc_alog += -c * A * tot_sp * al_alive;
            acc_wdt += neg_c_draw * dt * sig_wdt * exp_sc;
            acc_sc += neg_c_draw * dt * dt_dec * sc_alive;
            acc_wn += neg_c_draw * dn_extra * sig_wn;
            if (need_dc) {
                dc_head[bth] = sh_red[4] + sh_red[5] + dc_beta;
            }
        }
        __syncthreads();
    }
    if (fast_dh64) {
        part_a_bias[(long long)tx * D + h * 64 + tid] = acc_ab0;
    } else {
        if (tid < dh) part_a_bias[(long long)tx * D + h * dh + tid] = acc_ab0;
        if (tid + 64 < dh) part_a_bias[(long long)tx * D + h * dh + tid + 64] = acc_ab1;
    }
    if (tid == 0) {
        const int idx = tx * H + h;
        part_a_log[idx] = acc_alog;
        part_w_dt[idx] = acc_wdt;
        part_dt_scale[idx] = acc_sc;
        part_w_n[idx] = acc_wn;
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_gate_prep_v4_reduce_kernel(
    const float* __restrict__ part_a_log,
    const float* __restrict__ part_a_bias,
    const float* __restrict__ part_w_dt,
    const float* __restrict__ part_dt_scale,
    const float* __restrict__ part_w_n,
    const float* __restrict__ dc_head,
    float* __restrict__ da_log,
    float* __restrict__ da_bias,
    float* __restrict__ dw_dt,
    float* __restrict__ ddt_scale,
    float* __restrict__ dw_n,
    float* __restrict__ dc_t,
    int n_tiles,
    int D,
    int H,
    int BT,
    int need_dc
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < D) {
        float acc = 0.0f;
        for (int tx = 0; tx < n_tiles; ++tx) acc += part_a_bias[(long long)tx * D + idx];
        da_bias[idx] = acc;
    }
    if (idx < H) {
        float a_al = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        for (int tx = 0; tx < n_tiles; ++tx) {
            const int o = tx * H + idx;
            a_al += part_a_log[o];
            a0 += part_w_dt[o];
            a1 += part_dt_scale[o];
            a2 += part_w_n[o];
        }
        da_log[idx] = a_al;
        dw_dt[idx] = a0;
        ddt_scale[idx] = a1;
        dw_n[idx] = a2;
    }
    if (need_dc && idx < BT) {
        float acc = 0.0f;
        const long long base = (long long)idx * H;
        for (int h = 0; h < H; ++h) acc += dc_head[base + h];
        dc_t[idx] = acc;
    }
}
"""

_HEAD_NORM_RES_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ float hnr_sig(float u) {
    if (u >= 0.0f) {
        const float e = expf(-u);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(u);
    return e / (1.0f + e);
}

extern "C" __global__ __launch_bounds__(128) void head_anchor_rmsnorm_fwd_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ weight,
    const scalar_t* __restrict__ gate_logits,
    scalar_t* __restrict__ out,
    int N_rows,
    int H,
    int dh,
    float eps,
    float init_scale,
    int has_gate
) {
    const int h = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + wid;
    if (row >= N_rows || h >= H) return;
    const int D = H * dh;
    const long long base = (long long)row * D + h * dh;
    const int w_base = h * dh;
    const float inv_dh = 1.0f / (float)dh;

    float sq = 0.0f;
    for (int i = lane; i < dh; i += 32) {
        const float xv = load_scalar(x + base + i);
        sq += xv * xv;
    }
    sq = warp_sum_f32(sq);
    const float rinv = rsqrtf(sq * inv_dh + eps);
    for (int i = lane; i < dh; i += 32) {
        float y = load_scalar(x + base + i) * rinv * (init_scale + weight[w_base + i]);
        if (has_gate) {
            y *= hnr_sig(load_scalar(gate_logits + base + i));
        }
        store_scalar(out + base + i, y);
    }
}

extern "C" __global__ __launch_bounds__(128) void head_anchor_rmsnorm_bwd_kernel(
    const scalar_t* __restrict__ x,
    const float* __restrict__ weight,
    const scalar_t* __restrict__ gate_logits,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dx,
    scalar_t* __restrict__ dgate,
    float* __restrict__ dw_part,
    int N_rows,
    int H,
    int dh,
    float eps,
    float init_scale,
    int has_gate,
    int need_dx,
    int need_dg
) {
    __shared__ float sh_dw[4][128];
    const int h = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int D = H * dh;
    const int w_base = h * dh;
    const float inv_dh = 1.0f / (float)dh;
    if (h >= H) return;

    for (int i = lane; i < dh; i += 32) sh_dw[wid][i] = 0.0f;
    __syncthreads();

    for (int row = blockIdx.x * 4 + wid; row < N_rows; row += gridDim.x * 4) {
        const long long base = (long long)row * D + h * dh;
        float sq = 0.0f;
        float dot = 0.0f;
        for (int i = lane; i < dh; i += 32) {
            const float xv = load_scalar(x + base + i);
            sq += xv * xv;
        }
        sq = warp_sum_f32(sq);
        const float rinv = rsqrtf(sq * inv_dh + eps);
        for (int i = lane; i < dh; i += 32) {
            const float xv = load_scalar(x + base + i);
            const float dyv = load_scalar(dy + base + i);
            const float sc = init_scale + weight[w_base + i];
            const float xn = xv * rinv;
            float dy_n = dyv;
            if (has_gate) {
                const float g = hnr_sig(load_scalar(gate_logits + base + i));
                dy_n = dyv * g;
                if (need_dg) {
                    store_scalar(dgate + base + i, dyv * xn * sc * g * (1.0f - g));
                }
            }
            sh_dw[wid][i] += dy_n * xn;
            dot += dy_n * sc * xv;
        }
        if (need_dx) {
            dot = warp_sum_f32(dot);
            const float coeff = dot * (rinv * rinv * inv_dh);
            for (int i = lane; i < dh; i += 32) {
                const float xv = load_scalar(x + base + i);
                const float dyv = load_scalar(dy + base + i);
                const float dy_n = has_gate ? (dyv * hnr_sig(load_scalar(gate_logits + base + i))) : dyv;
                const float sc = init_scale + weight[w_base + i];
                store_scalar(dx + base + i, (dy_n * sc - xv * coeff) * rinv);
            }
        }
    }
    __syncthreads();
    const long long out_off = ((long long)blockIdx.x * H + h) * dh;
    for (int i = threadIdx.x; i < dh; i += 128) {
        dw_part[out_off + i] = sh_dw[0][i] + sh_dw[1][i] + sh_dw[2][i] + sh_dw[3][i];
    }
}

extern "C" __global__ __launch_bounds__(128) void head_anchor_rmsnorm_dw_reduce_kernel(
    const float* __restrict__ dw_part,
    float* __restrict__ dw,
    int n_blocks,
    int D
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) acc += dw_part[(long long)b * D + d];
    dw[d] = acc;
}

extern "C" __global__ __launch_bounds__(256) void residual_anchor_rmsnorm_fwd_d512_kernel(
    const scalar_t* __restrict__ residual,
    const scalar_t* __restrict__ branch,
    const float* __restrict__ weight,
    scalar_t* __restrict__ out,
    int N,
    float eps,
    float init_scale
) {
    __shared__ float sh_red[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i0 = tid;
    const int i1 = tid + 256;
    const float sc0 = init_scale + weight[i0];
    const float sc1 = init_scale + weight[i1];

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long base = (long long)row * 512;
        const float x0 = load_scalar(branch + base + i0);
        const float x1 = load_scalar(branch + base + i1);
        const float sq = warp_sum_f32(x0 * x0 + x1 * x1);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        const float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]
                        + sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7];
        const float rinv = rsqrtf(tot * (1.0f / 512.0f) + eps);
        const float r0 = load_scalar(residual + base + i0);
        const float r1 = load_scalar(residual + base + i1);
        store_scalar(out + base + i0, r0 + x0 * rinv * sc0);
        store_scalar(out + base + i1, r1 + x1 * rinv * sc1);
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void residual_anchor_rmsnorm_bwd_d512_kernel(
    const scalar_t* __restrict__ branch,
    const float* __restrict__ weight,
    const scalar_t* __restrict__ dy,
    scalar_t* __restrict__ dbranch,
    float* __restrict__ dw_part,
    int N,
    float eps,
    float init_scale
) {
    __shared__ float sh_red[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int i0 = tid;
    const int i1 = tid + 256;
    const float sc0 = init_scale + weight[i0];
    const float sc1 = init_scale + weight[i1];
    float dw0 = 0.0f, dw1 = 0.0f;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long base = (long long)row * 512;
        const float x0 = load_scalar(branch + base + i0);
        const float x1 = load_scalar(branch + base + i1);
        const float g0 = load_scalar(dy + base + i0);
        const float g1 = load_scalar(dy + base + i1);
        const float sq = warp_sum_f32(x0 * x0 + x1 * x1);
        const float dt = warp_sum_f32(g0 * sc0 * x0 + g1 * sc1 * x1);
        if (lane == 0) sh_red[wid] = sq;
        __syncthreads();
        const float tot_sq = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]
                           + sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7];
        __syncthreads();
        if (lane == 0) sh_red[wid] = dt;
        __syncthreads();
        const float tot_dt = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]
                           + sh_red[4] + sh_red[5] + sh_red[6] + sh_red[7];
        __syncthreads();
        const float rinv = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
        const float coeff = tot_dt * (rinv * rinv * (1.0f / 512.0f));
        dw0 += g0 * x0 * rinv;
        dw1 += g1 * x1 * rinv;
        store_scalar(dbranch + base + i0, (g0 * sc0 - x0 * coeff) * rinv);
        store_scalar(dbranch + base + i1, (g1 * sc1 - x1 * coeff) * rinv);
    }
    const long long out_off = (long long)blockIdx.x * 512;
    dw_part[out_off + i0] = dw0;
    dw_part[out_off + i1] = dw1;
}
"""


def _get_kda_qkv_norm_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "kda_qkv_norm",
        _KDA_QKV_NORM_CUDA_SOURCE,
        [
            "kda_qkv_dwconv_l2norm_fwd_dh64_kernel",
            "kda_qkv_dwconv_l2norm_bwd_dh64_kernel",
            "kda_qkv_dw_reduce_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_kda_gate_prep_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "kda_gate_prep",
        _KDA_GATE_PREP_CUDA_SOURCE,
        [
            "kda_gate_prep_fwd_kernel",
            "kda_gate_prep_bwd_kernel",
            "kda_gate_prep_reduce_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_kda_gate_prep_v4_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "kda_gate_prep_v4",
        _KDA_GATE_PREP_V4_CUDA_SOURCE,
        [
            "kda_gate_prep_v4_fwd_kernel",
            "kda_gate_prep_v4_bwd_kernel",
            "kda_gate_prep_v4_reduce_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_head_norm_res_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "head_norm_res",
        _HEAD_NORM_RES_CUDA_SOURCE,
        [
            "head_anchor_rmsnorm_fwd_kernel",
            "head_anchor_rmsnorm_bwd_kernel",
            "head_anchor_rmsnorm_dw_reduce_kernel",
            "residual_anchor_rmsnorm_fwd_d512_kernel",
            "residual_anchor_rmsnorm_bwd_d512_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


def _get_normuon_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "normuon_ops",
        _NORMUON_CUDA_SOURCE,
        [
            "normuon_mom_pack_kernel",
            "normuon_rowvar_renorm_cwd_kernel",
        ],
        _dtype_code(dtype),
        maj,
        min_,
    )


_MROPE_3D_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
static __device__ __forceinline__ long long mrope_read_doc(const void* p, long long idx, int is_i64) {
    return is_i64 ? reinterpret_cast<const long long*>(p)[idx] : (long long)reinterpret_cast<const int*>(p)[idx];
}

static __device__ __forceinline__ int mrope_read_mod(const void* p, long long idx, int mod_kind) {
    if (mod_kind == 0) return (int)reinterpret_cast<const unsigned char*>(p)[idx];
    if (mod_kind == 1) return reinterpret_cast<const int*>(p)[idx];
    return (int)reinterpret_cast<const long long*>(p)[idx];
}

static __device__ __forceinline__ long long mrope_read_hw(const void* p, long long idx, int is_i64) {
    return is_i64 ? reinterpret_cast<const long long*>(p)[idx] : (long long)reinterpret_cast<const int*>(p)[idx];
}

// 1 block/batch (128 threads = 4 warps), O(1) temp memory, arbitrary T.
// Computes exact resetting segmented scan matching _compute_3d_interleaved_mrope_coords.
extern "C" __global__ __launch_bounds__(128) void mrope_3d_coords_kernel(
    const void* __restrict__ doc_id_p,
    const void* __restrict__ mod_id_p,
    const float* __restrict__ t_phys,
    const void* __restrict__ h_pos_p,
    const void* __restrict__ w_pos_p,
    long long* __restrict__ t_coord_out,
    long long* __restrict__ h_coord_out,
    long long* __restrict__ w_coord_out,
    int B,
    int T,
    int doc_is_i64,
    int mod_kind,
    int hw_is_i64
) {
    const int b = blockIdx.x;
    if (b >= B || T <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const long long row_base = (long long)b * T;

    __shared__ int sh_r[4];
    __shared__ long long sh_s[4];
    __shared__ long long sh_carry;

    long long carry_s = 0LL;

    for (int base = 0; base < T; base += 128) {
        const int t = base + tid;
        int m_cur = 0;
        int r = 0;
        long long s = 0LL;

        if (t < T) {
            const long long off = row_base + t;
            const long long d_cur = mrope_read_doc(doc_id_p, off, doc_is_i64);
            m_cur = mrope_read_mod(mod_id_p, off, mod_kind);
            if (t == 0) {
                r = 1;
                s = 0LL;
            } else {
                const long long prev_off = off - 1;
                const long long d_prev = mrope_read_doc(doc_id_p, prev_off, doc_is_i64);
                if (d_cur != d_prev) {
                    r = 1;
                    s = 0LL;
                } else {
                    const int m_prev = mrope_read_mod(mod_id_p, prev_off, mod_kind);
                    r = 0;
                    if (m_cur != 0 && m_prev != 0) {
                        // PyTorch t_phys.float() / 0.08 evaluates as t_phys.float() * 12.5f in FP32
                        const long long t80_cur = (long long)rintf(t_phys[off] * 12.5f);
                        const long long t80_prev = (long long)rintf(t_phys[prev_off] * 12.5f);
                        const long long dt = t80_cur - t80_prev;
                        s = (dt > 0LL) ? dt : 0LL;
                    } else {
                        s = 1LL;
                    }
                }
            }
        }

        // Warp inclusive segmented scan: (r_a, s_a) (+) (r_b, s_b) = (r_a|r_b, r_b ? s_b : s_a+s_b)
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int r_up = __shfl_up_sync(0xffffffffu, r, offset);
            const long long s_up = __shfl_up_sync(0xffffffffu, s, offset);
            if (lane >= offset) {
                if (!r) s += s_up;
                r |= r_up;
            }
        }

        if (lane == 31) {
            sh_r[warp] = r;
            sh_s[warp] = s;
        }
        __syncthreads();

        if (warp == 0 && lane == 0) {
            long long c = carry_s;
            for (int w = 0; w < 4; ++w) {
                const long long ws = sh_s[w];
                const int wr = sh_r[w];
                const long long next_c = wr ? ws : (c + ws);
                sh_s[w] = c;
                c = next_c;
            }
            sh_carry = c;
        }
        __syncthreads();

        const long long tc = r ? s : (s + sh_s[warp]);
        carry_s = sh_carry;
        __syncthreads();

        if (t < T) {
            const long long off = row_base + t;
            t_coord_out[off] = tc;
            if (m_cur == 1) {
                h_coord_out[off] = tc + mrope_read_hw(h_pos_p, off, hw_is_i64);
                w_coord_out[off] = tc + mrope_read_hw(w_pos_p, off, hw_is_i64);
            } else {
                h_coord_out[off] = tc;
                w_coord_out[off] = tc;
            }
        }
    }
}

// Applies (or inverts, is_bwd=1) 3D interleaved MRoPE on q, k.
// Supports arbitrary (stride_b, stride_h, stride_t, 1) input layout (zero transpose copy!)
// and writes contiguous [B, H, T, dh] (out_bthd=0) or [B, T, H, dh] (out_bthd=1) outputs.
// Computes sincosf once per (b, t, p) across H heads.
extern "C" __global__ __launch_bounds__(128) void mrope_3d_apply_kernel(
    const scalar_t* __restrict__ q_in,
    const scalar_t* __restrict__ k_in,
    const long long* __restrict__ t_coord,
    const long long* __restrict__ h_coord,
    const long long* __restrict__ w_coord,
    const float* __restrict__ inv_freq,
    const int* __restrict__ mrope_axis,
    scalar_t* __restrict__ q_out,
    scalar_t* __restrict__ k_out,
    int B,
    int H,
    int T,
    int n_pairs,
    long long q_sb, long long q_sh, long long q_st,
    long long k_sb, long long k_sh, long long k_st,
    int do_q,
    int do_k,
    int is_bwd,
    int out_bthd
) {
    const int t_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t_blocks = (T + 3) >> 2;
    const int b = blockIdx.x / t_blocks;
    const int tb = blockIdx.x - b * t_blocks;
    const int t = tb * 4 + t_local;
    if (b >= B || t >= T) return;

    const long long bt = (long long)b * T + t;
    const long long tc = t_coord[bt];
    const long long hc = h_coord[bt];
    const long long wc = w_coord[bt];
    const int dh = n_pairs << 1;

    for (int p = lane; p < n_pairs; p += 32) {
        const int ax = mrope_axis[p];
        const long long coord = (ax == 0) ? tc : ((ax == 1) ? hc : wc);
        const float angle = (float)coord * inv_freq[p];
        float s, c;
        sincosf(angle, &s, &c);
        if (is_bwd) s = -s;

        const int col = p << 1;
        const long long out_base = out_bthd
            ? (((long long)b * T + t) * H * dh + col)
            : (((long long)b * H * T + t) * dh + col);
        const long long out_h_stride = out_bthd ? (long long)dh : ((long long)T * dh);

        if (do_q) {
            const long long q_in_base = (long long)b * q_sb + (long long)t * q_st + col;
            for (int h = 0; h < H; ++h) {
                const long long in_off = q_in_base + (long long)h * q_sh;
                const long long out_off = out_base + (long long)h * out_h_stride;
#if USE_BF16
                const unsigned int u = *reinterpret_cast<const unsigned int*>(q_in + in_off);
                const float x1 = __uint_as_float(u << 16);
                const float x2 = __uint_as_float(u & 0xFFFF0000u);
                const float y1 = x1 * c - x2 * s;
                const float y2 = x1 * s + x2 * c;
                *reinterpret_cast<unsigned int*>(q_out + out_off) = pack_bf16x2(y1, y2);
#else
                const float2 v = *reinterpret_cast<const float2*>(q_in + in_off);
                *reinterpret_cast<float2*>(q_out + out_off) = make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
#endif
            }
        }
        if (do_k) {
            const long long k_in_base = (long long)b * k_sb + (long long)t * k_st + col;
            for (int h = 0; h < H; ++h) {
                const long long in_off = k_in_base + (long long)h * k_sh;
                const long long out_off = out_base + (long long)h * out_h_stride;
#if USE_BF16
                const unsigned int u = *reinterpret_cast<const unsigned int*>(k_in + in_off);
                const float x1 = __uint_as_float(u << 16);
                const float x2 = __uint_as_float(u & 0xFFFF0000u);
                const float y1 = x1 * c - x2 * s;
                const float y2 = x1 * s + x2 * c;
                *reinterpret_cast<unsigned int*>(k_out + out_off) = pack_bf16x2(y1, y2);
#else
                const float2 v = *reinterpret_cast<const float2*>(k_in + in_off);
                *reinterpret_cast<float2*>(k_out + out_off) = make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
#endif
            }
        }
    }
}
"""


_L1_SLIDING_ATTN_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// Zero-spill BF16 Tensor Core (mma.m16n8k16) FlashAttention for L1 SlidingWindowMRoPEAttention.
// Supports arbitrary T, multi-doc, intra-frame bidirectional across window boundaries,
// fused sink_sigma LSE gating, and O(B * T / 64) tile metadata (ZERO [B, 1, T, T] mask tensor!).

#define L1_LOG2E 1.4426950408889634f

static __device__ __forceinline__ unsigned int l1_smem_u32(const void* ptr) {
    unsigned int addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr) : "l"(ptr)
    );
    return addr;
}

static __device__ __forceinline__ void l1_cp_async_16(unsigned int dst_smem, const void* src_glb, int src_bytes) {
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst_smem), "l"(src_glb), "r"(src_bytes)
    );
}

static __device__ __forceinline__ void l1_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

static __device__ __forceinline__ void l1_cp_async_wait_0() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

static __device__ __forceinline__ void l1_ldmatrix_x4(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void l1_ldmatrix_x2(
    unsigned int &r0, unsigned int &r1,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void l1_ldmatrix_x2_trans(
    unsigned int &r0, unsigned int &r1,
    unsigned int smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

static __device__ __forceinline__ void l1_mma_m16n8k16_bf16(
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

static __device__ __forceinline__ int l1_swz64(int r, int c) {
    return (r * 64) + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7));
}

static __device__ __forceinline__ int l1_vis_pred(
    int qi, int kj, int dq, int dk, int fq, int fk, int T, int window_size, int has_frames
) {
    if (qi >= T || kj >= T || dq != dk) return 0;
    const int causal_win = (kj <= qi) && ((qi - kj) < window_size);
    const int same_frame = has_frames && (fq >= 0) && (fq == fk);
    return causal_win || same_frame;
}

static __device__ __forceinline__ void l1_load_tile64x64(
    unsigned short* sh,
    const unsigned short* __restrict__ src_bh,
    int t0, int T, int tid, long long t_stride
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int gt = t0 + r;
        const int valid = (gt < T);
        const int safe_t = valid ? gt : 0;
        l1_cp_async_16(
            l1_smem_u32(sh + l1_swz64(r, c8 << 3)),
            src_bh + (long long)safe_t * t_stride + (c8 << 3),
            valid ? 16 : 0
        );
    }
}

static __device__ __forceinline__ void l1_load_tile32x64(
    unsigned short* sh,
    const unsigned short* __restrict__ src_bh,
    int t0, int T, int tid, long long t_stride
) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int gt = t0 + r;
        const int valid = (gt < T);
        const int safe_t = valid ? gt : 0;
        l1_cp_async_16(
            l1_smem_u32(sh + l1_swz64(r, c8 << 3)),
            src_bh + (long long)safe_t * t_stride + (c8 << 3),
            valid ? 16 : 0
        );
    }
}

// Per-64-token tile bounding box: (doc_min, doc_max, frm_min, frm_max).
// frm_max == -1 means tile contains no frame token (frame_id >= 0).
extern "C" __global__ __launch_bounds__(64) void l1_sliding_attn_meta_kernel(
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    int4* __restrict__ tile_meta,
    int B,
    int T,
    int n_tiles,
    int has_frames
) {
    const int tile = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B || tile >= n_tiles) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = tile * 64 + tid;

    int dmin = 2147483647;
    int dmax = -2147483648;
    int fmin = 2147483647;
    int fmax = -1;

    if (t < T) {
        const long long off = (long long)b * T + t;
        const int d = doc_id[off];
        dmin = d;
        dmax = d;
        if (has_frames) {
            const int f = frame_id[off];
            if (f >= 0) {
                fmin = f;
                fmax = f;
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        dmin = min(dmin, __shfl_xor_sync(0xffffffffu, dmin, mask));
        dmax = max(dmax, __shfl_xor_sync(0xffffffffu, dmax, mask));
        fmin = min(fmin, __shfl_xor_sync(0xffffffffu, fmin, mask));
        fmax = max(fmax, __shfl_xor_sync(0xffffffffu, fmax, mask));
    }

    __shared__ int sh[2][4];
    if (lane == 0) {
        sh[warp][0] = dmin;
        sh[warp][1] = dmax;
        sh[warp][2] = fmin;
        sh[warp][3] = fmax;
    }
    __syncthreads();

    if (tid == 0) {
        tile_meta[(long long)b * n_tiles + tile] = make_int4(
            min(sh[0][0], sh[1][0]),
            max(sh[0][1], sh[1][1]),
            min(sh[0][2], sh[1][2]),
            max(sh[0][3], sh[1][3])
        );
    }
}

#if USE_BF16
extern "C" __global__ __launch_bounds__(128) void l1_sliding_attn_fwd_d64_kernel(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const int4* __restrict__ tile_meta,
    const float* __restrict__ sink_sigma,
    unsigned short* __restrict__ O,
    float* __restrict__ lse_log2_out,
    int B,
    int H,
    int T,
    int n_tiles,
    int window_size,
    float scale_log2,
    int has_frames,
    int is_bthd
) {
    const int qt = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H || qt >= n_tiles) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    const int q0 = qt * 64;
    const int q_end = (q0 + 64 < T) ? (q0 + 64) : T;
    const int qr0 = q0 + warp * 16 + grp;
    const int qr1 = qr0 + 8;

    const long long bh = (long long)b * H + h;
    const long long t_stride = is_bthd ? ((long long)H * 64) : 64LL;
    const long long bh_off = is_bthd ? (((long long)b * T * H + h) * 64) : (bh * (long long)T * 64);
    const unsigned short* q_bh = Q + bh_off;
    const unsigned short* k_bh = K + bh_off;
    const unsigned short* v_bh = V + bh_off;
    const int* doc_b = doc_id + (long long)b * T;
    const int* frm_b = frame_id + (long long)b * T;
    const long long meta_base = (long long)b * n_tiles;

    __shared__ __align__(16) unsigned short sh_K[64 * 64];
    __shared__ __align__(16) unsigned short sh_V[64 * 64];
    __shared__ int sh_doc_k[64];
    __shared__ int sh_frm_k[64];

    // Load Q[q0:q0+64, :] via sh_K, keep in regs across KV loop
    l1_load_tile64x64(sh_K, q_bh, q0, T, tid, t_stride);
    l1_cp_async_commit();
    l1_cp_async_wait_0();
    __syncthreads();

    unsigned int q_reg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int a_r = warp * 16 + (lane & 15);
        const int a_c = ks * 16 + ((lane >> 4) << 3);
        l1_ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], l1_smem_u32(sh_K + l1_swz64(a_r, a_c)));
    }
    __syncthreads();

    const int dq0 = (qr0 < T) ? doc_b[qr0] : -2;
    const int dq1 = (qr1 < T) ? doc_b[qr1] : -2;
    const int fq0 = (has_frames && qr0 < T) ? frm_b[qr0] : -1;
    const int fq1 = (has_frames && qr1 < T) ? frm_b[qr1] : -1;
    const int4 qm = tile_meta[meta_base + qt];

    const float sink_log2 = sink_sigma[h] * L1_LOG2E;
    float m0 = sink_log2;
    float m1 = sink_log2;
    float l0 = 1.0f;
    float l1 = 1.0f;

    float o_acc[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o_acc[nd][0] = 0.0f; o_acc[nd][1] = 0.0f;
        o_acc[nd][2] = 0.0f; o_acc[nd][3] = 0.0f;
    }

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int k0 = kt * 64;
        const int k1 = (k0 + 64 < T) ? (k0 + 64) : T;
        const int4 km = tile_meta[meta_base + kt];
        if (qm.y < km.x || km.y < qm.x) continue;
        const int can_causal = (k0 <= q_end - 1) && (q0 - (k1 - 1) < window_size);
        const int can_frame = has_frames && (qm.w >= 0) && (km.w >= 0) && !(qm.w < km.z || km.w < qm.z);
        if (!can_causal && !can_frame) continue;

        const int all_vis = (qm.x == qm.y) && (km.x == km.y) && (qm.x == km.x)
                          && (k1 - 1 <= q0) && ((q_end - 1) - k0 < window_size)
                          && (k1 == k0 + 64) && (q_end == q0 + 64);

        l1_load_tile64x64(sh_K, k_bh, k0, T, tid, t_stride);
        l1_load_tile64x64(sh_V, v_bh, k0, T, tid, t_stride);
        l1_cp_async_commit();
        if (!all_vis && tid < 64) {
            const int gk = k0 + tid;
            sh_doc_k[tid] = (gk < T) ? doc_b[gk] : -1;
            sh_frm_k[tid] = (has_frames && gk < T) ? frm_b[gk] : -1;
        }
        l1_cp_async_wait_0();
        __syncthreads();

        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                unsigned int b0, b1;
                const int b_r = nt * 8 + (lane & 7);
                const int b_c = ks * 16 + (((lane >> 3) & 1) << 3);
                l1_ldmatrix_x2(b0, b1, l1_smem_u32(sh_K + l1_swz64(b_r, b_c)));
                l1_mma_m16n8k16_bf16(
                    c0, c1, c2, c3,
                    q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                    b0, b1, c0, c1, c2, c3
                );
            }
            s[nt][0] = c0; s[nt][1] = c1; s[nt][2] = c2; s[nt][3] = c3;
        }

        unsigned int vis_mask = 0xFFFFFFFFu;
        float rm0 = -3.402823466e+38f;
        float rm1 = -3.402823466e+38f;

        if (all_vis) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
                s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
                rm0 = fmaxf(rm0, fmaxf(s[nt][0], s[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            vis_mask = 0u;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int lc0 = nt * 8 + tig * 2;
                const int lc1 = lc0 + 1;
                const int kc0 = k0 + lc0;
                const int kc1 = k0 + lc1;
                const int dk0 = sh_doc_k[lc0];
                const int dk1 = sh_doc_k[lc1];
                const int fk0 = has_frames ? sh_frm_k[lc0] : -1;
                const int fk1 = has_frames ? sh_frm_k[lc1] : -1;

                const int v0 = l1_vis_pred(qr0, kc0, dq0, dk0, fq0, fk0, T, window_size, has_frames);
                const int v1 = l1_vis_pred(qr0, kc1, dq0, dk1, fq0, fk1, T, window_size, has_frames);
                const int v2 = l1_vis_pred(qr1, kc0, dq1, dk0, fq1, fk0, T, window_size, has_frames);
                const int v3 = l1_vis_pred(qr1, kc1, dq1, dk1, fq1, fk1, T, window_size, has_frames);

                const int shift = nt << 2;
                vis_mask |= ((unsigned int)(v0 | (v1 << 1) | (v2 << 2) | (v3 << 3))) << shift;

                s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
                s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
                if (v0) rm0 = fmaxf(rm0, s[nt][0]);
                if (v1) rm0 = fmaxf(rm0, s[nt][1]);
                if (v2) rm1 = fmaxf(rm1, s[nt][2]);
                if (v3) rm1 = fmaxf(rm1, s[nt][3]);
            }
        }

        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float alpha0 = exp2f(m0 - m0_new);
        const float alpha1 = exp2f(m1 - m1_new);
        m0 = m0_new;
        m1 = m1_new;
        l0 *= alpha0;
        l1 *= alpha1;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            o_acc[nd][0] *= alpha0; o_acc[nd][1] *= alpha0;
            o_acc[nd][2] *= alpha1; o_acc[nd][3] *= alpha1;
        }

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        if (all_vis) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] = exp2f(s[nt][0] - m0);
                s[nt][1] = exp2f(s[nt][1] - m0);
                s[nt][2] = exp2f(s[nt][2] - m1);
                s[nt][3] = exp2f(s[nt][3] - m1);
                sum0 += s[nt][0] + s[nt][1];
                sum1 += s[nt][2] + s[nt][3];
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const unsigned int mb = vis_mask >> (nt << 2);
                const float p0 = (mb & 1u) ? exp2f(s[nt][0] - m0) : 0.0f;
                const float p1 = (mb & 2u) ? exp2f(s[nt][1] - m0) : 0.0f;
                const float p2 = (mb & 4u) ? exp2f(s[nt][2] - m1) : 0.0f;
                const float p3 = (mb & 8u) ? exp2f(s[nt][3] - m1) : 0.0f;
                s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
                sum0 += p0 + p1;
                sum1 += p2 + p3;
            }
        }

        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 += sum0;
        l1 += sum1;

        #pragma unroll
        for (int kt_v = 0; kt_v < 4; ++kt_v) {
            const unsigned int a0 = pack_bf16x2(s[2 * kt_v][0], s[2 * kt_v][1]);
            const unsigned int a1 = pack_bf16x2(s[2 * kt_v][2], s[2 * kt_v][3]);
            const unsigned int a2 = pack_bf16x2(s[2 * kt_v + 1][0], s[2 * kt_v + 1][1]);
            const unsigned int a3 = pack_bf16x2(s[2 * kt_v + 1][2], s[2 * kt_v + 1][3]);
            #pragma unroll
            for (int nd = 0; nd < 8; ++nd) {
                unsigned int b0, b1;
                const int v_r = kt_v * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                const int v_c = nd * 8;
                l1_ldmatrix_x2_trans(b0, b1, l1_smem_u32(sh_V + l1_swz64(v_r, v_c)));
                l1_mma_m16n8k16_bf16(
                    o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3],
                    a0, a1, a2, a3, b0, b1,
                    o_acc[nd][0], o_acc[nd][1], o_acc[nd][2], o_acc[nd][3]
                );
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    unsigned short* o_bh = O + bh_off;
    if (qr0 < T) {
        unsigned short* o_r0 = o_bh + (long long)qr0 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(o_r0 + c) = pack_bf16x2(o_acc[nd][0] * inv_l0, o_acc[nd][1] * inv_l0);
        }
        if (tig == 0) {
            lse_log2_out[bh * T + qr0] = m0 + log2f(l0);
        }
    }
    if (qr1 < T) {
        unsigned short* o_r1 = o_bh + (long long)qr1 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(o_r1 + c) = pack_bf16x2(o_acc[nd][2] * inv_l1, o_acc[nd][3] * inv_l1);
        }
        if (tig == 0) {
            lse_log2_out[bh * T + qr1] = m1 + log2f(l1);
        }
    }
}

// Computes D[b,h,t] = dot(dO, Y) and accumulates d_sink_sigma[h] = -sum exp2(sink_log2 - lse_log2) * D
extern "C" __global__ __launch_bounds__(128) void l1_sliding_attn_bwd_prep_d64_kernel(
    const unsigned short* __restrict__ Y,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ lse_log2,
    const float* __restrict__ sink_sigma,
    float* __restrict__ D_out,
    float* __restrict__ d_sigma_out,
    int B,
    int H,
    int T,
    int need_dsigma,
    int is_bthd
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 4 + warp;
    const int h = blockIdx.y;
    const int b = blockIdx.z;

    float d_sig_w = 0.0f;
    if (b < B && h < H && t < T) {
        const long long bh_t = ((long long)b * H + h) * T + t;
        const long long base = (is_bthd ? (((long long)b * T + t) * H + h) : bh_t) * 64;
        const unsigned int yv = *reinterpret_cast<const unsigned int*>(Y + base + lane * 2);
        const unsigned int dv = *reinterpret_cast<const unsigned int*>(dO + base + lane * 2);
        float s = __uint_as_float(yv << 16) * __uint_as_float(dv << 16)
                + __uint_as_float(yv & 0xFFFF0000u) * __uint_as_float(dv & 0xFFFF0000u);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) {
            D_out[bh_t] = s;
            if (need_dsigma) {
                const float sink_log2 = sink_sigma[h] * L1_LOG2E;
                const float p_sink = exp2f(sink_log2 - lse_log2[bh_t]);
                d_sig_w = -(p_sink * s);
            }
        }
    }

    if (need_dsigma) {
        __shared__ float sh_ds[4];
        if (lane == 0) sh_ds[warp] = d_sig_w;
        __syncthreads();
        if (threadIdx.x == 0) {
            const float tot = sh_ds[0] + sh_ds[1] + sh_ds[2] + sh_ds[3];
            atomicAdd(d_sigma_out + h, tot);
        }
    }
}

// KV-parallel zero-atomic backward for dK, dV (BC=64, 4 warps × 16 KV rows, Q sub-tile=16)
extern "C" __global__ __launch_bounds__(128) void l1_sliding_attn_bwd_dkdv_d64_kernel(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ lse_log2,
    const float* __restrict__ D_arr,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const int4* __restrict__ tile_meta,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int H,
    int T,
    int n_tiles,
    int window_size,
    float scale,
    float scale_log2,
    int has_frames,
    int is_bthd
) {
    const int kt = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H || kt >= n_tiles) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    const int k0 = kt * 64;
    const int k1 = (k0 + 64 < T) ? (k0 + 64) : T;
    const int kr0 = k0 + warp * 16 + grp;
    const int kr1 = kr0 + 8;

    const long long bh = (long long)b * H + h;
    const long long t_stride = is_bthd ? ((long long)H * 64) : 64LL;
    const long long bh_off = is_bthd ? (((long long)b * T * H + h) * 64) : (bh * (long long)T * 64);
    const unsigned short* q_bh = Q + bh_off;
    const unsigned short* k_bh = K + bh_off;
    const unsigned short* v_bh = V + bh_off;
    const unsigned short* do_bh = dO + bh_off;
    const float* lse_bh = lse_log2 + bh * T;
    const float* d_bh = D_arr + bh * T;
    const int* doc_b = doc_id + (long long)b * T;
    const int* frm_b = frame_id + (long long)b * T;
    const long long meta_base = (long long)b * n_tiles;

    __shared__ __align__(16) unsigned short sh_K[64 * 64];
    __shared__ __align__(16) unsigned short sh_V[64 * 64];
    __shared__ __align__(16) unsigned short sh_Q[16 * 64];
    __shared__ __align__(16) unsigned short sh_dO[16 * 64];
    __shared__ float sh_lse[16];
    __shared__ float sh_D[16];
    __shared__ int sh_doc_q[16];
    __shared__ int sh_frm_q[16];

    l1_load_tile64x64(sh_K, k_bh, k0, T, tid, t_stride);
    l1_load_tile64x64(sh_V, v_bh, k0, T, tid, t_stride);
    l1_cp_async_commit();

    const int dk0 = (kr0 < T) ? doc_b[kr0] : -1;
    const int dk1 = (kr1 < T) ? doc_b[kr1] : -1;
    const int fk0 = (has_frames && kr0 < T) ? frm_b[kr0] : -1;
    const int fk1 = (has_frames && kr1 < T) ? frm_b[kr1] : -1;
    const int4 km = tile_meta[meta_base + kt];

    float dk_acc[8][4];
    float dv_acc[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        dk_acc[nd][0] = 0.0f; dk_acc[nd][1] = 0.0f; dk_acc[nd][2] = 0.0f; dk_acc[nd][3] = 0.0f;
        dv_acc[nd][0] = 0.0f; dv_acc[nd][1] = 0.0f; dv_acc[nd][2] = 0.0f; dv_acc[nd][3] = 0.0f;
    }

    l1_cp_async_wait_0();
    __syncthreads();

    for (int qt = 0; qt < n_tiles; ++qt) {
        const int qt0 = qt * 64;
        const int qt1 = (qt0 + 64 < T) ? (qt0 + 64) : T;
        const int4 qm = tile_meta[meta_base + qt];
        if (qm.y < km.x || km.y < qm.x) continue;
        const int can_causal = (k0 <= qt1 - 1) && (qt0 - (k1 - 1) < window_size);
        const int can_frame = has_frames && (qm.w >= 0) && (km.w >= 0) && !(qm.w < km.z || km.w < qm.z);
        if (!can_causal && !can_frame) continue;

        const int all_vis_64 = (qm.x == qm.y) && (km.x == km.y) && (qm.x == km.x)
                             && (k1 - 1 <= qt0) && ((qt1 - 1) - k0 < window_size)
                             && (k1 == k0 + 64) && (qt1 == qt0 + 64);

        // Sub-tile 16 Q rows at a time (0 local spill on sm_89 & sm_120, smaller SMEM = 20 KB)
        for (int sub = 0; sub < 4; ++sub) {
            const int q_sub = qt0 + sub * 16;
            if (q_sub >= T) break;

            {
                const int r = tid >> 3;
                const int c8 = tid & 7;
                const int gt = q_sub + r;
                const int valid = (gt < T);
                const int safe_t = valid ? gt : 0;
                l1_cp_async_16(l1_smem_u32(sh_Q + l1_swz64(r, c8 << 3)), q_bh + (long long)safe_t * t_stride + (c8 << 3), valid ? 16 : 0);
                l1_cp_async_16(l1_smem_u32(sh_dO + l1_swz64(r, c8 << 3)), do_bh + (long long)safe_t * t_stride + (c8 << 3), valid ? 16 : 0);
            }
            l1_cp_async_commit();
            if (tid < 16) {
                const int gq = q_sub + tid;
                if (gq < T) {
                    sh_lse[tid] = lse_bh[gq];
                    sh_D[tid] = d_bh[gq];
                    sh_doc_q[tid] = doc_b[gq];
                    sh_frm_q[tid] = has_frames ? frm_b[gq] : -1;
                } else {
                    sh_lse[tid] = 0.0f;
                    sh_D[tid] = 0.0f;
                    sh_doc_q[tid] = -2;
                    sh_frm_q[tid] = -1;
                }
            }
            l1_cp_async_wait_0();
            __syncthreads();

            // S^T = K_w[16,64] @ Q[16,64]^T -> P^T[16,16] (2 m16n8 tiles = 8 regs!)
            float pt_f[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned int a0, a1, a2, a3, b0, b1;
                    l1_ldmatrix_x4(a0, a1, a2, a3, l1_smem_u32(sh_K + l1_swz64(warp * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3))));
                    l1_ldmatrix_x2(b0, b1, l1_smem_u32(sh_Q + l1_swz64(nt * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))));
                    l1_mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
                }
                const int lq0 = nt * 8 + tig * 2;
                const int lq1 = lq0 + 1;
                const float lse0 = sh_lse[lq0];
                const float lse1 = sh_lse[lq1];
                if (all_vis_64) {
                    pt_f[nt][0] = exp2f(c0 * scale_log2 - lse0);
                    pt_f[nt][1] = exp2f(c1 * scale_log2 - lse1);
                    pt_f[nt][2] = exp2f(c2 * scale_log2 - lse0);
                    pt_f[nt][3] = exp2f(c3 * scale_log2 - lse1);
                } else {
                    const int gq0 = q_sub + lq0;
                    const int gq1 = q_sub + lq1;
                    const int dq0 = sh_doc_q[lq0];
                    const int dq1 = sh_doc_q[lq1];
                    const int fq0 = has_frames ? sh_frm_q[lq0] : -1;
                    const int fq1 = has_frames ? sh_frm_q[lq1] : -1;
                    const int v0 = l1_vis_pred(gq0, kr0, dq0, dk0, fq0, fk0, T, window_size, has_frames);
                    const int v1 = l1_vis_pred(gq1, kr0, dq1, dk0, fq1, fk0, T, window_size, has_frames);
                    const int v2 = l1_vis_pred(gq0, kr1, dq0, dk1, fq0, fk1, T, window_size, has_frames);
                    const int v3 = l1_vis_pred(gq1, kr1, dq1, dk1, fq1, fk1, T, window_size, has_frames);
                    pt_f[nt][0] = v0 ? exp2f(c0 * scale_log2 - lse0) : 0.0f;
                    pt_f[nt][1] = v1 ? exp2f(c1 * scale_log2 - lse1) : 0.0f;
                    pt_f[nt][2] = v2 ? exp2f(c2 * scale_log2 - lse0) : 0.0f;
                    pt_f[nt][3] = v3 ? exp2f(c3 * scale_log2 - lse1) : 0.0f;
                }
            }

            // dV += P^T @ dO
            {
                const unsigned int a0 = pack_bf16x2(pt_f[0][0], pt_f[0][1]);
                const unsigned int a1 = pack_bf16x2(pt_f[0][2], pt_f[0][3]);
                const unsigned int a2 = pack_bf16x2(pt_f[1][0], pt_f[1][1]);
                const unsigned int a3 = pack_bf16x2(pt_f[1][2], pt_f[1][3]);
                const int dr = (lane & 7) + (((lane >> 3) & 1) << 3);
                #pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    unsigned int b0, b1;
                    l1_ldmatrix_x2_trans(b0, b1, l1_smem_u32(sh_dO + l1_swz64(dr, nd * 8)));
                    l1_mma_m16n8k16_bf16(
                        dv_acc[nd][0], dv_acc[nd][1], dv_acc[nd][2], dv_acc[nd][3],
                        a0, a1, a2, a3,
                        b0, b1, dv_acc[nd][0], dv_acc[nd][1], dv_acc[nd][2], dv_acc[nd][3]
                    );
                }
            }

            // dP^T = V_w[16,64] @ dO[16,64]^T
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned int a0, a1, a2, a3, b0, b1;
                    l1_ldmatrix_x4(a0, a1, a2, a3, l1_smem_u32(sh_V + l1_swz64(warp * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3))));
                    l1_ldmatrix_x2(b0, b1, l1_smem_u32(sh_dO + l1_swz64(nt * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))));
                    l1_mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
                }
                const int lq0 = nt * 8 + tig * 2;
                const float D0 = sh_D[lq0];
                const float D1 = sh_D[lq0 + 1];
                pt_f[nt][0] = pt_f[nt][0] * (c0 - D0);
                pt_f[nt][1] = pt_f[nt][1] * (c1 - D1);
                pt_f[nt][2] = pt_f[nt][2] * (c2 - D0);
                pt_f[nt][3] = pt_f[nt][3] * (c3 - D1);
            }

            // dK += dS^T @ Q (scale applied once at epilogue)
            {
                const unsigned int a0 = pack_bf16x2(pt_f[0][0], pt_f[0][1]);
                const unsigned int a1 = pack_bf16x2(pt_f[0][2], pt_f[0][3]);
                const unsigned int a2 = pack_bf16x2(pt_f[1][0], pt_f[1][1]);
                const unsigned int a3 = pack_bf16x2(pt_f[1][2], pt_f[1][3]);
                const int qr = (lane & 7) + (((lane >> 3) & 1) << 3);
                #pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    unsigned int b0, b1;
                    l1_ldmatrix_x2_trans(b0, b1, l1_smem_u32(sh_Q + l1_swz64(qr, nd * 8)));
                    l1_mma_m16n8k16_bf16(
                        dk_acc[nd][0], dk_acc[nd][1], dk_acc[nd][2], dk_acc[nd][3],
                        a0, a1, a2, a3, b0, b1,
                        dk_acc[nd][0], dk_acc[nd][1], dk_acc[nd][2], dk_acc[nd][3]
                    );
                }
            }
            __syncthreads();
        }
    }

    unsigned short* dk_bh = dK + bh_off;
    unsigned short* dv_bh = dV + bh_off;
    if (kr0 < T) {
        unsigned short* dkr0 = dk_bh + (long long)kr0 * t_stride;
        unsigned short* dvr0 = dv_bh + (long long)kr0 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(dkr0 + c) = pack_bf16x2(dk_acc[nd][0] * scale, dk_acc[nd][1] * scale);
            *reinterpret_cast<unsigned int*>(dvr0 + c) = pack_bf16x2(dv_acc[nd][0], dv_acc[nd][1]);
        }
    }
    if (kr1 < T) {
        unsigned short* dkr1 = dk_bh + (long long)kr1 * t_stride;
        unsigned short* dvr1 = dv_bh + (long long)kr1 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(dkr1 + c) = pack_bf16x2(dk_acc[nd][2] * scale, dk_acc[nd][3] * scale);
            *reinterpret_cast<unsigned int*>(dvr1 + c) = pack_bf16x2(dv_acc[nd][2], dv_acc[nd][3]);
        }
    }
}

// Q-parallel zero-atomic backward for dQ (BR=64, 4 warps × 16 Q rows, KV sub-tile=32)
extern "C" __global__ __launch_bounds__(128) void l1_sliding_attn_bwd_dq_d64_kernel(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ lse_log2,
    const float* __restrict__ D_arr,
    const int* __restrict__ doc_id,
    const int* __restrict__ frame_id,
    const int4* __restrict__ tile_meta,
    unsigned short* __restrict__ dQ,
    int B,
    int H,
    int T,
    int n_tiles,
    int window_size,
    float scale,
    float scale_log2,
    int has_frames,
    int is_bthd
) {
    const int qt = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H || qt >= n_tiles) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    const int q0 = qt * 64;
    const int q_end = (q0 + 64 < T) ? (q0 + 64) : T;
    const int qr0 = q0 + warp * 16 + grp;
    const int qr1 = qr0 + 8;

    const long long bh = (long long)b * H + h;
    const long long t_stride = is_bthd ? ((long long)H * 64) : 64LL;
    const long long bh_off = is_bthd ? (((long long)b * T * H + h) * 64) : (bh * (long long)T * 64);
    const unsigned short* q_bh = Q + bh_off;
    const unsigned short* k_bh = K + bh_off;
    const unsigned short* v_bh = V + bh_off;
    const unsigned short* do_bh = dO + bh_off;
    const float* lse_bh = lse_log2 + bh * T;
    const float* d_bh = D_arr + bh * T;
    const int* doc_b = doc_id + (long long)b * T;
    const int* frm_b = frame_id + (long long)b * T;
    const long long meta_base = (long long)b * n_tiles;

    __shared__ __align__(16) unsigned short sh_K[64 * 64];  // 8 KB (used initially to load Q/dO 32 rows at a time!)
    __shared__ __align__(16) unsigned short sh_V[32 * 64];  // 4 KB
    __shared__ int sh_doc_k[32];
    __shared__ int sh_frm_k[32];

    unsigned int q_reg[4][4];
    unsigned int do_reg[4][4];
    // Load Q into regs via sh_K
    l1_load_tile64x64(sh_K, q_bh, q0, T, tid, t_stride);
    l1_cp_async_commit();
    l1_cp_async_wait_0();
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        l1_ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                       l1_smem_u32(sh_K + l1_swz64(warp * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3))));
    }
    __syncthreads();

    l1_load_tile64x64(sh_K, do_bh, q0, T, tid, t_stride);
    l1_cp_async_commit();
    l1_cp_async_wait_0();
    __syncthreads();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        l1_ldmatrix_x4(do_reg[ks][0], do_reg[ks][1], do_reg[ks][2], do_reg[ks][3],
                       l1_smem_u32(sh_K + l1_swz64(warp * 16 + (lane & 15), ks * 16 + ((lane >> 4) << 3))));
    }
    __syncthreads();

    const int dq0 = (qr0 < T) ? doc_b[qr0] : -2;
    const int dq1 = (qr1 < T) ? doc_b[qr1] : -2;
    const int fq0 = (has_frames && qr0 < T) ? frm_b[qr0] : -1;
    const int fq1 = (has_frames && qr1 < T) ? frm_b[qr1] : -1;
    const float lse0 = (qr0 < T) ? lse_bh[qr0] : 0.0f;
    const float lse1 = (qr1 < T) ? lse_bh[qr1] : 0.0f;
    const float D0 = (qr0 < T) ? d_bh[qr0] : 0.0f;
    const float D1 = (qr1 < T) ? d_bh[qr1] : 0.0f;
    const int4 qm = tile_meta[meta_base + qt];

    float dq_acc[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        dq_acc[nd][0] = 0.0f; dq_acc[nd][1] = 0.0f; dq_acc[nd][2] = 0.0f; dq_acc[nd][3] = 0.0f;
    }

    for (int kt = 0; kt < n_tiles; ++kt) {
        const int k0 = kt * 64;
        const int k1 = (k0 + 64 < T) ? (k0 + 64) : T;
        const int4 km = tile_meta[meta_base + kt];
        if (qm.y < km.x || km.y < qm.x) continue;
        const int can_causal = (k0 <= q_end - 1) && (q0 - (k1 - 1) < window_size);
        const int can_frame = has_frames && (qm.w >= 0) && (km.w >= 0) && !(qm.w < km.z || km.w < qm.z);
        if (!can_causal && !can_frame) continue;

        const int all_vis_64 = (qm.x == qm.y) && (km.x == km.y) && (qm.x == km.x)
                             && (k1 - 1 <= q0) && ((q_end - 1) - k0 < window_size)
                             && (k1 == k0 + 64) && (q_end == q0 + 64);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_sub = k0 + sub * 32;
            if (k_sub >= T) break;

            l1_load_tile32x64(sh_K, k_bh, k_sub, T, tid, t_stride);
            l1_load_tile32x64(sh_V, v_bh, k_sub, T, tid, t_stride);
            l1_cp_async_commit();
            if (!all_vis_64 && tid < 32) {
                const int gk = k_sub + tid;
                sh_doc_k[tid] = (gk < T) ? doc_b[gk] : -1;
                sh_frm_k[tid] = (has_frames && gk < T) ? frm_b[gk] : -1;
            }
            l1_cp_async_wait_0();
            __syncthreads();

            float p_f[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned int b0, b1;
                    l1_ldmatrix_x2(b0, b1, l1_smem_u32(sh_K + l1_swz64(nt * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))));
                    l1_mma_m16n8k16_bf16(
                        c0, c1, c2, c3,
                        q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                        b0, b1, c0, c1, c2, c3
                    );
                }
                if (all_vis_64) {
                    p_f[nt][0] = exp2f(c0 * scale_log2 - lse0);
                    p_f[nt][1] = exp2f(c1 * scale_log2 - lse0);
                    p_f[nt][2] = exp2f(c2 * scale_log2 - lse1);
                    p_f[nt][3] = exp2f(c3 * scale_log2 - lse1);
                } else {
                    const int lc0 = nt * 8 + tig * 2;
                    const int lc1 = lc0 + 1;
                    const int kc0 = k_sub + lc0;
                    const int kc1 = k_sub + lc1;
                    const int dk0 = sh_doc_k[lc0];
                    const int dk1 = sh_doc_k[lc1];
                    const int fk0 = has_frames ? sh_frm_k[lc0] : -1;
                    const int fk1 = has_frames ? sh_frm_k[lc1] : -1;
                    const int v0 = l1_vis_pred(qr0, kc0, dq0, dk0, fq0, fk0, T, window_size, has_frames);
                    const int v1 = l1_vis_pred(qr0, kc1, dq0, dk1, fq0, fk1, T, window_size, has_frames);
                    const int v2 = l1_vis_pred(qr1, kc0, dq1, dk0, fq1, fk0, T, window_size, has_frames);
                    const int v3 = l1_vis_pred(qr1, kc1, dq1, dk1, fq1, fk1, T, window_size, has_frames);
                    p_f[nt][0] = v0 ? exp2f(c0 * scale_log2 - lse0) : 0.0f;
                    p_f[nt][1] = v1 ? exp2f(c1 * scale_log2 - lse0) : 0.0f;
                    p_f[nt][2] = v2 ? exp2f(c2 * scale_log2 - lse1) : 0.0f;
                    p_f[nt][3] = v3 ? exp2f(c3 * scale_log2 - lse1) : 0.0f;
                }
            }

            // dP = dO @ V^T -> dS = P * (dP - D)
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned int b0, b1;
                    l1_ldmatrix_x2(b0, b1, l1_smem_u32(sh_V + l1_swz64(nt * 8 + (lane & 7), ks * 16 + (((lane >> 3) & 1) << 3))));
                    l1_mma_m16n8k16_bf16(
                        c0, c1, c2, c3,
                        do_reg[ks][0], do_reg[ks][1], do_reg[ks][2], do_reg[ks][3],
                        b0, b1, c0, c1, c2, c3
                    );
                }
                p_f[nt][0] = p_f[nt][0] * (c0 - D0);
                p_f[nt][1] = p_f[nt][1] * (c1 - D0);
                p_f[nt][2] = p_f[nt][2] * (c2 - D1);
                p_f[nt][3] = p_f[nt][3] * (c3 - D1);
            }

            // dQ += dS @ K
            #pragma unroll
            for (int kt_k = 0; kt_k < 2; ++kt_k) {
                const unsigned int a0 = pack_bf16x2(p_f[2 * kt_k][0], p_f[2 * kt_k][1]);
                const unsigned int a1 = pack_bf16x2(p_f[2 * kt_k][2], p_f[2 * kt_k][3]);
                const unsigned int a2 = pack_bf16x2(p_f[2 * kt_k + 1][0], p_f[2 * kt_k + 1][1]);
                const unsigned int a3 = pack_bf16x2(p_f[2 * kt_k + 1][2], p_f[2 * kt_k + 1][3]);
                #pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    unsigned int b0, b1;
                    const int kr = kt_k * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
                    l1_ldmatrix_x2_trans(b0, b1, l1_smem_u32(sh_K + l1_swz64(kr, nd * 8)));
                    l1_mma_m16n8k16_bf16(
                        dq_acc[nd][0], dq_acc[nd][1], dq_acc[nd][2], dq_acc[nd][3],
                        a0, a1, a2, a3, b0, b1,
                        dq_acc[nd][0], dq_acc[nd][1], dq_acc[nd][2], dq_acc[nd][3]
                    );
                }
            }
            __syncthreads();
        }
    }

    unsigned short* dq_bh = dQ + bh_off;
    if (qr0 < T) {
        unsigned short* dqr0 = dq_bh + (long long)qr0 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(dqr0 + c) = pack_bf16x2(dq_acc[nd][0] * scale, dq_acc[nd][1] * scale);
        }
    }
    if (qr1 < T) {
        unsigned short* dqr1 = dq_bh + (long long)qr1 * t_stride;
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            const int c = nd * 8 + tig * 2;
            *reinterpret_cast<unsigned int*>(dqr1 + c) = pack_bf16x2(dq_acc[nd][2] * scale, dq_acc[nd][3] * scale);
        }
    }
}
#endif
"""


def _get_mrope_3d_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    key = ("mrope_3d_ieee", _dtype_code(dtype), maj, min_)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached
    _init_cuda_and_nvrtc()
    raw_bin, bin_kind, cache_hit = _compile_with_cache(
        "mrope_3d_ieee",
        _MROPE_3D_CUDA_SOURCE,
        maj,
        min_,
        [f"-DUSE_BF16={_dtype_code(dtype)}"],
    )
    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (mrope_3d_ieee/{bin_kind}) 失败：{rc}")
    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in ("mrope_3d_coords_kernel", "mrope_3d_apply_kernel"):
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (mrope_3d_ieee/{name}) 失败：{rc}")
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
    entry = {"module": mod, "funcs": funcs, "meta": meta, "bin_kind": bin_kind, "cache_hit": cache_hit}
    _MODULE_CACHE[key] = entry
    return entry


def _get_l1_sliding_attn_module(device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module(
        "l1_sliding_attn",
        _L1_SLIDING_ATTN_CUDA_SOURCE,
        [
            "l1_sliding_attn_meta_kernel",
            "l1_sliding_attn_fwd_d64_kernel",
            "l1_sliding_attn_bwd_prep_d64_kernel",
            "l1_sliding_attn_bwd_dkdv_d64_kernel",
            "l1_sliding_attn_bwd_dq_d64_kernel",
        ],
        1,
        maj,
        min_,
    )


def _compute_3d_interleaved_mrope_coords_eager(
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    t_phys: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = doc_id.shape
    if T == 0:
        z = torch.zeros((B, 0), dtype=torch.int64, device=doc_id.device)
        return z, z, z
    if T == 1:
        t_c = torch.zeros((B, 1), dtype=torch.int64, device=doc_id.device)
        is_vis = (modality_id == 1)
        h_c = torch.where(is_vis, h_pos.to(torch.int64), t_c)
        w_c = torch.where(is_vis, w_pos.to(torch.int64), t_c)
        return t_c, h_c, w_c

    t_80 = torch.round(t_phys.float() / 0.08).to(torch.int64)
    same_doc = (doc_id[:, 1:] == doc_id[:, :-1])
    both_mm = (modality_id[:, 1:] != 0) & (modality_id[:, :-1] != 0)
    dt_80 = (t_80[:, 1:] - t_80[:, :-1]).clamp_min(0)
    step_delta = torch.where(same_doc, torch.where(both_mm, dt_80, torch.ones_like(dt_80)), torch.zeros_like(dt_80))

    raw_pos = torch.cat([torch.zeros((B, 1), dtype=torch.int64, device=doc_id.device), step_delta.cumsum(dim=1)], dim=1)
    is_doc_start = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=doc_id.device), ~same_doc], dim=1)
    doc_base, _ = torch.cummax(torch.where(is_doc_start, raw_pos, torch.zeros_like(raw_pos)), dim=1)
    t_coord = raw_pos - doc_base

    is_vis = (modality_id == 1)
    h_coord = torch.where(is_vis, t_coord + h_pos.to(torch.int64), t_coord)
    w_coord = torch.where(is_vis, t_coord + w_pos.to(torch.int64), t_coord)
    return t_coord, h_coord, w_coord


def _interleaved_mrope_3d_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    t_phys: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axis: torch.Tensor | None = None,
    layout: str = "bhtd",
) -> tuple[torch.Tensor, torch.Tensor]:
    if layout not in ("bhtd", "bthd"):
        raise ValueError(f"layout 必须为 'bhtd' 或 'bthd'，得到 {layout!r}")
    t_coord, h_coord, w_coord = _compute_3d_interleaved_mrope_coords_eager(doc_id, modality_id, t_phys, h_pos, w_pos)
    n_pairs = inv_freq.numel()
    axis = mrope_axis if mrope_axis is not None else (torch.arange(n_pairs, device=inv_freq.device) % 3)
    coords = torch.where(
        axis.view(1, 1, n_pairs) == 0,
        t_coord.unsqueeze(-1),
        torch.where(axis.view(1, 1, n_pairs) == 1, h_coord.unsqueeze(-1), w_coord.unsqueeze(-1)),
    ).float()
    freqs = coords * inv_freq.view(1, 1, n_pairs)
    unsq_dim = 2 if layout == "bthd" else 1
    cos = freqs.cos().unsqueeze(unsq_dim).to(dtype=q.dtype)
    sin = freqs.sin().unsqueeze(unsq_dim).to(dtype=q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xv = x.view(*x.shape[:-1], n_pairs, 2)
        x1, x2 = xv[..., 0], xv[..., 1]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    return _rot(q), _rot(k)


def _as_mrope_strided_input(x: torch.Tensor, dtype: torch.dtype, is_bthd: bool = False) -> tuple[torch.Tensor, tuple[int, int, int]]:
    if x.dtype != dtype or x.stride(-1) != 1 or (x.data_ptr() & 7) != 0:
        x = x.to(dtype=dtype).contiguous()
    else:
        s0, s1, s2, _ = x.stride()
        # Pair-aligned 4B (BF16) or 8B (FP32) offsets required for uint / float2 loads
        if (s0 & 1) != 0 or (s1 & 1) != 0 or (s2 & 1) != 0:
            x = x.contiguous()
    if is_bthd:
        return x, (int(x.stride(0)), int(x.stride(2)), int(x.stride(1)))
    return x, (int(x.stride(0)), int(x.stride(1)), int(x.stride(2)))


class _FusedInterleavedMRoPE3DNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        doc_id: torch.Tensor,
        modality_id: torch.Tensor,
        t_phys: torch.Tensor,
        h_pos: torch.Tensor,
        w_pos: torch.Tensor,
        inv_freq: torch.Tensor,
        mrope_axis: torch.Tensor,
        is_bthd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if is_bthd:
            B, T, H, dh = q.shape
            out_shape = (B, T, H, dh)
        else:
            B, H, T, dh = q.shape
            out_shape = (B, H, T, dh)
        n_pairs = dh >> 1
        dtype = q.dtype
        dev = q.device

        q_in, q_str = _as_mrope_strided_input(q, dtype, is_bthd)
        k_in, k_str = _as_mrope_strided_input(k, dtype, is_bthd)
        q_out = torch.empty(out_shape, dtype=dtype, device=dev)
        k_out = torch.empty(out_shape, dtype=dtype, device=dev)

        if B == 0 or H == 0 or T == 0:
            ctx.save_for_backward(
                torch.empty((B, 0), dtype=torch.int64, device=dev),
                torch.empty((B, 0), dtype=torch.int64, device=dev),
                torch.empty((B, 0), dtype=torch.int64, device=dev),
                inv_freq, mrope_axis,
            )
            ctx.meta = (B, H, T, n_pairs, dtype, k.dtype, bool(is_bthd))
            return q_out, k_out

        doc_c = doc_id if (doc_id.dtype in (torch.int32, torch.int64) and doc_id.is_contiguous()) else doc_id.to(torch.int32).contiguous()
        doc_is_i64 = 1 if doc_c.dtype == torch.int64 else 0
        mod_c = modality_id if (modality_id.dtype in (torch.uint8, torch.int32, torch.int64) and modality_id.is_contiguous()) else modality_id.to(torch.uint8).contiguous()
        mod_kind = 0 if mod_c.dtype == torch.uint8 else (1 if mod_c.dtype == torch.int32 else 2)
        tp_c = t_phys if (t_phys.dtype == torch.float32 and t_phys.is_contiguous()) else t_phys.to(torch.float32).contiguous()
        hw_dt = torch.int64 if (h_pos.dtype == torch.int64 or w_pos.dtype == torch.int64) else torch.int32
        hp_c = h_pos if (h_pos.dtype == hw_dt and h_pos.is_contiguous()) else h_pos.to(hw_dt).contiguous()
        wp_c = w_pos if (w_pos.dtype == hw_dt and w_pos.is_contiguous()) else w_pos.to(hw_dt).contiguous()
        hw_is_i64 = 1 if hw_dt == torch.int64 else 0
        invf_c = inv_freq if (inv_freq.dtype == torch.float32 and inv_freq.is_contiguous()) else inv_freq.to(torch.float32).contiguous()
        axis_c = mrope_axis if (mrope_axis.dtype == torch.int32 and mrope_axis.is_contiguous()) else mrope_axis.to(torch.int32).contiguous()

        t_coord = torch.empty((B, T), dtype=torch.int64, device=dev)
        h_coord = torch.empty((B, T), dtype=torch.int64, device=dev)
        w_coord = torch.empty((B, T), dtype=torch.int64, device=dev)

        mod = _get_mrope_3d_module(dtype, dev)
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, i64, pa = sc.u64, sc.i32, sc.i64, sc.ptrs_arr

        # 1) Segmented scan coords kernel
        u64[0].value = doc_c.data_ptr()
        u64[1].value = mod_c.data_ptr()
        u64[2].value = tp_c.data_ptr()
        u64[3].value = hp_c.data_ptr()
        u64[4].value = wp_c.data_ptr()
        u64[5].value = t_coord.data_ptr()
        u64[6].value = h_coord.data_ptr()
        u64[7].value = w_coord.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = doc_is_i64
        i32[3].value = mod_kind
        i32[4].value = hw_is_i64
        for idx in range(8):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(5):
            pa[8 + idx] = sc.i32_addr[idx]
        _launch_raw(mod["funcs"]["mrope_3d_coords_kernel"], B, 1, 1, 128, 1, 1, stream_ptr, pa)

        # 2) Rotate q & k (zero transpose copy in both bhtd and bthd!)
        c_u64 = (ctypes.c_uint64 * 9)(
            q_in.data_ptr(), k_in.data_ptr(),
            t_coord.data_ptr(), h_coord.data_ptr(), w_coord.data_ptr(),
            invf_c.data_ptr(), axis_c.data_ptr(),
            q_out.data_ptr(), k_out.data_ptr(),
        )
        c_i32 = (ctypes.c_int32 * 8)(B, H, T, n_pairs, 1, 1, 0, 1 if is_bthd else 0)
        c_i64 = (ctypes.c_int64 * 6)(q_str[0], q_str[1], q_str[2], k_str[0], k_str[1], k_str[2])
        pa_a = (ctypes.c_void_p * 23)()
        bu, bi, bl = ctypes.addressof(c_u64), ctypes.addressof(c_i32), ctypes.addressof(c_i64)
        for idx in range(9):
            pa_a[idx] = bu + idx * 8
        for idx in range(4):
            pa_a[9 + idx] = bi + idx * 4
        for idx in range(6):
            pa_a[13 + idx] = bl + idx * 8
        pa_a[19] = bi + 4 * 4
        pa_a[20] = bi + 5 * 4
        pa_a[21] = bi + 6 * 4
        pa_a[22] = bi + 7 * 4
        grid_x = B * ((T + 3) >> 2)
        _launch_raw(mod["funcs"]["mrope_3d_apply_kernel"], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa_a)

        ctx.save_for_backward(t_coord, h_coord, w_coord, invf_c, axis_c)
        ctx.meta = (B, H, T, n_pairs, dtype, k.dtype, bool(is_bthd))
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        t_coord, h_coord, w_coord, invf_c, axis_c = ctx.saved_tensors
        B, H, T, n_pairs, q_dt, k_dt, is_bthd = ctx.meta
        need_dq = ctx.needs_input_grad[0] and (dq_out is not None)
        need_dk = ctx.needs_input_grad[1] and (dk_out is not None)
        if not (need_dq or need_dk):
            return (None,) * 10
        dh = n_pairs << 1
        out_shape = (B, T, H, dh) if is_bthd else (B, H, T, dh)
        dev = t_coord.device
        if B == 0 or H == 0 or T == 0:
            gq = torch.zeros(out_shape, dtype=q_dt, device=dev) if need_dq else None
            gk = torch.zeros(out_shape, dtype=k_dt, device=dev) if need_dk else None
            return gq, gk, None, None, None, None, None, None, None, None

        dq_in, dq_str = _as_mrope_strided_input(dq_out, q_dt, is_bthd) if need_dq else (None, (0, 0, 0))
        dk_in, dk_str = _as_mrope_strided_input(dk_out, q_dt, is_bthd) if need_dk else (None, (0, 0, 0))
        gq = torch.empty(out_shape, dtype=q_dt, device=dev) if need_dq else None
        gk = torch.empty(out_shape, dtype=q_dt, device=dev) if need_dk else None

        mod = _get_mrope_3d_module(q_dt, dev)
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        c_u64 = (ctypes.c_uint64 * 9)(
            dq_in.data_ptr() if need_dq else 0,
            dk_in.data_ptr() if need_dk else 0,
            t_coord.data_ptr(), h_coord.data_ptr(), w_coord.data_ptr(),
            invf_c.data_ptr(), axis_c.data_ptr(),
            gq.data_ptr() if need_dq else 0,
            gk.data_ptr() if need_dk else 0,
        )
        c_i32 = (ctypes.c_int32 * 8)(B, H, T, n_pairs, 1 if need_dq else 0, 1 if need_dk else 0, 1, 1 if is_bthd else 0)
        c_i64 = (ctypes.c_int64 * 6)(dq_str[0], dq_str[1], dq_str[2], dk_str[0], dk_str[1], dk_str[2])
        pa_a = (ctypes.c_void_p * 23)()
        bu, bi, bl = ctypes.addressof(c_u64), ctypes.addressof(c_i32), ctypes.addressof(c_i64)
        for idx in range(9):
            pa_a[idx] = bu + idx * 8
        for idx in range(4):
            pa_a[9 + idx] = bi + idx * 4
        for idx in range(6):
            pa_a[13 + idx] = bl + idx * 8
        pa_a[19] = bi + 4 * 4
        pa_a[20] = bi + 5 * 4
        pa_a[21] = bi + 6 * 4
        pa_a[22] = bi + 7 * 4
        grid_x = B * ((T + 3) >> 2)
        _launch_raw(mod["funcs"]["mrope_3d_apply_kernel"], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa_a)

        gk_ret = (gk if k_dt == q_dt else gk.to(dtype=k_dt)) if need_dk else None
        return gq, gk_ret, None, None, None, None, None, None, None, None


def fused_interleaved_mrope_3d_nvrtc(
    q: torch.Tensor,
    k: torch.Tensor,
    doc_id: torch.Tensor,
    modality_id: torch.Tensor,
    t_phys: torch.Tensor,
    h_pos: torch.Tensor,
    w_pos: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_axis: torch.Tensor | None = None,
    *,
    layout: str = "bhtd",
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 3D 交错 MRoPE 坐标分段扫描 + Q/K 旋转（支持零拷贝 `layout='bhtd'` `[B,H,T,dh]` 与 `layout='bthd'` `[B,T,H,dh]`）。"""
    if layout not in ("bhtd", "bthd"):
        raise ValueError(f"layout 必须为 'bhtd' 或 'bthd'，得到 {layout!r}")
    is_bthd = (layout == "bthd")
    dh = int(q.shape[-1])
    n_pairs = int(inv_freq.numel())
    if (
        (not force_eager)
        and q.is_cuda
        and k.is_cuda
        and doc_id.is_cuda
        and modality_id.is_cuda
        and t_phys.is_cuda
        and h_pos.is_cuda
        and w_pos.is_cuda
        and inv_freq.is_cuda
        and q.ndim == 4
        and k.shape == q.shape
        and q.dtype in (torch.bfloat16, torch.float32)
        and (dh & 1) == 0
        and dh == 2 * n_pairs
        and n_pairs > 0
        and (mrope_axis is None or mrope_axis.is_cuda)
    ):
        axis = mrope_axis if mrope_axis is not None else (torch.arange(n_pairs, dtype=torch.int32, device=inv_freq.device) % 3)
        return _FusedInterleavedMRoPE3DNVRTC.apply(
            q, k, doc_id, modality_id, t_phys, h_pos, w_pos, inv_freq, axis, is_bthd
        )
    return _interleaved_mrope_3d_eager(q, k, doc_id, modality_id, t_phys, h_pos, w_pos, inv_freq, mrope_axis, layout=layout)


def _l1_sliding_attn_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    window_size: int,
    scale: float,
    has_frames: bool = True,
    layout: str = "bhtd",
) -> torch.Tensor:
    if layout not in ("bhtd", "bthd"):
        raise ValueError(f"layout 必须为 'bhtd' 或 'bthd'，得到 {layout!r}")
    is_bthd = (layout == "bthd")
    if is_bthd:
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
    B, H, T, dh = q.shape
    if T == 0:
        out = torch.empty_like(q)
        return out.transpose(1, 2).contiguous() if is_bthd else out
    pos = torch.arange(T, device=q.device)
    qi = pos[:, None]
    kj = pos[None, :]
    causal_win = (kj <= qi) & (qi - kj < int(window_size))
    same_doc = (doc_id[:, :, None] == doc_id[:, None, :])
    if has_frames:
        fq = frame_id[:, :, None]
        fk = frame_id[:, None, :]
        same_frame = (fq >= 0) & (fq == fk)
        vis = (causal_win.unsqueeze(0) | same_frame) & same_doc
    else:
        vis = causal_win.unsqueeze(0) & same_doc

    k_sink = torch.cat([k.new_zeros((B, H, 1, dh)), k], dim=2)
    v_sink = torch.cat([v.new_zeros((B, H, 1, dh)), v], dim=2)
    bias = q.new_full((B, H, T, T + 1), float("-inf"))
    bias[:, :, :, 0] = sink_sigma.to(dtype=q.dtype).view(1, H, 1)
    zero_fill = bias.new_zeros((1, 1, 1, 1)).expand(B, H, T, T)
    bias[:, :, :, 1:] = torch.where(vis.unsqueeze(1).expand(B, H, T, T), zero_fill, bias[:, :, :, 1:])
    out = F.scaled_dot_product_attention(q, k_sink, v_sink, attn_mask=bias, scale=float(scale))
    return out.transpose(1, 2).contiguous() if is_bthd else out


class _FusedL1SlidingAttnNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        doc_id: torch.Tensor,
        frame_id: torch.Tensor,
        sink_sigma: torch.Tensor,
        window_size: int,
        scale: float,
        has_frames: bool,
        is_bthd: bool,
    ) -> torch.Tensor:
        if is_bthd:
            B, T, H, dh = q.shape
            out_shape = (B, T, H, dh)
        else:
            B, H, T, dh = q.shape
            out_shape = (B, H, T, dh)
        dev = q.device
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        doc_c = doc_id if (doc_id.dtype == torch.int32 and doc_id.is_contiguous()) else doc_id.to(torch.int32).contiguous()
        frm_c = frame_id if (frame_id.dtype == torch.int32 and frame_id.is_contiguous()) else frame_id.to(torch.int32).contiguous()
        sig_c = sink_sigma if (sink_sigma.dtype == torch.float32 and sink_sigma.is_contiguous()) else sink_sigma.to(torch.float32).contiguous()

        out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
        if B == 0 or H == 0 or T == 0:
            ctx.save_for_backward(q_c, k_c, v_c, out, torch.empty((B, H, 0), dtype=torch.float32, device=dev),
                                  doc_c, frm_c, torch.empty((B, 0, 4), dtype=torch.int32, device=dev), sig_c)
            ctx.meta = (B, H, T, 0, int(window_size), float(scale), bool(has_frames), sink_sigma.dtype, bool(is_bthd))
            return out

        n_tiles = (T + 63) >> 6
        tile_meta = torch.empty((B, n_tiles, 4), dtype=torch.int32, device=dev)
        lse_log2 = torch.empty((B, H, T), dtype=torch.float32, device=dev)

        mod = _get_l1_sliding_attn_module(dev)
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr

        # 1) Tile bounding box metadata [B, n_tiles, 4]
        u64[0].value = doc_c.data_ptr()
        u64[1].value = frm_c.data_ptr()
        u64[2].value = tile_meta.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = n_tiles
        i32[3].value = 1 if has_frames else 0
        for idx in range(3):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(4):
            pa[3 + idx] = sc.i32_addr[idx]
        _launch_raw(mod["funcs"]["l1_sliding_attn_meta_kernel"], n_tiles, B, 1, 64, 1, 1, stream_ptr, pa)

        # 2) BF16 TC FlashAttention forward (zero-copy bhtd / bthd)
        _LOG2E = 1.4426950408889634
        u64[0].value = q_c.data_ptr()
        u64[1].value = k_c.data_ptr()
        u64[2].value = v_c.data_ptr()
        u64[3].value = doc_c.data_ptr()
        u64[4].value = frm_c.data_ptr()
        u64[5].value = tile_meta.data_ptr()
        u64[6].value = sig_c.data_ptr()
        u64[7].value = out.data_ptr()
        u64[8].value = lse_log2.data_ptr()
        i32[0].value = B
        i32[1].value = H
        i32[2].value = T
        i32[3].value = n_tiles
        i32[4].value = int(window_size)
        f32[0].value = float(scale) * _LOG2E
        i32[5].value = 1 if has_frames else 0
        i32[6].value = 1 if is_bthd else 0
        for idx in range(9):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(5):
            pa[9 + idx] = sc.i32_addr[idx]
        pa[14] = sc.f32_addr[0]
        pa[15] = sc.i32_addr[5]
        pa[16] = sc.i32_addr[6]
        _launch_raw(mod["funcs"]["l1_sliding_attn_fwd_d64_kernel"], n_tiles, H, B, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(q_c, k_c, v_c, out, lse_log2, doc_c, frm_c, tile_meta, sig_c)
        ctx.meta = (B, H, T, n_tiles, int(window_size), float(scale), bool(has_frames), sink_sigma.dtype, bool(is_bthd))
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        q_c, k_c, v_c, out, lse_log2, doc_c, frm_c, tile_meta, sig_c = ctx.saved_tensors
        B, H, T, n_tiles, window_size, scale, has_frames, sig_dt, is_bthd = ctx.meta
        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_ds = ctx.needs_input_grad[5]
        if not (need_dq or need_dk or need_dv or need_ds):
            return (None,) * 10
        dev = q_c.device
        if B == 0 or H == 0 or T == 0:
            return (
                torch.zeros_like(q_c) if need_dq else None,
                torch.zeros_like(k_c) if need_dk else None,
                torch.zeros_like(v_c) if need_dv else None,
                None, None,
                torch.zeros((H,), dtype=sig_dt, device=dev) if need_ds else None,
                None, None, None, None,
            )

        dy_c = dy if (dy.dtype == torch.bfloat16 and dy.is_contiguous()) else dy.to(torch.bfloat16).contiguous()
        D_arr = torch.empty((B, H, T), dtype=torch.float32, device=dev)
        d_sig = torch.zeros((H,), dtype=torch.float32, device=dev) if need_ds else None

        mod = _get_l1_sliding_attn_module(dev)
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        bthd_flag = 1 if is_bthd else 0

        # 1) Prep D = <dO, Y> and d_sink_sigma
        u64[0].value = out.data_ptr()
        u64[1].value = dy_c.data_ptr()
        u64[2].value = lse_log2.data_ptr()
        u64[3].value = sig_c.data_ptr()
        u64[4].value = D_arr.data_ptr()
        u64[5].value = d_sig.data_ptr() if need_ds else 0
        i32[0].value = B
        i32[1].value = H
        i32[2].value = T
        i32[3].value = 1 if need_ds else 0
        i32[4].value = bthd_flag
        for idx in range(6):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(5):
            pa[6 + idx] = sc.i32_addr[idx]
        _launch_raw(mod["funcs"]["l1_sliding_attn_bwd_prep_d64_kernel"], (T + 3) >> 2, H, B, 128, 1, 1, stream_ptr, pa)

        _LOG2E = 1.4426950408889634
        scale_log2 = float(scale) * _LOG2E

        # 2) dK, dV (zero atomics, zero-copy bhtd / bthd!)
        dk = None
        dv = None
        if need_dk or need_dv:
            dk = torch.empty_like(k_c)
            dv = torch.empty_like(v_c)
            c_u64 = (ctypes.c_uint64 * 11)(
                q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), dy_c.data_ptr(),
                lse_log2.data_ptr(), D_arr.data_ptr(), doc_c.data_ptr(), frm_c.data_ptr(),
                tile_meta.data_ptr(), dk.data_ptr(), dv.data_ptr(),
            )
            c_i32 = (ctypes.c_int32 * 7)(B, H, T, n_tiles, window_size, 1 if has_frames else 0, bthd_flag)
            c_f32 = (ctypes.c_float * 2)(scale, scale_log2)
            pa_k = (ctypes.c_void_p * 20)()
            bu, bi, bf = ctypes.addressof(c_u64), ctypes.addressof(c_i32), ctypes.addressof(c_f32)
            for idx in range(11):
                pa_k[idx] = bu + idx * 8
            for idx in range(5):
                pa_k[11 + idx] = bi + idx * 4
            pa_k[16] = bf
            pa_k[17] = bf + 4
            pa_k[18] = bi + 5 * 4
            pa_k[19] = bi + 6 * 4
            _launch_raw(mod["funcs"]["l1_sliding_attn_bwd_dkdv_d64_kernel"], n_tiles, H, B, 128, 1, 1, stream_ptr, pa_k)

        # 3) dQ (zero atomics, zero-copy bhtd / bthd!)
        dq = None
        if need_dq:
            dq = torch.empty_like(q_c)
            c_u64 = (ctypes.c_uint64 * 10)(
                q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr(), dy_c.data_ptr(),
                lse_log2.data_ptr(), D_arr.data_ptr(), doc_c.data_ptr(), frm_c.data_ptr(),
                tile_meta.data_ptr(), dq.data_ptr(),
            )
            c_i32 = (ctypes.c_int32 * 7)(B, H, T, n_tiles, window_size, 1 if has_frames else 0, bthd_flag)
            c_f32 = (ctypes.c_float * 2)(scale, scale_log2)
            pa_q = (ctypes.c_void_p * 19)()
            bu, bi, bf = ctypes.addressof(c_u64), ctypes.addressof(c_i32), ctypes.addressof(c_f32)
            for idx in range(10):
                pa_q[idx] = bu + idx * 8
            for idx in range(5):
                pa_q[10 + idx] = bi + idx * 4
            pa_q[15] = bf
            pa_q[16] = bf + 4
            pa_q[17] = bi + 5 * 4
            pa_q[18] = bi + 6 * 4
            _launch_raw(mod["funcs"]["l1_sliding_attn_bwd_dq_d64_kernel"], n_tiles, H, B, 128, 1, 1, stream_ptr, pa_q)

        ds_ret = (d_sig if sig_dt == torch.float32 else d_sig.to(dtype=sig_dt)) if need_ds else None
        return dq, (dk if need_dk else None), (dv if need_dv else None), None, None, ds_ret, None, None, None, None


def fused_l1_sliding_attn_nvrtc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    doc_id: torch.Tensor,
    frame_id: torch.Tensor,
    sink_sigma: torch.Tensor,
    window_size: int,
    scale: float,
    has_frames: bool = True,
    *,
    layout: str = "bhtd",
    force_eager: bool = False,
) -> torch.Tensor:
    """零 [B,1,T,T] 掩码显存的 BF16 TC L1 滑窗 + 多文档 + 帧内全双向 + sink_sigma 注意力（支持零拷贝 `layout='bhtd'/'bthd'`）。"""
    if layout not in ("bhtd", "bthd"):
        raise ValueError(f"layout 必须为 'bhtd' 或 'bthd'，得到 {layout!r}")
    is_bthd = (layout == "bthd")
    if (
        (not force_eager)
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and doc_id.is_cuda
        and frame_id.is_cuda
        and sink_sigma.is_cuda
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and q.ndim == 4
        and k.shape == q.shape
        and v.shape == q.shape
        and q.shape[-1] == 64
        and int(window_size) >= 1
    ):
        maj, _ = _device_cap(q.device)
        if maj >= 8:
            return _FusedL1SlidingAttnNVRTC.apply(
                q, k, v, doc_id, frame_id, sink_sigma, int(window_size), float(scale), bool(has_frames), is_bthd
            )
    return _l1_sliding_attn_eager(
        q, k, v, doc_id, frame_id, sink_sigma, int(window_size), float(scale), bool(has_frames), layout=layout
    )


def compile_all_kernels_offline(
    sm_major: int = 8,
    sm_minor: int = 9,
    dtypes: tuple[int, ...] = (1, 0),
    *,
    include_binaries: bool = False,
) -> dict[str, Any]:
    """纯 CPU 离线 NVRTC 编译门禁（绝不调用 cuInit / torch.cuda），编译全部模块至 sm_{maj}{min}。"""
    modules_spec = [
        ("ce_online", _CE_CUDA_SOURCE),
        ("ce_vocab_tile", _CE_VOCAB_TILE_CUDA_SOURCE),
        ("dwconv_k4_silu", _DWCONV_CUDA_SOURCE),
        ("anchor_rmsnorm", _RMSNORM_CUDA_SOURCE),
        ("anchor_rmsnorm_v2", _RMSNORM_V2_CUDA_SOURCE),
        ("core_glue", _CORE_GLUE_CUDA_SOURCE),
        ("normuon_ops", _NORMUON_CUDA_SOURCE),
        ("kda_qkv_norm", _KDA_QKV_NORM_CUDA_SOURCE),
        ("kda_gate_prep", _KDA_GATE_PREP_CUDA_SOURCE),
        ("head_norm_res", _HEAD_NORM_RES_CUDA_SOURCE),
    ]
    results: dict[str, dict[str, Any]] = {}
    for tag, src in modules_spec:
        for dc in dtypes:
            key = f"{tag}_{'bf16' if dc else 'fp32'}"
            raw_bin, bin_kind, cache_hit = _compile_with_cache(
                tag,
                src,
                sm_major,
                sm_minor,
                [f"-DUSE_BF16={dc}", "--use_fast_math"],
                offline=True,
            )
            entry: dict[str, Any] = {
                "bin_kind": bin_kind,
                "bytes": len(raw_bin),
                "cache_hit": cache_hit,
            }
            if include_binaries:
                entry["binary"] = raw_bin
            results[key] = entry
    for dc in dtypes:
        key = f"mrope_3d_{'bf16' if dc else 'fp32'}"
        raw_bin, bin_kind, cache_hit = _compile_with_cache(
            "mrope_3d_ieee",
            _MROPE_3D_CUDA_SOURCE,
            sm_major,
            sm_minor,
            [f"-DUSE_BF16={dc}"],
            offline=True,
        )
        entry = {"bin_kind": bin_kind, "bytes": len(raw_bin), "cache_hit": cache_hit}
        if include_binaries:
            entry["binary"] = raw_bin
        results[key] = entry
    if 1 in dtypes:
        raw_bin, bin_kind, cache_hit = _compile_with_cache(
            "l1_sliding_attn",
            _L1_SLIDING_ATTN_CUDA_SOURCE,
            sm_major,
            sm_minor,
            ["-DUSE_BF16=1", "--use_fast_math"],
            offline=True,
        )
        entry = {"bin_kind": bin_kind, "bytes": len(raw_bin), "cache_hit": cache_hit}
        if include_binaries:
            entry["binary"] = raw_bin
        results["l1_sliding_attn_bf16"] = entry
    return {
        "sm": f"sm_{sm_major}{sm_minor}",
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "modules": results,
    }


def get_fused_ops_kernel_info(
    dtype: torch.dtype = torch.bfloat16,
    *,
    include_v2: bool = False,
) -> dict[str, Any]:
    """加载并返回核心融合 NVRTC 核的寄存器、共享内存、本地溢出与缓存状态。"""
    if not torch.cuda.is_available():
        return {"available": False}
    dev = torch.device("cuda", torch.cuda.current_device())
    maj, min_ = _device_cap(dev)
    mods = [
        _get_ce_module(dtype, dev),
        _get_dwconv_module(dtype, dev),
        _get_rmsnorm_module(dtype, dev),
    ]
    if include_v2:
        mods.extend([
            _get_ce_vocab_tile_module(dtype, dev),
            _get_rmsnorm_v2_module(dtype, dev),
            _get_core_glue_module(dtype, dev),
            _get_normuon_module(dtype, dev),
            _get_kda_qkv_norm_module(dtype, dev),
            _get_kda_gate_prep_module(dtype, dev),
            _get_head_norm_res_module(dtype, dev),
            _get_mrope_3d_module(dtype, dev),
        ])
        if dtype == torch.bfloat16 and maj >= 8:
            mods.append(_get_l1_sliding_attn_module(dev))
    kernels: dict[str, dict[str, Any]] = {}
    for mod in mods:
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


def get_fused_ops_v2_kernel_info(dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """加载并返回全部 Wave 1 + Wave 2 融合 NVRTC 核的元数据与零溢出状态。"""
    return get_fused_ops_kernel_info(dtype, include_v2=True)


# ---------------------------------------------------------------------------
# 1. fused_cross_entropy_linear（纯 PyTorch 回退 + NVRTC 原地在线 Softmax）
# ---------------------------------------------------------------------------

_MIXED_ADDMM_SUPPORT_CACHE: dict[tuple[int, torch.dtype, torch.dtype], bool] = {}


def _supports_mixed_mm_out_dtype(
    device: torch.device, in_dtype: torch.dtype, out_dtype: torch.dtype
) -> bool:
    """探测 PyTorch 是否在当前设备上支持混合精度 torch.mm/addmm(..., out_dtype=out_dtype)。"""
    idx = device.index if device.index is not None else 0
    key = (idx, in_dtype, out_dtype)
    cached = _MIXED_ADDMM_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    if device.type != "cuda":
        _MIXED_ADDMM_SUPPORT_CACHE[key] = False
        return False
    # 避免在 CUDAGraph 捕获期内做探测分配
    if hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing():
        return False
    ok = False
    try:
        a = torch.zeros((16, 16), dtype=in_dtype, device=device)
        b = torch.zeros((16, 16), dtype=in_dtype, device=device)
        c = torch.zeros((16, 16), dtype=out_dtype, device=device)
        torch.mm(a, b, out_dtype=out_dtype, out=c)
        torch.addmm(c, a, b, out_dtype=out_dtype, out=c)
        ok = True
    except Exception:
        ok = False
    _MIXED_ADDMM_SUPPORT_CACHE[key] = ok
    return ok


class _ApplyGradScale(torch.autograd.Function):
    """前向恒等、反向乘固定标量 grad_scale（用于 CPU/eager 路径严格对齐 NVRTC grad_scale 语义）。"""

    @staticmethod
    def forward(ctx, loss: torch.Tensor, grad_scale: float) -> torch.Tensor:
        ctx.grad_scale = float(grad_scale)
        return loss.clone()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out * ctx.grad_scale, None


def _cross_entropy_linear_eager(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
    grad_scale: float | None = None,
) -> torch.Tensor:
    """纯 PyTorch 分块 Linear+CE 参考实现（0 DtoH、支持任意 ignore_index 与全忽略零损失）。"""
    D = x.shape[-1]
    x_2d = x.reshape(-1, D)
    t_1d = targets.reshape(-1).to(dtype=torch.long)
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    N = x_2d.shape[0]
    if N == 0:
        out = (x_2d.sum() * 0.0 + weight.sum() * 0.0).to(dtype=acc_dtype)
        return _ApplyGradScale.apply(out, float(grad_scale)) if grad_scale is not None else out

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
    loss = total * inv_valid
    if grad_scale is not None:
        loss = _ApplyGradScale.apply(loss, float(grad_scale))
    return loss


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
        grad_scale: float | None,
        weight_bf16: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        V = weight.shape[0]
        x_2d = x.reshape(-1, D).contiguous()
        t_1d = targets.reshape(-1).to(dtype=torch.int64).contiguous()
        N = x_2d.shape[0]
        device = x.device
        dtype = x.dtype
        has_pre_scale = grad_scale is not None

        if N == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            gx = torch.zeros(orig_shape, dtype=dtype, device=device) if need_dx else None
            gw = torch.zeros_like(weight) if need_dw else None
            ctx.save_for_backward(gx, gw)
            ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype, has_pre_scale)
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
        inv_valid_bwd = inv_valid * float(grad_scale) if has_pre_scale else inv_valid

        if (
            weight_bf16 is not None
            and weight_bf16.is_cuda
            and weight_bf16.dtype == dtype
            and weight_bf16.shape == weight.shape
            and weight_bf16.is_contiguous()
        ):
            w_comp = weight_bf16
        else:
            w_comp = weight.contiguous() if weight.dtype == dtype else weight.to(dtype=dtype).contiguous()
        w_comp_t = w_comp.t()

        # 复用单个 [cs, V] 缓冲；[N] row_losses 循环外单次归约
        logits_buf = torch.empty((cs, V), dtype=dtype, device=device)
        row_losses = torch.empty((N,), dtype=torch.float32, device=device)

        compute_grad = 1 if (need_dx or need_dw) else 0
        grad_x = torch.empty((N, D), dtype=dtype, device=device) if need_dx else None

        same_w_dtype = (weight.dtype == dtype)
        single_chunk = (N <= cs)
        use_mixed_addmm = bool(
            need_dw
            and not same_w_dtype
            and _supports_mixed_mm_out_dtype(device, dtype, weight.dtype)
        )
        if need_dw:
            if same_w_dtype or use_mixed_addmm:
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
        inv_ptr = inv_valid_bwd.data_ptr()
        rl_base_ptr = row_losses.data_ptr()
        sc = _get_scratch()
        u64 = sc.u64
        i32 = sc.i32
        i64 = sc.i64
        pa = sc.ptrs_arr
        u64[2].value = inv_ptr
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

            # 2) NVRTC 原地在线 Softmax CE：求 row_losses[start:end] 并原地写 dLogits -> logits_c
            u64[0].value = logits_c.data_ptr()
            u64[1].value = tc.data_ptr()
            u64[3].value = rl_base_ptr + start * 4
            i32[0].value = m
            _launch_raw(ce_fn, m, 1, 1, 256, 1, 1, stream_ptr, pa)

            # 3) dW 提前于 dx 消费 L2 热点 dLogits（避免 dx 扫过 32 MiB w_comp 先冲刷 L2）
            if need_dw:
                if same_w_dtype:
                    if chunk_idx == 0:
                        torch.mm(logits_c.t(), xc, out=grad_weight)
                    else:
                        grad_weight.addmm_(logits_c.t(), xc)
                elif use_mixed_addmm:
                    if chunk_idx == 0:
                        torch.mm(logits_c.t(), xc, out_dtype=weight.dtype, out=grad_weight)
                    else:
                        torch.addmm(grad_weight, logits_c.t(), xc, out_dtype=weight.dtype, out=grad_weight)
                elif single_chunk:
                    torch.mm(logits_c.t(), xc, out=dw_tmp)
                    grad_weight = dw_tmp.to(dtype=weight.dtype)
                else:
                    torch.mm(logits_c.t(), xc, out=dw_tmp)
                    grad_weight.add_(dw_tmp)
            if need_dx:
                torch.mm(logits_c, w_comp, out=grad_x[start:end])

        loss = row_losses.sum() * inv_valid
        ctx.save_for_backward(grad_x, grad_weight)
        ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype, has_pre_scale)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_x_saved, grad_w_saved = ctx.saved_tensors
        need_dx, need_dw, orig_shape, x_dtype, w_dtype, has_pre_scale = ctx.flags

        gx = None
        gw = None
        if has_pre_scale:
            if need_dx and ctx.needs_input_grad[0]:
                gx = grad_x_saved.view(orig_shape)
            if need_dw and ctx.needs_input_grad[1]:
                gw = grad_w_saved
        else:
            if need_dx and ctx.needs_input_grad[0]:
                gx = (grad_x_saved * grad_out.to(dtype=x_dtype)).view(orig_shape)
            if need_dw and ctx.needs_input_grad[1]:
                gw = grad_w_saved * grad_out.to(dtype=w_dtype)
        return gx, gw, None, None, None, None, None, None, None


class _FusedCrossEntropyLinearVocabTileNVRTC(torch.autograd.Function):
    """Vocab-Tiled L2 常驻线性交叉熵（方案 B）：

    - 按词表维切块 `V_tile` 使 `[N, V_tile]` BF16 稳居 <= 16 MiB（< 4060 Ti 32 MiB L2）；
    - Pass 1（在线 LSE）：仅用单个 16 MiB 缓冲求 `row_lse` 与 `row_losses`，无梯度评估直接返回；
    - Pass 2（仅训练反向）：按 `V_tile` 重算 `logits_tile`（L2 命中）→ 单遍覆写 `dLogits_tile`
      → **`grad_weight[v0:v1]` 每微批仅写一次（彻底消除 64 次 160 MiB RMW）** → `dx` 在 L2 内 FP32 累加。
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        vocab_tile: int,
        ignore_index: int,
        need_dx: bool,
        need_dw: bool,
        grad_scale: float | None,
        weight_bf16: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        V = weight.shape[0]
        x_2d = x.reshape(-1, D).contiguous()
        t_1d = targets.reshape(-1).to(dtype=torch.int64).contiguous()
        N = x_2d.shape[0]
        device = x.device
        dtype = x.dtype
        has_pre_scale = grad_scale is not None

        if N == 0:
            zero = torch.zeros((), dtype=torch.float32, device=device)
            gx = torch.zeros(orig_shape, dtype=dtype, device=device) if need_dx else None
            gw = torch.zeros_like(weight) if need_dw else None
            ctx.save_for_backward(gx, gw)
            ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype, has_pre_scale)
            return zero

        vt = max(64, min(int(vocab_tile), V))
        mod = _get_ce_vocab_tile_module(dtype, device)
        lse_fn = mod["funcs"]["ce_vocab_lse_kernel"]
        bwd_fn = mod["funcs"]["ce_vocab_bwd_inplace_kernel"]

        valid_count = (t_1d != int(ignore_index)).sum()
        zero_f32 = torch.zeros((), dtype=torch.float32, device=device)
        inv_valid = torch.where(
            valid_count > 0,
            1.0 / valid_count.clamp_min(1).to(dtype=torch.float32),
            zero_f32,
        )
        inv_valid_bwd = inv_valid * float(grad_scale) if has_pre_scale else inv_valid

        if (
            weight_bf16 is not None
            and weight_bf16.is_cuda
            and weight_bf16.dtype == dtype
            and weight_bf16.shape == weight.shape
            and weight_bf16.is_contiguous()
        ):
            w_comp = weight_bf16
        else:
            w_comp = weight.contiguous() if weight.dtype == dtype else weight.to(dtype=dtype).contiguous()

        logits_buf = torch.empty((N, vt), dtype=dtype, device=device)
        p1_buf = torch.empty((4, N), dtype=torch.float32, device=device)
        row_m = p1_buf[0]
        row_d = p1_buf[1]
        row_zt = p1_buf[2]
        row_losses = p1_buf[3]
        row_lse = torch.empty((N,), dtype=torch.float32, device=device)

        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        grid_x = (N + 3) >> 2
        sc = _get_scratch()
        u64, i32, i64, pa = sc.u64, sc.i32, sc.i64, sc.ptrs_arr

        # Pass 1：在线扫描所有 vocab tile 求精确 row_lse 与 row_losses
        u64[1].value = t_1d.data_ptr()
        u64[2].value = row_m.data_ptr()
        u64[3].value = row_d.data_ptr()
        u64[4].value = row_zt.data_ptr()
        u64[5].value = row_lse.data_ptr()
        u64[6].value = row_losses.data_ptr()
        i32[0].value = N
        i32[1].value = V
        i64[0].value = int(ignore_index)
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
        pa[11] = sc.i64_addr[0]
        pa[12] = sc.i32_addr[4]
        pa[13] = sc.i32_addr[5]

        for v0 in range(0, V, vt):
            v1 = min(V, v0 + vt)
            vl = v1 - v0
            w_tile = w_comp[v0:v1]
            logits_c = logits_buf if vl == vt else logits_buf.view(-1)[:N * vl].view(N, vl)
            torch.mm(x_2d, w_tile.t(), out=logits_c)

            u64[0].value = logits_c.data_ptr()
            i32[2].value = v0
            i32[3].value = vl
            i32[4].value = 1 if v0 == 0 else 0
            i32[5].value = 1 if v1 == V else 0
            _launch_raw(lse_fn, grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)

        loss = row_losses.sum() * inv_valid
        del row_m, row_d, row_zt, row_losses, p1_buf

        grad_x = None
        grad_weight = None
        if need_dx or need_dw:
            same_w_dtype = (weight.dtype == dtype)
            use_mixed_mm = bool(
                (need_dw or need_dx)
                and _supports_mixed_mm_out_dtype(device, dtype, torch.float32)
            )
            if need_dw:
                grad_weight = torch.empty((V, D), dtype=weight.dtype, device=device)
                dw_tile = (
                    None
                    if (same_w_dtype or (use_mixed_mm and weight.dtype == torch.float32))
                    else torch.empty((vt, D), dtype=dtype, device=device)
                )
            else:
                dw_tile = None

            if need_dx:
                if dtype == torch.float32:
                    grad_x_acc = torch.empty((N, D), dtype=torch.float32, device=device)
                    dx_tile = None
                else:
                    grad_x_acc = torch.zeros((N, D), dtype=torch.float32, device=device)
                    dx_tile = None if use_mixed_mm else torch.empty((N, D), dtype=dtype, device=device)
            else:
                grad_x_acc = None
                dx_tile = None

            u64[1].value = t_1d.data_ptr()
            u64[2].value = row_lse.data_ptr()
            u64[3].value = inv_valid_bwd.data_ptr()
            i32[0].value = N
            i32[1].value = V
            i64[0].value = int(ignore_index)
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.u64_addr[2]
            pa[3] = sc.u64_addr[3]
            pa[4] = sc.i32_addr[0]
            pa[5] = sc.i32_addr[1]
            pa[6] = sc.i32_addr[2]
            pa[7] = sc.i32_addr[3]
            pa[8] = sc.i64_addr[0]

            for v_idx, v0 in enumerate(range(0, V, vt)):
                v1 = min(V, v0 + vt)
                vl = v1 - v0
                w_tile = w_comp[v0:v1]
                logits_c = logits_buf if vl == vt else logits_buf.view(-1)[:N * vl].view(N, vl)
                torch.mm(x_2d, w_tile.t(), out=logits_c)

                u64[0].value = logits_c.data_ptr()
                i32[2].value = v0
                i32[3].value = vl
                _launch_raw(bwd_fn, grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)

                # 先消费 L2 热点 dLogits 一次性写入 grad_weight[v0:v1]（零跨块 RMW）
                if need_dw:
                    gw_slice = grad_weight[v0:v1]
                    if same_w_dtype:
                        torch.mm(logits_c.t(), x_2d, out=gw_slice)
                    elif use_mixed_mm and weight.dtype == torch.float32:
                        torch.mm(logits_c.t(), x_2d, out_dtype=torch.float32, out=gw_slice)
                    else:
                        dwt = dw_tile[:vl]
                        torch.mm(logits_c.t(), x_2d, out=dwt)
                        gw_slice.copy_(dwt)
                if need_dx:
                    if dtype == torch.float32:
                        if v_idx == 0:
                            torch.mm(logits_c, w_tile, out=grad_x_acc)
                        else:
                            grad_x_acc.addmm_(logits_c, w_tile)
                    elif use_mixed_mm:
                        if v_idx == 0:
                            torch.mm(logits_c, w_tile, out_dtype=torch.float32, out=grad_x_acc)
                        else:
                            torch.addmm(grad_x_acc, logits_c, w_tile, out_dtype=torch.float32, out=grad_x_acc)
                    else:
                        torch.mm(logits_c, w_tile, out=dx_tile)
                        grad_x_acc.add_(dx_tile)

            if need_dx:
                grad_x = grad_x_acc if dtype == torch.float32 else grad_x_acc.to(dtype=dtype)

        ctx.save_for_backward(grad_x, grad_weight)
        ctx.flags = (need_dx, need_dw, orig_shape, dtype, weight.dtype, has_pre_scale)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        grad_x_saved, grad_w_saved = ctx.saved_tensors
        need_dx, need_dw, orig_shape, x_dtype, w_dtype, has_pre_scale = ctx.flags

        gx = None
        gw = None
        if has_pre_scale:
            if need_dx and ctx.needs_input_grad[0]:
                gx = grad_x_saved.view(orig_shape)
            if need_dw and ctx.needs_input_grad[1]:
                gw = grad_w_saved
        else:
            if need_dx and ctx.needs_input_grad[0]:
                gx = (grad_x_saved * grad_out.to(dtype=x_dtype)).view(orig_shape)
            if need_dw and ctx.needs_input_grad[1]:
                gw = grad_w_saved * grad_out.to(dtype=w_dtype)
        return gx, gw, None, None, None, None, None, None, None


def _pick_vocab_tile(
    N: int,
    V: int,
    vocab_tile: int | None,
    device: torch.device | int | None = None,
    *,
    l2_bytes_override: int | None = None,
) -> int:
    """选择 Vocab-Tiled 切块宽度，使 [N, V_tile] BF16 缓冲稳居 GPU L2 预算内 (16..64 MiB)。"""
    if vocab_tile is not None:
        return max(64, min(V, int(vocab_tile)))
    l2_bytes = int(l2_bytes_override) if l2_bytes_override is not None else _device_l2_bytes(device)
    budget = min(64 * 1024 * 1024, max(16 * 1024 * 1024, int(l2_bytes * 0.67)))
    max_vt = budget // max(1, N * 2)
    aligned = max(256, (max_vt // 64) * 64)
    return min(V, 4096, aligned)


def fused_cross_entropy_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -100,
    *,
    force_eager: bool = False,
    grad_scale: float | None = None,
    weight_bf16: torch.Tensor | None = None,
    vocab_tile: int | None = None,
) -> torch.Tensor:
    """分块 cuBLAS + NVRTC 原地在线 Softmax 线性交叉熵损失（reduction='mean'）。

    参数：
        x:            [..., D] 隐状态（推荐 BF16/FP32）
        weight:       [V, D] LM Head 权重（FP32 或与 x 同精度）
        targets:      [...] 目标 token 索引（int64）
        chunk_size:   N-Chunked 路径的位置维分块大小（默认 512）
        ignore_index: 忽略目标 ID（默认 -100；若全批均被忽略安全返回 0.0 与零梯度）
        force_eager:  强制走纯 PyTorch 参考实现（对照/调试用）
        grad_scale:   可选预缩放系数（如 `1.0 / accum`），直接折叠进 `dLogits` 并在 `loss.backward()`
                      零拷贝返回已缩放梯度，消除反向 64 MiB `grad_w_saved * grad_out` 乘法
        weight_bf16:  可选步内预转置/预转换 BF16 权重缓存（跳过每微批 `weight.to(bf16)`）
        vocab_tile:   Vocab-Tiled L2 常驻切块宽度（None=大词表 BF16 `V>=8192 & N>=1024` 自动启用，
                      `<=0` 强制走 N-Chunked，`>0` 强制走指定宽度的 Vocab-Tiled）
    返回：
        FP32 标量交叉熵均值损失。
    """
    if weight.ndim != 2:
        raise ValueError(f"weight 必须为 2D [V, D]，得到 {tuple(weight.shape)}")
    if x.ndim < 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError(f"x 末维 {x.shape[-1]} 与 weight 列数 {weight.shape[1]} 不匹配")
    N = x.numel() // x.shape[-1]
    if targets.numel() != N:
        raise ValueError(
            f"targets 元素数 {targets.numel()} 与 x 位置数 {N} 不匹配"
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
        V = weight.shape[0]
        use_vocab_tile = (
            (vocab_tile is not None and int(vocab_tile) > 0)
            or (vocab_tile is None and V >= 8192 and N >= 1024 and x.dtype == torch.bfloat16)
        )
        if use_vocab_tile and N > 0:
            vt = _pick_vocab_tile(N, V, vocab_tile, device=x.device)
            return _FusedCrossEntropyLinearVocabTileNVRTC.apply(
                x, weight, targets, vt, int(ignore_index), need_dx, need_dw, grad_scale, weight_bf16
            )
        return _FusedCrossEntropyLinearNVRTC.apply(
            x, weight, targets, int(chunk_size), int(ignore_index), need_dx, need_dw, grad_scale, weight_bf16
        )

    return _cross_entropy_linear_eager(
        x, weight, targets, chunk_size=int(chunk_size), ignore_index=int(ignore_index), grad_scale=grad_scale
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
            elif D == 512 and aligned_16:
                v2_mod = _get_rmsnorm_v2_module(x_dtype, device)
                fwd_fn = v2_mod["funcs"]["rmsnorm_fwd_d512_kernel"]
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
            elif D == 128 and aligned_16:
                v2_mod = _get_rmsnorm_v2_module(x_dtype, device)
                fwd_fn = v2_mod["funcs"]["rmsnorm_fwd_d128_kernel"]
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
            elif D == 32:
                v2_mod = _get_rmsnorm_v2_module(x_dtype, device)
                fwd_fn = v2_mod["funcs"]["rmsnorm_fwd_d32_kernel"]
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

        x_ptr = x_c.data_ptr()
        w_ptr = w_f.data_ptr()
        sc_ptr = scale_c.data_ptr() if has_scale else 0
        dy_ptr = dy_c.data_ptr()
        dx_ptr = dx.data_ptr() if need_dx else 0
        ds_ptr = dscale.data_ptr() if need_dscale else 0
        aligned_ptr_bwd = (
            (x_ptr & 15) == 0
            and (w_ptr & 15) == 0
            and (dy_ptr & 15) == 0
            and (not has_scale or (sc_ptr & 15) == 0)
            and (not need_dx or (dx_ptr & 15) == 0)
            and (not need_dscale or (ds_ptr & 15) == 0)
        )
        aligned_16_bwd = (D == 256 and aligned_ptr_bwd)
        aligned_16_d512 = (D == 512 and aligned_ptr_bwd)
        sm_cnt = _device_sm_count(device)
        if aligned_16_bwd:
            n_blocks = max(1, min((N + 3) >> 2, sm_cnt * 4))
        elif aligned_16_d512:
            n_blocks = max(1, min(N, sm_cnt * 4))
        else:
            n_blocks = max(1, min(N, sm_cnt * 2))
        dw_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dw else None

        mod = _get_rmsnorm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = x_ptr
        u64[1].value = w_ptr
        u64[2].value = sc_ptr
        u64[3].value = rstd.data_ptr()
        u64[4].value = dy_ptr
        u64[5].value = dx_ptr
        u64[6].value = dw_part.data_ptr() if need_dw else 0
        u64[7].value = ds_ptr
        pa[0] = sc.u64_addr[0]
        pa[1] = sc.u64_addr[1]
        pa[2] = sc.u64_addr[2]
        pa[3] = sc.u64_addr[3]
        pa[4] = sc.u64_addr[4]
        pa[5] = sc.u64_addr[5]
        pa[6] = sc.u64_addr[6]
        pa[7] = sc.u64_addr[7]

        if aligned_16_bwd or aligned_16_d512:
            v2_mod = _get_rmsnorm_v2_module(x_dtype, device)
            bwd_fn = v2_mod["funcs"]["rmsnorm_bwd_d256_kernel" if aligned_16_bwd else "rmsnorm_bwd_d512_kernel"]
            i32[0].value = N
            f32[0].value = init_scale
            i32[1].value = has_scale
            i32[2].value = 1 if need_dx else 0
            i32[3].value = 1 if need_dw else 0
            i32[4].value = 1 if need_dscale else 0
            pa[8] = sc.i32_addr[0]
            pa[9] = sc.f32_addr[0]
            pa[10] = sc.i32_addr[1]
            pa[11] = sc.i32_addr[2]
            pa[12] = sc.i32_addr[3]
            pa[13] = sc.i32_addr[4]
            _launch_raw(bwd_fn, n_blocks, 1, 1, 128 if aligned_16_bwd else 64, 1, 1, stream_ptr, pa)
        else:
            i32[0].value = N
            i32[1].value = D
            f32[0].value = init_scale
            i32[2].value = has_scale
            i32[3].value = 1 if need_dx else 0
            i32[4].value = 1 if need_dw else 0
            i32[5].value = 1 if need_dscale else 0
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


# ---------------------------------------------------------------------------
# 4. Core 胶水融合算子（anchor_orth_decay / soft_floor_norm / InfiLoop post_core）
# ---------------------------------------------------------------------------

def _anchor_orth_decay_eager(
    e: torch.Tensor, h: torch.Tensor, decay: float, eps: float = 1e-6
) -> torch.Tensor:
    """严格对齐 src/loop_omni.py:1437-1442 阻尼正交锚点前/反向。"""
    acc_dtype = torch.float64 if (e.dtype == torch.float64 or h.dtype == torch.float64) else torch.float32
    ef = e.to(dtype=acc_dtype)
    hf = h.to(dtype=acc_dtype)
    e_norm2 = (ef * ef).sum(dim=-1, keepdim=True) + float(eps)
    proj = (hf * ef).sum(dim=-1, keepdim=True) / e_norm2
    return (ef + float(decay) * (hf - proj * ef)).to(dtype=h.dtype)


class _FusedAnchorOrthDecayNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, e: torch.Tensor, h: torch.Tensor, decay: float, eps: float) -> torch.Tensor:
        orig_shape = h.shape
        D = orig_shape[-1]
        N = h.numel() // D
        device = h.device
        dtype = h.dtype
        e_c = e if (e.dtype == dtype and e.is_contiguous()) else e.to(dtype=dtype).contiguous()
        h_c = h if h.is_contiguous() else h.contiguous()
        out = torch.empty_like(h_c)

        if N > 0 and D > 0:
            mod = _get_core_glue_module(dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            e_ptr, h_ptr, o_ptr = e_c.data_ptr(), h_c.data_ptr(), out.data_ptr()
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = e_ptr
            u64[1].value = h_ptr
            u64[2].value = o_ptr
            pa[0], pa[1], pa[2] = sc.u64_addr[0], sc.u64_addr[1], sc.u64_addr[2]
            aligned_16 = (D == 256) and ((e_ptr & 15) == 0) and ((h_ptr & 15) == 0) and ((o_ptr & 15) == 0)
            if aligned_16:
                i32[0].value = N
                f32[0].value = float(decay)
                f32[1].value = float(eps)
                pa[3], pa[4], pa[5] = sc.i32_addr[0], sc.f32_addr[0], sc.f32_addr[1]
                _launch_raw(mod["funcs"]["anchor_orth_decay_fwd_d256_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                i32[0].value = N
                i32[1].value = D
                f32[0].value = float(decay)
                f32[1].value = float(eps)
                pa[3], pa[4], pa[5], pa[6] = sc.i32_addr[0], sc.i32_addr[1], sc.f32_addr[0], sc.f32_addr[1]
                _launch_raw(mod["funcs"]["anchor_orth_decay_fwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(e_c, h_c)
        ctx.meta = (orig_shape, N, D, dtype, e.dtype, float(decay), float(eps))
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        e_c, h_c = ctx.saved_tensors
        orig_shape, N, D, dtype, e_orig_dtype, decay, eps = ctx.meta
        need_de = ctx.needs_input_grad[0]
        need_dh = ctx.needs_input_grad[1]
        if not (need_de or need_dh):
            return None, None, None, None
        if N == 0 or D == 0:
            ge = torch.zeros(orig_shape, dtype=e_orig_dtype, device=h_c.device) if need_de else None
            gh = torch.zeros(orig_shape, dtype=dtype, device=h_c.device) if need_dh else None
            return ge, gh, None, None

        dy_c = grad_out if (grad_out.dtype == dtype and grad_out.is_contiguous()) else grad_out.to(dtype=dtype).contiguous()
        de = torch.empty_like(h_c) if need_de else None
        dh = torch.empty_like(h_c) if need_dh else None

        mod = _get_core_glue_module(dtype, h_c.device)
        stream_ptr = torch.cuda.current_stream(h_c.device).cuda_stream
        e_ptr, h_ptr, dy_ptr = e_c.data_ptr(), h_c.data_ptr(), dy_c.data_ptr()
        de_ptr = de.data_ptr() if need_de else 0
        dh_ptr = dh.data_ptr() if need_dh else 0
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value, u64[1].value, u64[2].value = e_ptr, h_ptr, dy_ptr
        u64[3].value, u64[4].value = de_ptr, dh_ptr
        pa[0], pa[1], pa[2], pa[3], pa[4] = (
            sc.u64_addr[0], sc.u64_addr[1], sc.u64_addr[2], sc.u64_addr[3], sc.u64_addr[4]
        )
        aligned_16 = (
            D == 256
            and (e_ptr & 15) == 0 and (h_ptr & 15) == 0 and (dy_ptr & 15) == 0
            and (not need_de or (de_ptr & 15) == 0)
            and (not need_dh or (dh_ptr & 15) == 0)
        )
        if aligned_16:
            i32[0].value = N
            f32[0].value = decay
            f32[1].value = eps
            i32[1].value = 1 if need_de else 0
            i32[2].value = 1 if need_dh else 0
            pa[5], pa[6], pa[7], pa[8], pa[9] = (
                sc.i32_addr[0], sc.f32_addr[0], sc.f32_addr[1], sc.i32_addr[1], sc.i32_addr[2]
            )
            _launch_raw(mod["funcs"]["anchor_orth_decay_bwd_d256_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            i32[0].value = N
            i32[1].value = D
            f32[0].value = decay
            f32[1].value = eps
            i32[2].value = 1 if need_de else 0
            i32[3].value = 1 if need_dh else 0
            pa[5], pa[6], pa[7], pa[8], pa[9], pa[10] = (
                sc.i32_addr[0], sc.i32_addr[1], sc.f32_addr[0], sc.f32_addr[1], sc.i32_addr[2], sc.i32_addr[3]
            )
            _launch_raw(mod["funcs"]["anchor_orth_decay_bwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ge = (de if e_orig_dtype == dtype else de.to(dtype=e_orig_dtype)) if need_de else None
        return ge, dh, None, None


def fused_anchor_orth_decay_nvrtc(
    e: torch.Tensor,
    h: torch.Tensor,
    decay: float,
    *,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合阻尼正交锚点：`e + decay * (h - (<h, e> / (<e, e> + eps)) * e)`（零 SMEM、CUDAGraph 兼容）。"""
    if e.shape != h.shape or h.ndim < 1:
        raise ValueError(f"e 与 h 必须同形状且至少 1D，得到 e={tuple(e.shape)}, h={tuple(h.shape)}")
    if (
        not force_eager
        and e.is_cuda
        and h.is_cuda
        and h.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedAnchorOrthDecayNVRTC.apply(e, h, float(decay), float(eps))
    return _anchor_orth_decay_eager(e, h, float(decay), eps=float(eps))


def _soft_floor_norm_eager(
    a: torch.Tensor, b: torch.Tensor | None = None, floor: float = 0.05 ** 2
) -> torch.Tensor:
    """严格对齐 src/loop_omni.py:204-208 `_soft_floor_delta_h`（支持可选 `a - b` 融合）。"""
    acc_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    x = a.to(dtype=acc_dtype) if b is None else (a.to(dtype=acc_dtype) - b.to(dtype=acc_dtype))
    denom = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(floor))
    return (x / denom).to(dtype=a.dtype)


class _FusedSoftFloorNormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor | None, floor_sq: float) -> torch.Tensor:
        orig_shape = a.shape
        D = orig_shape[-1]
        N = a.numel() // D
        device = a.device
        dtype = a.dtype
        a_c = a if a.is_contiguous() else a.contiguous()
        has_b = 1 if b is not None else 0
        b_c = (b if (b.dtype == dtype and b.is_contiguous()) else b.to(dtype=dtype).contiguous()) if has_b else None
        out = torch.empty_like(a_c)
        rstd = torch.empty((N,), dtype=torch.float32, device=device)

        if N > 0 and D > 0:
            mod = _get_core_glue_module(dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            a_ptr = a_c.data_ptr()
            b_ptr = b_c.data_ptr() if has_b else 0
            o_ptr = out.data_ptr()
            r_ptr = rstd.data_ptr()
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value, u64[1].value, u64[2].value, u64[3].value = a_ptr, b_ptr, o_ptr, r_ptr
            pa[0], pa[1], pa[2], pa[3] = sc.u64_addr[0], sc.u64_addr[1], sc.u64_addr[2], sc.u64_addr[3]
            aligned_16 = (
                D == 256 and (a_ptr & 15) == 0 and (o_ptr & 15) == 0
                and (not has_b or (b_ptr & 15) == 0)
            )
            if aligned_16:
                i32[0].value = N
                f32[0].value = float(floor_sq)
                i32[1].value = has_b
                pa[4], pa[5], pa[6] = sc.i32_addr[0], sc.f32_addr[0], sc.i32_addr[1]
                _launch_raw(mod["funcs"]["soft_floor_norm_fwd_d256_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                i32[0].value = N
                i32[1].value = D
                f32[0].value = float(floor_sq)
                i32[2].value = has_b
                pa[4], pa[5], pa[6], pa[7] = sc.i32_addr[0], sc.i32_addr[1], sc.f32_addr[0], sc.i32_addr[2]
                _launch_raw(mod["funcs"]["soft_floor_norm_fwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(a_c, b_c, rstd)
        ctx.meta = (orig_shape, N, D, dtype, b.dtype if has_b else None, has_b)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_c, b_c, rstd = ctx.saved_tensors
        orig_shape, N, D, dtype, b_orig_dtype, has_b = ctx.meta
        need_da = ctx.needs_input_grad[0]
        need_db = bool(has_b and ctx.needs_input_grad[1])
        if not (need_da or need_db):
            return None, None, None
        if N == 0 or D == 0:
            ga = torch.zeros(orig_shape, dtype=dtype, device=a_c.device) if need_da else None
            gb = torch.zeros(orig_shape, dtype=b_orig_dtype, device=a_c.device) if need_db else None
            return ga, gb, None

        dy_c = grad_out if (grad_out.dtype == dtype and grad_out.is_contiguous()) else grad_out.to(dtype=dtype).contiguous()
        da = torch.empty_like(a_c) if need_da else None
        db = torch.empty_like(a_c) if need_db else None

        mod = _get_core_glue_module(dtype, a_c.device)
        stream_ptr = torch.cuda.current_stream(a_c.device).cuda_stream
        a_ptr = a_c.data_ptr()
        b_ptr = b_c.data_ptr() if has_b else 0
        r_ptr = rstd.data_ptr()
        dy_ptr = dy_c.data_ptr()
        da_ptr = da.data_ptr() if need_da else 0
        db_ptr = db.data_ptr() if need_db else 0
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value, u64[1].value, u64[2].value = a_ptr, b_ptr, r_ptr
        u64[3].value, u64[4].value, u64[5].value = dy_ptr, da_ptr, db_ptr
        pa[0], pa[1], pa[2], pa[3], pa[4], pa[5] = (
            sc.u64_addr[0], sc.u64_addr[1], sc.u64_addr[2],
            sc.u64_addr[3], sc.u64_addr[4], sc.u64_addr[5],
        )
        aligned_16 = (
            D == 256 and (a_ptr & 15) == 0 and (dy_ptr & 15) == 0
            and (not has_b or (b_ptr & 15) == 0)
            and (not need_da or (da_ptr & 15) == 0)
            and (not need_db or (db_ptr & 15) == 0)
        )
        if aligned_16:
            i32[0].value = N
            i32[1].value = has_b
            i32[2].value = 1 if need_da else 0
            i32[3].value = 1 if need_db else 0
            pa[6], pa[7], pa[8], pa[9] = sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2], sc.i32_addr[3]
            _launch_raw(mod["funcs"]["soft_floor_norm_bwd_d256_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            i32[0].value = N
            i32[1].value = D
            i32[2].value = has_b
            i32[3].value = 1 if need_da else 0
            i32[4].value = 1 if need_db else 0
            pa[6], pa[7], pa[8], pa[9], pa[10] = (
                sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2], sc.i32_addr[3], sc.i32_addr[4]
            )
            _launch_raw(mod["funcs"]["soft_floor_norm_bwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        gb = (db if b_orig_dtype == dtype else db.to(dtype=b_orig_dtype)) if need_db else None
        return da, gb, None


def fused_soft_floor_norm_nvrtc(
    a: torch.Tensor,
    b: torch.Tensor | None = None,
    floor: float = 0.05 ** 2,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合零参软地板归一化：`x = a if b is None else (a - b); x * rsqrt(mean(x^2) + floor)`。

    注：`floor` 为平方加性地板（默认 `0.05**2 = 2.5e-3`，精确对齐 `src/loop_omni.py:_DELTA_H_SOFT_FLOOR_SQ`）。
    """
    if a.ndim < 1:
        raise ValueError(f"a 至少为 1D，得到 {tuple(a.shape)}")
    if b is not None and b.shape != a.shape:
        raise ValueError(f"b 形状 {tuple(b.shape)} 与 a {tuple(a.shape)} 不匹配")
    if (
        not force_eager
        and a.is_cuda
        and (b is None or b.is_cuda)
        and a.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedSoftFloorNormNVRTC.apply(a, b, float(floor))
    return _soft_floor_norm_eager(a, b, floor=float(floor))


def _infiloop_post_core_eager(
    z: torch.Tensor,
    h: torch.Tensor,
    D_state: torch.Tensor,
    infi_norm_w: torch.Tensor,
    infi_scorer_w: torch.Tensor,
    infi_scorer_b: torch.Tensor | None = None,
    *,
    infi_beta: float = 0.88,
    infi_unit_d1: bool = True,
    is_first: bool = False,
    eps: float = 1e-6,
    init_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """严格对齐 src/loop_omni.py:1460-1479 InfiLoop `_post_core` 参考实现。"""
    acc_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
    zf = z.to(dtype=acc_dtype)
    hf = h.to(dtype=acc_dtype)
    df = D_state.to(dtype=acc_dtype)
    r = torch.rsqrt(zf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    z_norm = zf * r * (float(init_scale) + infi_norm_w.to(dtype=acc_dtype))
    sw = infi_scorer_w.reshape(1, -1).to(dtype=acc_dtype)
    sb = infi_scorer_b.reshape(1).to(dtype=acc_dtype) if infi_scorer_b is not None else None
    raw_s = F.linear(z_norm, sw, sb)
    s_r = torch.tanh(raw_s) if infi_unit_d1 else (2.0 * torch.tanh(0.5 * raw_s))
    e_r = torch.exp(s_r)
    if is_first:
        D_new = torch.ones_like(e_r) if infi_unit_d1 else e_r
        h_new_f = zf
    else:
        D_new = float(infi_beta) * df + e_r
        gamma_r = e_r / D_new
        h_new_f = hf + gamma_r * (zf - hf)
    h_new = h_new_f.to(dtype=h.dtype)
    delta_h = h_new - h
    return h_new, delta_h, D_new.to(dtype=D_state.dtype)


class _FusedInfiLoopPostCoreNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        z: torch.Tensor,
        h: torch.Tensor,
        D_state: torch.Tensor,
        infi_norm_w: torch.Tensor,
        infi_scorer_w: torch.Tensor,
        infi_scorer_b: torch.Tensor | None,
        infi_beta: float,
        infi_unit_d1: bool,
        is_first: bool,
        eps: float,
        init_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        orig_shape = h.shape
        D = orig_shape[-1]
        N = h.numel() // D
        d_shape = D_state.shape
        sw_shape = infi_scorer_w.shape
        sb_shape = infi_scorer_b.shape if infi_scorer_b is not None else None
        device = h.device
        dtype = h.dtype

        z_c = z if (z.dtype == dtype and z.is_contiguous()) else z.to(dtype=dtype).contiguous()
        h_c = h if h.is_contiguous() else h.contiguous()
        D_c = D_state if (D_state.dtype == torch.float32 and D_state.is_contiguous()) else D_state.to(dtype=torch.float32).contiguous()
        nw_f = infi_norm_w if (infi_norm_w.dtype == torch.float32 and infi_norm_w.is_contiguous()) else infi_norm_w.to(dtype=torch.float32).contiguous()
        sw_f = infi_scorer_w.reshape(D)
        if sw_f.dtype != torch.float32 or not sw_f.is_contiguous():
            sw_f = sw_f.to(dtype=torch.float32).contiguous()
        has_bias = 1 if infi_scorer_b is not None else 0
        if has_bias:
            sb_f = infi_scorer_b.reshape(1)
            if sb_f.dtype != torch.float32 or not sb_f.is_contiguous():
                sb_f = sb_f.to(dtype=torch.float32).contiguous()
            sb_ptr = sb_f.data_ptr()
        else:
            sb_f = None
            sb_ptr = 0

        h_new = torch.empty_like(h_c)
        delta_h = torch.empty_like(h_c)
        D_new = torch.empty(d_shape, dtype=torch.float32, device=device)
        rstd = torch.empty((N,), dtype=torch.float32, device=device)
        raw_nb = torch.empty((N,), dtype=torch.float32, device=device)
        er_buf = torch.empty((N,), dtype=torch.float32, device=device)
        gam_buf = torch.empty((N,), dtype=torch.float32, device=device)

        if N > 0 and D > 0:
            mod = _get_core_glue_module(dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            z_ptr, h_ptr = z_c.data_ptr(), h_c.data_ptr()
            nw_ptr, sw_ptr = nw_f.data_ptr(), sw_f.data_ptr()
            hn_ptr, dh_ptr = h_new.data_ptr(), delta_h.data_ptr()
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = z_ptr
            u64[1].value = h_ptr
            u64[2].value = D_c.data_ptr()
            u64[3].value = nw_ptr
            u64[4].value = sw_ptr
            u64[5].value = sb_ptr
            u64[6].value = hn_ptr
            u64[7].value = dh_ptr
            u64[8].value = D_new.data_ptr()
            u64[9].value = rstd.data_ptr()
            u64[10].value = raw_nb.data_ptr()
            u64[11].value = er_buf.data_ptr()
            u64[12].value = gam_buf.data_ptr()
            for idx in range(13):
                pa[idx] = sc.u64_addr[idx]
            aligned_16 = (
                D == 256 and (z_ptr & 15) == 0 and (h_ptr & 15) == 0
                and (nw_ptr & 15) == 0 and (sw_ptr & 15) == 0
                and (hn_ptr & 15) == 0 and (dh_ptr & 15) == 0
            )
            if aligned_16:
                i32[0].value = N
                f32[0].value = float(infi_beta)
                f32[1].value = float(eps)
                f32[2].value = float(init_scale)
                i32[1].value = 1 if infi_unit_d1 else 0
                i32[2].value = 1 if is_first else 0
                i32[3].value = has_bias
                pa[13] = sc.i32_addr[0]
                pa[14] = sc.f32_addr[0]
                pa[15] = sc.f32_addr[1]
                pa[16] = sc.f32_addr[2]
                pa[17] = sc.i32_addr[1]
                pa[18] = sc.i32_addr[2]
                pa[19] = sc.i32_addr[3]
                _launch_raw(mod["funcs"]["infiloop_post_core_fwd_d256_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                i32[0].value = N
                i32[1].value = D
                f32[0].value = float(infi_beta)
                f32[1].value = float(eps)
                f32[2].value = float(init_scale)
                i32[2].value = 1 if infi_unit_d1 else 0
                i32[3].value = 1 if is_first else 0
                i32[4].value = has_bias
                pa[13] = sc.i32_addr[0]
                pa[14] = sc.i32_addr[1]
                pa[15] = sc.f32_addr[0]
                pa[16] = sc.f32_addr[1]
                pa[17] = sc.f32_addr[2]
                pa[18] = sc.i32_addr[2]
                pa[19] = sc.i32_addr[3]
                pa[20] = sc.i32_addr[4]
                _launch_raw(mod["funcs"]["infiloop_post_core_fwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(z_c, h_c, nw_f, sw_f, sb_f, rstd, raw_nb, er_buf, gam_buf, D_new)
        ctx.meta = (
            orig_shape, d_shape, sw_shape, sb_shape, N, D,
            dtype, z.dtype, D_state.dtype, infi_norm_w.dtype, infi_scorer_w.dtype,
            infi_scorer_b.dtype if has_bias else None,
            float(infi_beta), bool(infi_unit_d1), bool(is_first), float(init_scale), has_bias,
        )
        return h_new, delta_h, D_new if D_state.dtype == torch.float32 else D_new.to(dtype=D_state.dtype)

    @staticmethod
    def backward(ctx, grad_h_new: torch.Tensor | None, grad_delta_h: torch.Tensor | None, grad_D_new: torch.Tensor | None):
        z_c, h_c, nw_f, sw_f, sb_f, rstd, raw_nb, er_buf, gam_buf, D_new = ctx.saved_tensors
        (
            orig_shape, d_shape, sw_shape, sb_shape, N, D,
            dtype, z_orig_dtype, d_orig_dtype, nw_orig_dtype, sw_orig_dtype, sb_orig_dtype,
            infi_beta, infi_unit_d1, is_first, init_scale, has_bias,
        ) = ctx.meta
        device = h_c.device

        need_dz = ctx.needs_input_grad[0]
        need_dh = ctx.needs_input_grad[1]
        need_dD = ctx.needs_input_grad[2]
        need_dw = ctx.needs_input_grad[3]
        need_dv = ctx.needs_input_grad[4]
        need_db = bool(has_bias and ctx.needs_input_grad[5])

        if N == 0 or D == 0:
            gz = torch.zeros(orig_shape, dtype=z_orig_dtype, device=device) if need_dz else None
            gh = torch.zeros(orig_shape, dtype=dtype, device=device) if need_dh else None
            gD = torch.zeros(d_shape, dtype=d_orig_dtype, device=device) if need_dD else None
            gw = torch.zeros((D,), dtype=nw_orig_dtype, device=device) if need_dw else None
            gv = torch.zeros(sw_shape, dtype=sw_orig_dtype, device=device) if need_dv else None
            gb = torch.zeros(sb_shape, dtype=sb_orig_dtype, device=device) if need_db else None
            return gz, gh, gD, gw, gv, gb, None, None, None, None, None

        has_ghn = 1 if grad_h_new is not None else 0
        has_gdh = 1 if grad_delta_h is not None else 0
        has_gD = 1 if grad_D_new is not None else 0
        ghn_c = (grad_h_new if (grad_h_new.dtype == dtype and grad_h_new.is_contiguous()) else grad_h_new.to(dtype=dtype).contiguous()) if has_ghn else None
        gdh_c = (grad_delta_h if (grad_delta_h.dtype == dtype and grad_delta_h.is_contiguous()) else grad_delta_h.to(dtype=dtype).contiguous()) if has_gdh else None
        gD_c = (grad_D_new if (grad_D_new.dtype == torch.float32 and grad_D_new.is_contiguous()) else grad_D_new.to(dtype=torch.float32).contiguous()) if has_gD else None

        dz = torch.empty_like(h_c) if need_dz else None
        dh = torch.empty_like(h_c) if need_dh else None
        dD_in = torch.empty(d_shape, dtype=torch.float32, device=device) if need_dD else None

        z_ptr, h_ptr = z_c.data_ptr(), h_c.data_ptr()
        nw_ptr, sw_ptr = nw_f.data_ptr(), sw_f.data_ptr()
        ghn_ptr = ghn_c.data_ptr() if has_ghn else 0
        gdh_ptr = gdh_c.data_ptr() if has_gdh else 0
        dz_ptr = dz.data_ptr() if need_dz else 0
        dh_ptr = dh.data_ptr() if need_dh else 0

        aligned_16 = (
            D == 256 and (z_ptr & 15) == 0 and (h_ptr & 15) == 0
            and (nw_ptr & 15) == 0 and (sw_ptr & 15) == 0
            and (not has_ghn or (ghn_ptr & 15) == 0)
            and (not has_gdh or (gdh_ptr & 15) == 0)
            and (not need_dz or (dz_ptr & 15) == 0)
            and (not need_dh or (dh_ptr & 15) == 0)
        )
        n_blocks = min((N + 3) >> 2, 136) if aligned_16 else min(N, 68)
        dw_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dw else None
        dv_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dv else None
        db_part = torch.empty((n_blocks,), dtype=torch.float32, device=device) if need_db else None

        flags = (
            (has_ghn << 0) | (has_gdh << 1) | (has_gD << 2)
            | ((1 if need_dz else 0) << 3) | ((1 if need_dh else 0) << 4)
            | ((1 if need_dD else 0) << 5) | ((1 if need_dw else 0) << 6)
            | ((1 if need_dv else 0) << 7) | ((1 if need_db else 0) << 8)
        )

        mod = _get_core_glue_module(dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        # 19 个指针参数：超过默认 16 槽的 u64 时按需使用局部 ctypes 数组（仍在零 GPU 同步下执行）
        ptr_vals = [
            z_ptr, h_ptr, nw_ptr, sw_ptr,
            sb_f.data_ptr() if has_bias else 0,
            rstd.data_ptr(), raw_nb.data_ptr(), er_buf.data_ptr(), gam_buf.data_ptr(), D_new.data_ptr(),
            ghn_ptr, gdh_ptr, gD_c.data_ptr() if has_gD else 0,
            dz_ptr, dh_ptr, dD_in.data_ptr() if need_dD else 0,
            dw_part.data_ptr() if need_dw else 0,
            dv_part.data_ptr() if need_dv else 0,
            db_part.data_ptr() if need_db else 0,
        ]
        c_u64 = (ctypes.c_uint64 * 19)(*ptr_vals)
        i32, f32 = sc.i32, sc.f32
        if aligned_16:
            c_pa = (ctypes.c_void_p * 26)()
            for idx in range(19):
                c_pa[idx] = ctypes.addressof(c_u64) + idx * 8
            i32[0].value = N
            f32[0].value = infi_beta
            f32[1].value = init_scale
            i32[1].value = 1 if infi_unit_d1 else 0
            i32[2].value = 1 if is_first else 0
            i32[3].value = has_bias
            i32[4].value = flags
            c_pa[19] = sc.i32_addr[0]
            c_pa[20] = sc.f32_addr[0]
            c_pa[21] = sc.f32_addr[1]
            c_pa[22] = sc.i32_addr[1]
            c_pa[23] = sc.i32_addr[2]
            c_pa[24] = sc.i32_addr[3]
            c_pa[25] = sc.i32_addr[4]
            _launch_raw(mod["funcs"]["infiloop_post_core_bwd_d256_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, c_pa)
        else:
            c_pa = (ctypes.c_void_p * 27)()
            for idx in range(19):
                c_pa[idx] = ctypes.addressof(c_u64) + idx * 8
            i32[0].value = N
            i32[1].value = D
            f32[0].value = infi_beta
            f32[1].value = init_scale
            i32[2].value = 1 if infi_unit_d1 else 0
            i32[3].value = 1 if is_first else 0
            i32[4].value = has_bias
            i32[5].value = flags
            c_pa[19] = sc.i32_addr[0]
            c_pa[20] = sc.i32_addr[1]
            c_pa[21] = sc.f32_addr[0]
            c_pa[22] = sc.f32_addr[1]
            c_pa[23] = sc.i32_addr[2]
            c_pa[24] = sc.i32_addr[3]
            c_pa[25] = sc.i32_addr[4]
            c_pa[26] = sc.i32_addr[5]
            _launch_raw(mod["funcs"]["infiloop_post_core_bwd_generic_kernel"], n_blocks, 1, 1, 256, 1, 1, stream_ptr, c_pa)

        red_fn = mod["funcs"]["infiloop_reduce_part_kernel"]
        u64, pa = sc.u64, sc.ptrs_arr

        def _reduce_vec(part: torch.Tensor) -> torch.Tensor:
            if n_blocks == 1:
                return part.squeeze(0)
            out_v = torch.empty((D,), dtype=torch.float32, device=device)
            u64[0].value = part.data_ptr()
            u64[1].value = out_v.data_ptr()
            i32[0].value = n_blocks
            i32[1].value = D
            pa[0], pa[1], pa[2], pa[3] = sc.u64_addr[0], sc.u64_addr[1], sc.i32_addr[0], sc.i32_addr[1]
            _launch_raw(red_fn, (D + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)
            return out_v

        gw = None
        if need_dw:
            gw_f = _reduce_vec(dw_part)
            gw = gw_f if nw_orig_dtype == torch.float32 else gw_f.to(dtype=nw_orig_dtype)
        gv = None
        if need_dv:
            gv_f = _reduce_vec(dv_part).reshape(sw_shape)
            gv = gv_f if sw_orig_dtype == torch.float32 else gv_f.to(dtype=sw_orig_dtype)
        gb = None
        if need_db:
            gb_f = db_part.sum().reshape(sb_shape)
            gb = gb_f if sb_orig_dtype == torch.float32 else gb_f.to(dtype=sb_orig_dtype)

        gz = (dz if z_orig_dtype == dtype else dz.to(dtype=z_orig_dtype)) if need_dz else None
        gD = (dD_in if d_orig_dtype == torch.float32 else dD_in.to(dtype=d_orig_dtype)) if need_dD else None
        return gz, dh, gD, gw, gv, gb, None, None, None, None, None


def fused_infiloop_post_core_nvrtc(
    z: torch.Tensor,
    h: torch.Tensor,
    D_state: torch.Tensor,
    infi_norm_w: torch.Tensor,
    infi_scorer_w: torch.Tensor,
    infi_scorer_b: torch.Tensor | None = None,
    infi_beta: float = 0.88,
    infi_unit_d1: bool = True,
    step_idx: int = 0,
    *,
    is_first: bool | None = None,
    eps: float = 1e-6,
    init_scale: float = 1.0,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 InfiLoop `_post_core`（`infi_norm + infi_scorer + tanh/exp + h_new/delta_h/D_new`）。

    严格对齐 `src/loop_omni.py:1460-1479`：
    - 输入：`z`（Core 输出 `[B,T,D]`）、`h`（上轮状态 `[B,T,D]`）、`D_state`（分母状态 `[B,T,1]`）、
      `infi_norm_w`（`[D]`）、`infi_scorer_w`（`[1,D]` 或 `[D]`）、可选 `infi_scorer_b`（`[1]` 或 None）；
    - `is_first` 缺省按 `step_idx == 0` 判定；
    - 返回：`(h_new, delta_h, D_new)`，其中 `delta_h = h_new - h`。
    """
    if z.shape != h.shape or h.ndim < 2:
        raise ValueError(f"z 与 h 必须同形且至少 2D，得到 z={tuple(z.shape)}, h={tuple(h.shape)}")
    D = h.shape[-1]
    if infi_norm_w.shape != (D,) or infi_scorer_w.numel() != D:
        raise ValueError(
            f"infi_norm_w 须为 ({D},)、infi_scorer_w 元素数须为 {D}，"
            f"得到 {tuple(infi_norm_w.shape)} 与 {tuple(infi_scorer_w.shape)}"
        )
    first_flag = (int(step_idx) == 0) if is_first is None else bool(is_first)
    if (
        not force_eager
        and z.is_cuda
        and h.is_cuda
        and D_state.is_cuda
        and infi_norm_w.is_cuda
        and infi_scorer_w.is_cuda
        and (infi_scorer_b is None or infi_scorer_b.is_cuda)
        and h.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedInfiLoopPostCoreNVRTC.apply(
            z, h, D_state, infi_norm_w, infi_scorer_w, infi_scorer_b,
            float(infi_beta), bool(infi_unit_d1), first_flag, float(eps), float(init_scale),
        )
    return _infiloop_post_core_eager(
        z, h, D_state, infi_norm_w, infi_scorer_w, infi_scorer_b,
        infi_beta=float(infi_beta), infi_unit_d1=bool(infi_unit_d1),
        is_first=first_flag, eps=float(eps), init_scale=float(init_scale),
    )


# ---------------------------------------------------------------------------
# 5. NorMuon 优化器 NVRTC 融合原语（零中间张量 Momentum+Pack / RowVar+Renorm+CWD）
# ---------------------------------------------------------------------------

@torch.no_grad()
def normuon_mom_pack_nvrtc(
    g_ptrs: torch.Tensor,
    buf_ptrs: torch.Tensor,
    m_cat: torch.Tensor,
    r_dim: int,
    c_dim: int,
    n_non: int,
    n_total: int,
    mom: float,
    grad_scale: torch.Tensor | None = None,
) -> None:
    """CUDA 原地更新 NorMuon momentum_buffer 并同步打包（含可选转置与 grad_scale）至 m_cat。"""
    if n_total <= 0:
        return
    device = m_cat.device
    mod = _get_normuon_module(m_cat.dtype, device)
    fn = mod["funcs"]["normuon_mom_pack_kernel"]
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    gs_ptr = 0
    if grad_scale is not None:
        gs_t = grad_scale if (grad_scale.is_cuda and grad_scale.dtype == torch.float32) else grad_scale.to(device=device, dtype=torch.float32)
        gs_ptr = gs_t.data_ptr()
    sc = _get_scratch()
    u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
    u64[0].value = g_ptrs.data_ptr()
    u64[1].value = buf_ptrs.data_ptr()
    u64[2].value = m_cat.data_ptr()
    u64[3].value = gs_ptr
    i32[0].value = int(r_dim)
    i32[1].value = int(c_dim)
    i32[2].value = int(n_non)
    i32[3].value = int(n_total)
    f32[0].value = float(mom)
    pa[0], pa[1], pa[2], pa[3] = sc.u64_addr[0], sc.u64_addr[1], sc.u64_addr[2], sc.u64_addr[3]
    pa[4], pa[5], pa[6], pa[7], pa[8] = sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2], sc.i32_addr[3], sc.f32_addr[0]
    _launch_raw(fn, int(n_total), 1, 1, 256, 1, 1, stream_ptr, pa)


@torch.no_grad()
def normuon_rowvar_renorm_cwd_nvrtc(
    o_work: torch.Tensor,
    v_cat: torch.Tensor,
    p_ptrs: torch.Tensor,
    group_idx: torch.Tensor,
    wds: torch.Tensor,
    beta2s: torch.Tensor,
    group_lrs: torch.Tensor,
    m_dim: int,
    n_dim: int,
    aspect: float,
) -> None:
    """CUDA 单核融合 NorMuon 行方差更新 + 精确范数还原 + Cautious Weight Decay + FP32 参数步进。"""
    N = int(o_work.size(0))
    if N <= 0:
        return
    device = o_work.device
    mod = _get_normuon_module(o_work.dtype, device)
    fn = mod["funcs"]["normuon_rowvar_renorm_cwd_kernel"]
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    sc = _get_scratch()
    u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
    u64[0].value = o_work.data_ptr()
    u64[1].value = v_cat.data_ptr()
    u64[2].value = p_ptrs.data_ptr()
    u64[3].value = group_idx.data_ptr()
    u64[4].value = wds.data_ptr()
    u64[5].value = beta2s.data_ptr()
    u64[6].value = group_lrs.data_ptr()
    i32[0].value = N
    i32[1].value = int(m_dim)
    i32[2].value = int(n_dim)
    f32[0].value = float(aspect)
    for idx in range(7):
        pa[idx] = sc.u64_addr[idx]
    pa[7], pa[8], pa[9], pa[10] = sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2], sc.f32_addr[0]
    _launch_raw(fn, N, 1, 1, 256, 1, 1, stream_ptr, pa)


# ---------------------------------------------------------------------------
# 6. Round-2 融合核 Python Autograd 封装（KDA QKV+DWConv+L2Norm / GatePrep / HeadNorm+Gate / ResNorm）
# ---------------------------------------------------------------------------

def _kda_qkv_dwconv_l2norm_eager(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor | None,
    q_zero_mask: torch.Tensor | None,
    n_head: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv_proj.shape
    D = n_head * head_dim
    q_p, k_p, v_p = qkv_proj.split(D, dim=-1)
    if q_zero_mask is not None:
        q_p = q_p * (~q_zero_mask).unsqueeze(-1).to(dtype=q_p.dtype)
    q_raw = fused_causal_dwconv_k4_silu(q_p, q_conv, reset_mask=reset_mask)
    k_raw = fused_causal_dwconv_k4_silu(k_p, k_conv, reset_mask=reset_mask)
    v_raw = fused_causal_dwconv_k4_silu(v_p, v_conv, reset_mask=reset_mask)
    q_4d = F.normalize(q_raw.view(B, T, n_head, head_dim).float(), dim=-1, eps=eps).to(dtype=qkv_proj.dtype)
    k_4d = F.normalize(k_raw.view(B, T, n_head, head_dim).float(), dim=-1, eps=eps).to(dtype=qkv_proj.dtype)
    v_4d = v_raw.view(B, T, n_head, head_dim)
    return q_4d, k_4d, v_4d


class _FusedKDAQKVDWConvL2NormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv_proj: torch.Tensor,
        q_conv: torch.Tensor,
        k_conv: torch.Tensor,
        v_conv: torch.Tensor,
        reset_mask: torch.Tensor | None,
        q_zero_mask: torch.Tensor | None,
        n_head: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, three_d = qkv_proj.shape
        D = n_head * head_dim
        dtype = qkv_proj.dtype
        dev = qkv_proj.device
        qkv_c = qkv_proj.contiguous()
        qw_c = q_conv.reshape(D, 4).float().contiguous()
        kw_c = k_conv.reshape(D, 4).float().contiguous()
        vw_c = v_conv.reshape(D, 4).float().contiguous()
        r_u8 = (
            reset_mask.to(dtype=torch.uint8).contiguous()
            if reset_mask is not None
            else torch.empty(0, dtype=torch.uint8, device=dev)
        )
        qz_u8 = (
            q_zero_mask.to(dtype=torch.uint8).contiguous()
            if q_zero_mask is not None
            else torch.empty(0, dtype=torch.uint8, device=dev)
        )
        q_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        k_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        v_out = torch.empty((B, T, n_head, head_dim), dtype=dtype, device=dev)
        if B > 0 and T > 0:
            mod = _get_kda_qkv_norm_module(dtype, dev)
            fn = mod["funcs"]["kda_qkv_dwconv_l2norm_fwd_dh64_kernel"]
            tiles_per_b = (T + 31) // 32
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = qkv_c.data_ptr()
            u64[1].value = qw_c.data_ptr()
            u64[2].value = kw_c.data_ptr()
            u64[3].value = vw_c.data_ptr()
            u64[4].value = r_u8.data_ptr() if reset_mask is not None else 0
            u64[5].value = qz_u8.data_ptr() if q_zero_mask is not None else 0
            u64[6].value = q_out.data_ptr()
            u64[7].value = k_out.data_ptr()
            u64[8].value = v_out.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = n_head
            i32[3].value = tiles_per_b
            i32[4].value = 1 if reset_mask is not None else 0
            i32[5].value = 1 if q_zero_mask is not None else 0
            f32[0].value = float(eps)
            for idx in range(9):
                pa[idx] = sc.u64_addr[idx]
            for idx in range(6):
                pa[9 + idx] = sc.i32_addr[idx]
            pa[15] = sc.f32_addr[0]
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            _launch_raw(fn, B * tiles_per_b, n_head, 1, 64, 1, 1, stream_ptr, pa)
        ctx.save_for_backward(qkv_c, qw_c, kw_c, vw_c, r_u8, qz_u8)
        ctx.meta = (
            B, T, n_head, head_dim, float(eps),
            reset_mask is not None, q_zero_mask is not None,
            q_conv.shape, k_conv.shape, v_conv.shape,
            q_conv.dtype, k_conv.dtype, v_conv.dtype,
        )
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        qkv_c, qw_c, kw_c, vw_c, r_u8, qz_u8 = ctx.saved_tensors
        (
            B, T, n_head, head_dim, eps, has_r, has_qz,
            q_sh, k_sh, v_sh, q_dt, k_dt, v_dt,
        ) = ctx.meta
        D = n_head * head_dim
        dtype = qkv_c.dtype
        dev = qkv_c.device
        if B == 0 or T == 0:
            return (
                torch.zeros_like(qkv_c),
                torch.zeros(q_sh, dtype=q_dt, device=dev),
                torch.zeros(k_sh, dtype=k_dt, device=dev),
                torch.zeros(v_sh, dtype=v_dt, device=dev),
                None, None, None, None, None,
            )
        dq_c = dq_out.contiguous() if dq_out.dtype == dtype else dq_out.to(dtype=dtype).contiguous()
        dk_c = dk_out.contiguous() if dk_out.dtype == dtype else dk_out.to(dtype=dtype).contiguous()
        dv_c = dv_out.contiguous() if dv_out.dtype == dtype else dv_out.to(dtype=dtype).contiguous()
        dqkv = torch.empty_like(qkv_c)
        tiles_per_b = (T + 63) // 64
        n_bt = B * tiles_per_b
        dw_part = torch.empty((3, n_bt, D, 4), dtype=torch.float32, device=dev)
        dqw = torch.empty((D, 4), dtype=torch.float32, device=dev)
        dkw = torch.empty((D, 4), dtype=torch.float32, device=dev)
        dvw = torch.empty((D, 4), dtype=torch.float32, device=dev)

        mod = _get_kda_qkv_norm_module(dtype, dev)
        fn_bwd = mod["funcs"]["kda_qkv_dwconv_l2norm_bwd_dh64_kernel"]
        fn_red = mod["funcs"]["kda_qkv_dw_reduce_kernel"]
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = qkv_c.data_ptr()
        u64[1].value = qw_c.data_ptr()
        u64[2].value = kw_c.data_ptr()
        u64[3].value = vw_c.data_ptr()
        u64[4].value = r_u8.data_ptr() if has_r else 0
        u64[5].value = qz_u8.data_ptr() if has_qz else 0
        u64[6].value = dq_c.data_ptr()
        u64[7].value = dk_c.data_ptr()
        u64[8].value = dv_c.data_ptr()
        u64[9].value = dqkv.data_ptr()
        u64[10].value = dw_part.data_ptr()
        i32[0].value = B
        i32[1].value = T
        i32[2].value = n_head
        i32[3].value = tiles_per_b
        i32[4].value = 1 if has_r else 0
        i32[5].value = 1 if has_qz else 0
        f32[0].value = eps
        for idx in range(11):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(6):
            pa[11 + idx] = sc.i32_addr[idx]
        pa[17] = sc.f32_addr[0]
        _launch_raw(fn_bwd, n_bt, n_head, 1, 64, 1, 1, stream_ptr, pa)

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
        return dqkv, dqw_o, dkw_o, dvw_o, None, None, None, None, None


def fused_kda_qkv_dwconv_l2norm(
    qkv_proj: torch.Tensor,
    q_conv: torch.Tensor,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    reset_mask: torch.Tensor | None,
    q_zero_mask: torch.Tensor | None,
    n_head: int,
    head_dim: int,
    *,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 KDA+ q/k/v 切片、q_zero_mask、因果 k=4 DWConv+SiLU 与 Q/K 每头 L2Norm。"""
    if (
        (not force_eager)
        and head_dim == 64
        and qkv_proj.is_cuda
        and qkv_proj.dtype in (torch.bfloat16, torch.float32)
        and (reset_mask is None or reset_mask.is_cuda)
        and (q_zero_mask is None or q_zero_mask.is_cuda)
    ):
        return _FusedKDAQKVDWConvL2NormNVRTC.apply(
            qkv_proj, q_conv, k_conv, v_conv, reset_mask, q_zero_mask, int(n_head), int(head_dim), float(eps)
        )
    return _kda_qkv_dwconv_l2norm_eager(
        qkv_proj, q_conv, k_conv, v_conv, reset_mask, q_zero_mask, int(n_head), int(head_dim), eps=eps
    )


def _kda_gate_prep_eager(
    a_logits: torch.Tensor,
    be_logits: torch.Tensor,
    bw_logits: torch.Tensor,
    a_bias: torch.Tensor,
    w_dt: torch.Tensor,
    dt_scale: torch.Tensor,
    w_n: torch.Tensor,
    dt_phys: torch.Tensor | None,
    dn_skip: torch.Tensor | None,
    c_t: torch.Tensor | None,
    n_head: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = a_logits.shape
    H, dh = n_head, head_dim
    la_data = F.logsigmoid(a_logits.float().view(B, T, H, dh) + a_bias.view(1, 1, H, dh))
    be_raw = 2.0 * torch.sigmoid(be_logits.float())
    bw_raw = torch.sigmoid(bw_logits.float())
    if c_t is not None:
        c4 = c_t.float().view(B, T, 1, 1)
        c3 = c_t.float().view(B, T, 1)
        la_data = c4 * la_data
        be = c3 * be_raw
        bw = c3 * bw_raw
    else:
        be, bw = be_raw, bw_raw
    dt_dec = (F.softplus(w_dt) * torch.exp(dt_scale.clamp(-4.0, 4.0))).view(1, 1, H, 1)
    dn_dec = F.softplus(w_n).view(1, 1, H, 1)
    dt_t = (
        torch.zeros((B, T, 1, 1), dtype=torch.float32, device=a_logits.device)
        if dt_phys is None
        else dt_phys.float().clamp_min(0.0).view(B, T, 1, 1)
    )
    dn_t = (
        torch.ones((B, T, 1, 1), dtype=torch.float32, device=a_logits.device)
        if dn_skip is None
        else dn_skip.float().clamp_min(0.0).view(B, T, 1, 1)
    )
    log_alpha = (la_data - dt_dec * dt_t - dn_dec * dn_t).clamp_max(0.0)
    return log_alpha, be, bw


class _FusedKDAGatePrepNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_logits: torch.Tensor,
        be_logits: torch.Tensor,
        bw_logits: torch.Tensor,
        a_bias: torch.Tensor,
        w_dt: torch.Tensor,
        dt_scale: torch.Tensor,
        w_n: torch.Tensor,
        dt_phys: torch.Tensor | None,
        dn_skip: torch.Tensor | None,
        c_t: torch.Tensor | None,
        n_head: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = a_logits.shape
        BT = B * T
        H, dh = n_head, head_dim
        dtype = a_logits.dtype
        dev = a_logits.device
        a_c = a_logits.contiguous()
        be_c = be_logits.contiguous() if be_logits.dtype == dtype else be_logits.to(dtype=dtype).contiguous()
        bw_c = bw_logits.contiguous() if bw_logits.dtype == dtype else bw_logits.to(dtype=dtype).contiguous()
        ab_c = a_bias.float().contiguous()
        wdt_c = w_dt.float().contiguous()
        dsc_c = dt_scale.float().contiguous()
        wn_c = w_n.float().contiguous()
        has_dt = dt_phys is not None
        has_dn = dn_skip is not None
        has_c = c_t is not None
        dt_c = dt_phys.float().contiguous() if has_dt else torch.empty(0, dtype=torch.float32, device=dev)
        if has_dn:
            if dn_skip.dtype == torch.int64:
                dn_c = dn_skip.contiguous()
                dn_i64 = True
            else:
                dn_c = dn_skip.float().contiguous()
                dn_i64 = False
        else:
            dn_c = torch.empty(0, dtype=torch.float32, device=dev)
            dn_i64 = False
        c_c = c_t.float().contiguous() if has_c else torch.empty(0, dtype=torch.float32, device=dev)

        la_out = torch.empty((B, T, H, dh), dtype=torch.float32, device=dev)
        be_out = torch.empty((B, T, H), dtype=torch.float32, device=dev)
        bw_out = torch.empty((B, T, H), dtype=torch.float32, device=dev)
        if BT > 0:
            mod = _get_kda_gate_prep_module(dtype, dev)
            fn = mod["funcs"]["kda_gate_prep_fwd_kernel"]
            grid_x = min(BT, 256)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = a_c.data_ptr()
            u64[1].value = be_c.data_ptr()
            u64[2].value = bw_c.data_ptr()
            u64[3].value = ab_c.data_ptr()
            u64[4].value = wdt_c.data_ptr()
            u64[5].value = dsc_c.data_ptr()
            u64[6].value = wn_c.data_ptr()
            u64[7].value = dt_c.data_ptr() if has_dt else 0
            u64[8].value = dn_c.data_ptr() if has_dn else 0
            u64[9].value = c_c.data_ptr() if has_c else 0
            u64[10].value = la_out.data_ptr()
            u64[11].value = be_out.data_ptr()
            u64[12].value = bw_out.data_ptr()
            i32[0].value = BT
            i32[1].value = H
            i32[2].value = dh
            i32[3].value = 1 if has_dt else 0
            i32[4].value = 1 if has_dn else 0
            i32[5].value = 1 if dn_i64 else 0
            i32[6].value = 1 if has_c else 0
            for idx in range(13):
                pa[idx] = sc.u64_addr[idx]
            for idx in range(7):
                pa[13 + idx] = sc.i32_addr[idx]
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            _launch_raw(fn, grid_x, H, 1, 64, 1, 1, stream_ptr, pa)
        ctx.save_for_backward(a_c, be_c, bw_c, ab_c, wdt_c, dsc_c, wn_c, dt_c, dn_c, c_c)
        ctx.meta = (
            B, T, H, dh, has_dt, has_dn, dn_i64, has_c,
            be_logits.dtype, bw_logits.dtype, a_bias.dtype, w_dt.dtype, dt_scale.dtype, w_n.dtype,
            (c_t.dtype if has_c else torch.float32),
        )
        return la_out, be_out, bw_out

    @staticmethod
    def backward(ctx, d_la: torch.Tensor, d_be: torch.Tensor, d_bw: torch.Tensor):
        a_c, be_c, bw_c, ab_c, wdt_c, dsc_c, wn_c, dt_c, dn_c, c_c = ctx.saved_tensors
        (
            B, T, H, dh, has_dt, has_dn, dn_i64, has_c,
            be_dt, bw_dt, ab_dt, wdt_dt, dsc_dt, wn_dt, ct_dt,
        ) = ctx.meta
        BT = B * T
        D = H * dh
        dtype = a_c.dtype
        dev = a_c.device
        need_dc = bool(has_c and ctx.needs_input_grad[9])
        if BT == 0:
            return (
                torch.zeros_like(a_c),
                torch.zeros((B, T, H), dtype=be_dt, device=dev),
                torch.zeros((B, T, H), dtype=bw_dt, device=dev),
                torch.zeros((D,), dtype=ab_dt, device=dev),
                torch.zeros((H,), dtype=wdt_dt, device=dev),
                torch.zeros((H,), dtype=dsc_dt, device=dev),
                torch.zeros((H,), dtype=wn_dt, device=dev),
                None, None,
                torch.zeros((B, T), dtype=ct_dt, device=dev) if need_dc else None,
                None, None,
            )
        dla_c = d_la.float().contiguous()
        dbe_c = d_be.float().contiguous()
        dbw_c = d_bw.float().contiguous()
        da_log = torch.empty_like(a_c)
        dbe_log = torch.empty_like(be_c)
        dbw_log = torch.empty_like(bw_c)

        n_tiles = min(BT, 32)
        part_ab = torch.zeros((n_tiles, D), dtype=torch.float32, device=dev) if dh > 128 else torch.empty((n_tiles, D), dtype=torch.float32, device=dev)
        part_wdt = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        part_dsc = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        part_wn = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        dc_head = torch.empty((BT, H), dtype=torch.float32, device=dev) if need_dc else torch.empty(0, dtype=torch.float32, device=dev)

        dab = torch.empty((D,), dtype=torch.float32, device=dev)
        dwdt = torch.empty((H,), dtype=torch.float32, device=dev)
        ddsc = torch.empty((H,), dtype=torch.float32, device=dev)
        dwn = torch.empty((H,), dtype=torch.float32, device=dev)
        dct = torch.empty((B, T), dtype=torch.float32, device=dev) if need_dc else torch.empty(0, dtype=torch.float32, device=dev)

        mod = _get_kda_gate_prep_module(dtype, dev)
        fn_bwd = mod["funcs"]["kda_gate_prep_bwd_kernel"]
        fn_red = mod["funcs"]["kda_gate_prep_reduce_kernel"]
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        c_u64 = (ctypes.c_uint64 * 21)(
            a_c.data_ptr(), be_c.data_ptr(), bw_c.data_ptr(),
            ab_c.data_ptr(), wdt_c.data_ptr(), dsc_c.data_ptr(), wn_c.data_ptr(),
            dt_c.data_ptr() if has_dt else 0,
            dn_c.data_ptr() if has_dn else 0,
            c_c.data_ptr() if has_c else 0,
            dla_c.data_ptr(), dbe_c.data_ptr(), dbw_c.data_ptr(),
            da_log.data_ptr(), dbe_log.data_ptr(), dbw_log.data_ptr(),
            part_ab.data_ptr(), part_wdt.data_ptr(), part_dsc.data_ptr(), part_wn.data_ptr(),
            dc_head.data_ptr() if need_dc else 0,
        )
        c_i32 = (ctypes.c_int32 * 8)(
            BT, H, dh,
            1 if has_dt else 0,
            1 if has_dn else 0,
            1 if dn_i64 else 0,
            1 if has_c else 0,
            1 if need_dc else 0,
        )
        pa_b = (ctypes.c_void_p * 29)()
        base_u = ctypes.addressof(c_u64)
        base_i = ctypes.addressof(c_i32)
        for idx in range(21):
            pa_b[idx] = base_u + idx * 8
        for idx in range(8):
            pa_b[21 + idx] = base_i + idx * 4
        _launch_raw(fn_bwd, n_tiles, H, 1, 64, 1, 1, stream_ptr, pa_b)

        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = part_ab.data_ptr()
        u64[1].value = part_wdt.data_ptr()
        u64[2].value = part_dsc.data_ptr()
        u64[3].value = part_wn.data_ptr()
        u64[4].value = dc_head.data_ptr() if need_dc else 0
        u64[5].value = dab.data_ptr()
        u64[6].value = dwdt.data_ptr()
        u64[7].value = ddsc.data_ptr()
        u64[8].value = dwn.data_ptr()
        u64[9].value = dct.data_ptr() if need_dc else 0
        i32[0].value = n_tiles
        i32[1].value = D
        i32[2].value = H
        i32[3].value = BT
        i32[4].value = 1 if need_dc else 0
        for idx in range(10):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(5):
            pa[10 + idx] = sc.i32_addr[idx]
        max_n = max(D, H, BT if need_dc else 0)
        _launch_raw(fn_red, (max_n + 127) // 128, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            da_log,
            dbe_log if be_dt == dtype else dbe_log.to(dtype=be_dt),
            dbw_log if bw_dt == dtype else dbw_log.to(dtype=bw_dt),
            dab if ab_dt == torch.float32 else dab.to(dtype=ab_dt),
            dwdt if wdt_dt == torch.float32 else dwdt.to(dtype=wdt_dt),
            ddsc if dsc_dt == torch.float32 else ddsc.to(dtype=dsc_dt),
            dwn if wn_dt == torch.float32 else dwn.to(dtype=wn_dt),
            None, None,
            (dct if ct_dt == torch.float32 else dct.to(dtype=ct_dt)) if need_dc else None,
            None, None,
        )


def fused_kda_gate_prep(
    a_logits: torch.Tensor,
    be_logits: torch.Tensor,
    bw_logits: torch.Tensor,
    a_bias: torch.Tensor,
    w_dt: torch.Tensor,
    dt_scale: torch.Tensor,
    w_n: torch.Tensor,
    dt_phys: torch.Tensor | None,
    dn_skip: torch.Tensor | None,
    c_t: torch.Tensor | None,
    n_head: int,
    head_dim: int,
    *,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 KDA+ logsigmoid/beta_e/beta_w/c_t/dt_phys/dn_skip/clamp 门控准备（v0.3.0 兼容）。"""
    if (
        (not force_eager)
        and a_logits.is_cuda
        and a_logits.dtype in (torch.bfloat16, torch.float32)
        and (dt_phys is None or dt_phys.is_cuda)
        and (dn_skip is None or (dn_skip.is_cuda and dn_skip.dtype in (torch.float32, torch.bfloat16, torch.int64)))
        and (c_t is None or c_t.is_cuda)
    ):
        return _FusedKDAGatePrepNVRTC.apply(
            a_logits, be_logits, bw_logits, a_bias, w_dt, dt_scale, w_n,
            dt_phys, dn_skip, c_t, int(n_head), int(head_dim),
        )
    return _kda_gate_prep_eager(
        a_logits, be_logits, bw_logits, a_bias, w_dt, dt_scale, w_n,
        dt_phys, dn_skip, c_t, int(n_head), int(head_dim),
    )


def _kda_gate_prep_v4_eager(
    a_logits: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    a_bias: torch.Tensor,
    w_dt: torch.Tensor,
    dt_scale: torch.Tensor,
    w_n: torch.Tensor,
    dt_phys: torch.Tensor | None,
    dn_skip: torch.Tensor | None,
    c_t: torch.Tensor | None,
    n_head: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """正版 Kimi Linear KDA 门控准备（v0.4.0）：
      1) `-exp(clamp(a_log, -6, 6)) * softplus(a_logits + a_bias)`（无跨度天花板、尺度不变梯度）；
      2) `dn_extra = (dn_skip - 1).clamp_min(0)`（连续词严格零额外衰减，仅跳步间隙扣衰减）；
      3) `c_t` 统一门控内容衰减与时间/跳步衰减（`c_t == 0` 幽灵探针严格不碰状态 `S`）；
      4) 耦合 `beta = c_t * sigmoid(beta_logits) ∈ (0, 1)`（严格保持 Delta-Rule 不动点）。
    """
    B, T, _ = a_logits.shape
    H, dh = n_head, head_dim
    A = torch.exp(a_log.float().clamp(-6.0, 6.0)).view(1, 1, H, 1)
    la_data = -A * F.softplus(a_logits.float().view(B, T, H, dh) + a_bias.float().view(1, 1, H, dh))
    beta_raw = torch.sigmoid(beta_logits.float())
    dt_dec = (F.softplus(w_dt.float()) * torch.exp(dt_scale.float().clamp(-4.0, 4.0))).view(1, 1, H, 1)
    dn_dec = F.softplus(w_n.float()).view(1, 1, H, 1)
    dt_t = (
        torch.zeros((B, T, 1, 1), dtype=torch.float32, device=a_logits.device)
        if dt_phys is None
        else dt_phys.float().clamp_min(0.0).view(B, T, 1, 1)
    )
    dn_extra = (
        torch.zeros((B, T, 1, 1), dtype=torch.float32, device=a_logits.device)
        if dn_skip is None
        else (dn_skip.float() - 1.0).clamp_min(0.0).view(B, T, 1, 1)
    )
    la_unit = la_data - dt_dec * dt_t - dn_dec * dn_extra
    if c_t is not None:
        c4 = c_t.float().view(B, T, 1, 1)
        c3 = c_t.float().view(B, T, 1)
        log_alpha = torch.where(c4 >= 0.0, c4 * la_unit, torch.zeros_like(la_unit))
        beta = c3 * beta_raw
    else:
        log_alpha = la_unit
        beta = beta_raw
    return log_alpha, beta


class _FusedKDAGatePrepV4NVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a_logits: torch.Tensor,
        beta_logits: torch.Tensor,
        a_log: torch.Tensor,
        a_bias: torch.Tensor,
        w_dt: torch.Tensor,
        dt_scale: torch.Tensor,
        w_n: torch.Tensor,
        dt_phys: torch.Tensor | None,
        dn_skip: torch.Tensor | None,
        c_t: torch.Tensor | None,
        n_head: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = a_logits.shape
        BT = B * T
        H, dh = n_head, head_dim
        dtype = a_logits.dtype
        dev = a_logits.device
        a_c = a_logits.contiguous()
        b_c = beta_logits.contiguous() if beta_logits.dtype == dtype else beta_logits.to(dtype=dtype).contiguous()
        al_c = a_log.float().contiguous()
        ab_c = a_bias.float().contiguous()
        wdt_c = w_dt.float().contiguous()
        dsc_c = dt_scale.float().contiguous()
        wn_c = w_n.float().contiguous()
        has_dt = dt_phys is not None
        has_dn = dn_skip is not None
        has_c = c_t is not None
        dt_c = dt_phys.float().contiguous() if has_dt else torch.empty(0, dtype=torch.float32, device=dev)
        if has_dn:
            if dn_skip.dtype == torch.int64:
                dn_c = dn_skip.contiguous()
                dn_i64 = True
            else:
                dn_c = dn_skip.float().contiguous()
                dn_i64 = False
        else:
            dn_c = torch.empty(0, dtype=torch.float32, device=dev)
            dn_i64 = False
        c_c = c_t.float().contiguous() if has_c else torch.empty(0, dtype=torch.float32, device=dev)

        la_out = torch.empty((B, T, H, dh), dtype=torch.float32, device=dev)
        beta_out = torch.empty((B, T, H), dtype=torch.float32, device=dev)
        if BT > 0:
            mod = _get_kda_gate_prep_v4_module(dtype, dev)
            fn = mod["funcs"]["kda_gate_prep_v4_fwd_kernel"]
            grid_x = min(BT, 256)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = a_c.data_ptr()
            u64[1].value = b_c.data_ptr()
            u64[2].value = al_c.data_ptr()
            u64[3].value = ab_c.data_ptr()
            u64[4].value = wdt_c.data_ptr()
            u64[5].value = dsc_c.data_ptr()
            u64[6].value = wn_c.data_ptr()
            u64[7].value = dt_c.data_ptr() if has_dt else 0
            u64[8].value = dn_c.data_ptr() if has_dn else 0
            u64[9].value = c_c.data_ptr() if has_c else 0
            u64[10].value = la_out.data_ptr()
            u64[11].value = beta_out.data_ptr()
            i32[0].value = BT
            i32[1].value = H
            i32[2].value = dh
            i32[3].value = 1 if has_dt else 0
            i32[4].value = 1 if has_dn else 0
            i32[5].value = 1 if dn_i64 else 0
            i32[6].value = 1 if has_c else 0
            for idx in range(12):
                pa[idx] = sc.u64_addr[idx]
            for idx in range(7):
                pa[12 + idx] = sc.i32_addr[idx]
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            _launch_raw(fn, grid_x, H, 1, 64, 1, 1, stream_ptr, pa)
        ctx.save_for_backward(a_c, b_c, al_c, ab_c, wdt_c, dsc_c, wn_c, dt_c, dn_c, c_c)
        ctx.meta = (
            B, T, H, dh, has_dt, has_dn, dn_i64, has_c,
            beta_logits.dtype, a_log.dtype, a_bias.dtype, w_dt.dtype, dt_scale.dtype, w_n.dtype,
            (c_t.dtype if has_c else torch.float32),
        )
        return la_out, beta_out

    @staticmethod
    def backward(ctx, d_la: torch.Tensor, d_beta: torch.Tensor):
        a_c, b_c, al_c, ab_c, wdt_c, dsc_c, wn_c, dt_c, dn_c, c_c = ctx.saved_tensors
        (
            B, T, H, dh, has_dt, has_dn, dn_i64, has_c,
            b_dt, al_dt, ab_dt, wdt_dt, dsc_dt, wn_dt, ct_dt,
        ) = ctx.meta
        BT = B * T
        D = H * dh
        dtype = a_c.dtype
        dev = a_c.device
        need_dc = bool(has_c and ctx.needs_input_grad[9])
        if BT == 0:
            return (
                torch.zeros_like(a_c),
                torch.zeros((B, T, H), dtype=b_dt, device=dev),
                torch.zeros((H,), dtype=al_dt, device=dev),
                torch.zeros((D,), dtype=ab_dt, device=dev),
                torch.zeros((H,), dtype=wdt_dt, device=dev),
                torch.zeros((H,), dtype=dsc_dt, device=dev),
                torch.zeros((H,), dtype=wn_dt, device=dev),
                None, None,
                torch.zeros((B, T), dtype=ct_dt, device=dev) if need_dc else None,
                None, None,
            )
        dla_c = d_la.float().contiguous()
        db_c = d_beta.float().contiguous()
        da_log_out = torch.empty_like(a_c)
        db_log_out = torch.empty_like(b_c)

        n_tiles = min(BT, 32)
        part_al = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        part_ab = torch.zeros((n_tiles, D), dtype=torch.float32, device=dev) if dh > 128 else torch.empty((n_tiles, D), dtype=torch.float32, device=dev)
        part_wdt = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        part_dsc = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        part_wn = torch.empty((n_tiles, H), dtype=torch.float32, device=dev)
        dc_head = torch.empty((BT, H), dtype=torch.float32, device=dev) if need_dc else torch.empty(0, dtype=torch.float32, device=dev)

        dal = torch.empty((H,), dtype=torch.float32, device=dev)
        dab = torch.empty((D,), dtype=torch.float32, device=dev)
        dwdt = torch.empty((H,), dtype=torch.float32, device=dev)
        ddsc = torch.empty((H,), dtype=torch.float32, device=dev)
        dwn = torch.empty((H,), dtype=torch.float32, device=dev)
        dct = torch.empty((B, T), dtype=torch.float32, device=dev) if need_dc else torch.empty(0, dtype=torch.float32, device=dev)

        mod = _get_kda_gate_prep_v4_module(dtype, dev)
        fn_bwd = mod["funcs"]["kda_gate_prep_v4_bwd_kernel"]
        fn_red = mod["funcs"]["kda_gate_prep_v4_reduce_kernel"]
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        c_u64 = (ctypes.c_uint64 * 20)(
            a_c.data_ptr(), b_c.data_ptr(),
            al_c.data_ptr(), ab_c.data_ptr(), wdt_c.data_ptr(), dsc_c.data_ptr(), wn_c.data_ptr(),
            dt_c.data_ptr() if has_dt else 0,
            dn_c.data_ptr() if has_dn else 0,
            c_c.data_ptr() if has_c else 0,
            dla_c.data_ptr(), db_c.data_ptr(),
            da_log_out.data_ptr(), db_log_out.data_ptr(),
            part_al.data_ptr(), part_ab.data_ptr(), part_wdt.data_ptr(), part_dsc.data_ptr(), part_wn.data_ptr(),
            dc_head.data_ptr() if need_dc else 0,
        )
        c_i32 = (ctypes.c_int32 * 8)(
            BT, H, dh,
            1 if has_dt else 0,
            1 if has_dn else 0,
            1 if dn_i64 else 0,
            1 if has_c else 0,
            1 if need_dc else 0,
        )
        pa_b = (ctypes.c_void_p * 28)()
        base_u = ctypes.addressof(c_u64)
        base_i = ctypes.addressof(c_i32)
        for idx in range(20):
            pa_b[idx] = base_u + idx * 8
        for idx in range(8):
            pa_b[20 + idx] = base_i + idx * 4
        _launch_raw(fn_bwd, n_tiles, H, 1, 64, 1, 1, stream_ptr, pa_b)

        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = part_al.data_ptr()
        u64[1].value = part_ab.data_ptr()
        u64[2].value = part_wdt.data_ptr()
        u64[3].value = part_dsc.data_ptr()
        u64[4].value = part_wn.data_ptr()
        u64[5].value = dc_head.data_ptr() if need_dc else 0
        u64[6].value = dal.data_ptr()
        u64[7].value = dab.data_ptr()
        u64[8].value = dwdt.data_ptr()
        u64[9].value = ddsc.data_ptr()
        u64[10].value = dwn.data_ptr()
        u64[11].value = dct.data_ptr() if need_dc else 0
        i32[0].value = n_tiles
        i32[1].value = D
        i32[2].value = H
        i32[3].value = BT
        i32[4].value = 1 if need_dc else 0
        for idx in range(12):
            pa[idx] = sc.u64_addr[idx]
        for idx in range(5):
            pa[12 + idx] = sc.i32_addr[idx]
        max_n = max(D, H, BT if need_dc else 0)
        _launch_raw(fn_red, (max_n + 127) // 128, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            da_log_out,
            db_log_out if b_dt == dtype else db_log_out.to(dtype=b_dt),
            dal if al_dt == torch.float32 else dal.to(dtype=al_dt),
            dab if ab_dt == torch.float32 else dab.to(dtype=ab_dt),
            dwdt if wdt_dt == torch.float32 else dwdt.to(dtype=wdt_dt),
            ddsc if dsc_dt == torch.float32 else ddsc.to(dtype=dsc_dt),
            dwn if wn_dt == torch.float32 else dwn.to(dtype=wn_dt),
            None, None,
            (dct if ct_dt == torch.float32 else dct.to(dtype=ct_dt)) if need_dc else None,
            None, None,
        )


def fused_kda_gate_prep_v4(
    a_logits: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    a_bias: torch.Tensor,
    w_dt: torch.Tensor,
    dt_scale: torch.Tensor,
    w_n: torch.Tensor,
    dt_phys: torch.Tensor | None,
    dn_skip: torch.Tensor | None,
    c_t: torch.Tensor | None,
    n_head: int,
    head_dim: int,
    *,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合正版 Kimi Linear KDA v4 门控准备（-exp(a_log)*softplus + dn_extra=dn-1 + c_t 全门控 + 耦合 beta）。"""
    if (
        (not force_eager)
        and a_logits.is_cuda
        and a_logits.dtype in (torch.bfloat16, torch.float32)
        and (dt_phys is None or dt_phys.is_cuda)
        and (dn_skip is None or (dn_skip.is_cuda and dn_skip.dtype in (torch.float32, torch.bfloat16, torch.int64)))
        and (c_t is None or c_t.is_cuda)
    ):
        return _FusedKDAGatePrepV4NVRTC.apply(
            a_logits, beta_logits, a_log, a_bias, w_dt, dt_scale, w_n,
            dt_phys, dn_skip, c_t, int(n_head), int(head_dim),
        )
    return _kda_gate_prep_v4_eager(
        a_logits, beta_logits, a_log, a_bias, w_dt, dt_scale, w_n,
        dt_phys, dn_skip, c_t, int(n_head), int(head_dim),
    )


class _FusedHeadAnchorRMSNormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        gate_logits: torch.Tensor | None,
        eps: float,
        init_scale: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        H, dh = orig_shape[-2], orig_shape[-1]
        N_rows = x.numel() // (H * dh)
        dtype = x.dtype
        dev = x.device
        x_c = x.contiguous()
        w_c = weight.float().contiguous()
        has_g = gate_logits is not None
        g_c = (
            (gate_logits.contiguous() if gate_logits.dtype == dtype else gate_logits.to(dtype=dtype).contiguous())
            if has_g
            else torch.empty(0, dtype=dtype, device=dev)
        )
        out = torch.empty_like(x_c)
        if N_rows > 0:
            mod = _get_head_norm_res_module(dtype, dev)
            fn = mod["funcs"]["head_anchor_rmsnorm_fwd_kernel"]
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = x_c.data_ptr()
            u64[1].value = w_c.data_ptr()
            u64[2].value = g_c.data_ptr() if has_g else 0
            u64[3].value = out.data_ptr()
            i32[0].value = N_rows
            i32[1].value = H
            i32[2].value = dh
            f32[0].value = float(eps)
            f32[1].value = float(init_scale)
            i32[3].value = 1 if has_g else 0
            for idx in range(4):
                pa[idx] = sc.u64_addr[idx]
            pa[4], pa[5], pa[6] = sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2]
            pa[7], pa[8], pa[9] = sc.f32_addr[0], sc.f32_addr[1], sc.i32_addr[3]
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            _launch_raw(fn, (N_rows + 3) // 4, H, 1, 128, 1, 1, stream_ptr, pa)
        ctx.save_for_backward(x_c, w_c, g_c)
        ctx.meta = (N_rows, H, dh, float(eps), float(init_scale), has_g, weight.dtype, (gate_logits.dtype if has_g else dtype), orig_shape)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c, g_c = ctx.saved_tensors
        N_rows, H, dh, eps, init_scale, has_g, w_dt, g_dt, orig_shape = ctx.meta
        D = H * dh
        dtype = x_c.dtype
        dev = x_c.device
        need_dx = ctx.needs_input_grad[0]
        need_dg = bool(has_g and ctx.needs_input_grad[2])
        if N_rows == 0:
            return (
                torch.zeros_like(x_c) if need_dx else None,
                torch.zeros((D,), dtype=w_dt, device=dev),
                torch.zeros_like(g_c, dtype=g_dt) if need_dg else None,
                None, None,
            )
        dy_c = dy.contiguous() if dy.dtype == dtype else dy.to(dtype=dtype).contiguous()
        dx = torch.empty_like(x_c) if need_dx else torch.empty(0, dtype=dtype, device=dev)
        dg = torch.empty_like(g_c) if need_dg else torch.empty(0, dtype=dtype, device=dev)
        n_blocks = min((N_rows + 3) // 4, 64)
        dw_part = torch.empty((n_blocks, H, dh), dtype=torch.float32, device=dev)
        dw = torch.empty((D,), dtype=torch.float32, device=dev)

        mod = _get_head_norm_res_module(dtype, dev)
        fn_bwd = mod["funcs"]["head_anchor_rmsnorm_bwd_kernel"]
        fn_red = mod["funcs"]["head_anchor_rmsnorm_dw_reduce_kernel"]
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = x_c.data_ptr()
        u64[1].value = w_c.data_ptr()
        u64[2].value = g_c.data_ptr() if has_g else 0
        u64[3].value = dy_c.data_ptr()
        u64[4].value = dx.data_ptr() if need_dx else 0
        u64[5].value = dg.data_ptr() if need_dg else 0
        u64[6].value = dw_part.data_ptr()
        i32[0].value = N_rows
        i32[1].value = H
        i32[2].value = dh
        f32[0].value = eps
        f32[1].value = init_scale
        i32[3].value = 1 if has_g else 0
        i32[4].value = 1 if need_dx else 0
        i32[5].value = 1 if need_dg else 0
        for idx in range(7):
            pa[idx] = sc.u64_addr[idx]
        pa[7], pa[8], pa[9] = sc.i32_addr[0], sc.i32_addr[1], sc.i32_addr[2]
        pa[10], pa[11] = sc.f32_addr[0], sc.f32_addr[1]
        pa[12], pa[13], pa[14] = sc.i32_addr[3], sc.i32_addr[4], sc.i32_addr[5]
        _launch_raw(fn_bwd, n_blocks, H, 1, 128, 1, 1, stream_ptr, pa)

        u64[0].value = dw_part.data_ptr()
        u64[1].value = dw.data_ptr()
        i32[0].value = n_blocks
        i32[1].value = D
        pa[0], pa[1], pa[2], pa[3] = sc.u64_addr[0], sc.u64_addr[1], sc.i32_addr[0], sc.i32_addr[1]
        _launch_raw(fn_red, (D + 127) // 128, 1, 1, 128, 1, 1, stream_ptr, pa)

        return (
            dx if need_dx else None,
            dw if w_dt == torch.float32 else dw.to(dtype=w_dt),
            (dg if g_dt == dtype else dg.to(dtype=g_dt)) if need_dg else None,
            None, None,
        )


def fused_head_anchor_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    init_scale: float = 1.0,
    gate_logits: torch.Tensor | None = None,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合每头 AnchorRMSNorm 与可选 `* sigmoid(gate_logits)`（零中间缓冲）。"""
    H, dh = x.shape[-2], x.shape[-1]
    if (
        (not force_eager)
        and dh <= 128
        and x.is_cuda
        and weight.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and (gate_logits is None or gate_logits.is_cuda)
    ):
        return _FusedHeadAnchorRMSNormNVRTC.apply(x, weight, gate_logits, float(eps), float(init_scale))
    xf = x.float()
    rinv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    sc = (float(init_scale) + weight.float()).view(*([1] * (x.ndim - 2)), H, dh)
    y = xf * rinv * sc
    if gate_logits is not None:
        y = y * torch.sigmoid(gate_logits.float())
    return y.to(dtype=x.dtype)


class _FusedResidualAnchorRMSNormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        branch: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        init_scale: float,
    ) -> torch.Tensor:
        N = branch.numel() // 512
        dtype = branch.dtype
        dev = branch.device
        res_c = residual.contiguous() if residual.dtype == dtype else residual.to(dtype=dtype).contiguous()
        br_c = branch.contiguous()
        w_c = weight.float().contiguous()
        out = torch.empty_like(br_c)
        if N > 0:
            mod = _get_head_norm_res_module(dtype, dev)
            fn = mod["funcs"]["residual_anchor_rmsnorm_fwd_d512_kernel"]
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = res_c.data_ptr()
            u64[1].value = br_c.data_ptr()
            u64[2].value = w_c.data_ptr()
            u64[3].value = out.data_ptr()
            i32[0].value = N
            f32[0].value = float(eps)
            f32[1].value = float(init_scale)
            for idx in range(4):
                pa[idx] = sc.u64_addr[idx]
            pa[4], pa[5], pa[6] = sc.i32_addr[0], sc.f32_addr[0], sc.f32_addr[1]
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            _launch_raw(fn, min(N, 256), 1, 1, 256, 1, 1, stream_ptr, pa)
        ctx.save_for_backward(br_c, w_c)
        ctx.meta = (N, float(eps), float(init_scale), weight.dtype, residual.dtype)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        br_c, w_c = ctx.saved_tensors
        N, eps, init_scale, w_dt, res_dt = ctx.meta
        dtype = br_c.dtype
        dev = br_c.device
        need_res = ctx.needs_input_grad[0]
        need_br = ctx.needs_input_grad[1]
        if N == 0:
            return (
                torch.zeros_like(br_c, dtype=res_dt) if need_res else None,
                torch.zeros_like(br_c) if need_br else None,
                torch.zeros((512,), dtype=w_dt, device=dev),
                None, None,
            )
        dy_c = dy.contiguous() if dy.dtype == dtype else dy.to(dtype=dtype).contiguous()
        dres = (dy if dy.dtype == res_dt else dy.to(dtype=res_dt)) if need_res else None
        dbr = torch.empty_like(br_c)
        n_blocks = min(N, 128)
        dw_part = torch.empty((n_blocks, 512), dtype=torch.float32, device=dev)
        dw = torch.empty((512,), dtype=torch.float32, device=dev)
        mod = _get_head_norm_res_module(dtype, dev)
        fn_bwd = mod["funcs"]["residual_anchor_rmsnorm_bwd_d512_kernel"]
        fn_red = mod["funcs"]["head_anchor_rmsnorm_dw_reduce_kernel"]
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = br_c.data_ptr()
        u64[1].value = w_c.data_ptr()
        u64[2].value = dy_c.data_ptr()
        u64[3].value = dbr.data_ptr()
        u64[4].value = dw_part.data_ptr()
        i32[0].value = N
        f32[0].value = eps
        f32[1].value = init_scale
        for idx in range(5):
            pa[idx] = sc.u64_addr[idx]
        pa[5], pa[6], pa[7] = sc.i32_addr[0], sc.f32_addr[0], sc.f32_addr[1]
        _launch_raw(fn_bwd, n_blocks, 1, 1, 256, 1, 1, stream_ptr, pa)

        u64[0].value = dw_part.data_ptr()
        u64[1].value = dw.data_ptr()
        i32[0].value = n_blocks
        i32[1].value = 512
        pa[0], pa[1], pa[2], pa[3] = sc.u64_addr[0], sc.u64_addr[1], sc.i32_addr[0], sc.i32_addr[1]
        _launch_raw(fn_red, 4, 1, 1, 128, 1, 1, stream_ptr, pa)
        return (
            dres,
            dbr if need_br else None,
            dw if w_dt == torch.float32 else dw.to(dtype=w_dt),
            None, None,
        )


def fused_residual_anchor_rmsnorm(
    residual: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    init_scale: float = 1.0,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 `residual + AnchorRMSNorm(branch, weight)`（消除残差 add 启动）。"""
    if (
        (not force_eager)
        and branch.shape[-1] == 512
        and residual.shape == branch.shape
        and branch.is_cuda
        and residual.is_cuda
        and weight.is_cuda
        and branch.dtype in (torch.bfloat16, torch.float32)
    ):
        return _FusedResidualAnchorRMSNormNVRTC.apply(residual, branch, weight, float(eps), float(init_scale))
    return residual + fused_anchor_rmsnorm(branch, weight, eps=eps, init_scale=init_scale)


__all__ = [
    "fused_cross_entropy_linear",
    "fused_causal_dwconv_k4_silu",
    "fused_anchor_rmsnorm",
    "fused_anchor_orth_decay_nvrtc",
    "fused_soft_floor_norm_nvrtc",
    "fused_infiloop_post_core_nvrtc",
    "fused_kda_qkv_dwconv_l2norm",
    "fused_kda_gate_prep",
    "fused_kda_gate_prep_v4",
    "fused_head_anchor_rmsnorm",
    "fused_residual_anchor_rmsnorm",
    "fused_interleaved_mrope_3d_nvrtc",
    "fused_l1_sliding_attn_nvrtc",
    "normuon_mom_pack_nvrtc",
    "normuon_rowvar_renorm_cwd_nvrtc",
    "get_fused_ops_kernel_info",
    "get_fused_ops_v2_kernel_info",
    "compile_all_kernels_offline",
]
