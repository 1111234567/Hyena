# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ DynPKM 全链路融合算子模块（Phase 2 Wave 1）。

针对 `src/loop_omni.py` `DynPKM` 的五大热点提供严格数学等价、零 DtoH 同步、
完全兼容 `torch.cuda.CUDAGraph` 与 `--resume`（零权重布局变化）的前/反向融合核：
1. `pkm_prep_input_nvrtc(h_flat, dh_flat, w_rg, b_rg, *, eps=1.1920929e-7)`
   - 单遍融合 `F.rms_norm(h.float())` + `r_in_bf16 = cat([h_norm, dh])` + FP32 `sigmoid(read_gate(r_in_f))`；
   - 支持 `dh_flat=None` 零拷贝零填（消除 Prelude `zeros_like` 与 8 MiB FP32 `r_in_f`）；
   - 返回 `(r_in_bf16 [N, 2*D], g_f32 [N, 1])`，`r_in_bf16[:, :D]` 零拷贝直供 `v_gate`。
2. `pkm_center_l2norm_nvrtc(q_bf16, q_mean, *, step_q_sum=None, step_q_cnt=None, record_stats=False, eps=1e-6)`
   - 单遍融合 `q.float() - q_mean` + 精确 `F.normalize` (`clamp_min(eps)`) + 转置输出
     `q1, q2: [H, N, key_dim]`（直供 `torch.bmm`）+ 可选块级归约 `_step_q_sum/_step_q_cnt`；
   - 反向仅依赖已输出的 `q1, q2` 与 32 KiB `inv_nrm`，免存 `q_c`。
3. `pkm_route_2level_nvrtc(s1_raw, s2_raw, log_scale, bias1, bias2, slot_bias, *, ...)`
   - 单核融合 `clamp/exp(log_scale)` + `sigmoid` + `bias1/2` + 寄存器 Warp Top-4 (`K=128`) +
     16 对 Soft-AND 配对 + `slot_bias` + 寄存器 Warp Top-4 + `attn_w` 归一 + SMEM 局部直方图统计；
   - 反向利用每 token 仅 `topk=8` 稀疏非零，单核直接回传 `d_s1_raw / d_s2_raw / d_log_scale`，
     消除 16 MiB `a1/a2` 保存激活与 32+ 路由小核。
4. `pkm_gather_swiglu_nvrtc(values_w, top_idx, attn_w, v_gate_out)`
   - 零 `[N, 8, 384]` 大张量物化：96 线程（3 warps）`float4` 合并读 L2 常驻 `values_w`（24 MiB）
     完成加权求和并直接融合 `silu(v_gate_out) * mem_raw`；
   - 反向严格拆分 B1（读 `values_w` 24 MiB L2 常驻，单遍输出 `d_v_gate + d_mem_raw + d_attn_w`）
     与 B2（`d_values` 24 MiB L2 常驻 `atomicAdd`），杜绝 RTX 4060 Ti 32 MiB L2 抖动。
5. `pkm_outnorm_gate_res_nvrtc(v_out_y, out_norm_w, h_flat, g_f32, *, init_scale=1.0, eps=1e-6)`
   - 单遍融合 `AnchorRMSNorm` + FP32 门控残差 `(h + g * normed) -> bf16`，反向向量化 0 循环内屏障。

工程红线：
- 零第三方依赖（仅标准库 `ctypes` 加载 `nvrtc64_*.dll` 与 `nvcuda.dll`）；
- 所有二进制缓冲接口（`nvrtcGetCUBIN` / `nvrtcGetPTX` / `cuModuleLoadData`）严格声明为 `ctypes.c_void_p`；
- 宏体内 0 `#pragma unroll`、`#if` 条件变量严格隔离、全部热点核 0B local spill；
- 非 CUDA 或非常规维度自动无缝回退至数学等价纯 PyTorch 实现。
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# CUDA Driver API / NVRTC ctypes 封装（零外依、二进制指针严守 c_void_p）
# ---------------------------------------------------------------------------

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_LOG_12 = math.log(12.0)
_RMSNORM_DEFAULT_EPS = float(torch.finfo(torch.float32).eps)  # 1.1920928955078125e-07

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
_MODULE_CACHE: dict[tuple[str, int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "i64", "f32", "ptrs_arr", "u64_addr", "i32_addr", "i64_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(20)]
        self.i32 = [ctypes.c_int32(0) for _ in range(12)]
        self.i64 = [ctypes.c_int64(0) for _ in range(2)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(6)]
        self.ptrs_arr = (ctypes.c_void_p * 32)()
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


def _load_nvrtc_only():
    """纯 CPU 加载 NVRTC 动态库（绝不调用 cuInit 或 torch.cuda.*，可供离线编译门禁复用）。"""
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
        return nvrtc


def _init_cuda_and_nvrtc() -> None:
    """惰性加载 NVRTC 与 CUDA Driver API，绑定精确 ctypes 签名。"""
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
        cnt = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = max(1, cnt)
    return cnt


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_source_offline(
    tag: str,
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    prefer_cubin: bool = True,
    use_cache: bool = True,
) -> tuple[bytes, str, bool, str]:
    """纯 CPU NVRTC 编译（绝不触碰 CUDA Driver/Context），返回 `(binary, kind, cache_hit, log)`。"""
    nvrtc = _load_nvrtc_only()
    disable_cache = (not use_cache) or (os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1")

    key_payload = (
        f"pkm|tag={tag}|nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"pkm_{tag}_{digest}.cubin"
    ptx_path = cdir / f"pkm_{tag}_{digest}.ptx"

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
        prog_name = f"pkm_{tag}.cu".encode("utf-8")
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


def _load_module(
    tag: str,
    source: str,
    func_names: list[str],
    dtype_code: int,
    sm_major: int,
    sm_minor: int,
) -> dict[str, Any]:
    key = (tag, dtype_code, sm_major, sm_minor)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached

    _init_cuda_and_nvrtc()
    flags = [f"-DUSE_BF16={dtype_code}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit, _ = _compile_source_offline(tag, source, sm_major, sm_minor, flags)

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
    if rc == 201:
        _TLS.ctx_bound = False
        _ensure_thread_ctx()
        rc = _CU_LAUNCH(fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_ptr, c_params, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


def pkm_nvrtc_available() -> bool:
    """检查当前环境是否支持 DynPKM NVRTC CUDA 融合核。"""
    if not torch.cuda.is_available():
        return False
    try:
        _find_nvrtc_dll()
        return True
    except RuntimeError:
        return False


# ---------------------------------------------------------------------------
# 零头文件 CUDA C++ 核函数源码
# ---------------------------------------------------------------------------

_COMMON_CUDA_HEADER = r"""
typedef unsigned long long uptr_t;

#if USE_BF16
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
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(f1), "f"(f0));
    return out;
#else
    unsigned int lo = (unsigned int)f32_to_bf16(f0);
    unsigned int hi = (unsigned int)f32_to_bf16(f1);
    return lo | (hi << 16);
#endif
}
#endif

static __device__ __forceinline__ float warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

static __device__ __forceinline__ float sigmoid_f32(float u) {
    if (u >= 0.0f) {
        return 1.0f / (1.0f + expf(-u));
    } else {
        const float e = expf(u);
        return e / (1.0f + e);
    }
}

static __device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val));
}

static __device__ __forceinline__ void red_add_u64(unsigned long long* addr, unsigned long long val) {
    asm volatile("red.global.add.u64 [%0], %1;" :: "l"(addr), "l"(val));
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

_PKM_CUDA_SOURCE = _COMMON_CUDA_HEADER + r"""
// ===========================================================================
// 公共小工具：确定性分块行归约（用于 dw_rg / db_rg / d_out_norm_w / d_log_scale）
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void pkm_reduce_rows_kernel(
    const float* __restrict__ part,
    float* __restrict__ out,
    int M,
    int K,
    const float* __restrict__ db_part,
    float* __restrict__ db_out,
    int has_db
) {
    const int k = blockIdx.x * 256 + threadIdx.x;
    if (k < K) {
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            acc += part[(long long)m * K + k];
        }
        out[k] = acc;
    }
    if (has_db && blockIdx.x == 0 && threadIdx.x == 0) {
        float bacc = 0.0f;
        for (int m = 0; m < M; ++m) {
            bacc += db_part[m];
        }
        db_out[0] = bacc;
    }
}

// ===========================================================================
// 1. pkm_prep_input: RMSNorm(h) + cat([h_norm, dh]) + FP32 sigmoid(read_gate)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_prep_fwd_d256_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ b_rg,
    scalar_t* __restrict__ r_in_out,
    scalar_t* __restrict__ h_norm_out,
    float* __restrict__ g_out,
    float* __restrict__ rstd_out,
    int N,
    float eps,
    int has_dh,
    int has_bias
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long h_base = (long long)row * 256;
    const long long r_base = (long long)row * 512;

    float x0, x1, x2, x3, x4, x5, x6, x7;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

#if USE_BF16
    const uint4 xv = reinterpret_cast<const uint4*>(h + h_base)[lane];
    x0 = __uint_as_float(xv.x << 16);
    x1 = __uint_as_float(xv.x & 0xFFFF0000u);
    x2 = __uint_as_float(xv.y << 16);
    x3 = __uint_as_float(xv.y & 0xFFFF0000u);
    x4 = __uint_as_float(xv.z << 16);
    x5 = __uint_as_float(xv.z & 0xFFFF0000u);
    x6 = __uint_as_float(xv.w << 16);
    x7 = __uint_as_float(xv.w & 0xFFFF0000u);

    uint4 dv = make_uint4(0u, 0u, 0u, 0u);
    if (has_dh) {
        dv = reinterpret_cast<const uint4*>(dh + h_base)[lane];
        d0 = __uint_as_float(dv.x << 16);
        d1 = __uint_as_float(dv.x & 0xFFFF0000u);
        d2 = __uint_as_float(dv.y << 16);
        d3 = __uint_as_float(dv.y & 0xFFFF0000u);
        d4 = __uint_as_float(dv.z << 16);
        d5 = __uint_as_float(dv.z & 0xFFFF0000u);
        d6 = __uint_as_float(dv.w << 16);
        d7 = __uint_as_float(dv.w & 0xFFFF0000u);
    }
#else
    const float4 xv0 = reinterpret_cast<const float4*>(h + h_base)[lane * 2];
    const float4 xv1 = reinterpret_cast<const float4*>(h + h_base)[lane * 2 + 1];
    x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
    x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;
    if (has_dh) {
        const float4 dv0 = reinterpret_cast<const float4*>(dh + h_base)[lane * 2];
        const float4 dv1 = reinterpret_cast<const float4*>(dh + h_base)[lane * 2 + 1];
        d0 = dv0.x; d1 = dv0.y; d2 = dv0.z; d3 = dv0.w;
        d4 = dv1.x; d5 = dv1.y; d6 = dv1.z; d7 = dv1.w;
    }
#endif

    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
             + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 256.0f) + eps);
    if (lane == 0) {
        rstd_out[row] = r;
    }

    const float h0 = x0 * r, h1 = x1 * r, h2 = x2 * r, h3 = x3 * r;
    const float h4 = x4 * r, h5 = x5 * r, h6 = x6 * r, h7 = x7 * r;

    const float4 w0v = reinterpret_cast<const float4*>(w_rg)[lane * 2];
    const float4 w1v = reinterpret_cast<const float4*>(w_rg)[lane * 2 + 1];
    float dot = h0 * w0v.x + h1 * w0v.y + h2 * w0v.z + h3 * w0v.w
              + h4 * w1v.x + h5 * w1v.y + h6 * w1v.z + h7 * w1v.w;
    if (has_dh) {
        const float4 wd0 = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2];
        const float4 wd1 = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2 + 1];
        dot += d0 * wd0.x + d1 * wd0.y + d2 * wd0.z + d3 * wd0.w
             + d4 * wd1.x + d5 * wd1.y + d6 * wd1.z + d7 * wd1.w;
    }
    dot = warp_sum_f32(dot);
    if (lane == 0) {
        const float bv = has_bias ? b_rg[0] : 0.0f;
        g_out[row] = sigmoid_f32(dot + bv);
    }

#if USE_BF16
    uint4 ov;
    ov.x = pack_bf16x2(h0, h1);
    ov.y = pack_bf16x2(h2, h3);
    ov.z = pack_bf16x2(h4, h5);
    ov.w = pack_bf16x2(h6, h7);
    reinterpret_cast<uint4*>(r_in_out + r_base)[lane] = ov;
    if (h_norm_out != nullptr) {
        reinterpret_cast<uint4*>(h_norm_out + h_base)[lane] = ov;
    }
    reinterpret_cast<uint4*>(r_in_out + r_base + 256)[lane] = dv;
#else
    const float4 ov0 = make_float4(h0, h1, h2, h3);
    const float4 ov1 = make_float4(h4, h5, h6, h7);
    reinterpret_cast<float4*>(r_in_out + r_base)[lane * 2] = ov0;
    reinterpret_cast<float4*>(r_in_out + r_base)[lane * 2 + 1] = ov1;
    if (h_norm_out != nullptr) {
        reinterpret_cast<float4*>(h_norm_out + h_base)[lane * 2] = ov0;
        reinterpret_cast<float4*>(h_norm_out + h_base)[lane * 2 + 1] = ov1;
    }
    reinterpret_cast<float4*>(r_in_out + r_base + 256)[lane * 2] = make_float4(d0, d1, d2, d3);
    reinterpret_cast<float4*>(r_in_out + r_base + 256)[lane * 2 + 1] = make_float4(d4, d5, d6, d7);
#endif
}

extern "C" __global__ __launch_bounds__(128) void pkm_prep_fwd_generic_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ b_rg,
    scalar_t* __restrict__ r_in_out,
    scalar_t* __restrict__ h_norm_out,
    float* __restrict__ g_out,
    float* __restrict__ rstd_out,
    int N,
    int D,
    float eps,
    int has_dh,
    int has_bias
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const scalar_t* h_row = h + (long long)row * D;
    const scalar_t* dh_row = has_dh ? (dh + (long long)row * D) : nullptr;
    scalar_t* r_row = r_in_out + (long long)row * (2 * D);
    scalar_t* hn_row = (h_norm_out != nullptr) ? (h_norm_out + (long long)row * D) : nullptr;

    float sq = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float xv = load_scalar(h_row + i);
        sq += xv * xv;
    }
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq / (float)D + eps);
    if (lane == 0) {
        rstd_out[row] = r;
    }

    float dot = 0.0f;
    for (int i = lane; i < D; i += 32) {
        const float hn = load_scalar(h_row + i) * r;
        const float dv = has_dh ? load_scalar(dh_row + i) : 0.0f;
        dot += hn * w_rg[i] + dv * w_rg[D + i];
        store_scalar(r_row + i, hn);
        if (hn_row != nullptr) {
            store_scalar(hn_row + i, hn);
        }
        store_scalar(r_row + D + i, dv);
    }
    dot = warp_sum_f32(dot);
    if (lane == 0) {
        const float bv = has_bias ? b_rg[0] : 0.0f;
        g_out[row] = sigmoid_f32(dot + bv);
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_prep_bwd_d256_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ rstd,
    const float* __restrict__ g_out,
    const scalar_t* __restrict__ d_r_in,
    const scalar_t* __restrict__ d_h_norm,
    const float* __restrict__ d_g,
    scalar_t* __restrict__ grad_h,
    scalar_t* __restrict__ grad_dh,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int N,
    int has_dh,
    int need_dh_grad,
    int need_dw,
    int need_db
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4 w0v = reinterpret_cast<const float4*>(w_rg)[lane * 2];
    const float4 w1v = reinterpret_cast<const float4*>(w_rg)[lane * 2 + 1];
    const float4 wd0 = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2];
    const float4 wd1 = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2 + 1];

    float dw1[8];
    float dw2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dw1[j] = 0.0f;
        dw2[j] = 0.0f;
    }
    float db_acc = 0.0f;

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride) {
        const long long h_base = (long long)row * 256;
        const long long r_base = (long long)row * 512;
        const float r = rstd[row];
        const float g = g_out[row];
        const float ds = d_g[row] * g * (1.0f - g);
        if (lane == 0 && need_db) {
            db_acc += ds;
        }

        float x0, x1, x2, x3, x4, x5, x6, x7;
        float dr0, dr1, dr2, dr3, dr4, dr5, dr6, dr7;
#if USE_BF16
        const uint4 xv = reinterpret_cast<const uint4*>(h + h_base)[lane];
        x0 = __uint_as_float(xv.x << 16); x1 = __uint_as_float(xv.x & 0xFFFF0000u);
        x2 = __uint_as_float(xv.y << 16); x3 = __uint_as_float(xv.y & 0xFFFF0000u);
        x4 = __uint_as_float(xv.z << 16); x5 = __uint_as_float(xv.z & 0xFFFF0000u);
        x6 = __uint_as_float(xv.w << 16); x7 = __uint_as_float(xv.w & 0xFFFF0000u);

        const uint4 drv = reinterpret_cast<const uint4*>(d_r_in + r_base)[lane];
        dr0 = __uint_as_float(drv.x << 16); dr1 = __uint_as_float(drv.x & 0xFFFF0000u);
        dr2 = __uint_as_float(drv.y << 16); dr3 = __uint_as_float(drv.y & 0xFFFF0000u);
        dr4 = __uint_as_float(drv.z << 16); dr5 = __uint_as_float(drv.z & 0xFFFF0000u);
        dr6 = __uint_as_float(drv.w << 16); dr7 = __uint_as_float(drv.w & 0xFFFF0000u);
        if (d_h_norm != nullptr) {
            const uint4 dnv = reinterpret_cast<const uint4*>(d_h_norm + h_base)[lane];
            dr0 += __uint_as_float(dnv.x << 16); dr1 += __uint_as_float(dnv.x & 0xFFFF0000u);
            dr2 += __uint_as_float(dnv.y << 16); dr3 += __uint_as_float(dnv.y & 0xFFFF0000u);
            dr4 += __uint_as_float(dnv.z << 16); dr5 += __uint_as_float(dnv.z & 0xFFFF0000u);
            dr6 += __uint_as_float(dnv.w << 16); dr7 += __uint_as_float(dnv.w & 0xFFFF0000u);
        }
#else
        const float4 xv0 = reinterpret_cast<const float4*>(h + h_base)[lane * 2];
        const float4 xv1 = reinterpret_cast<const float4*>(h + h_base)[lane * 2 + 1];
        x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
        x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;

        const float4 dr0v = reinterpret_cast<const float4*>(d_r_in + r_base)[lane * 2];
        const float4 dr1v = reinterpret_cast<const float4*>(d_r_in + r_base)[lane * 2 + 1];
        dr0 = dr0v.x; dr1 = dr0v.y; dr2 = dr0v.z; dr3 = dr0v.w;
        dr4 = dr1v.x; dr5 = dr1v.y; dr6 = dr1v.z; dr7 = dr1v.w;
        if (d_h_norm != nullptr) {
            const float4 dn0v = reinterpret_cast<const float4*>(d_h_norm + h_base)[lane * 2];
            const float4 dn1v = reinterpret_cast<const float4*>(d_h_norm + h_base)[lane * 2 + 1];
            dr0 += dn0v.x; dr1 += dn0v.y; dr2 += dn0v.z; dr3 += dn0v.w;
            dr4 += dn1v.x; dr5 += dn1v.y; dr6 += dn1v.z; dr7 += dn1v.w;
        }
#endif
        const float h0 = x0 * r, h1 = x1 * r, h2 = x2 * r, h3 = x3 * r;
        const float h4 = x4 * r, h5 = x5 * r, h6 = x6 * r, h7 = x7 * r;

        if (need_dw) {
            dw1[0] += ds * h0; dw1[1] += ds * h1; dw1[2] += ds * h2; dw1[3] += ds * h3;
            dw1[4] += ds * h4; dw1[5] += ds * h5; dw1[6] += ds * h6; dw1[7] += ds * h7;
        }

        const float u0 = dr0 + ds * w0v.x, u1 = dr1 + ds * w0v.y;
        const float u2 = dr2 + ds * w0v.z, u3 = dr3 + ds * w0v.w;
        const float u4 = dr4 + ds * w1v.x, u5 = dr5 + ds * w1v.y;
        const float u6 = dr6 + ds * w1v.z, u7 = dr7 + ds * w1v.w;

        float md = u0 * h0 + u1 * h1 + u2 * h2 + u3 * h3
                 + u4 * h4 + u5 * h5 + u6 * h6 + u7 * h7;
        md = warp_sum_f32(md) * (1.0f / 256.0f);

        const float gh0 = r * (u0 - h0 * md), gh1 = r * (u1 - h1 * md);
        const float gh2 = r * (u2 - h2 * md), gh3 = r * (u3 - h3 * md);
        const float gh4 = r * (u4 - h4 * md), gh5 = r * (u5 - h5 * md);
        const float gh6 = r * (u6 - h6 * md), gh7 = r * (u7 - h7 * md);

#if USE_BF16
        uint4 ghv;
        ghv.x = pack_bf16x2(gh0, gh1);
        ghv.y = pack_bf16x2(gh2, gh3);
        ghv.z = pack_bf16x2(gh4, gh5);
        ghv.w = pack_bf16x2(gh6, gh7);
        reinterpret_cast<uint4*>(grad_h + h_base)[lane] = ghv;
#else
        reinterpret_cast<float4*>(grad_h + h_base)[lane * 2] = make_float4(gh0, gh1, gh2, gh3);
        reinterpret_cast<float4*>(grad_h + h_base)[lane * 2 + 1] = make_float4(gh4, gh5, gh6, gh7);
#endif

        if (has_dh && (need_dw || need_dh_grad)) {
            if (need_dw) {
#if USE_BF16
                const uint4 dv = reinterpret_cast<const uint4*>(dh + h_base)[lane];
                dw2[0] += ds * __uint_as_float(dv.x << 16);
                dw2[1] += ds * __uint_as_float(dv.x & 0xFFFF0000u);
                dw2[2] += ds * __uint_as_float(dv.y << 16);
                dw2[3] += ds * __uint_as_float(dv.y & 0xFFFF0000u);
                dw2[4] += ds * __uint_as_float(dv.z << 16);
                dw2[5] += ds * __uint_as_float(dv.z & 0xFFFF0000u);
                dw2[6] += ds * __uint_as_float(dv.w << 16);
                dw2[7] += ds * __uint_as_float(dv.w & 0xFFFF0000u);
#else
                const float4 dv0 = reinterpret_cast<const float4*>(dh + h_base)[lane * 2];
                const float4 dv1 = reinterpret_cast<const float4*>(dh + h_base)[lane * 2 + 1];
                dw2[0] += ds * dv0.x; dw2[1] += ds * dv0.y; dw2[2] += ds * dv0.z; dw2[3] += ds * dv0.w;
                dw2[4] += ds * dv1.x; dw2[5] += ds * dv1.y; dw2[6] += ds * dv1.z; dw2[7] += ds * dv1.w;
#endif
            }
            if (need_dh_grad) {
                float dd0, dd1, dd2, dd3, dd4, dd5, dd6, dd7;
#if USE_BF16
                const uint4 ddv = reinterpret_cast<const uint4*>(d_r_in + r_base + 256)[lane];
                dd0 = __uint_as_float(ddv.x << 16) + ds * wd0.x;
                dd1 = __uint_as_float(ddv.x & 0xFFFF0000u) + ds * wd0.y;
                dd2 = __uint_as_float(ddv.y << 16) + ds * wd0.z;
                dd3 = __uint_as_float(ddv.y & 0xFFFF0000u) + ds * wd0.w;
                dd4 = __uint_as_float(ddv.z << 16) + ds * wd1.x;
                dd5 = __uint_as_float(ddv.z & 0xFFFF0000u) + ds * wd1.y;
                dd6 = __uint_as_float(ddv.w << 16) + ds * wd1.z;
                dd7 = __uint_as_float(ddv.w & 0xFFFF0000u) + ds * wd1.w;
                uint4 gdv;
                gdv.x = pack_bf16x2(dd0, dd1);
                gdv.y = pack_bf16x2(dd2, dd3);
                gdv.z = pack_bf16x2(dd4, dd5);
                gdv.w = pack_bf16x2(dd6, dd7);
                reinterpret_cast<uint4*>(grad_dh + h_base)[lane] = gdv;
#else
                const float4 dd0v = reinterpret_cast<const float4*>(d_r_in + r_base + 256)[lane * 2];
                const float4 dd1v = reinterpret_cast<const float4*>(d_r_in + r_base + 256)[lane * 2 + 1];
                dd0 = dd0v.x + ds * wd0.x; dd1 = dd0v.y + ds * wd0.y;
                dd2 = dd0v.z + ds * wd0.z; dd3 = dd0v.w + ds * wd0.w;
                dd4 = dd1v.x + ds * wd1.x; dd5 = dd1v.y + ds * wd1.y;
                dd6 = dd1v.z + ds * wd1.z; dd7 = dd1v.w + ds * wd1.w;
                reinterpret_cast<float4*>(grad_dh + h_base)[lane * 2] = make_float4(dd0, dd1, dd2, dd3);
                reinterpret_cast<float4*>(grad_dh + h_base)[lane * 2 + 1] = make_float4(dd4, dd5, dd6, dd7);
#endif
            }
        }
    }

    __shared__ float sh_red[4][32];
    if (need_dw) {
        float* dw_out = dw_part + (long long)blockIdx.x * 512;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh_red[warp][lane] = dw1[j];
            __syncthreads();
            if (warp == 0) {
                dw_out[lane * 8 + j] = sh_red[0][lane] + sh_red[1][lane] + sh_red[2][lane] + sh_red[3][lane];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh_red[warp][lane] = dw2[j];
            __syncthreads();
            if (warp == 0) {
                dw_out[256 + lane * 8 + j] = sh_red[0][lane] + sh_red[1][lane] + sh_red[2][lane] + sh_red[3][lane];
            }
            __syncthreads();
        }
    }
    if (need_db) {
        if (lane == 0) sh_red[warp][0] = db_acc;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            db_part[blockIdx.x] = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_prep_bwd_generic_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ rstd,
    const float* __restrict__ g_out,
    const scalar_t* __restrict__ d_r_in,
    const scalar_t* __restrict__ d_h_norm,
    const float* __restrict__ d_g,
    scalar_t* __restrict__ grad_h,
    scalar_t* __restrict__ grad_dh,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int N,
    int D,
    int has_dh,
    int need_dh_grad,
    int need_dw,
    int need_db
) {
    const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int n_warps_tot = gridDim.x * 4;
    const long long dw_base = (long long)wid * (2 * D);

    if (need_dw) {
        for (int i = lane; i < 2 * D; i += 32) {
            dw_part[dw_base + i] = 0.0f;
        }
    }

    // Pass 1: grad_h + dw1 + db (keeps dh / grad_dh completely out of live registers!)
    {
        float db_acc = 0.0f;
        for (int row = wid; row < N; row += n_warps_tot) {
            const long long row_d = (long long)row * D;
            const float r = rstd[row];
            const float g = g_out[row];
            const float ds = d_g[row] * g * (1.0f - g);
            if (lane == 0 && need_db) db_acc += ds;

            float md = 0.0f;
            for (int i = lane; i < D; i += 32) {
                const float hn = load_scalar(h + row_d + i) * r;
                float dr = load_scalar(d_r_in + row_d * 2 + i);
                if (d_h_norm != nullptr) dr += load_scalar(d_h_norm + row_d + i);
                md += (dr + ds * w_rg[i]) * hn;
                if (need_dw) dw_part[dw_base + i] += ds * hn;
            }
            md = warp_sum_f32(md) / (float)D;
            for (int i = lane; i < D; i += 32) {
                const float hn = load_scalar(h + row_d + i) * r;
                float dr = load_scalar(d_r_in + row_d * 2 + i);
                if (d_h_norm != nullptr) dr += load_scalar(d_h_norm + row_d + i);
                store_scalar(grad_h + row_d + i, r * (dr + ds * w_rg[i] - hn * md));
            }
        }
        if (need_db && lane == 0) {
            db_part[wid] = db_acc;
        }
    }

    // Pass 2: dw2 (isolated register live range)
    if (has_dh && need_dw) {
        for (int row = wid; row < N; row += n_warps_tot) {
            const long long row_d = (long long)row * D;
            const float g = g_out[row];
            const float ds = d_g[row] * g * (1.0f - g);
            for (int i = lane; i < D; i += 32) {
                dw_part[dw_base + D + i] += ds * load_scalar(dh + row_d + i);
            }
        }
    }

    // Pass 3: grad_dh (isolated register live range)
    if (has_dh && need_dh_grad) {
        for (int row = wid; row < N; row += n_warps_tot) {
            const long long row_d = (long long)row * D;
            const float g = g_out[row];
            const float ds = d_g[row] * g * (1.0f - g);
            for (int i = lane; i < D; i += 32) {
                store_scalar(grad_dh + row_d + i, load_scalar(d_r_in + row_d * 2 + D + i) + ds * w_rg[D + i]);
            }
        }
    }
}

// ===========================================================================
// 1b. pkm_prep_input D == 512 快路径 (v0.3.0: 0B local spill, 16B 向量化)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_prep_fwd_d512_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ b_rg,
    scalar_t* __restrict__ r_in_out,
    scalar_t* __restrict__ h_norm_out,
    float* __restrict__ g_out,
    float* __restrict__ rstd_out,
    int N,
    float eps,
    int has_dh,
    int has_bias
) {
    // 4 warps/block, 1 warp/row, 32 lanes × 16 elems = 512 (0 SMEM, 0 __syncthreads())
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long h_base = (long long)row * 512;
    const long long r_base = (long long)row * 1024;

    float x0, x1, x2, x3, x4, x5, x6, x7;
    float x8, x9, x10, x11, x12, x13, x14, x15;
#if USE_BF16
    const uint4 xv0 = reinterpret_cast<const uint4*>(h + h_base)[lane];
    const uint4 xv1 = reinterpret_cast<const uint4*>(h + h_base + 256)[lane];
    x0 = __uint_as_float(xv0.x << 16); x1 = __uint_as_float(xv0.x & 0xFFFF0000u);
    x2 = __uint_as_float(xv0.y << 16); x3 = __uint_as_float(xv0.y & 0xFFFF0000u);
    x4 = __uint_as_float(xv0.z << 16); x5 = __uint_as_float(xv0.z & 0xFFFF0000u);
    x6 = __uint_as_float(xv0.w << 16); x7 = __uint_as_float(xv0.w & 0xFFFF0000u);
    x8 = __uint_as_float(xv1.x << 16); x9 = __uint_as_float(xv1.x & 0xFFFF0000u);
    x10 = __uint_as_float(xv1.y << 16); x11 = __uint_as_float(xv1.y & 0xFFFF0000u);
    x12 = __uint_as_float(xv1.z << 16); x13 = __uint_as_float(xv1.z & 0xFFFF0000u);
    x14 = __uint_as_float(xv1.w << 16); x15 = __uint_as_float(xv1.w & 0xFFFF0000u);
#else
    const float4 xv0 = reinterpret_cast<const float4*>(h + h_base)[lane * 2];
    const float4 xv1 = reinterpret_cast<const float4*>(h + h_base)[lane * 2 + 1];
    const float4 xv2 = reinterpret_cast<const float4*>(h + h_base + 256)[lane * 2];
    const float4 xv3 = reinterpret_cast<const float4*>(h + h_base + 256)[lane * 2 + 1];
    x0 = xv0.x; x1 = xv0.y; x2 = xv0.z; x3 = xv0.w;
    x4 = xv1.x; x5 = xv1.y; x6 = xv1.z; x7 = xv1.w;
    x8 = xv2.x; x9 = xv2.y; x10 = xv2.z; x11 = xv2.w;
    x12 = xv3.x; x13 = xv3.y; x14 = xv3.z; x15 = xv3.w;
#endif

    float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
             + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7
             + x8 * x8 + x9 * x9 + x10 * x10 + x11 * x11
             + x12 * x12 + x13 * x13 + x14 * x14 + x15 * x15;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 512.0f) + eps);
    if (lane == 0) {
        rstd_out[row] = r;
    }

    float dot = 0.0f;
    {
        const float h0 = x0 * r, h1 = x1 * r, h2 = x2 * r, h3 = x3 * r;
        const float h4 = x4 * r, h5 = x5 * r, h6 = x6 * r, h7 = x7 * r;
        const float4 w0v = reinterpret_cast<const float4*>(w_rg)[lane * 2];
        const float4 w1v = reinterpret_cast<const float4*>(w_rg)[lane * 2 + 1];
        dot += h0 * w0v.x + h1 * w0v.y + h2 * w0v.z + h3 * w0v.w
             + h4 * w1v.x + h5 * w1v.y + h6 * w1v.z + h7 * w1v.w;
#if USE_BF16
        uint4 ov;
        ov.x = pack_bf16x2(h0, h1);
        ov.y = pack_bf16x2(h2, h3);
        ov.z = pack_bf16x2(h4, h5);
        ov.w = pack_bf16x2(h6, h7);
        reinterpret_cast<uint4*>(r_in_out + r_base)[lane] = ov;
        if (h_norm_out != nullptr) {
            reinterpret_cast<uint4*>(h_norm_out + h_base)[lane] = ov;
        }
#else
        const float4 ov0 = make_float4(h0, h1, h2, h3);
        const float4 ov1 = make_float4(h4, h5, h6, h7);
        reinterpret_cast<float4*>(r_in_out + r_base)[lane * 2] = ov0;
        reinterpret_cast<float4*>(r_in_out + r_base)[lane * 2 + 1] = ov1;
        if (h_norm_out != nullptr) {
            reinterpret_cast<float4*>(h_norm_out + h_base)[lane * 2] = ov0;
            reinterpret_cast<float4*>(h_norm_out + h_base)[lane * 2 + 1] = ov1;
        }
#endif
    }
    {
        const float h8 = x8 * r, h9 = x9 * r, h10 = x10 * r, h11 = x11 * r;
        const float h12 = x12 * r, h13 = x13 * r, h14 = x14 * r, h15 = x15 * r;
        const float4 w2v = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2];
        const float4 w3v = reinterpret_cast<const float4*>(w_rg + 256)[lane * 2 + 1];
        dot += h8 * w2v.x + h9 * w2v.y + h10 * w2v.z + h11 * w2v.w
             + h12 * w3v.x + h13 * w3v.y + h14 * w3v.z + h15 * w3v.w;
#if USE_BF16
        uint4 ov;
        ov.x = pack_bf16x2(h8, h9);
        ov.y = pack_bf16x2(h10, h11);
        ov.z = pack_bf16x2(h12, h13);
        ov.w = pack_bf16x2(h14, h15);
        reinterpret_cast<uint4*>(r_in_out + r_base + 256)[lane] = ov;
        if (h_norm_out != nullptr) {
            reinterpret_cast<uint4*>(h_norm_out + h_base + 256)[lane] = ov;
        }
#else
        const float4 ov2 = make_float4(h8, h9, h10, h11);
        const float4 ov3 = make_float4(h12, h13, h14, h15);
        reinterpret_cast<float4*>(r_in_out + r_base + 256)[lane * 2] = ov2;
        reinterpret_cast<float4*>(r_in_out + r_base + 256)[lane * 2 + 1] = ov3;
        if (h_norm_out != nullptr) {
            reinterpret_cast<float4*>(h_norm_out + h_base + 256)[lane * 2] = ov2;
            reinterpret_cast<float4*>(h_norm_out + h_base + 256)[lane * 2 + 1] = ov3;
        }
#endif
    }

    if (has_dh) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int off = half * 256;
            const float4 wd0 = reinterpret_cast<const float4*>(w_rg + 512 + off)[lane * 2];
            const float4 wd1 = reinterpret_cast<const float4*>(w_rg + 512 + off)[lane * 2 + 1];
#if USE_BF16
            const uint4 dv = reinterpret_cast<const uint4*>(dh + h_base + off)[lane];
            dot += __uint_as_float(dv.x << 16) * wd0.x + __uint_as_float(dv.x & 0xFFFF0000u) * wd0.y
                 + __uint_as_float(dv.y << 16) * wd0.z + __uint_as_float(dv.y & 0xFFFF0000u) * wd0.w
                 + __uint_as_float(dv.z << 16) * wd1.x + __uint_as_float(dv.z & 0xFFFF0000u) * wd1.y
                 + __uint_as_float(dv.w << 16) * wd1.z + __uint_as_float(dv.w & 0xFFFF0000u) * wd1.w;
            reinterpret_cast<uint4*>(r_in_out + r_base + 512 + off)[lane] = dv;
#else
            const float4 dv0 = reinterpret_cast<const float4*>(dh + h_base + off)[lane * 2];
            const float4 dv1 = reinterpret_cast<const float4*>(dh + h_base + off)[lane * 2 + 1];
            dot += dv0.x * wd0.x + dv0.y * wd0.y + dv0.z * wd0.z + dv0.w * wd0.w
                 + dv1.x * wd1.x + dv1.y * wd1.y + dv1.z * wd1.z + dv1.w * wd1.w;
            reinterpret_cast<float4*>(r_in_out + r_base + 512 + off)[lane * 2] = dv0;
            reinterpret_cast<float4*>(r_in_out + r_base + 512 + off)[lane * 2 + 1] = dv1;
#endif
        }
    } else {
#if USE_BF16
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(r_in_out + r_base + 512)[lane] = z;
        reinterpret_cast<uint4*>(r_in_out + r_base + 768)[lane] = z;
#else
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(r_in_out + r_base + 512)[lane * 2] = z;
        reinterpret_cast<float4*>(r_in_out + r_base + 512)[lane * 2 + 1] = z;
        reinterpret_cast<float4*>(r_in_out + r_base + 768)[lane * 2] = z;
        reinterpret_cast<float4*>(r_in_out + r_base + 768)[lane * 2 + 1] = z;
#endif
    }

    dot = warp_sum_f32(dot);
    if (lane == 0) {
        const float bv = has_bias ? b_rg[0] : 0.0f;
        g_out[row] = sigmoid_f32(dot + bv);
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_prep_bwd_d512_kernel(
    const scalar_t* __restrict__ h,
    const scalar_t* __restrict__ dh,
    const float* __restrict__ w_rg,
    const float* __restrict__ rstd,
    const float* __restrict__ g_out,
    const scalar_t* __restrict__ d_r_in,
    const scalar_t* __restrict__ d_h_norm,
    const float* __restrict__ d_g,
    scalar_t* __restrict__ grad_h,
    scalar_t* __restrict__ grad_dh,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int N,
    int has_dh,
    int need_dh_grad,
    int need_dw,
    int need_db
) {
    // 4 warps/block = 128 threads/row, 4 elems/thread -> zero sh_dw, zero bar.sync, zero spill!
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 wv = __ldg(reinterpret_cast<const float4*>(w_rg) + tid);
    const float4 wdv = __ldg(reinterpret_cast<const float4*>(w_rg + 512) + tid);

    float dw1_0 = 0.0f, dw1_1 = 0.0f, dw1_2 = 0.0f, dw1_3 = 0.0f;
    float dw2_0 = 0.0f, dw2_1 = 0.0f, dw2_2 = 0.0f, dw2_3 = 0.0f;
    float db_acc = 0.0f;

    __shared__ float sh_md[2][4];

    int iter = 0;
    for (int row = blockIdx.x; row < N; row += gridDim.x, ++iter) {
        const long long h_base = (long long)row * 512;
        const long long r_base = (long long)row * 1024;
        const float r = __ldg(rstd + row);
        const float g = __ldg(g_out + row);
        const float ds = __ldg(d_g + row) * g * (1.0f - g);
        if (tid == 0 && need_db) {
            db_acc += ds;
        }

        float x0, x1, x2, x3;
        float dr0, dr1, dr2, dr3;
#if USE_BF16
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(h + h_base) + tid);
        x0 = __uint_as_float(xv.x << 16); x1 = __uint_as_float(xv.x & 0xFFFF0000u);
        x2 = __uint_as_float(xv.y << 16); x3 = __uint_as_float(xv.y & 0xFFFF0000u);
        const uint2 drv = __ldg(reinterpret_cast<const uint2*>(d_r_in + r_base) + tid);
        dr0 = __uint_as_float(drv.x << 16); dr1 = __uint_as_float(drv.x & 0xFFFF0000u);
        dr2 = __uint_as_float(drv.y << 16); dr3 = __uint_as_float(drv.y & 0xFFFF0000u);
        if (d_h_norm != nullptr) {
            const uint2 dnv = __ldg(reinterpret_cast<const uint2*>(d_h_norm + h_base) + tid);
            dr0 += __uint_as_float(dnv.x << 16); dr1 += __uint_as_float(dnv.x & 0xFFFF0000u);
            dr2 += __uint_as_float(dnv.y << 16); dr3 += __uint_as_float(dnv.y & 0xFFFF0000u);
        }
#else
        const float4 xv = __ldg(reinterpret_cast<const float4*>(h + h_base) + tid);
        x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        const float4 drv = __ldg(reinterpret_cast<const float4*>(d_r_in + r_base) + tid);
        dr0 = drv.x; dr1 = drv.y; dr2 = drv.z; dr3 = drv.w;
        if (d_h_norm != nullptr) {
            const float4 dnv = __ldg(reinterpret_cast<const float4*>(d_h_norm + h_base) + tid);
            dr0 += dnv.x; dr1 += dnv.y; dr2 += dnv.z; dr3 += dnv.w;
        }
#endif
        const float h0 = x0 * r, h1 = x1 * r, h2 = x2 * r, h3 = x3 * r;
        if (need_dw) {
            dw1_0 += ds * h0; dw1_1 += ds * h1; dw1_2 += ds * h2; dw1_3 += ds * h3;
        }

        const float u0 = dr0 + ds * wv.x, u1 = dr1 + ds * wv.y;
        const float u2 = dr2 + ds * wv.z, u3 = dr3 + ds * wv.w;
        float md_w = warp_sum_f32(u0 * h0 + u1 * h1 + u2 * h2 + u3 * h3);
        const int par = iter & 1;
        if (lane == 0) sh_md[par][warp] = md_w;
        __syncthreads();
        const float md = (sh_md[par][0] + sh_md[par][1] + sh_md[par][2] + sh_md[par][3]) * (1.0f / 512.0f);

        const float gh0 = r * (u0 - h0 * md), gh1 = r * (u1 - h1 * md);
        const float gh2 = r * (u2 - h2 * md), gh3 = r * (u3 - h3 * md);
#if USE_BF16
        uint2 ghv;
        ghv.x = pack_bf16x2(gh0, gh1);
        ghv.y = pack_bf16x2(gh2, gh3);
        reinterpret_cast<uint2*>(grad_h + h_base)[tid] = ghv;
#else
        reinterpret_cast<float4*>(grad_h + h_base)[tid] = make_float4(gh0, gh1, gh2, gh3);
#endif

        if (has_dh && (need_dw || need_dh_grad)) {
            if (need_dw) {
#if USE_BF16
                const uint2 dv = __ldg(reinterpret_cast<const uint2*>(dh + h_base) + tid);
                dw2_0 += ds * __uint_as_float(dv.x << 16);
                dw2_1 += ds * __uint_as_float(dv.x & 0xFFFF0000u);
                dw2_2 += ds * __uint_as_float(dv.y << 16);
                dw2_3 += ds * __uint_as_float(dv.y & 0xFFFF0000u);
#else
                const float4 dv = __ldg(reinterpret_cast<const float4*>(dh + h_base) + tid);
                dw2_0 += ds * dv.x; dw2_1 += ds * dv.y; dw2_2 += ds * dv.z; dw2_3 += ds * dv.w;
#endif
            }
            if (need_dh_grad) {
#if USE_BF16
                const uint2 ddv = __ldg(reinterpret_cast<const uint2*>(d_r_in + r_base + 512) + tid);
                uint2 gdv;
                gdv.x = pack_bf16x2(__uint_as_float(ddv.x << 16) + ds * wdv.x,
                                    __uint_as_float(ddv.x & 0xFFFF0000u) + ds * wdv.y);
                gdv.y = pack_bf16x2(__uint_as_float(ddv.y << 16) + ds * wdv.z,
                                    __uint_as_float(ddv.y & 0xFFFF0000u) + ds * wdv.w);
                reinterpret_cast<uint2*>(grad_dh + h_base)[tid] = gdv;
#else
                const float4 ddv = __ldg(reinterpret_cast<const float4*>(d_r_in + r_base + 512) + tid);
                reinterpret_cast<float4*>(grad_dh + h_base)[tid] = make_float4(
                    ddv.x + ds * wdv.x, ddv.y + ds * wdv.y, ddv.z + ds * wdv.z, ddv.w + ds * wdv.w);
#endif
            }
        }
    }

    if (need_dw) {
        float* dw_out = dw_part + (long long)blockIdx.x * 1024;
        reinterpret_cast<float4*>(dw_out)[tid] = make_float4(dw1_0, dw1_1, dw1_2, dw1_3);
        reinterpret_cast<float4*>(dw_out + 512)[tid] = make_float4(dw2_0, dw2_1, dw2_2, dw2_3);
    }
    if (need_db && tid == 0) {
        db_part[blockIdx.x] = db_acc;
    }
}

// ===========================================================================
// 2. pkm_center_l2norm: (q - q_mean) -> F.normalize(eps) + transpose [H,N,D]
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_center_l2norm_fwd_h2d64_kernel(
    const scalar_t* __restrict__ q_in,
    const float* __restrict__ q_mean,
    float* __restrict__ q1_out,
    float* __restrict__ q2_out,
    float* __restrict__ inv_nrm1,
    float* __restrict__ inv_nrm2,
    float* __restrict__ step_q_sum,
    float* __restrict__ step_q_cnt,
    int N,
    float eps,
    int record_stats
) {
    // 4 warps = (h=0,half=0), (h=0,half=1), (h=1,half=0), (h=1,half=1); 32 lanes × 2 elems = 64
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = warp >> 1;
    const int half = warp & 1;
    const int d0 = lane * 2;
    const int qm_off = warp * 64 + d0;
    const float m0 = q_mean[qm_off];
    const float m1 = q_mean[qm_off + 1];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float* q_dst_base = (half == 0 ? q1_out : q2_out) + (long long)h * N * 64;
    float* inv_dst = (half == 0 ? inv_nrm1 : inv_nrm2) + (long long)h * N;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const long long in_off = (long long)row * 256 + qm_off;
        const float raw0 = load_scalar(q_in + in_off);
        const float raw1 = load_scalar(q_in + in_off + 1);
        if (record_stats) {
            acc0 += raw0;
            acc1 += raw1;
        }
        const float c0 = raw0 - m0;
        const float c1 = raw1 - m1;
        const float sq = warp_sum_f32(c0 * c0 + c1 * c1);
        const float nrm = sqrtf(sq);
        const bool clamped = (nrm <= eps);
        const float inv = clamped ? (1.0f / eps) : (1.0f / nrm);
        reinterpret_cast<float2*>(q_dst_base + (long long)row * 64)[lane] = make_float2(c0 * inv, c1 * inv);
        if (lane == 0) {
            inv_dst[row] = clamped ? -inv : inv;
        }
    }

    if (record_stats && N > 0) {
        const float inv_n = 1.0f / (float)N;
        atomicAdd(step_q_sum + qm_off, acc0 * inv_n);
        atomicAdd(step_q_sum + qm_off + 1, acc1 * inv_n);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            atomicAdd(step_q_cnt, 1.0f);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_center_l2norm_bwd_h2d64_kernel(
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ inv_nrm1,
    const float* __restrict__ inv_nrm2,
    const float* __restrict__ dq1,
    const float* __restrict__ dq2,
    scalar_t* __restrict__ dq_out,
    int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = warp >> 1;
    const int half = warp & 1;
    const int row = blockIdx.x;
    if (row >= N) return;

    const long long q_off = ((long long)h * N + row) * 64;
    const float2 qv = reinterpret_cast<const float2*>((half == 0 ? q1 : q2) + q_off)[lane];
    const float2 dv = reinterpret_cast<const float2*>((half == 0 ? dq1 : dq2) + q_off)[lane];
    const float inv_signed = (half == 0 ? inv_nrm1 : inv_nrm2)[(long long)h * N + row];

    float g0, g1;
    if (inv_signed > 0.0f) {
        const float dot = warp_sum_f32(dv.x * qv.x + dv.y * qv.y);
        g0 = (dv.x - qv.x * dot) * inv_signed;
        g1 = (dv.y - qv.y * dot) * inv_signed;
    } else {
        const float inv = -inv_signed;
        g0 = dv.x * inv;
        g1 = dv.y * inv;
    }

    const long long out_off = (long long)row * 256 + warp * 64 + lane * 2;
    store_scalar(dq_out + out_off, g0);
    store_scalar(dq_out + out_off + 1, g1);
}

// ===========================================================================
// 3. pkm_route_2level: H=2, K=128, cand_m=4, topk=8 全融合寄存器两级路由 + SMEM 统计
// ===========================================================================
static __device__ __forceinline__ void warp_argmax_f32_i32(float& val, int& idx, int width) {
    for (int offset = width >> 1; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_route_2level_fwd_h2k128_kernel(
    const float* __restrict__ s1_raw,
    const float* __restrict__ s2_raw,
    const float* __restrict__ log_scale,
    const float* __restrict__ bias1,
    const float* __restrict__ bias2,
    const float* __restrict__ slot_bias,
    long long* __restrict__ top_idx_out,
    float* __restrict__ attn_w_out,
    float* __restrict__ u1_sel_out,
    float* __restrict__ u2_sel_out,
    float* __restrict__ s1_sel_out,
    float* __restrict__ s2_sel_out,
    float* __restrict__ sum_u_out,
    float* __restrict__ step_k1,
    float* __restrict__ step_k2,
    float* __restrict__ step_slot,
    long long* __restrict__ win_slot,
    int N,
    float eps,
    int record_stats
) {
    __shared__ unsigned int sh_k1[256];
    __shared__ unsigned int sh_k2[256];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (record_stats) {
        sh_k1[tid] = 0u;
        sh_k1[tid + 128] = 0u;
        sh_k2[tid] = 0u;
        sh_k2[tid + 128] = 0u;
        __syncthreads();
    }

    const float ls_val = log_scale[0];
    const float ls_clamped = fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f);
    const float scale = expf(ls_clamped);

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride) {
        int out_slot = 0;
        float out_tu = 0.0f;
        float out_u1 = 0.0f;
        float out_u2 = 0.0f;
        float out_s1 = 0.0f;
        float out_s2 = 0.0f;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long long row_off = ((long long)h * N + row) * 128;
            const float4 sv1 = reinterpret_cast<const float4*>(s1_raw + row_off)[lane];
            const float4 bv1 = reinterpret_cast<const float4*>(bias1 + h * 128)[lane];
            const float s1_0 = sv1.x, s1_1 = sv1.y, s1_2 = sv1.z, s1_3 = sv1.w;
            const float a1_0 = sigmoid_f32(s1_0 * scale);
            const float a1_1 = sigmoid_f32(s1_1 * scale);
            const float a1_2 = sigmoid_f32(s1_2 * scale);
            const float a1_3 = sigmoid_f32(s1_3 * scale);
            float sel1_0 = a1_0 + bv1.x;
            float sel1_1 = a1_1 + bv1.y;
            float sel1_2 = a1_2 + bv1.z;
            float sel1_3 = a1_3 + bv1.w;

            // 用 lanes 0..3 寄存 top-4，零局部数组下标索引 -> 0B local spill
            int hold_i1 = 0;
            float hold_u1 = 0.0f;
            float hold_s1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float best_v = sel1_0;
                int best_j = 0;
                if (sel1_1 > best_v) { best_v = sel1_1; best_j = 1; }
                if (sel1_2 > best_v) { best_v = sel1_2; best_j = 2; }
                if (sel1_3 > best_v) { best_v = sel1_3; best_j = 3; }
                float g_v = best_v;
                int g_k = lane * 4 + best_j;
                warp_argmax_f32_i32(g_v, g_k, 32);
                const int win_lane = g_k >> 2;
                const int win_j = g_k & 3;
                const float loc_u = (win_j == 0) ? a1_0 : ((win_j == 1) ? a1_1 : ((win_j == 2) ? a1_2 : a1_3));
                const float loc_s = (win_j == 0) ? s1_0 : ((win_j == 1) ? s1_1 : ((win_j == 2) ? s1_2 : s1_3));
                if (lane == win_lane) {
                    if (win_j == 0) sel1_0 = -3.402823466e+38f;
                    else if (win_j == 1) sel1_1 = -3.402823466e+38f;
                    else if (win_j == 2) sel1_2 = -3.402823466e+38f;
                    else sel1_3 = -3.402823466e+38f;
                }
                const float bcast_u = __shfl_sync(0xffffffffu, loc_u, win_lane);
                const float bcast_s = __shfl_sync(0xffffffffu, loc_s, win_lane);
                if (lane == p) {
                    hold_i1 = g_k;
                    hold_u1 = bcast_u;
                    hold_s1 = bcast_s;
                }
            }

            const float4 sv2 = reinterpret_cast<const float4*>(s2_raw + row_off)[lane];
            const float4 bv2 = reinterpret_cast<const float4*>(bias2 + h * 128)[lane];
            const float s2_0 = sv2.x, s2_1 = sv2.y, s2_2 = sv2.z, s2_3 = sv2.w;
            const float a2_0 = sigmoid_f32(s2_0 * scale);
            const float a2_1 = sigmoid_f32(s2_1 * scale);
            const float a2_2 = sigmoid_f32(s2_2 * scale);
            const float a2_3 = sigmoid_f32(s2_3 * scale);
            float sel2_0 = a2_0 + bv2.x;
            float sel2_1 = a2_1 + bv2.y;
            float sel2_2 = a2_2 + bv2.z;
            float sel2_3 = a2_3 + bv2.w;

            int hold_i2 = 0;
            float hold_u2 = 0.0f;
            float hold_s2 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float best_v = sel2_0;
                int best_j = 0;
                if (sel2_1 > best_v) { best_v = sel2_1; best_j = 1; }
                if (sel2_2 > best_v) { best_v = sel2_2; best_j = 2; }
                if (sel2_3 > best_v) { best_v = sel2_3; best_j = 3; }
                float g_v = best_v;
                int g_k = lane * 4 + best_j;
                warp_argmax_f32_i32(g_v, g_k, 32);
                const int win_lane = g_k >> 2;
                const int win_j = g_k & 3;
                const float loc_u = (win_j == 0) ? a2_0 : ((win_j == 1) ? a2_1 : ((win_j == 2) ? a2_2 : a2_3));
                const float loc_s = (win_j == 0) ? s2_0 : ((win_j == 1) ? s2_1 : ((win_j == 2) ? s2_2 : s2_3));
                if (lane == win_lane) {
                    if (win_j == 0) sel2_0 = -3.402823466e+38f;
                    else if (win_j == 1) sel2_1 = -3.402823466e+38f;
                    else if (win_j == 2) sel2_2 = -3.402823466e+38f;
                    else sel2_3 = -3.402823466e+38f;
                }
                const float bcast_u = __shfl_sync(0xffffffffu, loc_u, win_lane);
                const float bcast_s = __shfl_sync(0xffffffffu, loc_s, win_lane);
                if (lane == q) {
                    hold_i2 = g_k;
                    hold_u2 = bcast_u;
                    hold_s2 = bcast_s;
                }
            }

            // 二级配对：全 warp 统一 shuffle 广播 (p = lane>>2, q = lane&3)，lanes 0..15 有效
            const int p_src = (lane < 16) ? (lane >> 2) : 0;
            const int q_src = (lane < 16) ? (lane & 3) : 0;
            const int pair_i1 = __shfl_sync(0xffffffffu, hold_i1, p_src);
            const float my_u1 = __shfl_sync(0xffffffffu, hold_u1, p_src);
            const float my_s1 = __shfl_sync(0xffffffffu, hold_s1, p_src);
            const int pair_i2 = __shfl_sync(0xffffffffu, hold_i2, q_src);
            const float my_u2 = __shfl_sync(0xffffffffu, hold_u2, q_src);
            const float my_s2 = __shfl_sync(0xffffffffu, hold_s2, q_src);

            float my_sel = -3.402823466e+38f;
            float my_u = 0.0f;
            int my_cidx = 0;
            if (lane < 16) {
                my_u = my_u1 * my_u2;
                my_cidx = pair_i1 * 128 + pair_i2;
                my_sel = my_u + slot_bias[my_cidx];
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = my_sel;
                int gi = lane;
                warp_argmax_f32_i32(gv, gi, 16);
                const int win_slot = __shfl_sync(0xffffffffu, my_cidx, gi);
                const float win_u = __shfl_sync(0xffffffffu, my_u, gi);
                const float win_u1 = __shfl_sync(0xffffffffu, my_u1, gi);
                const float win_u2 = __shfl_sync(0xffffffffu, my_u2, gi);
                const float win_s1 = __shfl_sync(0xffffffffu, my_s1, gi);
                const float win_s2 = __shfl_sync(0xffffffffu, my_s2, gi);
                if (lane == gi) {
                    my_sel = -3.402823466e+38f;
                }
                const int dst_lane = h * 4 + j;
                if (lane == dst_lane) {
                    out_slot = win_slot;
                    out_tu = win_u;
                    out_u1 = win_u1;
                    out_u2 = win_u2;
                    out_s1 = win_s1;
                    out_s2 = win_s2;
                }
            }
        }

        // 8 个最终槽位于 lanes 0..7：规约 sum_u 并写出
        float su = (lane < 8) ? out_tu : 0.0f;
        su += __shfl_xor_sync(0xffffffffu, su, 4);
        su += __shfl_xor_sync(0xffffffffu, su, 2);
        su += __shfl_xor_sync(0xffffffffu, su, 1);

        if (lane == 0) {
            sum_u_out[row] = su;
        }
        if (lane < 8) {
            const long long off8 = (long long)row * 8 + lane;
            top_idx_out[off8] = (long long)out_slot;
            attn_w_out[off8] = out_tu / (su + eps);
            u1_sel_out[off8] = out_u1;
            u2_sel_out[off8] = out_u2;
            s1_sel_out[off8] = out_s1;
            s2_sel_out[off8] = out_s2;

            if (record_stats) {
                const int h = lane >> 2;
                const int k1 = out_slot >> 7;
                const int k2 = out_slot & 127;
                atomicAdd(&sh_k1[h * 128 + k1], 1u);
                atomicAdd(&sh_k2[h * 128 + k2], 1u);
                red_add_f32(step_slot + out_slot, 1.0f);
                red_add_u64(reinterpret_cast<unsigned long long*>(win_slot + out_slot), 1ULL);
            }
        }
    }

    if (record_stats) {
        __syncthreads();
        const unsigned int c1a = sh_k1[tid];
        const unsigned int c1b = sh_k1[tid + 128];
        const unsigned int c2a = sh_k2[tid];
        const unsigned int c2b = sh_k2[tid + 128];
        if (c1a) red_add_f32(step_k1 + tid, (float)c1a);
        if (c1b) red_add_f32(step_k1 + tid + 128, (float)c1b);
        if (c2a) red_add_f32(step_k2 + tid, (float)c2a);
        if (c2b) red_add_f32(step_k2 + tid + 128, (float)c2b);
    }
}

// ===========================================================================
// 3b. pkm_route_2level: H=2, K=192, cand_m=4, topk=8 全融合寄存器两级路由 (v0.3.0)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_route_2level_fwd_h2k192_kernel(
    const float* __restrict__ s1_raw,
    const float* __restrict__ s2_raw,
    const float* __restrict__ log_scale,
    const float* __restrict__ bias1,
    const float* __restrict__ bias2,
    const float* __restrict__ slot_bias,
    long long* __restrict__ top_idx_out,
    float* __restrict__ attn_w_out,
    float* __restrict__ u1_sel_out,
    float* __restrict__ u2_sel_out,
    float* __restrict__ s1_sel_out,
    float* __restrict__ s2_sel_out,
    float* __restrict__ sum_u_out,
    float* __restrict__ step_k1,
    float* __restrict__ step_k2,
    float* __restrict__ step_slot,
    long long* __restrict__ win_slot,
    int N,
    float eps,
    int record_stats
) {
    __shared__ unsigned int sh_k1[384];
    __shared__ unsigned int sh_k2[384];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (record_stats) {
        sh_k1[tid] = 0u;
        sh_k1[tid + 128] = 0u;
        sh_k1[tid + 256] = 0u;
        sh_k2[tid] = 0u;
        sh_k2[tid + 128] = 0u;
        sh_k2[tid + 256] = 0u;
        __syncthreads();
    }

    const float ls_val = log_scale[0];
    const float ls_clamped = fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f);
    const float scale = expf(ls_clamped);

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride) {
        int out_slot = 0;
        float out_tu = 0.0f;
        float out_u1 = 0.0f;
        float out_u2 = 0.0f;
        float out_s1 = 0.0f;
        float out_s2 = 0.0f;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long long row_off = ((long long)h * N + row) * 192;
            const float2* s1_p = reinterpret_cast<const float2*>(s1_raw + row_off);
            const float2* b1_p = reinterpret_cast<const float2*>(bias1 + h * 192);
            const float2 sv1a = s1_p[lane];
            const float2 sv1b = s1_p[lane + 32];
            const float2 sv1c = s1_p[lane + 64];
            const float2 bv1a = b1_p[lane];
            const float2 bv1b = b1_p[lane + 32];
            const float2 bv1c = b1_p[lane + 64];

            const float s1_0 = sv1a.x, s1_1 = sv1a.y;
            const float s1_2 = sv1b.x, s1_3 = sv1b.y;
            const float s1_4 = sv1c.x, s1_5 = sv1c.y;
            const float a1_0 = sigmoid_f32(s1_0 * scale), a1_1 = sigmoid_f32(s1_1 * scale);
            const float a1_2 = sigmoid_f32(s1_2 * scale), a1_3 = sigmoid_f32(s1_3 * scale);
            const float a1_4 = sigmoid_f32(s1_4 * scale), a1_5 = sigmoid_f32(s1_5 * scale);
            float sel1_0 = a1_0 + bv1a.x, sel1_1 = a1_1 + bv1a.y;
            float sel1_2 = a1_2 + bv1b.x, sel1_3 = a1_3 + bv1b.y;
            float sel1_4 = a1_4 + bv1c.x, sel1_5 = a1_5 + bv1c.y;

            int hold_i1 = 0;
            float hold_u1 = 0.0f;
            float hold_s1 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float best_v = sel1_0;
                int best_j = 0;
                if (sel1_1 > best_v) { best_v = sel1_1; best_j = 1; }
                if (sel1_2 > best_v) { best_v = sel1_2; best_j = 2; }
                if (sel1_3 > best_v) { best_v = sel1_3; best_j = 3; }
                if (sel1_4 > best_v) { best_v = sel1_4; best_j = 4; }
                if (sel1_5 > best_v) { best_v = sel1_5; best_j = 5; }
                float g_v = best_v;
                int g_k = (best_j >> 1) * 64 + lane * 2 + (best_j & 1);
                warp_argmax_f32_i32(g_v, g_k, 32);
                const int win_lane = (g_k & 63) >> 1;
                const int win_j = ((g_k >> 6) << 1) | (g_k & 1);
                const float loc_u = (win_j == 0) ? a1_0 : ((win_j == 1) ? a1_1 : ((win_j == 2) ? a1_2 : ((win_j == 3) ? a1_3 : ((win_j == 4) ? a1_4 : a1_5))));
                const float loc_s = (win_j == 0) ? s1_0 : ((win_j == 1) ? s1_1 : ((win_j == 2) ? s1_2 : ((win_j == 3) ? s1_3 : ((win_j == 4) ? s1_4 : s1_5))));
                if (lane == win_lane) {
                    if (win_j == 0) sel1_0 = -3.402823466e+38f;
                    else if (win_j == 1) sel1_1 = -3.402823466e+38f;
                    else if (win_j == 2) sel1_2 = -3.402823466e+38f;
                    else if (win_j == 3) sel1_3 = -3.402823466e+38f;
                    else if (win_j == 4) sel1_4 = -3.402823466e+38f;
                    else sel1_5 = -3.402823466e+38f;
                }
                const float bcast_u = __shfl_sync(0xffffffffu, loc_u, win_lane);
                const float bcast_s = __shfl_sync(0xffffffffu, loc_s, win_lane);
                if (lane == p) {
                    hold_i1 = g_k;
                    hold_u1 = bcast_u;
                    hold_s1 = bcast_s;
                }
            }

            const float2* s2_p = reinterpret_cast<const float2*>(s2_raw + row_off);
            const float2* b2_p = reinterpret_cast<const float2*>(bias2 + h * 192);
            const float2 sv2a = s2_p[lane];
            const float2 sv2b = s2_p[lane + 32];
            const float2 sv2c = s2_p[lane + 64];
            const float2 bv2a = b2_p[lane];
            const float2 bv2b = b2_p[lane + 32];
            const float2 bv2c = b2_p[lane + 64];

            const float s2_0 = sv2a.x, s2_1 = sv2a.y;
            const float s2_2 = sv2b.x, s2_3 = sv2b.y;
            const float s2_4 = sv2c.x, s2_5 = sv2c.y;
            const float a2_0 = sigmoid_f32(s2_0 * scale), a2_1 = sigmoid_f32(s2_1 * scale);
            const float a2_2 = sigmoid_f32(s2_2 * scale), a2_3 = sigmoid_f32(s2_3 * scale);
            const float a2_4 = sigmoid_f32(s2_4 * scale), a2_5 = sigmoid_f32(s2_5 * scale);
            float sel2_0 = a2_0 + bv2a.x, sel2_1 = a2_1 + bv2a.y;
            float sel2_2 = a2_2 + bv2b.x, sel2_3 = a2_3 + bv2b.y;
            float sel2_4 = a2_4 + bv2c.x, sel2_5 = a2_5 + bv2c.y;

            int hold_i2 = 0;
            float hold_u2 = 0.0f;
            float hold_s2 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float best_v = sel2_0;
                int best_j = 0;
                if (sel2_1 > best_v) { best_v = sel2_1; best_j = 1; }
                if (sel2_2 > best_v) { best_v = sel2_2; best_j = 2; }
                if (sel2_3 > best_v) { best_v = sel2_3; best_j = 3; }
                if (sel2_4 > best_v) { best_v = sel2_4; best_j = 4; }
                if (sel2_5 > best_v) { best_v = sel2_5; best_j = 5; }
                float g_v = best_v;
                int g_k = (best_j >> 1) * 64 + lane * 2 + (best_j & 1);
                warp_argmax_f32_i32(g_v, g_k, 32);
                const int win_lane = (g_k & 63) >> 1;
                const int win_j = ((g_k >> 6) << 1) | (g_k & 1);
                const float loc_u = (win_j == 0) ? a2_0 : ((win_j == 1) ? a2_1 : ((win_j == 2) ? a2_2 : ((win_j == 3) ? a2_3 : ((win_j == 4) ? a2_4 : a2_5))));
                const float loc_s = (win_j == 0) ? s2_0 : ((win_j == 1) ? s2_1 : ((win_j == 2) ? s2_2 : ((win_j == 3) ? s2_3 : ((win_j == 4) ? s2_4 : s2_5))));
                if (lane == win_lane) {
                    if (win_j == 0) sel2_0 = -3.402823466e+38f;
                    else if (win_j == 1) sel2_1 = -3.402823466e+38f;
                    else if (win_j == 2) sel2_2 = -3.402823466e+38f;
                    else if (win_j == 3) sel2_3 = -3.402823466e+38f;
                    else if (win_j == 4) sel2_4 = -3.402823466e+38f;
                    else sel2_5 = -3.402823466e+38f;
                }
                const float bcast_u = __shfl_sync(0xffffffffu, loc_u, win_lane);
                const float bcast_s = __shfl_sync(0xffffffffu, loc_s, win_lane);
                if (lane == q) {
                    hold_i2 = g_k;
                    hold_u2 = bcast_u;
                    hold_s2 = bcast_s;
                }
            }

            const int p_src = (lane < 16) ? (lane >> 2) : 0;
            const int q_src = (lane < 16) ? (lane & 3) : 0;
            const int pair_i1 = __shfl_sync(0xffffffffu, hold_i1, p_src);
            const float my_u1 = __shfl_sync(0xffffffffu, hold_u1, p_src);
            const float my_s1 = __shfl_sync(0xffffffffu, hold_s1, p_src);
            const int pair_i2 = __shfl_sync(0xffffffffu, hold_i2, q_src);
            const float my_u2 = __shfl_sync(0xffffffffu, hold_u2, q_src);
            const float my_s2 = __shfl_sync(0xffffffffu, hold_s2, q_src);

            float my_sel = -3.402823466e+38f;
            float my_u = 0.0f;
            int my_cidx = 0;
            if (lane < 16) {
                my_u = my_u1 * my_u2;
                my_cidx = pair_i1 * 192 + pair_i2;
                my_sel = my_u + slot_bias[my_cidx];
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = my_sel;
                int gi = lane;
                warp_argmax_f32_i32(gv, gi, 16);
                const int win_slot = __shfl_sync(0xffffffffu, my_cidx, gi);
                const float win_u = __shfl_sync(0xffffffffu, my_u, gi);
                const float win_u1 = __shfl_sync(0xffffffffu, my_u1, gi);
                const float win_u2 = __shfl_sync(0xffffffffu, my_u2, gi);
                const float win_s1 = __shfl_sync(0xffffffffu, my_s1, gi);
                const float win_s2 = __shfl_sync(0xffffffffu, my_s2, gi);
                if (lane == gi) {
                    my_sel = -3.402823466e+38f;
                }
                const int dst_lane = h * 4 + j;
                if (lane == dst_lane) {
                    out_slot = win_slot;
                    out_tu = win_u;
                    out_u1 = win_u1;
                    out_u2 = win_u2;
                    out_s1 = win_s1;
                    out_s2 = win_s2;
                }
            }
        }

        float su = (lane < 8) ? out_tu : 0.0f;
        su += __shfl_xor_sync(0xffffffffu, su, 4);
        su += __shfl_xor_sync(0xffffffffu, su, 2);
        su += __shfl_xor_sync(0xffffffffu, su, 1);

        if (lane == 0) {
            sum_u_out[row] = su;
        }
        if (lane < 8) {
            const long long off8 = (long long)row * 8 + lane;
            top_idx_out[off8] = (long long)out_slot;
            attn_w_out[off8] = out_tu / (su + eps);
            u1_sel_out[off8] = out_u1;
            u2_sel_out[off8] = out_u2;
            s1_sel_out[off8] = out_s1;
            s2_sel_out[off8] = out_s2;

            if (record_stats) {
                const int h = lane >> 2;
                const int k1 = out_slot / 192;
                const int k2 = out_slot - k1 * 192;
                atomicAdd(&sh_k1[h * 192 + k1], 1u);
                atomicAdd(&sh_k2[h * 192 + k2], 1u);
                red_add_f32(step_slot + out_slot, 1.0f);
                red_add_u64(reinterpret_cast<unsigned long long*>(win_slot + out_slot), 1ULL);
            }
        }
    }

    if (record_stats) {
        __syncthreads();
        #pragma unroll
        for (int off = 0; off < 384; off += 128) {
            const int i = tid + off;
            const unsigned int c1 = sh_k1[i];
            const unsigned int c2 = sh_k2[i];
            if (c1) red_add_f32(step_k1 + i, (float)c1);
            if (c2) red_add_f32(step_k2 + i, (float)c2);
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_route_2level_bwd_h2k128_kernel(
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const float* __restrict__ u1_sel,
    const float* __restrict__ u2_sel,
    const float* __restrict__ s1_sel,
    const float* __restrict__ s2_sel,
    const float* __restrict__ sum_u,
    const float* __restrict__ log_scale,
    const float* __restrict__ d_attn_w,
    float* __restrict__ d_s1_raw,
    float* __restrict__ d_s2_raw,
    float* __restrict__ d_ls_part,
    int N,
    float eps,
    int need_s1,
    int need_s2,
    int need_ls
) {
    const int tid = threadIdx.x;
    const float ls_val = log_scale[0];
    const float ls_clamped = fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f);
    const float scale = expf(ls_clamped);
    const float ls_mask = (ls_val >= 0.0f && ls_val <= 2.4849066497880004f) ? 1.0f : 0.0f;

    float d_ls_acc = 0.0f;
    const int stride = gridDim.x * 128;
    for (int row = blockIdx.x * 128 + tid; row < N; row += stride) {
        const long long off8 = (long long)row * 8;
        const float inv_s = 1.0f / (sum_u[row] + eps);

        float aw[8];
        float daw[8];
        float dot = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            aw[m] = attn_w[off8 + m];
            daw[m] = d_attn_w[off8 + m];
            dot += daw[m] * aw[m];
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float d_tu = (daw[m] - dot) * inv_s;
            const int slot = (int)top_idx[off8 + m];
            const int h = m >> 2;
            const int k1 = slot >> 7;
            const int k2 = slot & 127;
            const float u1 = u1_sel[off8 + m];
            const float u2 = u2_sel[off8 + m];
            const float g_s1 = d_tu * u2 * u1 * (1.0f - u1);
            const float g_s2 = d_tu * u1 * u2 * (1.0f - u2);
            if (need_s1) {
                d_s1_raw[((long long)h * N + row) * 128 + k1] += g_s1 * scale;
            }
            if (need_s2) {
                d_s2_raw[((long long)h * N + row) * 128 + k2] += g_s2 * scale;
            }
            if (need_ls) {
                d_ls_acc += (g_s1 * s1_sel[off8 + m] + g_s2 * s2_sel[off8 + m]) * scale * ls_mask;
            }
        }
    }

    if (need_ls) {
        __shared__ float sh_ls[4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
        d_ls_acc = warp_sum_f32(d_ls_acc);
        if (lane == 0) sh_ls[warp] = d_ls_acc;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? sh_ls[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) d_ls_part[blockIdx.x] = tot;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_route_2level_bwd_h2k192_kernel(
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const float* __restrict__ u1_sel,
    const float* __restrict__ u2_sel,
    const float* __restrict__ s1_sel,
    const float* __restrict__ s2_sel,
    const float* __restrict__ sum_u,
    const float* __restrict__ log_scale,
    const float* __restrict__ d_attn_w,
    float* __restrict__ d_s1_raw,
    float* __restrict__ d_s2_raw,
    float* __restrict__ d_ls_part,
    int N,
    float eps,
    int need_s1,
    int need_s2,
    int need_ls
) {
    const int tid = threadIdx.x;
    const float ls_val = log_scale[0];
    const float ls_clamped = fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f);
    const float scale = expf(ls_clamped);
    const float ls_mask = (ls_val >= 0.0f && ls_val <= 2.4849066497880004f) ? 1.0f : 0.0f;

    float d_ls_acc = 0.0f;
    const int stride = gridDim.x * 128;
    for (int row = blockIdx.x * 128 + tid; row < N; row += stride) {
        const long long off8 = (long long)row * 8;
        const float inv_s = 1.0f / (sum_u[row] + eps);

        float aw[8];
        float daw[8];
        float dot = 0.0f;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            aw[m] = attn_w[off8 + m];
            daw[m] = d_attn_w[off8 + m];
            dot += daw[m] * aw[m];
        }

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float d_tu = (daw[m] - dot) * inv_s;
            const int slot = (int)top_idx[off8 + m];
            const int h = m >> 2;
            const int k1 = slot / 192;
            const int k2 = slot - k1 * 192;
            const float u1 = u1_sel[off8 + m];
            const float u2 = u2_sel[off8 + m];
            const float g_s1 = d_tu * u2 * u1 * (1.0f - u1);
            const float g_s2 = d_tu * u1 * u2 * (1.0f - u2);
            if (need_s1) {
                d_s1_raw[((long long)h * N + row) * 192 + k1] += g_s1 * scale;
            }
            if (need_s2) {
                d_s2_raw[((long long)h * N + row) * 192 + k2] += g_s2 * scale;
            }
            if (need_ls) {
                d_ls_acc += (g_s1 * s1_sel[off8 + m] + g_s2 * s2_sel[off8 + m]) * scale * ls_mask;
            }
        }
    }

    if (need_ls) {
        __shared__ float sh_ls[4];
        const int lane = tid & 31;
        const int warp = tid >> 5;
        d_ls_acc = warp_sum_f32(d_ls_acc);
        if (lane == 0) sh_ls[warp] = d_ls_acc;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? sh_ls[lane] : 0.0f;
            tot += __shfl_xor_sync(0xffffffffu, tot, 2);
            tot += __shfl_xor_sync(0xffffffffu, tot, 1);
            if (lane == 0) d_ls_part[blockIdx.x] = tot;
        }
    }
}

// ===========================================================================
// 4. pkm_gather_swiglu: 无 [N,8,384] 物化 L2 常驻加权 Gather + SwiGLU（B1/B2 拆分防 L2 抖动）
// ===========================================================================
extern "C" __global__ __launch_bounds__(256) void pkm_gather_swiglu_fwd_vec4_kernel(
    const float* __restrict__ values_w,
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const scalar_t* __restrict__ v_gate_out,
    scalar_t* __restrict__ mem_act_out,
    int N,
    int V,
    int K_top
) {
    __shared__ long long sh_idx[16];
    __shared__ float sh_w[16];

    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;

    if (tid < K_top) {
        sh_idx[tid] = top_idx[(long long)n * K_top + tid];
        sh_w[tid] = attn_w[(long long)n * K_top + tid];
    }
    __syncthreads();

    const int V4 = V >> 2;
    const scalar_t* vg_row = v_gate_out + (long long)n * V;
    scalar_t* ma_row = mem_act_out + (long long)n * V;

    for (int d4 = tid; d4 < V4; d4 += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            const float wk = sh_w[k];
            const float4 vv = reinterpret_cast<const float4*>(values_w + sh_idx[k] * V)[d4];
            a0 += wk * vv.x;
            a1 += wk * vv.y;
            a2 += wk * vv.z;
            a3 += wk * vv.w;
        }

        float g0, g1, g2, g3;
#if USE_BF16
        const uint2 gv = reinterpret_cast<const uint2*>(vg_row)[d4];
        g0 = __uint_as_float(gv.x << 16);
        g1 = __uint_as_float(gv.x & 0xFFFF0000u);
        g2 = __uint_as_float(gv.y << 16);
        g3 = __uint_as_float(gv.y & 0xFFFF0000u);
        const float y0 = (g0 * sigmoid_f32(g0)) * a0;
        const float y1 = (g1 * sigmoid_f32(g1)) * a1;
        const float y2 = (g2 * sigmoid_f32(g2)) * a2;
        const float y3 = (g3 * sigmoid_f32(g3)) * a3;
        uint2 ov;
        ov.x = pack_bf16x2(y0, y1);
        ov.y = pack_bf16x2(y2, y3);
        reinterpret_cast<uint2*>(ma_row)[d4] = ov;
#else
        const float4 gv = reinterpret_cast<const float4*>(vg_row)[d4];
        g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
        const float y0 = (g0 * sigmoid_f32(g0)) * a0;
        const float y1 = (g1 * sigmoid_f32(g1)) * a1;
        const float y2 = (g2 * sigmoid_f32(g2)) * a2;
        const float y3 = (g3 * sigmoid_f32(g3)) * a3;
        reinterpret_cast<float4*>(ma_row)[d4] = make_float4(y0, y1, y2, y3);
#endif
    }
}

// Kernel B1：仅读 values_w (24 MiB L2 常驻)，单遍完成 d_v_gate + d_mem_raw + d_attn_w (+ optional slot_cnt zero)
extern "C" __global__ __launch_bounds__(256, 4) void pkm_gather_swiglu_bwd_b1_vec4_kernel(
    const float* __restrict__ values_w,
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const scalar_t* __restrict__ v_gate_out,
    const scalar_t* __restrict__ d_mem_act,
    scalar_t* __restrict__ d_v_gate_out,
    float* __restrict__ d_mem_raw_out,
    float* __restrict__ d_attn_w_out,
    int* __restrict__ slot_cnt_zero,
    int N,
    int V,
    int K_top,
    int M_zero,
    int need_dvg,
    int need_dval,
    int need_dattn
) {
    __shared__ long long sh_idx[16];
    __shared__ float sh_w[16];
    __shared__ float sh_dot[8][16];

    if (slot_cnt_zero != nullptr) {
        const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
        const int gstride = gridDim.x * blockDim.x;
        for (int idx = gtid; idx < M_zero; idx += gstride) {
            slot_cnt_zero[idx] = 0;
        }
    }

    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    if (tid < K_top) {
        sh_idx[tid] = top_idx[(long long)n * K_top + tid];
        sh_w[tid] = attn_w[(long long)n * K_top + tid];
    }
    if (need_dattn && lane < K_top) {
        sh_dot[warp][lane] = 0.0f;
    }
    __syncthreads();

    const int V4 = V >> 2;
    const int loop_end = ((V4 + blockDim.x - 1) / blockDim.x) * blockDim.x;
    const scalar_t* vg_row = v_gate_out + (long long)n * V;
    const scalar_t* dy_row = d_mem_act + (long long)n * V;
    scalar_t* dvg_row = need_dvg ? (d_v_gate_out + (long long)n * V) : nullptr;
    float* dmr_row = need_dval ? (d_mem_raw_out + (long long)n * V) : nullptr;

    for (int d4 = tid; d4 < loop_end; d4 += blockDim.x) {
        const bool active = (d4 < V4);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float dy0 = 0.0f, dy1 = 0.0f, dy2 = 0.0f, dy3 = 0.0f;
        if (active) {
#if USE_BF16
            const uint2 gv = reinterpret_cast<const uint2*>(vg_row)[d4];
            g0 = __uint_as_float(gv.x << 16); g1 = __uint_as_float(gv.x & 0xFFFF0000u);
            g2 = __uint_as_float(gv.y << 16); g3 = __uint_as_float(gv.y & 0xFFFF0000u);
            const uint2 dyv = reinterpret_cast<const uint2*>(dy_row)[d4];
            dy0 = __uint_as_float(dyv.x << 16); dy1 = __uint_as_float(dyv.x & 0xFFFF0000u);
            dy2 = __uint_as_float(dyv.y << 16); dy3 = __uint_as_float(dyv.y & 0xFFFF0000u);
#else
            const float4 gv = reinterpret_cast<const float4*>(vg_row)[d4];
            g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
            const float4 dyv = reinterpret_cast<const float4*>(dy_row)[d4];
            dy0 = dyv.x; dy1 = dyv.y; dy2 = dyv.z; dy3 = dyv.w;
#endif
        }
        const float s0 = sigmoid_f32(g0), s1 = sigmoid_f32(g1);
        const float s2 = sigmoid_f32(g2), s3 = sigmoid_f32(g3);
        const float dmr0 = active ? (dy0 * (g0 * s0)) : 0.0f;
        const float dmr1 = active ? (dy1 * (g1 * s1)) : 0.0f;
        const float dmr2 = active ? (dy2 * (g2 * s2)) : 0.0f;
        const float dmr3 = active ? (dy3 * (g3 * s3)) : 0.0f;

        if (need_dval && active) {
            reinterpret_cast<float4*>(dmr_row)[d4] = make_float4(dmr0, dmr1, dmr2, dmr3);
        }

        if (need_dvg || need_dattn) {
            float mr0 = 0.0f, mr1 = 0.0f, mr2 = 0.0f, mr3 = 0.0f;
            for (int k = 0; k < K_top; ++k) {
                float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (active) {
                    vv = reinterpret_cast<const float4*>(values_w + sh_idx[k] * V)[d4];
                }
                if (need_dvg && active) {
                    const float wk = sh_w[k];
                    mr0 += wk * vv.x;
                    mr1 += wk * vv.y;
                    mr2 += wk * vv.z;
                    mr3 += wk * vv.w;
                }
                if (need_dattn) {
                    const float p = active ? (dmr0 * vv.x + dmr1 * vv.y + dmr2 * vv.z + dmr3 * vv.w) : 0.0f;
                    const float dot = warp_sum_f32(p);
                    if (lane == 0) {
                        sh_dot[warp][k] += dot;
                    }
                }
            }
            if (need_dvg && active) {
                const float dv0 = dy0 * mr0 * (s0 * (1.0f + g0 * (1.0f - s0)));
                const float dv1 = dy1 * mr1 * (s1 * (1.0f + g1 * (1.0f - s1)));
                const float dv2 = dy2 * mr2 * (s2 * (1.0f + g2 * (1.0f - s2)));
                const float dv3 = dy3 * mr3 * (s3 * (1.0f + g3 * (1.0f - s3)));
#if USE_BF16
                uint2 ov;
                ov.x = pack_bf16x2(dv0, dv1);
                ov.y = pack_bf16x2(dv2, dv3);
                reinterpret_cast<uint2*>(dvg_row)[d4] = ov;
#else
                reinterpret_cast<float4*>(dvg_row)[d4] = make_float4(dv0, dv1, dv2, dv3);
#endif
            }
        }
    }

    if (need_dattn) {
        __syncthreads();
        if (tid < K_top) {
            float tot = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                tot += sh_dot[w][tid];
            }
            d_attn_w_out[(long long)n * K_top + tid] = tot;
        }
    }
}

// Specialized 1-token/block (128 threads, __ldg float4, unrolled K_top=8, low reg count for high occupancy)
extern "C" __global__ __launch_bounds__(128) void pkm_gather_swiglu_fwd_v512_k8_kernel(
    const float* __restrict__ values_w,
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const scalar_t* __restrict__ v_gate_out,
    scalar_t* __restrict__ mem_act_out,
    int N
) {
    __shared__ long long sh_idx[8];
    __shared__ float sh_w[8];

    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    if (tid < 8) {
        sh_idx[tid] = __ldg(top_idx + (long long)n * 8 + tid);
        sh_w[tid] = __ldg(attn_w + (long long)n * 8 + tid);
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float wk = sh_w[k];
        const float4 v = __ldg(reinterpret_cast<const float4*>(values_w + sh_idx[k] * 512) + tid);
        a0 += wk * v.x; a1 += wk * v.y; a2 += wk * v.z; a3 += wk * v.w;
    }

    const long long off = (long long)n * 512;
#if USE_BF16
    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(v_gate_out + off) + tid);
    const float g0 = __uint_as_float(gv.x << 16), g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    const float g2 = __uint_as_float(gv.y << 16), g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    uint2 ov;
    ov.x = pack_bf16x2((g0 * sigmoid_f32(g0)) * a0, (g1 * sigmoid_f32(g1)) * a1);
    ov.y = pack_bf16x2((g2 * sigmoid_f32(g2)) * a2, (g3 * sigmoid_f32(g3)) * a3);
    reinterpret_cast<uint2*>(mem_act_out + off)[tid] = ov;
#else
    const float4 gv = __ldg(reinterpret_cast<const float4*>(v_gate_out + off) + tid);
    reinterpret_cast<float4*>(mem_act_out + off)[tid] = make_float4(
        (gv.x * sigmoid_f32(gv.x)) * a0, (gv.y * sigmoid_f32(gv.y)) * a1,
        (gv.z * sigmoid_f32(gv.z)) * a2, (gv.w * sigmoid_f32(gv.w)) * a3);
#endif
}

// Specialized B1: 1-token/block (128 threads, __ldg float4, unrolled K_top=8, low reg pressure)
extern "C" __global__ __launch_bounds__(128) void pkm_gather_swiglu_bwd_b1_v512_k8_kernel(
    const float* __restrict__ values_w,
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const scalar_t* __restrict__ v_gate_out,
    const scalar_t* __restrict__ d_mem_act,
    scalar_t* __restrict__ d_v_gate_out,
    float* __restrict__ d_mem_raw_out,
    float* __restrict__ d_attn_w_out,
    int* __restrict__ slot_cnt_zero,
    int N,
    int M_zero,
    int need_dvg,
    int need_dval,
    int need_dattn
) {
    __shared__ long long sh_idx[8];
    __shared__ float sh_w[8];
    __shared__ float sh_dot[4][8];

    if (slot_cnt_zero != nullptr) {
        const int gtid = blockIdx.x * 128 + threadIdx.x;
        const int gstride = gridDim.x * 128;
        for (int idx = gtid; idx < M_zero; idx += gstride) {
            slot_cnt_zero[idx] = 0;
        }
    }

    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 8) {
        sh_idx[tid] = __ldg(top_idx + (long long)n * 8 + tid);
        sh_w[tid] = __ldg(attn_w + (long long)n * 8 + tid);
    }
    __syncthreads();

    const long long off = (long long)n * 512;
    float g0, g1, g2, g3, dy0, dy1, dy2, dy3;
#if USE_BF16
    const uint2 gv = __ldg(reinterpret_cast<const uint2*>(v_gate_out + off) + tid);
    g0 = __uint_as_float(gv.x << 16); g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    g2 = __uint_as_float(gv.y << 16); g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    const uint2 dyv = __ldg(reinterpret_cast<const uint2*>(d_mem_act + off) + tid);
    dy0 = __uint_as_float(dyv.x << 16); dy1 = __uint_as_float(dyv.x & 0xFFFF0000u);
    dy2 = __uint_as_float(dyv.y << 16); dy3 = __uint_as_float(dyv.y & 0xFFFF0000u);
#else
    const float4 gv = __ldg(reinterpret_cast<const float4*>(v_gate_out + off) + tid);
    g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
    const float4 dyv = __ldg(reinterpret_cast<const float4*>(d_mem_act + off) + tid);
    dy0 = dyv.x; dy1 = dyv.y; dy2 = dyv.z; dy3 = dyv.w;
#endif
    const float s0 = sigmoid_f32(g0), s1 = sigmoid_f32(g1);
    const float s2 = sigmoid_f32(g2), s3 = sigmoid_f32(g3);
    const float dmr0 = dy0 * (g0 * s0), dmr1 = dy1 * (g1 * s1);
    const float dmr2 = dy2 * (g2 * s2), dmr3 = dy3 * (g3 * s3);

    if (need_dval) {
        reinterpret_cast<float4*>(d_mem_raw_out + off)[tid] = make_float4(dmr0, dmr1, dmr2, dmr3);
    }

    if (need_dvg || need_dattn) {
        float mr0 = 0.0f, mr1 = 0.0f, mr2 = 0.0f, mr3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(values_w + sh_idx[k] * 512) + tid);
            if (need_dvg) {
                const float wk = sh_w[k];
                mr0 += wk * v.x; mr1 += wk * v.y; mr2 += wk * v.z; mr3 += wk * v.w;
            }
            if (need_dattn) {
                const float dot = warp_sum_f32(dmr0 * v.x + dmr1 * v.y + dmr2 * v.z + dmr3 * v.w);
                if (lane == 0) sh_dot[warp][k] = dot;
            }
        }
        if (need_dvg) {
            const float dv0 = dy0 * mr0 * (s0 * (1.0f + g0 * (1.0f - s0)));
            const float dv1 = dy1 * mr1 * (s1 * (1.0f + g1 * (1.0f - s1)));
            const float dv2 = dy2 * mr2 * (s2 * (1.0f + g2 * (1.0f - s2)));
            const float dv3 = dy3 * mr3 * (s3 * (1.0f + g3 * (1.0f - s3)));
#if USE_BF16
            uint2 ov;
            ov.x = pack_bf16x2(dv0, dv1);
            ov.y = pack_bf16x2(dv2, dv3);
            reinterpret_cast<uint2*>(d_v_gate_out + off)[tid] = ov;
#else
            reinterpret_cast<float4*>(d_v_gate_out + off)[tid] = make_float4(dv0, dv1, dv2, dv3);
#endif
        }
        if (need_dattn) {
            __syncthreads();
            if (tid < 8) {
                d_attn_w_out[(long long)n * 8 + tid] =
                    sh_dot[0][tid] + sh_dot[1][tid] + sh_dot[2][tid] + sh_dot[3][tid];
            }
        }
    }
}

// Kernel B2 (atomic red.global.add fallback for small N): 16B float4 read, fire-and-forget red.global.add
extern "C" __global__ __launch_bounds__(256) void pkm_gather_swiglu_bwd_b2_vec4_kernel(
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const float* __restrict__ d_mem_raw,
    float* __restrict__ d_values_w,
    int N,
    int V,
    int K_top
) {
    __shared__ long long sh_idx[16];
    __shared__ float sh_w[16];

    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;

    if (tid < K_top) {
        sh_idx[tid] = __ldg(top_idx + (long long)n * K_top + tid);
        sh_w[tid] = __ldg(attn_w + (long long)n * K_top + tid);
    }
    __syncthreads();

    const int V4 = V >> 2;
    const float4* dmr_row = reinterpret_cast<const float4*>(d_mem_raw + (long long)n * V);
    for (int d4 = tid; d4 < V4; d4 += blockDim.x) {
        const float4 dmr = __ldg(dmr_row + d4);
        const int col = d4 << 2;
        for (int k = 0; k < K_top; ++k) {
            const float wk = sh_w[k];
            float* dst = d_values_w + sh_idx[k] * V + col;
            red_add_f32(dst + 0, wk * dmr.x);
            red_add_f32(dst + 1, wk * dmr.y);
            red_add_f32(dst + 2, wk * dmr.z);
            red_add_f32(dst + 3, wk * dmr.w);
        }
    }
}

// Zero-atomic CSR slot-grouped B2: count -> cumsum -> scatter -> write-only float4 d_values_w!
extern "C" __global__ __launch_bounds__(256) void pkm_b2_csr_count_kernel(
    const long long* __restrict__ top_idx,
    int* __restrict__ slot_cnt,
    int total_hits
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total_hits) return;
    const int slot = (int)__ldg(top_idx + i);
    atomicAdd(slot_cnt + slot, 1);
}

extern "C" __global__ __launch_bounds__(256) void pkm_b2_csr_scatter_kernel(
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    int* __restrict__ slot_cursor,
    int* __restrict__ csr_tok,
    float* __restrict__ csr_w,
    int total_hits,
    int K_top
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total_hits) return;
    const int slot = (int)__ldg(top_idx + i);
    const int pos = atomicAdd(slot_cursor + slot, 1);
    csr_tok[pos] = (K_top == 8) ? (i >> 3) : (i / K_top);
    csr_w[pos] = __ldg(attn_w + i);
}

extern "C" __global__ __launch_bounds__(1024) void pkm_b2_csr_scan_kernel(
    const int* __restrict__ slot_cnt,
    int* __restrict__ csr_offsets,
    int* __restrict__ slot_cursor,
    int* __restrict__ num_hot_chunks,
    int M
) {
    __shared__ int sh_warp[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        num_hot_chunks[0] = 0;
    }
    int carry = 0;
    for (int base = 0; base < M; base += 1024) {
        const int idx = base + tid;
        const int v = (idx < M) ? __ldg(slot_cnt + idx) : 0;
        int incl = v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, incl, off);
            if (lane >= off) incl += up;
        }
        if (lane == 31) sh_warp[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            int wv = sh_warp[lane];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += up;
            }
            sh_warp[lane] = wv;
        }
        __syncthreads();
        const int excl = carry + ((warp > 0) ? sh_warp[warp - 1] : 0) + (incl - v);
        if (idx < M) {
            csr_offsets[idx] = excl;
            slot_cursor[idx] = excl;
        }
        carry += sh_warp[31];
        __syncthreads();
    }
    if (tid == 0) {
        csr_offsets[M] = carry;
    }
}

// Two-pass zero-straggler CSR slot-grouped B2 (eliminates zero_dvw, 0 atomics for cnt<=32,
// splits hot slots cnt>32 into 32-hit chunks across all SMs with 32x fewer red_add atomics!).
extern "C" __global__ __launch_bounds__(128) void pkm_gather_swiglu_bwd_b2_csr_kernel(
    const int* __restrict__ csr_offsets,
    const int* __restrict__ csr_tok,
    const float* __restrict__ csr_w,
    const float* __restrict__ d_mem_raw,
    float* __restrict__ d_values_w,
    int* __restrict__ hot_chunks,
    int* __restrict__ num_hot_chunks,
    int M,
    int V
) {
    const int slot = blockIdx.x;
    if (slot >= M) return;
    const int tid = threadIdx.x;
    const int start = __ldg(csr_offsets + slot);
    const int end = __ldg(csr_offsets + slot + 1);
    const int cnt = end - start;
    const int V4 = V >> 2;
    float4* out_row = reinterpret_cast<float4*>(d_values_w + (long long)slot * V);

    if (cnt > 32) {
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int d4 = tid; d4 < V4; d4 += 128) {
            out_row[d4] = z;
        }
        if (tid == 0) {
            const int n_ch = (cnt + 31) >> 5;
            const int base_cid = atomicAdd(num_hot_chunks, n_ch);
            for (int c = 0; c < n_ch; ++c) {
                const int p0 = start + (c << 5);
                const int p1 = (p0 + 32 < end) ? (p0 + 32) : end;
                const int off3 = (base_cid + c) * 3;
                hot_chunks[off3 + 0] = slot;
                hot_chunks[off3 + 1] = p0;
                hot_chunks[off3 + 2] = p1;
            }
        }
        return;
    }

    for (int d4 = tid; d4 < V4; d4 += 128) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p = start; p < end; ++p) {
            const float w = __ldg(csr_w + p);
            const int tk = __ldg(csr_tok + p);
            const float4 v = __ldg(reinterpret_cast<const float4*>(d_mem_raw + (long long)tk * V) + d4);
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
        out_row[d4] = acc;
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_gather_swiglu_bwd_b2_hot_kernel(
    const int* __restrict__ hot_chunks,
    const int* __restrict__ num_hot_chunks,
    const int* __restrict__ csr_tok,
    const float* __restrict__ csr_w,
    const float* __restrict__ d_mem_raw,
    float* __restrict__ d_values_w,
    int V
) {
    const int n_chunks = __ldg(num_hot_chunks);
    if (n_chunks == 0) return;
    const int tid = threadIdx.x;
    const int V4 = V >> 2;
    for (int cid = blockIdx.x; cid < n_chunks; cid += gridDim.x) {
        const int off3 = cid * 3;
        const int slot = __ldg(hot_chunks + off3 + 0);
        const int p0 = __ldg(hot_chunks + off3 + 1);
        const int p1 = __ldg(hot_chunks + off3 + 2);
        float* dst_row = d_values_w + (long long)slot * V;
        for (int d4 = tid; d4 < V4; d4 += 128) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int p = p0; p < p1; ++p) {
                const float w = __ldg(csr_w + p);
                const int tk = __ldg(csr_tok + p);
                const float4 v = __ldg(reinterpret_cast<const float4*>(d_mem_raw + (long long)tk * V) + d4);
                acc.x += w * v.x;
                acc.y += w * v.y;
                acc.z += w * v.z;
                acc.w += w * v.w;
            }
            float* dst = dst_row + (d4 << 2);
            red_add_f32(dst + 0, acc.x);
            red_add_f32(dst + 1, acc.y);
            red_add_f32(dst + 2, acc.z);
            red_add_f32(dst + 3, acc.w);
        }
    }
}

// ===========================================================================
// 5. pkm_outnorm_gate_res: AnchorRMSNorm(v_out_y) + FP32 门控残差 h + g * normed
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_outnorm_res_fwd_d256_kernel(
    const scalar_t* __restrict__ y_in,
    const float* __restrict__ w_norm,
    const scalar_t* __restrict__ h_in,
    const float* __restrict__ g_in,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd_out,
    int N,
    float init_scale,
    float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 256;
    const float g = g_in[row];

    float y0, y1, y2, y3, y4, y5, y6, y7;
    float h0, h1, h2, h3, h4, h5, h6, h7;
#if USE_BF16
    const uint4 yv = reinterpret_cast<const uint4*>(y_in + base)[lane];
    y0 = __uint_as_float(yv.x << 16); y1 = __uint_as_float(yv.x & 0xFFFF0000u);
    y2 = __uint_as_float(yv.y << 16); y3 = __uint_as_float(yv.y & 0xFFFF0000u);
    y4 = __uint_as_float(yv.z << 16); y5 = __uint_as_float(yv.z & 0xFFFF0000u);
    y6 = __uint_as_float(yv.w << 16); y7 = __uint_as_float(yv.w & 0xFFFF0000u);

    const uint4 hv = reinterpret_cast<const uint4*>(h_in + base)[lane];
    h0 = __uint_as_float(hv.x << 16); h1 = __uint_as_float(hv.x & 0xFFFF0000u);
    h2 = __uint_as_float(hv.y << 16); h3 = __uint_as_float(hv.y & 0xFFFF0000u);
    h4 = __uint_as_float(hv.z << 16); h5 = __uint_as_float(hv.z & 0xFFFF0000u);
    h6 = __uint_as_float(hv.w << 16); h7 = __uint_as_float(hv.w & 0xFFFF0000u);
#else
    const float4 yv0 = reinterpret_cast<const float4*>(y_in + base)[lane * 2];
    const float4 yv1 = reinterpret_cast<const float4*>(y_in + base)[lane * 2 + 1];
    y0 = yv0.x; y1 = yv0.y; y2 = yv0.z; y3 = yv0.w;
    y4 = yv1.x; y5 = yv1.y; y6 = yv1.z; y7 = yv1.w;

    const float4 hv0 = reinterpret_cast<const float4*>(h_in + base)[lane * 2];
    const float4 hv1 = reinterpret_cast<const float4*>(h_in + base)[lane * 2 + 1];
    h0 = hv0.x; h1 = hv0.y; h2 = hv0.z; h3 = hv0.w;
    h4 = hv1.x; h5 = hv1.y; h6 = hv1.z; h7 = hv1.w;
#endif

    float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
             + y4 * y4 + y5 * y5 + y6 * y6 + y7 * y7;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 256.0f) + eps);
    if (lane == 0) {
        rstd_out[row] = r;
    }

    const float4 w0 = reinterpret_cast<const float4*>(w_norm)[lane * 2];
    const float4 w1 = reinterpret_cast<const float4*>(w_norm)[lane * 2 + 1];
    const float gr = g * r;
    const float o0 = h0 + gr * y0 * (init_scale + w0.x);
    const float o1 = h1 + gr * y1 * (init_scale + w0.y);
    const float o2 = h2 + gr * y2 * (init_scale + w0.z);
    const float o3 = h3 + gr * y3 * (init_scale + w0.w);
    const float o4 = h4 + gr * y4 * (init_scale + w1.x);
    const float o5 = h5 + gr * y5 * (init_scale + w1.y);
    const float o6 = h6 + gr * y6 * (init_scale + w1.z);
    const float o7 = h7 + gr * y7 * (init_scale + w1.w);

#if USE_BF16
    uint4 ov;
    ov.x = pack_bf16x2(o0, o1);
    ov.y = pack_bf16x2(o2, o3);
    ov.z = pack_bf16x2(o4, o5);
    ov.w = pack_bf16x2(o6, o7);
    reinterpret_cast<uint4*>(out + base)[lane] = ov;
#else
    reinterpret_cast<float4*>(out + base)[lane * 2] = make_float4(o0, o1, o2, o3);
    reinterpret_cast<float4*>(out + base)[lane * 2 + 1] = make_float4(o4, o5, o6, o7);
#endif
}

extern "C" __global__ __launch_bounds__(128) void pkm_outnorm_res_bwd_d256_kernel(
    const scalar_t* __restrict__ y_in,
    const float* __restrict__ w_norm,
    const float* __restrict__ g_in,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ d_out,
    scalar_t* __restrict__ grad_y,
    float* __restrict__ dw_part,
    float* __restrict__ grad_g,
    int N,
    float init_scale,
    int need_dy,
    int need_dw,
    int need_dg
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4 w0 = reinterpret_cast<const float4*>(w_norm)[lane * 2];
    const float4 w1 = reinterpret_cast<const float4*>(w_norm)[lane * 2 + 1];
    const float gw0 = init_scale + w0.x, gw1 = init_scale + w0.y;
    const float gw2 = init_scale + w0.z, gw3 = init_scale + w0.w;
    const float gw4 = init_scale + w1.x, gw5 = init_scale + w1.y;
    const float gw6 = init_scale + w1.z, gw7 = init_scale + w1.w;

    float dw_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) dw_acc[j] = 0.0f;

    const int stride = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < N; row += stride) {
        const long long base = (long long)row * 256;
        const float r = rstd[row];
        const float g = g_in[row];

        float y0, y1, y2, y3, y4, y5, y6, y7;
        float do0, do1, do2, do3, do4, do5, do6, do7;
#if USE_BF16
        const uint4 yv = reinterpret_cast<const uint4*>(y_in + base)[lane];
        y0 = __uint_as_float(yv.x << 16); y1 = __uint_as_float(yv.x & 0xFFFF0000u);
        y2 = __uint_as_float(yv.y << 16); y3 = __uint_as_float(yv.y & 0xFFFF0000u);
        y4 = __uint_as_float(yv.z << 16); y5 = __uint_as_float(yv.z & 0xFFFF0000u);
        y6 = __uint_as_float(yv.w << 16); y7 = __uint_as_float(yv.w & 0xFFFF0000u);

        const uint4 dov = reinterpret_cast<const uint4*>(d_out + base)[lane];
        do0 = __uint_as_float(dov.x << 16); do1 = __uint_as_float(dov.x & 0xFFFF0000u);
        do2 = __uint_as_float(dov.y << 16); do3 = __uint_as_float(dov.y & 0xFFFF0000u);
        do4 = __uint_as_float(dov.z << 16); do5 = __uint_as_float(dov.z & 0xFFFF0000u);
        do6 = __uint_as_float(dov.w << 16); do7 = __uint_as_float(dov.w & 0xFFFF0000u);
#else
        const float4 yv0 = reinterpret_cast<const float4*>(y_in + base)[lane * 2];
        const float4 yv1 = reinterpret_cast<const float4*>(y_in + base)[lane * 2 + 1];
        y0 = yv0.x; y1 = yv0.y; y2 = yv0.z; y3 = yv0.w;
        y4 = yv1.x; y5 = yv1.y; y6 = yv1.z; y7 = yv1.w;

        const float4 do0v = reinterpret_cast<const float4*>(d_out + base)[lane * 2];
        const float4 do1v = reinterpret_cast<const float4*>(d_out + base)[lane * 2 + 1];
        do0 = do0v.x; do1 = do0v.y; do2 = do0v.z; do3 = do0v.w;
        do4 = do1v.x; do5 = do1v.y; do6 = do1v.z; do7 = do1v.w;
#endif
        const float xh0 = y0 * r, xh1 = y1 * r, xh2 = y2 * r, xh3 = y3 * r;
        const float xh4 = y4 * r, xh5 = y5 * r, xh6 = y6 * r, xh7 = y7 * r;

        // d_g = sum(d_out * x_hat * gw); md = mean(d_out * g * gw * x_hat) = g * d_g / 256!
        float dg_sum = do0 * xh0 * gw0 + do1 * xh1 * gw1 + do2 * xh2 * gw2 + do3 * xh3 * gw3
                     + do4 * xh4 * gw4 + do5 * xh5 * gw5 + do6 * xh6 * gw6 + do7 * xh7 * gw7;
        dg_sum = warp_sum_f32(dg_sum);
        if (need_dg && lane == 0) {
            grad_g[row] = dg_sum;
        }

        if (need_dw) {
            dw_acc[0] += (do0 * g) * xh0; dw_acc[1] += (do1 * g) * xh1;
            dw_acc[2] += (do2 * g) * xh2; dw_acc[3] += (do3 * g) * xh3;
            dw_acc[4] += (do4 * g) * xh4; dw_acc[5] += (do5 * g) * xh5;
            dw_acc[6] += (do6 * g) * xh6; dw_acc[7] += (do7 * g) * xh7;
        }

        if (need_dy) {
            const float md = (g * dg_sum) * (1.0f / 256.0f);
            const float gy0 = r * (do0 * g * gw0 - xh0 * md);
            const float gy1 = r * (do1 * g * gw1 - xh1 * md);
            const float gy2 = r * (do2 * g * gw2 - xh2 * md);
            const float gy3 = r * (do3 * g * gw3 - xh3 * md);
            const float gy4 = r * (do4 * g * gw4 - xh4 * md);
            const float gy5 = r * (do5 * g * gw5 - xh5 * md);
            const float gy6 = r * (do6 * g * gw6 - xh6 * md);
            const float gy7 = r * (do7 * g * gw7 - xh7 * md);
#if USE_BF16
            uint4 gyv;
            gyv.x = pack_bf16x2(gy0, gy1);
            gyv.y = pack_bf16x2(gy2, gy3);
            gyv.z = pack_bf16x2(gy4, gy5);
            gyv.w = pack_bf16x2(gy6, gy7);
            reinterpret_cast<uint4*>(grad_y + base)[lane] = gyv;
#else
            reinterpret_cast<float4*>(grad_y + base)[lane * 2] = make_float4(gy0, gy1, gy2, gy3);
            reinterpret_cast<float4*>(grad_y + base)[lane * 2 + 1] = make_float4(gy4, gy5, gy6, gy7);
#endif
        }
    }

    if (need_dw) {
        __shared__ float sh_red[4][32];
        float* dw_out = dw_part + (long long)blockIdx.x * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh_red[warp][lane] = dw_acc[j];
            __syncthreads();
            if (warp == 0) {
                dw_out[lane * 8 + j] = sh_red[0][lane] + sh_red[1][lane] + sh_red[2][lane] + sh_red[3][lane];
            }
            __syncthreads();
        }
    }
}

// ===========================================================================
// 5b. pkm_outnorm_gate_res D == 512 快路径 (v0.3.0: 0B local spill, 16B 向量化)
// ===========================================================================
extern "C" __global__ __launch_bounds__(128) void pkm_outnorm_res_fwd_d512_kernel(
    const scalar_t* __restrict__ y_in,
    const float* __restrict__ w_norm,
    const scalar_t* __restrict__ h_in,
    const float* __restrict__ g_in,
    scalar_t* __restrict__ out,
    float* __restrict__ rstd_out,
    int N,
    float init_scale,
    float eps
) {
    // 4 warps/block, 1 warp/row, 32 lanes × 16 elems = 512 (0 SMEM, 0 __syncthreads())
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const long long base = (long long)row * 512;
    const float g = g_in[row];

    float y0, y1, y2, y3, y4, y5, y6, y7;
    float y8, y9, y10, y11, y12, y13, y14, y15;
#if USE_BF16
    const uint4 yv0 = reinterpret_cast<const uint4*>(y_in + base)[lane];
    const uint4 yv1 = reinterpret_cast<const uint4*>(y_in + base + 256)[lane];
    y0 = __uint_as_float(yv0.x << 16); y1 = __uint_as_float(yv0.x & 0xFFFF0000u);
    y2 = __uint_as_float(yv0.y << 16); y3 = __uint_as_float(yv0.y & 0xFFFF0000u);
    y4 = __uint_as_float(yv0.z << 16); y5 = __uint_as_float(yv0.z & 0xFFFF0000u);
    y6 = __uint_as_float(yv0.w << 16); y7 = __uint_as_float(yv0.w & 0xFFFF0000u);
    y8 = __uint_as_float(yv1.x << 16); y9 = __uint_as_float(yv1.x & 0xFFFF0000u);
    y10 = __uint_as_float(yv1.y << 16); y11 = __uint_as_float(yv1.y & 0xFFFF0000u);
    y12 = __uint_as_float(yv1.z << 16); y13 = __uint_as_float(yv1.z & 0xFFFF0000u);
    y14 = __uint_as_float(yv1.w << 16); y15 = __uint_as_float(yv1.w & 0xFFFF0000u);
#else
    const float4 yv0 = reinterpret_cast<const float4*>(y_in + base)[lane * 2];
    const float4 yv1 = reinterpret_cast<const float4*>(y_in + base)[lane * 2 + 1];
    const float4 yv2 = reinterpret_cast<const float4*>(y_in + base + 256)[lane * 2];
    const float4 yv3 = reinterpret_cast<const float4*>(y_in + base + 256)[lane * 2 + 1];
    y0 = yv0.x; y1 = yv0.y; y2 = yv0.z; y3 = yv0.w;
    y4 = yv1.x; y5 = yv1.y; y6 = yv1.z; y7 = yv1.w;
    y8 = yv2.x; y9 = yv2.y; y10 = yv2.z; y11 = yv2.w;
    y12 = yv3.x; y13 = yv3.y; y14 = yv3.z; y15 = yv3.w;
#endif

    float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3
             + y4 * y4 + y5 * y5 + y6 * y6 + y7 * y7
             + y8 * y8 + y9 * y9 + y10 * y10 + y11 * y11
             + y12 * y12 + y13 * y13 + y14 * y14 + y15 * y15;
    sq = warp_sum_f32(sq);
    const float r = rsqrtf(sq * (1.0f / 512.0f) + eps);
    if (lane == 0) {
        rstd_out[row] = r;
    }
    const float gr = g * r;

    {
        const float4 w0 = reinterpret_cast<const float4*>(w_norm)[lane * 2];
        const float4 w1 = reinterpret_cast<const float4*>(w_norm)[lane * 2 + 1];
#if USE_BF16
        const uint4 hv = reinterpret_cast<const uint4*>(h_in + base)[lane];
        uint4 ov;
        ov.x = pack_bf16x2(__uint_as_float(hv.x << 16) + gr * y0 * (init_scale + w0.x),
                           __uint_as_float(hv.x & 0xFFFF0000u) + gr * y1 * (init_scale + w0.y));
        ov.y = pack_bf16x2(__uint_as_float(hv.y << 16) + gr * y2 * (init_scale + w0.z),
                           __uint_as_float(hv.y & 0xFFFF0000u) + gr * y3 * (init_scale + w0.w));
        ov.z = pack_bf16x2(__uint_as_float(hv.z << 16) + gr * y4 * (init_scale + w1.x),
                           __uint_as_float(hv.z & 0xFFFF0000u) + gr * y5 * (init_scale + w1.y));
        ov.w = pack_bf16x2(__uint_as_float(hv.w << 16) + gr * y6 * (init_scale + w1.z),
                           __uint_as_float(hv.w & 0xFFFF0000u) + gr * y7 * (init_scale + w1.w));
        reinterpret_cast<uint4*>(out + base)[lane] = ov;
#else
        const float4 hv0 = reinterpret_cast<const float4*>(h_in + base)[lane * 2];
        const float4 hv1 = reinterpret_cast<const float4*>(h_in + base)[lane * 2 + 1];
        reinterpret_cast<float4*>(out + base)[lane * 2] = make_float4(
            hv0.x + gr * y0 * (init_scale + w0.x), hv0.y + gr * y1 * (init_scale + w0.y),
            hv0.z + gr * y2 * (init_scale + w0.z), hv0.w + gr * y3 * (init_scale + w0.w));
        reinterpret_cast<float4*>(out + base)[lane * 2 + 1] = make_float4(
            hv1.x + gr * y4 * (init_scale + w1.x), hv1.y + gr * y5 * (init_scale + w1.y),
            hv1.z + gr * y6 * (init_scale + w1.z), hv1.w + gr * y7 * (init_scale + w1.w));
#endif
    }
    {
        const float4 w2 = reinterpret_cast<const float4*>(w_norm + 256)[lane * 2];
        const float4 w3 = reinterpret_cast<const float4*>(w_norm + 256)[lane * 2 + 1];
#if USE_BF16
        const uint4 hv = reinterpret_cast<const uint4*>(h_in + base + 256)[lane];
        uint4 ov;
        ov.x = pack_bf16x2(__uint_as_float(hv.x << 16) + gr * y8 * (init_scale + w2.x),
                           __uint_as_float(hv.x & 0xFFFF0000u) + gr * y9 * (init_scale + w2.y));
        ov.y = pack_bf16x2(__uint_as_float(hv.y << 16) + gr * y10 * (init_scale + w2.z),
                           __uint_as_float(hv.y & 0xFFFF0000u) + gr * y11 * (init_scale + w2.w));
        ov.z = pack_bf16x2(__uint_as_float(hv.z << 16) + gr * y12 * (init_scale + w3.x),
                           __uint_as_float(hv.z & 0xFFFF0000u) + gr * y13 * (init_scale + w3.y));
        ov.w = pack_bf16x2(__uint_as_float(hv.w << 16) + gr * y14 * (init_scale + w3.z),
                           __uint_as_float(hv.w & 0xFFFF0000u) + gr * y15 * (init_scale + w3.w));
        reinterpret_cast<uint4*>(out + base + 256)[lane] = ov;
#else
        const float4 hv2 = reinterpret_cast<const float4*>(h_in + base + 256)[lane * 2];
        const float4 hv3 = reinterpret_cast<const float4*>(h_in + base + 256)[lane * 2 + 1];
        reinterpret_cast<float4*>(out + base + 256)[lane * 2] = make_float4(
            hv2.x + gr * y8 * (init_scale + w2.x), hv2.y + gr * y9 * (init_scale + w2.y),
            hv2.z + gr * y10 * (init_scale + w2.z), hv2.w + gr * y11 * (init_scale + w2.w));
        reinterpret_cast<float4*>(out + base + 256)[lane * 2 + 1] = make_float4(
            hv3.x + gr * y12 * (init_scale + w3.x), hv3.y + gr * y13 * (init_scale + w3.y),
            hv3.z + gr * y14 * (init_scale + w3.z), hv3.w + gr * y15 * (init_scale + w3.w));
#endif
    }
}

extern "C" __global__ __launch_bounds__(128) void pkm_outnorm_res_bwd_d512_kernel(
    const scalar_t* __restrict__ y_in,
    const float* __restrict__ w_norm,
    const float* __restrict__ g_in,
    const float* __restrict__ rstd,
    const scalar_t* __restrict__ d_out,
    scalar_t* __restrict__ grad_y,
    float* __restrict__ dw_part,
    float* __restrict__ grad_g,
    int N,
    float init_scale,
    int need_dy,
    int need_dw,
    int need_dg
) {
    // 4 warps/block = 128 threads/row, 4 elems/thread -> zero sh_dw, zero bar.sync, zero spill!
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 wv = __ldg(reinterpret_cast<const float4*>(w_norm) + tid);
    const float gw0 = init_scale + wv.x, gw1 = init_scale + wv.y;
    const float gw2 = init_scale + wv.z, gw3 = init_scale + wv.w;
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;

    __shared__ float sh_dg[2][4];

    int iter = 0;
    for (int row = blockIdx.x; row < N; row += gridDim.x, ++iter) {
        const long long base = (long long)row * 512;
        const float r = __ldg(rstd + row);
        const float g = __ldg(g_in + row);

        float y0, y1, y2, y3, do0, do1, do2, do3;
#if USE_BF16
        const uint2 yv = __ldg(reinterpret_cast<const uint2*>(y_in + base) + tid);
        y0 = __uint_as_float(yv.x << 16); y1 = __uint_as_float(yv.x & 0xFFFF0000u);
        y2 = __uint_as_float(yv.y << 16); y3 = __uint_as_float(yv.y & 0xFFFF0000u);
        const uint2 dov = __ldg(reinterpret_cast<const uint2*>(d_out + base) + tid);
        do0 = __uint_as_float(dov.x << 16); do1 = __uint_as_float(dov.x & 0xFFFF0000u);
        do2 = __uint_as_float(dov.y << 16); do3 = __uint_as_float(dov.y & 0xFFFF0000u);
#else
        const float4 yv = __ldg(reinterpret_cast<const float4*>(y_in + base) + tid);
        y0 = yv.x; y1 = yv.y; y2 = yv.z; y3 = yv.w;
        const float4 dov = __ldg(reinterpret_cast<const float4*>(d_out + base) + tid);
        do0 = dov.x; do1 = dov.y; do2 = dov.z; do3 = dov.w;
#endif
        const float xh0 = y0 * r, xh1 = y1 * r, xh2 = y2 * r, xh3 = y3 * r;
        float dg_w = warp_sum_f32(do0 * xh0 * gw0 + do1 * xh1 * gw1 + do2 * xh2 * gw2 + do3 * xh3 * gw3);
        const int par = iter & 1;
        if (lane == 0) sh_dg[par][warp] = dg_w;
        __syncthreads();
        const float dg_sum = sh_dg[par][0] + sh_dg[par][1] + sh_dg[par][2] + sh_dg[par][3];

        if (need_dg && tid == 0) {
            grad_g[row] = dg_sum;
        }
        if (need_dw) {
            dw0 += (do0 * g) * xh0; dw1 += (do1 * g) * xh1;
            dw2 += (do2 * g) * xh2; dw3 += (do3 * g) * xh3;
        }
        if (need_dy) {
            const float md = (g * dg_sum) * (1.0f / 512.0f);
            const float gy0 = r * (do0 * g * gw0 - xh0 * md);
            const float gy1 = r * (do1 * g * gw1 - xh1 * md);
            const float gy2 = r * (do2 * g * gw2 - xh2 * md);
            const float gy3 = r * (do3 * g * gw3 - xh3 * md);
#if USE_BF16
            uint2 gyv;
            gyv.x = pack_bf16x2(gy0, gy1);
            gyv.y = pack_bf16x2(gy2, gy3);
            reinterpret_cast<uint2*>(grad_y + base)[tid] = gyv;
#else
            reinterpret_cast<float4*>(grad_y + base)[tid] = make_float4(gy0, gy1, gy2, gy3);
#endif
        }
    }

    if (need_dw) {
        reinterpret_cast<float4*>(dw_part + (long long)blockIdx.x * 512)[tid] = make_float4(dw0, dw1, dw2, dw3);
    }
}

// ===========================================================================
// 6. pkm_score_route_2level: Fused k-norm + TF32 TC GEMM + 2-level route + Exact sparse bwd
// ===========================================================================
static __device__ __forceinline__ unsigned int pkm_f32_to_tf32_u32(float x) {
#if __CUDA_ARCH__ >= 800
    unsigned int r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}

static __device__ __forceinline__ void pkm_mma_m16n8k8_tf32(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

static __device__ __forceinline__ void pkm_grp4_argmax(float &v, int &idx, int &owner) {
    float ov = __shfl_xor_sync(0xffffffffu, v, 1);
    int oi = __shfl_xor_sync(0xffffffffu, idx, 1);
    int oo = __shfl_xor_sync(0xffffffffu, owner, 1);
    if (ov > v || (ov == v && (oi < idx || (oi == idx && oo < owner)))) { v = ov; idx = oi; owner = oo; }
    ov = __shfl_xor_sync(0xffffffffu, v, 2);
    oi = __shfl_xor_sync(0xffffffffu, idx, 2);
    oo = __shfl_xor_sync(0xffffffffu, owner, 2);
    if (ov > v || (ov == v && (oi < idx || (oi == idx && oo < owner)))) { v = ov; idx = oi; owner = oo; }
}

static __device__ __forceinline__ void pkm_grp4_argmin(float &v, int &idx, int &owner) {
    float ov = __shfl_xor_sync(0xffffffffu, v, 1);
    int oi = __shfl_xor_sync(0xffffffffu, idx, 1);
    int oo = __shfl_xor_sync(0xffffffffu, owner, 1);
    if (ov < v || (ov == v && (oi > idx || (oi == idx && oo < owner)))) { v = ov; idx = oi; owner = oo; }
    ov = __shfl_xor_sync(0xffffffffu, v, 2);
    oi = __shfl_xor_sync(0xffffffffu, idx, 2);
    oo = __shfl_xor_sync(0xffffffffu, owner, 2);
    if (ov < v || (ov == v && (oi > idx || (oi == idx && oo < owner)))) { v = ov; idx = oi; owner = oo; }
}

static __device__ __forceinline__ float pkm_fast_sigmoid_f32(float u) {
    // Valid for |u| <= 12 (score in [-1, 1], scale in [1, 12]): branchless, zero overflow.
    return 1.0f / (1.0f + expf(-u));
}

static __device__ __forceinline__ int pkm_is_nan_f32(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static __device__ __forceinline__ float pkm_safe_score(float r, float scale, float b) {
    const float sv = pkm_fast_sigmoid_f32(r * scale) + b;
    // Bit-level NaN check (immune to --use_fast_math) mapped strictly between neg_inf
    // (-3.402823466e+38f) and any finite score so all-NaN rows still pick valid [0, K) indices.
    return pkm_is_nan_f32(sv) ? -3.0e38f : sv;
}

static __device__ __forceinline__ void pkm_merge_top4_from_8(
    float r0, float r1, float r2, float r3,
    float r4, float r5, float r6, float r7,
    const float* sh_bias,
    int k_base,
    int K,
    float scale,
    int grp,
    int tig,
    float &top_sel,
    int &top_idx,
    float &top_u,
    float &top_s
) {
    const int base_c = tig * 2;
    const float neg_inf = -3.402823466e+38f;
    float sv0 = (k_base + base_c +  0 < K) ? pkm_safe_score(r0, scale, sh_bias[base_c +  0]) : neg_inf;
    float sv1 = (k_base + base_c +  1 < K) ? pkm_safe_score(r1, scale, sh_bias[base_c +  1]) : neg_inf;
    float sv2 = (k_base + base_c +  8 < K) ? pkm_safe_score(r2, scale, sh_bias[base_c +  8]) : neg_inf;
    float sv3 = (k_base + base_c +  9 < K) ? pkm_safe_score(r3, scale, sh_bias[base_c +  9]) : neg_inf;
    float sv4 = (k_base + base_c + 16 < K) ? pkm_safe_score(r4, scale, sh_bias[base_c + 16]) : neg_inf;
    float sv5 = (k_base + base_c + 17 < K) ? pkm_safe_score(r5, scale, sh_bias[base_c + 17]) : neg_inf;
    float sv6 = (k_base + base_c + 24 < K) ? pkm_safe_score(r6, scale, sh_bias[base_c + 24]) : neg_inf;
    float sv7 = (k_base + base_c + 25 < K) ? pkm_safe_score(r7, scale, sh_bias[base_c + 25]) : neg_inf;

    for (int round = 0; round < 4; ++round) {
        float lv = sv0; int lk = k_base + base_c + 0; int lj = 0; float ls = r0;
        if (sv1 > lv || (sv1 == lv && k_base + base_c +  1 < lk)) { lv = sv1; lk = k_base + base_c +  1; lj = 1; ls = r1; }
        if (sv2 > lv || (sv2 == lv && k_base + base_c +  8 < lk)) { lv = sv2; lk = k_base + base_c +  8; lj = 2; ls = r2; }
        if (sv3 > lv || (sv3 == lv && k_base + base_c +  9 < lk)) { lv = sv3; lk = k_base + base_c +  9; lj = 3; ls = r3; }
        if (sv4 > lv || (sv4 == lv && k_base + base_c + 16 < lk)) { lv = sv4; lk = k_base + base_c + 16; lj = 4; ls = r4; }
        if (sv5 > lv || (sv5 == lv && k_base + base_c + 17 < lk)) { lv = sv5; lk = k_base + base_c + 17; lj = 5; ls = r5; }
        if (sv6 > lv || (sv6 == lv && k_base + base_c + 24 < lk)) { lv = sv6; lk = k_base + base_c + 24; lj = 6; ls = r6; }
        if (sv7 > lv || (sv7 == lv && k_base + base_c + 25 < lk)) { lv = sv7; lk = k_base + base_c + 25; lj = 7; ls = r7; }

        float gv = lv; int gk = lk; int go = tig;
        pkm_grp4_argmax(gv, gk, go);
        float mv = top_sel; int mi = top_idx; int mo = tig;
        pkm_grp4_argmin(mv, mi, mo);
        const int better = (gk >= 0 && gk < K) && ((gv > mv) || (gv == mv && gk < mi));
        if (!__any_sync(0xffffffffu, better)) break;
        const float win_s = __shfl_sync(0xffffffffu, ls, (grp << 2) | go);
        if (better && tig == go) {
            if (lj == 0) sv0 = neg_inf;
            else if (lj == 1) sv1 = neg_inf;
            else if (lj == 2) sv2 = neg_inf;
            else if (lj == 3) sv3 = neg_inf;
            else if (lj == 4) sv4 = neg_inf;
            else if (lj == 5) sv5 = neg_inf;
            else if (lj == 6) sv6 = neg_inf;
            else sv7 = neg_inf;
        }
        if (better && tig == mo) {
            top_sel = gv;
            top_idx = gk;
            top_s = win_s;
            top_u = pkm_fast_sigmoid_f32(win_s * scale);
        }
    }
}

static __device__ __forceinline__ void pkm_softand_top4(
    int i1, float u1, float s1,
    int i2, float u2, float s2,
    const float* __restrict__ slot_bias,
    int K,
    int grp,
    int tig,
    int &fin_cidx,
    float &fin_u,
    float &fin_u1,
    float &fin_u2,
    float &fin_s1,
    float &fin_s2
) {
    const int safe_i1 = (i1 >= 0 && i1 < K) ? i1 : 0;
    const int safe_i2 = (i2 >= 0 && i2 < K) ? i2 : 0;
    const int n_slots = K * K;
    float fin_sel = -3.402823466e+38f;
    fin_cidx = 2147483647;
    fin_u = 0.0f; fin_u1 = 0.0f; fin_u2 = 0.0f; fin_s1 = 0.0f; fin_s2 = 0.0f;

    for (int p = 0; p < 4; ++p) {
        const int src = (grp << 2) | p;
        const int p_i1 = __shfl_sync(0xffffffffu, safe_i1, src);
        const float p_u1 = __shfl_sync(0xffffffffu, u1, src);
        const float p_s1 = __shfl_sync(0xffffffffu, s1, src);
        const int cidx = p_i1 * K + safe_i2;
        const float my_u = p_u1 * u2;
        float my_sel = my_u + __ldg(slot_bias + cidx);
        if (pkm_is_nan_f32(my_sel)) my_sel = -3.0e38f;

        for (int round = 0; round < 4; ++round) {
            float gv = my_sel; int gc = cidx; int go = tig;
            pkm_grp4_argmax(gv, gc, go);
            float mv = fin_sel; int mc = fin_cidx; int mo = tig;
            pkm_grp4_argmin(mv, mc, mo);
            const int better = (gc >= 0 && gc < n_slots) && ((gv > mv) || (gv == mv && gc < mc));
            const int w_src = (grp << 2) | go;
            const float wu = __shfl_sync(0xffffffffu, my_u, w_src);
            const float wu2 = __shfl_sync(0xffffffffu, u2, w_src);
            const float ws2 = __shfl_sync(0xffffffffu, s2, w_src);
            if (better && tig == go) {
                my_sel = -3.402823466e+38f;
            }
            if (better && tig == mo) {
                fin_sel = gv;
                fin_cidx = gc;
                fin_u = wu;
                fin_u1 = p_u1;
                fin_u2 = wu2;
                fin_s1 = p_s1;
                fin_s2 = ws2;
            }
        }
    }
    if (fin_cidx < 0 || fin_cidx >= n_slots) fin_cidx = 0;
}

extern "C" __global__ __launch_bounds__(128) void pkm_score_route_2level_fwd_h2d64_kernel(
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ log_scale,
    const float* __restrict__ bias1,
    const float* __restrict__ bias2,
    const float* __restrict__ slot_bias,
    long long* __restrict__ top_idx_out,
    float* __restrict__ attn_w_out,
    float* __restrict__ u1_sel_out,
    float* __restrict__ u2_sel_out,
    float* __restrict__ s1_sel_out,
    float* __restrict__ s2_sel_out,
    float* __restrict__ sum_u_out,
    float* __restrict__ step_k1,
    float* __restrict__ step_k2,
    float* __restrict__ step_slot,
    long long* __restrict__ win_slot,
    int N,
    int K,
    float eps,
    int record_stats
) {
    // 4 warps = 128 threads, BM=64 tokens/block (16 tokens/warp), handles H=2, key_dim=64, K<=192
    __shared__ unsigned int sh_k[32][68];
    __shared__ float sh_bias[32];
    __shared__ float sh_tu0[64][4];
    __shared__ int sh_slot0[64][4];
    __shared__ int sh_h1_i[64][4];
    __shared__ float sh_h1_u[64][4];
    __shared__ float sh_h1_s[64][4];
    __shared__ unsigned int sh_k1[384];
    __shared__ unsigned int sh_k2[384];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int r0_loc = warp * 16 + grp;
    const int r1_loc = r0_loc + 8;
    const int r0 = blockIdx.x * 64 + r0_loc;
    const int r1 = r0 + 8;

    if (record_stats) {
        const int lim = K * 2;
        for (int i = tid; i < lim; i += 128) {
            sh_k1[i] = 0u;
            sh_k2[i] = 0u;
        }
        __syncthreads();
    }

    const float ls_val = __ldg(log_scale);
    const float scale = expf(fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f));

    for (int h = 0; h < 2; ++h) {
        int h2_i0 = 0, h2_i1 = 0;
        float h2_u0 = 0.0f, h2_s0 = 0.0f, h2_u1 = 0.0f, h2_s1 = 0.0f;

        for (int tbl = 0; tbl < 2; ++tbl) {
            const float* q_ptr = ((tbl == 0) ? q1 : q2) + (long long)h * N * 64;
            const float* k_ptr = ((tbl == 0) ? k1 : k2) + (long long)h * K * 64;
            const float* b_ptr = ((tbl == 0) ? bias1 : bias2) + (long long)h * K;

            unsigned int q_reg[8][4];
            const float* q_r0 = (r0 < N) ? (q_ptr + (long long)r0 * 64) : nullptr;
            const float* q_r1 = (r1 < N) ? (q_ptr + (long long)r1 * 64) : nullptr;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int c0 = ks * 8 + tig;
                const int c1 = c0 + 4;
                q_reg[ks][0] = q_r0 ? pkm_f32_to_tf32_u32(__ldg(q_r0 + c0)) : 0u;
                q_reg[ks][1] = q_r1 ? pkm_f32_to_tf32_u32(__ldg(q_r1 + c0)) : 0u;
                q_reg[ks][2] = q_r0 ? pkm_f32_to_tf32_u32(__ldg(q_r0 + c1)) : 0u;
                q_reg[ks][3] = q_r1 ? pkm_f32_to_tf32_u32(__ldg(q_r1 + c1)) : 0u;
            }

            float top_sel0 = -3.402823466e+38f, top_u0 = 0.0f, top_s0 = 0.0f;
            float top_sel1 = -3.402823466e+38f, top_u1 = 0.0f, top_s1 = 0.0f;
            int top_idx0 = 2147483647, top_idx1 = 2147483647;

            for (int k_base = 0; k_base < K; k_base += 32) {
                // Cooperative L2-normalize 32 keys into bank-conflict-free sh_k[32][68] (TF32 bits)
                for (int rk = warp; rk < 32; rk += 4) {
                    const int gk = k_base + rk;
                    float x0 = 0.0f, x1 = 0.0f;
                    if (gk < K) {
                        const float2 kv = __ldg(reinterpret_cast<const float2*>(k_ptr + (long long)gk * 64) + lane);
                        x0 = kv.x; x1 = kv.y;
                    }
                    const float sq = warp_sum_f32(x0 * x0 + x1 * x1);
                    const float nrm = sqrtf(sq);
                    const float inv = (nrm > eps) ? (1.0f / nrm) : (1.0f / eps);
                    sh_k[rk][lane * 2] = pkm_f32_to_tf32_u32(x0 * inv);
                    sh_k[rk][lane * 2 + 1] = pkm_f32_to_tf32_u32(x1 * inv);
                }
                if (tid < 32) {
                    sh_bias[tid] = (k_base + tid < K) ? __ldg(b_ptr + k_base + tid) : -3.402823466e+38f;
                }
                __syncthreads();

                float s[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    const int kr = nt * 8 + grp;
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const unsigned int b0 = sh_k[kr][ks * 8 + tig];
                        const unsigned int b1 = sh_k[kr][ks * 8 + tig + 4];
                        pkm_mma_m16n8k8_tf32(
                            c0, c1, c2, c3,
                            q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                            b0, b1, c0, c1, c2, c3
                        );
                    }
                    s[nt][0] = c0; s[nt][1] = c1; s[nt][2] = c2; s[nt][3] = c3;
                }

                pkm_merge_top4_from_8(
                    s[0][0], s[0][1], s[1][0], s[1][1],
                    s[2][0], s[2][1], s[3][0], s[3][1],
                    sh_bias, k_base, K, scale, grp, tig,
                    top_sel0, top_idx0, top_u0, top_s0
                );
                pkm_merge_top4_from_8(
                    s[0][2], s[0][3], s[1][2], s[1][3],
                    s[2][2], s[2][3], s[3][2], s[3][3],
                    sh_bias, k_base, K, scale, grp, tig,
                    top_sel1, top_idx1, top_u1, top_s1
                );
                __syncthreads();
            }

            if (tbl == 0) {
                sh_h1_i[r0_loc][tig] = top_idx0;
                sh_h1_u[r0_loc][tig] = top_u0;
                sh_h1_s[r0_loc][tig] = top_s0;
                sh_h1_i[r1_loc][tig] = top_idx1;
                sh_h1_u[r1_loc][tig] = top_u1;
                sh_h1_s[r1_loc][tig] = top_s1;
            } else {
                h2_i0 = top_idx0; h2_u0 = top_u0; h2_s0 = top_s0;
                h2_i1 = top_idx1; h2_u1 = top_u1; h2_s1 = top_s1;
            }
        }

        // Level-2 Soft-AND 4x4 -> top-4 for row r0 and row r1
        for (int which = 0; which < 2; ++which) {
            const int r = (which == 0) ? r0 : r1;
            const int r_loc = (which == 0) ? r0_loc : r1_loc;
            const int i1 = sh_h1_i[r_loc][tig];
            const float u1 = sh_h1_u[r_loc][tig];
            const float s1 = sh_h1_s[r_loc][tig];
            const int i2 = (which == 0) ? h2_i0 : h2_i1;
            const float u2 = (which == 0) ? h2_u0 : h2_u1;
            const float s2 = (which == 0) ? h2_s0 : h2_s1;

            int fin_cidx;
            float fin_u, fin_u1, fin_u2, fin_s1, fin_s2;
            pkm_softand_top4(
                i1, u1, s1, i2, u2, s2, slot_bias, K, grp, tig,
                fin_cidx, fin_u, fin_u1, fin_u2, fin_s1, fin_s2
            );

            if (h == 0) {
                if (r < N) {
                    const long long off8 = (long long)r * 8 + tig;
                    top_idx_out[off8] = (long long)fin_cidx;
                    u1_sel_out[off8] = fin_u1;
                    u2_sel_out[off8] = fin_u2;
                    s1_sel_out[off8] = fin_s1;
                    s2_sel_out[off8] = fin_s2;
                    sh_tu0[r_loc][tig] = fin_u;
                    if (record_stats) {
                        sh_slot0[r_loc][tig] = fin_cidx;
                    }
                }
            } else {
                const float tu0 = sh_tu0[r_loc][tig];
                float su = tu0 + fin_u;
                su += __shfl_xor_sync(0xffffffffu, su, 1);
                su += __shfl_xor_sync(0xffffffffu, su, 2);
                if (r < N) {
                    const float inv_su = 1.0f / (su + eps);
                    const long long base8 = (long long)r * 8;
                    const long long off8 = base8 + 4 + tig;
                    top_idx_out[off8] = (long long)fin_cidx;
                    u1_sel_out[off8] = fin_u1;
                    u2_sel_out[off8] = fin_u2;
                    s1_sel_out[off8] = fin_s1;
                    s2_sel_out[off8] = fin_s2;
                    attn_w_out[base8 + tig] = tu0 * inv_su;
                    attn_w_out[off8] = fin_u * inv_su;
                    if (tig == 0) {
                        sum_u_out[r] = su;
                    }
                    if (record_stats) {
                        const int s0 = sh_slot0[r_loc][tig];
                        const int k1_0 = (K == 128) ? (s0 >> 7) : (s0 / K);
                        const int k2_0 = (K == 128) ? (s0 & 127) : (s0 - k1_0 * K);
                        const int k1_1 = (K == 128) ? (fin_cidx >> 7) : (fin_cidx / K);
                        const int k2_1 = (K == 128) ? (fin_cidx & 127) : (fin_cidx - k1_1 * K);
                        atomicAdd(&sh_k1[k1_0], 1u);
                        atomicAdd(&sh_k2[k2_0], 1u);
                        atomicAdd(&sh_k1[K + k1_1], 1u);
                        atomicAdd(&sh_k2[K + k2_1], 1u);
                        red_add_f32(step_slot + s0, 1.0f);
                        red_add_f32(step_slot + fin_cidx, 1.0f);
                        red_add_u64(reinterpret_cast<unsigned long long*>(win_slot + s0), 1ULL);
                        red_add_u64(reinterpret_cast<unsigned long long*>(win_slot + fin_cidx), 1ULL);
                    }
                }
            }
        }
    }

    if (record_stats) {
        __syncthreads();
        const int lim = K * 2;
        for (int i = tid; i < lim; i += 128) {
            const unsigned int c1 = sh_k1[i];
            const unsigned int c2 = sh_k2[i];
            if (c1) red_add_f32(step_k1 + i, (float)c1);
            if (c2) red_add_f32(step_k2 + i, (float)c2);
        }
    }
}

// Exact sparse backward Launch 1: computes dq1/dq2 directly + SMEM-buffered deterministic dk_part + d_ls_part.
// Zero [H, N, K] ds1/ds2 materialization! Zero global atomics! Immune to nnz=4 hot-slot skew!
extern "C" __global__ __launch_bounds__(128) void pkm_score_route_2level_bwd_dq_dk_kernel(
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const long long* __restrict__ top_idx,
    const float* __restrict__ attn_w,
    const float* __restrict__ u1_sel,
    const float* __restrict__ u2_sel,
    const float* __restrict__ s1_sel,
    const float* __restrict__ s2_sel,
    const float* __restrict__ sum_u,
    const float* __restrict__ log_scale,
    const float* __restrict__ d_attn_w,
    float* __restrict__ dq1,
    float* __restrict__ dq2,
    float* __restrict__ dk_part,
    float* __restrict__ d_ls_part,
    int N,
    int K,
    int C,
    float eps,
    int need_dq1,
    int need_dq2,
    int need_dk1,
    int need_dk2,
    int need_ls
) {
    __shared__ float sh_dk[192 * 32];
    __shared__ float sh_inv_nrm[192];
    __shared__ float sh_ls[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = blockIdx.x;
    const int by = blockIdx.y;
    const int d_half = by & 1;
    const int h = (by >> 1) & 1;
    const int tbl = (by >> 2) & 1;
    const int need_dq = (tbl == 0) ? need_dq1 : need_dq2;
    const int need_dk = (tbl == 0) ? need_dk1 : need_dk2;
    const int do_ls = (need_ls && d_half == 0) ? 1 : 0;

    if (!need_dq && !need_dk && !do_ls) return;

    const int col = d_half * 32 + lane;
    const float* k_ptr = (tbl == 0) ? k1 : k2;
    const float* q_ptr = (tbl == 0) ? q1 : q2;
    float* dq_ptr = (tbl == 0) ? dq1 : dq2;

    if (need_dk) {
        const int sz = K * 32;
        for (int i = tid; i < sz; i += 128) {
            sh_dk[i] = 0.0f;
        }
    }
    if (need_dq) {
        for (int ki = warp; ki < K; ki += 4) {
            const float2 kv = __ldg(reinterpret_cast<const float2*>(k_ptr + ((long long)h * K + ki) * 64) + lane);
            const float nrm = sqrtf(warp_sum_f32(kv.x * kv.x + kv.y * kv.y));
            if (lane == 0) {
                sh_inv_nrm[ki] = (nrm > eps) ? (1.0f / nrm) : (1.0f / eps);
            }
        }
    }
    __syncthreads();

    const float ls_val = __ldg(log_scale);
    const float scale = expf(fminf(fmaxf(ls_val, 0.0f), 2.4849066497880004f));
    const float ls_mask = (ls_val >= 0.0f && ls_val <= 2.4849066497880004f) ? 1.0f : 0.0f;

    const int c_start = (int)(((long long)N * c) / C);
    const int c_end = (int)(((long long)N * (c + 1)) / C);
    float d_ls_acc = 0.0f;

    for (int row = c_start + warp; row < c_end; row += 4) {
        const long long off8 = (long long)row * 8;
        int my_ki = 0;
        float my_gs = 0.0f;
        float prod = 0.0f;
        float aw_l = 0.0f;
        float daw_l = 0.0f;
        if (lane < 8) {
            aw_l = __ldg(attn_w + off8 + lane);
            daw_l = __ldg(d_attn_w + off8 + lane);
            prod = aw_l * daw_l;
        }
        prod += __shfl_xor_sync(0xffffffffu, prod, 4);
        prod += __shfl_xor_sync(0xffffffffu, prod, 2);
        prod += __shfl_xor_sync(0xffffffffu, prod, 1);
        const float dot = __shfl_sync(0xffffffffu, prod, 0);

        if (lane < 8 && (lane >> 2) == h) {
            const float inv_s = 1.0f / (__ldg(sum_u + row) + eps);
            const float d_tu = (daw_l - dot) * inv_s;
            const int slot = (int)__ldg(top_idx + off8 + lane);
            const int k1_i = (K == 128) ? (slot >> 7) : (slot / K);
            const int k2_i = (K == 128) ? (slot & 127) : (slot - k1_i * K);
            my_ki = (tbl == 0) ? k1_i : k2_i;
            const float u1 = __ldg(u1_sel + off8 + lane);
            const float u2 = __ldg(u2_sel + off8 + lane);
            my_gs = (tbl == 0)
                ? (d_tu * u2 * u1 * (1.0f - u1) * scale)
                : (d_tu * u1 * u2 * (1.0f - u2) * scale);
            if (do_ls) {
                const float s_sel = (tbl == 0) ? __ldg(s1_sel + off8 + lane) : __ldg(s2_sel + off8 + lane);
                d_ls_acc += my_gs * s_sel * ls_mask;
            }
        }

        const int base_lane = h * 4;
        const int ki0 = __shfl_sync(0xffffffffu, my_ki, base_lane + 0);
        const int ki1 = __shfl_sync(0xffffffffu, my_ki, base_lane + 1);
        const int ki2 = __shfl_sync(0xffffffffu, my_ki, base_lane + 2);
        const int ki3 = __shfl_sync(0xffffffffu, my_ki, base_lane + 3);
        float gs0 = __shfl_sync(0xffffffffu, my_gs, base_lane + 0);
        float gs1 = __shfl_sync(0xffffffffu, my_gs, base_lane + 1);
        float gs2 = __shfl_sync(0xffffffffu, my_gs, base_lane + 2);
        float gs3 = __shfl_sync(0xffffffffu, my_gs, base_lane + 3);

        if (need_dq) {
            const long long k_head_off = (long long)h * K;
            float dq_acc = gs0 * (__ldg(k_ptr + (k_head_off + ki0) * 64 + col) * sh_inv_nrm[ki0]);
            dq_acc += gs1 * (__ldg(k_ptr + (k_head_off + ki1) * 64 + col) * sh_inv_nrm[ki1]);
            dq_acc += gs2 * (__ldg(k_ptr + (k_head_off + ki2) * 64 + col) * sh_inv_nrm[ki2]);
            dq_acc += gs3 * (__ldg(k_ptr + (k_head_off + ki3) * 64 + col) * sh_inv_nrm[ki3]);
            dq_ptr[((long long)h * N + row) * 64 + col] = dq_acc;
        }
        if (need_dk) {
            if (ki1 == ki0) { gs0 += gs1; gs1 = 0.0f; }
            if (ki2 == ki0) { gs0 += gs2; gs2 = 0.0f; }
            else if (ki2 == ki1) { gs1 += gs2; gs2 = 0.0f; }
            if (ki3 == ki0) { gs0 += gs3; gs3 = 0.0f; }
            else if (ki3 == ki1) { gs1 += gs3; gs3 = 0.0f; }
            else if (ki3 == ki2) { gs2 += gs3; gs3 = 0.0f; }
            const float qv = __ldg(q_ptr + ((long long)h * N + row) * 64 + col);
            if (gs0 != 0.0f) atomicAdd(&sh_dk[ki0 * 32 + lane], gs0 * qv);
            if (gs1 != 0.0f) atomicAdd(&sh_dk[ki1 * 32 + lane], gs1 * qv);
            if (gs2 != 0.0f) atomicAdd(&sh_dk[ki2 * 32 + lane], gs2 * qv);
            if (gs3 != 0.0f) atomicAdd(&sh_dk[ki3 * 32 + lane], gs3 * qv);
        }
    }

    if (need_dk) {
        __syncthreads();
        const int th = tbl * 2 + h;
        for (int ki = warp; ki < K; ki += 4) {
            dk_part[(((long long)th * K + ki) * C + c) * 64 + col] = sh_dk[ki * 32 + lane];
        }
    }
    if (do_ls) {
        d_ls_acc = warp_sum_f32(d_ls_acc);
        if (lane == 0) sh_ls[warp] = d_ls_acc;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            d_ls_part[c * 4 + tbl * 2 + h] = sh_ls[0] + sh_ls[1] + sh_ls[2] + sh_ls[3];
        }
    }
}

// Exact sparse backward Launch 2: deterministic dk_part reduce + L2-norm Jacobian + d_log_scale reduce.
extern "C" __global__ __launch_bounds__(128) void pkm_score_route_2level_bwd_dk_finalize_kernel(
    const float* __restrict__ k1,
    const float* __restrict__ k2,
    const float* __restrict__ dk_part,
    const float* __restrict__ d_ls_part,
    float* __restrict__ dk1_out,
    float* __restrict__ dk2_out,
    float* __restrict__ d_log_scale_out,
    int K,
    int C,
    float eps,
    int need_dk1,
    int need_dk2,
    int need_ls
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ki = blockIdx.x * 4 + warp;
    const int by = blockIdx.y;
    const int h = by & 1;
    const int tbl = by >> 1;

    if (need_ls && blockIdx.x == 0 && by == 0 && warp == 0) {
        float acc = 0.0f;
        const int tot = C * 4;
        for (int i = lane; i < tot; i += 32) {
            acc += __ldg(d_ls_part + i);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) {
            d_log_scale_out[0] = acc;
        }
    }

    const int need_dk = (tbl == 0) ? need_dk1 : need_dk2;
    if (!need_dk || ki >= K) return;

    const float* k_ptr = (tbl == 0) ? k1 : k2;
    float* dk_out = (tbl == 0) ? dk1_out : dk2_out;
    const long long part_base = ((long long)by * K + ki) * C * 64;
    float du0 = 0.0f, du1 = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float2 v = __ldg(reinterpret_cast<const float2*>(dk_part + part_base + (long long)c * 64) + lane);
        du0 += v.x;
        du1 += v.y;
    }

    const long long k_off = ((long long)h * K + ki) * 64;
    const float2 kv = __ldg(reinterpret_cast<const float2*>(k_ptr + k_off) + lane);
    const float nrm = sqrtf(warp_sum_f32(kv.x * kv.x + kv.y * kv.y));
    float g0, g1;
    if (nrm > eps) {
        const float inv = 1.0f / nrm;
        const float kn0 = kv.x * inv;
        const float kn1 = kv.y * inv;
        const float dot = warp_sum_f32(du0 * kn0 + du1 * kn1);
        g0 = (du0 - kn0 * dot) * inv;
        g1 = (du1 - kn1 * dot) * inv;
    } else {
        const float inv = 1.0f / eps;
        g0 = du0 * inv;
        g1 = du1 * inv;
    }
    reinterpret_cast<float2*>(dk_out + k_off)[lane] = make_float2(g0, g1);
}
"""

_PKM_FUNC_NAMES = [
    "pkm_reduce_rows_kernel",
    "pkm_prep_fwd_d256_kernel",
    "pkm_prep_fwd_d512_kernel",
    "pkm_prep_fwd_generic_kernel",
    "pkm_prep_bwd_d256_kernel",
    "pkm_prep_bwd_d512_kernel",
    "pkm_prep_bwd_generic_kernel",
    "pkm_center_l2norm_fwd_h2d64_kernel",
    "pkm_center_l2norm_bwd_h2d64_kernel",
    "pkm_route_2level_fwd_h2k128_kernel",
    "pkm_route_2level_fwd_h2k192_kernel",
    "pkm_route_2level_bwd_h2k128_kernel",
    "pkm_route_2level_bwd_h2k192_kernel",
    "pkm_gather_swiglu_fwd_vec4_kernel",
    "pkm_gather_swiglu_fwd_v512_k8_kernel",
    "pkm_gather_swiglu_bwd_b1_vec4_kernel",
    "pkm_gather_swiglu_bwd_b1_v512_k8_kernel",
    "pkm_gather_swiglu_bwd_b2_vec4_kernel",
    "pkm_b2_csr_count_kernel",
    "pkm_b2_csr_scan_kernel",
    "pkm_b2_csr_scatter_kernel",
    "pkm_gather_swiglu_bwd_b2_csr_kernel",
    "pkm_gather_swiglu_bwd_b2_hot_kernel",
    "pkm_outnorm_res_fwd_d256_kernel",
    "pkm_outnorm_res_fwd_d512_kernel",
    "pkm_outnorm_res_bwd_d256_kernel",
    "pkm_outnorm_res_bwd_d512_kernel",
    "pkm_score_route_2level_fwd_h2d64_kernel",
    "pkm_score_route_2level_bwd_dq_dk_kernel",
    "pkm_score_route_2level_bwd_dk_finalize_kernel",
]


def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float32:
        return 0
    raise ValueError(f"NVRTC PKM 融合核仅支持 bfloat16 / float32，得到 {dtype}")


def _get_pkm_module(dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    maj, min_ = _device_cap(device)
    return _load_module("pkm_ops", _PKM_CUDA_SOURCE, _PKM_FUNC_NAMES, _dtype_code(dtype), maj, min_)


def compile_pkm_cuda_offline(
    sm_major: int = 8,
    sm_minor: int = 9,
    *,
    dtype_code: int = 1,
    prefer_cubin: bool = True,
) -> dict[str, Any]:
    """纯 CPU 离线 NVRTC 编译门禁（严禁初始化 CUDA Context，供 CPU 测试校验 sm_89 编译与 PTX 零溢出）。"""
    flags = [f"-DUSE_BF16={int(dtype_code)}", "--use_fast_math"]
    raw, kind, cache_hit, log = _compile_source_offline(
        "pkm_ops_offline",
        _PKM_CUDA_SOURCE,
        sm_major,
        sm_minor,
        flags,
        prefer_cubin=prefer_cubin,
        use_cache=False,
    )
    return {
        "kind": kind,
        "size_bytes": len(raw),
        "cache_hit": cache_hit,
        "log": log,
        "binary": raw,
        "nvrtc_version": _NVRTC_VERSION,
    }


def get_pkm_kernel_info(dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """加载并返回全部 DynPKM NVRTC 核的寄存器、共享内存与局部溢出指标。"""
    if not torch.cuda.is_available():
        return {"available": False}
    dev = torch.device("cuda", torch.cuda.current_device())
    maj, min_ = _device_cap(dev)
    mod = _get_pkm_module(dtype, dev)
    return {
        "available": True,
        "dtype": str(dtype),
        "sm": f"sm_{maj}{min_}",
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "bin_kind": mod["bin_kind"],
        "cache_hit": mod["cache_hit"],
        "kernels": mod["meta"],
        "max_local_spill_bytes": max(k["local_spill_bytes"] for k in mod["meta"].values()),
    }


# ---------------------------------------------------------------------------
# 1. pkm_prep_input_nvrtc
# ---------------------------------------------------------------------------

def _pkm_prep_input_eager(
    h_flat: torch.Tensor,
    dh_flat: torch.Tensor | None,
    w_rg: torch.Tensor,
    b_rg: torch.Tensor | None,
    eps: float = _RMSNORM_DEFAULT_EPS,
    return_h_norm: bool = False,
):
    D = h_flat.shape[-1]
    h_norm_f = F.rms_norm(h_flat.float(), (D,), eps=float(eps))
    delta_f = torch.zeros_like(h_norm_f) if dh_flat is None else dh_flat.float()
    r_in_f = torch.cat([h_norm_f, delta_f], dim=-1)
    r_in_out = r_in_f.to(dtype=h_flat.dtype)
    b_f = b_rg.float() if b_rg is not None else None
    g_f32 = torch.sigmoid(F.linear(r_in_f, w_rg.float(), b_f))
    if return_h_norm:
        return r_in_out, h_norm_f.to(dtype=h_flat.dtype), g_f32
    return r_in_out, g_f32


def _pkm_prep_fwd_impl(
    ctx,
    h_flat: torch.Tensor,
    dh_flat: torch.Tensor | None,
    w_rg: torch.Tensor,
    b_rg: torch.Tensor | None,
    eps: float,
    want_h_norm: bool,
):
    N, D = h_flat.shape
    device = h_flat.device
    x_dtype = h_flat.dtype
    w_dtype = w_rg.dtype
    b_dtype = b_rg.dtype if b_rg is not None else None

    h_c = h_flat if h_flat.is_contiguous() else h_flat.contiguous()
    has_dh = 1 if dh_flat is not None else 0
    if has_dh:
        dh_c = dh_flat if (dh_flat.dtype == x_dtype and dh_flat.is_contiguous()) else dh_flat.to(dtype=x_dtype).contiguous()
        dh_ptr = dh_c.data_ptr()
    else:
        dh_c = None
        dh_ptr = 0

    w_f = w_rg if (w_dtype == torch.float32 and w_rg.is_contiguous()) else w_rg.to(dtype=torch.float32).contiguous()
    has_bias = 1 if b_rg is not None else 0
    if has_bias:
        b_f = b_rg if (b_dtype == torch.float32 and b_rg.is_contiguous()) else b_rg.to(dtype=torch.float32).contiguous()
        b_ptr = b_f.data_ptr()
    else:
        b_f = None
        b_ptr = 0

    r_in_out = torch.empty((N, 2 * D), dtype=x_dtype, device=device)
    h_norm_out = torch.empty((N, D), dtype=x_dtype, device=device) if want_h_norm else None
    g_out = torch.empty((N, 1), dtype=torch.float32, device=device)
    rstd_out = torch.empty((N,), dtype=torch.float32, device=device)

    if N > 0 and D > 0:
        mod = _get_pkm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        hn_ptr = h_norm_out.data_ptr() if want_h_norm else 0
        u64[0].value = h_c.data_ptr()
        u64[1].value = dh_ptr
        u64[2].value = w_f.data_ptr()
        u64[3].value = b_ptr
        u64[4].value = r_in_out.data_ptr()
        u64[5].value = hn_ptr
        u64[6].value = g_out.data_ptr()
        u64[7].value = rstd_out.data_ptr()
        for i in range(8):
            pa[i] = sc.u64_addr[i]

        aligned_16 = (
            (u64[0].value & 15) == 0
            and (not has_dh or (dh_ptr & 15) == 0)
            and (u64[2].value & 15) == 0
            and (u64[4].value & 15) == 0
            and (not want_h_norm or (hn_ptr & 15) == 0)
        )
        if D in (256, 512) and aligned_16:
            i32[0].value = N
            f32[0].value = float(eps)
            i32[1].value = has_dh
            i32[2].value = has_bias
            pa[8] = sc.i32_addr[0]
            pa[9] = sc.f32_addr[0]
            pa[10] = sc.i32_addr[1]
            pa[11] = sc.i32_addr[2]
            fn_name = "pkm_prep_fwd_d256_kernel" if D == 256 else "pkm_prep_fwd_d512_kernel"
            _launch_raw(mod["funcs"][fn_name], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            i32[0].value = N
            i32[1].value = D
            f32[0].value = float(eps)
            i32[2].value = has_dh
            i32[3].value = has_bias
            pa[8] = sc.i32_addr[0]
            pa[9] = sc.i32_addr[1]
            pa[10] = sc.f32_addr[0]
            pa[11] = sc.i32_addr[2]
            pa[12] = sc.i32_addr[3]
            _launch_raw(mod["funcs"]["pkm_prep_fwd_generic_kernel"], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

    ctx.save_for_backward(h_c, dh_c, w_f, rstd_out, g_out)
    ctx.meta = (N, D, x_dtype, w_dtype, b_dtype, has_dh, has_bias, dh_flat.dtype if dh_flat is not None else None)
    if want_h_norm:
        return r_in_out, h_norm_out, g_out
    return r_in_out, g_out


def _pkm_prep_bwd_impl(ctx, d_r_in: torch.Tensor | None, d_h_norm: torch.Tensor | None, d_g: torch.Tensor | None):
    h_c, dh_c, w_f, rstd_out, g_out = ctx.saved_tensors
    N, D, x_dtype, w_dtype, b_dtype, has_dh, has_bias, orig_dh_dtype = ctx.meta
    device = h_c.device

    need_h = ctx.needs_input_grad[0]
    need_dh = bool(has_dh and ctx.needs_input_grad[1])
    need_dw = ctx.needs_input_grad[2]
    need_db = bool(has_bias and ctx.needs_input_grad[3])

    if N == 0 or D == 0:
        gh = torch.zeros_like(h_c) if need_h else None
        gdh = torch.zeros((N, D), dtype=orig_dh_dtype, device=device) if need_dh else None
        gw = torch.zeros((1, 2 * D), dtype=w_dtype, device=device) if need_dw else None
        gb = torch.zeros((1,), dtype=b_dtype, device=device) if need_db else None
        return gh, gdh, gw, gb, None

    if d_r_in is None and d_h_norm is None and d_g is None:
        return None, None, None, None, None
    dr_c = (
        torch.zeros((N, 2 * D), dtype=x_dtype, device=device)
        if d_r_in is None
        else (d_r_in if (d_r_in.dtype == x_dtype and d_r_in.is_contiguous()) else d_r_in.to(dtype=x_dtype).contiguous())
    )
    if d_h_norm is not None:
        dhn_c = d_h_norm if (d_h_norm.dtype == x_dtype and d_h_norm.is_contiguous()) else d_h_norm.to(dtype=x_dtype).contiguous()
        dhn_ptr = dhn_c.data_ptr()
    else:
        dhn_c = None
        dhn_ptr = 0
    dg_c = (
        torch.zeros((N, 1), dtype=torch.float32, device=device)
        if d_g is None
        else (d_g if (d_g.dtype == torch.float32 and d_g.is_contiguous()) else d_g.to(dtype=torch.float32).contiguous())
    )

    grad_h = torch.empty_like(h_c)
    grad_dh = torch.empty_like(h_c) if need_dh else None

    mod = _get_pkm_module(x_dtype, device)
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    sc = _get_scratch()
    u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

    aligned_16 = (
        (h_c.data_ptr() & 15) == 0
        and (not has_dh or (dh_c.data_ptr() & 15) == 0)
        and (w_f.data_ptr() & 15) == 0
        and (dr_c.data_ptr() & 15) == 0
        and (dhn_c is None or (dhn_ptr & 15) == 0)
        and (grad_h.data_ptr() & 15) == 0
        and (not need_dh or (grad_dh.data_ptr() & 15) == 0)
    )
    use_d256 = (D == 256 and aligned_16)
    use_d512 = (D == 512 and aligned_16)
    sm_cnt = _device_sm_count(device)
    if use_d256:
        n_blocks = max(1, min((N + 3) >> 2, sm_cnt * 4))
        n_part_rows = n_blocks
    elif use_d512:
        n_blocks = max(1, min(N, sm_cnt * 4))
        n_part_rows = n_blocks
    else:
        n_blocks = max(1, min((N + 3) >> 2, sm_cnt * 2))
        n_part_rows = n_blocks * 4

    dw_part = torch.empty((n_part_rows, 2 * D), dtype=torch.float32, device=device) if need_dw else None
    db_part = torch.empty((n_part_rows,), dtype=torch.float32, device=device) if need_db else None

    u64[0].value = h_c.data_ptr()
    u64[1].value = dh_c.data_ptr() if has_dh else 0
    u64[2].value = w_f.data_ptr()
    u64[3].value = rstd_out.data_ptr()
    u64[4].value = g_out.data_ptr()
    u64[5].value = dr_c.data_ptr()
    u64[6].value = dhn_ptr
    u64[7].value = dg_c.data_ptr()
    u64[8].value = grad_h.data_ptr()
    u64[9].value = grad_dh.data_ptr() if need_dh else 0
    u64[10].value = dw_part.data_ptr() if need_dw else 0
    u64[11].value = db_part.data_ptr() if need_db else 0
    for i in range(12):
        pa[i] = sc.u64_addr[i]

    if use_d256 or use_d512:
        i32[0].value = N
        i32[1].value = has_dh
        i32[2].value = 1 if need_dh else 0
        i32[3].value = 1 if need_dw else 0
        i32[4].value = 1 if need_db else 0
        for j in range(5):
            pa[12 + j] = sc.i32_addr[j]
        if use_d256:
            _launch_raw(mod["funcs"]["pkm_prep_bwd_d256_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            _launch_raw(mod["funcs"]["pkm_prep_bwd_d512_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)
    else:
        i32[0].value = N
        i32[1].value = D
        i32[2].value = has_dh
        i32[3].value = 1 if need_dh else 0
        i32[4].value = 1 if need_dw else 0
        i32[5].value = 1 if need_db else 0
        for j in range(6):
            pa[12 + j] = sc.i32_addr[j]
        _launch_raw(mod["funcs"]["pkm_prep_bwd_generic_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)

    gw = None
    gb = None
    if need_dw:
        if n_part_rows == 1:
            gw_f = dw_part.view(1, 2 * D)
            gb_f = db_part.view(1) if need_db else None
        else:
            gw_f = torch.empty((1, 2 * D), dtype=torch.float32, device=device)
            gb_f = torch.empty((1,), dtype=torch.float32, device=device) if need_db else None
            u64[0].value = dw_part.data_ptr()
            u64[1].value = gw_f.data_ptr()
            i32[0].value = n_part_rows
            i32[1].value = 2 * D
            u64[2].value = db_part.data_ptr() if need_db else 0
            u64[3].value = gb_f.data_ptr() if need_db else 0
            i32[2].value = 1 if need_db else 0
            pa[0] = sc.u64_addr[0]
            pa[1] = sc.u64_addr[1]
            pa[2] = sc.i32_addr[0]
            pa[3] = sc.i32_addr[1]
            pa[4] = sc.u64_addr[2]
            pa[5] = sc.u64_addr[3]
            pa[6] = sc.i32_addr[2]
            _launch_raw(mod["funcs"]["pkm_reduce_rows_kernel"], (2 * D + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)
        gw = gw_f if w_dtype == torch.float32 else gw_f.to(dtype=w_dtype)
        if need_db:
            gb = gb_f if b_dtype == torch.float32 else gb_f.to(dtype=b_dtype)
    elif need_db:
        gb_f = db_part.sum(dim=0, keepdim=True)
        gb = gb_f if b_dtype == torch.float32 else gb_f.to(dtype=b_dtype)

    gh_out = grad_h if need_h else None
    gdh_out = (grad_dh if orig_dh_dtype == x_dtype else grad_dh.to(dtype=orig_dh_dtype)) if need_dh else None
    return gh_out, gdh_out, gw, gb, None


class _PKMPrepInputNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_flat, dh_flat, w_rg, b_rg, eps):
        return _pkm_prep_fwd_impl(ctx, h_flat, dh_flat, w_rg, b_rg, eps, False)

    @staticmethod
    def backward(ctx, d_r_in, d_g):
        return _pkm_prep_bwd_impl(ctx, d_r_in, None, d_g)


class _PKMPrepInputWithHNormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h_flat, dh_flat, w_rg, b_rg, eps):
        return _pkm_prep_fwd_impl(ctx, h_flat, dh_flat, w_rg, b_rg, eps, True)

    @staticmethod
    def backward(ctx, d_r_in, d_h_norm, d_g):
        return _pkm_prep_bwd_impl(ctx, d_r_in, d_h_norm, d_g)


def pkm_prep_input_nvrtc(
    h_flat: torch.Tensor,
    dh_flat: torch.Tensor | None,
    w_rg: torch.Tensor,
    b_rg: torch.Tensor | None,
    *,
    eps: float = _RMSNORM_DEFAULT_EPS,
    return_h_norm: bool = False,
    force_eager: bool = False,
):
    """融合 RMSNorm(h) + 拼接 r_in_bf16[N, 2*D] + FP32 sigmoid(read_gate(r_in_f))。
    当 `return_h_norm=True` 时额外直写独立 `[N, D]` `h_norm`（消除 `r_in[:, :D]` 的 `SliceBackward0`），返回 `(r_in, h_norm, g)`。
    """
    if h_flat.ndim != 2:
        raise ValueError(f"h_flat 必须为 2D [N, D]，得到 {tuple(h_flat.shape)}")
    N, D = h_flat.shape
    if dh_flat is not None and dh_flat.shape != (N, D):
        raise ValueError(f"dh_flat 形状必须为 ({N}, {D})，得到 {tuple(dh_flat.shape)}")
    if w_rg.shape != (1, 2 * D):
        raise ValueError(f"w_rg 形状必须为 (1, {2 * D})，得到 {tuple(w_rg.shape)}")
    if b_rg is not None and b_rg.shape != (1,):
        raise ValueError(f"b_rg 形状必须为 (1,)，得到 {tuple(b_rg.shape)}")

    if (
        not force_eager
        and h_flat.is_cuda
        and w_rg.is_cuda
        and (dh_flat is None or dh_flat.is_cuda)
        and (b_rg is None or b_rg.is_cuda)
        and h_flat.dtype in (torch.bfloat16, torch.float32)
    ):
        if return_h_norm:
            return _PKMPrepInputWithHNormNVRTC.apply(h_flat, dh_flat, w_rg, b_rg, float(eps))
        return _PKMPrepInputNVRTC.apply(h_flat, dh_flat, w_rg, b_rg, float(eps))

    return _pkm_prep_input_eager(h_flat, dh_flat, w_rg, b_rg, eps=float(eps), return_h_norm=bool(return_h_norm))


# ---------------------------------------------------------------------------
# 2. pkm_center_l2norm_nvrtc
# ---------------------------------------------------------------------------

def _pkm_center_l2norm_eager(
    q_bf16: torch.Tensor,
    q_mean: torch.Tensor,
    *,
    step_q_sum: torch.Tensor | None = None,
    step_q_cnt: torch.Tensor | None = None,
    record_stats: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, _, key_dim = q_mean.shape
    N = q_bf16.shape[0]
    q_f = q_bf16.float().reshape(N, H, 2, key_dim)
    if record_stats and step_q_sum is not None and step_q_cnt is not None and N > 0:
        with torch.no_grad():
            step_q_sum.add_(q_f.detach().mean(dim=0))
            step_q_cnt.add_(1.0)
    q_c = q_f - q_mean.unsqueeze(0)
    q1 = F.normalize(q_c[:, :, 0, :], dim=-1, eps=float(eps)).transpose(0, 1).contiguous()
    q2 = F.normalize(q_c[:, :, 1, :], dim=-1, eps=float(eps)).transpose(0, 1).contiguous()
    return q1, q2


class _PKMCenterL2NormNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_bf16: torch.Tensor,
        q_mean: torch.Tensor,
        step_q_sum: torch.Tensor | None,
        step_q_cnt: torch.Tensor | None,
        record_stats: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = q_bf16.shape
        H, _, key_dim = q_mean.shape
        N = orig_shape[0]
        device = q_bf16.device
        x_dtype = q_bf16.dtype

        q_c = q_bf16 if q_bf16.is_contiguous() else q_bf16.contiguous()
        qm_f = q_mean if (q_mean.dtype == torch.float32 and q_mean.is_contiguous()) else q_mean.to(dtype=torch.float32).contiguous()

        q1 = torch.empty((H, N, key_dim), dtype=torch.float32, device=device)
        q2 = torch.empty((H, N, key_dim), dtype=torch.float32, device=device)
        inv_nrm1 = torch.empty((H, N), dtype=torch.float32, device=device)
        inv_nrm2 = torch.empty((H, N), dtype=torch.float32, device=device)

        do_stats = 1 if (record_stats and step_q_sum is not None and step_q_cnt is not None) else 0
        if N > 0:
            mod = _get_pkm_module(x_dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = q_c.data_ptr()
            u64[1].value = qm_f.data_ptr()
            u64[2].value = q1.data_ptr()
            u64[3].value = q2.data_ptr()
            u64[4].value = inv_nrm1.data_ptr()
            u64[5].value = inv_nrm2.data_ptr()
            u64[6].value = step_q_sum.data_ptr() if do_stats else 0
            u64[7].value = step_q_cnt.data_ptr() if do_stats else 0
            i32[0].value = N
            f32[0].value = float(eps)
            i32[1].value = do_stats
            for i in range(8):
                pa[i] = sc.u64_addr[i]
            pa[8] = sc.i32_addr[0]
            pa[9] = sc.f32_addr[0]
            pa[10] = sc.i32_addr[1]
            grid_x = min(N, _device_sm_count(device) * 4) if do_stats else N
            _launch_raw(mod["funcs"]["pkm_center_l2norm_fwd_h2d64_kernel"], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(q1, q2, inv_nrm1, inv_nrm2)
        ctx.meta = (orig_shape, N, x_dtype)
        return q1, q2

    @staticmethod
    def backward(ctx, dq1: torch.Tensor, dq2: torch.Tensor):
        q1, q2, inv_nrm1, inv_nrm2 = ctx.saved_tensors
        orig_shape, N, x_dtype = ctx.meta
        device = q1.device

        if not ctx.needs_input_grad[0] or (dq1 is None and dq2 is None):
            return None, None, None, None, None, None
        if N == 0:
            return torch.zeros(orig_shape, dtype=x_dtype, device=device), None, None, None, None, None

        dq1_c = (
            torch.zeros_like(q1)
            if dq1 is None
            else (dq1 if (dq1.dtype == torch.float32 and dq1.is_contiguous()) else dq1.to(dtype=torch.float32).contiguous())
        )
        dq2_c = (
            torch.zeros_like(q2)
            if dq2 is None
            else (dq2 if (dq2.dtype == torch.float32 and dq2.is_contiguous()) else dq2.to(dtype=torch.float32).contiguous())
        )
        dq_out = torch.empty(orig_shape, dtype=x_dtype, device=device)

        mod = _get_pkm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = q1.data_ptr()
        u64[1].value = q2.data_ptr()
        u64[2].value = inv_nrm1.data_ptr()
        u64[3].value = inv_nrm2.data_ptr()
        u64[4].value = dq1_c.data_ptr()
        u64[5].value = dq2_c.data_ptr()
        u64[6].value = dq_out.data_ptr()
        i32[0].value = N
        for i in range(7):
            pa[i] = sc.u64_addr[i]
        pa[7] = sc.i32_addr[0]
        _launch_raw(mod["funcs"]["pkm_center_l2norm_bwd_h2d64_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
        return dq_out, None, None, None, None, None


def pkm_center_l2norm_nvrtc(
    q_bf16: torch.Tensor,
    q_mean: torch.Tensor,
    *,
    step_q_sum: torch.Tensor | None = None,
    step_q_cnt: torch.Tensor | None = None,
    record_stats: bool = False,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 query 去中心 + L2 归一化 + 转置输出 `(q1, q2)` 形状 `[H, N, key_dim]` + 可选统计累加。"""
    if q_mean.ndim != 3 or q_mean.shape[1] != 2:
        raise ValueError(f"q_mean 形状必须为 [H, 2, key_dim]，得到 {tuple(q_mean.shape)}")
    H, _, key_dim = q_mean.shape
    if q_bf16.ndim < 2 or q_bf16.numel() != q_bf16.shape[0] * H * 2 * key_dim:
        raise ValueError(f"q_bf16 形状 {tuple(q_bf16.shape)} 与 q_mean {tuple(q_mean.shape)} 不匹配")

    if (
        not force_eager
        and q_bf16.is_cuda
        and q_mean.is_cuda
        and q_bf16.dtype in (torch.bfloat16, torch.float32)
        and H == 2
        and key_dim == 64
        and (not record_stats or (
            (step_q_sum is None or (step_q_sum.is_cuda and step_q_sum.dtype == torch.float32 and step_q_sum.is_contiguous()))
            and (step_q_cnt is None or (step_q_cnt.is_cuda and step_q_cnt.dtype == torch.float32 and step_q_cnt.is_contiguous()))
        ))
    ):
        return _PKMCenterL2NormNVRTC.apply(q_bf16, q_mean, step_q_sum, step_q_cnt, bool(record_stats), float(eps))

    return _pkm_center_l2norm_eager(
        q_bf16, q_mean, step_q_sum=step_q_sum, step_q_cnt=step_q_cnt, record_stats=bool(record_stats), eps=float(eps)
    )


# ---------------------------------------------------------------------------
# 3. pkm_route_2level_nvrtc
# ---------------------------------------------------------------------------

def _pkm_route_2level_eager(
    s1_raw: torch.Tensor,
    s2_raw: torch.Tensor,
    log_scale: torch.Tensor,
    bias1: torch.Tensor,
    bias2: torch.Tensor,
    slot_bias: torch.Tensor,
    *,
    step_k1: torch.Tensor | None = None,
    step_k2: torch.Tensor | None = None,
    step_slot: torch.Tensor | None = None,
    win_slot: torch.Tensor | None = None,
    record_stats: bool = False,
    cand_m: int = 4,
    topk: int = 8,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """严格对齐 src/loop_omni.py:928-965（输入 s1_raw/s2_raw 布局为 [H, N, K]）。"""
    H, N, K = s1_raw.shape
    k_per_head = topk // H
    scale = log_scale.float().clamp(0.0, _LOG_12).exp()
    a1 = torch.sigmoid(s1_raw.transpose(0, 1).float() * scale)  # [N, H, K]
    a2 = torch.sigmoid(s2_raw.transpose(0, 1).float() * scale)  # [N, H, K]

    sel1 = a1 + bias1.float().unsqueeze(0)
    sel2 = a2 + bias2.float().unsqueeze(0)
    _, i1 = torch.topk(sel1, cand_m, dim=-1, sorted=False)
    _, i2 = torch.topk(sel2, cand_m, dim=-1, sorted=False)
    u1 = a1.gather(-1, i1)
    u2 = a2.gather(-1, i2)

    u_cand = (u1.unsqueeze(-1) * u2.unsqueeze(-2)).reshape(N, H, cand_m * cand_m)
    c_idx = (i1.unsqueeze(-1) * K + i2.unsqueeze(-2)).reshape(N, H, cand_m * cand_m)
    sel_cand = u_cand + slot_bias.float()[c_idx]
    _, sel_c = torch.topk(sel_cand, k_per_head, dim=-1, sorted=False)

    top_idx_h = c_idx.gather(-1, sel_c)  # [N, H, k_per_head]
    top_u_h = u_cand.gather(-1, sel_c)
    top_idx = top_idx_h.reshape(N, topk)
    top_u = top_u_h.reshape(N, topk)
    attn_w = top_u / (top_u.sum(dim=-1, keepdim=True) + float(eps))

    if record_stats and N > 0:
        with torch.no_grad():
            flat_slot = top_idx.reshape(-1)
            top_k1 = torch.div(top_idx_h, K, rounding_mode="floor")
            top_k2 = top_idx_h - top_k1 * K
            head_off = torch.arange(H, dtype=torch.long, device=top_idx.device).view(1, H, 1) * K
            flat_k1 = (top_k1 + head_off).reshape(-1)
            flat_k2 = (top_k2 + head_off).reshape(-1)
            ones_f = torch.ones_like(flat_slot, dtype=torch.float32)
            ones_l = torch.ones_like(flat_slot, dtype=torch.long)
            if step_k1 is not None:
                step_k1.scatter_add_(0, flat_k1, ones_f)
            if step_k2 is not None:
                step_k2.scatter_add_(0, flat_k2, ones_f)
            if step_slot is not None:
                step_slot.scatter_add_(0, flat_slot, ones_f)
            if win_slot is not None:
                win_slot.scatter_add_(0, flat_slot, ones_l)

    return top_idx, attn_w


class _PKMRoute2LevelNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        s1_raw: torch.Tensor,
        s2_raw: torch.Tensor,
        log_scale: torch.Tensor,
        bias1: torch.Tensor,
        bias2: torch.Tensor,
        slot_bias: torch.Tensor,
        step_k1: torch.Tensor | None,
        step_k2: torch.Tensor | None,
        step_slot: torch.Tensor | None,
        win_slot: torch.Tensor | None,
        record_stats: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H, N, K = s1_raw.shape
        device = s1_raw.device
        s1_f = s1_raw if (s1_raw.dtype == torch.float32 and s1_raw.is_contiguous() and (s1_raw.data_ptr() & 15) == 0) else s1_raw.to(dtype=torch.float32).contiguous().clone()
        s2_f = s2_raw if (s2_raw.dtype == torch.float32 and s2_raw.is_contiguous() and (s2_raw.data_ptr() & 15) == 0) else s2_raw.to(dtype=torch.float32).contiguous().clone()
        ls_f = log_scale if (log_scale.dtype == torch.float32 and log_scale.is_contiguous()) else log_scale.to(dtype=torch.float32).contiguous()
        b1_f = bias1 if (bias1.dtype == torch.float32 and bias1.is_contiguous() and (bias1.data_ptr() & 15) == 0) else bias1.to(dtype=torch.float32).contiguous().clone()
        b2_f = bias2 if (bias2.dtype == torch.float32 and bias2.is_contiguous() and (bias2.data_ptr() & 15) == 0) else bias2.to(dtype=torch.float32).contiguous().clone()
        sb_f = slot_bias if (slot_bias.dtype == torch.float32 and slot_bias.is_contiguous()) else slot_bias.to(dtype=torch.float32).contiguous()

        top_idx = torch.empty((N, 8), dtype=torch.int64, device=device)
        attn_w = torch.empty((N, 8), dtype=torch.float32, device=device)
        u1_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        u2_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        s1_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        s2_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        sum_u = torch.empty((N,), dtype=torch.float32, device=device)

        do_stats = 1 if (
            record_stats
            and step_k1 is not None
            and step_k2 is not None
            and step_slot is not None
            and win_slot is not None
        ) else 0

        if N > 0:
            mod = _get_pkm_module(torch.float32, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = s1_f.data_ptr()
            u64[1].value = s2_f.data_ptr()
            u64[2].value = ls_f.data_ptr()
            u64[3].value = b1_f.data_ptr()
            u64[4].value = b2_f.data_ptr()
            u64[5].value = sb_f.data_ptr()
            u64[6].value = top_idx.data_ptr()
            u64[7].value = attn_w.data_ptr()
            u64[8].value = u1_sel.data_ptr()
            u64[9].value = u2_sel.data_ptr()
            u64[10].value = s1_sel.data_ptr()
            u64[11].value = s2_sel.data_ptr()
            u64[12].value = sum_u.data_ptr()
            u64[13].value = step_k1.data_ptr() if do_stats else 0
            u64[14].value = step_k2.data_ptr() if do_stats else 0
            u64[15].value = step_slot.data_ptr() if do_stats else 0
            u64[16].value = win_slot.data_ptr() if do_stats else 0
            i32[0].value = N
            f32[0].value = float(eps)
            i32[1].value = do_stats
            for i in range(17):
                pa[i] = sc.u64_addr[i]
            pa[17] = sc.i32_addr[0]
            pa[18] = sc.f32_addr[0]
            pa[19] = sc.i32_addr[1]
            grid_x = max(1, min((N + 3) >> 2, _device_sm_count(device) * (6 if do_stats else 8)))
            fn_name = "pkm_route_2level_fwd_h2k128_kernel" if K == 128 else "pkm_route_2level_fwd_h2k192_kernel"
            _launch_raw(mod["funcs"][fn_name], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.mark_non_differentiable(top_idx)
        ctx.save_for_backward(top_idx, attn_w, u1_sel, u2_sel, s1_sel, s2_sel, sum_u, ls_f)
        ctx.meta = (H, N, K, s1_raw.dtype, s2_raw.dtype, log_scale.dtype, float(eps))
        return top_idx, attn_w

    @staticmethod
    def backward(ctx, _grad_top_idx: torch.Tensor | None, d_attn_w: torch.Tensor):
        top_idx, attn_w, u1_sel, u2_sel, s1_sel, s2_sel, sum_u, ls_f = ctx.saved_tensors
        H, N, K, dt_s1, dt_s2, dt_ls, eps = ctx.meta
        device = top_idx.device

        need_s1 = ctx.needs_input_grad[0]
        need_s2 = ctx.needs_input_grad[1]
        need_ls = ctx.needs_input_grad[2]
        if d_attn_w is None or not (need_s1 or need_s2 or need_ls):
            return (None,) * 12

        if N == 0:
            ds1 = torch.zeros((H, 0, K), dtype=dt_s1, device=device) if need_s1 else None
            ds2 = torch.zeros((H, 0, K), dtype=dt_s2, device=device) if need_s2 else None
            dls = torch.zeros_like(ls_f, dtype=dt_ls) if need_ls else None
            return ds1, ds2, dls, None, None, None, None, None, None, None, None, None

        daw_f = d_attn_w if (d_attn_w.dtype == torch.float32 and d_attn_w.is_contiguous()) else d_attn_w.to(dtype=torch.float32).contiguous()
        ds1_f = torch.zeros((H, N, K), dtype=torch.float32, device=device) if need_s1 else None
        ds2_f = torch.zeros((H, N, K), dtype=torch.float32, device=device) if need_s2 else None
        n_blocks = max(1, min((N + 127) >> 7, _device_sm_count(device) * 4))
        dls_part = torch.empty((n_blocks,), dtype=torch.float32, device=device) if need_ls else None

        mod = _get_pkm_module(torch.float32, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = top_idx.data_ptr()
        u64[1].value = attn_w.data_ptr()
        u64[2].value = u1_sel.data_ptr()
        u64[3].value = u2_sel.data_ptr()
        u64[4].value = s1_sel.data_ptr()
        u64[5].value = s2_sel.data_ptr()
        u64[6].value = sum_u.data_ptr()
        u64[7].value = ls_f.data_ptr()
        u64[8].value = daw_f.data_ptr()
        u64[9].value = ds1_f.data_ptr() if need_s1 else 0
        u64[10].value = ds2_f.data_ptr() if need_s2 else 0
        u64[11].value = dls_part.data_ptr() if need_ls else 0
        i32[0].value = N
        f32[0].value = eps
        i32[1].value = 1 if need_s1 else 0
        i32[2].value = 1 if need_s2 else 0
        i32[3].value = 1 if need_ls else 0
        for i in range(12):
            pa[i] = sc.u64_addr[i]
        pa[12] = sc.i32_addr[0]
        pa[13] = sc.f32_addr[0]
        pa[14] = sc.i32_addr[1]
        pa[15] = sc.i32_addr[2]
        pa[16] = sc.i32_addr[3]
        fn_name = "pkm_route_2level_bwd_h2k128_kernel" if K == 128 else "pkm_route_2level_bwd_h2k192_kernel"
        _launch_raw(mod["funcs"][fn_name], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)

        ds1 = (ds1_f if dt_s1 == torch.float32 else ds1_f.to(dtype=dt_s1)) if need_s1 else None
        ds2 = (ds2_f if dt_s2 == torch.float32 else ds2_f.to(dtype=dt_s2)) if need_s2 else None
        dls = (dls_part.sum().reshape(ls_f.shape).to(dtype=dt_ls)) if need_ls else None
        return ds1, ds2, dls, None, None, None, None, None, None, None, None, None


def pkm_route_2level_nvrtc(
    s1_raw: torch.Tensor,
    s2_raw: torch.Tensor,
    log_scale: torch.Tensor,
    bias1: torch.Tensor,
    bias2: torch.Tensor,
    slot_bias: torch.Tensor,
    *,
    step_k1: torch.Tensor | None = None,
    step_k2: torch.Tensor | None = None,
    step_slot: torch.Tensor | None = None,
    win_slot: torch.Tensor | None = None,
    record_stats: bool = False,
    cand_m: int = 4,
    topk: int = 8,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合 DynPKM 两级无辅损均衡路由 + SMEM 统计 + 稀疏反向（输入 s1_raw/s2_raw 形状 `[H, N, K]`）。"""
    if s1_raw.ndim != 3 or s2_raw.shape != s1_raw.shape:
        raise ValueError(f"s1_raw/s2_raw 必须为同形 3D [H, N, K]，得到 {tuple(s1_raw.shape)} / {tuple(s2_raw.shape)}")
    H, _, K = s1_raw.shape
    if bias1.shape != (H, K) or bias2.shape != (H, K):
        raise ValueError(f"bias1/bias2 形状必须为 ({H}, {K})")
    if slot_bias.shape != (K * K,):
        raise ValueError(f"slot_bias 形状必须为 ({K * K},)")
    if topk % H != 0:
        raise ValueError(f"topk ({topk}) 必须整除 H ({H})")

    stats_cuda_ok = (not record_stats) or (
        step_k1 is not None and step_k2 is not None and step_slot is not None and win_slot is not None
        and step_k1.is_cuda and step_k2.is_cuda and step_slot.is_cuda and win_slot.is_cuda
        and step_k1.dtype == torch.float32 and step_k2.dtype == torch.float32
        and step_slot.dtype == torch.float32 and win_slot.dtype == torch.int64
        and step_k1.is_contiguous() and step_k2.is_contiguous()
        and step_slot.is_contiguous() and win_slot.is_contiguous()
    )
    if (
        not force_eager
        and s1_raw.is_cuda
        and s2_raw.is_cuda
        and log_scale.is_cuda
        and bias1.is_cuda
        and bias2.is_cuda
        and slot_bias.is_cuda
        and H == 2
        and K in (128, 192)
        and cand_m == 4
        and topk == 8
        and stats_cuda_ok
    ):
        return _PKMRoute2LevelNVRTC.apply(
            s1_raw, s2_raw, log_scale, bias1, bias2, slot_bias,
            step_k1, step_k2, step_slot, win_slot, bool(record_stats), float(eps),
        )

    return _pkm_route_2level_eager(
        s1_raw, s2_raw, log_scale, bias1, bias2, slot_bias,
        step_k1=step_k1, step_k2=step_k2, step_slot=step_slot, win_slot=win_slot,
        record_stats=bool(record_stats), cand_m=int(cand_m), topk=int(topk), eps=float(eps),
    )


# ---------------------------------------------------------------------------
# 4. pkm_gather_swiglu_nvrtc
# ---------------------------------------------------------------------------

def _pkm_gather_swiglu_eager(
    values_w: torch.Tensor,
    top_idx: torch.Tensor,
    attn_w: torch.Tensor,
    v_gate_out: torch.Tensor,
) -> torch.Tensor:
    vals = F.embedding(top_idx.to(dtype=torch.long), values_w).float()
    mem_raw = torch.einsum("nk,nkd->nd", attn_w.float(), vals)
    return (F.silu(v_gate_out.float()) * mem_raw).to(dtype=v_gate_out.dtype)


class _PKMGatherSwiGLUNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        values_w: torch.Tensor,
        top_idx: torch.Tensor,
        attn_w: torch.Tensor,
        v_gate_out: torch.Tensor,
    ) -> torch.Tensor:
        N, K_top = top_idx.shape
        V = values_w.shape[1]
        device = values_w.device
        x_dtype = v_gate_out.dtype

        vw_f = values_w if (values_w.dtype == torch.float32 and values_w.is_contiguous()) else values_w.to(dtype=torch.float32).contiguous()
        idx_l = top_idx if (top_idx.dtype == torch.int64 and top_idx.is_contiguous()) else top_idx.to(dtype=torch.int64).contiguous()
        aw_f = attn_w if (attn_w.dtype == torch.float32 and attn_w.is_contiguous()) else attn_w.to(dtype=torch.float32).contiguous()
        vg_c = v_gate_out if v_gate_out.is_contiguous() else v_gate_out.contiguous()

        mem_act = torch.empty((N, V), dtype=x_dtype, device=device)
        block_x = min(256, max(32, (((V >> 2) + 31) // 32) * 32))

        if N > 0 and V > 0 and K_top > 0:
            mod = _get_pkm_module(x_dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            use_v512_k8 = (
                V == 512 and K_top == 8
                and (vw_f.data_ptr() & 15) == 0
                and (vg_c.data_ptr() & 15) == 0
                and (mem_act.data_ptr() & 15) == 0
            )
            if use_v512_k8:
                u64[0].value = vw_f.data_ptr()
                u64[1].value = idx_l.data_ptr()
                u64[2].value = aw_f.data_ptr()
                u64[3].value = vg_c.data_ptr()
                u64[4].value = mem_act.data_ptr()
                i32[0].value = N
                for i in range(5):
                    pa[i] = sc.u64_addr[i]
                pa[5] = sc.i32_addr[0]
                _launch_raw(mod["funcs"]["pkm_gather_swiglu_fwd_v512_k8_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                u64[0].value = vw_f.data_ptr()
                u64[1].value = idx_l.data_ptr()
                u64[2].value = aw_f.data_ptr()
                u64[3].value = vg_c.data_ptr()
                u64[4].value = mem_act.data_ptr()
                i32[0].value = N
                i32[1].value = V
                i32[2].value = K_top
                for i in range(5):
                    pa[i] = sc.u64_addr[i]
                pa[5] = sc.i32_addr[0]
                pa[6] = sc.i32_addr[1]
                pa[7] = sc.i32_addr[2]
                _launch_raw(mod["funcs"]["pkm_gather_swiglu_fwd_vec4_kernel"], N, 1, 1, block_x, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(vw_f, idx_l, aw_f, vg_c)
        ctx.meta = (N, V, K_top, x_dtype, values_w.dtype, attn_w.dtype, block_x)
        return mem_act

    @staticmethod
    def backward(ctx, d_mem_act: torch.Tensor):
        vw_f, idx_l, aw_f, vg_c = ctx.saved_tensors
        N, V, K_top, x_dtype, dt_vw, dt_aw, block_x = ctx.meta
        device = vw_f.device

        need_dval = ctx.needs_input_grad[0]
        need_dattn = ctx.needs_input_grad[2]
        need_dvg = ctx.needs_input_grad[3]

        if not (need_dval or need_dattn or need_dvg):
            return None, None, None, None
        if N == 0 or V == 0 or K_top == 0:
            gvw = torch.zeros_like(vw_f, dtype=dt_vw) if need_dval else None
            gaw = torch.zeros_like(aw_f, dtype=dt_aw) if need_dattn else None
            gvg = torch.zeros_like(vg_c) if need_dvg else None
            return gvw, None, gaw, gvg

        dy_c = d_mem_act if (d_mem_act.dtype == x_dtype and d_mem_act.is_contiguous()) else d_mem_act.to(dtype=x_dtype).contiguous()
        d_vg = torch.empty_like(vg_c) if need_dvg else None
        d_mr = torch.empty((N, V), dtype=torch.float32, device=device) if need_dval else None
        d_aw = torch.empty((N, K_top), dtype=torch.float32, device=device) if need_dattn else None

        mod = _get_pkm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr

        # Kernel B1：values_w 常驻 L2，单遍产出 d_v_gate + d_mem_raw + d_attn_w (+ optional CSR slot_cnt 清零)
        M = vw_f.shape[0]
        total_hits = N * K_top
        use_csr = bool(need_dval and total_hits >= max(1, M // 4) and (V & 3) == 0)
        slot_cnt = torch.empty((M,), dtype=torch.int32, device=device) if use_csr else None
        slot_cnt_ptr = slot_cnt.data_ptr() if use_csr else 0

        use_v512_k8 = (
            V == 512 and K_top == 8
            and (vw_f.data_ptr() & 15) == 0
            and (vg_c.data_ptr() & 15) == 0
            and (dy_c.data_ptr() & 15) == 0
            and (not need_dvg or (d_vg.data_ptr() & 15) == 0)
            and (not need_dval or (d_mr.data_ptr() & 15) == 0)
        )
        if use_v512_k8:
            u64[0].value = vw_f.data_ptr()
            u64[1].value = idx_l.data_ptr()
            u64[2].value = aw_f.data_ptr()
            u64[3].value = vg_c.data_ptr()
            u64[4].value = dy_c.data_ptr()
            u64[5].value = d_vg.data_ptr() if need_dvg else 0
            u64[6].value = d_mr.data_ptr() if need_dval else 0
            u64[7].value = d_aw.data_ptr() if need_dattn else 0
            u64[8].value = slot_cnt_ptr
            i32[0].value = N
            i32[1].value = M if use_csr else 0
            i32[2].value = 1 if need_dvg else 0
            i32[3].value = 1 if need_dval else 0
            i32[4].value = 1 if need_dattn else 0
            for i in range(9):
                pa[i] = sc.u64_addr[i]
            for j in range(5):
                pa[9 + j] = sc.i32_addr[j]
            _launch_raw(mod["funcs"]["pkm_gather_swiglu_bwd_b1_v512_k8_kernel"], N, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            u64[0].value = vw_f.data_ptr()
            u64[1].value = idx_l.data_ptr()
            u64[2].value = aw_f.data_ptr()
            u64[3].value = vg_c.data_ptr()
            u64[4].value = dy_c.data_ptr()
            u64[5].value = d_vg.data_ptr() if need_dvg else 0
            u64[6].value = d_mr.data_ptr() if need_dval else 0
            u64[7].value = d_aw.data_ptr() if need_dattn else 0
            u64[8].value = slot_cnt_ptr
            i32[0].value = N
            i32[1].value = V
            i32[2].value = K_top
            i32[3].value = M if use_csr else 0
            i32[4].value = 1 if need_dvg else 0
            i32[5].value = 1 if need_dval else 0
            i32[6].value = 1 if need_dattn else 0
            for i in range(9):
                pa[i] = sc.u64_addr[i]
            for j in range(7):
                pa[9 + j] = sc.i32_addr[j]
            _launch_raw(mod["funcs"]["pkm_gather_swiglu_bwd_b1_vec4_kernel"], N, 1, 1, block_x, 1, 1, stream_ptr, pa)

        # Kernel B2：大批量优先走零原子 CSR 按槽归约（融合 slot_cnt 清零 + 单核 scan 消 zero_/cumsum/clone/zeros！）
        g_vw = None
        if need_dval:
            if use_csr:
                d_vw_f = torch.empty_like(vw_f)
                u64[0].value = idx_l.data_ptr()
                u64[1].value = slot_cnt_ptr
                i32[0].value = total_hits
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.i32_addr[0]
                _launch_raw(mod["funcs"]["pkm_b2_csr_count_kernel"], (total_hits + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)

                csr_offsets = torch.empty((M + 1,), dtype=torch.int32, device=device)
                slot_cursor = torch.empty((M,), dtype=torch.int32, device=device)
                num_hot_chunks = torch.empty((1,), dtype=torch.int32, device=device)
                u64[0].value = slot_cnt_ptr
                u64[1].value = csr_offsets.data_ptr()
                u64[2].value = slot_cursor.data_ptr()
                u64[3].value = num_hot_chunks.data_ptr()
                i32[0].value = M
                for i in range(4):
                    pa[i] = sc.u64_addr[i]
                pa[4] = sc.i32_addr[0]
                _launch_raw(mod["funcs"]["pkm_b2_csr_scan_kernel"], 1, 1, 1, 1024, 1, 1, stream_ptr, pa)

                csr_tok = torch.empty((total_hits,), dtype=torch.int32, device=device)
                csr_w = torch.empty((total_hits,), dtype=torch.float32, device=device)
                u64[0].value = idx_l.data_ptr()
                u64[1].value = aw_f.data_ptr()
                u64[2].value = slot_cursor.data_ptr()
                u64[3].value = csr_tok.data_ptr()
                u64[4].value = csr_w.data_ptr()
                i32[0].value = total_hits
                i32[1].value = K_top
                for i in range(5):
                    pa[i] = sc.u64_addr[i]
                pa[5] = sc.i32_addr[0]
                pa[6] = sc.i32_addr[1]
                _launch_raw(mod["funcs"]["pkm_b2_csr_scatter_kernel"], (total_hits + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)

                max_hot_chunks = (total_hits >> 4) + 1
                hot_chunks = torch.empty((max_hot_chunks * 3,), dtype=torch.int32, device=device)
                u64[0].value = csr_offsets.data_ptr()
                u64[1].value = csr_tok.data_ptr()
                u64[2].value = csr_w.data_ptr()
                u64[3].value = d_mr.data_ptr()
                u64[4].value = d_vw_f.data_ptr()
                u64[5].value = hot_chunks.data_ptr()
                u64[6].value = num_hot_chunks.data_ptr()
                i32[0].value = M
                i32[1].value = V
                for i in range(7):
                    pa[i] = sc.u64_addr[i]
                pa[7] = sc.i32_addr[0]
                pa[8] = sc.i32_addr[1]
                _launch_raw(mod["funcs"]["pkm_gather_swiglu_bwd_b2_csr_kernel"], M, 1, 1, 128, 1, 1, stream_ptr, pa)

                hot_grid = max(1, min(max_hot_chunks, _device_sm_count(device) * 16))
                u64[0].value = hot_chunks.data_ptr()
                u64[1].value = num_hot_chunks.data_ptr()
                u64[2].value = csr_tok.data_ptr()
                u64[3].value = csr_w.data_ptr()
                u64[4].value = d_mr.data_ptr()
                u64[5].value = d_vw_f.data_ptr()
                i32[0].value = V
                for i in range(6):
                    pa[i] = sc.u64_addr[i]
                pa[6] = sc.i32_addr[0]
                _launch_raw(mod["funcs"]["pkm_gather_swiglu_bwd_b2_hot_kernel"], hot_grid, 1, 1, 128, 1, 1, stream_ptr, pa)
            else:
                d_vw_f = torch.zeros_like(vw_f)
                u64[0].value = idx_l.data_ptr()
                u64[1].value = aw_f.data_ptr()
                u64[2].value = d_mr.data_ptr()
                u64[3].value = d_vw_f.data_ptr()
                i32[0].value = N
                i32[1].value = V
                i32[2].value = K_top
                for i in range(4):
                    pa[i] = sc.u64_addr[i]
                pa[4] = sc.i32_addr[0]
                pa[5] = sc.i32_addr[1]
                pa[6] = sc.i32_addr[2]
                _launch_raw(mod["funcs"]["pkm_gather_swiglu_bwd_b2_vec4_kernel"], N, 1, 1, block_x, 1, 1, stream_ptr, pa)
            g_vw = d_vw_f if dt_vw == torch.float32 else d_vw_f.to(dtype=dt_vw)

        g_aw = (d_aw if dt_aw == torch.float32 else d_aw.to(dtype=dt_aw)) if need_dattn else None
        return g_vw, None, g_aw, d_vg


def pkm_gather_swiglu_nvrtc(
    values_w: torch.Tensor,
    top_idx: torch.Tensor,
    attn_w: torch.Tensor,
    v_gate_out: torch.Tensor,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """无 `[N, K_top, V]` 物化加权查表 + SwiGLU 融合核（`silu(v_gate_out) * sum_k attn_w_k * values[top_idx_k]`）。"""
    if values_w.ndim != 2:
        raise ValueError(f"values_w 必须为 2D [M, V]，得到 {tuple(values_w.shape)}")
    if top_idx.ndim != 2 or attn_w.shape != top_idx.shape:
        raise ValueError(f"top_idx 与 attn_w 必须为同形 2D [N, K_top]，得到 {tuple(top_idx.shape)} / {tuple(attn_w.shape)}")
    N, K_top = top_idx.shape
    V = values_w.shape[1]
    if v_gate_out.shape != (N, V):
        raise ValueError(f"v_gate_out 形状必须为 ({N}, {V})，得到 {tuple(v_gate_out.shape)}")

    if (
        not force_eager
        and values_w.is_cuda
        and top_idx.is_cuda
        and attn_w.is_cuda
        and v_gate_out.is_cuda
        and v_gate_out.dtype in (torch.bfloat16, torch.float32)
        and (V % 4 == 0)
        and (1 <= K_top <= 16)
    ):
        return _PKMGatherSwiGLUNVRTC.apply(values_w, top_idx, attn_w, v_gate_out)

    return _pkm_gather_swiglu_eager(values_w, top_idx, attn_w, v_gate_out)


# ---------------------------------------------------------------------------
# 5. pkm_outnorm_gate_res_nvrtc
# ---------------------------------------------------------------------------

def _pkm_outnorm_gate_res_eager(
    v_out_y: torch.Tensor,
    out_norm_w: torch.Tensor,
    h_flat: torch.Tensor,
    g_f32: torch.Tensor,
    *,
    init_scale: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    y_f = v_out_y.float()
    rstd = torch.rsqrt(y_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    normed = y_f * rstd * (float(init_scale) + out_norm_w.float())
    return (h_flat.float() + g_f32.float() * normed).to(dtype=h_flat.dtype)


class _PKMOutNormGateResNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        v_out_y: torch.Tensor,
        out_norm_w: torch.Tensor,
        h_flat: torch.Tensor,
        g_f32: torch.Tensor,
        init_scale: float,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = h_flat.shape
        D = orig_shape[-1]
        N = h_flat.numel() // D
        device = h_flat.device
        x_dtype = h_flat.dtype

        y_c = v_out_y if (v_out_y.dtype == x_dtype and v_out_y.is_contiguous()) else v_out_y.to(dtype=x_dtype).contiguous()
        h_c = h_flat if h_flat.is_contiguous() else h_flat.contiguous()
        w_f = out_norm_w if (out_norm_w.dtype == torch.float32 and out_norm_w.is_contiguous()) else out_norm_w.to(dtype=torch.float32).contiguous()
        g_c = g_f32 if (g_f32.dtype == torch.float32 and g_f32.is_contiguous()) else g_f32.to(dtype=torch.float32).contiguous()

        out = torch.empty_like(h_c)
        rstd = torch.empty((N,), dtype=torch.float32, device=device)

        if N > 0:
            mod = _get_pkm_module(x_dtype, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = y_c.data_ptr()
            u64[1].value = w_f.data_ptr()
            u64[2].value = h_c.data_ptr()
            u64[3].value = g_c.data_ptr()
            u64[4].value = out.data_ptr()
            u64[5].value = rstd.data_ptr()
            i32[0].value = N
            f32[0].value = float(init_scale)
            f32[1].value = float(eps)
            for i in range(6):
                pa[i] = sc.u64_addr[i]
            pa[6] = sc.i32_addr[0]
            pa[7] = sc.f32_addr[0]
            pa[8] = sc.f32_addr[1]
            fn_name = "pkm_outnorm_res_fwd_d256_kernel" if D == 256 else "pkm_outnorm_res_fwd_d512_kernel"
            _launch_raw(mod["funcs"][fn_name], (N + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(y_c, w_f, g_c, rstd)
        ctx.meta = (orig_shape, N, D, x_dtype, v_out_y.dtype, out_norm_w.dtype, g_f32.dtype, g_f32.shape, float(init_scale))
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        y_c, w_f, g_c, rstd = ctx.saved_tensors
        orig_shape, N, D, x_dtype, dt_y, dt_w, dt_g, g_shape, init_scale = ctx.meta
        device = y_c.device

        need_dy = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_dh = ctx.needs_input_grad[2]
        need_dg = ctx.needs_input_grad[3]

        gh = (d_out if d_out.dtype == x_dtype else d_out.to(dtype=x_dtype)) if need_dh else None
        if not (need_dy or need_dw or need_dg):
            return None, None, gh, None, None, None
        if N == 0:
            gy = torch.zeros(orig_shape, dtype=dt_y, device=device) if need_dy else None
            gw = torch.zeros((D,), dtype=dt_w, device=device) if need_dw else None
            gg = torch.zeros(g_shape, dtype=dt_g, device=device) if need_dg else None
            return gy, gw, gh, gg, None, None

        do_c = d_out if (d_out.dtype == x_dtype and d_out.is_contiguous() and (d_out.data_ptr() & 15) == 0) else d_out.to(dtype=x_dtype).contiguous().clone()
        grad_y = torch.empty_like(y_c) if need_dy else None
        grad_g = torch.empty(g_shape, dtype=torch.float32, device=device) if need_dg else None
        sm_cnt = _device_sm_count(device)
        n_blocks = max(1, min((N + 3) >> 2 if D == 256 else N, sm_cnt * 4))
        dw_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dw else None

        mod = _get_pkm_module(x_dtype, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
        u64[0].value = y_c.data_ptr()
        u64[1].value = w_f.data_ptr()
        u64[2].value = g_c.data_ptr()
        u64[3].value = rstd.data_ptr()
        u64[4].value = do_c.data_ptr()
        u64[5].value = grad_y.data_ptr() if need_dy else 0
        u64[6].value = dw_part.data_ptr() if need_dw else 0
        u64[7].value = grad_g.data_ptr() if need_dg else 0
        i32[0].value = N
        f32[0].value = init_scale
        i32[1].value = 1 if need_dy else 0
        i32[2].value = 1 if need_dw else 0
        i32[3].value = 1 if need_dg else 0
        for i in range(8):
            pa[i] = sc.u64_addr[i]
        pa[8] = sc.i32_addr[0]
        pa[9] = sc.f32_addr[0]
        pa[10] = sc.i32_addr[1]
        pa[11] = sc.i32_addr[2]
        pa[12] = sc.i32_addr[3]
        if D == 256:
            _launch_raw(mod["funcs"]["pkm_outnorm_res_bwd_d256_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)
        else:
            _launch_raw(mod["funcs"]["pkm_outnorm_res_bwd_d512_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)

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
                u64[2].value = 0
                u64[3].value = 0
                i32[2].value = 0
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.i32_addr[0]
                pa[3] = sc.i32_addr[1]
                pa[4] = sc.u64_addr[2]
                pa[5] = sc.u64_addr[3]
                pa[6] = sc.i32_addr[2]
                _launch_raw(mod["funcs"]["pkm_reduce_rows_kernel"], (D + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)
            gw = gw_f if dt_w == torch.float32 else gw_f.to(dtype=dt_w)

        gy = (grad_y if dt_y == x_dtype else grad_y.to(dtype=dt_y)) if need_dy else None
        gg = (grad_g if dt_g == torch.float32 else grad_g.to(dtype=dt_g)) if need_dg else None
        return gy, gw, gh, gg, None, None


def _outnorm_gate_res_g_shape_ok(h_flat: torch.Tensor, g_f32: torch.Tensor) -> bool:
    """校验 g_f32 为逐行标量门控（与 CUDA 核按 row in [0, N) 读写严格一致；广播/逐通道回退 eager）。"""
    if h_flat.ndim < 1:
        return False
    D = h_flat.shape[-1]
    if D <= 0:
        return False
    N = h_flat.numel() // D
    if g_f32.numel() != N:
        return False
    if g_f32.shape == (*h_flat.shape[:-1], 1):
        return True
    return N == 1 and g_f32.ndim <= 1


def pkm_outnorm_gate_res_nvrtc(
    v_out_y: torch.Tensor,
    out_norm_w: torch.Tensor,
    h_flat: torch.Tensor,
    g_f32: torch.Tensor,
    *,
    init_scale: float = 1.0,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 AnchorRMSNorm(v_out_y, out_norm_w, init_scale) + FP32 门控残差 (h_flat + g * normed)。"""
    if v_out_y.shape != h_flat.shape:
        raise ValueError(f"v_out_y 与 h_flat 形状必须一致：{tuple(v_out_y.shape)} vs {tuple(h_flat.shape)}")
    D = h_flat.shape[-1]
    if out_norm_w.shape != (D,):
        raise ValueError(f"out_norm_w 形状必须为 ({D},)，得到 {tuple(out_norm_w.shape)}")

    if (
        not force_eager
        and h_flat.is_cuda
        and v_out_y.is_cuda
        and out_norm_w.is_cuda
        and g_f32.is_cuda
        and h_flat.dtype in (torch.bfloat16, torch.float32)
        and D in (256, 512)
        and _outnorm_gate_res_g_shape_ok(h_flat, g_f32)
        and (h_flat.data_ptr() & 15) == 0
        and (v_out_y.data_ptr() & 15) == 0
        and (out_norm_w.data_ptr() & 15) == 0
    ):
        return _PKMOutNormGateResNVRTC.apply(
            v_out_y, out_norm_w, h_flat, g_f32, float(init_scale), float(eps),
        )

    return _pkm_outnorm_gate_res_eager(
        v_out_y, out_norm_w, h_flat, g_f32, init_scale=float(init_scale), eps=float(eps),
    )


# ---------------------------------------------------------------------------
# 6. pkm_score_route_2level_nvrtc
# ---------------------------------------------------------------------------

def _pkm_score_route_2level_eager(
    q1: torch.Tensor,
    q2: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    log_scale: torch.Tensor,
    bias1: torch.Tensor,
    bias2: torch.Tensor,
    slot_bias: torch.Tensor,
    *,
    cand_m: int = 4,
    k_per_head: int = 4,
    step_k1_counts: torch.Tensor | None = None,
    step_k2_counts: torch.Tensor | None = None,
    step_slot_counts: torch.Tensor | None = None,
    window_slot_counts: torch.Tensor | None = None,
    record_stats: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    H, N, _ = q1.shape
    k1_n = F.normalize(k1.float(), dim=-1, eps=float(eps))
    k2_n = F.normalize(k2.float(), dim=-1, eps=float(eps))
    s1_raw = torch.bmm(q1.float(), k1_n.transpose(1, 2))
    s2_raw = torch.bmm(q2.float(), k2_n.transpose(1, 2))
    return _pkm_route_2level_eager(
        s1_raw,
        s2_raw,
        log_scale,
        bias1,
        bias2,
        slot_bias,
        step_k1=step_k1_counts,
        step_k2=step_k2_counts,
        step_slot=step_slot_counts,
        win_slot=window_slot_counts,
        record_stats=bool(record_stats),
        cand_m=int(cand_m),
        topk=int(H * k_per_head),
        eps=float(eps),
    )


class _PKMScoreRoute2LevelNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q1: torch.Tensor,
        q2: torch.Tensor,
        k1: torch.Tensor,
        k2: torch.Tensor,
        log_scale: torch.Tensor,
        bias1: torch.Tensor,
        bias2: torch.Tensor,
        slot_bias: torch.Tensor,
        step_k1: torch.Tensor | None,
        step_k2: torch.Tensor | None,
        step_slot: torch.Tensor | None,
        win_slot: torch.Tensor | None,
        record_stats: bool,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H, N, key_dim = q1.shape
        K = k1.shape[1]
        device = q1.device

        q1_f = q1 if (q1.dtype == torch.float32 and q1.is_contiguous() and (q1.data_ptr() & 7) == 0) else q1.to(dtype=torch.float32).contiguous()
        q2_f = q2 if (q2.dtype == torch.float32 and q2.is_contiguous() and (q2.data_ptr() & 7) == 0) else q2.to(dtype=torch.float32).contiguous()
        k1_f = k1 if (k1.dtype == torch.float32 and k1.is_contiguous() and (k1.data_ptr() & 7) == 0) else k1.to(dtype=torch.float32).contiguous()
        k2_f = k2 if (k2.dtype == torch.float32 and k2.is_contiguous() and (k2.data_ptr() & 7) == 0) else k2.to(dtype=torch.float32).contiguous()
        ls_f = log_scale if (log_scale.dtype == torch.float32 and log_scale.is_contiguous()) else log_scale.to(dtype=torch.float32).contiguous()
        b1_f = bias1 if (bias1.dtype == torch.float32 and bias1.is_contiguous()) else bias1.to(dtype=torch.float32).contiguous()
        b2_f = bias2 if (bias2.dtype == torch.float32 and bias2.is_contiguous()) else bias2.to(dtype=torch.float32).contiguous()
        sb_f = slot_bias if (slot_bias.dtype == torch.float32 and slot_bias.is_contiguous()) else slot_bias.to(dtype=torch.float32).contiguous()

        top_idx = torch.empty((N, 8), dtype=torch.int64, device=device)
        attn_w = torch.empty((N, 8), dtype=torch.float32, device=device)
        u1_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        u2_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        s1_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        s2_sel = torch.empty((N, 8), dtype=torch.float32, device=device)
        sum_u = torch.empty((N,), dtype=torch.float32, device=device)

        do_stats = 1 if (
            record_stats
            and step_k1 is not None
            and step_k2 is not None
            and step_slot is not None
            and win_slot is not None
        ) else 0

        if N > 0:
            mod = _get_pkm_module(torch.float32, device)
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = q1_f.data_ptr()
            u64[1].value = q2_f.data_ptr()
            u64[2].value = k1_f.data_ptr()
            u64[3].value = k2_f.data_ptr()
            u64[4].value = ls_f.data_ptr()
            u64[5].value = b1_f.data_ptr()
            u64[6].value = b2_f.data_ptr()
            u64[7].value = sb_f.data_ptr()
            u64[8].value = top_idx.data_ptr()
            u64[9].value = attn_w.data_ptr()
            u64[10].value = u1_sel.data_ptr()
            u64[11].value = u2_sel.data_ptr()
            u64[12].value = s1_sel.data_ptr()
            u64[13].value = s2_sel.data_ptr()
            u64[14].value = sum_u.data_ptr()
            u64[15].value = step_k1.data_ptr() if do_stats else 0
            u64[16].value = step_k2.data_ptr() if do_stats else 0
            u64[17].value = step_slot.data_ptr() if do_stats else 0
            u64[18].value = win_slot.data_ptr() if do_stats else 0
            i32[0].value = N
            i32[1].value = K
            f32[0].value = float(eps)
            i32[2].value = do_stats
            for i in range(19):
                pa[i] = sc.u64_addr[i]
            pa[19] = sc.i32_addr[0]
            pa[20] = sc.i32_addr[1]
            pa[21] = sc.f32_addr[0]
            pa[22] = sc.i32_addr[2]
            grid_x = (N + 63) >> 6
            _launch_raw(mod["funcs"]["pkm_score_route_2level_fwd_h2d64_kernel"], grid_x, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.mark_non_differentiable(top_idx)
        ctx.save_for_backward(q1_f, q2_f, k1_f, k2_f, top_idx, attn_w, u1_sel, u2_sel, s1_sel, s2_sel, sum_u, ls_f)
        ctx.meta = (H, N, K, key_dim, q1.dtype, q2.dtype, k1.dtype, k2.dtype, log_scale.dtype, log_scale.shape, float(eps))
        return top_idx, attn_w

    @staticmethod
    def backward(ctx, _grad_top_idx: torch.Tensor | None, d_attn_w: torch.Tensor):
        q1_f, q2_f, k1_f, k2_f, top_idx, attn_w, u1_sel, u2_sel, s1_sel, s2_sel, sum_u, ls_f = ctx.saved_tensors
        H, N, K, key_dim, dt_q1, dt_q2, dt_k1, dt_k2, dt_ls, ls_shape, eps = ctx.meta
        device = top_idx.device

        need_q1 = ctx.needs_input_grad[0]
        need_q2 = ctx.needs_input_grad[1]
        need_k1 = ctx.needs_input_grad[2]
        need_k2 = ctx.needs_input_grad[3]
        need_ls = ctx.needs_input_grad[4]
        if d_attn_w is None or not (need_q1 or need_q2 or need_k1 or need_k2 or need_ls):
            return (None,) * 14

        if N == 0:
            return (
                torch.zeros((H, 0, key_dim), dtype=dt_q1, device=device) if need_q1 else None,
                torch.zeros((H, 0, key_dim), dtype=dt_q2, device=device) if need_q2 else None,
                torch.zeros((H, K, key_dim), dtype=dt_k1, device=device) if need_k1 else None,
                torch.zeros((H, K, key_dim), dtype=dt_k2, device=device) if need_k2 else None,
                torch.zeros(ls_shape, dtype=dt_ls, device=device) if need_ls else None,
                None, None, None, None, None, None, None, None, None,
            )

        daw_f = d_attn_w if (d_attn_w.dtype == torch.float32 and d_attn_w.is_contiguous()) else d_attn_w.to(dtype=torch.float32).contiguous()
        dq1_f = torch.empty((H, N, key_dim), dtype=torch.float32, device=device) if need_q1 else None
        dq2_f = torch.empty((H, N, key_dim), dtype=torch.float32, device=device) if need_q2 else None
        dk1_f = torch.empty((H, K, key_dim), dtype=torch.float32, device=device) if need_k1 else None
        dk2_f = torch.empty((H, K, key_dim), dtype=torch.float32, device=device) if need_k2 else None
        dls_f = torch.empty((1,), dtype=torch.float32, device=device) if need_ls else None

        sm_cnt = _device_sm_count(device)
        target_c = 32 if sm_cnt <= 64 else 48
        C = max(1, min((N + 31) >> 5, target_c))
        need_any_dk = need_k1 or need_k2
        dk_part = torch.empty((4, K, C, 64), dtype=torch.float32, device=device) if need_any_dk else None
        dls_part = torch.empty((C * 4,), dtype=torch.float32, device=device) if need_ls else None

        mod = _get_pkm_module(torch.float32, device)
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        sc = _get_scratch()
        u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr

        # Launch 1: sparse dq1/dq2 + deterministic SMEM-buffered dk_part + d_ls_part
        u64[0].value = q1_f.data_ptr()
        u64[1].value = q2_f.data_ptr()
        u64[2].value = k1_f.data_ptr()
        u64[3].value = k2_f.data_ptr()
        u64[4].value = top_idx.data_ptr()
        u64[5].value = attn_w.data_ptr()
        u64[6].value = u1_sel.data_ptr()
        u64[7].value = u2_sel.data_ptr()
        u64[8].value = s1_sel.data_ptr()
        u64[9].value = s2_sel.data_ptr()
        u64[10].value = sum_u.data_ptr()
        u64[11].value = ls_f.data_ptr()
        u64[12].value = daw_f.data_ptr()
        u64[13].value = dq1_f.data_ptr() if need_q1 else 0
        u64[14].value = dq2_f.data_ptr() if need_q2 else 0
        u64[15].value = dk_part.data_ptr() if need_any_dk else 0
        u64[16].value = dls_part.data_ptr() if need_ls else 0
        i32[0].value = N
        i32[1].value = K
        i32[2].value = C
        f32[0].value = eps
        i32[3].value = 1 if need_q1 else 0
        i32[4].value = 1 if need_q2 else 0
        i32[5].value = 1 if need_k1 else 0
        i32[6].value = 1 if need_k2 else 0
        i32[7].value = 1 if need_ls else 0
        for i in range(17):
            pa[i] = sc.u64_addr[i]
        pa[17] = sc.i32_addr[0]
        pa[18] = sc.i32_addr[1]
        pa[19] = sc.i32_addr[2]
        pa[20] = sc.f32_addr[0]
        for j in range(5):
            pa[21 + j] = sc.i32_addr[3 + j]
        _launch_raw(mod["funcs"]["pkm_score_route_2level_bwd_dq_dk_kernel"], C, 8, 1, 128, 1, 1, stream_ptr, pa)

        # Launch 2: deterministic dk_part reduce + L2-norm Jacobian + d_log_scale reduce
        if need_any_dk or need_ls:
            u64[0].value = k1_f.data_ptr()
            u64[1].value = k2_f.data_ptr()
            u64[2].value = dk_part.data_ptr() if need_any_dk else 0
            u64[3].value = dls_part.data_ptr() if need_ls else 0
            u64[4].value = dk1_f.data_ptr() if need_k1 else 0
            u64[5].value = dk2_f.data_ptr() if need_k2 else 0
            u64[6].value = dls_f.data_ptr() if need_ls else 0
            i32[0].value = K
            i32[1].value = C
            f32[0].value = eps
            i32[2].value = 1 if need_k1 else 0
            i32[3].value = 1 if need_k2 else 0
            i32[4].value = 1 if need_ls else 0
            for i in range(7):
                pa[i] = sc.u64_addr[i]
            pa[7] = sc.i32_addr[0]
            pa[8] = sc.i32_addr[1]
            pa[9] = sc.f32_addr[0]
            pa[10] = sc.i32_addr[2]
            pa[11] = sc.i32_addr[3]
            pa[12] = sc.i32_addr[4]
            gx = ((K + 3) >> 2) if need_any_dk else 1
            gy = 4 if need_any_dk else 1
            _launch_raw(mod["funcs"]["pkm_score_route_2level_bwd_dk_finalize_kernel"], gx, gy, 1, 128, 1, 1, stream_ptr, pa)

        dq1 = (dq1_f if dt_q1 == torch.float32 else dq1_f.to(dtype=dt_q1)) if need_q1 else None
        dq2 = (dq2_f if dt_q2 == torch.float32 else dq2_f.to(dtype=dt_q2)) if need_q2 else None
        dk1 = (dk1_f if dt_k1 == torch.float32 else dk1_f.to(dtype=dt_k1)) if need_k1 else None
        dk2 = (dk2_f if dt_k2 == torch.float32 else dk2_f.to(dtype=dt_k2)) if need_k2 else None
        dls = (dls_f.reshape(ls_shape) if dt_ls == torch.float32 else dls_f.reshape(ls_shape).to(dtype=dt_ls)) if need_ls else None
        return dq1, dq2, dk1, dk2, dls, None, None, None, None, None, None, None, None, None


def pkm_score_route_2level_nvrtc(
    q1: torch.Tensor,            # [H, N, key_dim] FP32 (already centered & L2-normed)
    q2: torch.Tensor,            # [H, N, key_dim] FP32
    k1: torch.Tensor,            # [H, K, key_dim] FP32 (raw param; L2-normalized inside!)
    k2: torch.Tensor,            # [H, K, key_dim] FP32
    log_scale: torch.Tensor,     # [] FP32
    bias1: torch.Tensor,         # [H, K] FP32
    bias2: torch.Tensor,         # [H, K] FP32
    slot_bias: torch.Tensor,     # [K*K] FP32
    *,
    cand_m: int = 4,
    k_per_head: int = 4,
    step_k1_counts: torch.Tensor | None = None,
    step_k2_counts: torch.Tensor | None = None,
    step_slot_counts: torch.Tensor | None = None,
    window_slot_counts: torch.Tensor | None = None,
    record_stats: bool = True,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """融合子键 L2-norm + TF32 Tensor Core 评分 + 两级无辅损均衡路由 + SMEM 统计 + 零 `[H,N,K]` 确定性稀疏反向。"""
    if q1.ndim != 3 or q2.shape != q1.shape:
        raise ValueError(f"q1/q2 必须为同形 3D [H, N, key_dim]，得到 {tuple(q1.shape)} / {tuple(q2.shape)}")
    H, _, key_dim = q1.shape
    if k1.ndim != 3 or k2.shape != k1.shape or k1.shape[0] != H or k1.shape[2] != key_dim:
        raise ValueError(f"k1/k2 必须为同形 3D [{H}, K, {key_dim}]，得到 {tuple(k1.shape)} / {tuple(k2.shape)}")
    K = k1.shape[1]
    if bias1.shape != (H, K) or bias2.shape != (H, K):
        raise ValueError(f"bias1/bias2 形状必须为 ({H}, {K})")
    if slot_bias.shape != (K * K,):
        raise ValueError(f"slot_bias 形状必须为 ({K * K},)")
    if log_scale.numel() != 1:
        raise ValueError(f"log_scale 必须为单元素标量张量，得到 {tuple(log_scale.shape)}")

    any_stat = (
        step_k1_counts is not None
        or step_k2_counts is not None
        or step_slot_counts is not None
        or window_slot_counts is not None
    )
    all_stats = (
        step_k1_counts is not None
        and step_k2_counts is not None
        and step_slot_counts is not None
        and window_slot_counts is not None
    )
    stats_cuda_ok = (not record_stats) or (not any_stat) or (
        all_stats
        and step_k1_counts.is_cuda and step_k2_counts.is_cuda
        and step_slot_counts.is_cuda and window_slot_counts.is_cuda
        and step_k1_counts.dtype == torch.float32 and step_k2_counts.dtype == torch.float32
        and step_slot_counts.dtype == torch.float32 and window_slot_counts.dtype == torch.int64
        and step_k1_counts.is_contiguous() and step_k2_counts.is_contiguous()
        and step_slot_counts.is_contiguous() and window_slot_counts.is_contiguous()
        and step_k1_counts.numel() == H * K and step_k2_counts.numel() == H * K
        and step_slot_counts.numel() == K * K and window_slot_counts.numel() == K * K
    )

    if (
        not force_eager
        and q1.is_cuda and q2.is_cuda and k1.is_cuda and k2.is_cuda
        and log_scale.is_cuda and bias1.is_cuda and bias2.is_cuda and slot_bias.is_cuda
        and H == 2 and key_dim == 64 and K in (128, 192)
        and cand_m == 4 and k_per_head == 4
        and stats_cuda_ok
        and _device_cap(q1.device)[0] >= 8
    ):
        return _PKMScoreRoute2LevelNVRTC.apply(
            q1, q2, k1, k2, log_scale, bias1, bias2, slot_bias,
            step_k1_counts, step_k2_counts, step_slot_counts, window_slot_counts,
            bool(record_stats and all_stats), 1e-6,
        )

    return _pkm_score_route_2level_eager(
        q1, q2, k1, k2, log_scale, bias1, bias2, slot_bias,
        cand_m=int(cand_m), k_per_head=int(k_per_head),
        step_k1_counts=step_k1_counts, step_k2_counts=step_k2_counts,
        step_slot_counts=step_slot_counts, window_slot_counts=window_slot_counts,
        record_stats=bool(record_stats), eps=1e-6,
    )


__all__ = [
    "pkm_nvrtc_available",
    "pkm_prep_input_nvrtc",
    "pkm_center_l2norm_nvrtc",
    "pkm_route_2level_nvrtc",
    "pkm_score_route_2level_nvrtc",
    "pkm_gather_swiglu_nvrtc",
    "pkm_outnorm_gate_res_nvrtc",
    "compile_pkm_cuda_offline",
    "get_pkm_kernel_info",
]
