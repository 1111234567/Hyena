# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ KDA（Key-Delta Attention）前/反向递归核函数。

设计要点（严格遵循 NVRTC 通用加速规范）：
- 零第三方运行时依赖：仅使用 Python 标准库 ctypes 加载 torch 自带 / 系统 CUDA 的
  nvrtc64_*.dll 与系统 nvcuda.dll；
- 原生 sm_{major}{minor} .cubin 编译与 SHA-256 原子磁盘缓存（不支持原生时自动
  回退 compute_{major}{minor} .ptx），所有二进制缓冲指针显式声明为 ctypes.c_void_p；
- PyTorch 零拷贝流绑定：直接使用 tensor.data_ptr() 与 current_stream().cuda_stream，
  并在线程局部缓存 CUDA Driver 上下文绑定，防止 PyTorch C++ autograd 工作线程触发 201；
- 确定性免原子归约：一个 warp (32 线程，__launch_bounds__(32)) 负责 (bh, col_blk) 的
  BV=8 列，采用 float2 合并载入 q/k/alpha 至共享内存、无 bank conflict 行交错布局
  (i = u * 4 + g)、__shfl_xor_sync 归约及单核融合 kda_bwd_reduce_kernel，零原子竞争；
- 可配置分块重算（默认 CKPT_STEP=16 for D<=64, 8 for D=128；支持传参 ckpt_step 或
  环境变量 KDA_CKPT_STEP=8 切换至 22.5 KB SMEM 实现 sm_89 4 blocks/SM 单波跑满 128 块），
  块内缓存 sh_delta 消除反向重复 pred_c 扫描，前/反/归约核全部 local_spill_bytes == 0；
- 支持 C3（reset_mask 文档边界状态清零）、C8（init_state / final_state 快照与影子步）
  与 torch.cuda.CUDAGraph；非 CUDA 或非常规 head_dim 自动无缝回退至纯 PyTorch 参考实现。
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
# CUDA Driver API / NVRTC ctypes 封装
# ---------------------------------------------------------------------------

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
CU_SHAREDMEM_CARVEOUT_MAX_SHARED = 100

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
_KERNEL_CACHE: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}
_AUX_KERNEL_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}


class _LaunchScratch:
    """线程私有零分配 cuLaunchKernel 参数槽缓冲。"""

    __slots__ = ("u64", "i32", "f32", "ptrs_arr", "u64_addr", "i32_addr", "f32_addr")

    def __init__(self) -> None:
        self.u64 = [ctypes.c_uint64(0) for _ in range(20)]
        self.i32 = [ctypes.c_int32(0) for _ in range(14)]
        self.f32 = [ctypes.c_float(0.0) for _ in range(4)]
        self.ptrs_arr = (ctypes.c_void_p * 32)()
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


def _find_nvrtc_dll() -> str:
    """定位 nvrtc64_*.dll（优先 PyTorch 内置 CUDA，其次系统 CUDA_PATH）。"""
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates: list[str] = []
    if torch_lib.is_dir():
        candidates.extend(sorted(glob.glob(str(torch_lib / "nvrtc64_*.dll"))))
    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        candidates.extend(sorted(glob.glob(str(Path(cuda_path) / "bin" / "**" / "nvrtc64_*.dll"), recursive=True)))
    candidates.extend(
        sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\**\nvrtc64_*.dll", recursive=True))
    )
    if os.name != "nt":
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
    """纯 CPU 加载 NVRTC 动态库（不调用 cuInit 或 torch.cuda.*，供离线编译门禁复用）。"""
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

        # NVRTC 函数签名（二进制缓冲区一律 c_void_p）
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
    """惰性加载 NVRTC 与 CUDA Driver API，并绑好 ctypes 签名（防 c_char_p 截断）。"""
    global _CUDA_INITIALIZED, _CU_LIB, _CU_LAUNCH
    if _CUDA_INITIALIZED:
        return
    _load_nvrtc_only()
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
        if hasattr(cu, "cuFuncSetAttribute"):
            cu.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            cu.cuFuncSetAttribute.restype = ctypes.c_int
        if hasattr(cu, "cuOccupancyMaxActiveBlocksPerMultiprocessor"):
            cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_size_t,
            ]
            cu.cuOccupancyMaxActiveBlocksPerMultiprocessor.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # gridDim
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # blockDim
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # hStream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.c_void_p,  # extra
        ]
        cu.cuLaunchKernel.restype = ctypes.c_int

        rc = cu.cuInit(0)
        if rc != 0:
            raise RuntimeError(f"cuInit 失败：{rc}")

        # 确保 PyTorch 已初始化设备主上下文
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


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_source_offline(
    source: str,
    sm_major: int,
    sm_minor: int,
    flags: list[str],
    *,
    tag: str = "kda",
    prefer_cubin: bool = True,
    use_cache: bool = True,
) -> tuple[bytes, str, bool, str]:
    """纯 CPU NVRTC 编译（绝不触碰 CUDA Driver/Context），带 SHA-256 原子磁盘缓存。"""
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
    attempts = []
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


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str], *, tag: str = "kda") -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（必要时回退 .ptx），并带原子 SHA-256 磁盘缓存。"""
    _init_cuda_and_nvrtc()
    raw, kind, hit, _ = _compile_source_offline(source, sm_major, sm_minor, flags, tag=tag, prefer_cubin=True, use_cache=True)
    return raw, kind, hit


# ---------------------------------------------------------------------------
# CUDA C++ 核函数源码（严格禁 #define 内放 #pragma unroll；全核零溢出目标）
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef BV
#define BV 8
#endif

#ifndef CKPT_STEP
#define CKPT_STEP 16
#endif

#define WARP_GROUPS 4
#define ROWS_PER_GROUP (HEAD_DIM / WARP_GROUPS)
#define FWD_TILE (CKPT_STEP < 8 ? CKPT_STEP : 8)

static __device__ __forceinline__ float warp_sum_groups(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

static __device__ __forceinline__ float warp_sum_cols(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

static __device__ __forceinline__ void load_vec_f2(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int tid
) {
#if HEAD_DIM == 64
    reinterpret_cast<float2*>(dst)[tid] = reinterpret_cast<const float2*>(src)[tid];
#else
    #pragma unroll
    for (int idx = tid; idx < (HEAD_DIM / 2); idx += 32) {
        reinterpret_cast<float2*>(dst)[idx] = reinterpret_cast<const float2*>(src)[idx];
    }
#endif
}

extern "C" __global__ __launch_bounds__(32) void kda_fwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ init_state,
    float* __restrict__ out,
    float* __restrict__ S_ckpt,
    float* __restrict__ final_state,
    int B,
    int H,
    int T,
    int DV,
    int n_chunks,
    int has_init_state,
    int has_final_state,
    int has_reset
) {
    __shared__ float sh_q[FWD_TILE][HEAD_DIM];
    __shared__ float sh_k[FWD_TILE][HEAD_DIM];
    __shared__ float sh_a[FWD_TILE][HEAD_DIM];
    __shared__ float sh_v[FWD_TILE][BV];
    __shared__ float sh_beta[FWD_TILE];
    __shared__ float sh_mask[FWD_TILE];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int c = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + c;
    const bool valid_col = (col < DV);
    const int b = bh / H;
    (void)B;

    float s[ROWS_PER_GROUP];
    if (has_init_state && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            s[u] = init_state[state_base + (long long)i * DV + col];
        }
    } else {
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            s[u] = 0.0f;
        }
    }

    for (int chunk_idx = 0; chunk_idx < n_chunks; ++chunk_idx) {
        const int c_t0 = chunk_idx * CKPT_STEP;
        const int c_t1 = min(T, c_t0 + CKPT_STEP);

        if (valid_col) {
            const long long ck_base = ((long long)bh * n_chunks + chunk_idx) * HEAD_DIM * DV;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                S_ckpt[ck_base + (long long)i * DV + col] = s[u];
            }
        }

        // 以 FWD_TILE<=8 子块预载 SMEM：隐藏访存延迟的同时将 SMEM 压至 ~6.4 KB（13 blks/SM 无尾波）
        for (int t0 = c_t0; t0 < c_t1; t0 += FWD_TILE) {
            const int L = min(FWD_TILE, c_t1 - t0);
            for (int tau = 0; tau < L; ++tau) {
                const int t = t0 + tau;
                const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
                load_vec_f2(sh_q[tau], q + tk_base, tid);
                load_vec_f2(sh_k[tau], k + tk_base, tid);
                load_vec_f2(sh_a[tau], alpha + tk_base, tid);
            }
            for (int tau = g; tau < L; tau += WARP_GROUPS) {
                const int t = t0 + tau;
                const long long tv_base = ((long long)bh * T + t) * DV;
                sh_v[tau][c] = valid_col ? v[tv_base + col] : 0.0f;
            }
            if (tid < L) {
                const int t = t0 + tid;
                sh_beta[tid] = beta[(long long)bh * T + t];
                const bool do_reset = has_reset ? (reset_mask[(long long)b * T + t] != 0) : false;
                sh_mask[tid] = do_reset ? 0.0f : 1.0f;
            }
            __syncwarp();

            for (int tau = 0; tau < L; ++tau) {
                const int t = t0 + tau;
                const float mask_t = sh_mask[tau];
                const float v_c = sh_v[tau][c];
                const float beta_t = sh_beta[tau];

                float dot_k = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    const float a_i = sh_a[tau][i];
                    const float k_i = sh_k[tau][i];
                    const float s_dec = mask_t * a_i * s[u];
                    s[u] = s_dec;
                    dot_k += s_dec * k_i;
                }
                const float pred_c = warp_sum_groups(dot_k);
                const float beta_delta_c = beta_t * (v_c - pred_c);

                float dot_q = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    const float k_i = sh_k[tau][i];
                    const float q_i = sh_q[tau][i];
                    const float s_new = s[u] + beta_delta_c * k_i;
                    s[u] = s_new;
                    dot_q += s_new * q_i;
                }
                const float out_c = warp_sum_groups(dot_q);
                if (g == 0 && valid_col) {
                    const long long tv_base = ((long long)bh * T + t) * DV;
                    out[tv_base + col] = out_c;
                }
            }
            __syncwarp();
        }
    }

    if (has_final_state && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            final_state[state_base + (long long)i * DV + col] = s[u];
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void kda_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ S_ckpt,
    const float* __restrict__ d_out,
    const float* __restrict__ d_final_state,
    float* __restrict__ dq_out,
    float* __restrict__ dk_out,
    float* __restrict__ dv,
    float* __restrict__ dalpha_out,
    float* __restrict__ dbeta_out,
    float* __restrict__ d_init_state,
    int B,
    int H,
    int T,
    int DV,
    int n_chunks,
    int n_col_blks,
    int has_d_final,
    int has_d_init,
    int has_reset,
    int use_atomic
) {
    // 压缩 SMEM 至 19,200 B (18.75 KiB @ D=64, CKPT_STEP=8) -> sm_89 提升至 5 blocks/SM!
    // sh_delta 阶段 1 预载 v、原地覆写 delta；beta / mask / d_out 走零 SMEM 寄存器 + __shfl_sync 预载
    __shared__ float sh_S[CKPT_STEP][HEAD_DIM][BV];
    __shared__ float sh_k[CKPT_STEP][HEAD_DIM];
    __shared__ float sh_q_cur[HEAD_DIM];
    __shared__ float sh_a_cur[HEAD_DIM];
    __shared__ float sh_delta[CKPT_STEP][BV];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int c = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + c;
    const bool valid_col = (col < DV);
    const int b = bh / H;
    (void)B;

    float ds[ROWS_PER_GROUP];
    if (has_d_final && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            ds[u] = d_final_state[state_base + (long long)i * DV + col];
        }
    } else {
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            ds[u] = 0.0f;
        }
    }

    for (int chunk_idx = n_chunks - 1; chunk_idx >= 0; --chunk_idx) {
        const int t0 = chunk_idx * CKPT_STEP;
        const int t1 = min(T, t0 + CKPT_STEP);
        const int L = t1 - t0;

        // 0. 预载整块 k 至 SMEM，v 至 sh_delta，beta / mask / d_out 至寄存器（全局内存每拍仅读 1 次）
        for (int tau = 0; tau < L; ++tau) {
            const int t = t0 + tau;
            const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
            load_vec_f2(sh_k[tau], k + tk_base, tid);
        }
        for (int tau = g; tau < L; tau += WARP_GROUPS) {
            const int t = t0 + tau;
            const long long tv_base = ((long long)bh * T + t) * DV;
            sh_delta[tau][c] = valid_col ? v[tv_base + col] : 0.0f;
        }
        const float my_beta = (tid < L) ? beta[(long long)bh * T + (t0 + tid)] : 0.0f;
        const float my_mask = (tid < L && has_reset && (reset_mask[(long long)b * T + (t0 + tid)] != 0))
            ? 0.0f : 1.0f;

        float reg_do0 = (g < L && valid_col) ? d_out[((long long)bh * T + (t0 + g)) * DV + col] : 0.0f;
#if CKPT_STEP > 4
        float reg_do1 = ((g + 4) < L && valid_col) ? d_out[((long long)bh * T + (t0 + g + 4)) * DV + col] : 0.0f;
#endif
#if CKPT_STEP > 8
        float reg_do2 = ((g + 8) < L && valid_col) ? d_out[((long long)bh * T + (t0 + g + 8)) * DV + col] : 0.0f;
#endif
#if CKPT_STEP > 12
        float reg_do3 = ((g + 12) < L && valid_col) ? d_out[((long long)bh * T + (t0 + g + 12)) * DV + col] : 0.0f;
#endif
        __syncwarp();

        // 1. 块内前向重放：缓存 S_in 与原地覆写 sh_delta[tau][c] = delta_c
        {
            float s_rep[ROWS_PER_GROUP];
            if (valid_col) {
                const long long ck_base = ((long long)bh * n_chunks + chunk_idx) * HEAD_DIM * DV;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    s_rep[u] = S_ckpt[ck_base + (long long)i * DV + col];
                }
            } else {
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    s_rep[u] = 0.0f;
                }
            }

            for (int tau = 0; tau < L; ++tau) {
                const int t = t0 + tau;
                const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
                load_vec_f2(sh_a_cur, alpha + tk_base, tid);
                __syncwarp();

                const float mask_t = __shfl_sync(0xffffffffu, my_mask, tau);
                const float beta_t = __shfl_sync(0xffffffffu, my_beta, tau);
                const float v_c = sh_delta[tau][c];

                float dot_k = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    const float s_in = mask_t * s_rep[u];
                    sh_S[tau][i][c] = s_in;
                    const float s_dec = sh_a_cur[i] * s_in;
                    s_rep[u] = s_dec;
                    dot_k += s_dec * sh_k[tau][i];
                }
                const float pred_c = warp_sum_groups(dot_k);
                const float delta_c = v_c - pred_c;
                if (g == 0) {
                    sh_delta[tau][c] = delta_c;
                }
                const float beta_delta_c = beta_t * delta_c;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    s_rep[u] += beta_delta_c * sh_k[tau][i];
                }
                __syncwarp();
            }
        }

        // 2. 块内反向回传：复用 sh_k / sh_S / sh_delta 与寄存器预载的 beta/mask/d_out，单拍载入 q/alpha
        for (int tau = L - 1; tau >= 0; --tau) {
            const int t = t0 + tau;
            const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
            load_vec_f2(sh_q_cur, q + tk_base, tid);
            load_vec_f2(sh_a_cur, alpha + tk_base, tid);
            __syncwarp();

            const float mask_t = __shfl_sync(0xffffffffu, my_mask, tau);
            const float beta_t = __shfl_sync(0xffffffffu, my_beta, tau);
#if CKPT_STEP <= 4
            const float my_do_p = reg_do0;
#elif CKPT_STEP <= 8
            const float my_do_p = (tau < 4) ? reg_do0 : reg_do1;
#elif CKPT_STEP <= 12
            const float my_do_p = (tau < 4) ? reg_do0 : ((tau < 8) ? reg_do1 : reg_do2);
#else
            const float my_do_p = (tau < 4) ? reg_do0 : ((tau < 8) ? reg_do1 : ((tau < 12) ? reg_do2 : reg_do3));
#endif
            const float do_c = __shfl_sync(0xffffffffu, my_do_p, ((tau & 3) << 3) | c);
            const float delta_c = sh_delta[tau][c];
            const long long tv_base = ((long long)bh * T + t) * DV;
            const long long out_k_base = use_atomic
                ? tk_base
                : ((((long long)bh * n_col_blks + col_blk) * T + t) * HEAD_DIM);

            float dot_w = 0.0f;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                const float q_i = sh_q_cur[i];
                const float k_i = sh_k[tau][i];
                const float ds_t = valid_col ? (ds[u] + q_i * do_c) : 0.0f;
                dot_w += ds_t * k_i;
            }
            const float w_c = warp_sum_groups(dot_w);
            const float bw_c = beta_t * w_c;

            if (g == 0 && valid_col) {
                dv[tv_base + col] = bw_c;
            }
            const float db_sum = warp_sum_cols(valid_col ? (w_c * delta_c) : 0.0f);
            if (tid == 0) {
                if (use_atomic) {
                    atomicAdd(dbeta_out + ((long long)bh * T + t), db_sum);
                } else {
                    dbeta_out[((long long)bh * n_col_blks + col_blk) * T + t] = db_sum;
                }
            }

            const float beta_delta_c = beta_t * delta_c;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                const float s_in = sh_S[tau][i][c];
                const float a_i = sh_a_cur[i];
                const float k_i = sh_k[tau][i];
                const float q_i = sh_q_cur[i];
                const float s_dec = a_i * s_in;
                const float s_out = s_dec + beta_delta_c * k_i;
                const float ds_t = valid_col ? (ds[u] + q_i * do_c) : 0.0f;
                const float ds_dec = ds_t - bw_c * k_i;

                const float dq_i = warp_sum_cols(valid_col ? (s_out * do_c) : 0.0f);
                const float dk_i = warp_sum_cols(valid_col ? (beta_t * (ds_t * delta_c - s_dec * w_c)) : 0.0f);
                const float da_i = warp_sum_cols(valid_col ? (ds_dec * s_in) : 0.0f);

                if (c == 0) {
                    if (use_atomic) {
                        atomicAdd(dq_out + out_k_base + i, dq_i);
                        atomicAdd(dk_out + out_k_base + i, dk_i);
                        atomicAdd(dalpha_out + out_k_base + i, da_i);
                    } else {
                        dq_out[out_k_base + i] = dq_i;
                        dk_out[out_k_base + i] = dk_i;
                        dalpha_out[out_k_base + i] = da_i;
                    }
                }
                ds[u] = valid_col ? (mask_t * a_i * ds_dec) : 0.0f;
            }
            __syncwarp();
        }
    }

    if (has_d_init && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            d_init_state[state_base + (long long)i * DV + col] = ds[u];
        }
    }
}

// ---------------------------------------------------------------------------
// 单核融合确定性归约：合并 dq_part / dk_part / dalpha_part / dbeta_part 沿 n_col_blks 求和
// （4 次 PyTorch .sum(dim=1) 发射合并为 1 次 float4 向量化核，严格固定顺序 100% 确定性）
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void kda_bwd_reduce_kernel(
    const float* __restrict__ dq_part,
    const float* __restrict__ dk_part,
    const float* __restrict__ da_part,
    const float* __restrict__ db_part,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ da,
    float* __restrict__ db,
    int BH,
    int T,
    int n_col_blks
) {
    const int D4 = HEAD_DIM / 4;
    const long long total_vec = (long long)BH * T * D4;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long cb_stride_vec = (long long)T * D4;
    const long long bh_part_stride_vec = (long long)n_col_blks * cb_stride_vec;

    const float4* dq_p4 = reinterpret_cast<const float4*>(dq_part);
    const float4* dk_p4 = reinterpret_cast<const float4*>(dk_part);
    const float4* da_p4 = reinterpret_cast<const float4*>(da_part);
    float4* dq_o4 = reinterpret_cast<float4*>(dq);
    float4* dk_o4 = reinterpret_cast<float4*>(dk);
    float4* da_o4 = reinterpret_cast<float4*>(da);

    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec; idx += stride) {
        const long long bt = idx / D4;
        const int d4 = (int)(idx - bt * D4);
        const int bh = (int)(bt / T);
        const int t = (int)(bt - (long long)bh * T);
        const long long base = (long long)bh * bh_part_stride_vec + (long long)t * D4 + d4;

        float4 sq = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sk = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int cb = 0; cb < n_col_blks; ++cb) {
            const long long off = base + (long long)cb * cb_stride_vec;
            const float4 vq = dq_p4[off];
            const float4 vk = dk_p4[off];
            const float4 va = da_p4[off];
            sq.x += vq.x; sq.y += vq.y; sq.z += vq.z; sq.w += vq.w;
            sk.x += vk.x; sk.y += vk.y; sk.z += vk.z; sk.w += vk.w;
            sa.x += va.x; sa.y += va.y; sa.z += va.z; sa.w += va.w;
        }
        dq_o4[idx] = sq;
        dk_o4[idx] = sk;
        da_o4[idx] = sa;

        if (d4 == 0) {
            float sb = 0.0f;
            const long long b_base = (long long)bh * n_col_blks * T + t;
            for (int cb = 0; cb < n_col_blks; ++cb) {
                sb += db_part[b_base + (long long)cb * T];
            }
            db[bt] = sb;
        }
    }
}
"""


def _max_ckpt_step_for_dim(head_dim: int) -> int:
    # 静态 SMEM 上限 48 KiB：(BV + 3) * D * CKPT_STEP * 4 + BV * CKPT_STEP * 4 <= 49152
    return 16 if head_dim <= 64 else 8


def _resolve_ckpt_step(head_dim: int, ckpt_step: int | None = None) -> int:
    """解析分块重算步长：优先显式参数，其次环境变量 KDA_CKPT_STEP，默认 16(D<=64)/8(D=128)。"""
    max_step = _max_ckpt_step_for_dim(head_dim)
    if ckpt_step is not None:
        val = int(ckpt_step)
        if val < 1 or val > max_step:
            raise ValueError(
                f"head_dim={head_dim} 仅支持 1 <= ckpt_step <= {max_step}（保证静态 SMEM <= 48 KiB），得到 {ckpt_step}"
            )
        return val

    env_raw = os.environ.get("KDA_CKPT_STEP", "").strip()
    if env_raw:
        try:
            val = int(env_raw)
        except ValueError as exc:
            raise ValueError(f"环境变量 KDA_CKPT_STEP 非法整数：{env_raw!r}") from exc
        if val < 1:
            raise ValueError(f"环境变量 KDA_CKPT_STEP 必须 >= 1，得到 {val}")
        return min(val, max_step)

    return max_step


def _get_kernels(
    head_dim: int,
    sm_major: int,
    sm_minor: int,
    ckpt_step: int | None = None,
) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"NVRTC KDA 核仅支持 head_dim in (64, 128)，得到 {head_dim}")
    step = _resolve_ckpt_step(head_dim, ckpt_step)
    bv = 8
    key = (head_dim, bv, step, sm_major, sm_minor)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [
        f"-DHEAD_DIM={head_dim}",
        f"-DBV={bv}",
        f"-DCKPT_STEP={step}",
        "--use_fast_math",
    ]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE, sm_major, sm_minor, flags)
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData 失败 ({bin_kind}): {rc}")

    fwd_fn = ctypes.c_void_p()
    bwd_fn = ctypes.c_void_p()
    red_fn = ctypes.c_void_p()
    rc1 = cu.cuModuleGetFunction(ctypes.byref(fwd_fn), mod, b"kda_fwd_kernel")
    rc2 = cu.cuModuleGetFunction(ctypes.byref(bwd_fn), mod, b"kda_bwd_kernel")
    rc3 = cu.cuModuleGetFunction(ctypes.byref(red_fn), mod, b"kda_bwd_reduce_kernel")
    if rc1 != 0 or rc2 != 0 or rc3 != 0:
        cu.cuModuleUnload(mod)
        raise RuntimeError(f"cuModuleGetFunction 失败：fwd={rc1}, bwd={rc2}, reduce={rc3}")

    # 请求最大化 SMEM 配额（sm_89 上 100 KB SMEM/SM），使 CKPT_STEP=8 达 4 blocks/SM、CKPT_STEP=16 达 2 blocks/SM
    if hasattr(cu, "cuFuncSetAttribute"):
        cu.cuFuncSetAttribute(
            fwd_fn,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
        )
        cu.cuFuncSetAttribute(
            bwd_fn,
            CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
            CU_SHAREDMEM_CARVEOUT_MAX_SHARED,
        )

    def _attr(fn, attr):
        val = ctypes.c_int()
        cu.cuFuncGetAttribute(ctypes.byref(val), attr, fn)
        return int(val.value)

    def _occ(fn, block_size: int) -> int:
        if not hasattr(cu, "cuOccupancyMaxActiveBlocksPerMultiprocessor"):
            return -1
        val = ctypes.c_int()
        rc_occ = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(val), fn, block_size, 0)
        return int(val.value) if rc_occ == 0 else -1

    sm_count = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    entry = {
        "module": mod,
        "fwd": fwd_fn,
        "bwd": bwd_fn,
        "reduce": red_fn,
        "ckpt_step": step,
        "bv": bv,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "sm_count": sm_count,
        "fwd_local_spill_bytes": _attr(fwd_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "bwd_local_spill_bytes": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "reduce_local_spill_bytes": _attr(red_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "fwd_regs": _attr(fwd_fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
        "bwd_regs": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
        "reduce_regs": _attr(red_fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
        "fwd_shared_bytes": _attr(fwd_fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        "bwd_shared_bytes": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        "fwd_blocks_per_sm": _occ(fwd_fn, 32),
        "bwd_blocks_per_sm": _occ(bwd_fn, 32),
    }
    _KERNEL_CACHE[key] = entry
    return entry


def get_kda_kernel_info(head_dim: int = 64, ckpt_step: int | None = None) -> dict[str, Any]:
    """返回已加载 NVRTC KDA 核的架构、缓存命中、占用率、寄存器与本地溢出信息（调试/验收用）。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = torch.cuda.get_device_capability()
    info = _get_kernels(head_dim, maj, min_, ckpt_step=ckpt_step)
    return {
        "available": True,
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "sm_count": info["sm_count"],
        "bin_kind": info["bin_kind"],
        "cache_hit": info["cache_hit"],
        "ckpt_step": info["ckpt_step"],
        "fwd_local_spill_bytes": info["fwd_local_spill_bytes"],
        "bwd_local_spill_bytes": info["bwd_local_spill_bytes"],
        "reduce_local_spill_bytes": info["reduce_local_spill_bytes"],
        "fwd_regs": info["fwd_regs"],
        "bwd_regs": info["bwd_regs"],
        "reduce_regs": info["reduce_regs"],
        "fwd_shared_bytes": info["fwd_shared_bytes"],
        "bwd_shared_bytes": info["bwd_shared_bytes"],
        "fwd_blocks_per_sm": info["fwd_blocks_per_sm"],
        "bwd_blocks_per_sm": info["bwd_blocks_per_sm"],
    }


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


def _resolve_deterministic(deterministic: bool | None) -> bool:
    if deterministic is not None:
        return bool(deterministic)
    env = os.environ.get("KDA_DETERMINISTIC", "").strip().lower()
    return env in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# 辅助融合核源码：kda_prep_qkvab（转置+L2-norm+alpha/beta）与 kda_out_gate（转置+bf16+门乘）
# ---------------------------------------------------------------------------

_KDA_AUX_CUDA_SOURCE = r"""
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

extern "C" __global__ __launch_bounds__(256) void kda_aux_reduce_rows_kernel(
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

extern "C" __global__ __launch_bounds__(128) void kda_prep_qkvab_fwd_d64_kernel(
    const scalar_t* __restrict__ q_in,
    const scalar_t* __restrict__ k_in,
    const scalar_t* __restrict__ v_in,
    const scalar_t* __restrict__ a_logits,
    const float* __restrict__ a_bias,
    const float* __restrict__ beta_logits,
    float* __restrict__ q_f,
    float* __restrict__ k_f,
    float* __restrict__ v_f,
    float* __restrict__ alpha_f,
    float* __restrict__ beta_f,
    float* __restrict__ q_inv_nrm,
    float* __restrict__ k_inv_nrm,
    int B,
    int T,
    int H,
    float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * 4 + warp;
    const int total = B * T * H;
    if (wid >= total) return;

    const int h = wid % H;
    const int bt = wid / H;
    const int b = bt / T;
    const int t = bt - b * T;
    const int d0 = lane * 2;

    const long long in_base = ((long long)bt * H + h) * 64 + d0;
    const long long out_base = (((long long)b * H + h) * T + t) * 64;
    const long long bht_idx = ((long long)b * H + h) * T + t;

    const float q0 = load_scalar(q_in + in_base);
    const float q1 = load_scalar(q_in + in_base + 1);
    const float q_nrm = sqrtf(warp_sum_f32(q0 * q0 + q1 * q1));
    const bool q_clamped = (q_nrm <= eps);
    const float q_inv = q_clamped ? (1.0f / eps) : (1.0f / q_nrm);
    reinterpret_cast<float2*>(q_f + out_base)[lane] = make_float2(q0 * q_inv, q1 * q_inv);

    const float k0 = load_scalar(k_in + in_base);
    const float k1 = load_scalar(k_in + in_base + 1);
    const float k_nrm = sqrtf(warp_sum_f32(k0 * k0 + k1 * k1));
    const bool k_clamped = (k_nrm <= eps);
    const float k_inv = k_clamped ? (1.0f / eps) : (1.0f / k_nrm);
    reinterpret_cast<float2*>(k_f + out_base)[lane] = make_float2(k0 * k_inv, k1 * k_inv);

    const float v0 = load_scalar(v_in + in_base);
    const float v1 = load_scalar(v_in + in_base + 1);
    reinterpret_cast<float2*>(v_f + out_base)[lane] = make_float2(v0, v1);

    const int ab_off = h * 64 + d0;
    const float a0 = sigmoid_f32(load_scalar(a_logits + in_base) + a_bias[ab_off]);
    const float a1 = sigmoid_f32(load_scalar(a_logits + in_base + 1) + a_bias[ab_off + 1]);
    reinterpret_cast<float2*>(alpha_f + out_base)[lane] = make_float2(a0, a1);

    if (lane == 0) {
        q_inv_nrm[bht_idx] = q_clamped ? -q_inv : q_inv;
        k_inv_nrm[bht_idx] = k_clamped ? -k_inv : k_inv;
        beta_f[bht_idx] = sigmoid_f32(beta_logits[(long long)bt * H + h]);
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_prep_qkvab_bwd_d64_kernel(
    const float* __restrict__ q_f,
    const float* __restrict__ k_f,
    const float* __restrict__ alpha_f,
    const float* __restrict__ beta_f,
    const float* __restrict__ q_inv_nrm,
    const float* __restrict__ k_inv_nrm,
    const float* __restrict__ dq_f,
    const float* __restrict__ dk_f,
    const float* __restrict__ dv_f,
    const float* __restrict__ dalpha_f,
    const float* __restrict__ dbeta_f,
    scalar_t* __restrict__ dq_in,
    scalar_t* __restrict__ dk_in,
    scalar_t* __restrict__ dv_in,
    scalar_t* __restrict__ da_logits,
    float* __restrict__ da_bias_part,
    float* __restrict__ dbeta_logits,
    int B,
    int T,
    int H,
    int need_dq,
    int need_dk,
    int need_dv,
    int need_da,
    int need_dab,
    int need_db
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 2;
    const int BT = B * T;
    const int D = H * 64;

    float* dab_blk = need_dab ? (da_bias_part + (long long)blockIdx.x * D) : nullptr;
    if (need_dab && H != 4) {
        for (int i = tid; i < D; i += 128) {
            dab_blk[i] = 0.0f;
        }
        __syncthreads();
    }

    float db_acc0 = 0.0f;
    float db_acc1 = 0.0f;

    for (int bt = blockIdx.x; bt < BT; bt += gridDim.x) {
        const int b = bt / T;
        const int t = bt - b * T;
        for (int h = warp; h < H; h += 4) {
            const long long in_base = ((long long)bt * H + h) * 64 + d0;
            const long long out_base = (((long long)b * H + h) * T + t) * 64;
            const long long bht_idx = ((long long)b * H + h) * T + t;

            if (need_dq) {
                const float2 qv = reinterpret_cast<const float2*>(q_f + out_base)[lane];
                const float2 dv = reinterpret_cast<const float2*>(dq_f + out_base)[lane];
                const float inv_s = q_inv_nrm[bht_idx];
                float g0, g1;
                if (inv_s > 0.0f) {
                    const float dot = warp_sum_f32(dv.x * qv.x + dv.y * qv.y);
                    g0 = (dv.x - qv.x * dot) * inv_s;
                    g1 = (dv.y - qv.y * dot) * inv_s;
                } else {
                    const float inv = -inv_s;
                    g0 = dv.x * inv;
                    g1 = dv.y * inv;
                }
                store_scalar(dq_in + in_base, g0);
                store_scalar(dq_in + in_base + 1, g1);
            }

            if (need_dk) {
                const float2 kv = reinterpret_cast<const float2*>(k_f + out_base)[lane];
                const float2 dv = reinterpret_cast<const float2*>(dk_f + out_base)[lane];
                const float inv_s = k_inv_nrm[bht_idx];
                float g0, g1;
                if (inv_s > 0.0f) {
                    const float dot = warp_sum_f32(dv.x * kv.x + dv.y * kv.y);
                    g0 = (dv.x - kv.x * dot) * inv_s;
                    g1 = (dv.y - kv.y * dot) * inv_s;
                } else {
                    const float inv = -inv_s;
                    g0 = dv.x * inv;
                    g1 = dv.y * inv;
                }
                store_scalar(dk_in + in_base, g0);
                store_scalar(dk_in + in_base + 1, g1);
            }

            if (need_dv) {
                const float2 vv = reinterpret_cast<const float2*>(dv_f + out_base)[lane];
                store_scalar(dv_in + in_base, vv.x);
                store_scalar(dv_in + in_base + 1, vv.y);
            }

            if (need_da || need_dab) {
                const float2 av = reinterpret_cast<const float2*>(alpha_f + out_base)[lane];
                const float2 dav = reinterpret_cast<const float2*>(dalpha_f + out_base)[lane];
                const float ga0 = dav.x * av.x * (1.0f - av.x);
                const float ga1 = dav.y * av.y * (1.0f - av.y);
                if (need_da) {
                    store_scalar(da_logits + in_base, ga0);
                    store_scalar(da_logits + in_base + 1, ga1);
                }
                if (need_dab) {
                    if (H == 4) {
                        db_acc0 += ga0;
                        db_acc1 += ga1;
                    } else {
                        const int ab_off = h * 64 + d0;
                        dab_blk[ab_off] += ga0;
                        dab_blk[ab_off + 1] += ga1;
                    }
                }
            }

            if (need_db && lane == 0) {
                const float bv = beta_f[bht_idx];
                dbeta_logits[(long long)bt * H + h] = dbeta_f[bht_idx] * bv * (1.0f - bv);
            }
        }
    }

    if (need_dab && H == 4) {
        const int ab_off = warp * 64 + d0;
        dab_blk[ab_off] = db_acc0;
        dab_blk[ab_off + 1] = db_acc1;
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_out_gate_fwd_kernel(
    const float* __restrict__ rec_out,
    const scalar_t* __restrict__ g_logits,
    scalar_t* __restrict__ out,
    int B,
    int H,
    int T,
    int dh
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * 4 + warp;
    const int total = B * T * H;
    if (wid >= total) return;

    const int h = wid % H;
    const int bt = wid / H;
    const int b = bt / T;
    const int t = bt - b * T;
    const long long rec_base = (((long long)b * H + h) * T + t) * dh;
    const long long out_base = ((long long)bt * H + h) * dh;

    for (int d = lane; d < dh; d += 32) {
        const float r = rec_out[rec_base + d];
        const float g = load_scalar(g_logits + out_base + d);
        store_scalar(out + out_base + d, r * sigmoid_f32(g));
    }
}

extern "C" __global__ __launch_bounds__(128) void kda_out_gate_bwd_kernel(
    const float* __restrict__ rec_out,
    const scalar_t* __restrict__ g_logits,
    const scalar_t* __restrict__ d_out,
    float* __restrict__ d_rec_out,
    scalar_t* __restrict__ d_g_logits,
    int B,
    int H,
    int T,
    int dh,
    int need_dr,
    int need_dg
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = blockIdx.x * 4 + warp;
    const int total = B * T * H;
    if (wid >= total) return;

    const int h = wid % H;
    const int bt = wid / H;
    const int b = bt / T;
    const int t = bt - b * T;
    const long long rec_base = (((long long)b * H + h) * T + t) * dh;
    const long long out_base = ((long long)bt * H + h) * dh;

    for (int d = lane; d < dh; d += 32) {
        const float r = rec_out[rec_base + d];
        const float g = load_scalar(g_logits + out_base + d);
        const float dy = load_scalar(d_out + out_base + d);
        const float s = sigmoid_f32(g);
        if (need_dr) {
            d_rec_out[rec_base + d] = dy * s;
        }
        if (need_dg) {
            store_scalar(d_g_logits + out_base + d, dy * r * s * (1.0f - s));
        }
    }
}
"""

_KDA_AUX_FUNC_NAMES = [
    "kda_aux_reduce_rows_kernel",
    "kda_prep_qkvab_fwd_d64_kernel",
    "kda_prep_qkvab_bwd_d64_kernel",
    "kda_out_gate_fwd_kernel",
    "kda_out_gate_bwd_kernel",
]


def _get_aux_kernels(dtype: torch.dtype, sm_major: int, sm_minor: int) -> dict[str, Any]:
    dtype_code = 1 if dtype == torch.bfloat16 else 0
    key = (dtype_code, sm_major, sm_minor)
    cached = _AUX_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [f"-DUSE_BF16={dtype_code}", "--use_fast_math"]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_KDA_AUX_CUDA_SOURCE, sm_major, sm_minor, flags, tag="kda_aux")
    _ensure_thread_ctx()

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData (kda_aux/{bin_kind}) 失败：{rc}")

    funcs: dict[str, ctypes.c_void_p] = {}
    meta: dict[str, dict[str, int]] = {}
    for name in _KDA_AUX_FUNC_NAMES:
        fn = ctypes.c_void_p()
        rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8"))
        if rc != 0:
            cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction (kda_aux/{name}) 失败：{rc}")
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
    _AUX_KERNEL_CACHE[key] = entry
    return entry


def compile_kda_cuda_offline(
    head_dim: int = 64,
    ckpt_step: int = 8,
    sm_major: int = 8,
    sm_minor: int = 9,
    *,
    dtype_code: int = 1,
    prefer_cubin: bool = True,
) -> dict[str, Any]:
    """纯 CPU 离线 NVRTC 编译门禁（同时编主递归核与 prep/out_gate 辅助核，严禁初始化 CUDA Context）。"""
    main_flags = [
        f"-DHEAD_DIM={int(head_dim)}",
        "-DBV=8",
        f"-DCKPT_STEP={int(ckpt_step)}",
        "--use_fast_math",
    ]
    main_raw, main_kind, _, main_log = _compile_source_offline(
        _CUDA_SOURCE, sm_major, sm_minor, main_flags, tag="kda_offline", prefer_cubin=prefer_cubin, use_cache=False,
    )
    aux_flags = [f"-DUSE_BF16={int(dtype_code)}", "--use_fast_math"]
    aux_raw, aux_kind, _, aux_log = _compile_source_offline(
        _KDA_AUX_CUDA_SOURCE, sm_major, sm_minor, aux_flags, tag="kda_aux_offline", prefer_cubin=prefer_cubin, use_cache=False,
    )
    return {
        "main_kind": main_kind,
        "main_size_bytes": len(main_raw),
        "main_log": main_log,
        "main_binary": main_raw,
        "aux_kind": aux_kind,
        "aux_size_bytes": len(aux_raw),
        "aux_log": aux_log,
        "aux_binary": aux_raw,
        "nvrtc_version": _NVRTC_VERSION,
    }


# ---------------------------------------------------------------------------
# Eager PyTorch 参考实现（FP32 精度孤岛，兼容 CPU 与任意维度）
# ---------------------------------------------------------------------------

def kda_recurrence_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """KDA 递推纯 PyTorch FP32 参考实现。

    形状约定：
        q, k, alpha: [B, H, T, D]
        v:           [B, H, T, DV]
        beta:        [B, H, T]
        reset_mask:  [B, T] (bool, 可选；True 表示在步 t 之前将状态清零)
        init_state:  [B, H, D, DV] (可选)
    返回：
        (out [B, H, T, DV]（fp32）, final_state [B, H, D, DV]（fp32）)
    """
    B, H, T, D = q.shape
    DV = v.shape[-1]
    q_f = q.float()
    k_f = k.float()
    v_f = v.float()
    a_f = alpha.float()
    b_f = beta.float()

    S = (
        init_state.float().clone()
        if init_state is not None
        else torch.zeros(B, H, D, DV, dtype=torch.float32, device=q.device)
    )
    outs = []
    for t in range(T):
        if reset_mask is not None:
            keep = (~reset_mask[:, t]).to(torch.float32)[:, None, None, None]
            S = S * keep
        S_dec = a_f[:, :, t, :].unsqueeze(-1) * S
        k_t = k_f[:, :, t, :]
        pred = torch.einsum("bhij,bhi->bhj", S_dec, k_t)
        delta = v_f[:, :, t, :] - pred
        beta_t = b_f[:, :, t].unsqueeze(-1).unsqueeze(-1)
        S = S_dec + beta_t * k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = torch.einsum("bhij,bhi->bhj", S, q_f[:, :, t, :])
        outs.append(o_t)
    out = torch.stack(outs, dim=2) if T > 0 else torch.empty(B, H, 0, DV, dtype=torch.float32, device=q.device)
    return out, S


# ---------------------------------------------------------------------------
# Autograd 桥接：CUDA + D in (64, 128) 自动走 NVRTC
# ---------------------------------------------------------------------------

class _KDARecurrenceNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                alpha: torch.Tensor, beta: torch.Tensor,
                reset_mask: torch.Tensor | None,
                init_state: torch.Tensor | None,
                return_final_state: bool,
                ckpt_step: int | None,
                deterministic: bool):
        B, H, T, D = q.shape
        DV = v.shape[-1]
        maj, min_ = _device_cap(q.device)
        kern = _get_kernels(D, maj, min_, ckpt_step=ckpt_step)
        step = kern["ckpt_step"]
        bv = kern["bv"]
        n_chunks = max(1, (T + step - 1) // step)
        n_col_blks = (DV + bv - 1) // bv

        q_f = q if (q.dtype == torch.float32 and q.is_contiguous()) else q.to(dtype=torch.float32).contiguous()
        k_f = k if (k.dtype == torch.float32 and k.is_contiguous()) else k.to(dtype=torch.float32).contiguous()
        v_f = v if (v.dtype == torch.float32 and v.is_contiguous()) else v.to(dtype=torch.float32).contiguous()
        a_f = alpha if (alpha.dtype == torch.float32 and alpha.is_contiguous()) else alpha.to(dtype=torch.float32).contiguous()
        b_f = beta if (beta.dtype == torch.float32 and beta.is_contiguous()) else beta.to(dtype=torch.float32).contiguous()

        # torch.bool 与 uint8 在 CUDA 内存上均为 1B/elem (0 或 1)，零拷贝直传指针
        if reset_mask is not None:
            if reset_mask.dtype in (torch.bool, torch.uint8):
                r_u8 = reset_mask if reset_mask.is_contiguous() else reset_mask.contiguous()
            else:
                r_u8 = reset_mask.to(dtype=torch.uint8).contiguous()
            r_ptr = int(r_u8.data_ptr())
            has_reset = 1
        else:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=q.device)
            r_ptr = 0
            has_reset = 0

        if init_state is not None:
            init_f = init_state if (init_state.dtype == torch.float32 and init_state.is_contiguous()) else init_state.to(dtype=torch.float32).contiguous()
            init_ptr = int(init_f.data_ptr())
            has_init = 1
        else:
            init_f = torch.empty(0, dtype=torch.float32, device=q.device)
            init_ptr = 0
            has_init = 0

        out = torch.empty(B, H, T, DV, dtype=torch.float32, device=q.device)
        S_ckpt = torch.empty(B * H, n_chunks, D, DV, dtype=torch.float32, device=q.device)

        if return_final_state:
            final_state = torch.empty(B, H, D, DV, dtype=torch.float32, device=q.device)
            final_ptr = int(final_state.data_ptr())
            has_final = 1
        else:
            final_state = torch.empty(0, dtype=torch.float32, device=q.device)
            final_ptr = 0
            has_final = 0

        stream_ptr = int(torch.cuda.current_stream(q.device).cuda_stream)
        if T > 0 and DV > 0:
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = q_f.data_ptr()
            u64[1].value = k_f.data_ptr()
            u64[2].value = v_f.data_ptr()
            u64[3].value = a_f.data_ptr()
            u64[4].value = b_f.data_ptr()
            u64[5].value = r_ptr
            u64[6].value = init_ptr
            u64[7].value = out.data_ptr()
            u64[8].value = S_ckpt.data_ptr()
            u64[9].value = final_ptr
            i32[0].value = B
            i32[1].value = H
            i32[2].value = T
            i32[3].value = DV
            i32[4].value = n_chunks
            i32[5].value = has_init
            i32[6].value = has_final
            i32[7].value = has_reset
            for i in range(10):
                pa[i] = sc.u64_addr[i]
            for j in range(8):
                pa[10 + j] = sc.i32_addr[j]
            _launch_raw(kern["fwd"], B * H, n_col_blks, 1, 32, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(q_f, k_f, v_f, a_f, b_f, r_u8, S_ckpt)
        ctx.meta = (
            B, H, T, D, DV, n_chunks, n_col_blks, maj, min_, step,
            has_init, has_reset, bool(deterministic),
            q.dtype, k.dtype, v.dtype, alpha.dtype, beta.dtype,
            init_state.dtype if init_state is not None else None,
        )
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_final: torch.Tensor | None):
        q_f, k_f, v_f, a_f, b_f, r_u8, S_ckpt = ctx.saved_tensors
        (
            B, H, T, D, DV, n_chunks, n_col_blks, maj, min_, step,
            has_init, has_reset, deterministic,
            dt_q, dt_k, dt_v, dt_a, dt_b, dt_init,
        ) = ctx.meta

        if T == 0 or DV == 0:
            dq = torch.zeros_like(q_f, dtype=dt_q)
            dk = torch.zeros_like(k_f, dtype=dt_k)
            dv = torch.zeros_like(v_f, dtype=dt_v)
            da = torch.zeros_like(a_f, dtype=dt_a)
            db = torch.zeros_like(b_f, dtype=dt_b)
            dinit = (
                grad_final.to(dt_init)
                if (has_init and grad_final is not None and grad_final.numel() > 0)
                else (torch.zeros(B, H, D, DV, dtype=dt_init, device=q_f.device) if has_init else None)
            )
            return dq, dk, dv, da, db, None, dinit, None, None, None

        kern = _get_kernels(D, maj, min_, ckpt_step=step)
        d_out_f = (
            torch.zeros((B, H, T, DV), dtype=torch.float32, device=q_f.device)
            if grad_out is None
            else (grad_out if (grad_out.dtype == torch.float32 and grad_out.is_contiguous()) else grad_out.to(dtype=torch.float32).contiguous())
        )
        has_d_final = 1 if (grad_final is not None and grad_final.numel() > 0) else 0
        if has_d_final:
            d_final_f = grad_final if (grad_final.dtype == torch.float32 and grad_final.is_contiguous()) else grad_final.to(dtype=torch.float32).contiguous()
            d_final_ptr = int(d_final_f.data_ptr())
        else:
            d_final_f = torch.empty(0, dtype=torch.float32, device=q_f.device)
            d_final_ptr = 0

        dv = torch.empty(B, H, T, DV, dtype=torch.float32, device=q_f.device)
        if has_init:
            d_init = torch.empty(B, H, D, DV, dtype=torch.float32, device=q_f.device)
            d_init_ptr = int(d_init.data_ptr())
        else:
            d_init = torch.empty(0, dtype=torch.float32, device=q_f.device)
            d_init_ptr = 0

        use_atomic = 0 if deterministic else 1
        if use_atomic:
            dq_f = torch.zeros(B, H, T, D, dtype=torch.float32, device=q_f.device)
            dk_f = torch.zeros(B, H, T, D, dtype=torch.float32, device=q_f.device)
            da_f = torch.zeros(B, H, T, D, dtype=torch.float32, device=q_f.device)
            db_f = torch.zeros(B, H, T, dtype=torch.float32, device=q_f.device)
            dq_buf, dk_buf, da_buf, db_buf = dq_f, dk_f, da_f, db_f
        else:
            dq_buf = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
            dk_buf = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
            da_buf = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
            db_buf = torch.empty(B * H, n_col_blks, T, dtype=torch.float32, device=q_f.device)

        r_ptr = int(r_u8.data_ptr()) if has_reset else 0
        stream_ptr = int(torch.cuda.current_stream(q_f.device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = q_f.data_ptr()
        u64[1].value = k_f.data_ptr()
        u64[2].value = v_f.data_ptr()
        u64[3].value = a_f.data_ptr()
        u64[4].value = b_f.data_ptr()
        u64[5].value = r_ptr
        u64[6].value = S_ckpt.data_ptr()
        u64[7].value = d_out_f.data_ptr()
        u64[8].value = d_final_ptr
        u64[9].value = dq_buf.data_ptr()
        u64[10].value = dk_buf.data_ptr()
        u64[11].value = dv.data_ptr()
        u64[12].value = da_buf.data_ptr()
        u64[13].value = db_buf.data_ptr()
        u64[14].value = d_init_ptr
        i32[0].value = B
        i32[1].value = H
        i32[2].value = T
        i32[3].value = DV
        i32[4].value = n_chunks
        i32[5].value = n_col_blks
        i32[6].value = has_d_final
        i32[7].value = has_init
        i32[8].value = has_reset
        i32[9].value = use_atomic
        for i in range(15):
            pa[i] = sc.u64_addr[i]
        for j in range(10):
            pa[15 + j] = sc.i32_addr[j]
        _launch_raw(kern["bwd"], B * H, n_col_blks, 1, 32, 1, 1, stream_ptr, pa)

        if not use_atomic:
            # 确定性单核融合归约 dq/dk/da/db_part
            dq_f = torch.empty(B, H, T, D, dtype=torch.float32, device=q_f.device)
            dk_f = torch.empty(B, H, T, D, dtype=torch.float32, device=q_f.device)
            da_f = torch.empty(B, H, T, D, dtype=torch.float32, device=q_f.device)
            db_f = torch.empty(B, H, T, dtype=torch.float32, device=q_f.device)
            total_vec = B * H * T * (D // 4)
            grid_red = max(1, min((total_vec + 255) // 256, kern["sm_count"] * 16))
            u64[0].value = dq_buf.data_ptr()
            u64[1].value = dk_buf.data_ptr()
            u64[2].value = da_buf.data_ptr()
            u64[3].value = db_buf.data_ptr()
            u64[4].value = dq_f.data_ptr()
            u64[5].value = dk_f.data_ptr()
            u64[6].value = da_f.data_ptr()
            u64[7].value = db_f.data_ptr()
            i32[0].value = B * H
            i32[1].value = T
            i32[2].value = n_col_blks
            for i in range(8):
                pa[i] = sc.u64_addr[i]
            pa[8] = sc.i32_addr[0]
            pa[9] = sc.i32_addr[1]
            pa[10] = sc.i32_addr[2]
            _launch_raw(kern["reduce"], grid_red, 1, 1, 256, 1, 1, stream_ptr, pa)

        dq = dq_f if dt_q == torch.float32 else dq_f.to(dt_q)
        dk = dk_f if dt_k == torch.float32 else dk_f.to(dt_k)
        da = da_f if dt_a == torch.float32 else da_f.to(dt_a)
        db = db_f if dt_b == torch.float32 else db_f.to(dt_b)
        dv_out = dv if dt_v == torch.float32 else dv.to(dt_v)
        d_init_out = (d_init if dt_init == torch.float32 else d_init.to(dt_init)) if has_init else None
        return dq, dk, dv_out, da, db, None, d_init_out, None, None, None


def kda_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    reset_mask: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    force_eager: bool = False,
    ckpt_step: int | None = None,
    deterministic: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """KDA 递推统一入口：CUDA 且 D in (64, 128) 自动走 NVRTC，否则回退 eager。

    参数：
        q, k, alpha: [B, H, T, D]（alpha 为 (0, 1] 逐通道衰减系数）
        v:           [B, H, T, DV]
        beta:        [B, H, T]（写入步长）
        reset_mask:  [B, T] bool，可选（文档边界 BOS 处清零旧状态，零拷贝直传）
        init_state:  [B, H, D, DV]，可选（支持影子步只读 / 断点快照注入）
        return_final_state: 是否返回终态 S_T
        force_eager: 强制使用纯 PyTorch 实现（供对照基准测试）
        ckpt_step:   可选分块重算步长（默认 16 for D<=64, 8 for D=128；亦可经 KDA_CKPT_STEP 环境变量配置）
        deterministic: True 走分块确定性归约；False（默认，除非 KDA_DETERMINISTIC=1）走 L2 常驻 atomicAdd 快路径
    """
    if q.ndim != 4 or k.shape != q.shape or alpha.shape != q.shape:
        raise ValueError(f"q/k/alpha 形状必须一致 [B,H,T,D]，得到 {q.shape} / {k.shape} / {alpha.shape}")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError(f"v 形状与 q 前三维不匹配：{v.shape} vs {q.shape}")
    if beta.shape != q.shape[:3]:
        raise ValueError(f"beta 形状必须为 [B,H,T]，得到 {beta.shape}")
    if reset_mask is not None and reset_mask.shape != (q.shape[0], q.shape[2]):
        raise ValueError(f"reset_mask 形状必须为 [B,T]，得到 {reset_mask.shape}")
    if init_state is not None and init_state.shape != (q.shape[0], q.shape[1], q.shape[3], v.shape[3]):
        raise ValueError(f"init_state 形状不匹配：{init_state.shape}")

    D = q.shape[-1]
    if not force_eager and q.is_cuda and D in (64, 128):
        det = _resolve_deterministic(deterministic)
        out, final_s = _KDARecurrenceNVRTC.apply(
            q, k, v, alpha, beta, reset_mask, init_state, bool(return_final_state), ckpt_step, det
        )
        return out, (final_s if return_final_state else None)

    out, final_s = kda_recurrence_eager(q, k, v, alpha, beta, reset_mask=reset_mask, init_state=init_state)
    return out, (final_s if return_final_state else None)


# ---------------------------------------------------------------------------
# 融合前置算子：kda_prep_qkvab_nvrtc（转置 + q/k L2-norm + v cast + alpha/beta）
# ---------------------------------------------------------------------------

def _kda_prep_qkvab_eager(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    a_logits: torch.Tensor,
    a_bias: torch.Tensor,
    beta_logits: torch.Tensor,
    *,
    n_head: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = q_in.shape
    H, dh = int(n_head), int(head_dim)
    q = q_in.view(B, T, H, dh).transpose(1, 2)
    k = k_in.view(B, T, H, dh).transpose(1, 2)
    v = v_in.view(B, T, H, dh).transpose(1, 2)
    q_f = F.normalize(q.float(), p=2, dim=-1, eps=float(eps)).contiguous()
    k_f = F.normalize(k.float(), p=2, dim=-1, eps=float(eps)).contiguous()
    v_f = v.float().contiguous()
    a_f = a_logits.view(B, T, H, dh).transpose(1, 2).float()
    alpha = torch.sigmoid(a_f + a_bias.float().view(1, H, 1, dh)).contiguous()
    beta = torch.sigmoid(beta_logits.float()).transpose(1, 2).contiguous()
    return q_f, k_f, v_f, alpha, beta


class _KDAPrepQKVABNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        a_logits: torch.Tensor,
        a_bias: torch.Tensor,
        beta_logits: torch.Tensor,
        n_head: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = q_in.shape
        H, dh = int(n_head), int(head_dim)
        device = q_in.device
        x_dtype = q_in.dtype

        q_c = q_in if q_in.is_contiguous() else q_in.contiguous()
        k_c = k_in if (k_in.dtype == x_dtype and k_in.is_contiguous()) else k_in.to(dtype=x_dtype).contiguous()
        v_c = v_in if (v_in.dtype == x_dtype and v_in.is_contiguous()) else v_in.to(dtype=x_dtype).contiguous()
        a_c = a_logits if (a_logits.dtype == x_dtype and a_logits.is_contiguous()) else a_logits.to(dtype=x_dtype).contiguous()
        ab_f = a_bias if (a_bias.dtype == torch.float32 and a_bias.is_contiguous()) else a_bias.to(dtype=torch.float32).contiguous()
        bl_f = beta_logits if (beta_logits.dtype == torch.float32 and beta_logits.is_contiguous()) else beta_logits.to(dtype=torch.float32).contiguous()

        q_f = torch.empty((B, H, T, dh), dtype=torch.float32, device=device)
        k_f = torch.empty((B, H, T, dh), dtype=torch.float32, device=device)
        v_f = torch.empty((B, H, T, dh), dtype=torch.float32, device=device)
        alpha = torch.empty((B, H, T, dh), dtype=torch.float32, device=device)
        beta = torch.empty((B, H, T), dtype=torch.float32, device=device)
        q_inv_nrm = torch.empty((B, H, T), dtype=torch.float32, device=device)
        k_inv_nrm = torch.empty((B, H, T), dtype=torch.float32, device=device)

        if B > 0 and T > 0:
            maj, min_ = _device_cap(device)
            mod = _get_aux_kernels(x_dtype, maj, min_)
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, f32, pa = sc.u64, sc.i32, sc.f32, sc.ptrs_arr
            u64[0].value = q_c.data_ptr()
            u64[1].value = k_c.data_ptr()
            u64[2].value = v_c.data_ptr()
            u64[3].value = a_c.data_ptr()
            u64[4].value = ab_f.data_ptr()
            u64[5].value = bl_f.data_ptr()
            u64[6].value = q_f.data_ptr()
            u64[7].value = k_f.data_ptr()
            u64[8].value = v_f.data_ptr()
            u64[9].value = alpha.data_ptr()
            u64[10].value = beta.data_ptr()
            u64[11].value = q_inv_nrm.data_ptr()
            u64[12].value = k_inv_nrm.data_ptr()
            i32[0].value = B
            i32[1].value = T
            i32[2].value = H
            f32[0].value = float(eps)
            for i in range(13):
                pa[i] = sc.u64_addr[i]
            pa[13] = sc.i32_addr[0]
            pa[14] = sc.i32_addr[1]
            pa[15] = sc.i32_addr[2]
            pa[16] = sc.f32_addr[0]
            _launch_raw(mod["funcs"]["kda_prep_qkvab_fwd_d64_kernel"], (B * T * H + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        # 反向仅保存已输出的 q_f/k_f/alpha/beta 与极小 inv_nrm，省去 8 MiB q_raw_f/k_raw_f
        ctx.save_for_backward(q_f, k_f, alpha, beta, q_inv_nrm, k_inv_nrm)
        ctx.meta = (B, T, H, dh, x_dtype, k_in.dtype, v_in.dtype, a_logits.dtype, a_bias.dtype, beta_logits.dtype)
        return q_f, k_f, v_f, alpha, beta

    @staticmethod
    def backward(ctx, dq_f: torch.Tensor, dk_f: torch.Tensor, dv_f: torch.Tensor, dalpha_f: torch.Tensor, dbeta_f: torch.Tensor):
        q_f, k_f, alpha, beta, q_inv_nrm, k_inv_nrm = ctx.saved_tensors
        B, T, H, dh, x_dtype, dt_k, dt_v, dt_a, dt_ab, dt_bl = ctx.meta
        device = q_f.device
        D = H * dh

        need_dq = bool(ctx.needs_input_grad[0] and dq_f is not None)
        need_dk = bool(ctx.needs_input_grad[1] and dk_f is not None)
        need_dv = bool(ctx.needs_input_grad[2] and dv_f is not None)
        need_da = bool(ctx.needs_input_grad[3] and dalpha_f is not None)
        need_dab = bool(ctx.needs_input_grad[4] and dalpha_f is not None)
        need_db = bool(ctx.needs_input_grad[5] and dbeta_f is not None)

        if not (need_dq or need_dk or need_dv or need_da or need_dab or need_db):
            return (None,) * 9
        if B == 0 or T == 0:
            return (
                torch.zeros((B, T, D), dtype=x_dtype, device=device) if need_dq else None,
                torch.zeros((B, T, D), dtype=dt_k, device=device) if need_dk else None,
                torch.zeros((B, T, D), dtype=dt_v, device=device) if need_dv else None,
                torch.zeros((B, T, D), dtype=dt_a, device=device) if need_da else None,
                torch.zeros((D,), dtype=dt_ab, device=device) if need_dab else None,
                torch.zeros((B, T, H), dtype=dt_bl, device=device) if need_db else None,
                None, None, None,
            )

        dq_c = (dq_f if (dq_f.dtype == torch.float32 and dq_f.is_contiguous()) else dq_f.to(dtype=torch.float32).contiguous()) if need_dq else None
        dk_c = (dk_f if (dk_f.dtype == torch.float32 and dk_f.is_contiguous()) else dk_f.to(dtype=torch.float32).contiguous()) if need_dk else None
        dv_c = (dv_f if (dv_f.dtype == torch.float32 and dv_f.is_contiguous()) else dv_f.to(dtype=torch.float32).contiguous()) if need_dv else None
        da_c = (dalpha_f if (dalpha_f.dtype == torch.float32 and dalpha_f.is_contiguous()) else dalpha_f.to(dtype=torch.float32).contiguous()) if (need_da or need_dab) else None
        db_c = (dbeta_f if (dbeta_f.dtype == torch.float32 and dbeta_f.is_contiguous()) else dbeta_f.to(dtype=torch.float32).contiguous()) if need_db else None

        dq_in = torch.empty((B, T, D), dtype=x_dtype, device=device) if need_dq else None
        dk_in = torch.empty((B, T, D), dtype=x_dtype, device=device) if need_dk else None
        dv_in = torch.empty((B, T, D), dtype=x_dtype, device=device) if need_dv else None
        da_logits = torch.empty((B, T, D), dtype=x_dtype, device=device) if need_da else None
        dbeta_logits = torch.empty((B, T, H), dtype=torch.float32, device=device) if need_db else None

        n_blocks = max(1, min(B * T, 136 if need_dab else B * T))
        dab_part = torch.empty((n_blocks, D), dtype=torch.float32, device=device) if need_dab else None

        maj, min_ = _device_cap(device)
        mod = _get_aux_kernels(x_dtype, maj, min_)
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = q_f.data_ptr()
        u64[1].value = k_f.data_ptr()
        u64[2].value = alpha.data_ptr()
        u64[3].value = beta.data_ptr()
        u64[4].value = q_inv_nrm.data_ptr()
        u64[5].value = k_inv_nrm.data_ptr()
        u64[6].value = dq_c.data_ptr() if need_dq else 0
        u64[7].value = dk_c.data_ptr() if need_dk else 0
        u64[8].value = dv_c.data_ptr() if need_dv else 0
        u64[9].value = da_c.data_ptr() if (need_da or need_dab) else 0
        u64[10].value = db_c.data_ptr() if need_db else 0
        u64[11].value = dq_in.data_ptr() if need_dq else 0
        u64[12].value = dk_in.data_ptr() if need_dk else 0
        u64[13].value = dv_in.data_ptr() if need_dv else 0
        u64[14].value = da_logits.data_ptr() if need_da else 0
        u64[15].value = dab_part.data_ptr() if need_dab else 0
        u64[16].value = dbeta_logits.data_ptr() if need_db else 0
        i32[0].value = B
        i32[1].value = T
        i32[2].value = H
        i32[3].value = 1 if need_dq else 0
        i32[4].value = 1 if need_dk else 0
        i32[5].value = 1 if need_dv else 0
        i32[6].value = 1 if need_da else 0
        i32[7].value = 1 if need_dab else 0
        i32[8].value = 1 if need_db else 0
        for i in range(17):
            pa[i] = sc.u64_addr[i]
        for j in range(9):
            pa[17 + j] = sc.i32_addr[j]
        _launch_raw(mod["funcs"]["kda_prep_qkvab_bwd_d64_kernel"], n_blocks, 1, 1, 128, 1, 1, stream_ptr, pa)

        dab = None
        if need_dab:
            if n_blocks == 1:
                dab_f = dab_part.squeeze(0)
            else:
                dab_f = torch.empty((D,), dtype=torch.float32, device=device)
                u64[0].value = dab_part.data_ptr()
                u64[1].value = dab_f.data_ptr()
                i32[0].value = n_blocks
                i32[1].value = D
                pa[0] = sc.u64_addr[0]
                pa[1] = sc.u64_addr[1]
                pa[2] = sc.i32_addr[0]
                pa[3] = sc.i32_addr[1]
                _launch_raw(mod["funcs"]["kda_aux_reduce_rows_kernel"], (D + 255) >> 8, 1, 1, 256, 1, 1, stream_ptr, pa)
            dab = dab_f if dt_ab == torch.float32 else dab_f.to(dtype=dt_ab)

        return (
            dq_in,
            (dk_in if dt_k == x_dtype else dk_in.to(dtype=dt_k)) if need_dk else None,
            (dv_in if dt_v == x_dtype else dv_in.to(dtype=dt_v)) if need_dv else None,
            (da_logits if dt_a == x_dtype else da_logits.to(dtype=dt_a)) if need_da else None,
            dab,
            (dbeta_logits if dt_bl == torch.float32 else dbeta_logits.to(dtype=dt_bl)) if need_db else None,
            None, None, None,
        )


def kda_prep_qkvab_nvrtc(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    a_logits: torch.Tensor,
    a_bias: torch.Tensor,
    beta_logits: torch.Tensor,
    *,
    n_head: int,
    head_dim: int,
    eps: float = 1e-6,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """融合 KDA 前置预处理：转置 `[B,T,H*dh]->[B,H,T,dh]` + q/k FP32 L2-norm + v cast + alpha/beta sigmoid。"""
    if q_in.ndim != 3 or k_in.shape != q_in.shape or v_in.shape != q_in.shape or a_logits.shape != q_in.shape:
        raise ValueError("q_in/k_in/v_in/a_logits 必须为同形 3D [B, T, H * dh]")
    B, T, D = q_in.shape
    H, dh = int(n_head), int(head_dim)
    if H * dh != D:
        raise ValueError(f"n_head ({H}) * head_dim ({dh}) != D ({D})")
    if a_bias.shape != (D,):
        raise ValueError(f"a_bias 形状必须为 ({D},)，得到 {tuple(a_bias.shape)}")
    if beta_logits.shape != (B, T, H):
        raise ValueError(f"beta_logits 形状必须为 ({B}, {T}, {H})，得到 {tuple(beta_logits.shape)}")

    if (
        not force_eager
        and q_in.is_cuda
        and k_in.is_cuda
        and v_in.is_cuda
        and a_logits.is_cuda
        and a_bias.is_cuda
        and beta_logits.is_cuda
        and q_in.dtype in (torch.bfloat16, torch.float32)
        and dh == 64
    ):
        return _KDAPrepQKVABNVRTC.apply(q_in, k_in, v_in, a_logits, a_bias, beta_logits, H, dh, float(eps))

    return _kda_prep_qkvab_eager(
        q_in, k_in, v_in, a_logits, a_bias, beta_logits, n_head=H, head_dim=dh, eps=float(eps),
    )


# ---------------------------------------------------------------------------
# 融合后置算子：kda_out_gate_nvrtc（转置 [B,H,T,dh]->[B,T,H*dh] + bf16 + sigmoid 门乘）
# ---------------------------------------------------------------------------

def _kda_out_gate_eager(rec_out: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    B, H, T, dh = rec_out.shape
    y = rec_out.transpose(1, 2).reshape(B, T, H * dh)
    return (y.float() * torch.sigmoid(g_logits.float())).to(dtype=g_logits.dtype)


class _KDAOutGateNVRTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rec_out: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
        B, H, T, dh = rec_out.shape
        D = H * dh
        device = rec_out.device
        x_dtype = g_logits.dtype

        r_f = rec_out if (rec_out.dtype == torch.float32 and rec_out.is_contiguous()) else rec_out.to(dtype=torch.float32).contiguous()
        g_c = g_logits if g_logits.is_contiguous() else g_logits.contiguous()
        out = torch.empty((B, T, D), dtype=x_dtype, device=device)

        if B > 0 and T > 0 and H > 0 and dh > 0:
            maj, min_ = _device_cap(device)
            mod = _get_aux_kernels(x_dtype, maj, min_)
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            sc = _get_scratch()
            u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
            u64[0].value = r_f.data_ptr()
            u64[1].value = g_c.data_ptr()
            u64[2].value = out.data_ptr()
            i32[0].value = B
            i32[1].value = H
            i32[2].value = T
            i32[3].value = dh
            for i in range(3):
                pa[i] = sc.u64_addr[i]
            for j in range(4):
                pa[3 + j] = sc.i32_addr[j]
            _launch_raw(mod["funcs"]["kda_out_gate_fwd_kernel"], (B * T * H + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        ctx.save_for_backward(r_f, g_c)
        ctx.meta = (B, H, T, dh, x_dtype, rec_out.dtype)
        return out

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        r_f, g_c = ctx.saved_tensors
        B, H, T, dh, x_dtype, dt_r = ctx.meta
        device = r_f.device

        need_dr = ctx.needs_input_grad[0]
        need_dg = ctx.needs_input_grad[1]
        if not (need_dr or need_dg):
            return None, None
        if B == 0 or T == 0 or H == 0 or dh == 0:
            return (
                torch.zeros((B, H, T, dh), dtype=dt_r, device=device) if need_dr else None,
                torch.zeros_like(g_c) if need_dg else None,
            )

        do_c = d_out if (d_out.dtype == x_dtype and d_out.is_contiguous()) else d_out.to(dtype=x_dtype).contiguous()
        dr_f = torch.empty((B, H, T, dh), dtype=torch.float32, device=device) if need_dr else None
        dg_c = torch.empty_like(g_c) if need_dg else None

        maj, min_ = _device_cap(device)
        mod = _get_aux_kernels(x_dtype, maj, min_)
        stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
        sc = _get_scratch()
        u64, i32, pa = sc.u64, sc.i32, sc.ptrs_arr
        u64[0].value = r_f.data_ptr()
        u64[1].value = g_c.data_ptr()
        u64[2].value = do_c.data_ptr()
        u64[3].value = dr_f.data_ptr() if need_dr else 0
        u64[4].value = dg_c.data_ptr() if need_dg else 0
        i32[0].value = B
        i32[1].value = H
        i32[2].value = T
        i32[3].value = dh
        i32[4].value = 1 if need_dr else 0
        i32[5].value = 1 if need_dg else 0
        for i in range(5):
            pa[i] = sc.u64_addr[i]
        for j in range(6):
            pa[5 + j] = sc.i32_addr[j]
        _launch_raw(mod["funcs"]["kda_out_gate_bwd_kernel"], (B * T * H + 3) >> 2, 1, 1, 128, 1, 1, stream_ptr, pa)

        dr = (dr_f if dt_r == torch.float32 else dr_f.to(dtype=dt_r)) if need_dr else None
        return dr, dg_c


def kda_out_gate_nvrtc(
    rec_out: torch.Tensor,
    g_logits: torch.Tensor,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 KDA 出口转置 `[B,H,T,dh]->[B,T,H*dh]` + 精度转换 + `sigmoid(g_logits)` 门控乘法。"""
    if rec_out.ndim != 4:
        raise ValueError(f"rec_out 必须为 4D [B, H, T, dh]，得到 {tuple(rec_out.shape)}")
    B, H, T, dh = rec_out.shape
    if g_logits.shape != (B, T, H * dh):
        raise ValueError(f"g_logits 形状必须为 ({B}, {T}, {H * dh})，得到 {tuple(g_logits.shape)}")

    if (
        not force_eager
        and rec_out.is_cuda
        and g_logits.is_cuda
        and g_logits.dtype in (torch.bfloat16, torch.float32)
    ):
        return _KDAOutGateNVRTC.apply(rec_out, g_logits)

    return _kda_out_gate_eager(rec_out, g_logits)


__all__ = [
    "kda_recurrence",
    "kda_recurrence_eager",
    "kda_prep_qkvab_nvrtc",
    "kda_out_gate_nvrtc",
    "get_kda_kernel_info",
    "compile_kda_cuda_offline",
]
