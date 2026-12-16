# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ MoE 内核：零同步计数/偏移、TensorCore Grouped BF16 GEMM、融合 SwiGLU。

设计要点（严格遵循 NVRTC 通用加速规范）：
- 零第三方运行时依赖：仅使用 Python 标准库 ctypes 加载 nvrtc64_*.dll / libnvrtc.so 与
  nvcuda.dll / libcuda.so；
- 原生 sm_{major}{minor} .cubin 编译与 SHA-256 原子磁盘缓存（不支持原生时自动回退
  compute_{major}{minor} .ptx），所有二进制缓冲指针显式声明为 ctypes.c_void_p；
- PyTorch 零拷贝流绑定：直接使用 tensor.data_ptr() 与 current_stream().cuda_stream；
- 全程 0 次 DtoH 同步，所有核采用网格跨步循环，完整兼容 torch.cuda.CUDAGraph 捕获与复放；
- 非 CUDA 或非 BF16 场景自动无缝回退至数学等价纯 PyTorch 实现。

权重与张量布局契约（1:1 匹配 src/loop_omni.py IsoExpMoE / _GroupedLinear 与 step_003484.pt）：
- A:    [M_total, K]  排序后的按专家分片输入（前向 BF16）
- B:    [E, N, K]     专家权重，采用 nn.Linear / IsoExpMoE 原生 [E, out_features, in_features]
                      布局（如 w_gate/w_up: [E, d_routed, d_model]，w_down: [E, d_model, d_routed]），
                      支持 float32 主权重或 bfloat16 权重，零权重转置/重排即可直接 1:1 替换！
- offs: [E]           int32（或 int64）独占结束偏移 cumsum(counts)，专家 e 覆盖 [start_e, end_e)，
                      其中 start_e = 0 (e == 0) 或 offs[e - 1] (e > 0)，end_e = offs[e]。
- 前向: Y[start_e:end_e, :] = A[start_e:end_e, :] @ B[e].T    -> [M_total, N] (dtype 同 A)
- 反向: dA[start_e:end_e, :] = dY[start_e:end_e, :] @ B[e]    -> [M_total, K] (dtype 同 A)
        dB[e]                = dY[start_e:end_e, :].T @ A[start_e:end_e, :]
                                                              -> [E, N, K]    (dtype 同 B；空专家严格清零)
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

_CUDA_INITIALIZED = False
_NVRTC_LIB = None
_NVRTC_PATH: str | None = None
_NVRTC_VERSION: tuple[int, int] | None = None
_CU_LIB = None
_CU_CONTEXT = ctypes.c_void_p()
_CU_TLS = threading.local()
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}
_MODULE_CACHE: dict[tuple[int, int], dict[str, Any]] = {}


def _device_cap(device: torch.device) -> tuple[int, int]:
    idx = 0 if device.index is None else int(device.index)
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(device)
        _DEVICE_CAP_CACHE[idx] = cap
    return cap


def _find_nvrtc_dll() -> str:
    """定位 nvrtc64_*.dll / libnvrtc.so（优先 PyTorch 内置 CUDA，其次系统 CUDA_PATH）。"""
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


def _init_cuda_and_nvrtc() -> None:
    """惰性加载 NVRTC 与 CUDA Driver API，二进制缓冲严格绑定 ctypes.c_void_p。"""
    global _CUDA_INITIALIZED, _NVRTC_LIB, _NVRTC_PATH, _NVRTC_VERSION, _CU_LIB
    if _CUDA_INITIALIZED:
        return

    nvrtc_path = _find_nvrtc_dll()
    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        nvrtc_dir = str(Path(nvrtc_path).resolve().parent)
        if os.path.isdir(nvrtc_dir):
            os.add_dll_directory(nvrtc_dir)
    nvrtc = ctypes.CDLL(nvrtc_path) if os.name != "nt" else ctypes.WinDLL(nvrtc_path)
    cu = ctypes.CDLL("libcuda.so") if os.name != "nt" else ctypes.WinDLL("nvcuda.dll")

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
    _CU_TLS.ctx_bound = True
    _CUDA_INITIALIZED = True


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str]) -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（失败时回退 .ptx），带原子 SHA-256 磁盘缓存。"""
    _init_cuda_and_nvrtc()
    nvrtc = _NVRTC_LIB
    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1"

    key_payload = (
        f"nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"moe_{digest}.cubin"
    ptx_path = cdir / f"moe_{digest}.ptx"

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
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"moe_kernel.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram 失败：{rc}")
        try:
            c_opts = (ctypes.c_char_p * len(opts))(*[o.encode("utf-8") for o in opts])
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(log_buf, ctypes.c_void_p))
                last_err = (
                    f"{kind} 编译失败 ({nvrtc.nvrtcGetErrorString(rc).decode('utf-8', 'replace')}):\n"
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
                tmp = target_path.with_name(f"{target_path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target_path)
            return raw, kind, False
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    raise RuntimeError(f"NVRTC MoE 编译全部失败：\n{last_err}")


# ---------------------------------------------------------------------------
# 零头文件 NVRTC CUDA C++ 核函数源码
# - TensorCore mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
# - 10 KB SMEM (sh_A[64][40] + sh_B[64][40])，全 MMA 读零 bank conflict
# - 全部核严格网格跨步循环 0 DtoH、0B local spill、支持 CUDAGraph
# ---------------------------------------------------------------------------

_CUDA_SOURCE = r"""
#define BM 64
#define BN 64
#define BK 32
#define BK_STRIDE 40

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
    // PTX cvt.rn.bf16x2.f32 d, a, b: d[31:16] = cvt(a), d[15:0] = cvt(b)
    unsigned int res;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(res) : "f"(hi), "f"(lo));
    return res;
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

// 从 row-major 矩阵 [rows, cols] 加载 [64, 32] 块至 sh[64][40]（无需转置）
static __device__ __forceinline__ void load_tile_row_64x32(
    unsigned short sh[BM][BK_STRIDE],
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 2;         // 0..31
    const int c0 = (tid & 3) * 8;    // 0, 8, 16, 24
    const bool vec_ok = ((total_cols & 7) == 0) && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 32;
        const int r_glb = row_start + r_loc;
        if (vec_ok) {
            uint4 val;
            if (r_glb < row_end) {
                val = *reinterpret_cast<const uint4*>(src + (long long)r_glb * total_cols + col_start + c0);
            } else {
                val = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(&sh[r_loc][c0]) = val;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                sh[r_loc][c0 + j] = (r_glb < row_end && c_glb < total_cols)
                    ? src[(long long)r_glb * total_cols + c_glb]
                    : (unsigned short)0;
            }
        }
    }
}

// 从 row-major 矩阵 [rows, cols] 加载 [32, 64] 块并转置写入 sh[64][40]
static __device__ __forceinline__ void load_tile_trans_32x64(
    unsigned short sh[BN][BK_STRIDE],
    const unsigned short* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 3;         // 0..15 (沿原矩阵行 = 归约维 BK=32)
    const int c0 = (tid & 7) * 8;    // 0, 8, ..., 56 (沿原矩阵列 = 输出维 BN=64)
    const bool vec_ok = ((total_cols & 7) == 0) && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 16;
        const int r_glb = row_start + r_loc;
        if (vec_ok) {
            uint4 val;
            if (r_glb < row_end) {
                val = *reinterpret_cast<const uint4*>(src + (long long)r_glb * total_cols + col_start + c0);
            } else {
                val = make_uint4(0u, 0u, 0u, 0u);
            }
            sh[c0 + 0][r_loc] = (unsigned short)(val.x & 0xffffu);
            sh[c0 + 1][r_loc] = (unsigned short)(val.x >> 16);
            sh[c0 + 2][r_loc] = (unsigned short)(val.y & 0xffffu);
            sh[c0 + 3][r_loc] = (unsigned short)(val.y >> 16);
            sh[c0 + 4][r_loc] = (unsigned short)(val.z & 0xffffu);
            sh[c0 + 5][r_loc] = (unsigned short)(val.z >> 16);
            sh[c0 + 6][r_loc] = (unsigned short)(val.w & 0xffffu);
            sh[c0 + 7][r_loc] = (unsigned short)(val.w >> 16);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                sh[c0 + j][r_loc] = (r_glb < row_end && c_glb < total_cols)
                    ? src[(long long)r_glb * total_cols + c_glb]
                    : (unsigned short)0;
            }
        }
    }
}

// 从 FP32 row-major 权重矩阵 [rows, cols] 直接转 BF16 加载 [64, 32] 至 sh[64][40]（零临时 B_bf16 拷贝）
static __device__ __forceinline__ void load_tile_row_64x32_f32_to_bf16(
    unsigned short sh[BM][BK_STRIDE],
    const float* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 2;         // 0..31
    const int c0 = (tid & 3) * 8;    // 0, 8, 16, 24
    const bool vec_ok = ((total_cols & 3) == 0) && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 32;
        const int r_glb = row_start + r_loc;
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
            *reinterpret_cast<uint4*>(&sh[r_loc][c0]) = packed;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                sh[r_loc][c0 + j] = (r_glb < row_end && c_glb < total_cols)
                    ? f32_to_bf16(src[(long long)r_glb * total_cols + c_glb])
                    : (unsigned short)0;
            }
        }
    }
}

// 从 FP32 row-major 权重矩阵 [rows, cols] 直接转 BF16 并转置加载 [32, 64] 至 sh[64][40]
static __device__ __forceinline__ void load_tile_trans_32x64_f32_to_bf16(
    unsigned short sh[BN][BK_STRIDE],
    const float* __restrict__ src,
    int row_start,
    int row_end,
    int col_start,
    int total_cols,
    int tid
) {
    const int r0 = tid >> 3;         // 0..15
    const int c0 = (tid & 7) * 8;    // 0, 8, ..., 56
    const bool vec_ok = ((total_cols & 3) == 0) && (col_start + c0 + 7 < total_cols);

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r0 + p * 16;
        const int r_glb = row_start + r_loc;
        if (vec_ok) {
            if (r_glb < row_end) {
                const float* row_p = src + (long long)r_glb * total_cols + col_start + c0;
                const float4 v0 = *reinterpret_cast<const float4*>(row_p);
                const float4 v1 = *reinterpret_cast<const float4*>(row_p + 4);
                sh[c0 + 0][r_loc] = f32_to_bf16(v0.x);
                sh[c0 + 1][r_loc] = f32_to_bf16(v0.y);
                sh[c0 + 2][r_loc] = f32_to_bf16(v0.z);
                sh[c0 + 3][r_loc] = f32_to_bf16(v0.w);
                sh[c0 + 4][r_loc] = f32_to_bf16(v1.x);
                sh[c0 + 5][r_loc] = f32_to_bf16(v1.y);
                sh[c0 + 6][r_loc] = f32_to_bf16(v1.z);
                sh[c0 + 7][r_loc] = f32_to_bf16(v1.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh[c0 + j][r_loc] = (unsigned short)0;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int c_glb = col_start + c0 + j;
                sh[c0 + j][r_loc] = (r_glb < row_end && c_glb < total_cols)
                    ? f32_to_bf16(src[(long long)r_glb * total_cols + c_glb])
                    : (unsigned short)0;
            }
        }
    }
}

// 执行 2 次 k-step（共 BK=32）的 warp-level TensorCore MMA 累加
static __device__ __forceinline__ void mma_tile_k32(
    float acc[2][4][4],
    const unsigned short sh_A[BM][BK_STRIDE],
    const unsigned short sh_B[BN][BK_STRIDE],
    int warp_m,
    int warp_n,
    int g,
    int t
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int k_off = ks * 16;
        unsigned int a0[2], a1[2], a2[2], a3[2];
        unsigned int b0[4], b1[4];

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int row0 = warp_m * 32 + mi * 16 + g;
            const int row1 = row0 + 8;
            const unsigned int* pA0 = reinterpret_cast<const unsigned int*>(&sh_A[row0][k_off]);
            const unsigned int* pA1 = reinterpret_cast<const unsigned int*>(&sh_A[row1][k_off]);
            a0[mi] = pA0[t];
            a1[mi] = pA1[t];
            a2[mi] = pA0[t + 4];
            a3[mi] = pA1[t + 4];
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col_b = warp_n * 32 + ni * 8 + g;
            const unsigned int* pB = reinterpret_cast<const unsigned int*>(&sh_B[col_b][k_off]);
            b0[ni] = pB[t];
            b1[ni] = pB[t + 4];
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

// 写出 [64, 64] FP32 累加器至 BF16 输出矩阵 [rows, cols]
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

// 写出 [64, 64] FP32 累加器至 FP32 输出矩阵 [rows, cols]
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
                    *reinterpret_cast<float2*>(out + (long long)r0 * total_cols + c0) =
                        make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r1 < row_end) {
                    *reinterpret_cast<float2*>(out + (long long)r1 * total_cols + c0) =
                        make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            } else {
                if (r0 < row_end) {
                    if (c0 < total_cols) out[(long long)r0 * total_cols + c0] = acc[mi][ni][0];
                    if (c0 + 1 < total_cols) out[(long long)r0 * total_cols + c0 + 1] = acc[mi][ni][1];
                }
                if (r1 < row_end) {
                    if (c0 < total_cols) out[(long long)r1 * total_cols + c0] = acc[mi][ni][2];
                    if (c0 + 1 < total_cols) out[(long long)r1 * total_cols + c0 + 1] = acc[mi][ni][3];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1) Forward: Y[start_e:end_e, N] = A[start_e:end_e, K] @ B[e, N, K]^T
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
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BN - 1) / BN;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) {
            continue;
        }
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
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int k0 = 0; k0 < K; k0 += BK) {
                load_tile_row_64x32(sh_A, A, m0, m_end, k0, K, tid);
                load_tile_row_64x32(sh_B, Be, n0, N, k0, K, tid);
                __syncthreads();
                mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
                __syncthreads();
            }

            store_tile_bf16(Y, acc, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 1b) Forward (FP32 主权重直读): Y = A(bf16) @ B(f32)^T，消除 B.to(bf16) 临时拷贝与发射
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
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int n_tiles = (N + BN - 1) / BN;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) {
            continue;
        }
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
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int k0 = 0; k0 < K; k0 += BK) {
                load_tile_row_64x32(sh_A, A, m0, m_end, k0, K, tid);
                load_tile_row_64x32_f32_to_bf16(sh_B, Be, n0, N, k0, K, tid);
                __syncthreads();
                mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
                __syncthreads();
            }

            store_tile_bf16(Y, acc, m0, m_end, n0, N, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 2) Backward dA: dA[start_e:end_e, K] = dY[start_e:end_e, N] @ B[e, N, K]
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
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) {
            continue;
        }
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
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int n0 = 0; n0 < N; n0 += BK) {
                load_tile_row_64x32(sh_A, dY, m0, m_end, n0, N, tid);
                load_tile_trans_32x64(sh_B, Be, n0, N, k0, K, tid);
                __syncthreads();
                mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
                __syncthreads();
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 2b) Backward dA (FP32 主权重直读): dA = dY(bf16) @ B(f32)，消除 B.to(bf16) 拷贝
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_nn_bf16_w32_kernel(
    const unsigned short* __restrict__ dY,
    const float* __restrict__ B,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dA,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int k_tiles = (K + BN - 1) / BN;
    int tile_id = blockIdx.x;
    int tile_base = 0;

    for (int e = 0; e < E; ++e) {
        const int m_start = (e == 0) ? 0 : offs[e - 1];
        const int m_end = offs[e];
        const int m_len = m_end - m_start;
        if (m_len <= 0) {
            continue;
        }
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
                    acc[mi][ni][0] = 0.0f;
                    acc[mi][ni][1] = 0.0f;
                    acc[mi][ni][2] = 0.0f;
                    acc[mi][ni][3] = 0.0f;
                }
            }

            for (int n0 = 0; n0 < N; n0 += BK) {
                load_tile_row_64x32(sh_A, dY, m0, m_end, n0, N, tid);
                load_tile_trans_32x64_f32_to_bf16(sh_B, Be, n0, N, k0, K, tid);
                __syncthreads();
                mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
                __syncthreads();
            }

            store_tile_bf16(dA, acc, m0, m_end, k0, K, warp_m, warp_n, g, t);
            tile_id += gridDim.x;
        }
        tile_base += e_tiles;
    }
}

// ---------------------------------------------------------------------------
// 3a) Backward dB (FP32 输出): dB[e, N, K] = dY[start_e:end_e, N]^T @ A[start_e:end_e, K]
//     空专家 M_e == 0 时自动向 dB[e] 全量写 0，无需额外清零核！
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dw_f32_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ A,
    const int* __restrict__ offs,
    float* __restrict__ dB,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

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

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = 0.0f;
                acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f;
                acc[mi][ni][3] = 0.0f;
            }
        }

        for (int m0 = m_start; m0 < m_end; m0 += BK) {
            load_tile_trans_32x64(sh_A, dY, m0, m_end, n0, N, tid);
            load_tile_trans_32x64(sh_B, A, m0, m_end, k0, K, tid);
            __syncthreads();
            mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
            __syncthreads();
        }

        float* dBe = dB + (long long)e * N * K;
        store_tile_f32(dBe, acc, n0, N, k0, K, warp_m, warp_n, g, t);
    }
}

// ---------------------------------------------------------------------------
// 3b) Backward dB (BF16 输出): 同上，直接输出 BF16
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void grouped_gemm_dw_bf16_kernel(
    const unsigned short* __restrict__ dY,
    const unsigned short* __restrict__ A,
    const int* __restrict__ offs,
    unsigned short* __restrict__ dB,
    int E,
    int N,
    int K
) {
    __shared__ unsigned short sh_A[BM][BK_STRIDE];
    __shared__ unsigned short sh_B[BN][BK_STRIDE];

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

        float acc[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                acc[mi][ni][0] = 0.0f;
                acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f;
                acc[mi][ni][3] = 0.0f;
            }
        }

        for (int m0 = m_start; m0 < m_end; m0 += BK) {
            load_tile_trans_32x64(sh_A, dY, m0, m_end, n0, N, tid);
            load_tile_trans_32x64(sh_B, A, m0, m_end, k0, K, tid);
            __syncthreads();
            mma_tile_k32(acc, sh_A, sh_B, warp_m, warp_n, g, t);
            __syncthreads();
        }

        unsigned short* dBe = dB + (long long)e * N * K;
        store_tile_bf16(dBe, acc, n0, N, k0, K, warp_m, warp_n, g, t);
    }
}

// ---------------------------------------------------------------------------
// 4) 融合 SwiGLU 前/反向核（支持 packed [M, 2*D] 与分离 [M, D] 两种模式，BF16/FP32）
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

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
        const float dg = dy * u * sig * (1.0f + g * (1.0f - sig));
        const float du = dy * silu_g;
        dgate_ptr[off] = f32_to_bf16(dg);
        dup_base[off] = f32_to_bf16(du);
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
        const float g = gate_ptr[off];
        const float u = up_base[off];
        out_ptr[idx] = silu_f32(g) * u;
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
"""

_KERNEL_NAMES = (
    "grouped_gemm_nt_bf16_kernel",
    "grouped_gemm_nt_bf16_w32_kernel",
    "grouped_gemm_nn_bf16_kernel",
    "grouped_gemm_nn_bf16_w32_kernel",
    "grouped_gemm_dw_f32_kernel",
    "grouped_gemm_dw_bf16_kernel",
    "fused_swiglu_fwd_bf16_kernel",
    "fused_swiglu_bwd_bf16_kernel",
    "fused_swiglu_fwd_f32_kernel",
    "fused_swiglu_bwd_f32_kernel",
)


def _get_module(sm_major: int, sm_minor: int) -> dict[str, Any]:
    key = (sm_major, sm_minor)
    cached = _MODULE_CACHE.get(key)
    if cached is not None:
        return cached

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


def _launch(
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    stream_ptr: int,
    params: list[Any],
) -> None:
    _ensure_thread_ctx()
    c_params = (ctypes.c_void_p * len(params))(*[ctypes.addressof(p) for p in params])
    rc = _CU_LIB.cuLaunchKernel(
        fn,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        0,
        ctypes.c_void_p(stream_ptr),
        c_params,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel 失败：{rc}")


# ---------------------------------------------------------------------------
# 1. 零 DtoH 专家计数与偏移（替代 torch.bincount）
# ---------------------------------------------------------------------------

def expert_counts_and_offsets(
    expert_ids: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """使用 zeros.scatter_add_ + cumsum 计算专家计数与独占结束偏移（0 次 DtoH 同步）。

    参数：
        expert_ids: 任意形状整型张量，元素值位于 [0, num_experts)
        num_experts: 专家总数 E（> 0）

    返回：
        counts: [E] torch.int64（各专家 token 计数，与 torch.bincount(..., minlength=E) 精确一致）
        offs:   [E] torch.int32（cumsum(counts)，供 grouped_bf16_gemm 使用的独占结束偏移）
    """
    E = int(num_experts)
    if E <= 0:
        raise ValueError(f"num_experts 必须 > 0，得到 {num_experts}")
    idx = expert_ids.reshape(-1)
    if idx.dtype != torch.int64:
        idx = idx.to(dtype=torch.int64)
    counts = torch.zeros(E, dtype=torch.int64, device=idx.device)
    if idx.numel() > 0:
        ones = torch.ones_like(idx, dtype=torch.int64)
        counts.scatter_add_(0, idx, ones)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return counts, offs


# ---------------------------------------------------------------------------
# 2. Grouped BF16 GEMM（TensorCore NVRTC + 纯 PyTorch CPU/非 BF16 安全回退）
# ---------------------------------------------------------------------------

def grouped_bf16_gemm_eager(
    A: torch.Tensor,
    B: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """纯 PyTorch 参考实现：Y[start_e:end_e] = A[start_e:end_e] @ B[e].T。

    形状契约：
        A:    [M_total, K]
        B:    [E, N, K]（[E, out_features, in_features]，1:1 对齐 IsoExpMoE / _GroupedLinear）
        offs: [E] int32/int64 独占结束偏移
    """
    M_total, K = A.shape
    E, N, K_b = B.shape
    if K != K_b:
        raise ValueError(f"A 与 B 的 K 维不匹配：{K} vs {K_b}")
    if offs.shape != (E,):
        raise ValueError(f"offs 形状必须为 ({E},)，得到 {tuple(offs.shape)}")
    if M_total == 0:
        # 保留对 A/B 的 autograd 图依赖（返回 0 行输出但梯度正常回传 0）
        return (A.new_zeros((0, N)) + (B.sum() * 0.0).to(dtype=A.dtype))

    offs_list = offs.to(dtype=torch.int64).tolist()
    outs: list[torch.Tensor] = []
    start = 0
    for e in range(E):
        end = offs_list[e]
        if end > start:
            w_e = B[e].to(dtype=A.dtype)
            outs.append(F.linear(A[start:end], w_e))
        else:
            # 维持空专家对 B[e] 的零梯度图连通性
            outs.append((B[e].sum() * 0.0).to(dtype=A.dtype).expand(0, N))
        start = end
    return torch.cat(outs, dim=0)


class _GroupedBF16GemmNVRTC(torch.autograd.Function):
    """零 DtoH NVRTC TensorCore Grouped BF16 GEMM Autograd 桥接。

    布局契约（严格匹配 src/loop_omni.py _GroupedLinear 与 IsoExpMoE）：
        A:    [M_total, K] bfloat16
        B:    [E, N, K]    bfloat16 或 float32（[E, out_features, in_features]）
        offs: [E]          int32（独占结束偏移）
    """

    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        M_total, K = A.shape
        E, N, _ = B.shape
        maj, min_ = _device_cap(A.device)
        mod = _get_module(maj, min_)

        A_c = A.contiguous()
        B_c = B.contiguous()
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
                if B_c.dtype == torch.float32
                else "grouped_gemm_nt_bf16_kernel"
            )
            params = [
                ctypes.c_uint64(int(A_c.data_ptr())),
                ctypes.c_uint64(int(B_c.data_ptr())),
                ctypes.c_uint64(int(offs_i32.data_ptr())),
                ctypes.c_uint64(int(Y.data_ptr())),
                ctypes.c_int32(E),
                ctypes.c_int32(N),
                ctypes.c_int32(K),
            ]
            _launch(mod["fns"][fn_name], (grid_x, 1, 1), (128, 1, 1), stream_ptr, params)

        ctx.save_for_backward(A_c, B_c, offs_i32)
        ctx.meta = (E, N, K, maj, min_)
        return Y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        A_c, B_c, offs_i32 = ctx.saved_tensors
        E, N, K, maj, min_ = ctx.meta
        M_total = A_c.size(0)
        need_da = ctx.needs_input_grad[0]
        need_db = ctx.needs_input_grad[1]

        if M_total == 0 or N == 0 or K == 0 or E == 0:
            dA = torch.zeros_like(A_c) if need_da else None
            dB = torch.zeros_like(B_c) if need_db else None
            return dA, dB, None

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
                if B_c.dtype == torch.float32
                else "grouped_gemm_nn_bf16_kernel"
            )
            params_da = [
                ctypes.c_uint64(int(dY_c.data_ptr())),
                ctypes.c_uint64(int(B_c.data_ptr())),
                ctypes.c_uint64(int(offs_i32.data_ptr())),
                ctypes.c_uint64(int(dA.data_ptr())),
                ctypes.c_int32(E),
                ctypes.c_int32(N),
                ctypes.c_int32(K),
            ]
            _launch(mod["fns"][fn_da], (grid_x, 1, 1), (128, 1, 1), stream_ptr, params_da)

        dB = None
        if need_db:
            n_tiles = (N + 63) // 64
            k_tiles = (K + 63) // 64
            total_w_tiles = max(1, E * n_tiles * k_tiles)
            grid_w = min(total_w_tiles, mod["sm_count"] * 8)
            if B_c.dtype == torch.bfloat16:
                dB = torch.empty((E, N, K), dtype=torch.bfloat16, device=A_c.device)
                dw_fn = mod["fns"]["grouped_gemm_dw_bf16_kernel"]
            else:
                dB = torch.empty((E, N, K), dtype=torch.float32, device=A_c.device)
                dw_fn = mod["fns"]["grouped_gemm_dw_f32_kernel"]

            params_db = [
                ctypes.c_uint64(int(dY_c.data_ptr())),
                ctypes.c_uint64(int(A_c.data_ptr())),
                ctypes.c_uint64(int(offs_i32.data_ptr())),
                ctypes.c_uint64(int(dB.data_ptr())),
                ctypes.c_int32(E),
                ctypes.c_int32(N),
                ctypes.c_int32(K),
            ]
            _launch(dw_fn, (grid_w, 1, 1), (128, 1, 1), stream_ptr, params_db)
            if dB.dtype != B_c.dtype:
                dB = dB.to(dtype=B_c.dtype)

        return dA, dB, None


def grouped_bf16_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    offs: torch.Tensor,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """分组矩阵乘统一入口：CUDA (sm_80+) BF16 自动走 NVRTC TensorCore，否则回退纯 PyTorch。

    布局契约（1:1 匹配 src/loop_omni.py _GroupedLinear / IsoExpMoE）：
        A:    [M_total, K]  排序后的按专家分片输入张量
        B:    [E, N, K]     专家权重（[E, out_features, in_features]），支持 float32 主权重或 bfloat16
        offs: [E]           int32/int64 独占结束偏移（由 expert_counts_and_offsets 或 cumsum 生成）
        返回: [M_total, N]  与 A 同 dtype；专家 e 输出 Y[start_e:end_e] = A[start_e:end_e] @ B[e].T
    """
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
        return _GroupedBF16GemmNVRTC.apply(A, B, offs)

    return grouped_bf16_gemm_eager(A, B, offs)


# ---------------------------------------------------------------------------
# 3. 融合 SwiGLU（支持 fused_swiglu(gate_up) 与 fused_swiglu(gate, up)）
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
            params = [
                ctypes.c_uint64(int(gu_c.data_ptr())),
                ctypes.c_uint64(0),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_int64(rows),
                ctypes.c_int32(D),
                ctypes.c_int32(1),
            ]
            _launch(mod["fns"][fn_name], (grid_x, 1, 1), (256, 1, 1), stream_ptr, params)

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
            params = [
                ctypes.c_uint64(int(gu_c.data_ptr())),
                ctypes.c_uint64(0),
                ctypes.c_uint64(int(dout_c.data_ptr())),
                ctypes.c_uint64(int(dgu.data_ptr())),
                ctypes.c_uint64(0),
                ctypes.c_int64(rows),
                ctypes.c_int32(D),
                ctypes.c_int32(1),
            ]
            _launch(mod["fns"][fn_name], (grid_x, 1, 1), (256, 1, 1), stream_ptr, params)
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
            params = [
                ctypes.c_uint64(int(g_c.data_ptr())),
                ctypes.c_uint64(int(u_c.data_ptr())),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_int64(rows),
                ctypes.c_int32(D),
                ctypes.c_int32(0),
            ]
            _launch(mod["fns"][fn_name], (grid_x, 1, 1), (256, 1, 1), stream_ptr, params)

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
            params = [
                ctypes.c_uint64(int(g_c.data_ptr())),
                ctypes.c_uint64(int(u_c.data_ptr())),
                ctypes.c_uint64(int(dout_c.data_ptr())),
                ctypes.c_uint64(int(dg.data_ptr())),
                ctypes.c_uint64(int(du.data_ptr())),
                ctypes.c_int64(rows),
                ctypes.c_int32(D),
                ctypes.c_int32(0),
            ]
            _launch(mod["fns"][fn_name], (grid_x, 1, 1), (256, 1, 1), stream_ptr, params)
        return dg, du.to(dtype=up_dtype)


def fused_swiglu(
    gate_up: torch.Tensor,
    up: torch.Tensor | None = None,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """融合 SwiGLU：计算 silu(gate) * up（支持 packed [..., 2*D] 或分离 (gate, up) 两种调用）。

    参数：
        gate_up: 当 up is None 时形状 [..., 2*D]（前 D 为 gate，后 D 为 up）；
                 当 up is not None 时作为 gate，形状 [..., D]
        up:      可选，形状与 gate 一致的 up 张量
        force_eager: 强制纯 PyTorch 回退（供对照测试）
    """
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


def grouped_swiglu_nvrtc(
    xe: torch.Tensor,
    offs: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """按专家排序后的完整 MoE SwiGLU（0 DtoH、CUDAGraph 兼容、1:1 匹配 IsoExpMoE 权重形状）。"""
    g = grouped_bf16_gemm(xe, w_gate, offs, force_eager=force_eager)
    u = grouped_bf16_gemm(xe, w_up, offs, force_eager=force_eager)
    h = fused_swiglu(g, u, force_eager=force_eager)
    return grouped_bf16_gemm(h, w_down, offs, force_eager=force_eager)
