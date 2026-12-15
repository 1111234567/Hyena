# -*- coding: utf-8 -*-
"""零外依 NVRTC CUDA C++ KDA（Key-Delta Attention）前/反向递归核函数。

设计要点（严格遵循 NVRTC 通用加速规范）：
- 零第三方运行时依赖：仅使用 Python 标准库 ctypes 加载 torch 自带 / 系统 CUDA 的
  nvrtc64_*.dll 与系统 nvcuda.dll；
- 原生 sm_{major}{minor} .cubin 编译与 SHA-256 原子磁盘缓存（不支持原生时自动
  回退 compute_{major}{minor} .ptx），所有二进制缓冲指针显式声明为 ctypes.c_void_p；
- PyTorch 零拷贝流绑定：直接使用 tensor.data_ptr() 与 current_stream().cuda_stream；
- 确定性免原子归约：一个 warp (32 线程) 负责 (bh, col_blk) 的 BV=8 列，采用
  __shfl_xor_sync 完成键维点积与列维归约，分块输出部分和并在 PyTorch 侧求和，
  无 atomicAdd 竞争；
- 分块重算（CKPT_STEP=16 for D<=64, 8 for D=128）：全局状态只按块间隔落盘，
  块内在前向重放与反向传播均复用 32 KiB 共享内存，兼顾低显存与寄存器零溢出；
- 支持 C3（reset_mask 文档边界状态清零）与 C8（init_state / final_state 快照与
  影子步读写）；非 CUDA 或非常规 head_dim 自动无缝回退至同源纯 PyTorch 参考实现。
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import tempfile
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

_CUDA_INITIALIZED = False
_NVRTC_LIB = None
_NVRTC_PATH: str | None = None
_NVRTC_VERSION: tuple[int, int] | None = None
_CU_LIB = None
_CU_CONTEXT = ctypes.c_void_p()
_KERNEL_CACHE: dict[tuple[int, int, int, int, int], dict[str, Any]] = {}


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
    # Linux / POSIX 兼容路径
    if os.name != "nt":
        so_dir = torch_lib
        if so_dir.is_dir():
            candidates.extend(sorted(glob.glob(str(so_dir / "libnvrtc.so*"))))
        candidates.extend(["libnvrtc.so"])

    for p in candidates:
        base = os.path.basename(p).lower()
        if "builtins" in base or "caffe2" in base or ".alt." in base:
            continue
        if Path(p).exists() or os.name != "nt":
            return p
    raise RuntimeError("未找到可用的 NVRTC 动态库（nvrtc64_*.dll / libnvrtc.so）")


def _init_cuda_and_nvrtc() -> None:
    """惰性加载 NVRTC 与 CUDA Driver API，并绑好 ctypes 签名（防 c_char_p 截断）。"""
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
        ctypes.c_void_p,  # f
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # gridDim
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # blockDim
        ctypes.c_uint,    # sharedMemBytes
        ctypes.c_void_p,  # hStream
        ctypes.POINTER(ctypes.c_void_p),  # kernelParams
        ctypes.c_void_p,  # extra
    ]
    cu.cuLaunchKernel.restype = ctypes.c_int

    maj, min_ = ctypes.c_int(), ctypes.c_int()
    rc = nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_))
    if rc != 0:
        raise RuntimeError(f"nvrtcVersion 调用失败：{rc}")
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

    _NVRTC_LIB = nvrtc
    _NVRTC_PATH = nvrtc_path
    _NVRTC_VERSION = (maj.value, min_.value)
    _CU_LIB = cu
    _CUDA_INITIALIZED = True


def _cache_dir() -> Path:
    env = os.environ.get("NVRTC_CACHE_DIR", "").strip()
    if env:
        return Path(env)
    return Path(tempfile.gettempdir()) / "nvrtc_cache"


def _compile_with_cache(source: str, sm_major: int, sm_minor: int, flags: list[str]) -> tuple[bytes, str, bool]:
    """编译 CUDA C++ 为原生 .cubin（必要时回退 .ptx），并带原子 SHA-256 磁盘缓存。"""
    _init_cuda_and_nvrtc()
    nvrtc = _NVRTC_LIB
    disable_cache = os.environ.get("NVRTC_DISABLE_CACHE", "0") == "1"

    key_payload = (
        f"nvrtc={_NVRTC_VERSION}|torch_cuda={torch.version.cuda}|"
        f"sm={sm_major}{sm_minor}|flags={' '.join(flags)}|\n{source}"
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
    cdir = _cache_dir()
    cubin_path = cdir / f"kda_{digest}.cubin"
    ptx_path = cdir / f"kda_{digest}.ptx"

    if not disable_cache:
        if cubin_path.is_file():
            return cubin_path.read_bytes(), "cubin", True
        if ptx_path.is_file():
            return ptx_path.read_bytes(), "ptx", True

    can_cubin = hasattr(nvrtc, "nvrtcGetCUBINSize") and hasattr(nvrtc, "nvrtcGetCUBIN")
    attempts = []
    if can_cubin:
        attempts.append(("cubin", [f"--gpu-architecture=sm_{sm_major}{sm_minor}", *flags]))
    attempts.append(("ptx", [f"--gpu-architecture=compute_{sm_major}{sm_minor}", *flags]))

    last_err = ""
    for kind, opts in attempts:
        prog = ctypes.c_void_p()
        src_bytes = source.encode("utf-8")
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"kda_kernel.cu", 0, None, None)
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

    raise RuntimeError(f"NVRTC 编译全部失败：\n{last_err}")


# ---------------------------------------------------------------------------
# CUDA C++ 核函数源码（严格禁 #define 内放 #pragma unroll；零溢出目标）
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

extern "C" __global__ void kda_fwd_kernel(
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
    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int c = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + c;
    const bool valid_col = (col < DV);

    const int b = bh / H;
    const int n_col_blks = (DV + BV - 1) / BV;
    (void)n_col_blks;

    float s[ROWS_PER_GROUP];
    if (has_init_state && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            s[u] = init_state[state_base + (long long)i * DV + col];
        }
    } else {
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            s[u] = 0.0f;
        }
    }

    for (int t = 0; t < T; ++t) {
        if ((t % CKPT_STEP) == 0) {
            const int chunk_idx = t / CKPT_STEP;
            if (valid_col) {
                const long long ck_base = ((long long)bh * n_chunks + chunk_idx) * HEAD_DIM * DV;
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = g * ROWS_PER_GROUP + u;
                    S_ckpt[ck_base + (long long)i * DV + col] = s[u];
                }
            }
        }

        const bool do_reset = has_reset ? (reset_mask[(long long)b * T + t] != 0) : false;
        const float mask_t = do_reset ? 0.0f : 1.0f;

        const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
        const long long tv_base = ((long long)bh * T + t) * DV;
        const float v_c = valid_col ? v[tv_base + col] : 0.0f;
        const float beta_t = beta[(long long)bh * T + t];

        float dot_k = 0.0f;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            const float a_i = alpha[tk_base + i];
            const float k_i = k[tk_base + i];
            const float s_dec = mask_t * a_i * s[u];
            s[u] = s_dec;
            dot_k += s_dec * k_i;
        }
        const float pred_c = warp_sum_groups(dot_k);
        const float delta_c = v_c - pred_c;

        float dot_q = 0.0f;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            const float k_i = k[tk_base + i];
            const float q_i = q[tk_base + i];
            const float s_new = s[u] + beta_t * k_i * delta_c;
            s[u] = s_new;
            dot_q += s_new * q_i;
        }
        const float out_c = warp_sum_groups(dot_q);
        if (g == 0 && valid_col) {
            out[tv_base + col] = out_c;
        }
    }

    if (has_final_state && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            final_state[state_base + (long long)i * DV + col] = s[u];
        }
    }
}

extern "C" __global__ void kda_bwd_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const unsigned char* __restrict__ reset_mask,
    const float* __restrict__ S_ckpt,
    const float* __restrict__ d_out,
    const float* __restrict__ d_final_state,
    float* __restrict__ dq_part,
    float* __restrict__ dk_part,
    float* __restrict__ dv,
    float* __restrict__ dalpha_part,
    float* __restrict__ dbeta_part,
    float* __restrict__ d_init_state,
    int B,
    int H,
    int T,
    int DV,
    int n_chunks,
    int n_col_blks,
    int has_d_final,
    int has_d_init,
    int has_reset
) {
    __shared__ float sh_S[CKPT_STEP][HEAD_DIM][BV];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int c = tid & 7;
    const int g = tid >> 3;
    const int col = col_blk * BV + c;
    const bool valid_col = (col < DV);
    const int b = bh / H;

    float ds[ROWS_PER_GROUP];
    if (has_d_final && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            ds[u] = d_final_state[state_base + (long long)i * DV + col];
        }
    } else {
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            ds[u] = 0.0f;
        }
    }

    for (int chunk_idx = n_chunks - 1; chunk_idx >= 0; --chunk_idx) {
        const int t0 = chunk_idx * CKPT_STEP;
        const int t1 = min(T, t0 + CKPT_STEP);
        const int L = t1 - t0;

        // 1. 块内前向重放并缓存每步 S_in（mask 后）至共享内存
        float s_rep[ROWS_PER_GROUP];
        if (valid_col) {
            const long long ck_base = ((long long)bh * n_chunks + chunk_idx) * HEAD_DIM * DV;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                s_rep[u] = S_ckpt[ck_base + (long long)i * DV + col];
            }
        } else {
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                s_rep[u] = 0.0f;
            }
        }

        for (int tau = 0; tau < L; ++tau) {
            const int t = t0 + tau;
            const bool do_reset = has_reset ? (reset_mask[(long long)b * T + t] != 0) : false;
            const float mask_t = do_reset ? 0.0f : 1.0f;
            const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
            const long long tv_base = ((long long)bh * T + t) * DV;
            const float v_c = valid_col ? v[tv_base + col] : 0.0f;
            const float beta_t = beta[(long long)bh * T + t];

            float dot_k = 0.0f;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                const float s_in = mask_t * s_rep[u];
                sh_S[tau][i][c] = s_in;
                const float s_dec = alpha[tk_base + i] * s_in;
                s_rep[u] = s_dec;
                dot_k += s_dec * k[tk_base + i];
            }
            const float pred_c = warp_sum_groups(dot_k);
            const float delta_c = v_c - pred_c;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                s_rep[u] += beta_t * k[tk_base + i] * delta_c;
            }
        }
        __syncwarp();

        // 2. 块内反向回传
        for (int tau = L - 1; tau >= 0; --tau) {
            const int t = t0 + tau;
            const bool do_reset = has_reset ? (reset_mask[(long long)b * T + t] != 0) : false;
            const float mask_t = do_reset ? 0.0f : 1.0f;
            const long long tk_base = ((long long)bh * T + t) * HEAD_DIM;
            const long long tv_base = ((long long)bh * T + t) * DV;
            const long long part_k_base = (((long long)bh * n_col_blks + col_blk) * T + t) * HEAD_DIM;

            const float v_c = valid_col ? v[tv_base + col] : 0.0f;
            const float do_c = valid_col ? d_out[tv_base + col] : 0.0f;
            const float beta_t = beta[(long long)bh * T + t];

            // 重算 pred_c 与 delta_c
            float dot_k = 0.0f;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                const float s_in = sh_S[tau][i][c];
                const float s_dec = alpha[tk_base + i] * s_in;
                dot_k += s_dec * k[tk_base + i];
            }
            const float pred_c = warp_sum_groups(dot_k);
            const float delta_c = v_c - pred_c;

            // w_c = sum_i ds_t[i, c] * k[i], 以及 ds_t = ds + q * do_c
            float dot_w = 0.0f;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                const float q_i = q[tk_base + i];
                const float k_i = k[tk_base + i];
                const float ds_t = valid_col ? (ds[u] + q_i * do_c) : 0.0f;
                dot_w += ds_t * k_i;
            }
            const float w_c = warp_sum_groups(dot_w);

            if (g == 0 && valid_col) {
                dv[tv_base + col] = beta_t * w_c;
            }
            const float db_sum = warp_sum_cols(valid_col ? (w_c * delta_c) : 0.0f);
            if (tid == 0) {
                dbeta_part[((long long)bh * n_col_blks + col_blk) * T + t] = db_sum;
            }

            const float bw_c = beta_t * w_c;
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = g * ROWS_PER_GROUP + u;
                const float s_in = sh_S[tau][i][c];
                const float a_i = alpha[tk_base + i];
                const float k_i = k[tk_base + i];
                const float q_i = q[tk_base + i];
                const float s_dec = a_i * s_in;
                const float s_out = s_dec + beta_t * k_i * delta_c;
                const float ds_t = valid_col ? (ds[u] + q_i * do_c) : 0.0f;
                const float ds_dec = ds_t - bw_c * k_i;

                const float dq_i = warp_sum_cols(valid_col ? (s_out * do_c) : 0.0f);
                const float dk_i = warp_sum_cols(valid_col ? (beta_t * (ds_t * delta_c - s_dec * w_c)) : 0.0f);
                const float da_i = warp_sum_cols(valid_col ? (ds_dec * s_in) : 0.0f);

                if (c == 0) {
                    dq_part[part_k_base + i] = dq_i;
                    dk_part[part_k_base + i] = dk_i;
                    dalpha_part[part_k_base + i] = da_i;
                }
                ds[u] = valid_col ? (mask_t * a_i * ds_dec) : 0.0f;
            }
        }
        __syncwarp();
    }

    if (has_d_init && valid_col) {
        const long long state_base = (long long)bh * HEAD_DIM * DV;
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = g * ROWS_PER_GROUP + u;
            d_init_state[state_base + (long long)i * DV + col] = ds[u];
        }
    }
}
"""


def _ckpt_step_for_dim(head_dim: int) -> int:
    return 16 if head_dim <= 64 else 8


def _get_kernels(head_dim: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    if head_dim not in (64, 128):
        raise ValueError(f"NVRTC KDA 核仅支持 head_dim in (64, 128)，得到 {head_dim}")
    ckpt_step = _ckpt_step_for_dim(head_dim)
    bv = 8
    key = (head_dim, bv, ckpt_step, sm_major, sm_minor)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    flags = [
        f"-DHEAD_DIM={head_dim}",
        f"-DBV={bv}",
        f"-DCKPT_STEP={ckpt_step}",
        "--use_fast_math",
    ]
    raw_bin, bin_kind, cache_hit = _compile_with_cache(_CUDA_SOURCE, sm_major, sm_minor, flags)

    cu = _CU_LIB
    mod = ctypes.c_void_p()
    bin_buf = (ctypes.c_ubyte * len(raw_bin)).from_buffer_copy(raw_bin)
    rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(bin_buf, ctypes.c_void_p))
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData 失败 ({bin_kind}): {rc}")

    fwd_fn = ctypes.c_void_p()
    bwd_fn = ctypes.c_void_p()
    rc1 = cu.cuModuleGetFunction(ctypes.byref(fwd_fn), mod, b"kda_fwd_kernel")
    rc2 = cu.cuModuleGetFunction(ctypes.byref(bwd_fn), mod, b"kda_bwd_kernel")
    if rc1 != 0 or rc2 != 0:
        cu.cuModuleUnload(mod)
        raise RuntimeError(f"cuModuleGetFunction 失败：fwd={rc1}, bwd={rc2}")

    def _attr(fn, attr):
        val = ctypes.c_int()
        cu.cuFuncGetAttribute(ctypes.byref(val), attr, fn)
        return int(val.value)

    entry = {
        "module": mod,
        "fwd": fwd_fn,
        "bwd": bwd_fn,
        "ckpt_step": ckpt_step,
        "bv": bv,
        "bin_kind": bin_kind,
        "cache_hit": cache_hit,
        "fwd_local_spill_bytes": _attr(fwd_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "bwd_local_spill_bytes": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        "fwd_regs": _attr(fwd_fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
        "bwd_regs": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_NUM_REGS),
        "bwd_shared_bytes": _attr(bwd_fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
    }
    _KERNEL_CACHE[key] = entry
    return entry


def get_kda_kernel_info(head_dim: int = 64) -> dict[str, Any]:
    """返回已加载 NVRTC KDA 核的架构、缓存命中、寄存器与本地溢出信息（调试/验收用）。"""
    if not torch.cuda.is_available():
        return {"available": False}
    maj, min_ = torch.cuda.get_device_capability()
    info = _get_kernels(head_dim, maj, min_)
    return {
        "available": True,
        "nvrtc_path": _NVRTC_PATH,
        "nvrtc_version": _NVRTC_VERSION,
        "sm": f"sm_{maj}{min_}",
        "bin_kind": info["bin_kind"],
        "cache_hit": info["cache_hit"],
        "ckpt_step": info["ckpt_step"],
        "fwd_local_spill_bytes": info["fwd_local_spill_bytes"],
        "bwd_local_spill_bytes": info["bwd_local_spill_bytes"],
        "fwd_regs": info["fwd_regs"],
        "bwd_regs": info["bwd_regs"],
        "bwd_shared_bytes": info["bwd_shared_bytes"],
    }


def _launch(fn: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int],
            stream_ptr: int, params: list[Any]) -> None:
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
                return_final_state: bool):
        B, H, T, D = q.shape
        DV = v.shape[-1]
        maj, min_ = torch.cuda.get_device_capability(q.device)
        kern = _get_kernels(D, maj, min_)
        ckpt_step = kern["ckpt_step"]
        bv = kern["bv"]
        n_chunks = max(1, (T + ckpt_step - 1) // ckpt_step)
        n_col_blks = (DV + bv - 1) // bv

        q_f = q.contiguous().float()
        k_f = k.contiguous().float()
        v_f = v.contiguous().float()
        a_f = alpha.contiguous().float()
        b_f = beta.contiguous().float()

        if reset_mask is not None:
            r_u8 = reset_mask.contiguous().to(torch.uint8)
            r_ptr = int(r_u8.data_ptr())
            has_reset = 1
        else:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=q.device)
            r_ptr = 0
            has_reset = 0

        if init_state is not None:
            init_f = init_state.contiguous().float()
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
            params = [
                ctypes.c_uint64(int(q_f.data_ptr())),
                ctypes.c_uint64(int(k_f.data_ptr())),
                ctypes.c_uint64(int(v_f.data_ptr())),
                ctypes.c_uint64(int(a_f.data_ptr())),
                ctypes.c_uint64(int(b_f.data_ptr())),
                ctypes.c_uint64(r_ptr),
                ctypes.c_uint64(init_ptr),
                ctypes.c_uint64(int(out.data_ptr())),
                ctypes.c_uint64(int(S_ckpt.data_ptr())),
                ctypes.c_uint64(final_ptr),
                ctypes.c_int32(B),
                ctypes.c_int32(H),
                ctypes.c_int32(T),
                ctypes.c_int32(DV),
                ctypes.c_int32(n_chunks),
                ctypes.c_int32(has_init),
                ctypes.c_int32(has_final),
                ctypes.c_int32(has_reset),
            ]
            _launch(kern["fwd"], (B * H, n_col_blks, 1), (32, 1, 1), stream_ptr, params)

        ctx.save_for_backward(q_f, k_f, v_f, a_f, b_f, r_u8, S_ckpt)
        ctx.meta = (
            B, H, T, D, DV, n_chunks, n_col_blks, maj, min_,
            has_init, has_reset, q.dtype, k.dtype, v.dtype, alpha.dtype, beta.dtype,
            init_state.dtype if init_state is not None else None,
        )
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_final: torch.Tensor | None):
        q_f, k_f, v_f, a_f, b_f, r_u8, S_ckpt = ctx.saved_tensors
        (
            B, H, T, D, DV, n_chunks, n_col_blks, maj, min_,
            has_init, has_reset, dt_q, dt_k, dt_v, dt_a, dt_b, dt_init,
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
            return dq, dk, dv, da, db, None, dinit, None

        kern = _get_kernels(D, maj, min_)
        d_out_f = grad_out.contiguous().float()
        has_d_final = 1 if (grad_final is not None and grad_final.numel() > 0) else 0
        if has_d_final:
            d_final_f = grad_final.contiguous().float()
            d_final_ptr = int(d_final_f.data_ptr())
        else:
            d_final_f = torch.empty(0, dtype=torch.float32, device=q_f.device)
            d_final_ptr = 0

        dq_part = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
        dk_part = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
        dv = torch.empty(B, H, T, DV, dtype=torch.float32, device=q_f.device)
        da_part = torch.empty(B * H, n_col_blks, T, D, dtype=torch.float32, device=q_f.device)
        db_part = torch.empty(B * H, n_col_blks, T, dtype=torch.float32, device=q_f.device)

        if has_init:
            d_init = torch.empty(B, H, D, DV, dtype=torch.float32, device=q_f.device)
            d_init_ptr = int(d_init.data_ptr())
        else:
            d_init = torch.empty(0, dtype=torch.float32, device=q_f.device)
            d_init_ptr = 0

        r_ptr = int(r_u8.data_ptr()) if has_reset else 0
        stream_ptr = int(torch.cuda.current_stream(q_f.device).cuda_stream)
        params = [
            ctypes.c_uint64(int(q_f.data_ptr())),
            ctypes.c_uint64(int(k_f.data_ptr())),
            ctypes.c_uint64(int(v_f.data_ptr())),
            ctypes.c_uint64(int(a_f.data_ptr())),
            ctypes.c_uint64(int(b_f.data_ptr())),
            ctypes.c_uint64(r_ptr),
            ctypes.c_uint64(int(S_ckpt.data_ptr())),
            ctypes.c_uint64(int(d_out_f.data_ptr())),
            ctypes.c_uint64(d_final_ptr),
            ctypes.c_uint64(int(dq_part.data_ptr())),
            ctypes.c_uint64(int(dk_part.data_ptr())),
            ctypes.c_uint64(int(dv.data_ptr())),
            ctypes.c_uint64(int(da_part.data_ptr())),
            ctypes.c_uint64(int(db_part.data_ptr())),
            ctypes.c_uint64(d_init_ptr),
            ctypes.c_int32(B),
            ctypes.c_int32(H),
            ctypes.c_int32(T),
            ctypes.c_int32(DV),
            ctypes.c_int32(n_chunks),
            ctypes.c_int32(n_col_blks),
            ctypes.c_int32(has_d_final),
            ctypes.c_int32(has_init),
            ctypes.c_int32(has_reset),
        ]
        _launch(kern["bwd"], (B * H, n_col_blks, 1), (32, 1, 1), stream_ptr, params)

        dq = dq_part.sum(dim=1).view(B, H, T, D).to(dt_q)
        dk = dk_part.sum(dim=1).view(B, H, T, D).to(dt_k)
        da = da_part.sum(dim=1).view(B, H, T, D).to(dt_a)
        db = db_part.sum(dim=1).view(B, H, T).to(dt_b)
        dv_out = dv.to(dt_v)
        d_init_out = d_init.to(dt_init) if has_init else None
        return dq, dk, dv_out, da, db, None, d_init_out, None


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
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """KDA 递推统一入口：CUDA 且 D in (64, 128) 自动走 NVRTC，否则回退 eager。

    参数：
        q, k, alpha: [B, H, T, D]（alpha 为 (0, 1] 逐通道衰减系数）
        v:           [B, H, T, DV]
        beta:        [B, H, T]（写入步长）
        reset_mask:  [B, T] bool，可选（文档边界 BOS 处清零旧状态）
        init_state:  [B, H, D, DV]，可选（支持影子步只读 / 断点快照注入）
        return_final_state: 是否返回终态 S_T
        force_eager: 强制使用纯 PyTorch 实现（供对照基准测试）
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
        out, final_s = _KDARecurrenceNVRTC.apply(
            q, k, v, alpha, beta, reset_mask, init_state, bool(return_final_state)
        )
        return out, (final_s if return_final_state else None)

    out, final_s = kda_recurrence_eager(q, k, v, alpha, beta, reset_mask=reset_mask, init_state=init_state)
    return out, (final_s if return_final_state else None)
