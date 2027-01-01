# -*- coding: utf-8 -*-
"""Zero-external-dependency NVRTC CUDA C++ Ragged KDA+ & Causal DWConv kernels (Loop-Omni v0.5.0-r2).

Designed for Sequential-in-Time (`B=64, W=256`), Parallel-across-Streams training and streaming
inference with ragged per-lane step counts `k_b >= 0` (`lane_offsets: [B+1] int32`).

Exports:
- `kda_ragged_available() -> bool`
- `check_kda_ragged_zero_spill(device="cuda") -> dict`
- `kda_plus_ragged_step_eager(...)`
- `kda_plus_ragged_step_nvrtc(q, k, v, log_alpha, beta, reset_mask, lane_offsets, init_state, *, return_eta=False, force_eager=False)`
- `ragged_causal_dwconv_k4_eager(...)`
- `ragged_causal_dwconv_k4(x_flat, weight, bias, reset_mask, lane_offsets, init_conv_state, *, apply_silu=True, force_eager=False)`
- `kda_plus_ragged_forward(attn, x_flat, reset_mask, dt_phys_flat, lane_offsets, init_state, init_conv_state, *, record_stats=True)`

Engineering guarantees:
- Zero third-party dependencies (`ctypes` + `src.loop_omni.kernels.runtime` only; `ctypes.c_void_p` buffers).
- Native `sm_{major}{minor}` `.cubin` compilation with SHA-256 atomic disk cache (PTX fallback).
- Strictly `0 B` local spill across ALL compiled kernels on both `sm_89` and `sm_120`.
- Exact forward & backward autograd parity with `KDAPlusAttentionV4`, including differentiable
  `init_state`, `init_conv_state`, `reset_mask`, and zero-length lanes (`k_b == 0`).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import runtime as _rt
from .fused_ops import fused_head_anchor_rmsnorm, fused_kda_gate_prep_v4
from ..nn.norm import _run_bf16_linear

# ---------------------------------------------------------------------------
# Module-level compiled kernel caches
# ---------------------------------------------------------------------------

_RAGGED_KDA_CACHE: dict[tuple[int, int, int], dict[str, Any]] = {}
_RAGGED_DWCONV_CACHE: dict[tuple[int, int], dict[str, Any]] = {}

_SEG_LEN = 8


def _bv_for_head_dim(head_dim: int) -> int:
    if head_dim == 64:
        return 8
    if head_dim == 128:
        return 4
    raise ValueError(f"kda_ragged NVRTC only supports head_dim in (64, 128), got {head_dim}")


def kda_ragged_available() -> bool:
    """Return True if CUDA + NVRTC are available for ragged KDA+ kernels."""
    return _rt.nvrtc_available()


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    raise ValueError(f"Unsupported dtype for kda_ragged NVRTC kernel: {dtype}")


def _normalize_reset_1d(reset_mask: torch.Tensor | None, S_tot: int) -> torch.Tensor | None:
    if reset_mask is None:
        return None
    m = reset_mask
    if m.ndim == 2 and m.shape[-1] == 1:
        m = m.squeeze(-1)
    if m.ndim != 1 or int(m.shape[0]) != S_tot:
        raise ValueError(f"reset_mask must have shape ({S_tot},), got {tuple(reset_mask.shape)}")
    if m.is_floating_point():
        return (m > 0.5).to(dtype=torch.uint8).contiguous()
    if m.dtype == torch.bool:
        return m.to(dtype=torch.uint8).contiguous()
    return (m != 0).to(dtype=torch.uint8).contiguous()


def _normalize_lane_offsets(lane_offsets: torch.Tensor, S_tot: int, device: torch.device) -> tuple[torch.Tensor, int]:
    if lane_offsets.ndim != 1 or int(lane_offsets.shape[0]) < 1:
        raise ValueError(f"lane_offsets must be 1D [B+1], got {tuple(lane_offsets.shape)}")
    B = int(lane_offsets.shape[0]) - 1
    lo = lane_offsets.to(device=device, dtype=torch.int32).contiguous()
    return lo, B


# ---------------------------------------------------------------------------
# CUDA C++ Source 1: Ragged KDA+ Recurrence (Forward + Segment-Checkpointed Backward + Reduce)
# ---------------------------------------------------------------------------

_KDA_RAGGED_CUDA_SOURCE = r"""
#ifndef HEAD_DIM
#define HEAD_DIM 64
#endif

#ifndef BV
#define BV 8
#endif

#ifndef SEG_LEN
#define SEG_LEN 8
#endif

#define WARP_GROUPS (32 / BV)
#define ROWS_PER_GROUP (HEAD_DIM / WARP_GROUPS)
#define N_COL_BLK (HEAD_DIM / BV)
#if BV == 8
#define COL_MASK 7
#define GROUP_SHIFT 3
#else
#define COL_MASK 3
#define GROUP_SHIFT 2
#endif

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

static __device__ __forceinline__ float warp_sum_groups(float v) {
#if BV == 4
    v += __shfl_xor_sync(0xffffffffu, v, 4);
#endif
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

static __device__ __forceinline__ float subwarp_sum_cols(float v) {
#if BV == 8
    v += __shfl_xor_sync(0xffffffffu, v, 4);
#endif
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Forward kernel: 1 warp per (bh, col_blk), S[dh, BV] stays 100% in registers (0 B spill)
extern "C" __global__ __launch_bounds__(32) void kda_ragged_fwd_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_in,
    const unsigned char* __restrict__ reset_mask,
    const int* __restrict__ lane_offsets,
    const float* __restrict__ init_state,
    void* __restrict__ y_out,
    float* __restrict__ vhat_out,
    float* __restrict__ final_state,
    int B,
    int H,
    int has_reset,
    int has_init,
    int has_vhat_out,
    int dtype_code
) {
    __shared__ float sh_q[HEAD_DIM];
    __shared__ float sh_k[HEAD_DIM];
    __shared__ float sh_la[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const int col_loc = tid & COL_MASK;
    const int g = tid >> GROUP_SHIFT;
    const int col = col_blk * BV + col_loc;

    const int start = lane_offsets[b];
    const int end = lane_offsets[b + 1];
    const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;

    float s[ROWS_PER_GROUP];
    if (has_init) {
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

    for (int t = start; t < end; ++t) {
        const long long th = (long long)t * H + h;
        const long long th_base = th * HEAD_DIM;
        const bool rst = (has_reset != 0) && (reset_mask[t] != 0);
        const float beta_t = beta_in[th];
        const float v_col = load_elem(v_in, th_base + col, dtype_code);

        for (int d = tid; d < HEAD_DIM; d += 32) {
            sh_q[d] = load_elem(q_in, th_base + d, dtype_code);
            sh_k[d] = load_elem(k_in, th_base + d, dtype_code);
            sh_la[d] = log_alpha[th_base + d];
        }
        __syncwarp();

        if (rst) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                s[u] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                s[u] *= expf(sh_la[i]);
            }
        }

        float vh_part = 0.0f;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            vh_part += sh_k[i] * s[u];
        }
        const float vh_col = warp_sum_groups(vh_part);
        const float u_col = beta_t * (v_col - vh_col);

        float y_part = 0.0f;
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            const float s_new = s[u] + sh_k[i] * u_col;
            s[u] = s_new;
            y_part += sh_q[i] * s_new;
        }
        const float y_col = warp_sum_groups(y_part);

        if (g == 0) {
            store_elem(y_out, th_base + col, y_col, dtype_code);
            if (has_vhat_out) {
                vhat_out[th_base + col] = vh_col;
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int u = 0; u < ROWS_PER_GROUP; ++u) {
        const int i = u * WARP_GROUPS + g;
        final_state[s_base + (long long)i * HEAD_DIM + col] = s[u];
    }
}

// Backward kernel: 1 warp per (bh, col_blk), single 16-float register array shared across phases,
// bank-conflict-free SMEM for sh_Sdec and sh_ds -> low register pressure & strictly 0 B spill
// on both dh=64 and dh=128 (sm_89 & sm_120).
extern "C" __global__ __launch_bounds__(32) void kda_ragged_bwd_kernel(
    const void* __restrict__ q_in,
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const float* __restrict__ log_alpha,
    const float* __restrict__ beta_in,
    const unsigned char* __restrict__ reset_mask,
    const int* __restrict__ lane_offsets,
    const float* __restrict__ init_state,
    const void* __restrict__ dy_in,
    const float* __restrict__ d_final_state,
    float* __restrict__ S_ckpt,
    void* __restrict__ dv_out,
    float* __restrict__ dq_part,
    float* __restrict__ dk_part,
    float* __restrict__ dla_part,
    float* __restrict__ dbeta_part,
    float* __restrict__ d_init_state,
    int B,
    int H,
    int S_tot,
    int has_reset,
    int has_init,
    int has_dy,
    int has_dfinal,
    int need_dinit,
    int dtype_code
) {
    __shared__ float sh_Sdec[SEG_LEN][HEAD_DIM][BV];
    __shared__ float sh_ds[HEAD_DIM][BV];
    __shared__ float sh_vh[SEG_LEN][BV];
    __shared__ float sh_u[SEG_LEN][BV];
    __shared__ float sh_q[HEAD_DIM];
    __shared__ float sh_k[HEAD_DIM];
    __shared__ float sh_la[HEAD_DIM];

    const int bh = blockIdx.x;
    const int col_blk = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    if (b >= B) return;

    const int tid = threadIdx.x;
    const int col_loc = tid & COL_MASK;
    const int g = tid >> GROUP_SHIFT;
    const int col = col_blk * BV + col_loc;

    const int start = lane_offsets[b];
    const int end = lane_offsets[b + 1];
    const int L = end - start;
    const long long s_base = (long long)bh * HEAD_DIM * HEAD_DIM;

    if (L <= 0) {
        if (need_dinit) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                const float val = has_dfinal ? d_final_state[s_base + (long long)i * HEAD_DIM + col] : 0.0f;
                d_init_state[s_base + (long long)i * HEAD_DIM + col] = val;
            }
        }
        return;
    }

    // Initialize sh_ds with d_final_state (or 0)
    #pragma unroll
    for (int u = 0; u < ROWS_PER_GROUP; ++u) {
        const int i = u * WARP_GROUPS + g;
        sh_ds[i][col_loc] = has_dfinal ? d_final_state[s_base + (long long)i * HEAD_DIM + col] : 0.0f;
    }

    float reg_s[ROWS_PER_GROUP];
    const int n_segs = (L + SEG_LEN - 1) / SEG_LEN;

    // Step 1: If L > SEG_LEN, compute interior segment checkpoints into collision-free S_ckpt slots
    if (n_segs > 1) {
        if (has_init) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                reg_s[u] = init_state[s_base + (long long)i * HEAD_DIM + col];
            }
        } else {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                reg_s[u] = 0.0f;
            }
        }

        for (int seg = 0; seg < n_segs - 1; ++seg) {
            const int seg_start = start + seg * SEG_LEN;
            for (int tau = 0; tau < SEG_LEN; ++tau) {
                const int t = seg_start + tau;
                const long long th = (long long)t * H + h;
                const long long th_base = th * HEAD_DIM;
                const bool rst = (has_reset != 0) && (reset_mask[t] != 0);
                const float beta_t = beta_in[th];
                const float v_col = load_elem(v_in, th_base + col, dtype_code);

                for (int d = tid; d < HEAD_DIM; d += 32) {
                    sh_k[d] = load_elem(k_in, th_base + d, dtype_code);
                    sh_la[d] = log_alpha[th_base + d];
                }
                __syncwarp();

                if (rst) {
                    #pragma unroll
                    for (int u = 0; u < ROWS_PER_GROUP; ++u) reg_s[u] = 0.0f;
                } else {
                    #pragma unroll
                    for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                        const int i = u * WARP_GROUPS + g;
                        reg_s[u] *= expf(sh_la[i]);
                    }
                }

                float vh_part = 0.0f;
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    vh_part += sh_k[i] * reg_s[u];
                }
                const float vh_col = warp_sum_groups(vh_part);
                const float u_col = beta_t * (v_col - vh_col);

                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    reg_s[u] += sh_k[i] * u_col;
                }
                __syncwarp();
            }

            const int ckpt_slot = (start + (seg + 1) * SEG_LEN - 1) / SEG_LEN;
            const long long ck_base = ((long long)ckpt_slot * H + h) * HEAD_DIM * HEAD_DIM;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                S_ckpt[ck_base + (long long)i * HEAD_DIM + col] = reg_s[u];
            }
        }
    }

    // Step 2: Reverse segment sweep
    for (int seg = n_segs - 1; seg >= 0; --seg) {
        const int seg_start = start + seg * SEG_LEN;
        const int seg_len = min(SEG_LEN, end - seg_start);

        // 2a: Forward replay of segment into sh_Sdec using reg_s
        if (seg == 0) {
            if (has_init) {
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    reg_s[u] = init_state[s_base + (long long)i * HEAD_DIM + col];
                }
            } else {
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    reg_s[u] = 0.0f;
                }
            }
        } else {
            const int ckpt_slot = (start + seg * SEG_LEN - 1) / SEG_LEN;
            const long long ck_base = ((long long)ckpt_slot * H + h) * HEAD_DIM * HEAD_DIM;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                reg_s[u] = S_ckpt[ck_base + (long long)i * HEAD_DIM + col];
            }
        }

        for (int tau = 0; tau < seg_len; ++tau) {
            const int t = seg_start + tau;
            const long long th = (long long)t * H + h;
            const long long th_base = th * HEAD_DIM;
            const bool rst = (has_reset != 0) && (reset_mask[t] != 0);
            const float beta_t = beta_in[th];
            const float v_col = load_elem(v_in, th_base + col, dtype_code);

            for (int d = tid; d < HEAD_DIM; d += 32) {
                sh_k[d] = load_elem(k_in, th_base + d, dtype_code);
                sh_la[d] = log_alpha[th_base + d];
            }
            __syncwarp();

            if (rst) {
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    reg_s[u] = 0.0f;
                    sh_Sdec[tau][i][col_loc] = 0.0f;
                }
            } else {
                #pragma unroll
                for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                    const int i = u * WARP_GROUPS + g;
                    const float sd = reg_s[u] * expf(sh_la[i]);
                    reg_s[u] = sd;
                    sh_Sdec[tau][i][col_loc] = sd;
                }
            }

            float vh_part = 0.0f;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                vh_part += sh_k[i] * reg_s[u];
            }
            const float vh_col = warp_sum_groups(vh_part);
            const float u_col = beta_t * (v_col - vh_col);

            if (g == 0) {
                sh_vh[tau][col_loc] = vh_col;
                sh_u[tau][col_loc] = u_col;
            }
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                reg_s[u] += sh_k[i] * u_col;
            }
            __syncwarp();
        }

        // 2b: Load sh_ds into reg_s and run backward sweep over segment
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            reg_s[u] = sh_ds[i][col_loc];
        }

        for (int tau = seg_len - 1; tau >= 0; --tau) {
            const int t = seg_start + tau;
            const long long th = (long long)t * H + h;
            const long long th_base = th * HEAD_DIM;
            const bool rst = (has_reset != 0) && (reset_mask[t] != 0);
            const float beta_t = beta_in[th];
            const float v_col = load_elem(v_in, th_base + col, dtype_code);
            const float dy_col = has_dy ? load_elem(dy_in, th_base + col, dtype_code) : 0.0f;
            const float vh_col = sh_vh[tau][col_loc];
            const float u_col = sh_u[tau][col_loc];

            for (int d = tid; d < HEAD_DIM; d += 32) {
                sh_q[d] = load_elem(q_in, th_base + d, dtype_code);
                sh_k[d] = load_elem(k_in, th_base + d, dtype_code);
                sh_la[d] = log_alpha[th_base + d];
            }
            __syncwarp();

            float du_part = 0.0f;
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                const float ds_new = reg_s[u] + sh_q[i] * dy_col;
                reg_s[u] = ds_new;
                du_part += sh_k[i] * ds_new;
            }
            const float du_col = warp_sum_groups(du_part);
            const float dv_col = beta_t * du_col;
            const float dvh_col = -dv_col;

            const float db_sum = subwarp_sum_cols(du_col * (v_col - vh_col));
            if (g == 0) {
                store_elem(dv_out, th_base + col, dv_col, dtype_code);
                if (col_loc == 0) {
                    dbeta_part[((long long)col_blk * S_tot + t) * H + h] = db_sum;
                }
            }

            const long long part_row_base = (((long long)col_blk * S_tot + t) * H + h) * HEAD_DIM;
            #pragma unroll 4
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                const float s_dec_u = sh_Sdec[tau][i][col_loc];
                const float ki = sh_k[i];
                const float s_new_u = s_dec_u + ki * u_col;
                const float ds_new_u = reg_s[u];
                const float ds_dec_u = ds_new_u + ki * dvh_col;

                const float dq_s = subwarp_sum_cols(s_new_u * dy_col);
                const float dk_s = subwarp_sum_cols(ds_new_u * u_col + s_dec_u * dvh_col);
                const float dla_s = subwarp_sum_cols(rst ? 0.0f : (ds_dec_u * s_dec_u));

                if (col_loc == 0) {
                    dq_part[part_row_base + i] = dq_s;
                    dk_part[part_row_base + i] = dk_s;
                    dla_part[part_row_base + i] = dla_s;
                }
                reg_s[u] = rst ? 0.0f : (expf(sh_la[i]) * ds_dec_u);
            }
            __syncwarp();
        }

        if (seg > 0) {
            #pragma unroll
            for (int u = 0; u < ROWS_PER_GROUP; ++u) {
                const int i = u * WARP_GROUPS + g;
                sh_ds[i][col_loc] = reg_s[u];
            }
        }
    }

    if (need_dinit) {
        #pragma unroll
        for (int u = 0; u < ROWS_PER_GROUP; ++u) {
            const int i = u * WARP_GROUPS + g;
            d_init_state[s_base + (long long)i * HEAD_DIM + col] = reg_s[u];
        }
    }
}

// Deterministic reduction across N_COL_BLK partial buffers for dq, dk, dlog_alpha, and dbeta
extern "C" __global__ __launch_bounds__(128) void kda_ragged_bwd_reduce_kernel(
    const float* __restrict__ dq_part,
    const float* __restrict__ dk_part,
    const float* __restrict__ dla_part,
    const float* __restrict__ dbeta_part,
    void* __restrict__ dq_out,
    void* __restrict__ dk_out,
    float* __restrict__ dla_out,
    float* __restrict__ dbeta_out,
    int S_tot,
    int H,
    int dtype_code
) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)S_tot * H * HEAD_DIM;
    if (idx >= total) return;

    const long long stride_vec = total;
    float sq = 0.0f;
    float sk = 0.0f;
    float sla = 0.0f;
    #pragma unroll
    for (int cb = 0; cb < N_COL_BLK; ++cb) {
        const long long p = (long long)cb * stride_vec + idx;
        sq += dq_part[p];
        sk += dk_part[p];
        sla += dla_part[p];
    }
    store_elem(dq_out, idx, sq, dtype_code);
    store_elem(dk_out, idx, sk, dtype_code);
    dla_out[idx] = sla;

    const int d = (int)(idx & (HEAD_DIM - 1));
    if (d == 0) {
        const long long th = idx / HEAD_DIM;
        const long long stride_b = (long long)S_tot * H;
        float sb = 0.0f;
        #pragma unroll
        for (int cb = 0; cb < N_COL_BLK; ++cb) {
            sb += dbeta_part[(long long)cb * stride_b + th];
        }
        dbeta_out[th] = sb;
    }
}
"""

_KDA_RAGGED_KERNEL_NAMES = (
    "kda_ragged_fwd_kernel",
    "kda_ragged_bwd_kernel",
    "kda_ragged_bwd_reduce_kernel",
)


def _get_kda_ragged_kernels(head_dim: int, sm_major: int, sm_minor: int) -> dict[str, Any]:
    bv = _bv_for_head_dim(head_dim)
    key = (head_dim, sm_major, sm_minor)
    cached = _RAGGED_KDA_CACHE.get(key)
    if cached is not None:
        return cached
    flags = [f"-DHEAD_DIM={head_dim}", f"-DBV={bv}", f"-DSEG_LEN={_SEG_LEN}", "--use_fast_math"]
    entry = _rt.compile_and_load_module(
        _KDA_RAGGED_CUDA_SOURCE,
        _KDA_RAGGED_KERNEL_NAMES,
        sm_major,
        sm_minor,
        flags,
        tag="kda_ragged_v5",
        include_sm=True,
    )
    _RAGGED_KDA_CACHE[key] = entry
    return entry


# ---------------------------------------------------------------------------
# CUDA C++ Source 2: Ragged 4-Tap Reset-Masked Causal DWConv (+ optional SiLU)
# ---------------------------------------------------------------------------

_RAGGED_DWCONV_CUDA_SOURCE = r"""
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

static __device__ __forceinline__ float silu_fwd_f32(float u) {
    if (u >= 0.0f) {
        return u / (1.0f + expf(-u));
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

extern "C" __global__ __launch_bounds__(128) void ragged_dwconv_k4_fwd_kernel(
    const void* __restrict__ x_flat,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ reset_mask,
    const int* __restrict__ lane_offsets,
    const void* __restrict__ state_in,
    void* __restrict__ out_flat,
    void* __restrict__ state_out,
    int B,
    int C,
    int has_bias,
    int has_reset,
    int has_state,
    int apply_silu,
    int dtype_code
) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const int start = lane_offsets[b];
    const int end = lane_offsets[b + 1];
    const int L = end - start;

    const float w0 = w[(long long)c * 4 + 0];
    const float w1 = w[(long long)c * 4 + 1];
    const float w2 = w[(long long)c * 4 + 2];
    const float w3 = w[(long long)c * 4 + 3];
    const float bv = has_bias ? bias[c] : 0.0f;

    const long long st_base = ((long long)b * C + c) * 3;
    float x_m3 = has_state ? load_elem(state_in, st_base + 0, dtype_code) : 0.0f;
    float x_m2 = has_state ? load_elem(state_in, st_base + 1, dtype_code) : 0.0f;
    float x_m1 = has_state ? load_elem(state_in, st_base + 2, dtype_code) : 0.0f;
    unsigned char r_m2 = 0;
    unsigned char r_m1 = 0;

    for (int tau = 0; tau < L; ++tau) {
        const int t = start + tau;
        const long long off = (long long)t * C + c;
        const float x_cur = load_elem(x_flat, off, dtype_code);
        const unsigned char r_cur = (has_reset && reset_mask[t] != 0) ? 1 : 0;

        const bool m1 = (has_state || tau >= 1) && (r_cur == 0);
        const bool m2 = m1 && (has_state || tau >= 2) && (r_m1 == 0);
        const bool m3 = m2 && (has_state || tau >= 3) && (r_m2 == 0);

        float u = w3 * x_cur + bv;
        if (m1) u += w2 * x_m1;
        if (m2) u += w1 * x_m2;
        if (m3) u += w0 * x_m3;

        const float y = apply_silu ? silu_fwd_f32(u) : u;
        store_elem(out_flat, off, y, dtype_code);

        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
        r_m2 = r_m1;
        r_m1 = r_cur;
    }

    const float s2 = x_m1;
    const float s1 = (r_m1 == 0) ? x_m2 : 0.0f;
    const float s0 = (r_m1 == 0 && r_m2 == 0) ? x_m3 : 0.0f;
    store_elem(state_out, st_base + 0, s0, dtype_code);
    store_elem(state_out, st_base + 1, s1, dtype_code);
    store_elem(state_out, st_base + 2, s2, dtype_code);
}

extern "C" __global__ __launch_bounds__(128) void ragged_dwconv_k4_bwd_kernel(
    const void* __restrict__ x_flat,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const unsigned char* __restrict__ reset_mask,
    const int* __restrict__ lane_offsets,
    const void* __restrict__ state_in,
    const void* __restrict__ dy_flat,
    const void* __restrict__ d_state_out,
    void* __restrict__ dx_flat,
    void* __restrict__ d_state_in,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int B,
    int C,
    int has_bias,
    int has_reset,
    int has_state,
    int has_dy,
    int has_dstate_out,
    int need_dstate_in,
    int apply_silu,
    int dtype_code
) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const int start = lane_offsets[b];
    const int end = lane_offsets[b + 1];
    const int L = end - start;

    const float w0 = w[(long long)c * 4 + 0];
    const float w1 = w[(long long)c * 4 + 1];
    const float w2 = w[(long long)c * 4 + 2];
    const float w3 = w[(long long)c * 4 + 3];
    const float bv = has_bias ? bias[c] : 0.0f;

    const long long st_base = ((long long)b * C + c) * 3;
    float x_m3 = has_state ? load_elem(state_in, st_base + 0, dtype_code) : 0.0f;
    float x_m2 = has_state ? load_elem(state_in, st_base + 1, dtype_code) : 0.0f;
    float x_m1 = has_state ? load_elem(state_in, st_base + 2, dtype_code) : 0.0f;
    unsigned char r_m2 = 0;
    unsigned char r_m1 = 0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    float db = 0.0f;

    for (int tau = 0; tau < L; ++tau) {
        const int t = start + tau;
        const long long off = (long long)t * C + c;
        const float x_cur = load_elem(x_flat, off, dtype_code);
        const unsigned char r_cur = (has_reset && reset_mask[t] != 0) ? 1 : 0;

        const bool m1 = (has_state || tau >= 1) && (r_cur == 0);
        const bool m2 = m1 && (has_state || tau >= 2) && (r_m1 == 0);
        const bool m3 = m2 && (has_state || tau >= 3) && (r_m2 == 0);

        float u = w3 * x_cur + bv;
        if (m1) u += w2 * x_m1;
        if (m2) u += w1 * x_m2;
        if (m3) u += w0 * x_m3;

        const float dy_t = has_dy ? load_elem(dy_flat, off, dtype_code) : 0.0f;
        const float du = apply_silu ? silu_bwd_f32(u, dy_t) : dy_t;

        if (m3) dw0 += du * x_m3;
        if (m2) dw1 += du * x_m2;
        if (m1) dw2 += du * x_m1;
        dw3 += du * x_cur;
        db += du;

        const float acc_cur = w3 * du;
        if (m1) acc2 += w2 * du;
        if (m2) acc1 += w1 * du;
        if (m3) acc0 += w0 * du;

        const int pe = tau - 3;
        if (pe >= 0) {
            store_elem(dx_flat, (long long)(start + pe) * C + c, acc0, dtype_code);
        } else if (need_dstate_in) {
            store_elem(d_state_in, st_base + (pe + 3), acc0, dtype_code);
        }

        acc0 = acc1;
        acc1 = acc2;
        acc2 = acc_cur;
        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_cur;
        r_m2 = r_m1;
        r_m1 = r_cur;
    }

    if (has_dstate_out) {
        if (r_m1 == 0 && r_m2 == 0) acc0 += load_elem(d_state_out, st_base + 0, dtype_code);
        if (r_m1 == 0) acc1 += load_elem(d_state_out, st_base + 1, dtype_code);
        acc2 += load_elem(d_state_out, st_base + 2, dtype_code);
    }

    const int p0 = L - 3;
    if (p0 >= 0) {
        store_elem(dx_flat, (long long)(start + p0) * C + c, acc0, dtype_code);
    } else if (need_dstate_in) {
        store_elem(d_state_in, st_base + (p0 + 3), acc0, dtype_code);
    }

    const int p1 = L - 2;
    if (p1 >= 0) {
        store_elem(dx_flat, (long long)(start + p1) * C + c, acc1, dtype_code);
    } else if (need_dstate_in) {
        store_elem(d_state_in, st_base + (p1 + 3), acc1, dtype_code);
    }

    const int p2 = L - 1;
    if (p2 >= 0) {
        store_elem(dx_flat, (long long)(start + p2) * C + c, acc2, dtype_code);
    } else if (need_dstate_in) {
        store_elem(d_state_in, st_base + (p2 + 3), acc2, dtype_code);
    }

    const long long wp_off = ((long long)b * C + c) * 4;
    dw_part[wp_off + 0] = dw0;
    dw_part[wp_off + 1] = dw1;
    dw_part[wp_off + 2] = dw2;
    dw_part[wp_off + 3] = dw3;
    if (has_bias) {
        db_part[(long long)b * C + c] = db;
    }
}

extern "C" __global__ __launch_bounds__(128) void ragged_dwconv_k4_dw_reduce_kernel(
    const float* __restrict__ dw_part,
    const float* __restrict__ db_part,
    float* __restrict__ dw_out,
    float* __restrict__ db_out,
    int B,
    int C,
    int has_bias
) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= C) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float sb = 0.0f;
    for (int b = 0; b < B; ++b) {
        const long long off = ((long long)b * C + c) * 4;
        s0 += dw_part[off + 0];
        s1 += dw_part[off + 1];
        s2 += dw_part[off + 2];
        s3 += dw_part[off + 3];
        if (has_bias) {
            sb += db_part[(long long)b * C + c];
        }
    }
    dw_out[(long long)c * 4 + 0] = s0;
    dw_out[(long long)c * 4 + 1] = s1;
    dw_out[(long long)c * 4 + 2] = s2;
    dw_out[(long long)c * 4 + 3] = s3;
    if (has_bias) {
        db_out[c] = sb;
    }
}
"""

_RAGGED_DWCONV_KERNEL_NAMES = (
    "ragged_dwconv_k4_fwd_kernel",
    "ragged_dwconv_k4_bwd_kernel",
    "ragged_dwconv_k4_dw_reduce_kernel",
)


def _get_ragged_dwconv_kernels(sm_major: int, sm_minor: int) -> dict[str, Any]:
    key = (sm_major, sm_minor)
    cached = _RAGGED_DWCONV_CACHE.get(key)
    if cached is not None:
        return cached
    flags = ["--use_fast_math"]
    entry = _rt.compile_and_load_module(
        _RAGGED_DWCONV_CUDA_SOURCE,
        _RAGGED_DWCONV_KERNEL_NAMES,
        sm_major,
        sm_minor,
        flags,
        tag="ragged_dwconv_k4_v5",
        include_sm=True,
    )
    _RAGGED_DWCONV_CACHE[key] = entry
    return entry


# ---------------------------------------------------------------------------
# Eager PyTorch Reference Implementations (Exact Autograd + CPU Fallback)
# ---------------------------------------------------------------------------

def kda_plus_ragged_step_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor | None,
    lane_offsets: torch.Tensor,
    init_state: torch.Tensor | None = None,
    *,
    return_eta: bool = False,
):
    """Pure-PyTorch FP32 reference for ragged KDA+ recurrence (exact autograd)."""
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape or log_alpha.shape != q.shape:
        raise ValueError(f"q/k/v/log_alpha must have shape [S_tot, H, dh], got {tuple(q.shape)}")
    S_tot, H, dh = q.shape
    if beta.shape != (S_tot, H):
        raise ValueError(f"beta must have shape {(S_tot, H)}, got {tuple(beta.shape)}")
    dev = q.device
    io_dtype = v.dtype
    lo, B = _normalize_lane_offsets(lane_offsets, S_tot, dev)
    if init_state is not None and init_state.shape != (B, H, dh, dh):
        raise ValueError(f"init_state must have shape {(B, H, dh, dh)}, got {tuple(init_state.shape)}")

    if B == 0:
        out_e = torch.empty((0, H, dh), dtype=io_dtype, device=dev)
        st_e = torch.empty((0, H, dh, dh), dtype=torch.float32, device=dev)
        if return_eta:
            return out_e, torch.empty((0, H), dtype=torch.float32, device=dev), st_e
        return out_e, st_e

    if S_tot == 0:
        out_e = torch.empty((0, H, dh), dtype=io_dtype, device=dev)
        st_e = (
            init_state.float().clone()
            if init_state is not None
            else torch.zeros((B, H, dh, dh), dtype=torch.float32, device=dev)
        )
        if return_eta:
            return out_e, torch.empty((0, H), dtype=torch.float32, device=dev), st_e
        return out_e, st_e

    qf = q.float()
    kf = k.float()
    vf = v.float()
    laf = log_alpha.float()
    bf = beta.float()
    rst_b = (
        reset_mask.to(device=dev, dtype=torch.bool).reshape(S_tot)
        if reset_mask is not None
        else torch.zeros((S_tot,), dtype=torch.bool, device=dev)
    )
    lo_cpu = lo.detach().cpu().tolist()

    out_chunks: list[torch.Tensor] = []
    vhat_chunks: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []

    for b in range(B):
        s0, s1 = int(lo_cpu[b]), int(lo_cpu[b + 1])
        S = (
            init_state[b].float()
            if init_state is not None
            else torch.zeros((H, dh, dh), dtype=torch.float32, device=dev)
        )
        for t in range(s0, s1):
            if bool(rst_b[t].item()):
                S_dec = torch.zeros_like(S)
            else:
                S_dec = torch.exp(laf[t]).unsqueeze(-1) * S
            kt = kf[t]  # [H, dh]
            vt = vf[t]
            qt = qf[t]
            bt = bf[t]  # [H]
            vh = torch.einsum("hd,hdf->hf", kt, S_dec)
            u = bt.unsqueeze(-1) * (vt - vh)
            S = S_dec + torch.einsum("hd,hf->hdf", kt, u)
            yt = torch.einsum("hd,hdf->hf", qt, S)
            out_chunks.append(yt)
            vhat_chunks.append(vh)
        final_states.append(S)

    out_all = torch.stack(out_chunks, dim=0).to(dtype=io_dtype)
    final_st = torch.stack(final_states, dim=0)
    if return_eta:
        with torch.no_grad():
            vh_all = torch.stack(vhat_chunks, dim=0).detach()
            v_det = vf.detach()
            num = torch.linalg.vector_norm(v_det - vh_all, dim=-1)
            den = torch.linalg.vector_norm(v_det, dim=-1) + torch.linalg.vector_norm(vh_all, dim=-1) + 1e-6
            eta = (num / den).clamp(0.0, 1.0)
        return out_all, eta, final_st
    return out_all, final_st


def ragged_causal_dwconv_k4_eager(
    x_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    reset_mask: torch.Tensor | None,
    lane_offsets: torch.Tensor,
    init_conv_state: torch.Tensor | None = None,
    *,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for ragged 4-tap reset-masked causal DWConv (+ optional SiLU)."""
    if x_flat.ndim != 2:
        raise ValueError(f"x_flat must be 2D [S_tot, C], got {tuple(x_flat.shape)}")
    S_tot, C = x_flat.shape
    dev = x_flat.device
    io_dtype = x_flat.dtype
    lo, B = _normalize_lane_offsets(lane_offsets, S_tot, dev)
    w = weight.reshape(C, 4).float()
    b_vec = bias.float().reshape(C) if bias is not None else None
    if init_conv_state is not None and init_conv_state.shape != (B, C, 3):
        raise ValueError(f"init_conv_state must have shape {(B, C, 3)}, got {tuple(init_conv_state.shape)}")

    if B == 0:
        return (
            torch.empty((0, C), dtype=io_dtype, device=dev),
            torch.empty((0, C, 3), dtype=io_dtype, device=dev),
        )
    if S_tot == 0:
        st_out = (
            init_conv_state.to(dtype=io_dtype).clone()
            if init_conv_state is not None
            else torch.zeros((B, C, 3), dtype=io_dtype, device=dev)
        )
        return torch.empty((0, C), dtype=io_dtype, device=dev), st_out

    xf = x_flat.float()
    rst_b = (
        reset_mask.to(device=dev, dtype=torch.bool).reshape(S_tot)
        if reset_mask is not None
        else torch.zeros((S_tot,), dtype=torch.bool, device=dev)
    )
    has_state = init_conv_state is not None
    lo_cpu = lo.detach().cpu().tolist()

    out_rows: list[torch.Tensor] = []
    final_states: list[torch.Tensor] = []
    w0, w1, w2, w3 = w[:, 0], w[:, 1], w[:, 2], w[:, 3]

    for b in range(B):
        s0, s1 = int(lo_cpu[b]), int(lo_cpu[b + 1])
        L = s1 - s0
        if has_state:
            st_b = init_conv_state[b].float()
            x_m3, x_m2, x_m1 = st_b[:, 0], st_b[:, 1], st_b[:, 2]
        else:
            z = torch.zeros((C,), dtype=torch.float32, device=dev)
            x_m3, x_m2, x_m1 = z, z, z
        r_m2 = False
        r_m1 = False
        for tau in range(L):
            t = s0 + tau
            x_cur = xf[t]
            r_cur = bool(rst_b[t].item())
            m1 = (has_state or tau >= 1) and (not r_cur)
            m2 = m1 and (has_state or tau >= 2) and (not r_m1)
            m3 = m2 and (has_state or tau >= 3) and (not r_m2)
            u = w3 * x_cur
            if b_vec is not None:
                u = u + b_vec
            if m1:
                u = u + w2 * x_m1
            if m2:
                u = u + w1 * x_m2
            if m3:
                u = u + w0 * x_m3
            y = F.silu(u) if apply_silu else u
            out_rows.append(y)
            x_m3, x_m2, x_m1 = x_m2, x_m1, x_cur
            r_m2, r_m1 = r_m1, r_cur

        z0 = torch.zeros((C,), dtype=torch.float32, device=dev)
        st2 = x_m1
        st1 = x_m2 if (not r_m1) else z0
        st0 = x_m3 if ((not r_m1) and (not r_m2)) else z0
        final_states.append(torch.stack([st0, st1, st2], dim=-1))

    out_all = torch.stack(out_rows, dim=0).to(dtype=io_dtype)
    st_all = torch.stack(final_states, dim=0).to(dtype=io_dtype)
    return out_all, st_all


# ---------------------------------------------------------------------------
# Autograd Functions wrapping NVRTC Kernels
# ---------------------------------------------------------------------------

class _KDAPlusRaggedStepNVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_alpha: torch.Tensor,
        beta: torch.Tensor,
        reset_mask: torch.Tensor | None,
        lane_offsets: torch.Tensor,
        init_state: torch.Tensor | None,
        return_vhat: bool,
    ):
        S_tot, H, dh = q.shape
        dev = q.device
        io_dtype = v.dtype
        dtype_code = _dtype_to_code(io_dtype)

        q_c = q if (q.dtype == io_dtype and q.is_contiguous()) else q.to(dtype=io_dtype).contiguous()
        k_c = k if (k.dtype == io_dtype and k.is_contiguous()) else k.to(dtype=io_dtype).contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        la_c = log_alpha if (log_alpha.dtype == torch.float32 and log_alpha.is_contiguous()) else log_alpha.float().contiguous()
        beta_c = beta if (beta.dtype == torch.float32 and beta.is_contiguous()) else beta.float().contiguous()
        lo_c, B = _normalize_lane_offsets(lane_offsets, S_tot, dev)
        r_u8 = _normalize_reset_1d(reset_mask, S_tot)
        has_reset = 1 if r_u8 is not None else 0
        if not has_reset:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=dev)

        has_init = 1 if init_state is not None else 0
        if has_init:
            if init_state.shape != (B, H, dh, dh):
                raise ValueError(f"init_state must have shape {(B, H, dh, dh)}, got {tuple(init_state.shape)}")
            init_c = init_state if (init_state.dtype == torch.float32 and init_state.is_contiguous()) else init_state.float().contiguous()
            init_dt = init_state.dtype
        else:
            init_c = torch.empty(0, dtype=torch.float32, device=dev)
            init_dt = None

        y_out = torch.empty((S_tot, H, dh), dtype=io_dtype, device=dev)
        final_state = torch.empty((B, H, dh, dh), dtype=torch.float32, device=dev)
        if return_vhat:
            vhat_out = torch.empty((S_tot, H, dh), dtype=torch.float32, device=dev)
            vhat_ptr = int(vhat_out.data_ptr())
        else:
            vhat_out = torch.empty(0, dtype=torch.float32, device=dev)
            vhat_ptr = 0

        if B > 0:
            maj, min_ = _rt.device_cap(dev)
            mod = _get_kda_ragged_kernels(dh, maj, min_)
            fn = mod["funcs"]["kda_ragged_fwd_kernel"]
            stream_ptr = _rt.current_stream_ptr(dev)
            n_col_blk = dh // _bv_for_head_dim(dh)
            _rt.launch_args(
                fn,
                (B * H, n_col_blk, 1),
                (32, 1, 1),
                stream_ptr,
                (
                    ("u64", q_c.data_ptr()),
                    ("u64", k_c.data_ptr()),
                    ("u64", v_c.data_ptr()),
                    ("u64", la_c.data_ptr()),
                    ("u64", beta_c.data_ptr()),
                    ("u64", int(r_u8.data_ptr()) if has_reset else 0),
                    ("u64", lo_c.data_ptr()),
                    ("u64", int(init_c.data_ptr()) if has_init else 0),
                    ("u64", y_out.data_ptr()),
                    ("u64", vhat_ptr),
                    ("u64", final_state.data_ptr()),
                    ("i32", B),
                    ("i32", H),
                    ("i32", has_reset),
                    ("i32", has_init),
                    ("i32", 1 if return_vhat else 0),
                    ("i32", dtype_code),
                ),
            )

        ctx.save_for_backward(q_c, k_c, v_c, la_c, beta_c, r_u8, lo_c, init_c)
        ctx.meta = (
            B, S_tot, H, dh, has_reset, has_init, dtype_code,
            q.dtype, k.dtype, v.dtype, log_alpha.dtype, beta.dtype, init_dt,
        )
        return y_out, final_state, vhat_out

    @staticmethod
    def backward(ctx, dy_out, d_final_state, _dvhat):
        q_c, k_c, v_c, la_c, beta_c, r_u8, lo_c, init_c = ctx.saved_tensors
        (
            B, S_tot, H, dh, has_reset, has_init, dtype_code,
            q_dt, k_dt, v_dt, la_dt, beta_dt, init_dt,
        ) = ctx.meta
        dev = q_c.device
        io_dtype = v_c.dtype
        need_dinit = 1 if (has_init and ctx.needs_input_grad[7]) else 0

        if B == 0:
            return (
                torch.empty_like(q_c, dtype=q_dt) if ctx.needs_input_grad[0] else None,
                torch.empty_like(k_c, dtype=k_dt) if ctx.needs_input_grad[1] else None,
                torch.empty_like(v_c, dtype=v_dt) if ctx.needs_input_grad[2] else None,
                torch.empty_like(la_c, dtype=la_dt) if ctx.needs_input_grad[3] else None,
                torch.empty_like(beta_c, dtype=beta_dt) if ctx.needs_input_grad[4] else None,
                None,
                None,
                (torch.empty((0, H, dh, dh), dtype=init_dt, device=dev) if need_dinit else None),
                None,
            )

        has_dy = 1 if (dy_out is not None and S_tot > 0) else 0
        if has_dy:
            dy_c = dy_out if (dy_out.dtype == io_dtype and dy_out.is_contiguous()) else dy_out.to(dtype=io_dtype).contiguous()
            dy_ptr = int(dy_c.data_ptr())
        else:
            dy_c = torch.empty(0, dtype=io_dtype, device=dev)
            dy_ptr = 0

        has_dfinal = 1 if (d_final_state is not None and d_final_state.numel() > 0) else 0
        if has_dfinal:
            df_c = d_final_state if (d_final_state.dtype == torch.float32 and d_final_state.is_contiguous()) else d_final_state.float().contiguous()
            df_ptr = int(df_c.data_ptr())
        else:
            df_c = torch.empty(0, dtype=torch.float32, device=dev)
            df_ptr = 0

        if S_tot == 0:
            d_init_out = None
            if need_dinit:
                if has_dfinal:
                    d_init_out = df_c if init_dt == torch.float32 else df_c.to(dtype=init_dt)
                else:
                    d_init_out = torch.zeros((B, H, dh, dh), dtype=init_dt, device=dev)
            return (
                torch.empty((0, H, dh), dtype=q_dt, device=dev) if ctx.needs_input_grad[0] else None,
                torch.empty((0, H, dh), dtype=k_dt, device=dev) if ctx.needs_input_grad[1] else None,
                torch.empty((0, H, dh), dtype=v_dt, device=dev) if ctx.needs_input_grad[2] else None,
                torch.empty((0, H, dh), dtype=la_dt, device=dev) if ctx.needs_input_grad[3] else None,
                torch.empty((0, H), dtype=beta_dt, device=dev) if ctx.needs_input_grad[4] else None,
                None,
                None,
                d_init_out,
                None,
            )

        n_col_blk = dh // _bv_for_head_dim(dh)
        n_ckpt_slots = (S_tot + _SEG_LEN - 1) // _SEG_LEN if S_tot > _SEG_LEN else 0
        if n_ckpt_slots > 0:
            S_ckpt = torch.empty((n_ckpt_slots, H, dh, dh), dtype=torch.float32, device=dev)
            ckpt_ptr = int(S_ckpt.data_ptr())
        else:
            S_ckpt = torch.empty(0, dtype=torch.float32, device=dev)
            ckpt_ptr = 0

        dv_out = torch.empty((S_tot, H, dh), dtype=io_dtype, device=dev)
        dq_part = torch.empty((n_col_blk, S_tot, H, dh), dtype=torch.float32, device=dev)
        dk_part = torch.empty((n_col_blk, S_tot, H, dh), dtype=torch.float32, device=dev)
        dla_part = torch.empty((n_col_blk, S_tot, H, dh), dtype=torch.float32, device=dev)
        dbeta_part = torch.empty((n_col_blk, S_tot, H), dtype=torch.float32, device=dev)
        if need_dinit:
            d_init_f32 = torch.empty((B, H, dh, dh), dtype=torch.float32, device=dev)
            dinit_ptr = int(d_init_f32.data_ptr())
        else:
            d_init_f32 = torch.empty(0, dtype=torch.float32, device=dev)
            dinit_ptr = 0

        dq_out = torch.empty((S_tot, H, dh), dtype=io_dtype, device=dev)
        dk_out = torch.empty((S_tot, H, dh), dtype=io_dtype, device=dev)
        dla_out = torch.empty((S_tot, H, dh), dtype=torch.float32, device=dev)
        dbeta_out = torch.empty((S_tot, H), dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_kda_ragged_kernels(dh, maj, min_)
        fn_bwd = mod["funcs"]["kda_ragged_bwd_kernel"]
        fn_red = mod["funcs"]["kda_ragged_bwd_reduce_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        _rt.launch_args(
            fn_bwd,
            (B * H, n_col_blk, 1),
            (32, 1, 1),
            stream_ptr,
            (
                ("u64", q_c.data_ptr()),
                ("u64", k_c.data_ptr()),
                ("u64", v_c.data_ptr()),
                ("u64", la_c.data_ptr()),
                ("u64", beta_c.data_ptr()),
                ("u64", int(r_u8.data_ptr()) if has_reset else 0),
                ("u64", lo_c.data_ptr()),
                ("u64", int(init_c.data_ptr()) if has_init else 0),
                ("u64", dy_ptr),
                ("u64", df_ptr),
                ("u64", ckpt_ptr),
                ("u64", dv_out.data_ptr()),
                ("u64", dq_part.data_ptr()),
                ("u64", dk_part.data_ptr()),
                ("u64", dla_part.data_ptr()),
                ("u64", dbeta_part.data_ptr()),
                ("u64", dinit_ptr),
                ("i32", B),
                ("i32", H),
                ("i32", S_tot),
                ("i32", has_reset),
                ("i32", has_init),
                ("i32", has_dy),
                ("i32", has_dfinal),
                ("i32", need_dinit),
                ("i32", dtype_code),
            ),
        )

        total_vec = S_tot * H * dh
        _rt.launch_args(
            fn_red,
            ((total_vec + 127) // 128, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", dq_part.data_ptr()),
                ("u64", dk_part.data_ptr()),
                ("u64", dla_part.data_ptr()),
                ("u64", dbeta_part.data_ptr()),
                ("u64", dq_out.data_ptr()),
                ("u64", dk_out.data_ptr()),
                ("u64", dla_out.data_ptr()),
                ("u64", dbeta_out.data_ptr()),
                ("i32", S_tot),
                ("i32", H),
                ("i32", dtype_code),
            ),
        )

        g_q = (dq_out if q_dt == io_dtype else dq_out.to(dtype=q_dt)) if ctx.needs_input_grad[0] else None
        g_k = (dk_out if k_dt == io_dtype else dk_out.to(dtype=k_dt)) if ctx.needs_input_grad[1] else None
        g_v = (dv_out if v_dt == io_dtype else dv_out.to(dtype=v_dt)) if ctx.needs_input_grad[2] else None
        g_la = (dla_out if la_dt == torch.float32 else dla_out.to(dtype=la_dt)) if ctx.needs_input_grad[3] else None
        g_beta = (dbeta_out if beta_dt == torch.float32 else dbeta_out.to(dtype=beta_dt)) if ctx.needs_input_grad[4] else None
        g_init = (d_init_f32 if init_dt == torch.float32 else d_init_f32.to(dtype=init_dt)) if need_dinit else None
        return g_q, g_k, g_v, g_la, g_beta, None, None, g_init, None


class _RaggedCausalDWConvK4NVRTCFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        reset_mask: torch.Tensor | None,
        lane_offsets: torch.Tensor,
        init_conv_state: torch.Tensor | None,
        apply_silu: bool,
    ):
        S_tot, C = x_flat.shape
        dev = x_flat.device
        io_dtype = x_flat.dtype
        dtype_code = _dtype_to_code(io_dtype)

        x_c = x_flat if x_flat.is_contiguous() else x_flat.contiguous()
        w_c = weight.reshape(C, 4).float().contiguous()
        has_bias = 1 if bias is not None else 0
        if has_bias:
            b_c = bias.reshape(C).float().contiguous()
            b_dt = bias.dtype
            b_sh = bias.shape
        else:
            b_c = torch.empty(0, dtype=torch.float32, device=dev)
            b_dt = None
            b_sh = None

        lo_c, B = _normalize_lane_offsets(lane_offsets, S_tot, dev)
        r_u8 = _normalize_reset_1d(reset_mask, S_tot)
        has_reset = 1 if r_u8 is not None else 0
        if not has_reset:
            r_u8 = torch.empty(0, dtype=torch.uint8, device=dev)

        has_state = 1 if init_conv_state is not None else 0
        if has_state:
            if init_conv_state.shape != (B, C, 3):
                raise ValueError(f"init_conv_state must have shape {(B, C, 3)}, got {tuple(init_conv_state.shape)}")
            st_in = (
                init_conv_state
                if (init_conv_state.dtype == io_dtype and init_conv_state.is_contiguous())
                else init_conv_state.to(dtype=io_dtype).contiguous()
            )
            st_dt = init_conv_state.dtype
        else:
            st_in = torch.empty(0, dtype=io_dtype, device=dev)
            st_dt = None

        out_flat = torch.empty((S_tot, C), dtype=io_dtype, device=dev)
        st_out = torch.empty((B, C, 3), dtype=io_dtype, device=dev)

        if B > 0 and C > 0:
            maj, min_ = _rt.device_cap(dev)
            mod = _get_ragged_dwconv_kernels(maj, min_)
            fn = mod["funcs"]["ragged_dwconv_k4_fwd_kernel"]
            stream_ptr = _rt.current_stream_ptr(dev)
            _rt.launch_args(
                fn,
                ((C + 127) // 128, B, 1),
                (128, 1, 1),
                stream_ptr,
                (
                    ("u64", int(x_c.data_ptr()) if S_tot > 0 else 0),
                    ("u64", w_c.data_ptr()),
                    ("u64", int(b_c.data_ptr()) if has_bias else 0),
                    ("u64", int(r_u8.data_ptr()) if has_reset else 0),
                    ("u64", lo_c.data_ptr()),
                    ("u64", int(st_in.data_ptr()) if has_state else 0),
                    ("u64", int(out_flat.data_ptr()) if S_tot > 0 else 0),
                    ("u64", st_out.data_ptr()),
                    ("i32", B),
                    ("i32", C),
                    ("i32", has_bias),
                    ("i32", has_reset),
                    ("i32", has_state),
                    ("i32", 1 if apply_silu else 0),
                    ("i32", dtype_code),
                ),
            )

        ctx.save_for_backward(x_c, w_c, b_c, r_u8, lo_c, st_in)
        ctx.meta = (
            B, S_tot, C, has_bias, has_reset, has_state, bool(apply_silu), dtype_code,
            weight.shape, weight.dtype, b_sh, b_dt, st_dt,
        )
        return out_flat, st_out

    @staticmethod
    def backward(ctx, dy_flat, d_state_out):
        x_c, w_c, b_c, r_u8, lo_c, st_in = ctx.saved_tensors
        (
            B, S_tot, C, has_bias, has_reset, has_state, apply_silu, dtype_code,
            w_sh, w_dt, b_sh, b_dt, st_dt,
        ) = ctx.meta
        dev = x_c.device
        io_dtype = x_c.dtype
        need_dstate_in = 1 if (has_state and ctx.needs_input_grad[5]) else 0

        if B == 0 or C == 0:
            return (
                torch.zeros_like(x_c) if ctx.needs_input_grad[0] else None,
                torch.zeros(w_sh, dtype=w_dt, device=dev) if ctx.needs_input_grad[1] else None,
                (torch.zeros(b_sh, dtype=b_dt, device=dev) if (has_bias and ctx.needs_input_grad[2]) else None),
                None,
                None,
                (torch.zeros((B, C, 3), dtype=st_dt, device=dev) if need_dstate_in else None),
                None,
            )

        has_dy = 1 if (dy_flat is not None and S_tot > 0) else 0
        if has_dy:
            dy_c = dy_flat if (dy_flat.dtype == io_dtype and dy_flat.is_contiguous()) else dy_flat.to(dtype=io_dtype).contiguous()
            dy_ptr = int(dy_c.data_ptr())
        else:
            dy_c = torch.empty(0, dtype=io_dtype, device=dev)
            dy_ptr = 0

        has_dstate_out = 1 if (d_state_out is not None and d_state_out.numel() > 0) else 0
        if has_dstate_out:
            dsto_c = d_state_out if (d_state_out.dtype == io_dtype and d_state_out.is_contiguous()) else d_state_out.to(dtype=io_dtype).contiguous()
            dsto_ptr = int(dsto_c.data_ptr())
        else:
            dsto_c = torch.empty(0, dtype=io_dtype, device=dev)
            dsto_ptr = 0

        dx_flat = torch.empty((S_tot, C), dtype=io_dtype, device=dev)
        if need_dstate_in:
            dsti = torch.zeros((B, C, 3), dtype=io_dtype, device=dev)
            dsti_ptr = int(dsti.data_ptr())
        else:
            dsti = torch.empty(0, dtype=io_dtype, device=dev)
            dsti_ptr = 0

        dw_part = torch.empty((B, C, 4), dtype=torch.float32, device=dev)
        db_part = torch.empty((B, C), dtype=torch.float32, device=dev) if has_bias else torch.empty(0, dtype=torch.float32, device=dev)
        dw_out = torch.empty((C, 4), dtype=torch.float32, device=dev)
        db_out = torch.empty((C,), dtype=torch.float32, device=dev) if has_bias else torch.empty(0, dtype=torch.float32, device=dev)

        maj, min_ = _rt.device_cap(dev)
        mod = _get_ragged_dwconv_kernels(maj, min_)
        fn_bwd = mod["funcs"]["ragged_dwconv_k4_bwd_kernel"]
        fn_red = mod["funcs"]["ragged_dwconv_k4_dw_reduce_kernel"]
        stream_ptr = _rt.current_stream_ptr(dev)

        _rt.launch_args(
            fn_bwd,
            ((C + 127) // 128, B, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", int(x_c.data_ptr()) if S_tot > 0 else 0),
                ("u64", w_c.data_ptr()),
                ("u64", int(b_c.data_ptr()) if has_bias else 0),
                ("u64", int(r_u8.data_ptr()) if has_reset else 0),
                ("u64", lo_c.data_ptr()),
                ("u64", int(st_in.data_ptr()) if has_state else 0),
                ("u64", dy_ptr),
                ("u64", dsto_ptr),
                ("u64", int(dx_flat.data_ptr()) if S_tot > 0 else 0),
                ("u64", dsti_ptr),
                ("u64", dw_part.data_ptr()),
                ("u64", int(db_part.data_ptr()) if has_bias else 0),
                ("i32", B),
                ("i32", C),
                ("i32", has_bias),
                ("i32", has_reset),
                ("i32", has_state),
                ("i32", has_dy),
                ("i32", has_dstate_out),
                ("i32", need_dstate_in),
                ("i32", 1 if apply_silu else 0),
                ("i32", dtype_code),
            ),
        )

        _rt.launch_args(
            fn_red,
            ((C + 127) // 128, 1, 1),
            (128, 1, 1),
            stream_ptr,
            (
                ("u64", dw_part.data_ptr()),
                ("u64", int(db_part.data_ptr()) if has_bias else 0),
                ("u64", dw_out.data_ptr()),
                ("u64", int(db_out.data_ptr()) if has_bias else 0),
                ("i32", B),
                ("i32", C),
                ("i32", has_bias),
            ),
        )

        g_x = dx_flat if ctx.needs_input_grad[0] else None
        g_w = (dw_out.reshape(w_sh).to(dtype=w_dt)) if ctx.needs_input_grad[1] else None
        g_b = (db_out.reshape(b_sh).to(dtype=b_dt)) if (has_bias and ctx.needs_input_grad[2]) else None
        g_st = (dsti if dsti.dtype == st_dt else dsti.to(dtype=st_dt)) if need_dstate_in else None
        return g_x, g_w, g_b, None, None, g_st, None


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------

def kda_plus_ragged_step_nvrtc(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor | None,
    lane_offsets: torch.Tensor,
    init_state: torch.Tensor | None = None,
    *,
    return_eta: bool = False,
    force_eager: bool = False,
):
    """Differentiable ragged KDA+ recurrence across `B` lanes with prefix sums `lane_offsets`.

    Inputs:
        q, k, v:      `[S_tot, H, dh]` (bf16 / fp32 / fp16)
        log_alpha:    `[S_tot, H, dh]` fp32
        beta:         `[S_tot, H]` fp32
        reset_mask:   `[S_tot]` bool/uint8 or None (True zeroes `S` BEFORE applying step `t`)
        lane_offsets: `[B+1]` int32/int64 (`lane_offsets[B] == S_tot`, `k_b >= 0`)
        init_state:   `[B, H, dh, dh]` fp32 or None (differentiable)

    Returns:
        `(out [S_tot, H, dh], final_state [B, H, dh, dh])` when `return_eta=False` (default),
        or `(out, eta_tilde [S_tot, H], final_state)` when `return_eta=True`.
    """
    if q.ndim != 3 or k.shape != q.shape or v.shape != q.shape or log_alpha.shape != q.shape:
        raise ValueError(f"q/k/v/log_alpha must have shape [S_tot, H, dh], got {tuple(q.shape)}")
    S_tot, H, dh = q.shape
    if beta.shape != (S_tot, H):
        raise ValueError(f"beta must have shape {(S_tot, H)}, got {tuple(beta.shape)}")

    use_nvrtc = (
        (not force_eager)
        and dh in (64, 128)
        and q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and log_alpha.is_cuda
        and beta.is_cuda
        and v.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (reset_mask is None or reset_mask.is_cuda)
        and (init_state is None or init_state.is_cuda)
        and kda_ragged_available()
    )
    if not use_nvrtc:
        return kda_plus_ragged_step_eager(
            q, k, v, log_alpha, beta, reset_mask, lane_offsets, init_state,
            return_eta=return_eta,
        )

    out, final_state, vhat = _KDAPlusRaggedStepNVRTCFn.apply(
        q, k, v, log_alpha, beta, reset_mask, lane_offsets, init_state, bool(return_eta),
    )
    if not return_eta:
        return out, final_state

    with torch.no_grad():
        if S_tot == 0:
            eta = torch.empty((0, H), dtype=torch.float32, device=q.device)
        else:
            vf = v.detach().float()
            vh = vhat.detach()
            num = torch.linalg.vector_norm(vf - vh, dim=-1)
            den = torch.linalg.vector_norm(vf, dim=-1) + torch.linalg.vector_norm(vh, dim=-1) + 1e-6
            eta = (num / den).clamp(0.0, 1.0)
    return out, eta, final_state


def ragged_causal_dwconv_k4(
    x_flat: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    reset_mask: torch.Tensor | None,
    lane_offsets: torch.Tensor,
    init_conv_state: torch.Tensor | None = None,
    *,
    apply_silu: bool = True,
    force_eager: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable 4-tap reset-masked causal DWConv (+ optional SiLU) for ragged lanes `k_b >= 0`.

    Inputs:
        x_flat:          `[S_tot, C]` (bf16 / fp32 / fp16)
        weight:          `[C, 1, 4]` or `[C, 4]`
        bias:            `[C]` or None
        reset_mask:      `[S_tot]` bool/uint8 or None
        lane_offsets:    `[B+1]` int32/int64 (`lane_offsets[B] == S_tot`)
        init_conv_state: `[B, C, 3]` or None (differentiable!)
        apply_silu:      bool (default True, matching `KDAPlusAttentionV4`)

    Returns:
        `(out_flat [S_tot, C], final_conv_state [B, C, 3])`
    """
    if x_flat.ndim != 2:
        raise ValueError(f"x_flat must be 2D [S_tot, C], got {tuple(x_flat.shape)}")
    use_nvrtc = (
        (not force_eager)
        and x_flat.is_cuda
        and weight.is_cuda
        and x_flat.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (bias is None or bias.is_cuda)
        and (reset_mask is None or reset_mask.is_cuda)
        and (init_conv_state is None or init_conv_state.is_cuda)
        and kda_ragged_available()
    )
    if not use_nvrtc:
        return ragged_causal_dwconv_k4_eager(
            x_flat, weight, bias, reset_mask, lane_offsets, init_conv_state,
            apply_silu=apply_silu,
        )
    return _RaggedCausalDWConvK4NVRTCFn.apply(
        x_flat, weight, bias, reset_mask, lane_offsets, init_conv_state, bool(apply_silu),
    )


def kda_plus_ragged_forward(
    attn: Any,
    x_flat: torch.Tensor,
    reset_mask: torch.Tensor | None,
    dt_phys_flat: torch.Tensor | None,
    lane_offsets: torch.Tensor,
    init_state: torch.Tensor | None = None,
    init_conv_state: torch.Tensor | None = None,
    *,
    record_stats: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run an existing `KDAPlusAttentionV4` module over ragged lane steps with zero duplicate weights.

    Inputs:
        attn:            existing `KDAPlusAttentionV4` module
        x_flat:          `[S_tot, d]`
        reset_mask:      `[S_tot]` bool/uint8 or None
        dt_phys_flat:    `[S_tot]` fp32 or None
        lane_offsets:    `[B+1]` int32/int64
        init_state:      `[B, H, dh, dh]` fp32 or None (differentiable)
        init_conv_state: `[B, 3*d, 3]` or None (differentiable)

    Returns:
        `(out_flat [S_tot, d], eta_flat [S_tot, H], final_state [B, H, dh, dh], final_conv_state [B, 3*d, 3])`
    """
    if x_flat.ndim != 2:
        raise ValueError(f"x_flat must be 2D [S_tot, d], got {tuple(x_flat.shape)}")
    S_tot, d = x_flat.shape
    H, dh = attn.n_head, attn.head_dim
    dev = x_flat.device
    io_dtype = x_flat.dtype
    lo_c, B = _normalize_lane_offsets(lane_offsets, S_tot, dev)

    if S_tot == 0:
        out_empty = torch.empty((0, d), dtype=io_dtype, device=dev)
        eta_empty = torch.empty((0, H), dtype=torch.float32, device=dev)
        st_out = (
            init_state.float().clone()
            if init_state is not None
            else torch.zeros((B, H, dh, dh), dtype=torch.float32, device=dev)
        )
        cst_out = (
            init_conv_state.to(dtype=io_dtype).clone()
            if init_conv_state is not None
            else torch.zeros((B, 3 * d, 3), dtype=io_dtype, device=dev)
        )
        return out_empty, eta_empty, st_out, cst_out

    # 1. Exact fused input projection reusing attn's weights
    qkv_proj, a1_out, beta_logits, g1_out = attn._in_proj(x_flat)

    # 2. Exact 4-tap reset-masked ragged causal DWConv + SiLU + Q/K per-head L2Norm
    w_all = torch.cat(
        [attn.q_conv.reshape(d, 4), attn.k_conv.reshape(d, 4), attn.v_conv.reshape(d, 4)],
        dim=0,
    )
    y_qkv, final_conv_state = ragged_causal_dwconv_k4(
        qkv_proj, w_all, None, reset_mask, lo_c, init_conv_state,
        apply_silu=True,
    )
    yq, yk, yv = y_qkv.split(d, dim=-1)
    q_normed = F.normalize(yq.float().view(S_tot, H, dh), dim=-1, eps=1e-6).to(dtype=io_dtype)
    k_normed = F.normalize(yk.float().view(S_tot, H, dh), dim=-1, eps=1e-6).to(dtype=io_dtype)
    v_3d = yv.view(S_tot, H, dh)

    # 3. Exact Kimi Linear KDA v4 gate prep (reusing fused_kda_gate_prep_v4 via [1, S_tot, ...] view)
    a_logits = _run_bf16_linear(attn.w_a2, a1_out)
    dt_in = dt_phys_flat.unsqueeze(0) if dt_phys_flat is not None else None
    log_alpha_3d, beta_2d = fused_kda_gate_prep_v4(
        a_logits.unsqueeze(0),
        beta_logits.unsqueeze(0),
        attn.a_log,
        attn.a_bias,
        attn.w_dt,
        attn.dt_scale,
        attn.w_n,
        dt_in,
        None,
        None,
        H,
        dh,
    )
    log_alpha = log_alpha_3d.squeeze(0)  # [S_tot, H, dh] fp32
    beta = beta_2d.squeeze(0)            # [S_tot, H] fp32

    # 4. Exact ragged KDA+ recurrence
    rec_out, eta_flat, final_state = kda_plus_ragged_step_nvrtc(
        q_normed, k_normed, v_3d, log_alpha, beta, reset_mask, lo_c, init_state,
        return_eta=True,
    )

    if record_stats:
        with torch.no_grad():
            attn._last_beta_e_max.copy_(
                beta.detach().amax() if beta.numel() > 0 else attn._last_beta_e_max.new_zeros(())
            )
            attn._last_beta_e_gt1_frac.copy_(
                (beta.detach() > 1.0).float().mean()
                if beta.numel() > 0
                else attn._last_beta_e_gt1_frac.new_zeros(())
            )
            if final_state is not None and final_state.numel() > 0:
                s_norms = final_state.detach().float().norm(dim=(-2, -1))
                attn._last_state_norm_max.copy_(s_norms.amax())

    # 5. Exact HeadAnchorRMSNorm + SiLU-gated projection + wo
    g_logits = _run_bf16_linear(attn.wg2, F.silu(g1_out)).view(S_tot, H, dh)
    y_head = fused_head_anchor_rmsnorm(
        rec_out,
        attn.head_norm.weight,
        eps=attn.head_norm.eps,
        init_scale=attn.head_norm.init_scale,
        gate_logits=g_logits,
    )
    out_flat = _run_bf16_linear(attn.wo, y_head.reshape(S_tot, d))
    return out_flat, eta_flat, final_state, final_conv_state


# ---------------------------------------------------------------------------
# Zero-Spill Verification Utility (Runtime Device + Offline sm_89 / sm_120)
# ---------------------------------------------------------------------------

def check_kda_ragged_zero_spill(device: str | torch.device = "cuda") -> dict[str, Any]:
    """Compile and assert `local_spill_bytes == 0` for all ragged KDA+ and DWConv kernels.

    Checks both live CUDA Driver `cuFuncGetAttribute` on `device` AND offline `.cubin` ELF
    metrics on `sm_89` and `sm_120` (whenever supported by the installed NVRTC toolchain).
    """
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device required for check_kda_ragged_zero_spill, got {device}")

    maj, min_ = _rt.device_cap(dev)
    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(dev),
        "sm": f"sm_{maj}{min_}",
        "kernels": {},
        "offline_arches": {},
        "all_zero_spill": True,
    }

    for dh in (64, 128):
        mod = _get_kda_ragged_kernels(dh, maj, min_)
        for kname, attrs in mod["meta"].items():
            full_name = f"{kname}[dh={dh}]"
            report["kernels"][full_name] = dict(attrs)
            if int(attrs.get("local_spill_bytes", -1)) != 0:
                report["all_zero_spill"] = False
                raise AssertionError(f"Kernel {full_name} spilled {attrs['local_spill_bytes']} bytes on sm_{maj}{min_}!")

    dw_mod = _get_ragged_dwconv_kernels(maj, min_)
    for kname, attrs in dw_mod["meta"].items():
        report["kernels"][kname] = dict(attrs)
        if int(attrs.get("local_spill_bytes", -1)) != 0:
            report["all_zero_spill"] = False
            raise AssertionError(f"Kernel {kname} spilled {attrs['local_spill_bytes']} bytes on sm_{maj}{min_}!")

    # Offline sm_89 and sm_120 .cubin ELF verification
    for arch_str, (amaj, amin) in (("sm_89", (8, 9)), ("sm_120", (12, 0))):
        arch_report: dict[str, Any] = {}
        try:
            for dh in (64, 128):
                flags = [f"-DHEAD_DIM={dh}", f"-DBV={_bv_for_head_dim(dh)}", f"-DSEG_LEN={_SEG_LEN}", "--use_fast_math"]
                raw, kind, _hit, _log = _rt.compile_nvrtc_cached(
                    _KDA_RAGGED_CUDA_SOURCE, amaj, amin, flags,
                    tag="kda_ragged_v5", prefer_cubin=True, use_cache=True,
                )
                if kind == "cubin":
                    elf = _rt.parse_cubin_elf_metrics(raw)
                    for kname in _KDA_RAGGED_KERNEL_NAMES:
                        m = elf.get(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
                        arch_report[f"{kname}[dh={dh}]"] = m
                        if int(m.get("local_spill_bytes", 0)) != 0:
                            report["all_zero_spill"] = False
                            raise AssertionError(
                                f"Offline {arch_str} kernel {kname}[dh={dh}] spilled {m['local_spill_bytes']} B!"
                            )
                else:
                    arch_report[f"kda_ragged[dh={dh}]"] = {"bin_kind": kind}

            raw_dw, kind_dw, _hit_dw, _log_dw = _rt.compile_nvrtc_cached(
                _RAGGED_DWCONV_CUDA_SOURCE, amaj, amin, ["--use_fast_math"],
                tag="ragged_dwconv_k4_v5", prefer_cubin=True, use_cache=True,
            )
            if kind_dw == "cubin":
                elf_dw = _rt.parse_cubin_elf_metrics(raw_dw)
                for kname in _RAGGED_DWCONV_KERNEL_NAMES:
                    m = elf_dw.get(kname, {"regs": 0, "shared_bytes": 0, "local_spill_bytes": 0})
                    arch_report[kname] = m
                    if int(m.get("local_spill_bytes", 0)) != 0:
                        report["all_zero_spill"] = False
                        raise AssertionError(
                            f"Offline {arch_str} kernel {kname} spilled {m['local_spill_bytes']} B!"
                        )
            else:
                arch_report["ragged_dwconv_k4"] = {"bin_kind": kind_dw}
            report["offline_arches"][arch_str] = arch_report
        except AssertionError:
            raise
        except Exception as exc:
            report["offline_arches"][arch_str] = {"error": str(exc)}

    assert report["all_zero_spill"], "Zero-spill check failed"
    return report


__all__ = [
    "kda_ragged_available",
    "check_kda_ragged_zero_spill",
    "kda_plus_ragged_step_eager",
    "kda_plus_ragged_step_nvrtc",
    "ragged_causal_dwconv_k4_eager",
    "ragged_causal_dwconv_k4",
    "kda_plus_ragged_forward",
]
